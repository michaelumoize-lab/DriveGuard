/**
 * DriveGuard — Browser AI Detection Engine Orchestrator (Phase 3 Self-Sufficient).
 *
 * Implements complete Browser AI operational independence:
 * - Decouples smooth full-rate camera preview from controlled AI inference scheduling (~10-15 FPS)
 * - Executes MediaPipe FaceLandmarker locally in browser (WASM + local model)
 * - Runs TypeScript detection pipeline:
 *     DriverFeatureExtractor -> SignalConfidenceEvaluator -> TemporalAnalyzer -> DecisionEngine -> AlertStateManager
 * - Enforces OperationalState calibration gate (CALIBRATION_REQUIRED / CALIBRATING / DEGRADED / MONITORING_ACTIVE)
 * - Persists completed 4-zone Browser calibrations immediately to IndexedDB (BrowserProfileStore)
 *   with non-blocking PostgreSQL reconciliation (zero network dependency)
 * - Buffers SESSION_START -> ALERTS -> SESSION_END in strict causal order via OfflineEventQueue
 */

import type { OpticalFrameQuality } from "@/types/camera";
import type { CalibrationFit, MonitorDisplayMetrics } from "@/types/telemetry";
import { AlertStateManager, type AlertTransition, ManagedAlertState } from "./alert-state-manager";
import {
  browserProfileStore,
  type BrowserProfileStore,
  type ProfileSyncOutcome,
} from "./browser-profile-store";
import { CalibrationFitChecker, FIT_MAX_MAR } from "./calibration-fit";
import { SignalConfidenceEvaluator } from "./confidence";
import { DecisionEngine, type SensitivityLevel } from "./decision-engine";
import { DriverFeatureExtractor } from "./feature-extractor";
import { MediaPipeService } from "./mediapipe-service";
import {
  createProvisionalOfflineSession,
  OfflineEventQueue,
  type PersistenceSyncStatus,
} from "./offline-event-queue";
import { GuidedCalibrationEngine, RECOMMENDED_MIN_COLLECTION_SEC } from "./pdbp-calibration";
import { computeOcularTrackingViable, TemporalAnalyzer } from "./temporal-analyzer";
import { severityScoreForState } from "./severity";
import { SessionAggregateAccumulator, type SessionAggregatesSnapshot } from "./session-aggregates";
import {
  type CalibrationProgress,
  type DecisionResult,
  type DetectionTelemetry,
  type DriverBehaviourProfileData,
  type DriverFeatures,
  DrowsinessState,
  type NormalizedLandmark,
  OperationalState,
  PoseZone,
  type RuntimePerformanceMetrics,
  type TemporalMetrics,
} from "./types";

/** Display copy of DecisionEngine's SUSPECTED_HEAD_SLUMP limit (`downwardDwellMs > 2000.0`). */
const HEAD_SLUMP_DWELL_LIMIT_MS = 2000;

/**
 * Health of the frame-processing loop, separate from what the driver is doing:
 * - OK: the last frame was processed.
 * - TRANSIENT_FAILURE: one or more recent frames failed; detection is briefly blind but the
 *   failure is not yet treated as lost monitoring.
 * - PERSISTENT_FAILURE: frames keep failing; nothing is being watched and the UI must say so.
 */
export type ProcessingHealth = "OK" | "TRANSIENT_FAILURE" | "PERSISTENT_FAILURE";

/** Consecutive failed frames after which processing counts as persistently failed (~0.4 s at 12 FPS). */
export const PERSISTENT_FAILURE_FRAME_COUNT = 5;
/** Time without a good frame, while frames are failing, after which processing counts as failed. */
export const PERSISTENT_FAILURE_AFTER_MS = 1500;

export interface DetectionEngineConfig {
  targetInferenceFps?: number;
  driverId?: string;
  sessionCode?: string;
  clientSessionId?: string;
  profile?: DriverBehaviourProfileData | unknown | null;
  profileStore?: BrowserProfileStore;
  /**
   * Whether the raw video pixel buffer itself is horizontally mirrored.
   * Defaults to false (raw browser webcam frames are unmirrored; CSS preview mirroring does not flip pixels).
   */
  isMirrored?: boolean;
  sensitivityLevel?: SensitivityLevel | string | null;
  mirrorSuppression?: boolean;
  onTelemetry?: (telemetry: DetectionTelemetry) => void;
  onSafetyAlert?: (
    decision: DecisionResult,
    telemetry: DetectionTelemetry,
    transition?: AlertTransition
  ) => void;
  onAlertTransition?: (
    transition: AlertTransition,
    decision: DecisionResult,
    telemetry: DetectionTelemetry
  ) => void;
  onCalibrationProgress?: (progress: CalibrationProgress) => void;
  /**
   * Optional per-frame timing hook (used by the FPS benchmark). Called after each processed
   * frame with the MediaPipe detection time and the total main-thread time for the frame.
   * Diagnostic only: it never affects detection.
   */
  onFrameTiming?: (timing: FrameTimingSample) => void;
  onCalibrationCompleted?: (
    profile: DriverBehaviourProfileData,
    syncOutcome?: ProfileSyncOutcome
  ) => void;
  /**
   * Initialisation failures, and frame-processing failures once they become persistent
   * (called once per failure episode, never once per frame).
   */
  onError?: (err: Error) => void;
  /** Called only when `ProcessingHealth` changes (never per frame). */
  onProcessingHealthChange?: (health: ProcessingHealth, lastError: Error | null) => void;
}

export interface FrameTimingSample {
  /** performance.now() at the start of the frame. */
  timestampMs: number;
  /** MediaPipe Face Landmarker time (ms). */
  detectMs: number;
  /** Whole frame: detection + features + decision + alert state (ms). */
  totalMs: number;
  hasFace: boolean;
}

export interface BrowserTelemetryRecordingRow {
  frame_id: number;
  timestamp_ms: number;
  face_detected: boolean;
  face_status: string;
  presence_confidence: number;
  pose_zone: string;
  pitch_deg: number;
  yaw_deg: number;
  roll_deg: number;
  rel_pitch_deg: number;
  rel_yaw_deg: number;
  rel_roll_deg: number;
  ear_left: number;
  ear_right: number;
  ear_weighted: number;
  ear_compensated: number;
  ear_closure_threshold: number;
  /** Reopen threshold for this frame (evaluation replay). */
  ear_reopen_threshold: number;
  /** P80 PERCLOS line for this frame, or null when uncalibrated (evaluation replay). */
  perclos_threshold: number | null;
  is_eye_closed: boolean;
  is_geometric_valid: boolean;
  mar: number;
  is_yawning: boolean;
  total_blinks: number;
  total_yawns: number;
  perclos_pct: number;
  perclos_is_reliable: boolean;
  perclos_coverage_pct: number;
  drowsiness_state: string;
  drowsiness_severity: number;
  primary_reason: string;
  alert_state: string;
  alert_severity: number;
  is_recovering: boolean;
  luminance: number | null;
  blur_variance: number | null;
  optical_status: string;
  inference_latency_ms: number;
  calibrated_profile_id: string | null;
  operational_state: string;
  engine_type: "BROWSER";
  /** Advisory calibration fit check; null while there is nothing to check. */
  calibration_fit_status: string | null;
  calibration_fit_reason: string | null;
  calibration_fit_open_ear: number | null;
}

const MAX_RECORDED_FRAMES = 18000;

export type EngineStatus = "idle" | "initializing" | "running" | "paused" | "stopped" | "error";

export class BrowserDetectionEngine {
  private _status: EngineStatus = "idle";
  private _config: DetectionEngineConfig;
  private _videoElement: HTMLVideoElement | null = null;
  private _mediaPipeService: MediaPipeService;
  private _featureExtractor: DriverFeatureExtractor;
  private _confidenceEvaluator: SignalConfidenceEvaluator;
  private _temporalAnalyzer: TemporalAnalyzer;
  private _decisionEngine: DecisionEngine;
  private _alertStateManager: AlertStateManager;
  private _calibrationEngine: GuidedCalibrationEngine | null = null;
  private _calibrationFit = new CalibrationFitChecker();
  private _offlineQueue: OfflineEventQueue;
  private _profileStore: BrowserProfileStore;
  private _latestOpticalQuality: OpticalFrameQuality | null = null;

  private _animationFrameId: number | null = null;
  private _isProcessingFrame: boolean = false;
  private _processingHealth: ProcessingHealth = "OK";
  private _consecutiveFrameFailures: number = 0;
  private _lastGoodFrameWallMs: number | null = null;
  private _lastFrameError: Error | null = null;
  private _lastInferenceWallMs: number = 0;
  private _frameIntervalMs: number = 80; // default ~12.5 FPS (1000 / 12.5)

  // Diagnostics and performance telemetry
  private _frameId: number = 0;
  private _fpsCounter: number = 0;
  private _lastFpsCalcWallMs: number = 0;
  private _currentInferenceFps: number = 0;
  private _latencySamples: number[] = [];
  private _lastLatencyMs: number = 0;
  private _droppedFrames: number = 0;
  private _totalFrames: number = 0;

  // Bounded in-memory telemetry recorder (O(1) circular buffer matching Python telemetry.jsonl schema)
  private _recordedFrames: BrowserTelemetryRecordingRow[] = [];
  private _recordedWriteIndex: number = 0;
  private _recordedCount: number = 0;

  // Last telemetry snapshot
  private _latestTelemetry: DetectionTelemetry | null = null;
  private _syncStatus: PersistenceSyncStatus = "synced";
  private _syncUnsubscribe: (() => void) | null = null;

  // Active session tracking
  private _sessionCode: string | null = null;
  private _clientSessionId: string | null = null;
  private _finalizedSessionCodes: Set<string> = new Set();
  private _sessionStartWallMs: number | null = null;
  private _aggregateAccumulator: SessionAggregateAccumulator = new SessionAggregateAccumulator();
  private _sessionStats = {
    totalFrames: 0,
    normalFramesCount: 0,
    fpsSum: 0,
    latencySum: 0,
    perclosSum: 0,
    maxPerclos: 0,
    totalBlinks: 0,
    blinkRateSum: 0,
    warningCount: 0,
    criticalCount: 0,
    mirrorSuppressions: 0,
  };

  constructor(config: DetectionEngineConfig = {}) {
    this._config = {
      targetInferenceFps: 12,
      driverId: "driver_default",
      isMirrored: false,
      ...config,
    };

    const targetFps = Math.max(5, Math.min(30, this._config.targetInferenceFps || 12));
    this._frameIntervalMs = 1000.0 / targetFps;

    this._mediaPipeService = MediaPipeService.getInstance();
    this._featureExtractor = new DriverFeatureExtractor({
      profile: this._config.profile ?? null,
      isMirrored: this._config.isMirrored ?? false,
    });
    this._confidenceEvaluator = new SignalConfidenceEvaluator();
    this._temporalAnalyzer = new TemporalAnalyzer();
    this._decisionEngine = new DecisionEngine({
      sensitivityLevel: this._config.sensitivityLevel,
      mirrorSuppressionEnabled: this._config.mirrorSuppression ?? true,
    });
    this._alertStateManager = new AlertStateManager();
    this._offlineQueue = new OfflineEventQueue({ ownerId: this._config.driverId });
    this._profileStore = config.profileStore ?? browserProfileStore;

    this._syncUnsubscribe = this._offlineQueue.subscribe((status) => {
      this._syncStatus = status;
      if (this._latestTelemetry) {
        this._latestTelemetry.persistenceSyncStatus = status;
      }
    });

    if (config.sessionCode) {
      this._sessionCode = config.sessionCode;
    }
    if (config.clientSessionId) {
      this._clientSessionId = config.clientSessionId;
    }
  }

  public get status(): EngineStatus {
    return this._status;
  }

  public get sessionCode(): string | null {
    return this._sessionCode;
  }

  public get clientSessionId(): string | null {
    return this._clientSessionId;
  }

  public get isCalibrated(): boolean {
    return this._featureExtractor.isProfileCalibrated && this._featureExtractor.isProfileFeasible;
  }

  public get isCalibrating(): boolean {
    return this._calibrationEngine !== null && !this._calibrationEngine.isCompleted;
  }

  public get activeProfile(): DriverBehaviourProfileData | null {
    return this._featureExtractor.normalizedProfile;
  }

  public get alertStateManager(): AlertStateManager {
    return this._alertStateManager;
  }

  public get offlineQueue(): OfflineEventQueue {
    return this._offlineQueue;
  }

  public getRecordedFrameCount(): number {
    return this._recordedCount;
  }

  public getRecordedFrames(): readonly BrowserTelemetryRecordingRow[] {
    if (this._recordedCount < MAX_RECORDED_FRAMES || this._recordedWriteIndex === 0) {
      return this._recordedFrames.slice(0, this._recordedCount);
    }
    return [
      ...this._recordedFrames.slice(this._recordedWriteIndex),
      ...this._recordedFrames.slice(0, this._recordedWriteIndex),
    ];
  }

  public exportRecordedTelemetryJsonl(): string {
    const ordered = this.getRecordedFrames();
    return ordered.map((row) => JSON.stringify(row)).join("\n") + (ordered.length ? "\n" : "");
  }

  public clearRecordedFrames(): void {
    this._recordedFrames = [];
    this._recordedWriteIndex = 0;
    this._recordedCount = 0;
  }

  public setSessionCode(code: string | null, clientSessionId?: string | null): void {
    this._sessionCode = code;
    if (clientSessionId !== undefined) {
      this._clientSessionId = clientSessionId;
    }
    if (code) {
      this._finalizedSessionCodes.delete(code);
      this._sessionStartWallMs = Date.now();
    } else {
      this._sessionStartWallMs = null;
    }
  }

  /**
   * Create a local provisional session code and enqueue SESSION_START in OfflineEventQueue
   * so Browser AI can start, record alerts, and end sessions 100% offline, flushing in strict
   * causal order (SESSION_START -> ALERTS -> SESSION_END) upon reconnect.
   */
  public startOfflineSession(): {
    clientSessionId: string;
    sessionCode: string;
    startedAt: string;
  } {
    const provisional = createProvisionalOfflineSession();
    this._sessionCode = provisional.sessionCode;
    this._clientSessionId = provisional.clientSessionId;
    this._sessionStartWallMs = Date.now();
    this._finalizedSessionCodes.delete(provisional.sessionCode);
    this._offlineQueue.enqueueSessionStart({
      clientSessionId: provisional.clientSessionId,
      sessionCode: provisional.sessionCode,
      engineType: "BROWSER",
      startedAt: provisional.startedAt,
    });
    return provisional;
  }

  public setOpticalQuality(quality: OpticalFrameQuality | null): void {
    this._latestOpticalQuality = quality;
  }

  public setProfile(profile: DriverBehaviourProfileData | unknown | null): void {
    this._config.profile = profile;
    this._featureExtractor.setProfile(profile);
  }

  public setIsMirrored(mirrored: boolean): void {
    this._config.isMirrored = mirrored;
    this._featureExtractor.setIsMirrored(mirrored);
  }

  public setSensitivityLevel(level?: SensitivityLevel | string | null): SensitivityLevel {
    const normalized = this._decisionEngine.applySensitivityPreset(level);
    this._config.sensitivityLevel = normalized;
    return normalized;
  }

  public setMirrorSuppression(enabled: boolean): void {
    this._config.mirrorSuppression = Boolean(enabled);
    this._decisionEngine.setMirrorSuppression(Boolean(enabled));
  }

  public async initialize(): Promise<void> {
    if (this._status === "running") return;
    this._status = "initializing";
    try {
      await this._mediaPipeService.initialize();
      this._status = "idle";
    } catch (err) {
      this._status = "error";
      if (this._config.onError) {
        this._config.onError(err instanceof Error ? err : new Error(String(err)));
      }
      throw err;
    }
  }

  public start(videoElement: HTMLVideoElement): void {
    if (this._status === "running") return;
    this._videoElement = videoElement;
    this._status = "running";
    this._lastInferenceWallMs = 0;
    this._lastFpsCalcWallMs = performance.now();
    if (this._sessionStartWallMs === null) {
      this._sessionStartWallMs = Date.now();
    }
    this._fpsCounter = 0;
    this.clearRecordedFrames();
    this._resetSessionStats();
    this._calibrationFit.reset();
    this._resetProcessingHealth();
    this._scheduleNextLoop();
  }

  public pause(): void {
    if (this._status !== "running") return;
    this._status = "paused";
    this._aggregateAccumulator.resetClock();
    this._stopScheduling();
    this._resetProcessingHealth();
  }

  public resume(): void {
    if (this._status !== "paused" || !this._videoElement) return;
    this._status = "running";
    this._calibrationFit.reset();
    this._resetProcessingHealth();
    this._scheduleNextLoop();
  }

  /**
   * Stop active inference loop and reset volatile analyzers.
   * Decoupled from session finalization so callers explicitly invoke queueSessionEnd()
   * exactly once when ending a monitoring session.
   */
  public stop(): void {
    this._stopScheduling();
    this._status = "stopped";
    this._videoElement = null;

    this._latestTelemetry = null;
    this._calibrationEngine = null;
    this._featureExtractor.reset();
    this._confidenceEvaluator.reset();
    this._temporalAnalyzer.reset();
    this._decisionEngine.reset();
    this._alertStateManager.reset();
    this._calibrationFit.reset();
    this._frameId = 0;
    this._fpsCounter = 0;
    this._lastFpsCalcWallMs = 0;
    this._lastInferenceWallMs = 0;
    this._currentInferenceFps = 0;
    this._latencySamples = [];
    this._lastLatencyMs = 0;
    this._droppedFrames = 0;
    this._totalFrames = 0;
    this._sessionStartWallMs = null;
    this._resetProcessingHealth();
  }

  public startCalibration(options?: {
    targetZone?: PoseZone | null;
    minSamplesPerZone?: number;
    minCollectionSecByZone?: Record<string, number> | null;
  }): void {
    // Fix 11: steps are time-based by default (as in the Python service). An explicit
    // sample-count override (tests / fast paths) keeps the legacy sample-count completion.
    const minCollectionSecByZone =
      options?.minCollectionSecByZone !== undefined
        ? options.minCollectionSecByZone
        : options?.minSamplesPerZone !== undefined
          ? null
          : RECOMMENDED_MIN_COLLECTION_SEC;
    this._calibrationEngine = new GuidedCalibrationEngine({
      driverId: this._config.driverId || "driver_default",
      isMirrored: this._config.isMirrored ?? false,
      targetZone: options?.targetZone ?? null,
      existingProfile: this._featureExtractor.normalizedProfile,
      minSamplesPerZone: options?.minSamplesPerZone,
      minCollectionSecByZone,
    });
  }

  public recalibrateZone(zone: PoseZone): void {
    this.startCalibration({ targetZone: zone });
  }

  public skipCalibrationStep(): CalibrationProgress | null {
    if (!this._calibrationEngine) return null;
    const progress = this._calibrationEngine.skipStep();
    if (this._config.onCalibrationProgress) {
      this._config.onCalibrationProgress(progress);
    }
    if (progress.isCompleted) {
      if (progress.profile) {
        this._handleCalibrationCompleted(progress.profile);
      }
      this._calibrationEngine = null;
    }
    return progress;
  }

  public cancelCalibration(): void {
    this._calibrationEngine = null;
  }

  private _handleCalibrationCompleted(profile: DriverBehaviourProfileData): void {
    this.setProfile(profile);
    // Blinks made while following calibration prompts (measured against the old thresholds)
    // must not count toward the 60 s prolonged-blink / blink-rate rules of the new session.
    this._temporalAnalyzer.clearEventHistory();
    const driverId = this._config.driverId || profile.driverId || "driver_default";

    // Persist immediately to IndexedDB and trigger non-blocking PostgreSQL sync
    void this._profileStore
      .saveLocalProfile(driverId, profile, {
        profileUuid: profile.profileUuid,
        profileVersion: profile.profileVersion,
        syncState: "PENDING_UPLOAD",
      })
      .then(() => this._profileStore.syncToServer(driverId))
      .then((syncOutcome) => {
        if (this._config.onCalibrationCompleted) {
          this._config.onCalibrationCompleted(profile, syncOutcome);
        }
      })
      .catch(() => {
        if (this._config.onCalibrationCompleted) {
          this._config.onCalibrationCompleted(profile, {
            status: "OFFLINE_DEFERRED",
            record: null,
          });
        }
      });
  }

  private _resetSessionStats(): void {
    this._aggregateAccumulator.reset();
    this._sessionStats = {
      totalFrames: 0,
      normalFramesCount: 0,
      fpsSum: 0,
      latencySum: 0,
      perclosSum: 0,
      maxPerclos: 0,
      totalBlinks: 0,
      blinkRateSum: 0,
      warningCount: 0,
      criticalCount: 0,
      mirrorSuppressions: 0,
    };
  }

  private _scheduleNextLoop(): void {
    const loop = () => {
      if (this._status !== "running") return;
      const now = performance.now();

      if (now - this._lastInferenceWallMs >= this._frameIntervalMs) {
        this._lastInferenceWallMs = now;
        this._processCurrentFrame(now);
      }

      this._animationFrameId = requestAnimationFrame(loop);
    };

    this._animationFrameId = requestAnimationFrame(loop);
  }

  private _stopScheduling(): void {
    if (this._animationFrameId !== null) {
      cancelAnimationFrame(this._animationFrameId);
      this._animationFrameId = null;
    }
  }

  public get processingHealth(): ProcessingHealth {
    return this._processingHealth;
  }

  private _setProcessingHealth(next: ProcessingHealth): void {
    if (next === this._processingHealth) return;
    this._processingHealth = next;
    this._config.onProcessingHealthChange?.(next, this._lastFrameError);
    if (next === "PERSISTENT_FAILURE") {
      this._config.onError?.(
        this._lastFrameError ?? new Error("Browser AI frame processing keeps failing.")
      );
    }
  }

  /** Forget any failure episode (start, resume, pause, stop): the next frame starts clean. */
  private _resetProcessingHealth(): void {
    this._consecutiveFrameFailures = 0;
    this._lastGoodFrameWallMs = null;
    this._lastFrameError = null;
    this._setProcessingHealth("OK");
  }

  /**
   * Record one frame that could not be processed. It is NOT fed into the pipeline as
   * "no face": the frame is simply unobserved, and the sampling-gap guards downstream
   * handle the hole. Repeated failures escalate to PERSISTENT_FAILURE.
   */
  public noteFrameFailure(error: Error, wallMs: number): void {
    this._consecutiveFrameFailures++;
    this._lastFrameError = error;
    if (this._lastGoodFrameWallMs === null) this._lastGoodFrameWallMs = wallMs;
    const blindForMs = wallMs - this._lastGoodFrameWallMs;
    const persistent =
      this._consecutiveFrameFailures >= PERSISTENT_FAILURE_FRAME_COUNT ||
      blindForMs >= PERSISTENT_FAILURE_AFTER_MS;
    this._setProcessingHealth(persistent ? "PERSISTENT_FAILURE" : "TRANSIENT_FAILURE");
  }

  /** Record one successfully processed frame; ends any failure episode. */
  public noteFrameSuccess(wallMs: number): void {
    this._consecutiveFrameFailures = 0;
    this._lastGoodFrameWallMs = wallMs;
    this._lastFrameError = null;
    this._setProcessingHealth("OK");
  }

  /**
   * Core deterministic frame pipeline decoupled from DOM/MediaPipe so unit tests can
   * exercise the full FeatureExtractor -> ConfidenceEvaluator -> TemporalAnalyzer ->
   * DecisionEngine -> AlertStateManager flow.
   */
  public evaluateFrameLandmarks(
    landmarks: ArrayLike<NormalizedLandmark> | null,
    timestampMs: number,
    frameWidth: number = 640,
    frameHeight: number = 480,
    facialMatrix?: ArrayLike<number> | number[][] | null,
    inferenceLatencyMs: number = 0,
    opticalQuality?: OpticalFrameQuality | null
  ): {
    features: DriverFeatures;
    decision: DecisionResult;
    transition: AlertTransition | null;
    telemetry: DetectionTelemetry;
  } {
    this._frameId++;
    this._totalFrames++;

    const hasFace = Boolean(landmarks && landmarks.length >= 468);

    // 1. Feature Extraction Pass
    const features: DriverFeatures = this._featureExtractor.extract(
      landmarks,
      timestampMs,
      frameWidth,
      frameHeight,
      facialMatrix
    );

    // Calibration update if active (passes raw uncompensated weightedEar!)
    if (this._calibrationEngine) {
      const calProgress = this._calibrationEngine.update(
        timestampMs,
        features.ear.weightedEar,
        features.headPose.pitchDeg,
        features.headPose.yawDeg,
        hasFace,
        hasFace && features.ear.weightedEar > 0,
        features.headPose.rotMat
      );
      if (this._config.onCalibrationProgress) {
        this._config.onCalibrationProgress(calProgress);
      }
      if (calProgress.isCompleted) {
        if (calProgress.profile) {
          this._handleCalibrationCompleted(calProgress.profile);
        }
        this._calibrationEngine = null;
      }
    }

    // 2. Confidence & Optical Quality Evaluation
    const isCalibrating = Boolean(this._calibrationEngine);
    const isCalibrated =
      this._featureExtractor.isProfileCalibrated && this._featureExtractor.isProfileFeasible;
    const effectiveQuality =
      opticalQuality !== undefined ? opticalQuality : this._latestOpticalQuality;
    const confidence = this._confidenceEvaluator.evaluate(features, effectiveQuality, {
      isCalibrated,
      isCalibrating,
    });

    // 3. Temporal Analysis Pass (decoupled ocular viability matching Python DrowsinessEngine)
    const isOpticalViable =
      hasFace && (!effectiveQuality || effectiveQuality.overallQuality !== "SEVERELY_DEGRADED");
    const ocularTrackingViable = computeOcularTrackingViable(
      features,
      confidence.ocularViable,
      isCalibrated,
      isOpticalViable
    );
    const temporal = this._temporalAnalyzer.update(
      features,
      confidence.isReliable && isCalibrated,
      ocularTrackingViable
    );

    // 4. Decision Engine Pass with strict OperationalState calibration & confidence gate
    const decision = this._decisionEngine.evaluate(temporal, confidence);

    const operationalState =
      decision.operationalState ??
      (isCalibrating
        ? OperationalState.CALIBRATING
        : !isCalibrated
          ? OperationalState.CALIBRATION_REQUIRED
          : !confidence.isReliable && !confidence.headPoseViable && !confidence.ocularViable
            ? OperationalState.DEGRADED
            : hasFace
              ? OperationalState.MONITORING_ACTIVE
              : OperationalState.DEGRADED);

    // 5. Alert State Manager Pass (eliminates per-frame alert storms)
    const transition = this._alertStateManager.update(decision, temporal);

    const calibrationFit = this._checkCalibrationFit(
      timestampMs,
      features,
      isOpticalViable,
      isCalibrating
    );

    const telemetry: DetectionTelemetry = {
      frameId: this._frameId,
      timestampMs,
      hasFace,
      operationalState,
      engineType: "BROWSER",
      alertState: decision.state,
      severity: decision.severity,
      primaryReason: decision.primaryReason
        ? decision.primaryReason.code
        : isCalibrated
          ? "ALERT_NORMAL"
          : "CALIBRATION_REQUIRED",
      reasons: decision.reasons.map((r) => r.code),
      ear: Number(features.ear.compensatedEar.toFixed(3)),
      rawEar: Number(features.ear.rawEar.toFixed(3)),
      leftEar: Number(features.ear.leftEar.toFixed(3)),
      rightEar: Number(features.ear.rightEar.toFixed(3)),
      earClosureThreshold: Number(features.ear.closureThreshold.toFixed(4)),
      perclosPct: Number(features.perclos.perclosPct.toFixed(1)),
      effectivePerclosPct: features.perclos.effectivePerclosPct,
      perclosCoveragePct: Number(features.perclos.coveragePct.toFixed(1)),
      perclosReliable: features.perclos.isReliable,
      isClosed: features.blink.isEyeClosed,
      closureDurationMs: Math.round(features.blink.currentClosureDurationMs),
      blinkCount: features.blink.totalBlinkCount,
      blinkCount60s: temporal.blinkCount60s,
      totalBlinkCount: features.blink.totalBlinkCount,
      recentBlinkDurationMs: features.blink.recentBlinkDurationMs,
      recentBlinkRcr: features.blink.recentBlinkRcr
        ? Number(features.blink.recentBlinkRcr.toFixed(2))
        : null,
      mar: Number(features.mar.mar.toFixed(3)),
      isYawning: features.mar.isAuthenticYawn || features.mar.isYawnInProgress,
      yawnCount: features.mar.totalYawnCount,
      pitchDeg: Number(features.headPose.pitchDeg.toFixed(1)),
      yawDeg: Number(features.headPose.yawDeg.toFixed(1)),
      rollDeg: Number(features.headPose.rollDeg.toFixed(1)),
      poseZone: features.headPose.zone,
      isLookingAway: features.headPose.isLookingAway,
      inferenceFps: this._currentInferenceFps || this._config.targetInferenceFps || 12,
      inferenceLatencyMs: Number(inferenceLatencyMs.toFixed(1)),
      qualityScore: Number(Math.max(0, Math.min(1, confidence.overallConfidence)).toFixed(3)),
      runtimeMode: "browser",
      persistenceSyncStatus: this._syncStatus,
      display: this._buildDisplayMetrics(temporal, features.headPose, confidence.overallConfidence),
      calibrationFit,
    };

    this._latestTelemetry = telemetry;

    // Append canonical JSONL telemetry record (ring-buffered at MAX_RECORDED_FRAMES)
    const primaryReasonFormatted = decision.primaryReason
      ? `[${decision.primaryReason.code}] ${decision.primaryReason.message}`
      : `[${telemetry.primaryReason}]`;
    const alertStateEnum = this._alertStateManager.currentState;
    const opticalStatusLabel = !effectiveQuality
      ? "UNKNOWN"
      : effectiveQuality.blurCondition === "BLURRY"
        ? "BLURRY"
        : effectiveQuality.lightingCondition === "UNDEREXPOSED"
          ? "LOW_LIGHT"
          : effectiveQuality.lightingCondition === "OVEREXPOSED"
            ? "OVEREXPOSED"
            : "EXCELLENT";

    const recordedRow: BrowserTelemetryRecordingRow = {
      frame_id: this._frameId,
      timestamp_ms: timestampMs,
      face_detected: hasFace,
      face_status: hasFace ? "TRACKING" : "LOST",
      presence_confidence: Number(confidence.overallConfidence.toFixed(3)),
      pose_zone: String(features.headPose.zone),
      pitch_deg: Number(features.headPose.pitchDeg.toFixed(3)),
      yaw_deg: Number(features.headPose.yawDeg.toFixed(3)),
      roll_deg: Number(features.headPose.rollDeg.toFixed(3)),
      rel_pitch_deg: Number(features.headPose.relPitchDeg.toFixed(3)),
      rel_yaw_deg: Number(features.headPose.relYawDeg.toFixed(3)),
      rel_roll_deg: Number(features.headPose.relRollDeg.toFixed(3)),
      ear_left: Number(features.ear.leftEar.toFixed(5)),
      ear_right: Number(features.ear.rightEar.toFixed(5)),
      ear_weighted: Number(features.ear.weightedEar.toFixed(5)),
      ear_compensated: Number(features.ear.compensatedEar.toFixed(5)),
      ear_closure_threshold: Number(features.ear.closureThreshold.toFixed(5)),
      ear_reopen_threshold: Number(this._featureExtractor.lastReopenThreshold.toFixed(5)),
      perclos_threshold:
        this._featureExtractor.currentPerclosThreshold === null
          ? null
          : Number(this._featureExtractor.currentPerclosThreshold.toFixed(5)),
      is_eye_closed: Boolean(features.blink.isEyeClosed),
      is_geometric_valid: Boolean(features.ear.isGeometricValid ?? features.ear.isValid),
      mar: Number(features.mar.mar.toFixed(5)),
      is_yawning: Boolean(features.mar.isAuthenticYawn || features.mar.isYawnInProgress),
      total_blinks: features.blink.totalBlinkCount,
      total_yawns: features.mar.totalYawnCount,
      perclos_pct: Number(features.perclos.perclosPct.toFixed(3)),
      perclos_is_reliable: Boolean(features.perclos.isReliable),
      perclos_coverage_pct: Number(features.perclos.coveragePct.toFixed(2)),
      drowsiness_state: String(decision.state),
      drowsiness_severity: decision.severity,
      primary_reason: primaryReasonFormatted,
      alert_state: String(alertStateEnum),
      alert_severity: this._alertStateManager.severity,
      is_recovering: Boolean(decision.isAlertRecovering),
      luminance: effectiveQuality ? Number(effectiveQuality.meanLuminance.toFixed(2)) : null,
      blur_variance: effectiveQuality
        ? Number(effectiveQuality.blurVarianceScore.toFixed(2))
        : null,
      optical_status: opticalStatusLabel,
      inference_latency_ms: Number(inferenceLatencyMs.toFixed(2)),
      calibrated_profile_id: isCalibrated ? (this._config.driverId ?? "driver_default") : null,
      operational_state: String(operationalState),
      engine_type: "BROWSER",
      calibration_fit_status: calibrationFit?.status ?? null,
      calibration_fit_reason: calibrationFit?.reason ?? null,
      calibration_fit_open_ear:
        typeof calibrationFit?.open_ear === "number"
          ? Number(calibrationFit.open_ear.toFixed(5))
          : null,
    };
    if (this._recordedCount < MAX_RECORDED_FRAMES) {
      this._recordedFrames.push(recordedRow);
      this._recordedCount++;
    } else {
      this._recordedFrames[this._recordedWriteIndex] = recordedRow;
      this._recordedWriteIndex = (this._recordedWriteIndex + 1) % MAX_RECORDED_FRAMES;
    }

    // Update session statistics accurately
    this._sessionStats.totalFrames++;
    this._sessionStats.fpsSum += telemetry.inferenceFps;
    this._sessionStats.latencySum += telemetry.inferenceLatencyMs;
    this._sessionStats.perclosSum += telemetry.perclosPct;
    this._sessionStats.maxPerclos = Math.max(this._sessionStats.maxPerclos, telemetry.perclosPct);
    this._sessionStats.totalBlinks = features.blink.totalBlinkCount;
    this._sessionStats.blinkRateSum += temporal.blinkCount60s;
    if (temporal.isMirrorCheckContext) {
      this._sessionStats.mirrorSuppressions++;
    }
    if (
      operationalState === OperationalState.MONITORING_ACTIVE &&
      decision.state === DrowsinessState.NORMAL
    ) {
      this._sessionStats.normalFramesCount++;
    }

    // Accumulate Phase 1 report aggregates (mirrors Python LocalMonitoringService 1:1)
    this._aggregateAccumulator.update({
      timestampMs,
      operationalState,
      drowsinessState: decision.state,
      alertState: alertStateEnum,
      poseZone: features.headPose.zone,
      headPoseValid: features.headPose.isValid,
      hasFace,
      totalYawnCount: features.mar.totalYawnCount,
      qualityScore: confidence.overallConfidence,
    });

    // Dispatch transition callbacks & single-channel idempotent alert persistence
    if (transition) {
      if (this._config.onAlertTransition) {
        this._config.onAlertTransition(transition, decision, telemetry);
      }

      if (
        transition.newState === ManagedAlertState.CRITICAL ||
        transition.newState === ManagedAlertState.WARNING
      ) {
        if (transition.newState === ManagedAlertState.CRITICAL) {
          this._sessionStats.criticalCount++;
        } else {
          this._sessionStats.warningCount++;
        }

        if (this._config.onSafetyAlert) {
          this._config.onSafetyAlert(decision, telemetry, transition);
        }

        if (this._sessionCode) {
          this._offlineQueue.enqueueAlert({
            eventId: transition.eventId,
            sessionCode: this._sessionCode,
            ...(this._clientSessionId ? { clientSessionId: this._clientSessionId } : {}),
            severity: transition.newState === ManagedAlertState.CRITICAL ? "CRITICAL" : "WARNING",
            // G8: severity level as a number (WARNING 0.67, CRITICAL 1.0), not a risk probability.
            riskScore: severityScoreForState(transition.newState),
            earValue: telemetry.ear,
            perclosPct: telemetry.perclosPct,
            poseZone: telemetry.poseZone,
            reasons: telemetry.reasons,
            cascadeDecision: "GEOMETRIC_AUTHORITATIVE", // G8: legacy compatibility value
            timestampMs,
          });
        }
      }
    }

    return { features, decision, transition, telemetry };
  }

  /** Advisory check that the saved calibration still fits; never reaches the alert logic. */
  private _checkCalibrationFit(
    timestampMs: number,
    features: DriverFeatures,
    isFrameViable: boolean,
    isCalibrating: boolean
  ): CalibrationFit | null {
    const { ear, headPose, mar } = features;
    const isUsable =
      isFrameViable &&
      Boolean(ear.isGeometricValid ?? ear.isValid) &&
      headPose.isValid &&
      headPose.zone === PoseZone.CENTER &&
      !mar.isYawnInProgress &&
      mar.mar < FIT_MAX_MAR;
    return this._calibrationFit.update(
      timestampMs,
      ear.weightedEar,
      isUsable,
      isCalibrating ? null : this._featureExtractor.centerOpenEyeReference
    );
  }

  /** Mirrors `_build_display_metrics` in backend/app/services/local_camera_controller.py. */
  private _buildDisplayMetrics(
    temporal: TemporalMetrics,
    pose: { relYawDeg: number; relPitchDeg: number; relRollDeg: number },
    confidence: number
  ): MonitorDisplayMetrics {
    const engine = this._decisionEngine;
    const alerts = this._alertStateManager;
    const inMirrorZone = engine.mirrorSuppressionEnabled && Boolean(temporal.isInMirrorZone);
    const avgBlinkMs =
      temporal.meanBlinkDurationExclMicrosleepMs60s ?? temporal.meanBlinkDurationMs60s;

    return {
      held_alert_state: alerts.currentState,
      is_recovering: alerts.isRecovering,
      active_reason_code: alerts.activeReason?.code ?? null,
      eyes_closed_ms: Math.round(temporal.activeClosureDurationMs),
      off_road_ms: Math.round(temporal.activeOffRoadDwellMs),
      head_down_ms: Math.round(temporal.downwardDwellMs),
      is_nodding: temporal.isNoddingMicrosleep,
      in_mirror_zone: inMirrorZone,
      face_lost_ms: Math.round(temporal.faceLostDurationMs),
      rel_yaw_deg: Number(pose.relYawDeg.toFixed(1)),
      rel_pitch_deg: Number(pose.relPitchDeg.toFixed(1)),
      rel_roll_deg: Number(pose.relRollDeg.toFixed(1)),
      blinks_60s: temporal.blinkCount60s,
      long_blinks_60s: temporal.prolongedOnlyCount60s ?? 0,
      avg_blink_ms: temporal.blinkCount60s > 0 ? Math.round(avgBlinkMs) : null,
      yawns_60s: temporal.yawnCount60s,
      yawn_duration_ms: Math.round(temporal.activeYawnDurationMs),
      confidence: Number(confidence.toFixed(2)),
      limits: {
        eyes_closed_ms: engine.sustainedClosureThresholdMs,
        off_road_ms: inMirrorZone
          ? Math.max(engine.mirrorZoneDistractionLimitMs, engine.offRoadDistractionLimitMs)
          : engine.offRoadDistractionLimitMs,
        head_down_ms: HEAD_SLUMP_DWELL_LIMIT_MS,
        perclos_attention_pct: engine.perclosAttentionThresholdPct,
        perclos_warning_pct: engine.perclosWarningThresholdPct,
        perclos_severe_pct: engine.severePerclosThresholdPct,
        prolonged_blink_ms: engine.prolongedBlinkThresholdMs,
      },
    };
  }

  private _processCurrentFrame(timestampMs: number): void {
    if (this._isProcessingFrame || !this._videoElement) {
      this._droppedFrames++;
      return;
    }

    const video = this._videoElement;
    if (
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return;
    }

    this._isProcessingFrame = true;
    const tStart = performance.now();

    try {
      const outcome = this._mediaPipeService.detectForVideoResult(video, timestampMs);
      if (outcome.status === "not-ready") {
        return;
      }
      if (outcome.status === "error") {
        // A failed inference is not "no face": count it as an unobserved frame.
        this.noteFrameFailure(outcome.error, performance.now());
        return;
      }
      const result = outcome.result;

      const hasFace = Boolean(
        result &&
        result.faceLandmarks &&
        result.faceLandmarks.length > 0 &&
        result.faceLandmarks[0].length >= 468
      );

      const landmarks: NormalizedLandmark[] | null = hasFace ? result!.faceLandmarks[0] : null;

      let facialMatrix: ArrayLike<number> | null = null;
      if (
        result &&
        result.facialTransformationMatrixes &&
        result.facialTransformationMatrixes.length > 0
      ) {
        facialMatrix = result.facialTransformationMatrixes[0].data;
      }

      const tEnd = performance.now();
      this._lastLatencyMs = tEnd - tStart;
      this._latencySamples.push(this._lastLatencyMs);
      if (this._latencySamples.length > 30) this._latencySamples.shift();

      this._fpsCounter++;
      if (tEnd - this._lastFpsCalcWallMs >= 1000.0) {
        this._currentInferenceFps = Number(
          ((this._fpsCounter * 1000.0) / (tEnd - this._lastFpsCalcWallMs)).toFixed(1)
        );
        this._fpsCounter = 0;
        this._lastFpsCalcWallMs = tEnd;
      }

      const { telemetry } = this.evaluateFrameLandmarks(
        landmarks,
        timestampMs,
        video.videoWidth,
        video.videoHeight,
        facialMatrix,
        this._lastLatencyMs,
        this._latestOpticalQuality
      );

      if (this._status !== "running") {
        return;
      }

      this.noteFrameSuccess(performance.now());

      if (this._config.onTelemetry) {
        this._config.onTelemetry(telemetry);
      }
      if (this._config.onFrameTiming) {
        this._config.onFrameTiming({
          timestampMs: tStart,
          detectMs: this._lastLatencyMs,
          totalMs: performance.now() - tStart,
          hasFace,
        });
      }
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      if (this._processingHealth === "OK") {
        // Log the first failure of an episode only, not every frame.
        console.warn("[BrowserDetectionEngine] Process frame error:", error);
      }
      this.noteFrameFailure(error, performance.now());
    } finally {
      this._isProcessingFrame = false;
    }
  }

  public retrieveCurrentState(): DetectionTelemetry | null {
    return this._latestTelemetry;
  }

  public retrievePerformanceMetrics(): RuntimePerformanceMetrics {
    const avgLatency =
      this._latencySamples.length > 0
        ? this._latencySamples.reduce((a, b) => a + b, 0) / this._latencySamples.length
        : 0;
    const minLatency = this._latencySamples.length > 0 ? Math.min(...this._latencySamples) : 0;
    const maxLatency = this._latencySamples.length > 0 ? Math.max(...this._latencySamples) : 0;

    return {
      inferenceFps: this._currentInferenceFps,
      cameraFps: 30,
      averageInferenceLatencyMs: Number(avgLatency.toFixed(1)),
      minInferenceLatencyMs: Number(minLatency.toFixed(1)),
      maxInferenceLatencyMs: Number(maxLatency.toFixed(1)),
      totalFramesProcessed: this._totalFrames,
      droppedFrames: this._droppedFrames,
    };
  }

  public getSessionStatsSnapshot(): typeof this._sessionStats & SessionAggregatesSnapshot {
    return {
      ...this._sessionStats,
      ...this._aggregateAccumulator.snapshot(),
    };
  }

  public async flushOfflineQueue(): Promise<void> {
    await this._offlineQueue.flush();
  }

  public dispose(): void {
    this.stop();
    if (this._syncUnsubscribe) {
      this._syncUnsubscribe();
      this._syncUnsubscribe = null;
    }
    this._offlineQueue.dispose();
    this._featureExtractor.reset();
    this._confidenceEvaluator.reset();
    this._temporalAnalyzer.reset();
    this._decisionEngine.reset();
    this._alertStateManager.reset();
    this._calibrationEngine = null;
  }

  /**
   * Explicitly finalize the current Browser AI driving session exactly once
   * through OfflineEventQueue with a unique finalizeToken.
   */
  public queueSessionEnd(durationSec?: number): boolean {
    const code = this._sessionCode;
    if (!code || this._finalizedSessionCodes.has(code)) {
      return false;
    }
    this._finalizedSessionCodes.add(code);

    const stats = this._sessionStats;
    const frames = Math.max(1, stats.totalFrames);
    const elapsedFallbackSec =
      this._sessionStartWallMs !== null
        ? Math.max(1, Math.round((Date.now() - this._sessionStartWallMs) / 1000))
        : Math.max(1, Math.round(frames * (this._frameIntervalMs / 1000.0)));
    const resolvedDuration =
      durationSec !== undefined && Number.isFinite(durationSec) && durationSec > 0
        ? Math.round(durationSec)
        : elapsedFallbackSec;

    const finalizeToken = `fin_${code}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const aggregates = this._aggregateAccumulator.snapshot();

    this._offlineQueue.enqueueSessionEnd({
      sessionCode: code,
      ...(this._clientSessionId ? { clientSessionId: this._clientSessionId } : {}),
      finalizeToken,
      durationSeconds: resolvedDuration,
      averageFps: Number((stats.fpsSum / frames).toFixed(1)),
      averageLatencyMs: Number((stats.latencySum / frames).toFixed(1)),
      averagePerclosPct: Number((stats.perclosSum / frames).toFixed(2)),
      maxPerclosPct: Number(stats.maxPerclos.toFixed(2)),
      totalBlinks: stats.totalBlinks,
      averageBlinkRate: Number((stats.blinkRateSum / frames).toFixed(1)),
      normalFramesCount: stats.normalFramesCount,
      warningAlertsCount: stats.warningCount,
      criticalAlertsCount: stats.criticalCount,
      mirrorSuppressions: stats.mirrorSuppressions,
      attentionSeconds: aggregates.attentionSeconds,
      warningSeconds: aggregates.warningSeconds,
      criticalSeconds: aggregates.criticalSeconds,
      degradedSeconds: aggregates.degradedSeconds,
      yawnCount: aggregates.yawnCount,
      offRoadSeconds: aggregates.offRoadSeconds,
      avgQualityScore: aggregates.avgQualityScore,
    });

    this._sessionCode = null;
    this._clientSessionId = null;
    this._sessionStartWallMs = null;
    return true;
  }
}
