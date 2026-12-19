/**
 * DriveGuard — Feature-level session replay through the Browser AI decision pipeline.
 *
 * Recordings (Python `telemetry.csv` / `.jsonl`, Browser AI `Export .jsonl`) store per-frame
 * features (EAR per eye, head pose, MAR, zone, thresholds) but not face landmarks. This module
 * re-runs everything downstream of landmark geometry with the SAME classes the live engine uses:
 *
 *   isBinocularClosed -> BlinkKinematicsDetector -> PerclosCalculator (P80) -> YawnDetector
 *   -> SignalConfidenceEvaluator -> TemporalAnalyzer -> DecisionEngine -> AlertStateManager
 *
 * It follows `DriverFeatureExtractor` after G1: binocular closure with the reopen threshold,
 * PERCLOS counted against the P80 line, blink-threshold latching, and ocular viability via
 * `computeOcularTrackingViable`.
 *
 * Fidelity notes (state these in any write-up):
 *  - EAR, head pose, MAR and the pose zone are taken from the recording, not recomputed.
 *  - Recordings made after the G15 branch carry `ear_reopen_threshold` and `perclos_threshold`.
 *    For older recordings the reopen threshold is closure + 0.035 and the P80 line is estimated
 *    from the session's own open-eye EAR median with the population closed fraction (0.75).
 *
 * Used by scripts/evaluate-study.ts (G2 / G11) and scripts/analyze-browser-recording.ts.
 */

import {
  AlertStateManager,
  type AlertTransition,
  type ManagedAlertState,
} from "../../lib/ai/alert-state-manager";
import { BlinkKinematicsDetector } from "../../lib/ai/blink-detector";
import { SignalConfidenceEvaluator } from "../../lib/ai/confidence";
import { DecisionEngine, type SensitivityLevel } from "../../lib/ai/decision-engine";
import { isBinocularClosed } from "../../lib/ai/ear";
import { YawnDetector } from "../../lib/ai/mar";
import {
  computePerclosP80Threshold,
  PerclosCalculator,
  POPULATION_CLOSED_FRACTION,
} from "../../lib/ai/perclos";
import { computeOcularTrackingViable, TemporalAnalyzer } from "../../lib/ai/temporal-analyzer";
import {
  BlinkState,
  type DriverFeatures,
  type DrowsinessState,
  type NormalizedLandmark,
  PoseZone,
} from "../../lib/ai/types";
import type { OpticalFrameQuality } from "../../types/camera";

/** Per-frame recording fields used by the replay (subset of the recorder schemas). */
export interface ReplayInputRow {
  timestamp_ms: number;
  face_detected: boolean;
  presence_confidence?: number | null;
  pose_zone?: string | null;
  pitch_deg?: number | null;
  yaw_deg?: number | null;
  roll_deg?: number | null;
  rel_pitch_deg?: number | null;
  rel_yaw_deg?: number | null;
  rel_roll_deg?: number | null;
  ear_left?: number | null;
  ear_right?: number | null;
  ear_weighted?: number | null;
  ear_compensated?: number | null;
  ear_closure_threshold?: number | null;
  ear_reopen_threshold?: number | null;
  perclos_threshold?: number | null;
  is_geometric_valid?: boolean | null;
  mar?: number | null;
  luminance?: number | null;
  blur_variance?: number | null;
}

export type DecisionOverrides = NonNullable<ConstructorParameters<typeof DecisionEngine>[0]>;

export interface ReplayConfig {
  /** Sensitivity preset (decision thresholds). */
  sensitivity: SensitivityLevel;
  /**
   * "calibrated": use the recorded per-zone personalised thresholds (the live behaviour).
   * "fixed": non-personalised baseline — one closure threshold for everyone and every zone,
   *          PERCLOS counted against that same threshold (no P80 line).
   */
  thresholdMode: "calibrated" | "fixed";
  /** Closure threshold for "fixed" mode (default 0.20, the common literature value). */
  fixedClosureThreshold?: number;
  /** Multiplier on the calibrated closure threshold (G11 sensitivity sweep; default 1). */
  closureThresholdScale?: number;
  /** Optional overrides of individual DecisionEngine thresholds (G11 sweep). */
  decisionOverrides?: Partial<DecisionOverrides>;
}

export interface ReplayFrame {
  timestampMs: number;
  hasFace: boolean;
  isCalibratedFrame: boolean;
  closureThreshold: number;
  isClosed: boolean;
  activeClosureMs: number;
  perclosPct: number;
  perclosReliable: boolean;
  poseZone: string;
  decisionState: DrowsinessState;
  alertState: ManagedAlertState;
  reasonCode: string | null;
}

export interface ReplayResult {
  config: ReplayConfig;
  frames: ReplayFrame[];
  transitions: AlertTransition[];
  totalBlinks: number;
  totalYawns: number;
  /** Frames where the recording had no usable calibrated threshold ("calibrated" mode only). */
  uncalibratedFrames: number;
  /** How the P80 line was obtained ("recorded" | "estimated" | "fixed"). */
  perclosLineSource: "recorded" | "estimated" | "fixed";
  /** Estimated open-eye EAR median (only when the P80 line had to be estimated). */
  estimatedOpenEarMedian: number | null;
}

export const DEFAULT_FIXED_CLOSURE_THRESHOLD = 0.2;
/** Blink detector default reopen hysteresis (lib/ai/blink-detector.ts). */
export const DEFAULT_REOPEN_GAP = 0.035;

export function makeMarLandmarks(targetMar: number): NormalizedLandmark[] {
  const arr: NormalizedLandmark[] = new Array(405);
  const zero: NormalizedLandmark = { x: 0, y: 0, z: 0 };
  for (let i = 0; i < arr.length; i++) arr[i] = zero;
  arr[61] = { x: 100, y: 200, z: 0 };
  arr[291] = { x: 200, y: 200, z: 0 };
  const v = Math.max(0, targetMar) * 100;
  arr[13] = { x: 150, y: 200 - v / 2, z: 0 };
  arr[14] = { x: 150, y: 200 + v / 2, z: 0 };
  arr[81] = { x: 130, y: 200 - v / 2, z: 0 };
  arr[178] = { x: 130, y: 200 + v / 2, z: 0 };
  arr[311] = { x: 170, y: 200 - v / 2, z: 0 };
  arr[402] = { x: 170, y: 200 + v / 2, z: 0 };
  return arr;
}

export function toPoseZone(z?: string | null): PoseZone {
  switch (z) {
    case "CENTER":
      return PoseZone.CENTER;
    case "LEFT_MIRROR":
      return PoseZone.LEFT_MIRROR;
    case "RIGHT_MIRROR":
      return PoseZone.RIGHT_MIRROR;
    case "DASHBOARD":
      return PoseZone.DASHBOARD;
    case "OUT_OF_BOUNDS":
      return PoseZone.OUT_OF_BOUNDS;
    default:
      return PoseZone.UNKNOWN;
  }
}

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function num(v: number | null | undefined, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function qualityFromRow(r: ReplayInputRow): OpticalFrameQuality | null {
  if (typeof r.luminance !== "number" || typeof r.blur_variance !== "number") return null;
  return {
    meanLuminance: r.luminance,
    blurVarianceScore: r.blur_variance,
    lightingCondition: "OPTIMAL",
    blurCondition: "SHARP",
    overallQuality: "ACCEPTABLE",
    reasonCodes: [],
  };
}

/**
 * Estimate the open-eye EAR median for old recordings without `perclos_threshold`:
 * median weighted EAR over valid CENTER frames clearly above the recorded closure threshold.
 */
export function estimateOpenEarMedian(rows: ReplayInputRow[]): number | null {
  const open: number[] = [];
  for (const r of rows) {
    if (!r.face_detected || r.is_geometric_valid === false) continue;
    if (r.pose_zone && r.pose_zone !== "CENTER") continue;
    const thr = num(r.ear_closure_threshold, 0);
    const ear = num(r.ear_weighted, NaN);
    if (thr > 0 && Number.isFinite(ear) && ear > thr + DEFAULT_REOPEN_GAP) open.push(ear);
  }
  return median(open);
}

export function replaySession(rows: ReplayInputRow[], config: ReplayConfig): ReplayResult {
  const fixedThr = config.fixedClosureThreshold ?? DEFAULT_FIXED_CLOSURE_THRESHOLD;
  const scale = config.closureThresholdScale ?? 1.0;
  const isFixed = config.thresholdMode === "fixed";

  const hasRecordedP80 = rows.some(
    (r) => typeof r.perclos_threshold === "number" && r.perclos_threshold > 0
  );
  const estimatedOpen = !isFixed && !hasRecordedP80 ? estimateOpenEarMedian(rows) : null;
  const estimatedP80 =
    estimatedOpen !== null
      ? computePerclosP80Threshold(
          estimatedOpen,
          Number.POSITIVE_INFINITY,
          POPULATION_CLOSED_FRACTION
        )
      : null;
  const perclosLineSource: ReplayResult["perclosLineSource"] = isFixed
    ? "fixed"
    : hasRecordedP80
      ? "recorded"
      : "estimated";

  const blinkDetector = new BlinkKinematicsDetector();
  const perclosCalc = new PerclosCalculator();
  const yawnDetector = new YawnDetector();
  const confidenceEvaluator = new SignalConfidenceEvaluator();
  const temporalAnalyzer = new TemporalAnalyzer();
  const decisionEngine = new DecisionEngine({
    sensitivityLevel: config.sensitivity,
    mirrorSuppressionEnabled: true,
    ...(config.decisionOverrides ?? {}),
  });
  const alertManager = new AlertStateManager();

  let activeThr: { closure: number; reopen: number } | null = null;
  let uncalibratedFrames = 0;
  let totalBlinks = 0;
  let totalYawns = 0;
  const frames: ReplayFrame[] = [];
  const transitions: AlertTransition[] = [];

  for (const r of rows) {
    const ts = r.timestamp_ms;
    const hasFace = Boolean(r.face_detected);
    const geomValid = hasFace && r.is_geometric_valid !== false;

    // 1. Thresholds for this frame
    const recThr = num(r.ear_closure_threshold, 0);
    const isCalibratedFrame = isFixed || recThr > 0;
    if (!isCalibratedFrame) uncalibratedFrames++;

    let closure: number;
    let reopen: number;
    let perclosLine: number;
    if (isFixed) {
      closure = fixedThr;
      reopen = fixedThr + DEFAULT_REOPEN_GAP;
      perclosLine = fixedThr;
    } else {
      const recReopen = num(r.ear_reopen_threshold, 0);
      const gap = recReopen > recThr ? recReopen - recThr : DEFAULT_REOPEN_GAP;
      closure = (recThr > 0 ? recThr : DEFAULT_FIXED_CLOSURE_THRESHOLD) * scale;
      reopen = closure + gap;
      const p80 = hasRecordedP80 ? num(r.perclos_threshold, closure) : (estimatedP80 ?? closure);
      perclosLine = Math.min(closure, p80);
    }

    // 2. Blink-threshold latching (never change thresholds during an in-flight blink)
    const inFlight =
      blinkDetector.state !== BlinkState.OPEN && blinkDetector.state !== BlinkState.UNCERTAIN_GAP;
    if (!inFlight || activeThr === null) {
      if (!activeThr || activeThr.closure !== closure || activeThr.reopen !== reopen) {
        activeThr = { closure, reopen };
        blinkDetector.updateThresholds(closure, reopen);
      }
    }
    const effClosure = activeThr.closure;
    const effReopen = activeThr.reopen;

    // 3. EAR features (recorded values; closure decided with the live G1 rule)
    const earL = num(r.ear_left, 0);
    const earR = num(r.ear_right, 0);
    const earW = num(r.ear_weighted, (earL + earR) / 2);
    const earC = num(r.ear_compensated, earW);
    const ocularAllowed = isCalibratedFrame;
    const earValid = geomValid && ocularAllowed;
    const isClosed = earValid ? isBinocularClosed(earL, earR, earW, effClosure, effReopen) : false;

    // 4. Blink kinematics
    const blink = blinkDetector.update(earL, earR, earW, ts, earValid, earC, earValid, earValid);

    // 5. PERCLOS (P80 line, or the fixed threshold in baseline mode)
    const perclos = perclosCalc.update(
      ts,
      earValid ? earW < perclosLine : null,
      hasFace && ocularAllowed,
      earValid
    );

    // 6. Yawn
    const zone = hasFace ? toPoseZone(r.pose_zone) : PoseZone.UNKNOWN;
    const lookingAway = zone !== PoseZone.CENTER && zone !== PoseZone.UNKNOWN;
    const mar = yawnDetector.update(
      hasFace ? makeMarLandmarks(num(r.mar, 0)) : [],
      ts,
      1.0,
      hasFace,
      true,
      lookingAway
    );

    const features: DriverFeatures = {
      timestampMs: ts,
      hasFace,
      ear: {
        leftEar: earL,
        rightEar: earR,
        weightedEar: earW,
        compensatedEar: earC,
        closureThreshold: effClosure,
        isLeftClosed: earValid && earL < effClosure,
        isRightClosed: earValid && earR < effClosure,
        isClosed,
        isValid: earValid,
        rawEar: (earL + earR) / 2,
        isLeftValid: earValid,
        isRightValid: earValid,
        isGeometricValid: geomValid,
      },
      headPose: {
        pitchDeg: num(r.pitch_deg, 0),
        yawDeg: num(r.yaw_deg, 0),
        rollDeg: num(r.roll_deg, 0),
        relPitchDeg: num(r.rel_pitch_deg, 0),
        relYawDeg: num(r.rel_yaw_deg, 0),
        relRollDeg: num(r.rel_roll_deg, 0),
        zone,
        isLookingAway: lookingAway,
        isValid: hasFace,
        rotMat: null,
      },
      blink,
      perclos,
      mar,
      summaryText: "",
    };

    // 7. Confidence, temporal analysis, decision, alert management (live classes)
    const quality = qualityFromRow(r);
    const confidence = confidenceEvaluator.evaluate(features, quality, {
      isCalibrated: isCalibratedFrame,
      isCalibrating: false,
    });
    const isOpticalViable = hasFace && (!quality || quality.overallQuality !== "SEVERELY_DEGRADED");
    const ocularViable = computeOcularTrackingViable(
      features,
      confidence.ocularViable,
      isCalibratedFrame,
      isOpticalViable
    );
    const temporal = temporalAnalyzer.update(features, confidence.isReliable, ocularViable);
    const decision = decisionEngine.evaluate(temporal, confidence);
    const transition = alertManager.update(decision, temporal);
    if (transition) transitions.push(transition);
    totalBlinks = blink.totalBlinkCount;
    totalYawns = mar.totalYawnCount;

    frames.push({
      timestampMs: ts,
      hasFace,
      isCalibratedFrame,
      closureThreshold: effClosure,
      isClosed,
      activeClosureMs: temporal.activeClosureDurationMs,
      perclosPct: perclos.perclosPct,
      perclosReliable: perclos.isReliable,
      poseZone: String(zone),
      decisionState: decision.state,
      alertState: alertManager.currentState,
      reasonCode: decision.primaryReason ? String(decision.primaryReason.code) : null,
    });
  }

  return {
    config,
    frames,
    transitions,
    totalBlinks,
    totalYawns,
    uncalibratedFrames,
    perclosLineSource,
    estimatedOpenEarMedian: estimatedOpen,
  };
}
