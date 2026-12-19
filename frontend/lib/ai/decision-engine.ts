/**
 * DriveGuard — Deterministic Multi-Indicator Decision Engine with Hysteresis in TypeScript.
 *
 * Direct, verified port of backend/app/intelligence/decision_engine.py.
 * Computes:
 * - 5-level deterministic state machine:
 *     NORMAL (0) -> ATTENTION (1) -> DROWSINESS_WARNING (2) -> CRITICAL_WARNING (3) / INSUFFICIENT_DATA (-1)
 * - Strict safety-critical urgency prioritization
 * - Fully explainable reason codes with metric values and safety thresholds
 * - Asymmetric recovery cooldown hysteresis (escalations are immediate; de-escalations require sustained recovery)
 * - Two-timer alert lifecycle: state machine timer and alert resolution cooldown timer
 */

import {
  BlinkClassification,
  type DecisionResult,
  DrowsinessState,
  type ExplainableReason,
  OperationalState,
  ReasonCode,
  type TemporalMetrics,
} from "./types";

export type SensitivityLevel = "RELAXED" | "STANDARD" | "HIGH";

export interface SensitivityPreset {
  sustainedClosureThresholdMs: number;
  extendedClosureThresholdMs: number;
  perclosAttentionThresholdPct: number;
  perclosWarningThresholdPct: number;
  severePerclosThresholdPct: number;
  prolongedBlinkThresholdMs: number;
  offRoadDistractionLimitMs: number;
  mirrorZoneDistractionLimitMs: number;
  recoveryCriticalMs: number;
  recoveryWarningMs: number;
  recoveryAttentionMs: number;
}

/**
 * Canonical Sensitivity Presets (Decision C / Section 2.4).
 * Exact 1:1 mirror of backend/app/intelligence/decision_engine.py SENSITIVITY_PRESETS.
 * Invariant: Sensitivity modifies ONLY DecisionEngine escalation thresholds;
 * raw physiological features (EAR, MAR, PERCLOS, Head Pose) remain 100% invariant.
 */
export const SENSITIVITY_PRESETS: Record<SensitivityLevel, SensitivityPreset> = {
  HIGH: {
    sustainedClosureThresholdMs: 1200.0,
    extendedClosureThresholdMs: 400.0,
    perclosAttentionThresholdPct: 6.0,
    perclosWarningThresholdPct: 12.0,
    severePerclosThresholdPct: 25.0,
    prolongedBlinkThresholdMs: 420.0,
    offRoadDistractionLimitMs: 2500.0,
    mirrorZoneDistractionLimitMs: 4000.0,
    recoveryCriticalMs: 2000.0,
    recoveryWarningMs: 1500.0,
    recoveryAttentionMs: 1000.0,
  },
  STANDARD: {
    sustainedClosureThresholdMs: 1500.0,
    extendedClosureThresholdMs: 500.0,
    perclosAttentionThresholdPct: 8.0,
    perclosWarningThresholdPct: 15.0,
    severePerclosThresholdPct: 30.0,
    prolongedBlinkThresholdMs: 500.0,
    offRoadDistractionLimitMs: 3500.0,
    mirrorZoneDistractionLimitMs: 5000.0,
    recoveryCriticalMs: 2000.0,
    recoveryWarningMs: 1500.0,
    recoveryAttentionMs: 1000.0,
  },
  RELAXED: {
    sustainedClosureThresholdMs: 1800.0,
    extendedClosureThresholdMs: 600.0,
    perclosAttentionThresholdPct: 10.0,
    perclosWarningThresholdPct: 20.0,
    severePerclosThresholdPct: 35.0,
    prolongedBlinkThresholdMs: 580.0,
    offRoadDistractionLimitMs: 4000.0,
    mirrorZoneDistractionLimitMs: 6000.0,
    recoveryCriticalMs: 2000.0,
    recoveryWarningMs: 1500.0,
    recoveryAttentionMs: 1000.0,
  },
};

export function normalizeSensitivityLevel(level?: string | null): SensitivityLevel {
  if (!level) return "STANDARD";
  const upper = String(level).trim().toUpperCase();
  if (upper === "HIGH" || upper === "STANDARD" || upper === "RELAXED") {
    return upper;
  }
  return "STANDARD";
}

export interface ConfidenceAssessment {
  overallConfidence: number;
  ocularViable: boolean;
  headPoseViable: boolean;
  yawnViable: boolean;
  isReliable: boolean;
  isOcularAvailable?: boolean | null;
  isCalibrated?: boolean;
  isCalibrating?: boolean;
}

export class DecisionEngine {
  public static readonly OCULAR_REASON_CODES = new Set<ReasonCode>([
    ReasonCode.SUSTAINED_EYE_CLOSURE,
    ReasonCode.NODDING_MICROSLEEP,
    ReasonCode.SEVERE_PERCLOS_CRISIS,
    ReasonCode.PERCLOS_ELEVATED,
    ReasonCode.PROLONGED_BLINK,
    ReasonCode.EXTENDED_CLOSURE,
    ReasonCode.MILD_PERCLOS,
  ]);

  public static readonly SEVERITY_MAP: Record<DrowsinessState, number> = {
    [DrowsinessState.NORMAL]: 0,
    [DrowsinessState.ATTENTION]: 1,
    [DrowsinessState.DROWSINESS_WARNING]: 2,
    [DrowsinessState.CRITICAL_WARNING]: 3,
    [DrowsinessState.INSUFFICIENT_DATA]: -1,
  };

  public sensitivityLevel: SensitivityLevel;
  public mirrorSuppressionEnabled: boolean;

  public sustainedClosureThresholdMs: number;
  public extendedClosureThresholdMs: number;
  public perclosWarningThresholdPct: number;
  public perclosAttentionThresholdPct: number;
  public severePerclosThresholdPct: number;
  public prolongedBlinkThresholdMs: number;
  public offRoadDistractionLimitMs: number;
  // Fix 13: longer dwell limit while the head is in a mirror zone (replaces suppression).
  public mirrorZoneDistractionLimitMs: number;
  // Prolonged-blink rule: at least N PROLONGED blinks that are at least this fraction of all blinks.
  public prolongedBlinkMinCount: number;
  public prolongedBlinkMinFraction: number;
  // Fix 2: generic face-loss escalation (null disables).
  public faceLossAttentionMs: number | null;
  public faceLossWarningMs: number | null;

  public recoveryCriticalMs: number;
  public recoveryWarningMs: number;
  public recoveryAttentionMs: number;
  public faceLossGraceMs: number;
  public sensorUnreliableGraceMs: number;
  public maxSamplingGapMs: number;
  public maxRecoveryInterruptionMs: number;

  // Active FSM State
  public currentState: DrowsinessState = DrowsinessState.NORMAL;
  public alertActive: boolean = false;

  private _recoveryStartTsMs: number | null = null;
  private _recoveryCandidateSev: number | null = null;
  private _stableFaceStartTsMs: number | null = null;
  private _sensorUnreliableStartTsMs: number | null = null;
  // Start of the current interval with the face tracked but the eyes unmeasurable.
  private _ocularUnavailableStartTsMs: number | null = null;
  private _prevTsMs: number | null = null;

  // Alert Continuity
  private _unresolvedAlertState: DrowsinessState | null = null;
  private _historicalReason: ExplainableReason | null = null;
  private _lastElevatedReason: ExplainableReason | null = null;
  private _alertRecoveryStartTsMs: number | null = null;
  private _ocularElevatedActive: boolean = false;

  constructor(options?: {
    sensitivityLevel?: SensitivityLevel | string | null;
    mirrorSuppressionEnabled?: boolean;
    sustainedClosureThresholdMs?: number;
    extendedClosureThresholdMs?: number;
    perclosWarningThresholdPct?: number;
    perclosAttentionThresholdPct?: number;
    severePerclosThresholdPct?: number;
    prolongedBlinkThresholdMs?: number;
    offRoadDistractionLimitMs?: number;
    mirrorZoneDistractionLimitMs?: number;
    prolongedBlinkMinCount?: number;
    prolongedBlinkMinFraction?: number;
    faceLossAttentionMs?: number | null;
    faceLossWarningMs?: number | null;
    recoveryCriticalMs?: number;
    recoveryWarningMs?: number;
    recoveryAttentionMs?: number;
    faceLossGraceMs?: number;
    sensorUnreliableGraceMs?: number;
    maxSamplingGapMs?: number;
    maxRecoveryInterruptionMs?: number;
  }) {
    this.sensitivityLevel = normalizeSensitivityLevel(options?.sensitivityLevel);
    this.mirrorSuppressionEnabled = options?.mirrorSuppressionEnabled ?? true;
    const preset = SENSITIVITY_PRESETS[this.sensitivityLevel];

    this.sustainedClosureThresholdMs =
      options?.sustainedClosureThresholdMs ?? preset.sustainedClosureThresholdMs;
    this.extendedClosureThresholdMs =
      options?.extendedClosureThresholdMs ?? preset.extendedClosureThresholdMs;
    this.perclosWarningThresholdPct =
      options?.perclosWarningThresholdPct ?? preset.perclosWarningThresholdPct;
    this.perclosAttentionThresholdPct =
      options?.perclosAttentionThresholdPct ?? preset.perclosAttentionThresholdPct;
    this.severePerclosThresholdPct =
      options?.severePerclosThresholdPct ?? preset.severePerclosThresholdPct;
    this.prolongedBlinkThresholdMs =
      options?.prolongedBlinkThresholdMs ?? preset.prolongedBlinkThresholdMs;
    this.offRoadDistractionLimitMs =
      options?.offRoadDistractionLimitMs ?? preset.offRoadDistractionLimitMs;
    this.mirrorZoneDistractionLimitMs =
      options?.mirrorZoneDistractionLimitMs ?? preset.mirrorZoneDistractionLimitMs;
    this.prolongedBlinkMinCount = options?.prolongedBlinkMinCount ?? 3;
    this.prolongedBlinkMinFraction = options?.prolongedBlinkMinFraction ?? 0.3;
    this.faceLossAttentionMs =
      options?.faceLossAttentionMs === undefined ? 3000.0 : options.faceLossAttentionMs;
    this.faceLossWarningMs =
      options?.faceLossWarningMs === undefined ? 10000.0 : options.faceLossWarningMs;

    this.recoveryCriticalMs = options?.recoveryCriticalMs ?? preset.recoveryCriticalMs;
    this.recoveryWarningMs = options?.recoveryWarningMs ?? preset.recoveryWarningMs;
    this.recoveryAttentionMs = options?.recoveryAttentionMs ?? preset.recoveryAttentionMs;
    this.faceLossGraceMs = options?.faceLossGraceMs ?? 1000.0;
    this.sensorUnreliableGraceMs = options?.sensorUnreliableGraceMs ?? 1000.0;
    this.maxSamplingGapMs = options?.maxSamplingGapMs ?? 250.0;
    // E6: a frame gap above this is a camera freeze and restarts recovery; a shorter gap above
    // maxSamplingGapMs is a slow camera (e.g. < 4 FPS) and only credits maxSamplingGapMs.
    this.maxRecoveryInterruptionMs = Math.max(
      options?.maxRecoveryInterruptionMs ?? 1500.0,
      this.maxSamplingGapMs
    );
  }

  public applySensitivityPreset(level?: SensitivityLevel | string | null): SensitivityLevel {
    const normalized = normalizeSensitivityLevel(level);
    const preset = SENSITIVITY_PRESETS[normalized];
    this.sensitivityLevel = normalized;
    this.sustainedClosureThresholdMs = preset.sustainedClosureThresholdMs;
    this.extendedClosureThresholdMs = preset.extendedClosureThresholdMs;
    this.perclosAttentionThresholdPct = preset.perclosAttentionThresholdPct;
    this.perclosWarningThresholdPct = preset.perclosWarningThresholdPct;
    this.severePerclosThresholdPct = preset.severePerclosThresholdPct;
    this.prolongedBlinkThresholdMs = preset.prolongedBlinkThresholdMs;
    this.offRoadDistractionLimitMs = preset.offRoadDistractionLimitMs;
    this.mirrorZoneDistractionLimitMs = preset.mirrorZoneDistractionLimitMs;
    this.recoveryCriticalMs = preset.recoveryCriticalMs;
    this.recoveryWarningMs = preset.recoveryWarningMs;
    this.recoveryAttentionMs = preset.recoveryAttentionMs;
    return normalized;
  }

  public setMirrorSuppression(enabled: boolean): void {
    this.mirrorSuppressionEnabled = Boolean(enabled);
  }

  /**
   * Fix 2: decide whether a face-loss interval is hazardous rather than "insufficient data".
   * Returns [minimum candidate state, explanatory reason], or null to keep the legacy
   * grace-hold / INSUFFICIENT_DATA behaviour.
   * - Eyes closed when face was lost: closure keeps accumulating in the TemporalAnalyzer, so
   *   normal arbitration escalates; only the INSUFFICIENT_DATA early-exit is suppressed.
   * - Head dropped right before face loss (slump / reaching down): WARNING after grace.
   * - Generic prolonged face loss: ATTENTION, then WARNING.
   */
  private _evaluateFaceLossEscalation(
    metrics: TemporalMetrics
  ): [DrowsinessState, ExplainableReason] | null {
    const lostMs = metrics.faceLostDurationMs;
    if (metrics.faceLostWhileClosed) {
      return [
        DrowsinessState.NORMAL,
        {
          code: ReasonCode.FACE_LOST,
          message: "Face tracking lost while eyes were closed (suspected microsleep slump)",
          metricValue: lostMs,
          threshold: 0.0,
        },
      ];
    }
    if (metrics.faceLostAfterHeadDrop && lostMs >= this.faceLossGraceMs) {
      return [
        DrowsinessState.DROWSINESS_WARNING,
        {
          code: ReasonCode.SUSPECTED_HEAD_SLUMP,
          message: `Head dropped and face left the camera view for ${lostMs.toFixed(0)}ms`,
          metricValue: lostMs,
          threshold: this.faceLossGraceMs,
        },
      ];
    }
    if (this.faceLossWarningMs !== null && lostMs >= this.faceLossWarningMs) {
      return [
        DrowsinessState.DROWSINESS_WARNING,
        {
          code: ReasonCode.FACE_LOST,
          message: `Driver not visible for ${(lostMs / 1000.0).toFixed(1)}s while monitoring`,
          metricValue: lostMs,
          threshold: this.faceLossWarningMs,
        },
      ];
    }
    if (this.faceLossAttentionMs !== null && lostMs >= this.faceLossAttentionMs) {
      return [
        DrowsinessState.ATTENTION,
        {
          code: ReasonCode.FACE_LOST,
          message: `Driver not visible for ${(lostMs / 1000.0).toFixed(1)}s - check camera / posture`,
          metricValue: lostMs,
          threshold: this.faceLossAttentionMs,
        },
      ];
    }
    return null;
  }

  public evaluate(metrics: TemporalMetrics, confidence?: ConfidenceAssessment): DecisionResult {
    const tsMs = metrics.timestampMs;
    const reasons: ExplainableReason[] = [];

    const conf: ConfidenceAssessment = confidence ?? {
      overallConfidence: 0.9,
      ocularViable: true,
      headPoseViable: true,
      yawnViable: true,
      isReliable: true,
      isOcularAvailable: true,
      isCalibrated: true,
      isCalibrating: false,
    };

    // Monotonic timestamp validation
    if (!Number.isFinite(tsMs) || tsMs < 0.0) {
      return this._buildResult(
        this._prevTsMs || 0.0,
        this.currentState,
        [],
        null,
        false,
        false,
        conf.isCalibrated === false
          ? OperationalState.CALIBRATION_REQUIRED
          : OperationalState.MONITORING_ACTIVE
      );
    }

    if (this._prevTsMs !== null) {
      const dtMs = tsMs - this._prevTsMs;
      if (dtMs <= 0.0) {
        return this._buildResult(
          this._prevTsMs,
          this.currentState,
          [],
          null,
          false,
          false,
          conf.isCalibrated === false
            ? OperationalState.CALIBRATION_REQUIRED
            : OperationalState.MONITORING_ACTIVE
        );
      }
      if (dtMs > this.maxRecoveryInterruptionMs) {
        // Camera freeze: cancel in-flight recovery (unobserved time is never credited)
        this._recoveryStartTsMs = null;
        this._recoveryCandidateSev = null;
        this._alertRecoveryStartTsMs = null;
      } else if (dtMs > this.maxSamplingGapMs) {
        // E6: slow camera. Resetting here made recovery restart on every frame below
        // ~4 FPS, so alerts never cleared. Keep the timers but credit at most
        // maxSamplingGapMs of this interval: recovery is never faster than at full rate.
        const uncreditedMs = dtMs - this.maxSamplingGapMs;
        if (this._recoveryStartTsMs !== null) this._recoveryStartTsMs += uncreditedMs;
        if (this._alertRecoveryStartTsMs !== null) this._alertRecoveryStartTsMs += uncreditedMs;
      }
    }

    this._prevTsMs = tsMs;

    // Eyes unmeasurable while the face is tracked: TemporalAnalyzer reports isEyeClosed=null
    // (it already ignores blink-timing gaps when EAR itself is valid).
    const isOcularUnavailable =
      conf.isCalibrated !== false &&
      conf.isCalibrating !== true &&
      metrics.hasFace &&
      metrics.isEyeClosed === null;
    let ocularUnavailableMs = 0.0;
    if (isOcularUnavailable) {
      if (this._ocularUnavailableStartTsMs === null) {
        this._ocularUnavailableStartTsMs = tsMs;
      }
      ocularUnavailableMs = tsMs - this._ocularUnavailableStartTsMs;
    } else {
      this._ocularUnavailableStartTsMs = null;
    }

    // STEP 0: Strict Operational Calibration Gate (Decision 2)
    // Never emit NORMAL when calibration is in progress or missing/infeasible.
    if (conf.isCalibrating === true) {
      this._recoveryStartTsMs = null;
      this._recoveryCandidateSev = null;
      this._alertRecoveryStartTsMs = null;
      const primary: ExplainableReason = {
        code: ReasonCode.CALIBRATION_IN_PROGRESS,
        message: "Guided 4-Zone baseline calibration is in progress",
      };
      this.currentState = DrowsinessState.INSUFFICIENT_DATA;
      return this._buildResult(
        tsMs,
        DrowsinessState.INSUFFICIENT_DATA,
        [primary],
        primary,
        false,
        false,
        OperationalState.CALIBRATING
      );
    }

    if (conf.isCalibrated === false) {
      this._stableFaceStartTsMs = null;
      this._recoveryStartTsMs = null;
      this._recoveryCandidateSev = null;
      this._alertRecoveryStartTsMs = null;
      this.alertActive = false;
      this._unresolvedAlertState = null;
      this._historicalReason = null;
      const primary: ExplainableReason = {
        code: ReasonCode.CALIBRATION_REQUIRED,
        message:
          "Personalised 4-Zone calibration is required before drowsiness monitoring activates",
      };
      this.currentState = DrowsinessState.INSUFFICIENT_DATA;
      return this._buildResult(
        tsMs,
        DrowsinessState.INSUFFICIENT_DATA,
        [primary],
        primary,
        false,
        false,
        OperationalState.CALIBRATION_REQUIRED
      );
    }

    // STEP 1: Sensor & Face Viability Evaluation
    const isFaceLost = !metrics.hasFace;
    const isProlongedFaceLoss = isFaceLost && metrics.faceLostDurationMs >= this.faceLossGraceMs;

    const isPrimaryViable = conf.headPoseViable || conf.ocularViable;
    let isProlongedSensorFault = false;
    let isSensorUnreliable = false;
    let sensorUnreliableDurationMs = 0.0;

    if (!isFaceLost && !isPrimaryViable) {
      if (this._sensorUnreliableStartTsMs === null) {
        this._sensorUnreliableStartTsMs = tsMs;
      }
      sensorUnreliableDurationMs = tsMs - this._sensorUnreliableStartTsMs;
      isProlongedSensorFault = sensorUnreliableDurationMs >= this.sensorUnreliableGraceMs;
      isSensorUnreliable = true;
    } else {
      this._sensorUnreliableStartTsMs = null;
    }

    const faceLossEscalation = isFaceLost ? this._evaluateFaceLossEscalation(metrics) : null;

    if (faceLossEscalation === null && (isProlongedFaceLoss || isProlongedSensorFault)) {
      this._stableFaceStartTsMs = null;
      this._recoveryStartTsMs = null;
      this._recoveryCandidateSev = null;
      this._alertRecoveryStartTsMs = null;
      const candidateState = DrowsinessState.INSUFFICIENT_DATA;
      const primary: ExplainableReason = {
        code: isProlongedFaceLoss ? ReasonCode.FACE_LOST : ReasonCode.SENSOR_DEGRADED,
        message: isProlongedFaceLoss
          ? `Driver face not detected for ${metrics.faceLostDurationMs.toFixed(0)}ms`
          : `Sensor reliability degraded for ${sensorUnreliableDurationMs.toFixed(0)}ms`,
        metricValue: isProlongedFaceLoss ? metrics.faceLostDurationMs : conf.overallConfidence,
        threshold: isProlongedFaceLoss ? this.faceLossGraceMs : 0.5,
      };
      reasons.push(primary);
      this.currentState = candidateState;
      return this._buildResult(
        tsMs,
        candidateState,
        reasons,
        primary,
        false,
        false,
        OperationalState.DEGRADED
      );
    }

    if (faceLossEscalation === null && (isFaceLost || isSensorUnreliable)) {
      this._recoveryStartTsMs = null;
      this._recoveryCandidateSev = null;
      this._alertRecoveryStartTsMs = null;
      const code = isFaceLost ? ReasonCode.FACE_LOST : ReasonCode.SENSOR_DEGRADED;
      const dur = isFaceLost ? metrics.faceLostDurationMs : sensorUnreliableDurationMs;
      const limit = isFaceLost ? this.faceLossGraceMs : this.sensorUnreliableGraceMs;
      const primary: ExplainableReason = {
        code,
        message: isFaceLost
          ? `Face loss grace period active (${dur.toFixed(0)}ms)`
          : `Sensor degradation grace period active (${dur.toFixed(0)}ms)`,
        metricValue: dur,
        threshold: limit,
      };
      return this._buildResult(
        tsMs,
        this.currentState,
        [primary],
        primary,
        false,
        false,
        OperationalState.DEGRADED
      );
    }

    if (faceLossEscalation !== null) {
      // Verified observation is interrupted: no recovery timers may run.
      this._stableFaceStartTsMs = null;
      this._alertRecoveryStartTsMs = null;
    }

    if (this._stableFaceStartTsMs === null && !isFaceLost) {
      this._stableFaceStartTsMs = tsMs;
    }

    // STEP 2: Candidate State Arbitration (Highest Severity First)
    let candidateState = DrowsinessState.NORMAL;

    // Tier 3: CRITICAL_WARNING
    if (metrics.activeClosureDurationMs >= this.sustainedClosureThresholdMs) {
      candidateState = DrowsinessState.CRITICAL_WARNING;
      reasons.push({
        code: ReasonCode.SUSTAINED_EYE_CLOSURE,
        message: `Continuous eye closure of ${metrics.activeClosureDurationMs.toFixed(0)}ms exceeds safety limit`,
        metricValue: metrics.activeClosureDurationMs,
        threshold: this.sustainedClosureThresholdMs,
      });
    }

    if (metrics.isNoddingMicrosleep) {
      candidateState = DrowsinessState.CRITICAL_WARNING;
      const noddingThresholdMs = metrics.activeClosureDurationMs < 800.0 ? 500.0 : 800.0;
      reasons.push({
        code: ReasonCode.NODDING_MICROSLEEP,
        message: "Head nodding slump detected during active eye closure",
        metricValue: metrics.activeClosureDurationMs,
        threshold: noddingThresholdMs,
      });
    }

    if (metrics.perclosIsReliable && metrics.perclosPct >= this.severePerclosThresholdPct) {
      candidateState = DrowsinessState.CRITICAL_WARNING;
      reasons.push({
        code: ReasonCode.SEVERE_PERCLOS_CRISIS,
        message: `Critical PERCLOS accumulation of ${metrics.perclosPct.toFixed(1)}% exceeds emergency limit`,
        metricValue: metrics.perclosPct,
        threshold: this.severePerclosThresholdPct,
      });
    }

    // Tier 2: DROWSINESS_WARNING
    if (candidateState !== DrowsinessState.CRITICAL_WARNING) {
      if (metrics.perclosIsReliable && metrics.perclosPct >= this.perclosWarningThresholdPct) {
        candidateState = DrowsinessState.DROWSINESS_WARNING;
        reasons.push({
          code: ReasonCode.PERCLOS_ELEVATED,
          message: `Rolling 60s PERCLOS of ${metrics.perclosPct.toFixed(1)}% indicates driver drowsiness`,
          metricValue: metrics.perclosPct,
          threshold: this.perclosWarningThresholdPct,
        });
      }

      const prolongedN = metrics.prolongedOnlyCount60s ?? metrics.prolongedBlinkCount60s;
      const prolongedFrac = metrics.blinkCount60s > 0 ? prolongedN / metrics.blinkCount60s : 0.0;
      // Mean-duration path over non-microsleep blinks (microsleeps have their own rules).
      let shortN = metrics.blinkCountExclMicrosleep60s;
      let shortMean = metrics.meanBlinkDurationExclMicrosleepMs60s;
      if (
        shortN === undefined ||
        shortN === null ||
        shortMean === undefined ||
        shortMean === null
      ) {
        shortN = metrics.blinkCount60s;
        shortMean = metrics.meanBlinkDurationMs60s;
      }
      if (
        (prolongedN >= this.prolongedBlinkMinCount &&
          prolongedFrac >= this.prolongedBlinkMinFraction) ||
        (shortMean >= this.prolongedBlinkThresholdMs && shortN >= 3)
      ) {
        candidateState = DrowsinessState.DROWSINESS_WARNING;
        reasons.push({
          code: ReasonCode.PROLONGED_BLINK,
          message: `Sluggish blink kinematics (${prolongedN}/${metrics.blinkCount60s} prolonged blinks, mean ${shortMean.toFixed(0)}ms excl. microsleeps)`,
          metricValue: shortMean,
          threshold: this.prolongedBlinkThresholdMs,
        });
      }

      if (
        metrics.yawnCount60s >= 2 &&
        ((metrics.perclosIsReliable && metrics.perclosPct >= this.perclosAttentionThresholdPct) ||
          metrics.prolongedBlinkCount60s >= 1)
      ) {
        candidateState = DrowsinessState.DROWSINESS_WARNING;
        reasons.push({
          code: ReasonCode.FREQUENT_YAWNING,
          message: `Repeated yawns (${metrics.yawnCount60s} in 60s) combined with fatigue kinematics`,
          metricValue: metrics.yawnCount60s,
          threshold: 2.0,
        });
      }

      // Fix 13: in a mirror zone the dwell limit is longer instead of suppressed.
      const inMirrorZone = Boolean(this.mirrorSuppressionEnabled && metrics.isInMirrorZone);
      const distractionLimitMs = inMirrorZone
        ? Math.max(this.mirrorZoneDistractionLimitMs, this.offRoadDistractionLimitMs)
        : this.offRoadDistractionLimitMs;
      if (metrics.activeOffRoadDwellMs >= distractionLimitMs) {
        candidateState = DrowsinessState.DROWSINESS_WARNING;
        reasons.push({
          code: ReasonCode.PERSISTENT_DISTRACTION,
          message: `Off-road head orientation (gaze proxy) dwell of ${(metrics.activeOffRoadDwellMs / 1000.0).toFixed(1)}s exceeds ${inMirrorZone ? "mirror-zone " : ""}safety threshold`,
          metricValue: metrics.activeOffRoadDwellMs,
          threshold: distractionLimitMs,
        });
      }
    }

    // Tier 1: ATTENTION
    if (
      candidateState !== DrowsinessState.CRITICAL_WARNING &&
      candidateState !== DrowsinessState.DROWSINESS_WARNING
    ) {
      if (
        conf.headPoseViable &&
        !conf.ocularViable &&
        // Verified-open eyes are observable even when slow frames break blink timing.
        metrics.isEyeClosed !== false &&
        metrics.downwardDwellMs > 2000.0
      ) {
        candidateState = DrowsinessState.ATTENTION;
        reasons.push({
          code: ReasonCode.SUSPECTED_HEAD_SLUMP,
          message: `Sustained downward head slump (${metrics.downwardDwellMs.toFixed(0)}ms) with eyes unobservable`,
          metricValue: metrics.downwardDwellMs,
          threshold: 2000.0,
        });
      }

      if (metrics.activeClosureDurationMs >= this.extendedClosureThresholdMs) {
        candidateState = DrowsinessState.ATTENTION;
        reasons.push({
          code: ReasonCode.EXTENDED_CLOSURE,
          message: `Extended eye closure of ${metrics.activeClosureDurationMs.toFixed(0)}ms`,
          metricValue: metrics.activeClosureDurationMs,
          threshold: this.extendedClosureThresholdMs,
        });
      }

      const hasCompletedYawn = metrics.yawnCount30s >= 1;
      const hasActiveYawn = conf.yawnViable && metrics.activeYawnDurationMs >= 1500.0;
      if (hasCompletedYawn || hasActiveYawn) {
        candidateState = DrowsinessState.ATTENTION;
        reasons.push({
          code: ReasonCode.AUTHENTIC_YAWN,
          message: hasCompletedYawn
            ? "Authentic yawn detected"
            : `Sustained mouth opening (candidate yawn: ${metrics.activeYawnDurationMs.toFixed(0)}ms)`,
          metricValue: Math.max(metrics.activeYawnDurationMs, 1500.0),
          threshold: 1500.0,
        });
      }

      if (metrics.perclosIsReliable && metrics.perclosPct >= this.perclosAttentionThresholdPct) {
        candidateState = DrowsinessState.ATTENTION;
        reasons.push({
          code: ReasonCode.MILD_PERCLOS,
          message: `Mildly elevated PERCLOS of ${metrics.perclosPct.toFixed(1)}% indicates emerging fatigue`,
          metricValue: metrics.perclosPct,
          threshold: this.perclosAttentionThresholdPct,
        });
      }

      if (this.mirrorSuppressionEnabled && metrics.isMirrorCheckContext) {
        reasons.push({
          code: ReasonCode.MIRROR_CHECK_CONTEXT,
          message: "Normal driving mirror check",
          metricValue: metrics.activeOffRoadDwellMs,
          threshold: 3000.0,
        });
      } else if (metrics.isDashboardCheckContext) {
        reasons.push({
          code: ReasonCode.DASHBOARD_CHECK_CONTEXT,
          message: "Instrument cluster glance",
          metricValue: metrics.activeOffRoadDwellMs,
          threshold: 2000.0,
        });
      }
    }

    // Unmeasurable eyes: never claim normal eye metrics. Head-pose and yawn rules above still
    // run. Appended as context, not a drowsiness finding: an elevated reason or a mirror /
    // dashboard glance (which often explains the unreadable eyes) stays primary.
    if (isOcularUnavailable) {
      reasons.push({
        code: ReasonCode.OCULAR_UNAVAILABLE,
        message: "Eye measurements unavailable; head-pose and yawn monitoring only",
        metricValue: ocularUnavailableMs,
        threshold: this.sensorUnreliableGraceMs,
      });
    }

    if (metrics.isLowFrameRate) {
      const intervalMs = metrics.frameIntervalMs ?? 0.0;
      reasons.push({
        code: ReasonCode.LOW_FRAME_RATE,
        message: `Camera frame rate too low (${intervalMs.toFixed(0)}ms between frames); short blinks cannot be measured`,
        metricValue: intervalMs,
        threshold: this.maxSamplingGapMs,
      });
    }

    // Tier 0: NORMAL
    if (candidateState === DrowsinessState.NORMAL && reasons.length === 0) {
      reasons.push({
        code: ReasonCode.ALERT_NORMAL,
        message: "Driver alert; head orientation and eye metrics within nominal ranges",
      });
    }

    // Fix 2: merge face-loss escalation into the arbitrated candidate.
    let mergedReasons = reasons;
    if (faceLossEscalation !== null) {
      const [flState, flReason] = faceLossEscalation;
      mergedReasons = reasons.filter((r) => r.code !== ReasonCode.ALERT_NORMAL);
      if (DecisionEngine.SEVERITY_MAP[flState] > DecisionEngine.SEVERITY_MAP[candidateState]) {
        candidateState = flState;
        mergedReasons.unshift(flReason);
      } else {
        mergedReasons.push(flReason);
      }
      reasons.length = 0;
      reasons.push(...mergedReasons);
    }

    // STEP 3: Hysteresis and Persistence State Machine
    if (
      this.currentState === DrowsinessState.INSUFFICIENT_DATA &&
      this.alertActive &&
      this._unresolvedAlertState !== null
    ) {
      this.currentState = this._unresolvedAlertState;
    }

    const currentSev = DecisionEngine.SEVERITY_MAP[this.currentState];
    let candidateSev = DecisionEngine.SEVERITY_MAP[candidateState];
    if (faceLossEscalation !== null && candidateSev < currentSev) {
      // Never de-escalate while the driver cannot be observed.
      candidateState = this.currentState;
      candidateSev = currentSev;
    }
    const candidatePrimaryReason = reasons[0] || null;
    const candidateHasOcularReason = reasons.some((r) =>
      DecisionEngine.OCULAR_REASON_CODES.has(r.code)
    );

    if (candidateSev > 0 && candidatePrimaryReason !== null) {
      this._lastElevatedReason = candidatePrimaryReason;
    }

    // Alert Lifecycle initiation / escalation
    if (candidateSev >= 2) {
      if (!this.alertActive) {
        this.alertActive = true;
        this._unresolvedAlertState = candidateState;
        this._historicalReason = candidatePrimaryReason;
        this._alertRecoveryStartTsMs = null;
      } else {
        if (
          candidateState === DrowsinessState.CRITICAL_WARNING &&
          this._unresolvedAlertState === DrowsinessState.DROWSINESS_WARNING
        ) {
          this._unresolvedAlertState = DrowsinessState.CRITICAL_WARNING;
          this._historicalReason = candidatePrimaryReason;
        }
        this._alertRecoveryStartTsMs = null;
      }
    }

    // Case A: Escalation (Immediate)
    if (candidateSev > currentSev) {
      this.currentState = candidateState;
      this._recoveryStartTsMs = null;
      this._recoveryCandidateSev = null;
      if (candidateSev > 0 && candidateHasOcularReason) {
        this._ocularElevatedActive = true;
      } else if (candidateSev === 0) {
        this._ocularElevatedActive = false;
      }
    }
    // Case B: De-escalation (Requires Continuous Recovery Cooldown)
    else if (candidateSev < currentSev) {
      // E6: eyes the temporal analyzer verified open (from a valid EAR) are observed, even when
      // blink *timing* has a sampling gap; otherwise below ~4 FPS an eye-closure alert could
      // never de-escalate.
      const ocularUnobservable =
        metrics.isEyeClosed !== false &&
        (!conf.ocularViable || (conf.isOcularAvailable !== null && metrics.isEyeClosed === null));
      if (this._ocularElevatedActive && ocularUnobservable) {
        this._recoveryStartTsMs = null;
        this._recoveryCandidateSev = null;
      } else {
        let requiredCooldown = this.recoveryAttentionMs;
        if (currentSev === 3) {
          requiredCooldown = this.recoveryCriticalMs;
        } else if (currentSev === 2) {
          requiredCooldown = this.recoveryWarningMs;
        }

        if (
          this._recoveryStartTsMs === null ||
          this._recoveryCandidateSev === null ||
          candidateSev > this._recoveryCandidateSev
        ) {
          this._recoveryStartTsMs = tsMs;
          this._recoveryCandidateSev = candidateSev;
        } else if (candidateSev < this._recoveryCandidateSev) {
          this._recoveryCandidateSev = candidateSev;
        }

        const elapsedRecovery = tsMs - this._recoveryStartTsMs;
        if (elapsedRecovery >= requiredCooldown) {
          this.currentState = candidateState;
          this._recoveryStartTsMs = null;
          this._recoveryCandidateSev = null;
          if (candidateSev === 0) {
            this._ocularElevatedActive = false;
          } else if (candidateHasOcularReason) {
            this._ocularElevatedActive = true;
          }
        }
      }
    }
    // Case C: State matches candidate
    else {
      this._recoveryStartTsMs = null;
      this._recoveryCandidateSev = null;
      if (candidateSev > 0 && candidateHasOcularReason) {
        this._ocularElevatedActive = true;
      } else if (candidateSev === 0) {
        this._ocularElevatedActive = false;
      }
    }

    // Timer 2: Alert Resolution Cooldown
    if (this.alertActive) {
      const requiredAlertCooldown =
        this._unresolvedAlertState === DrowsinessState.CRITICAL_WARNING
          ? this.recoveryCriticalMs
          : this.recoveryWarningMs;

      if (this._alertRecoveryStartTsMs === null) {
        if (
          candidateState === DrowsinessState.NORMAL &&
          metrics.isEyeClosed === false &&
          conf.isReliable &&
          metrics.hasFace
        ) {
          this._alertRecoveryStartTsMs = tsMs;
        }
      } else {
        const completedBlink = metrics.completedBlink;
        const hasCompletedProlongedBlink =
          completedBlink !== null &&
          completedBlink.isBinocular &&
          (completedBlink.classification === BlinkClassification.PROLONGED ||
            completedBlink.classification === BlinkClassification.MICROSLEEP_CANDIDATE ||
            completedBlink.durationMs > this.prolongedBlinkThresholdMs);

        if (
          candidateState === DrowsinessState.NORMAL &&
          metrics.isEyeClosed !== null &&
          metrics.activeClosureDurationMs < this.prolongedBlinkThresholdMs &&
          !hasCompletedProlongedBlink &&
          conf.isReliable &&
          metrics.hasFace
        ) {
          // Continue recovery
        } else {
          this._alertRecoveryStartTsMs = null;
        }
      }

      if (this._alertRecoveryStartTsMs !== null) {
        const elapsedAlertRecovery = tsMs - this._alertRecoveryStartTsMs;
        if (elapsedAlertRecovery >= requiredAlertCooldown) {
          this.alertActive = false;
          this._unresolvedAlertState = null;
          this._historicalReason = null;
          this._alertRecoveryStartTsMs = null;
        }
      }
    }

    if (this.currentState === DrowsinessState.NORMAL && !this.alertActive) {
      this._lastElevatedReason = null;
    }

    let primaryReason = reasons[0] || null;
    const isNominalOrContext =
      primaryReason === null ||
      primaryReason.code === ReasonCode.ALERT_NORMAL ||
      primaryReason.code === ReasonCode.MIRROR_CHECK_CONTEXT ||
      primaryReason.code === ReasonCode.DASHBOARD_CHECK_CONTEXT ||
      primaryReason.code === ReasonCode.OCULAR_UNAVAILABLE ||
      primaryReason.code === ReasonCode.LOW_FRAME_RATE;
    if (DecisionEngine.SEVERITY_MAP[this.currentState] > candidateSev && isNominalOrContext) {
      // During hysteresis cooldown hold, retain the most recent elevated reason
      // (falling back to historical alert reason) rather than emitting a nominal or
      // contextual glance reason for an elevated drowsiness state.
      const heldReason = this._lastElevatedReason || this._historicalReason;
      if (heldReason !== null) {
        primaryReason = heldReason;
      }
    }

    const isAlertRecovering = Boolean(this.alertActive && this._alertRecoveryStartTsMs !== null);

    return this._buildResult(
      tsMs,
      this.currentState,
      reasons,
      primaryReason,
      isAlertRecovering,
      Boolean(this.mirrorSuppressionEnabled && metrics.isMirrorCheckContext),
      // Face-loss escalation (Fix 2) reaches here with the face still missing.
      // DEGRADED once the eyes have been unmeasurable past the sensor-fault grace, so a single
      // bad frame does not flicker the state.
      isFaceLost || metrics.isLowFrameRate || ocularUnavailableMs >= this.sensorUnreliableGraceMs
        ? OperationalState.DEGRADED
        : OperationalState.MONITORING_ACTIVE
    );
  }

  private _buildResult(
    timestampMs: number,
    state: DrowsinessState,
    reasons: ExplainableReason[],
    primaryReason: ExplainableReason | null,
    isAlertRecovering: boolean,
    isMirrorCheckContext: boolean = false,
    operationalState: OperationalState = OperationalState.MONITORING_ACTIVE
  ): DecisionResult {
    const sev = DecisionEngine.SEVERITY_MAP[state];
    const codeStr = primaryReason ? primaryReason.code : "NONE";
    const summaryText = `[${operationalState} | ${state} (Sev ${sev}) | ${codeStr}]`;

    return {
      timestampMs,
      operationalState,
      state,
      severity: sev,
      reasons,
      primaryReason,
      isMirrorCheckContext,
      alertActive: this.alertActive,
      unresolvedAlertState: this._unresolvedAlertState,
      historicalReason: this._historicalReason,
      isAlertRecovering,
      summaryText,
    };
  }

  public reset(): void {
    this.currentState = DrowsinessState.NORMAL;
    this.alertActive = false;
    this._recoveryStartTsMs = null;
    this._recoveryCandidateSev = null;
    this._stableFaceStartTsMs = null;
    this._sensorUnreliableStartTsMs = null;
    this._ocularUnavailableStartTsMs = null;
    this._prevTsMs = null;
    this._unresolvedAlertState = null;
    this._historicalReason = null;
    this._lastElevatedReason = null;
    this._alertRecoveryStartTsMs = null;
    this._ocularElevatedActive = false;
  }
}
