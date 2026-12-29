/**
 * DriveGuard — Personalised Driver Behaviour Profile (PDBP) & 4-Zone Calibration Engine in TypeScript.
 *
 * Direct, hardened port of backend/app/ai/pdbp_calibration.py and compute_zone_thresholds:
 * - Robust 10% bilateral trimming + Median + Scaled MAD (1.4826 * MAD + eps)
 * - Blink-dip rejection (< 0.72 * runningMedian) & head-motion stability gating
 * - SO(3) geodesic medoid neutral rotation matrix (orthonormal with |det(R) - 1| < 1e-5)
 * - Mathematical threshold feasibility verification:
 *     span = ear_median - c >= 0.040, c < r, r - c >= 0.025, ear_median - r >= 0.015
 * - Crash-safe rejection handling, step skipping, and single-zone recalibration
 * - Fix 11: optional time-based step completion and open-eye sample filtering
 * - Fix 12: in-session blink detection on the CENTER step (measured blink duration, rate,
 *   amplitude and P80 baseline PERCLOS instead of population defaults)
 */

import { isValidRotationMatrix, matMul3x3, transpose3x3 } from "./head-pose";
import { computePerclosP80Threshold, estimateClosedFraction } from "./perclos";
import {
  type CalibrationProgress,
  type CalibrationTarget,
  type DriverBehaviourProfileData,
  PoseZone,
  type ZoneBaselineData,
} from "./types";

export function computeMedian(values: number[]): number {
  if (!values || values.length === 0) return 0.0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return (sorted[mid - 1] + sorted[mid]) / 2.0;
  }
  return sorted[mid];
}

/**
 * Remove the lowest and highest `trimFraction` tails (default 10% each side)
 * when sample count is sufficient, protecting baseline stats from transient artifacts.
 */
export function bilateralTrim(values: number[], trimFraction: number = 0.1): number[] {
  if (!values || values.length === 0) return [];
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length < 5) return finite;
  const sorted = [...finite].sort((a, b) => a - b);
  const cut = Math.floor(sorted.length * Math.max(0, Math.min(0.25, trimFraction)));
  if (cut <= 0 || sorted.length - 2 * cut < 3) return sorted;
  return sorted.slice(cut, sorted.length - cut);
}

export function computeMedianAndScaledMad(
  values: number[],
  minFloor: number = 0.01,
  eps: number = 1e-6
): [number, number] {
  if (!values || values.length === 0) {
    return [0.0, minFloor];
  }
  const med = computeMedian(values);
  const deviations = values.map((v) => Math.abs(v - med));
  const mad = computeMedian(deviations);
  const scaledMad = Math.max(1.4826 * mad + eps, minFloor);
  return [med, scaledMad];
}

export function computeRobustZ(
  x: number,
  medianVal: number,
  scaledMad: number,
  eps: number = 1e-6
): number {
  return (x - medianVal) / (scaledMad + eps);
}

/**
 * How far the personal "eyes closed" line is lowered from the original PDBP formula.
 * 0.85 = 15 % lower, to stop slightly narrowed eyes counting as closed. 1.0 = the original line.
 * Keep equal to CLOSURE_LINE_SCALE in backend/app/features/profile_validation.py.
 * Reason and undo steps: docs/evaluation/CLOSURE_LINE_CHANGE.md
 */
export const CLOSURE_LINE_SCALE: number = 0.85;

/** The PDBP closure line before CLOSURE_LINE_SCALE is applied (also the fit check's limit). */
export function computeOriginalClosureThreshold(earMedian: number, earMadScaled: number): number {
  const rawC = Math.min(earMedian * 0.76, earMedian - 2.3 * earMadScaled);
  return Math.max(0.12, Math.min(0.22, rawC));
}

/**
 * Compute dynamic closure threshold, reopening threshold, and feasibility for an EAR baseline.
 * The reopening line moves down with the closure line, so the gap between them is unchanged.
 * Mirrors backend/app/features/profile_validation.py:compute_zone_thresholds() 1:1.
 */
export function computeZoneThresholds(
  earMedian: number,
  earMadScaled: number
): {
  closureThreshold: number;
  reopenThreshold: number;
  span: number;
  isFeasible: boolean;
} {
  if (!Number.isFinite(earMedian) || !Number.isFinite(earMadScaled) || earMedian <= 0) {
    return {
      closureThreshold: 0.2,
      reopenThreshold: 0.23,
      span: 0,
      isFeasible: false,
    };
  }
  const c0 = computeOriginalClosureThreshold(earMedian, earMadScaled);
  const r0 = Math.min(0.3, Math.max(c0 + 0.025, Math.min(earMedian * 0.82, earMedian - 0.015)));
  const c = Math.max(0.12, c0 * CLOSURE_LINE_SCALE);
  const r = c + (r0 - c0);
  const span = earMedian - c;

  const isFeasible =
    span >= 0.04 - 1e-9 && c < r && r - c >= 0.025 - 1e-9 && earMedian - r >= 0.015 - 1e-9;

  return {
    closureThreshold: c,
    reopenThreshold: r,
    span,
    isFeasible,
  };
}

/**
 * Compute the geodesic medoid on SO(3) from a list of valid 3x3 rotation matrices.
 * Guaranteed to remain an exact orthonormal SO(3) rotation matrix (|det(R) - 1| < 1e-5).
 */
export function computeSo3Medoid(matrices: number[][][]): number[][] | null {
  const valid = matrices.filter((m) => isValidRotationMatrix(m, 1e-4));
  if (valid.length === 0) return null;
  if (valid.length === 1) return valid[0].map((r) => [...r]);

  let bestIdx = 0;
  let bestDistSum = Number.POSITIVE_INFINITY;

  for (let i = 0; i < valid.length; i++) {
    let distSum = 0;
    const RiT = transpose3x3(valid[i]);
    for (let j = 0; j < valid.length; j++) {
      if (i === j) continue;
      const rel = matMul3x3(RiT, valid[j]);
      const trace = rel[0][0] + rel[1][1] + rel[2][2];
      const cosTheta = Math.max(-1.0, Math.min(1.0, (trace - 1.0) / 2.0));
      distSum += Math.acos(cosTheta);
    }
    if (distSum < bestDistSum) {
      bestDistSum = distSum;
      bestIdx = i;
    }
  }

  return valid[bestIdx].map((r) => [...r]);
}

function generateProfileUuid(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `brp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

// Mount-agnostic initial CENTER alignment envelope (mirrors Python GuidedCalibrationSession):
// Supports centered PC/laptop webcams (0° yaw, upward tilt up to +22° pitch) AND oblique
// vehicle mounts (A-pillar, dash, air-vent) up to ±32° yaw without locking to a prior mount.
export const DEFAULT_INITIAL_CENTER_MAX_YAW_DEG = 32.0;
export const DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG = -18.0;
export const DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG = 22.0;

// Mirror calibration minimum relative yaw aligned with live head-pose zones (+/-14°) so slight
// head shifts (7-13°) never count as LEFT_MIRROR or RIGHT_MIRROR samples.
export const DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG = 14.0;

// Fix 11: recommended minimum ALIGNED collection time per zone (seconds of steady, in-zone,
// good-quality frames). Pass as `minCollectionSecByZone` to make each step time-based
// instead of ending after a fixed number of samples.
export const RECOMMENDED_MIN_COLLECTION_SEC: Record<string, number> = {
  [PoseZone.CENTER]: 20.0,
  [PoseZone.LEFT_MIRROR]: 5.0,
  [PoseZone.RIGHT_MIRROR]: 5.0,
  [PoseZone.DASHBOARD]: 5.0,
};

// Fix 11: open-eye baseline sample filter (fractions of the zone's provisional median).
export const OPEN_EYE_SAMPLE_MIN_RATIO = 0.8;
export const OPEN_EYE_SAMPLE_MAX_RATIO = 1.25;

// Fix 12: in-session blink detection on the CENTER step.
export const SESSION_BLINK_CLOSE_RATIO = 0.75;
export const SESSION_BLINK_REOPEN_RATIO = 0.88;
export const SESSION_BLINK_MIN_MS = 60.0;
export const SESSION_BLINK_MAX_MS = 700.0;
export const SESSION_BLINK_MIN_OPEN_SAMPLES = 20;
// Per-frame cap on collection time so a stalled camera cannot fill a step.
const MAX_COLLECTION_FRAME_DT_SEC = 0.25;
// Settle window trimmed from CENTER rotation candidates (motion right after starting).
const CENTER_ROTATION_SETTLE_MS = 750.0;

/** Blink measured from raw EAR during calibration (no velocity profile, so no RCR). */
export interface SessionBlink {
  startTsMs: number;
  durationMs: number;
  amplitude: number;
}

/**
 * Indices of samples representing a steady OPEN eye: within
 * [OPEN_EYE_SAMPLE_MIN_RATIO, OPEN_EYE_SAMPLE_MAX_RATIO] x provisional median.
 * Falls back to all indices when filtering would leave too few samples.
 */
export function filterOpenEyeSamples(values: number[]): number[] {
  const all = values.map((_, i) => i);
  if (values.length < 5) return all;
  const med = computeMedian(values);
  if (med <= 0.0) return all;
  const lo = OPEN_EYE_SAMPLE_MIN_RATIO * med;
  const hi = OPEN_EYE_SAMPLE_MAX_RATIO * med;
  const kept = all.filter((i) => values[i] >= lo && values[i] <= hi);
  if (kept.length < Math.max(3, Math.floor(values.length / 2))) return all;
  return kept;
}

/** Linear-interpolated percentile (numpy default method). */
export function computePercentile(values: number[], pct: number): number {
  if (!values || values.length === 0) return 0.0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = (Math.max(0, Math.min(100, pct)) / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
}

function clip(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

export const CALIBRATION_STAGES: CalibrationTarget[] = [
  {
    zone: PoseZone.CENTER,
    label: "Center Reference",
    description: "Look straight ahead comfortably in your normal posture.",
    targetYawDeg: 0.0,
    targetPitchDeg: 0.0,
    yawToleranceDeg: DEFAULT_INITIAL_CENTER_MAX_YAW_DEG,
    pitchToleranceDeg: DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG,
    durationMs: 4000,
  },
  {
    zone: PoseZone.LEFT_MIRROR,
    label: "Left Wing Mirror",
    description: "Glance toward your left side mirror.",
    targetYawDeg: 20.0,
    targetPitchDeg: 0.0,
    yawToleranceDeg: 14.0,
    pitchToleranceDeg: 20.0,
    durationMs: 3000,
  },
  {
    zone: PoseZone.RIGHT_MIRROR,
    label: "Right / Rearview Mirror",
    description: "Glance toward your right mirror or center rearview mirror.",
    targetYawDeg: -20.0,
    targetPitchDeg: 0.0,
    yawToleranceDeg: 14.0,
    pitchToleranceDeg: 20.0,
    durationMs: 3000,
  },
  {
    zone: PoseZone.DASHBOARD,
    label: "Dashboard / Cluster",
    description: "Glance slightly down toward your dashboard / instrument cluster.",
    targetYawDeg: 0.0,
    targetPitchDeg: -12.0,
    yawToleranceDeg: 16.0,
    pitchToleranceDeg: 14.0,
    durationMs: 3000,
  },
];

export interface GuidedCalibrationOptions {
  driverId?: string;
  isMirrored?: boolean;
  targetZone?: PoseZone | null;
  existingProfile?: DriverBehaviourProfileData | null;
  minSamplesPerZone?: number;
  /** Fix 11: time-based step completion (seconds per zone). Undefined/null = sample-count mode. */
  minCollectionSecByZone?: Record<string, number> | null;
}

export class GuidedCalibrationEngine {
  private _driverId: string;
  private _stages: CalibrationTarget[];
  private _targetZone: PoseZone | null;
  private _existingProfile: DriverBehaviourProfileData | null;
  private _minSamplesOverride: number | null;
  private _stageIndex: number = 0;
  private _stageStartTs: number | null = null;
  private _zoneEarSamples: Map<PoseZone, number[]> = new Map();
  private _zonePitchSamples: Map<PoseZone, number[]> = new Map();
  private _zoneYawSamples: Map<PoseZone, number[]> = new Map();
  private _centerRotMats: number[][][] = [];
  private _learnedNeutralYaw: number = 0.0;
  private _learnedNeutralPitch: number = 0.0;
  private _prevYawDeg: number | null = null;
  private _prevPitchDeg: number | null = null;
  private _isMirrored: boolean = false;
  private _isCompleted: boolean = false;
  private _rejectionReason: string | undefined = undefined;
  private _generatedProfile: DriverBehaviourProfileData | undefined = undefined;

  // Fix 11 / Fix 12 state
  private _minCollectionSecByZone: Record<string, number> | null = null;
  private _collectionSecByZone: Map<PoseZone, number> = new Map();
  private _prevFrameTsMs: number | null = null;
  private _sessionBlinks: SessionBlink[] = [];
  private _sbStartTsMs: number | null = null;
  private _sbMinEar: number = 1.0;
  private _sbProvisionalOpen: number | null = null;
  private _centerFrameEars: [number, number][] = []; // [dtSec, ear]
  private _centerRotTimestamps: number[] = [];
  private _centerStepStartTsMs: number | null = null;

  constructor(
    driverIdOrOptions: string | GuidedCalibrationOptions = "driver_default",
    isMirrored: boolean = false
  ) {
    if (typeof driverIdOrOptions === "string") {
      this._driverId = driverIdOrOptions;
      this._isMirrored = isMirrored;
      this._stages = [...CALIBRATION_STAGES];
      this._targetZone = null;
      this._existingProfile = null;
      this._minSamplesOverride = null;
    } else {
      this._driverId = driverIdOrOptions.driverId ?? "driver_default";
      this._isMirrored = driverIdOrOptions.isMirrored ?? false;
      this._targetZone = driverIdOrOptions.targetZone ?? null;
      this._existingProfile = driverIdOrOptions.existingProfile ?? null;
      this._minSamplesOverride = driverIdOrOptions.minSamplesPerZone ?? null;
      this._minCollectionSecByZone = driverIdOrOptions.minCollectionSecByZone
        ? { ...driverIdOrOptions.minCollectionSecByZone }
        : null;
      if (driverIdOrOptions.targetZone) {
        const matched = CALIBRATION_STAGES.find((s) => s.zone === driverIdOrOptions.targetZone);
        this._stages = matched ? [matched] : [...CALIBRATION_STAGES];
      } else {
        this._stages = [...CALIBRATION_STAGES];
      }
    }
    this.reset();
  }

  public get isCompleted(): boolean {
    return this._isCompleted;
  }

  public get rejectionReason(): string | undefined {
    return this._rejectionReason;
  }

  public get generatedProfile(): DriverBehaviourProfileData | undefined {
    return this._generatedProfile;
  }

  public reset(): void {
    this._stageIndex = 0;
    this._stageStartTs = null;
    this._zoneEarSamples.clear();
    this._zonePitchSamples.clear();
    this._zoneYawSamples.clear();
    for (const stage of this._stages) {
      this._zoneEarSamples.set(stage.zone, []);
      this._zonePitchSamples.set(stage.zone, []);
      this._zoneYawSamples.set(stage.zone, []);
    }
    this._centerRotMats = [];
    this._centerRotTimestamps = [];
    this._centerStepStartTsMs = null;
    this._collectionSecByZone.clear();
    for (const stage of this._stages) {
      this._collectionSecByZone.set(stage.zone, 0.0);
    }
    this._prevFrameTsMs = null;
    this._sessionBlinks = [];
    this._sbStartTsMs = null;
    this._sbMinEar = 1.0;
    this._sbProvisionalOpen = null;
    this._centerFrameEars = [];
    // For single peripheral-zone recalibration, reference the existing calibrated CENTER pose.
    // For full 4-zone calibration (or CENTER recalibration), start fresh at 0° until CENTER locks in.
    if (
      this._targetZone !== null &&
      this._targetZone !== PoseZone.CENTER &&
      this._existingProfile
    ) {
      this._learnedNeutralYaw = Number.isFinite(this._existingProfile.neutralYawDeg)
        ? this._existingProfile.neutralYawDeg
        : 0.0;
      this._learnedNeutralPitch = Number.isFinite(this._existingProfile.neutralPitchDeg)
        ? this._existingProfile.neutralPitchDeg
        : 0.0;
    } else {
      this._learnedNeutralYaw = 0.0;
      this._learnedNeutralPitch = 0.0;
    }
    this._prevYawDeg = null;
    this._prevPitchDeg = null;
    this._isCompleted = false;
    this._rejectionReason = undefined;
    this._generatedProfile = undefined;
  }

  private _lockLearnedNeutralFromCenterSamples(): void {
    const centerYaws = bilateralTrim(this._zoneYawSamples.get(PoseZone.CENTER) || [], 0.1);
    const centerPitches = bilateralTrim(this._zonePitchSamples.get(PoseZone.CENTER) || [], 0.1);
    if (centerYaws.length > 0 && centerPitches.length > 0) {
      this._learnedNeutralYaw = computeMedian(centerYaws);
      this._learnedNeutralPitch = computeMedian(centerPitches);
    }
  }

  private _evaluateZoneAlignment(
    stage: CalibrationTarget,
    pitchDeg: number,
    yawDeg: number
  ): { aligned: boolean; feedback: string } {
    if (!Number.isFinite(pitchDeg) || !Number.isFinite(yawDeg)) {
      return { aligned: false, feedback: stage.description };
    }

    if (stage.zone === PoseZone.CENTER) {
      if (Math.abs(yawDeg) > DEFAULT_INITIAL_CENTER_MAX_YAW_DEG) {
        return {
          aligned: false,
          feedback: `Look straight ahead: turn face forward (yaw ${yawDeg >= 0 ? "+" : ""}${Math.round(yawDeg)}° > ±${Math.round(DEFAULT_INITIAL_CENTER_MAX_YAW_DEG)}°).`,
        };
      }
      if (pitchDeg > DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG) {
        return {
          aligned: false,
          feedback: `Look straight ahead: tilt chin down slightly (pitch +${Math.round(pitchDeg)}° > +${Math.round(DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG)}°).`,
        };
      }
      if (pitchDeg < DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG) {
        return {
          aligned: false,
          feedback: `Look straight ahead: lift chin up slightly (pitch ${Math.round(pitchDeg)}° < ${Math.round(DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG)}°).`,
        };
      }
      return { aligned: true, feedback: "Holding steady (Center Reference)" };
    }

    // Peripheral zones are evaluated relative to the learned CENTER posture so both
    // centered PC/laptop webcams (often pitched up +10°..+18°) and oblique car mounts work reliably.
    const relYaw = yawDeg - this._learnedNeutralYaw;
    const relPitch = pitchDeg - this._learnedNeutralPitch;

    if (stage.zone === PoseZone.LEFT_MIRROR) {
      if (relYaw < DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG) {
        return {
          aligned: false,
          feedback: `Turn head left toward ${stage.label} (need +${DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG}°, current ${relYaw >= 0 ? "+" : ""}${Math.round(relYaw)}°).`,
        };
      }
      if (relYaw > 55.0) {
        return {
          aligned: false,
          feedback: `Turn back slightly toward ${stage.label} so both eyes remain visible.`,
        };
      }
      if (Math.abs(relPitch) > 25.0) {
        return {
          aligned: false,
          feedback: `Keep head level while glancing at ${stage.label}.`,
        };
      }
      return { aligned: true, feedback: `Holding steady (${stage.label})` };
    }

    if (stage.zone === PoseZone.RIGHT_MIRROR) {
      if (relYaw > -DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG) {
        return {
          aligned: false,
          feedback: `Turn head right toward ${stage.label} (need -${DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG}°, current ${relYaw >= 0 ? "+" : ""}${Math.round(relYaw)}°).`,
        };
      }
      if (relYaw < -70.0) {
        return {
          aligned: false,
          feedback: `Turn back slightly toward ${stage.label} so your face stays in view.`,
        };
      }
      if (Math.abs(relPitch) > 25.0) {
        return {
          aligned: false,
          feedback: `Keep head level while glancing at ${stage.label}.`,
        };
      }
      return { aligned: true, feedback: `Holding steady (${stage.label})` };
    }

    if (stage.zone === PoseZone.DASHBOARD) {
      if (Math.abs(relYaw) >= 16.0) {
        return {
          aligned: false,
          feedback: `Center your head before looking down (yaw ${relYaw >= 0 ? "+" : ""}${Math.round(relYaw)}°).`,
        };
      }
      if (relPitch > -6.0) {
        return {
          aligned: false,
          feedback: `Glance slightly down toward ${stage.label} (need -6°, current ${relPitch >= 0 ? "+" : ""}${Math.round(relPitch)}°).`,
        };
      }
      if (relPitch < -38.0) {
        return {
          aligned: false,
          feedback: `Lift your chin slightly so your eyes stay visible on ${stage.label}.`,
        };
      }
      return { aligned: true, feedback: `Holding steady (${stage.label})` };
    }

    return { aligned: true, feedback: stage.description };
  }

  /** Fix 11: required aligned collection time for this stage, or null (sample-count mode). */
  private _minCollectionSecFor(stage: CalibrationTarget): number | null {
    if (!this._minCollectionSecByZone) return null;
    const v = this._minCollectionSecByZone[stage.zone];
    return v !== undefined && Number.isFinite(v) && v > 0 ? v : null;
  }

  private _isStageComplete(stage: CalibrationTarget): boolean {
    const samples = (this._zoneEarSamples.get(stage.zone) || []).length;
    const minSamples = this._minSamplesForStage(stage);
    const needSec = this._minCollectionSecFor(stage);
    if (needSec === null) return samples >= minSamples;
    return (this._collectionSecByZone.get(stage.zone) ?? 0) >= needSec && samples >= minSamples;
  }

  private _stageProgressPct(stage: CalibrationTarget): number {
    const samples = (this._zoneEarSamples.get(stage.zone) || []).length;
    const minSamples = this._minSamplesForStage(stage);
    const needSec = this._minCollectionSecFor(stage);
    if (needSec === null) {
      return Math.min(100, Math.round((samples / Math.max(1, minSamples)) * 100));
    }
    const timePct = Math.min(
      100,
      Math.floor(((this._collectionSecByZone.get(stage.zone) ?? 0) / needSec) * 100)
    );
    // Time-based completion still requires the minimum sample count.
    return timePct >= 100 && samples < minSamples ? 99 : timePct;
  }

  /**
   * Fix 12: lightweight EAR blink detector for the CENTER step, using the provisional open-eye
   * median collected so far. Records duration and amplitude (no RCR).
   */
  private _updateSessionBlink(timestampMs: number, earValue: number, usable: boolean): void {
    if (!usable || this._sbProvisionalOpen === null) {
      this._sbStartTsMs = null;
      return;
    }
    const m = this._sbProvisionalOpen;
    if (this._sbStartTsMs === null) {
      if (earValue < SESSION_BLINK_CLOSE_RATIO * m) {
        this._sbStartTsMs = timestampMs;
        this._sbMinEar = earValue;
      }
      return;
    }
    this._sbMinEar = Math.min(this._sbMinEar, earValue);
    if (earValue >= SESSION_BLINK_REOPEN_RATIO * m) {
      const duration = timestampMs - this._sbStartTsMs;
      if (duration >= SESSION_BLINK_MIN_MS && duration <= SESSION_BLINK_MAX_MS) {
        this._sessionBlinks.push({
          startTsMs: this._sbStartTsMs,
          durationMs: duration,
          amplitude: Math.max(0.0, m - this._sbMinEar),
        });
      }
      this._sbStartTsMs = null;
    }
  }

  /** Blinks that informed the blink baseline (0 = prior/population defaults were used). */
  public get blinksSampled(): number {
    return this._sessionBlinks.length >= 2 ? this._sessionBlinks.length : 0;
  }

  public get sessionBlinks(): readonly SessionBlink[] {
    return this._sessionBlinks;
  }

  /**
   * Trim the initial settle window after CENTER starts whenever enough steady post-settle
   * rotation candidates remain.
   */
  private _settledCenterRotMats(minCandidates: number = 10): number[][][] {
    if (
      this._centerStepStartTsMs !== null &&
      this._centerRotTimestamps.length === this._centerRotMats.length
    ) {
      const cutoff = this._centerStepStartTsMs + CENTER_ROTATION_SETTLE_MS;
      const trimmed = this._centerRotMats.filter((_, i) => this._centerRotTimestamps[i] >= cutoff);
      if (trimmed.length >= minCandidates) return trimmed;
    }
    return this._centerRotMats;
  }

  /**
   * Fix 12: percentage of steady CENTER time with EAR below the P80 line, measured during
   * calibration. Null if there is too little data (< 10 s).
   */
  private _measuredCenterP80Perclos(amplitude: number, blinksSampled: number): number | null {
    const totalS = this._centerFrameEars.reduce((acc, [dt]) => acc + dt, 0);
    if (totalS < 10.0) return null;
    const centerOpen = this._zoneEarSamples.get(PoseZone.CENTER) || [];
    if (centerOpen.length < 5) return null;
    const keep = filterOpenEyeSamples(centerOpen);
    const openMed = computeMedian(keep.map((i) => centerOpen[i]));
    const fraction = estimateClosedFraction(amplitude, blinksSampled, openMed);
    const p80 = computePerclosP80Threshold(openMed, openMed, fraction);
    const closedS = this._centerFrameEars.reduce((acc, [dt, e]) => acc + (e < p80 ? dt : 0), 0);
    return clip((100.0 * closedS) / totalS, 0.0, 15.0);
  }

  private _minSamplesForStage(stage: CalibrationTarget): number {
    if (this._minSamplesOverride !== null && this._minSamplesOverride > 0) {
      return this._minSamplesOverride;
    }
    return Math.max(12, Math.round((stage.durationMs / 1000) * 10));
  }

  /**
   * Manually skip the current zone step (e.g., peripheral mirror zone) and advance.
   * Completes calibration if skipping the final stage.
   */
  public skipStep(): CalibrationProgress {
    if (this._isCompleted) {
      return this._buildTerminalProgress(0, 0);
    }

    const currentStage = this._stages[Math.min(this._stageIndex, this._stages.length - 1)];
    if (currentStage.zone === PoseZone.CENTER) {
      this._lockLearnedNeutralFromCenterSamples();
    }
    this._stageIndex++;
    this._stageStartTs = null;
    this._prevYawDeg = null;
    this._prevPitchDeg = null;

    if (this._stageIndex >= this._stages.length) {
      this._completeCalibration();
      return this._buildTerminalProgress(0, 0);
    }

    const nextStage = this._stages[this._stageIndex];
    const overallProgressPct = Math.min(
      100,
      Math.round((this._stageIndex / this._stages.length) * 100)
    );
    return {
      currentZone: nextStage.zone,
      stepIndex: this._stageIndex + 1,
      totalSteps: this._stages.length,
      zoneProgressPct: 0,
      overallProgressPct,
      inZone: false,
      guidanceText: `Skipped ${currentStage.label}. ${nextStage.description}`,
      currentYawDeg: 0,
      currentPitchDeg: 0,
      isCompleted: false,
    };
  }

  private _buildTerminalProgress(yawDeg: number, pitchDeg: number): CalibrationProgress {
    const lastStage = this._stages[this._stages.length - 1];
    const rejected = Boolean(this._rejectionReason);
    return {
      currentZone: lastStage.zone,
      stepIndex: this._stages.length,
      totalSteps: this._stages.length,
      zoneProgressPct: rejected ? 0 : 100,
      overallProgressPct: rejected ? 0 : 100,
      inZone: !rejected,
      guidanceText: rejected
        ? `Calibration rejected: ${this._rejectionReason}`
        : "Calibration completed successfully!",
      currentYawDeg: yawDeg,
      currentPitchDeg: pitchDeg,
      isCompleted: true,
      rejectedReason: this._rejectionReason,
      profile: this._generatedProfile,
    };
  }

  /**
   * Ingest one raw (uncompensated) EAR + head pose sample for calibration.
   */
  public update(
    timestampMs: number,
    rawWeightedEar: number,
    pitchDeg: number,
    yawDeg: number,
    hasFace: boolean,
    isEyeValid: boolean,
    rotMat?: number[][] | null
  ): CalibrationProgress {
    if (this._isCompleted || this._stageIndex >= this._stages.length) {
      return this._buildTerminalProgress(yawDeg, pitchDeg);
    }

    const stage = this._stages[this._stageIndex];
    const samples = this._zoneEarSamples.get(stage.zone) || [];
    const frameDtSec =
      this._prevFrameTsMs !== null && timestampMs > this._prevFrameTsMs
        ? Math.min((timestampMs - this._prevFrameTsMs) / 1000.0, MAX_COLLECTION_FRAME_DT_SEC)
        : 0.0;
    if (Number.isFinite(timestampMs)) {
      this._prevFrameTsMs = timestampMs;
    }

    const alignment = this._evaluateZoneAlignment(stage, pitchDeg, yawDeg);
    const inZone =
      hasFace &&
      isEyeValid &&
      Number.isFinite(rawWeightedEar) &&
      rawWeightedEar > 0.0 &&
      rawWeightedEar <= 1.0 &&
      alignment.aligned;

    let guidanceText = alignment.feedback;
    let rejectedTransient = false;

    if (!hasFace) {
      guidanceText = "Face not detected. Position yourself inside the camera frame.";
    } else if (
      !isEyeValid ||
      !Number.isFinite(rawWeightedEar) ||
      rawWeightedEar <= 0.0 ||
      rawWeightedEar > 1.0
    ) {
      guidanceText = "Keep both eyes clearly visible in good lighting.";
    }

    if (inZone) {
      // Head-motion stability check (reject rapid transitions)
      const motionJump =
        this._prevYawDeg !== null &&
        this._prevPitchDeg !== null &&
        (Math.abs(yawDeg - this._prevYawDeg) > 6.5 ||
          Math.abs(pitchDeg - this._prevPitchDeg) > 5.5);

      // Blink-dip rejection (< 0.72 * running median once >= 5 baseline samples exist)
      const runningMedian = samples.length >= 5 ? computeMedian(samples) : null;
      const isBlinkDip = runningMedian !== null && rawWeightedEar < 0.72 * runningMedian;

      if (!motionJump) {
        // Fix 11: steady, aligned, good-quality time counts toward the step (blinks included).
        this._collectionSecByZone.set(
          stage.zone,
          (this._collectionSecByZone.get(stage.zone) ?? 0) + frameDtSec
        );
        if (stage.zone === PoseZone.CENTER) {
          // Fix 12: every steady CENTER frame (blinks included) feeds the session blink
          // detector and the measured baseline PERCLOS.
          this._centerFrameEars.push([frameDtSec, rawWeightedEar]);
          this._updateSessionBlink(timestampMs, rawWeightedEar, true);
        }
      } else if (stage.zone === PoseZone.CENTER) {
        this._updateSessionBlink(timestampMs, 0.0, false);
      }

      if (motionJump) {
        rejectedTransient = true;
        guidanceText = "Hold head steady for a moment while sampling…";
      } else if (isBlinkDip) {
        rejectedTransient = true;
        guidanceText = "Blink filtered — keep eyes open naturally…";
      } else {
        if (this._stageStartTs === null) {
          this._stageStartTs = timestampMs;
        }
        samples.push(rawWeightedEar);
        this._zonePitchSamples.get(stage.zone)?.push(pitchDeg);
        this._zoneYawSamples.get(stage.zone)?.push(yawDeg);

        if (stage.zone === PoseZone.CENTER && rotMat && isValidRotationMatrix(rotMat, 1e-4)) {
          if (this._centerStepStartTsMs === null) {
            this._centerStepStartTsMs = timestampMs;
          }
          this._centerRotMats.push(rotMat.map((r) => [...r]));
          this._centerRotTimestamps.push(timestampMs);
        }
        if (stage.zone === PoseZone.CENTER && samples.length >= SESSION_BLINK_MIN_OPEN_SAMPLES) {
          this._sbProvisionalOpen = computeMedian(samples.slice(-300));
        }
      }
    } else {
      this._stageStartTs = null;
      if (stage.zone === PoseZone.CENTER) {
        // Frame failed the quality gate: an in-flight session blink cannot be timed reliably.
        this._updateSessionBlink(timestampMs, 0.0, false);
      }
    }

    if (hasFace && Number.isFinite(yawDeg) && Number.isFinite(pitchDeg)) {
      this._prevYawDeg = yawDeg;
      this._prevPitchDeg = pitchDeg;
    }

    if (this._isStageComplete(stage)) {
      if (stage.zone === PoseZone.CENTER) {
        this._lockLearnedNeutralFromCenterSamples();
      }
      this._stageIndex++;
      this._stageStartTs = null;
      this._prevYawDeg = null;
      this._prevPitchDeg = null;
      if (this._stageIndex >= this._stages.length) {
        this._completeCalibration();
        return this._buildTerminalProgress(yawDeg, pitchDeg);
      }
    }

    const activeStage = this._stages[Math.min(this._stageIndex, this._stages.length - 1)];
    const activeZonePct = this._stageProgressPct(activeStage);
    const overallProgressPct = Math.min(
      100,
      Math.round(((this._stageIndex * 100 + activeZonePct) / (this._stages.length * 100)) * 100)
    );

    return {
      currentZone: activeStage.zone,
      stepIndex: this._stageIndex + 1,
      totalSteps: this._stages.length,
      zoneProgressPct: activeZonePct,
      overallProgressPct,
      inZone: inZone && !rejectedTransient,
      guidanceText: activeStage.zone === stage.zone ? guidanceText : activeStage.description,
      currentYawDeg: yawDeg,
      currentPitchDeg: pitchDeg,
      isCompleted: false,
    };
  }

  private _completeCalibration(): void {
    // Always mark completed (even on rejection) so subsequent update() calls never index out-of-bounds
    this._isCompleted = true;

    const rawCenterEars = this._zoneEarSamples.get(PoseZone.CENTER) || [];
    // Fix 11: drop partial-blink / noisy frames relative to the provisional median, then keep
    // the bilateral 10 % trim for residual outliers.
    const trimmedCenter = bilateralTrim(
      filterOpenEyeSamples(rawCenterEars).map((i) => rawCenterEars[i]),
      0.1
    );

    let centerMed: number;
    let centerMad: number;
    let centerPitch: number;
    let centerYaw: number;
    let neutralRotMat: number[][] | null;

    if (trimmedCenter.length >= 10) {
      [centerMed, centerMad] = computeMedianAndScaledMad(trimmedCenter, 0.015);
      centerPitch = computeMedian(
        bilateralTrim(this._zonePitchSamples.get(PoseZone.CENTER) || [], 0.1)
      );
      centerYaw = computeMedian(
        bilateralTrim(this._zoneYawSamples.get(PoseZone.CENTER) || [], 0.1)
      );
      neutralRotMat = computeSo3Medoid(this._settledCenterRotMats());
    } else if (
      this._existingProfile &&
      this._stages.length === 1 &&
      this._stages[0].zone !== PoseZone.CENTER
    ) {
      // Single peripheral-zone recalibration: preserve existing calibrated CENTER reference
      centerMed = this._existingProfile.centerEarMedian;
      centerMad = this._existingProfile.centerEarMadScaled;
      centerPitch = this._existingProfile.neutralPitchDeg;
      centerYaw = this._existingProfile.neutralYawDeg;
      neutralRotMat = this._existingProfile.neutralRotMat ?? null;
    } else {
      this._rejectionReason =
        "Insufficient stable open-eye samples collected during CENTER calibration.";
      this._generatedProfile = undefined;
      return;
    }

    const centerThresh = computeZoneThresholds(centerMed, centerMad);
    if (!centerThresh.isFeasible) {
      this._rejectionReason = `Baseline EAR (${centerMed.toFixed(3)}) or variance (${centerMad.toFixed(3)}) failed mathematical feasibility constraints.`;
      this._generatedProfile = undefined;
      return;
    }

    // Start from existing zones if single-zone recalibration, otherwise build full 4-zone map
    const zoneBaselines: Record<string, ZoneBaselineData> = this._existingProfile?.zoneBaselines
      ? { ...this._existingProfile.zoneBaselines }
      : {};

    for (const stage of CALIBRATION_STAGES) {
      const rawEars = this._zoneEarSamples.get(stage.zone) || [];
      const trimmedEars = bilateralTrim(
        filterOpenEyeSamples(rawEars).map((i) => rawEars[i]),
        0.1
      );
      const pitches = bilateralTrim(this._zonePitchSamples.get(stage.zone) || [], 0.1);
      const yaws = bilateralTrim(this._zoneYawSamples.get(stage.zone) || [], 0.1);

      if (trimmedEars.length >= 6) {
        const [zMed, zMad] = computeMedianAndScaledMad(trimmedEars, 0.015);
        const zThresh = computeZoneThresholds(zMed, zMad);
        if (zThresh.isFeasible) {
          zoneBaselines[stage.zone] = {
            zone: stage.zone,
            earMedian: Number(zMed.toFixed(4)),
            earMadScaled: Number(zMad.toFixed(4)),
            pitchMedianDeg: Number(computeMedian(pitches).toFixed(1)),
            yawMedianDeg: Number(computeMedian(yaws).toFixed(1)),
            sampleCount: trimmedEars.length,
          };
          continue;
        }
      }

      // Preserve existing valid zone during single-zone recalibration
      if (zoneBaselines[stage.zone]) {
        continue;
      }

      // Deterministic scaled fallback relative to feasible CENTER baseline
      let scale = 1.0;
      let pitchOffset = 0.0;
      let yawOffset = 0.0;
      if (stage.zone === PoseZone.LEFT_MIRROR) {
        scale = 0.92;
        yawOffset = 20.0;
      } else if (stage.zone === PoseZone.RIGHT_MIRROR) {
        scale = 0.92;
        yawOffset = -20.0;
      } else if (stage.zone === PoseZone.DASHBOARD) {
        scale = 0.88;
        pitchOffset = -12.0;
      }

      zoneBaselines[stage.zone] = {
        zone: stage.zone,
        earMedian: Number((centerMed * scale).toFixed(4)),
        earMadScaled: Number(Math.max(centerMad, 0.015).toFixed(4)),
        pitchMedianDeg: Number((centerPitch + pitchOffset).toFixed(1)),
        yawMedianDeg: Number((centerYaw + yawOffset).toFixed(1)),
        sampleCount: 0,
      };
    }

    const calibratedZonesCaptured = Object.values(zoneBaselines).filter(
      (z) => z.sampleCount > 0
    ).length;
    const calibrationMode =
      calibratedZonesCaptured >= 4
        ? "FOUR_ZONE"
        : calibratedZonesCaptured >= 3
          ? "THREE_ZONE"
          : "CENTER_ONLY";

    // Fix 12: blink baseline measured from raw EAR during the CENTER step. Duration, rate and
    // amplitude are measured; RCR needs a velocity profile, so it keeps the prior/population value.
    const existing = this._existingProfile;
    let blinkDurationMedianMs = existing?.blinkDurationMedianMs ?? 235.0;
    let blinkDurationMadMs = existing?.blinkDurationMadMs ?? 40.0;
    let blinkFreqMedianPerMin = existing?.blinkFreqMedianPerMin ?? 16.0;
    let blinkFreqMadPerMin = existing?.blinkFreqMadPerMin ?? 4.5;
    let blinkAmplitudeMedian = existing?.blinkAmplitudeMedian ?? 0.14;
    let temporalBlinksSampled = existing?.temporalBlinksSampled ?? 0;
    let baselinePerclosPct = existing?.baselinePerclosPct ?? 3.5;
    const blinksSampled = this.blinksSampled;
    if (blinksSampled > 0) {
      const durs = this._sessionBlinks.map((b) => clip(b.durationMs, 70.0, 520.0));
      [blinkDurationMedianMs, blinkDurationMadMs] = computeMedianAndScaledMad(durs, 35.0);
      // Upper-quartile amplitude: blink minima at 15-30 fps under-read full closure.
      blinkAmplitudeMedian = clip(
        computePercentile(
          this._sessionBlinks.map((b) => b.amplitude),
          75
        ),
        0.04,
        0.38
      );
      const observedSec = Math.max(10.0, this._collectionSecByZone.get(PoseZone.CENTER) ?? 0);
      blinkFreqMedianPerMin = clip(blinksSampled / (observedSec / 60.0), 5.0, 38.0);
      blinkFreqMadPerMin = 4.5;
      temporalBlinksSampled = blinksSampled;
    }
    const measuredP80 = this._measuredCenterP80Perclos(blinkAmplitudeMedian, temporalBlinksSampled);
    if (measuredP80 !== null) {
      baselinePerclosPct = measuredP80;
    }

    this._generatedProfile = {
      driverId: this._driverId,
      engineType: "BROWSER",
      profileVersion: (this._existingProfile?.profileVersion ?? 0) + 1,
      profileUuid: generateProfileUuid(),
      contentHash: null,
      calibrationMode,
      centerEarMedian: Number(centerMed.toFixed(4)),
      centerEarMadScaled: Number(centerMad.toFixed(4)),
      blinkDurationMedianMs: Number(blinkDurationMedianMs.toFixed(1)),
      blinkDurationMadMs: Number(blinkDurationMadMs.toFixed(1)),
      blinkRcrMedian: this._existingProfile?.blinkRcrMedian ?? 0.95,
      blinkRcrMad: this._existingProfile?.blinkRcrMad ?? 0.18,
      blinkFreqMedianPerMin: Number(blinkFreqMedianPerMin.toFixed(2)),
      blinkFreqMadPerMin,
      neutralPitchDeg: Number(centerPitch.toFixed(1)),
      neutralYawDeg: Number(centerYaw.toFixed(1)),
      calibrationReliability: calibratedZonesCaptured >= 4 ? 0.92 : 0.82,
      activeCenterEarMedian: Number(centerMed.toFixed(4)),
      baselinePerclosPct: Number(baselinePerclosPct.toFixed(2)),
      blinkAmplitudeMedian: Number(blinkAmplitudeMedian.toFixed(4)),
      temporalBlinksSampled,
      temporalWindowSec: 120.0,
      sensitivityLevel: this._existingProfile?.sensitivityLevel ?? "STANDARD",
      version: 1,
      calibratedAt: new Date().toISOString(),
      neutralRotMat,
      calibrationIsMirrored: this._isMirrored,
      zoneBaselines,
    };
  }
}
