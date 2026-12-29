/**
 * DriveGuard — Unified Driver Feature Extractor with PDBP Personalization in TypeScript.
 *
 * Direct, verified port of backend/app/features/feature_extractor.py.
 * Coordinates:
 * - EAR extraction (yaw-weighted and relative-pitch-compensated)
 * - Head pose estimation (Euler angles and cockpit zone with 1.5° hysteresis)
 * - Mouth Aspect Ratio & Yawn detection
 * - Blink kinematics state machine with sub-frame interpolation
 * - Rolling PERCLOS (P80): the eye counts as closed only when >= 80 % closed (Fix 10)
 * - Personalised DASHBOARD pitch boundary from calibration
 * - Strict PDBP profile normalization & feasibility gating (disables ocular classification when uncalibrated)
 * - Dynamic PDBP zone baseline threshold latching (prevents threshold jumps during in-flight blinks)
 */

import { BlinkKinematicsDetector } from "./blink-detector";
import type { CalibrationFitReference } from "./calibration-fit";
import { extractEyeAspectRatio } from "./ear";
import {
  DEFAULT_DASHBOARD_PITCH_DEG,
  estimateHeadPose,
  personalDashboardPitchBoundary,
} from "./head-pose";
import { YawnDetector } from "./mar";
import { computeOriginalClosureThreshold } from "./pdbp-calibration";
import { computePerclosP80Threshold, estimateClosedFraction, PerclosCalculator } from "./perclos";
import { normalizeDriverProfile, type ZoneThresholdPair } from "./profile-normalizer";
import {
  BlinkState,
  type DriverBehaviourProfileData,
  type DriverFeatures,
  type NormalizedLandmark,
  PoseZone,
} from "./types";

export class DriverFeatureExtractor {
  public blinkDetector: BlinkKinematicsDetector;
  public perclosCalculator: PerclosCalculator;
  public yawnDetector: YawnDetector;

  private _profile: DriverBehaviourProfileData | null = null;
  private _zoneThresholds: Map<PoseZone, ZoneThresholdPair> = new Map();
  private _latchedThresholds: { closureThreshold: number; reopenThreshold: number } | null = null;
  private _currentActiveThresholds: { closureThreshold: number; reopenThreshold: number } = {
    closureThreshold: 0.2,
    reopenThreshold: 0.23,
  };
  private _isProfileCalibrated: boolean = false;
  private _isProfileFeasible: boolean = false;
  private _profileRejectionReason: string | null = "NO_PROFILE";
  private _isMirrored: boolean = false;
  private _lastZone: PoseZone | null = null;
  // Fix 10: raw P80 EAR thresholds per zone for the active profile (cleared on setProfile).
  private _p80Cache: Map<PoseZone, number> = new Map();
  private _dashboardPitchBoundaryDeg: number = DEFAULT_DASHBOARD_PITCH_DEG;
  public currentPerclosThreshold: number | null = null;
  /** Reopen threshold used on the last extracted frame (recorded so sessions can be replayed exactly). */
  public lastReopenThreshold: number = 0.23;

  constructor(options?: {
    profile?: DriverBehaviourProfileData | unknown | null;
    isMirrored?: boolean;
    closureThreshold?: number;
    reopenThreshold?: number;
  }) {
    this._isMirrored = options?.isMirrored ?? false;
    const defaultClosure = options?.closureThreshold ?? 0.2;
    const defaultReopen = options?.reopenThreshold ?? 0.23;

    this.blinkDetector = new BlinkKinematicsDetector({
      closureThreshold: defaultClosure,
      reopenThreshold: defaultReopen,
    });
    this.perclosCalculator = new PerclosCalculator();
    this.yawnDetector = new YawnDetector();

    if (options?.profile !== undefined) {
      this.setProfile(options.profile);
    }
  }

  public get isProfileCalibrated(): boolean {
    return this._isProfileCalibrated;
  }

  public get isProfileFeasible(): boolean {
    return this._isProfileFeasible;
  }

  public get profileRejectionReason(): string | null {
    return this._profileRejectionReason;
  }

  public get activeClosureThreshold(): number {
    return this._latchedThresholds
      ? this._latchedThresholds.closureThreshold
      : this._currentActiveThresholds.closureThreshold;
  }

  public get activeReopenThreshold(): number {
    return this._latchedThresholds
      ? this._latchedThresholds.reopenThreshold
      : this._currentActiveThresholds.reopenThreshold;
  }

  public get normalizedProfile(): DriverBehaviourProfileData | null {
    return this._profile;
  }

  /**
   * CENTER closure limit and calibrated open-eye EAR of the active profile, else null.
   * The limit is the original closure line, before CLOSURE_LINE_SCALE: whether a calibration still
   * fits the driver does not depend on where the alert line is set.
   */
  public get centerOpenEyeReference(): CalibrationFitReference | null {
    const center = this._zoneThresholds.get(PoseZone.CENTER);
    if (!this._isProfileCalibrated || !this._isProfileFeasible || !center || !this._profile) {
      return null;
    }
    return {
      closureLimit: computeOriginalClosureThreshold(center.earMedian, center.earMadScaled),
      openEar: this._profile.centerEarMedian,
    };
  }

  public setProfile(rawProfile: DriverBehaviourProfileData | unknown | null): void {
    const normalized = normalizeDriverProfile(rawProfile);
    this._profile = normalized.profile;
    this._zoneThresholds = normalized.zoneThresholds;
    this._isProfileCalibrated = normalized.isCalibrated;
    this._isProfileFeasible = normalized.isFeasible;
    this._profileRejectionReason = normalized.rejectionReason;
    this._latchedThresholds = null;
    this._p80Cache.clear();
    this._dashboardPitchBoundaryDeg = this._computeDashboardPitchBoundary();

    if (!normalized.isCalibrated || !normalized.isFeasible) {
      this._currentActiveThresholds = { closureThreshold: 0.2, reopenThreshold: 0.23 };
      this.blinkDetector.updateThresholds(0.2, 0.23);
      return;
    }

    const centerZoneT = this._zoneThresholds.get(PoseZone.CENTER);
    if (centerZoneT) {
      this._currentActiveThresholds = {
        closureThreshold: centerZoneT.closureThreshold,
        reopenThreshold: centerZoneT.reopenThreshold,
      };
      this.blinkDetector.updateThresholds(
        centerZoneT.closureThreshold,
        centerZoneT.reopenThreshold
      );
    }
  }

  /**
   * Relative-pitch DASHBOARD boundary for the active profile: halfway between the driver's
   * calibrated CENTER and DASHBOARD head pitch (clamped -14..-6°); -6° without a profile.
   */
  public get currentDashboardPitchBoundaryDeg(): number {
    return this._dashboardPitchBoundaryDeg;
  }

  private _computeDashboardPitchBoundary(): number {
    const profile = this._profile;
    if (!profile) return DEFAULT_DASHBOARD_PITCH_DEG;
    const baselines = profile.zoneBaselines || {};
    const zc = baselines[PoseZone.CENTER];
    const zd = baselines[PoseZone.DASHBOARD];
    const centerPitch = zc ? zc.pitchMedianDeg : profile.neutralPitchDeg;
    return personalDashboardPitchBoundary(
      centerPitch,
      zd ? zd.pitchMedianDeg : null,
      zd ? zd.sampleCount : 0
    );
  }

  /**
   * Fix 10: EAR below which the eye counts as >= 80 % closed for PERCLOS (P80) in `zone`.
   * The blink/microsleep closure threshold is unchanged; PERCLOS alone uses this stricter line.
   */
  private _perclosP80Threshold(zone: PoseZone, closureThreshold: number): number {
    const profile = this._profile;
    if (!profile) return closureThreshold;
    let raw = this._p80Cache.get(zone);
    if (raw === undefined) {
      const baselines = profile.zoneBaselines || {};
      const zb = baselines[zone] || baselines[PoseZone.CENTER];
      const openEar = zb ? zb.earMedian : profile.centerEarMedian;
      const fraction = estimateClosedFraction(
        profile.blinkAmplitudeMedian,
        profile.temporalBlinksSampled,
        profile.centerEarMedian
      );
      raw = computePerclosP80Threshold(openEar, Number.POSITIVE_INFINITY, fraction);
      this._p80Cache.set(zone, raw);
    }
    return Math.min(closureThreshold, raw);
  }

  public setIsMirrored(mirrored: boolean): void {
    this._isMirrored = mirrored;
  }

  public extract(
    landmarks: ArrayLike<NormalizedLandmark> | null,
    timestampMs: number,
    frameWidth: number = 640,
    frameHeight: number = 480,
    facialTransformMatrix?: ArrayLike<number> | number[][] | null
  ): DriverFeatures {
    const hasFace = Boolean(landmarks && landmarks.length >= 468);
    const ts = Number(timestampMs);
    const aspectRatio = frameWidth > 0 && frameHeight > 0 ? frameWidth / frameHeight : 16.0 / 9.0;

    // 1. Head Pose Estimation (passes _lastZone to enable 1.5° zone hysteresis)
    const headPose = hasFace
      ? estimateHeadPose(
          landmarks!,
          frameWidth,
          frameHeight,
          this._profile?.neutralPitchDeg ?? 0.0,
          this._profile?.neutralYawDeg ?? 0.0,
          this._profile?.neutralRotMat ?? null,
          this._isMirrored,
          this._lastZone,
          facialTransformMatrix,
          this._profile?.calibrationIsMirrored ?? null,
          this._dashboardPitchBoundaryDeg
        )
      : {
          pitchDeg: 0.0,
          yawDeg: 0.0,
          rollDeg: 0.0,
          zone: PoseZone.UNKNOWN,
          isLookingAway: false,
          isValid: false,
          relPitchDeg: 0.0,
          relYawDeg: 0.0,
          relRollDeg: 0.0,
          rotMat: null,
        };

    this._lastZone = hasFace && headPose.isValid ? headPose.zone : null;

    // 2. Resolve Thresholds with Blink Latching
    const ocularClassificationAllowed = this._isProfileCalibrated && this._isProfileFeasible;
    const targetZone = headPose.isValid ? headPose.zone : PoseZone.CENTER;
    const zoneT =
      this._zoneThresholds.get(targetZone) ||
      this._zoneThresholds.get(PoseZone.CENTER) ||
      this._currentActiveThresholds;

    // Latching logic: do not alter thresholds during an in-flight blink
    const isBlinkInFlight =
      this.blinkDetector.state !== BlinkState.OPEN &&
      this.blinkDetector.state !== BlinkState.UNCERTAIN_GAP;

    if (ocularClassificationAllowed) {
      if (isBlinkInFlight) {
        if (!this._latchedThresholds) {
          this._latchedThresholds = { ...this._currentActiveThresholds };
        }
      } else {
        this._latchedThresholds = null;
        if (
          this._currentActiveThresholds.closureThreshold !== zoneT.closureThreshold ||
          this._currentActiveThresholds.reopenThreshold !== zoneT.reopenThreshold
        ) {
          this._currentActiveThresholds = {
            closureThreshold: zoneT.closureThreshold,
            reopenThreshold: zoneT.reopenThreshold,
          };
          this.blinkDetector.updateThresholds(zoneT.closureThreshold, zoneT.reopenThreshold);
        }
      }
    } else {
      this._latchedThresholds = null;
    }

    const effectiveClosureThreshold = this._latchedThresholds
      ? this._latchedThresholds.closureThreshold
      : this._currentActiveThresholds.closureThreshold;
    const effectiveReopenThreshold = this._latchedThresholds
      ? this._latchedThresholds.reopenThreshold
      : this._currentActiveThresholds.reopenThreshold;
    this.lastReopenThreshold = effectiveReopenThreshold;

    // 3. EAR Feature Extraction (uses relative pitch headPose.relPitchDeg for pitch compensation)
    const rawEarResult =
      hasFace && landmarks
        ? extractEyeAspectRatio(
            landmarks,
            headPose.relYawDeg,
            headPose.relPitchDeg,
            aspectRatio,
            effectiveClosureThreshold,
            true,
            this._isMirrored,
            effectiveReopenThreshold
          )
        : {
            leftEar: 0.0,
            rightEar: 0.0,
            weightedEar: 0.0,
            compensatedEar: 0.0,
            closureThreshold: effectiveClosureThreshold,
            isLeftClosed: false,
            isRightClosed: false,
            isClosed: false,
            isValid: false,
            rawEar: 0.0,
            isLeftValid: false,
            isRightValid: false,
            isGeometricValid: false,
          };

    // Strict calibrated feasibility gate: when uncalibrated, preserve raw EAR numbers
    // for calibration capture / diagnostics, but disable ocular closure classification.
    const ear = ocularClassificationAllowed
      ? rawEarResult
      : {
          ...rawEarResult,
          isLeftClosed: false,
          isRightClosed: false,
          isClosed: false,
          isValid: false,
        };

    // 4. Blink Kinematics Detection (disabled when uncalibrated)
    const blink = this.blinkDetector.update(
      ear.leftEar,
      ear.rightEar,
      ear.weightedEar,
      ts,
      hasFace && ear.isValid && ocularClassificationAllowed,
      ear.compensatedEar,
      ear.isLeftValid && ocularClassificationAllowed,
      ear.isRightValid && ocularClassificationAllowed
    );

    // 5. PERCLOS (P80): eye counts as closed only when >= 80 % closed (Fix 10).
    const p80Threshold = this._perclosP80Threshold(targetZone, effectiveClosureThreshold);
    this.currentPerclosThreshold = p80Threshold;
    const perclos = this.perclosCalculator.update(
      ts,
      hasFace && ear.isValid && ocularClassificationAllowed ? ear.weightedEar < p80Threshold : null,
      hasFace && ocularClassificationAllowed,
      ear.isValid && ocularClassificationAllowed
    );

    // 6. Mouth Aspect Ratio & Yawn Detection
    const mar = this.yawnDetector.update(
      landmarks || [],
      ts,
      aspectRatio,
      hasFace,
      true,
      headPose.isLookingAway
    );

    const summaryText = !hasFace
      ? "FACE: LOST"
      : !ocularClassificationAllowed
        ? `CALIBRATION REQUIRED | Raw EAR: ${rawEarResult.weightedEar.toFixed(2)} | Pose: ${headPose.zone}`
        : `EAR: ${ear.compensatedEar.toFixed(2)} | PERCLOS: ${perclos.perclosPct.toFixed(1)}% | Blinks: ${blink.totalBlinkCount} | Pose: ${headPose.zone} | MAR: ${mar.mar.toFixed(2)}`;

    return {
      timestampMs: ts,
      hasFace,
      ear,
      headPose,
      mar,
      blink,
      perclos,
      summaryText,
    };
  }

  public reset(): void {
    this.blinkDetector.reset();
    this.perclosCalculator.reset();
    this.yawnDetector.reset();
    this._latchedThresholds = null;
    this._lastZone = null;
  }
}
