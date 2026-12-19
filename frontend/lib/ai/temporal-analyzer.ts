/**
 * DriveGuard — Multi-Window Temporal Event Analyzer in TypeScript.
 *
 * Direct, verified 1:1 port of backend/app/intelligence/temporal_analyzer.py.
 * Computes:
 * - Multi-window event buffering across 10s, 30s, and 60s observation horizons
 * - Active continuous eye closure duration tracking: closures are bridged across sampling gaps
 *   and unverified frames for up to 2 s (Fix 1); a 300 ms cap on the closure/reopen hysteresis
 *   band ends "closed" for a narrowed-but-open eye
 * - Face-loss context: lost while eyes closed / after a head drop (Fix 2)
 * - Off-road attentional dwell tracking (mirror checks <= 3000ms, dashboard <= 2000ms)
 * - Downward posture dwell tracking (DASHBOARD zone, relPitch <= -12 deg, |relYaw| < 14 deg)
 * - Nodding microsleep detection (Condition 1: closure >= 800ms & relPitch <= -15 deg;
 *   Condition 2: closure >= 500ms & 2.5s pitch drop >= 16 deg & relPitch <= -12 deg)
 * - Rolling 60s and 30s binocular blink kinematics (blink counts, mean duration, RCR)
 * - Rolling yawn counts and valid observed active yawn duration
 */

import {
  BlinkClassification,
  BlinkEvent,
  BlinkState,
  DriverFeatures,
  PoseZone,
  TemporalMetrics,
  YawnEvent,
} from "./types";

/**
 * Ocular-channel viability passed to TemporalAnalyzer.update (port of DrowsinessEngine).
 * Fix 1: a blink-kinematics gap (UNCERTAIN_GAP) only means blink *timing* is unreliable; a
 * valid EAR measurement is still a valid open/closed observation. Without this, sustained low
 * FPS (every frame > 250 ms apart) disabled eye-closure tracking entirely.
 */
export function computeOcularTrackingViable(
  features: DriverFeatures,
  confidenceOcularViable: boolean,
  isCalibrated: boolean,
  isOpticalAndFaceViable: boolean
): boolean {
  const blinkKinematicsOk =
    !features.blink.samplingGapDetected && features.blink.state !== BlinkState.UNCERTAIN_GAP;
  return (
    isCalibrated &&
    (confidenceOcularViable ||
      (isOpticalAndFaceViable && (features.ear.isValid || blinkKinematicsOk)))
  );
}

// Frame-rate check: median of the last 5 frame intervals, once at least 3 are known.
const FRAME_RATE_WINDOW_FRAMES = 5;
const MIN_FRAME_RATE_SAMPLES = 3;

export class TemporalAnalyzer {
  public window60sMs: number;
  public window30sMs: number;
  public noddingPitchDropDeg: number;
  public noddingMinClosureMs: number;
  public maxSamplingGapMs: number;
  public mirrorCheckMaxMs: number;
  public dashboardCheckMaxMs: number;
  public maxClosureBridgeMs: number;
  public faceLossMinClosureMs: number;
  public headDropPitchDeg: number;
  public headDropLookbackMs: number;
  public maxHysteresisHoldMs: number;
  public maxObservationGapMs: number;

  private _blinks: BlinkEvent[] = [];
  private _yawns: YawnEvent[] = [];
  private _pitchHistory: [number, number][] = []; // [tsMs, relPitchDeg]

  private _prevTsMs: number | null = null;
  private _closureStartTsMs: number | null = null;
  private _offRoadStartTsMs: number | null = null;
  private _downwardStartTsMs: number | null = null;
  private _faceLostStartTsMs: number | null = null;
  private _lastProcessedBlinkEndTs: number | null = null;
  private _lastProcessedYawnEndTs: number | null = null;
  private _lastMetrics: TemporalMetrics | null = null;

  // Fix 1 / Fix 2 / hysteresis-band-cap state
  private _lastClosedTsMs: number | null = null;
  private _faceLostWhileClosed: boolean = false;
  private _faceLostAfterHeadDrop: boolean = false;
  private _lastBelowClosureTsMs: number | null = null;
  private _bandReleased: boolean = false;
  // Recent valid head pitch, NOT cleared on pose-invalid frames.
  private _recentPose: [number, number][] = [];
  private _recentFrameIntervalsMs: number[] = [];

  constructor(options?: {
    window60sMs?: number;
    window30sMs?: number;
    noddingPitchDropDeg?: number;
    noddingMinClosureMs?: number;
    maxSamplingGapMs?: number;
    mirrorCheckMaxMs?: number;
    dashboardCheckMaxMs?: number;
    maxClosureBridgeMs?: number;
    faceLossMinClosureMs?: number;
    headDropPitchDeg?: number;
    headDropLookbackMs?: number;
    maxHysteresisHoldMs?: number;
    maxObservationGapMs?: number;
  }) {
    this.window60sMs = options?.window60sMs ?? 60_000.0;
    this.window30sMs = options?.window30sMs ?? 30_000.0;
    this.noddingPitchDropDeg = options?.noddingPitchDropDeg ?? -15.0;
    this.noddingMinClosureMs = options?.noddingMinClosureMs ?? 800.0;
    this.maxSamplingGapMs = options?.maxSamplingGapMs ?? 250.0;
    this.mirrorCheckMaxMs = options?.mirrorCheckMaxMs ?? 3000.0;
    this.dashboardCheckMaxMs = options?.dashboardCheckMaxMs ?? 2000.0;
    // Fix 1: a closure verified closed on both sides of a gap / unverified interval no
    // longer than this is ONE continuous closure (a dropped frame must not reset a microsleep timer).
    this.maxClosureBridgeMs = options?.maxClosureBridgeMs ?? 2000.0;
    // Fix 2: minimum verified closure before face loss to count as "lost while eyes closed".
    this.faceLossMinClosureMs = options?.faceLossMinClosureMs ?? 300.0;
    this.headDropPitchDeg = options?.headDropPitchDeg ?? -12.0;
    this.headDropLookbackMs = options?.headDropLookbackMs ?? 1000.0;
    // Hysteresis-band cap: EAR above closure but below reopen for longer than this is a
    // narrowed-but-open eye, so the closure timer ends.
    this.maxHysteresisHoldMs = options?.maxHysteresisHoldMs ?? 300.0;
    // Head-pose dwell and nod timers: a gap up to this long is a slow camera. If the driver is in
    // the same posture before and after it, the time between counts, so warnings are not late.
    // A longer gap is a camera freeze: the timers restart. Never below maxSamplingGapMs.
    this.maxObservationGapMs = Math.max(options?.maxObservationGapMs ?? 1500.0, this.maxSamplingGapMs);
  }

  /** True if valid head pose within the lookback window shows a downward slump. */
  private _recentHeadDrop(ts: number): boolean {
    // Slow camera: look back further, otherwise 3 samples never fit in the window.
    const lookbackMs = this.headDropLookbackMs * (this._isLowFrameRate() ? 2.0 : 1.0);
    const recent = this._recentPose
      .filter(([t]) => ts - t <= lookbackMs)
      .map(([, p]) => p);
    // Require several consistent samples so one noisy frame cannot trigger it.
    if (recent.length < 3) return false;
    const last3 = recent.slice(-3).sort((a, b) => a - b);
    const last = last3[1];
    if (last <= this.headDropPitchDeg) return true;
    return Math.max(...recent) - last >= 10.0 && last <= this.headDropPitchDeg / 2.0;
  }

  /** True when the typical recent frame interval exceeds maxSamplingGapMs. */
  private _isLowFrameRate(): boolean {
    return this._frameIntervalMs() > this.maxSamplingGapMs;
  }

  /** Median of the recent frame intervals (0 until enough frames), so one hiccup is ignored. */
  private _frameIntervalMs(): number {
    if (this._recentFrameIntervalsMs.length < MIN_FRAME_RATE_SAMPLES) return 0.0;
    const ordered = [...this._recentFrameIntervalsMs].sort((a, b) => a - b);
    return ordered[Math.floor(ordered.length / 2)];
  }

  /**
   * Hold an in-flight closure through an unverified interval (eyes not measurable, face
   * present). The duration is FROZEN at the last verified-closed observation; unverified time
   * never escalates on its own. Returns 0 (and drops the closure) once the bridge expires.
   */
  private _holdClosure(ts: number): number {
    if (
      this._closureStartTsMs !== null &&
      this._lastClosedTsMs !== null &&
      ts - this._lastClosedTsMs <= this.maxClosureBridgeMs
    ) {
      return this._lastClosedTsMs - this._closureStartTsMs;
    }
    this._closureStartTsMs = null;
    this._lastClosedTsMs = null;
    return 0.0;
  }

  private _makeDefaultMetrics(): TemporalMetrics {
    return {
      timestampMs: 0.0,
      activeClosureDurationMs: 0.0,
      activeOffRoadDwellMs: 0.0,
      isMirrorCheckContext: false,
      isDashboardCheckContext: false,
      isNoddingMicrosleep: false,
      blinkCount60s: 0,
      blinkCount30s: 0,
      meanBlinkDurationMs60s: 0.0,
      prolongedBlinkCount60s: 0,
      severeBlinkCount60s: 0,
      meanRcr60s: 1.0,
      yawnCount60s: 0,
      yawnCount30s: 0,
      activeYawnDurationMs: 0.0,
      perclosPct: 0.0,
      perclosCoveragePct: 0.0,
      perclosIsReliable: false,
      effectivePerclosPct: null,
      hasFace: false,
      faceLostDurationMs: 0.0,
      isEyeClosed: null,
      completedBlink: null,
      downwardDwellMs: 0.0,
    };
  }

  public update(
    features: DriverFeatures,
    isReliable: boolean = true,
    isOcularViable?: boolean | null
  ): TemporalMetrics {
    const ts = features.timestampMs;

    // ------------------------------------------------------------------
    // 0. Timestamp Validation & Integrity Guard
    // ------------------------------------------------------------------
    if (!Number.isFinite(ts) || ts < 0.0) {
      return this._lastMetrics ?? this._makeDefaultMetrics();
    }

    let dtMs = 0.0;
    if (this._prevTsMs !== null) {
      dtMs = ts - this._prevTsMs;
      if (dtMs <= 0.0) {
        return this._lastMetrics ?? this._makeDefaultMetrics();
      }
    }

    // Decouple actual camera sampling gap from ocular tracking gap
    const isCameraSamplingGap = this._prevTsMs !== null && dtMs > this.maxSamplingGapMs;
    const blinkGapSignal =
      Boolean(features.blink.samplingGapDetected) ||
      features.blink.state === BlinkState.UNCERTAIN_GAP;
    const isOcularGap = isCameraSamplingGap || blinkGapSignal;
    // Slow frames keep the head-pose timers; only a freeze restarts them.
    const isCameraFreeze = this._prevTsMs !== null && dtMs > this.maxObservationGapMs;
    if (this._prevTsMs !== null) {
      this._recentFrameIntervalsMs.push(dtMs);
      if (this._recentFrameIntervalsMs.length > FRAME_RATE_WINDOW_FRAMES) this._recentFrameIntervalsMs.shift();
    }

    // ------------------------------------------------------------------
    // 1. Face Loss Tracking
    // ------------------------------------------------------------------
    let faceLostDurationMs = 0.0;
    const wasFaceLost = this._faceLostStartTsMs !== null;
    if (!features.hasFace) {
      if (this._faceLostStartTsMs === null) {
        this._faceLostStartTsMs = ts;
        // Fix 2: classify WHY tracking was lost, using state from just before loss.
        const closureInFlight =
          this._closureStartTsMs !== null &&
          this._lastClosedTsMs !== null &&
          ts - this._lastClosedTsMs <= this.maxClosureBridgeMs &&
          this._lastClosedTsMs - this._closureStartTsMs >= this.faceLossMinClosureMs;
        this._faceLostWhileClosed = closureInFlight;
        this._faceLostAfterHeadDrop = this._recentHeadDrop(ts);
        if (!closureInFlight) {
          this._closureStartTsMs = null;
          this._lastClosedTsMs = null;
        }
      }
      faceLostDurationMs = Math.max(0.0, ts - this._faceLostStartTsMs);
      this._offRoadStartTsMs = null;
      this._pitchHistory = [];
    } else {
      this._faceLostStartTsMs = null;
      faceLostDurationMs = 0.0;
      if (wasFaceLost) {
        // Face is back. If eyes were closed when it was lost, anchor the bridge window at the
        // return moment so a still-closed eye continues the SAME closure.
        if (this._faceLostWhileClosed && this._closureStartTsMs !== null) {
          this._lastClosedTsMs = ts;
        }
        this._faceLostWhileClosed = false;
        this._faceLostAfterHeadDrop = false;
      }
    }

    // ------------------------------------------------------------------
    // 2. Continuous Eye Closure Tracking
    // ------------------------------------------------------------------
    const ocularChannelViable =
      isOcularViable === undefined || isOcularViable === null
        ? isReliable
        : Boolean(isOcularViable);

    let isEyeClosedVal: boolean | null = null;
    let activeClosureDurationMs = 0.0;
    let closureBridged = false;

    if (!features.hasFace) {
      isEyeClosedVal = null;
      if (this._faceLostWhileClosed && this._closureStartTsMs !== null) {
        // Eyes were closed when the face disappeared (classic microsleep slump):
        // assume still closed and keep counting until the face is seen again.
        activeClosureDurationMs = ts - this._closureStartTsMs;
        closureBridged = true;
      } else {
        activeClosureDurationMs = 0.0;
      }
    } else if (!ocularChannelViable) {
      isEyeClosedVal = null;
      activeClosureDurationMs = this._holdClosure(ts);
      closureBridged = activeClosureDurationMs > 0.0;
    } else {
      const earValid = features.hasFace && features.ear.isValid;
      const blinkValid =
        features.hasFace &&
        !features.blink.samplingGapDetected &&
        features.blink.state !== BlinkState.UNCERTAIN_GAP;

      const earClosed = earValid && features.ear.isClosed;
      let blinkClosed = blinkValid && features.blink.isEyeClosed;
      if (earClosed) {
        this._lastBelowClosureTsMs = ts;
        this._bandReleased = false;
      } else if (!blinkClosed) {
        this._bandReleased = false;
      } else if (
        earValid &&
        (this._bandReleased ||
          this._lastBelowClosureTsMs === null ||
          ts - this._lastBelowClosureTsMs > this.maxHysteresisHoldMs)
      ) {
        // Eye above the closure line for too long while the detector still holds "closed":
        // narrowed but open. Count as open for the closure timer.
        this._bandReleased = true;
        blinkClosed = false;
      }

      if (earClosed || blinkClosed) {
        isEyeClosedVal = true;
      } else if (earValid && blinkValid) {
        isEyeClosedVal = false;
      } else if (earValid && !features.ear.isClosed && !blinkValid) {
        isEyeClosedVal = false;
      } else {
        isEyeClosedVal = null;
      }

      if (isEyeClosedVal === true) {
        // Fix 1: verified closed. Continue the in-flight closure if the previous verified-closed
        // observation is within the bridge window, even across a sampling gap or an
        // UNCERTAIN_GAP frame. Only a VERIFIED OPEN observation (or a longer gap) ends it.
        if (
          this._closureStartTsMs === null ||
          this._lastClosedTsMs === null ||
          ts - this._lastClosedTsMs > this.maxClosureBridgeMs
        ) {
          this._closureStartTsMs = ts;
        } else if (isOcularGap) {
          closureBridged = true;
        }
        this._lastClosedTsMs = ts;
        const rawClosureDuration = ts - this._closureStartTsMs;
        // Blend with the kinematic detector's sub-frame closure duration, but never across a
        // band release (the detector's closure began earlier).
        let kinMs = features.blink.currentClosureDurationMs;
        if (kinMs > rawClosureDuration + this.maxHysteresisHoldMs) {
          kinMs = rawClosureDuration;
        }
        activeClosureDurationMs = Math.max(rawClosureDuration, kinMs);
      } else if (isEyeClosedVal === false) {
        this._closureStartTsMs = null;
        this._lastClosedTsMs = null;
        activeClosureDurationMs = 0.0;
      } else {
        // Unverified eye state: hold an in-flight closure for the bridge window.
        activeClosureDurationMs = this._holdClosure(ts);
        closureBridged = activeClosureDurationMs > 0.0;
      }
    }

    // ------------------------------------------------------------------
    // 3. Off-Road Gaze Dwell & Cockpit Context
    // ------------------------------------------------------------------
    const zone = features.headPose.zone;
    const isOffRoad =
      features.hasFace &&
      features.headPose.isValid &&
      zone !== PoseZone.CENTER &&
      zone !== PoseZone.UNKNOWN;

    let activeOffRoadDwellMs = 0.0;
    if (isCameraFreeze) {
      if (isOffRoad) {
        this._offRoadStartTsMs = ts;
      } else {
        this._offRoadStartTsMs = null;
      }
      activeOffRoadDwellMs = 0.0;
    } else if (isOffRoad) {
      if (this._offRoadStartTsMs === null) {
        this._offRoadStartTsMs = ts;
      }
      activeOffRoadDwellMs = Math.max(0.0, ts - this._offRoadStartTsMs);
    } else {
      this._offRoadStartTsMs = null;
      activeOffRoadDwellMs = 0.0;
    }

    const isMirrorCheckContext =
      (zone === PoseZone.LEFT_MIRROR || zone === PoseZone.RIGHT_MIRROR) &&
      activeOffRoadDwellMs <= this.mirrorCheckMaxMs;
    const isDashboardCheckContext =
      zone === PoseZone.DASHBOARD &&
      activeOffRoadDwellMs <= this.dashboardCheckMaxMs;

    // ------------------------------------------------------------------
    // 3b. Downward Head Posture Dwell Tracking (matches Python temporal_analyzer.py)
    // ------------------------------------------------------------------
    const isDownwardPosture =
      features.hasFace &&
      features.headPose.isValid &&
      features.headPose.zone === PoseZone.DASHBOARD &&
      features.headPose.relPitchDeg <= -12.0 &&
      Math.abs(features.headPose.relYawDeg) < 14.0;

    let downwardDwellMs = 0.0;
    if (isCameraFreeze) {
      if (isDownwardPosture) {
        this._downwardStartTsMs = ts;
      } else {
        this._downwardStartTsMs = null;
      }
      downwardDwellMs = 0.0;
    } else if (isDownwardPosture) {
      if (this._downwardStartTsMs === null) {
        this._downwardStartTsMs = ts;
      }
      downwardDwellMs = Math.max(0.0, ts - this._downwardStartTsMs);
    } else {
      this._downwardStartTsMs = null;
      downwardDwellMs = 0.0;
    }

    // ------------------------------------------------------------------
    // 4. Nodding Microsleep Detection (Conditions 1 & 2, 2.5s pitch window)
    // ------------------------------------------------------------------
    const isPoseInvalid =
      !features.hasFace ||
      !features.headPose.isValid ||
      features.headPose.zone === PoseZone.UNKNOWN;
    if (isCameraFreeze || isPoseInvalid) {
      this._pitchHistory = [];
    }

    // Fix 2: retain recent valid pitch (independent of _pitchHistory clearing) so a head drop
    // that precedes face loss can still be recognised at loss onset.
    if (
      features.hasFace &&
      features.headPose.isValid &&
      features.headPose.zone !== PoseZone.UNKNOWN
    ) {
      this._recentPose.push([ts, features.headPose.relPitchDeg]);
    }
    while (
      this._recentPose.length > 0 &&
      ts - this._recentPose[0][0] > this.headDropLookbackMs * 2.0
    ) {
      this._recentPose.shift();
    }

    let isNoddingMicrosleep = false;
    if (
      features.hasFace &&
      features.headPose.isValid &&
      features.headPose.zone !== PoseZone.UNKNOWN
    ) {
      const relPitch = features.headPose.relPitchDeg;
      this._pitchHistory.push([ts, relPitch]);
      // Expire pitch older than 2.5s
      while (this._pitchHistory.length > 0 && ts - this._pitchHistory[0][0] > 2500.0) {
        this._pitchHistory.shift();
      }

      // Nodding Condition 1: Sustained closure >= 800 ms + downward slump <= -15 deg
      if (
        activeClosureDurationMs >= this.noddingMinClosureMs &&
        relPitch <= this.noddingPitchDropDeg
      ) {
        isNoddingMicrosleep = true;
      }

      // Nodding Condition 2: Sudden downward pitch drop >= 16 deg while eyes closed >= 500 ms
      if (this._pitchHistory.length >= 2 && activeClosureDurationMs >= 500.0) {
        let maxPitchRecent = -Infinity;
        for (let i = 0; i < this._pitchHistory.length; i++) {
          if (this._pitchHistory[i][1] > maxPitchRecent) {
            maxPitchRecent = this._pitchHistory[i][1];
          }
        }
        if (maxPitchRecent - relPitch >= 16.0 && relPitch <= -12.0) {
          isNoddingMicrosleep = true;
        }
      }
    }

    // ------------------------------------------------------------------
    // 5. Blink History Accumulation & Binocular Kinematic Aggregation
    // ------------------------------------------------------------------
    const completedBlink = features.blink.completedBlink;
    let newCompletedBlink: BlinkEvent | null = null;
    if (
      completedBlink !== null &&
      completedBlink.endTsMs !== this._lastProcessedBlinkEndTs
    ) {
      this._blinks.push(completedBlink);
      this._lastProcessedBlinkEndTs = completedBlink.endTsMs;
      newCompletedBlink = completedBlink;
    }

    // Expire blinks older than 60s
    while (
      this._blinks.length > 0 &&
      ts - this._blinks[0].endTsMs > this.window60sMs
    ) {
      this._blinks.shift();
    }

    const cutoff30s = ts - this.window30sMs;
    const blinks30s = this._blinks.filter((b) => b.endTsMs >= cutoff30s);

    // Only valid binocular blinks contribute to rolling binocular fatigue statistics
    const binocularBlinks60s = this._blinks.filter(
      (b) => b.isBinocular && b.classification !== BlinkClassification.UNCERTAIN
    );
    const binocularBlinks30s = blinks30s.filter(
      (b) => b.isBinocular && b.classification !== BlinkClassification.UNCERTAIN
    );

    const blinkCount60s = binocularBlinks60s.length;
    const blinkCount30s = binocularBlinks30s.length;

    let meanBlinkDurationMs60s = 0.0;
    let prolongedBlinkCount60s = 0;
    let prolongedOnlyCount60s = 0;
    let shortCount60s = 0;
    let shortSum60s = 0.0;
    let severeBlinkCount60s = 0;
    let rcrSum = 0.0;
    let rcrCount = 0;

    if (blinkCount60s > 0) {
      for (const b of binocularBlinks60s) {
        meanBlinkDurationMs60s += b.durationMs;
        if (
          b.classification === BlinkClassification.PROLONGED ||
          b.classification === BlinkClassification.MICROSLEEP_CANDIDATE
        ) {
          prolongedBlinkCount60s++;
        }
        if (b.classification === BlinkClassification.PROLONGED) {
          prolongedOnlyCount60s++;
        }
        if (b.classification !== BlinkClassification.MICROSLEEP_CANDIDATE) {
          shortCount60s++;
          shortSum60s += b.durationMs;
        }
        if (b.durationMs >= 500.0) {
          severeBlinkCount60s++;
        }
        if (b.isKinematicsReliable && b.rcr > 0.0) {
          rcrSum += b.rcr;
          rcrCount++;
        }
      }
      meanBlinkDurationMs60s /= blinkCount60s;
    }
    const shortMean60s = shortCount60s > 0 ? shortSum60s / shortCount60s : 0.0;
    const meanRcr60s = rcrCount > 0 ? rcrSum / rcrCount : 1.0;

    // ------------------------------------------------------------------
    // 6. Yawn History Accumulation
    // ------------------------------------------------------------------
    const completedYawn = features.mar.completedYawn;
    if (
      completedYawn !== null &&
      completedYawn.endTsMs !== this._lastProcessedYawnEndTs
    ) {
      this._yawns.push(completedYawn);
      this._lastProcessedYawnEndTs = completedYawn.endTsMs;
    }

    while (
      this._yawns.length > 0 &&
      ts - this._yawns[0].endTsMs > this.window60sMs
    ) {
      this._yawns.shift();
    }

    const yawns30s = this._yawns.filter((y) => y.endTsMs >= cutoff30s);
    const activeYawnDurationMs =
      features.mar.isValid && features.mar.isYawnInProgress
        ? features.mar.observedYawnDurationMs
        : 0.0;

    this._prevTsMs = ts;

    const metrics: TemporalMetrics = {
      timestampMs: ts,
      activeClosureDurationMs,
      activeOffRoadDwellMs,
      isMirrorCheckContext,
      isDashboardCheckContext,
      isNoddingMicrosleep,
      blinkCount60s,
      blinkCount30s,
      meanBlinkDurationMs60s,
      prolongedBlinkCount60s,
      severeBlinkCount60s,
      meanRcr60s,
      yawnCount60s: this._yawns.length,
      yawnCount30s: yawns30s.length,
      activeYawnDurationMs,
      perclosPct: features.perclos.perclosPct,
      perclosCoveragePct: features.perclos.coveragePct,
      perclosIsReliable: features.perclos.isReliable,
      effectivePerclosPct: features.perclos.effectivePerclosPct,
      hasFace: features.hasFace,
      faceLostDurationMs,
      isEyeClosed: isEyeClosedVal,
      completedBlink: newCompletedBlink,
      downwardDwellMs,
      faceLostWhileClosed: !features.hasFace && this._faceLostWhileClosed,
      faceLostAfterHeadDrop: !features.hasFace && this._faceLostAfterHeadDrop,
      isInMirrorZone:
        isOffRoad && (zone === PoseZone.LEFT_MIRROR || zone === PoseZone.RIGHT_MIRROR),
      closureBridged,
      prolongedOnlyCount60s,
      blinkCountExclMicrosleep60s: shortCount60s,
      meanBlinkDurationExclMicrosleepMs60s: shortMean60s,
      isLowFrameRate: this._isLowFrameRate(),
      frameIntervalMs: this._frameIntervalMs(),
    };
    this._lastMetrics = metrics;
    return metrics;
  }

  /**
   * Forget completed blinks and yawns without touching live timers or the "last processed"
   * markers. Called when calibration finishes: blinks made while following calibration prompts
   * must not count toward the 60 s rules of the new monitoring session.
   */
  public clearEventHistory(): void {
    this._blinks = [];
    this._yawns = [];
    this._lastMetrics = null;
  }

  public reset(): void {
    this._recentFrameIntervalsMs = [];
    this._lastClosedTsMs = null;
    this._faceLostWhileClosed = false;
    this._faceLostAfterHeadDrop = false;
    this._lastBelowClosureTsMs = null;
    this._bandReleased = false;
    this._recentPose = [];
    this._blinks = [];
    this._yawns = [];
    this._pitchHistory = [];
    this._prevTsMs = null;
    this._closureStartTsMs = null;
    this._offRoadStartTsMs = null;
    this._downwardStartTsMs = null;
    this._faceLostStartTsMs = null;
    this._lastProcessedBlinkEndTs = null;
    this._lastProcessedYawnEndTs = null;
    this._lastMetrics = null;
  }
}
