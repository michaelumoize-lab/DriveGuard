/**
 * DriveGuard — Calibration fit check.
 *
 * Early in each monitoring run, compares how open the driver's eyes usually are today with the saved
 * calibration, so a profile that no longer fits can be reported.
 *
 * Advisory only: it never changes a threshold, an alert or the operational state. It cannot tell a
 * tired driver from a badly fitting profile, so the message asks the driver to recalibrate when
 * alert.
 *
 * Mirrors `backend/app/features/calibration_fit.py`; covered by the golden parity harness.
 */

import type { CalibrationFit } from "@/types/telemetry";

/** Usable driving time to measure: enough for several blinks and glances to average out. */
export const FIT_USABLE_TIME_MS = 20_000;
/** Stop waiting after this long, so "could not check" is reported, not an old measurement. */
export const FIT_TIMEOUT_MS = 60_000;
/** A frame counts for at most this long, the credit cap used elsewhere for slow cameras. */
export const FIT_MAX_FRAME_CREDIT_MS = 250;
/** Below the yawn hold level (0.45): a widely open mouth already narrows the eyes. */
export const FIT_MAX_MAR = 0.35;
/**
 * Open eyes less than 15 % above the closure limit: ordinary narrowing reads as closed. On 35
 * replayed YawDD clips (11 people) this marked 3 badly fitting clips; normal driving stayed at 1.26
 * or higher.
 */
export const FIT_TOO_CLOSE_RATIO = 1.15;
/**
 * Open eyes over 30 % above the calibrated level: a real closure may stay above the limit.
 * Reasoned, not measured: the highest ratio in the same clips was about 1.18.
 */
export const FIT_TOO_FAR_RATIO = 1.3;

/** CENTER values of the active profile that the check compares against. */
export interface CalibrationFitReference {
  closureLimit: number;
  openEar: number;
}

const CHECKING: CalibrationFit = { status: "CHECKING", reason: null, open_ear: null };

/** 75th percentile by rank: the typical open-eye level, little affected by blinks. */
export function upperQuartile(samples: readonly number[]): number {
  const ordered = [...samples].sort((a, b) => a - b);
  return ordered[Math.floor((3 * (ordered.length - 1)) / 4)];
}

/** Compare today's open-eye level with the calibrated CENTER closure limit and open level. */
export function classifyFit(openEar: number, reference: CalibrationFitReference): CalibrationFit {
  if (openEar < reference.closureLimit * FIT_TOO_CLOSE_RATIO) {
    return { status: "MISMATCH", reason: "TOO_CLOSE", open_ear: openEar };
  }
  if (openEar > reference.openEar * FIT_TOO_FAR_RATIO) {
    return { status: "MISMATCH", reason: "TOO_FAR", open_ear: openEar };
  }
  return { status: "OK", reason: null, open_ear: openEar };
}

/** Collects usable frames at the start of a monitoring run and reports one result for it. */
export class CalibrationFitChecker {
  private _reference: CalibrationFitReference | null = null;
  private _samples: number[] = [];
  private _usableMs = 0;
  private _startMs: number | null = null;
  private _lastMs: number | null = null;
  private _wasUsable = false;
  private _result: CalibrationFit = CHECKING;

  /** Start a new check (monitoring started or resumed, calibration running). */
  public reset(): void {
    this._samples = [];
    this._usableMs = 0;
    this._startMs = null;
    this._lastMs = null;
    this._wasUsable = false;
    this._result = CHECKING;
  }

  /**
   * Add one frame. `ear` is the uncompensated weighted EAR, as used during calibration.
   *
   * `reference` is null while there is no usable profile or a calibration is running; a changed
   * reference restarts the check. Returns null when there is nothing to check.
   */
  public update(
    timestampMs: number,
    ear: number,
    isUsable: boolean,
    reference: CalibrationFitReference | null
  ): CalibrationFit | null {
    if (
      reference?.closureLimit !== this._reference?.closureLimit ||
      reference?.openEar !== this._reference?.openEar
    ) {
      this._reference = reference;
      this.reset();
    }
    if (reference === null) return null;
    if (this._result.status !== "CHECKING") return this._result;

    this._startMs ??= timestampMs;
    if (isUsable) {
      this._samples.push(ear);
      // Only the time between two usable frames was really observed.
      if (this._wasUsable && this._lastMs !== null) {
        const gapMs = timestampMs - this._lastMs;
        this._usableMs += Math.min(Math.max(gapMs, 0), FIT_MAX_FRAME_CREDIT_MS);
      }
    }
    this._wasUsable = isUsable;
    this._lastMs = timestampMs;

    if (this._usableMs >= FIT_USABLE_TIME_MS) {
      this._result = classifyFit(upperQuartile(this._samples), reference);
      this._samples = [];
    } else if (timestampMs - this._startMs >= FIT_TIMEOUT_MS) {
      this._result = { status: "UNVERIFIED", reason: null, open_ear: null };
      this._samples = [];
    }
    return this._result;
  }
}
