/**
 * DriveGuard — Shared Per-Frame Session Aggregate Accumulator (TypeScript).
 *
 * Mirrors `SessionAggregateAccumulator` in
 * `backend/app/services/local_monitoring_service.py` 1:1 so Browser AI and
 * Local Python AI compute identical session summary counters for verifiable
 * session reports without altering any detection math, thresholds, or FSM rules.
 */

export const MAX_AGGREGATE_DT_SEC = 2.0;

export interface SessionAggregateFrameInput {
  timestampMs: number;
  operationalState: string;
  drowsinessState: string;
  alertState: string;
  poseZone: string;
  headPoseValid: boolean;
  hasFace: boolean;
  totalYawnCount: number;
  qualityScore: number;
}

export interface SessionAggregatesSnapshot {
  attentionSeconds: number;
  warningSeconds: number;
  criticalSeconds: number;
  degradedSeconds: number;
  yawnCount: number;
  offRoadSeconds: number;
  avgQualityScore: number;
}

function round3(value: number): number {
  return Number(value.toFixed(3));
}

export class SessionAggregateAccumulator {
  private _lastTimestampMs: number | null = null;
  private _attentionSeconds = 0;
  private _warningSeconds = 0;
  private _criticalSeconds = 0;
  private _degradedSeconds = 0;
  private _yawnCount = 0;
  private _offRoadSeconds = 0;
  private _qualityScoreSum = 0;
  private _qualityFrameCount = 0;

  public reset(): void {
    this._lastTimestampMs = null;
    this._attentionSeconds = 0;
    this._warningSeconds = 0;
    this._criticalSeconds = 0;
    this._degradedSeconds = 0;
    this._yawnCount = 0;
    this._offRoadSeconds = 0;
    this._qualityScoreSum = 0;
    this._qualityFrameCount = 0;
  }

  /**
   * Clear the inter-frame timestamp anchor (e.g., on pause) so elapsed pause
   * duration is never attributed to a detection state bucket on resume.
   */
  public resetClock(): void {
    this._lastTimestampMs = null;
  }

  public update(input: SessionAggregateFrameInput): void {
    let dtSec = 0.0;
    if (Number.isFinite(input.timestampMs)) {
      if (this._lastTimestampMs !== null && input.timestampMs > this._lastTimestampMs) {
        const rawDtSec = (input.timestampMs - this._lastTimestampMs) / 1000.0;
        dtSec = Math.min(rawDtSec, MAX_AGGREGATE_DT_SEC);
      }
      if (this._lastTimestampMs === null || input.timestampMs >= this._lastTimestampMs) {
        this._lastTimestampMs = input.timestampMs;
      }
    }

    const opState = String(input.operationalState || "").toUpperCase();
    const drowsyState = String(input.drowsinessState || "").toUpperCase();
    const emittedAlert = String(input.alertState || "").toUpperCase();
    const zone = String(input.poseZone || "").toUpperCase();

    const isMonitoringActive =
      opState === "MONITORING_ACTIVE" && drowsyState !== "INSUFFICIENT_DATA";

    // A live alert on a visible driver counts as alert time even when the camera is degraded (for
    // example too slow). Time without a face stays degraded time.
    const isAlertLive =
      input.hasFace &&
      (opState === "MONITORING_ACTIVE" || opState === "DEGRADED") &&
      drowsyState !== "NORMAL" &&
      drowsyState !== "INSUFFICIENT_DATA";

    if (!isMonitoringActive && !isAlertLive) {
      this._degradedSeconds += dtSec;
    } else if (emittedAlert === "CRITICAL") {
      this._criticalSeconds += dtSec;
    } else if (emittedAlert === "WARNING") {
      this._warningSeconds += dtSec;
    } else if (emittedAlert === "ATTENTION") {
      this._attentionSeconds += dtSec;
    }
    // Otherwise emitted state is NORMAL (computed as duration minus the rest).

    if (
      isMonitoringActive &&
      input.hasFace &&
      input.headPoseValid &&
      zone !== "CENTER" &&
      zone !== "UNKNOWN" &&
      zone.length > 0
    ) {
      this._offRoadSeconds += dtSec;
    }

    if (Number.isFinite(input.totalYawnCount) && input.totalYawnCount >= 0) {
      this._yawnCount = Math.max(this._yawnCount, Math.round(input.totalYawnCount));
    }

    const clampedQuality = Number.isFinite(input.qualityScore)
      ? Math.max(0.0, Math.min(1.0, input.qualityScore))
      : 0.0;
    this._qualityScoreSum += clampedQuality;
    this._qualityFrameCount += 1;
  }

  public snapshot(): SessionAggregatesSnapshot {
    const avgQuality =
      this._qualityFrameCount > 0
        ? Math.max(0.0, Math.min(1.0, this._qualityScoreSum / this._qualityFrameCount))
        : 0.0;

    return {
      attentionSeconds: round3(Math.max(0, this._attentionSeconds)),
      warningSeconds: round3(Math.max(0, this._warningSeconds)),
      criticalSeconds: round3(Math.max(0, this._criticalSeconds)),
      degradedSeconds: round3(Math.max(0, this._degradedSeconds)),
      yawnCount: Math.max(0, Math.round(this._yawnCount)),
      offRoadSeconds: round3(Math.max(0, this._offRoadSeconds)),
      avgQualityScore: round3(avgQuality),
    };
  }
}
