/**
 * Detects when Local Python AI stops producing new frames (camera unplugged, phone stream
 * dropped, backend stopped). `/status` keeps returning the last reading after that, so freshness
 * is judged by new frames arriving, not by responses arriving.
 */

/** No new frame for this long while running = monitoring lost. */
export const TELEMETRY_LOST_AFTER_MS = 2500;
/** Extra allowance after start for the model load before the first frame. */
export const TELEMETRY_STARTUP_GRACE_MS = 10000;

export class TelemetryWatchdog {
  private _deadlineMs: number | null = null;
  private _lastFrameKey: string | null = null;

  /** Start watching (call when monitoring starts). */
  public arm(nowMs: number): void {
    this._lastFrameKey = null;
    this._deadlineMs = nowMs + TELEMETRY_STARTUP_GRACE_MS;
  }

  public disarm(): void {
    this._lastFrameKey = null;
    this._deadlineMs = null;
  }

  /** Record a received reading. Returns false when it repeats the previous frame. */
  public noteFrame(raw: Record<string, unknown>, nowMs: number): boolean {
    const key = `${String(raw.session_id ?? raw.session_code ?? "")}:${String(raw.frame_id ?? raw.timestamp_ms ?? "")}`;
    if (key === this._lastFrameKey) return false;
    this._lastFrameKey = key;
    if (this._deadlineMs !== null) this._deadlineMs = nowMs + TELEMETRY_LOST_AFTER_MS;
    return true;
  }

  public isLost(nowMs: number): boolean {
    return this._deadlineMs !== null && nowMs > this._deadlineMs;
  }
}
