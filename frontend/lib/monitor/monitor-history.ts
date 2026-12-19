import type { FrameTelemetry } from "@/types/telemetry";
import {
  ALERT_LEVELS,
  causeLabel,
  heldAlertLevel,
  resolveCauseCode,
  type HeldAlertLevel,
} from "./monitor-view-model";

/** Seconds of eye openness (EAR) shown in the live trace. */
export const EAR_TRACE_SECONDS = 30;
const SEVERITY_RUNS_MAX = 4000;
const RECENT_ALERTS_MAX = 3;

export interface SeverityRun {
  startS: number;
  endS: number;
  level: HeldAlertLevel;
}

export interface RecentAlert {
  clockS: number;
  level: HeldAlertLevel;
  label: string;
}

export interface MonitorHistorySnapshot {
  clockS: number;
  /** [session second, EAR]; EAR is null while no face is visible. */
  earTrace: ReadonlyArray<readonly [number, number | null]>;
  severityRuns: readonly SeverityRun[];
  recentAlerts: readonly RecentAlert[];
  alertsRaised: number;
}

export const EMPTY_MONITOR_HISTORY: MonitorHistorySnapshot = {
  clockS: 0,
  earTrace: [],
  severityRuns: [],
  recentAlerts: [],
  alertsRaised: 0,
};

/**
 * History the detailed view keeps between frames: session clock, EAR trace, alert timeline and
 * recent alerts. Mirrors `DashboardState` in backend/app/camera/dashboard/state.py. Never fed back
 * to the engine.
 */
export class MonitorHistory {
  private startMs: number | null = null;
  private lastMs = 0;
  private resumePending = false;
  private earTrace: Array<readonly [number, number | null]> = [];
  private runs: SeverityRun[] = [];
  private recent: RecentAlert[] = [];
  private raised = 0;

  reset(): void {
    this.startMs = null;
    this.lastMs = 0;
    this.resumePending = false;
    this.earTrace = [];
    this.runs = [];
    this.recent = [];
    this.raised = 0;
  }

  /** Stop the clock: the next frame continues from the time shown now. */
  pause(): void {
    this.resumePending = this.startMs !== null;
  }

  update(telemetry: FrameTelemetry): void {
    const ts = telemetry.timestamp_ms;
    if (this.startMs !== null && ts < this.lastMs) this.reset();
    if (this.startMs === null) this.startMs = ts;
    else if (this.resumePending) this.startMs += ts - this.lastMs;
    this.resumePending = false;
    this.lastMs = ts;
    const clockS = (ts - this.startMs) / 1000;

    this.earTrace.push([clockS, telemetry.face_detected ? telemetry.eye_metrics.ear_raw : null]);
    const oldest = this.earTrace.findIndex(([t]) => t >= clockS - EAR_TRACE_SECONDS);
    if (oldest > 0) this.earTrace.splice(0, oldest);

    const level = heldAlertLevel(telemetry);
    const run = this.runs.at(-1);
    if (run) run.endS = clockS;
    const previous = run?.level ?? "NORMAL";
    if (!run || previous !== level) {
      this.runs.push({ startS: clockS, endS: clockS, level });
      if (this.runs.length > SEVERITY_RUNS_MAX) this.runs.shift();
    }
    if (previous !== level) {
      if (ALERT_LEVELS[level].severity > ALERT_LEVELS[previous].severity) this.raised++;
      this.recent.unshift({
        clockS,
        level,
        label:
          level === "NORMAL"
            ? "Recovered"
            : [ALERT_LEVELS[level].title, causeLabel(resolveCauseCode(telemetry))?.toLowerCase()]
                .filter(Boolean)
                .join(": "),
      });
      this.recent.length = Math.min(this.recent.length, RECENT_ALERTS_MAX);
    }
  }

  snapshot(): MonitorHistorySnapshot {
    return {
      clockS: this.startMs === null ? 0 : (this.lastMs - this.startMs) / 1000,
      earTrace: this.earTrace.slice(),
      severityRuns: this.runs.map((run) => ({ ...run })),
      recentAlerts: this.recent.slice(),
      alertsRaised: this.raised,
    };
  }
}
