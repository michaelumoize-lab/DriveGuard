/**
 * The one status to show for a frame. Mirrors `resolve_monitoring_state` in
 * backend/app/alerts/alert_state.py.
 */

import { DrowsinessState, OperationalState } from "./types";

export type AlertLevel = "NORMAL" | "ATTENTION" | "WARNING" | "CRITICAL";
export type MonitoringState = AlertLevel | "MONITORING_UNAVAILABLE";

const ALERT_LEVEL_BY_DROWSINESS: Record<string, AlertLevel> = {
  [DrowsinessState.NORMAL]: "NORMAL",
  [DrowsinessState.ATTENTION]: "ATTENTION",
  [DrowsinessState.DROWSINESS_WARNING]: "WARNING",
  [DrowsinessState.CRITICAL_WARNING]: "CRITICAL",
};

/** True when the engine has enough signal to say that the driver is alert. */
export function canJudgeDriver(
  operationalState: string | null | undefined,
  drowsinessState: string | null | undefined,
): boolean {
  return (
    operationalState === OperationalState.MONITORING_ACTIVE &&
    drowsinessState !== DrowsinessState.INSUFFICIENT_DATA
  );
}

/**
 * Order: calibration and errors (no alert is possible) are unavailable; a raised alert is never
 * hidden behind a sensor problem; NORMAL is only said when the engine can judge the driver.
 */
export function resolveMonitoringState(
  operationalState: string | null | undefined,
  drowsinessState: string | null | undefined,
): MonitoringState {
  if (
    operationalState !== OperationalState.MONITORING_ACTIVE &&
    operationalState !== OperationalState.DEGRADED
  ) {
    return "MONITORING_UNAVAILABLE";
  }
  const level = ALERT_LEVEL_BY_DROWSINESS[drowsinessState ?? ""] ?? "NORMAL";
  if (level !== "NORMAL") return level;
  return canJudgeDriver(operationalState, drowsinessState) ? "NORMAL" : "MONITORING_UNAVAILABLE";
}
