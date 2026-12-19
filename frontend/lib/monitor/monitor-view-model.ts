import type { CalibrationProgress } from "@/lib/ai";
import { canJudgeDriver } from "@/lib/ai/monitoring-state";
import { OperationalState } from "@/lib/ai/types";
import type { CameraState } from "@/types/camera";
import {
  resolveActiveAlertState,
  type AlertState,
  type CalibrationPhase,
  type FrameTelemetry,
} from "@/types/telemetry";

/**
 * Text and gauge values for the live monitor views. Same rules and wording as the desktop window
 * (`resolve_status_card` in backend/app/camera/dashboard/status.py, backend/app/camera/driver_view.py).
 * Display only: levels and limits come from the engine, nothing is decided here.
 */

export type MonitorTone = "safe" | "attention" | "warning" | "critical" | "info" | "neutral";

/** What the camera session is doing, independent of what the engine reports. */
export type MonitorPhase = "ready" | "starting" | "live" | "paused" | "lost";

export function resolveMonitorPhase(
  cameraState: CameraState,
  hasTelemetry: boolean,
  isMonitoringLost: boolean,
): MonitorPhase {
  if (isMonitoringLost) return "lost";
  switch (cameraState) {
    case "active":
      return hasTelemetry ? "live" : "starting";
    case "paused":
      return "paused";
    case "requesting-permission":
    case "permission-granted":
      return "starting";
    default:
      return "ready";
  }
}

export interface CalibrationStep {
  step: number;
  total: number;
  instruction: string;
}

/** The step to show while calibrating, from whichever engine is running. Null when not calibrating. */
export function resolveCalibrationStep(
  browser: CalibrationProgress | null,
  python: CalibrationPhase | null = null,
): CalibrationStep | null {
  if (browser) {
    return browser.isCompleted
      ? null
      : { step: browser.stepIndex, total: browser.totalSteps, instruction: browser.guidanceText };
  }
  if (!python || python.is_completed) return null;
  return {
    step: python.phase_index,
    total: python.total_phases,
    // "STEP 2/4 [LEFT MIRROR]: Glance..." -> "Glance..."
    instruction: python.instruction.split("]: ").at(-1) ?? "",
  };
}

export interface MonitorStatus {
  title: string;
  /** Short plain reason for the state. */
  cause: string;
  /** Extra line for the detailed view, e.g. "Severity 3 of 3". */
  detail: string | null;
  tone: MonitorTone;
  isAlerting: boolean;
  causeCode: string | null;
}

const CAUSE_LABELS: Record<string, string> = {
  SUSTAINED_EYE_CLOSURE: "Eyes closed too long",
  EXTENDED_CLOSURE: "Long eye closure",
  NODDING_MICROSLEEP: "Head nodding",
  SUSPECTED_HEAD_SLUMP: "Head dropping",
  SEVERE_PERCLOS_CRISIS: "Eyes closing very often",
  PERCLOS_ELEVATED: "Eyes closing often",
  MILD_PERCLOS: "Eyes closing more often",
  PROLONGED_BLINK: "Slow blinks",
  FREQUENT_YAWNING: "Frequent yawning",
  AUTHENTIC_YAWN: "Yawn detected",
  PERSISTENT_DISTRACTION: "Eyes off the road",
  FACE_LOST: "Face not visible",
  SENSOR_DEGRADED: "Camera input unreliable",
};

export function causeLabel(code: string | null | undefined): string | null {
  return (code && CAUSE_LABELS[code]) || null;
}

export type HeldAlertLevel = "NORMAL" | "ATTENTION" | "WARNING" | "CRITICAL";

export const ALERT_LEVELS: Record<
  HeldAlertLevel,
  { title: string; tone: MonitorTone; severity: number }
> = {
  NORMAL: { title: "Normal", tone: "safe", severity: 0 },
  ATTENTION: { title: "Attention", tone: "attention", severity: 1 },
  WARNING: { title: "Warning", tone: "warning", severity: 2 },
  CRITICAL: { title: "Critical", tone: "critical", severity: 3 },
};

/** Alert level held by the engine; a backend without `display` falls back to the live level. */
export function heldAlertLevel(telemetry: FrameTelemetry): HeldAlertLevel {
  if (telemetry.display) return telemetry.display.held_alert_state;
  const state = resolveActiveAlertState(telemetry);
  return state === "MONITORING_UNAVAILABLE" ? "NORMAL" : state;
}

export function resolveCauseCode(telemetry: FrameTelemetry): string | null {
  const candidates = [telemetry.display?.active_reason_code, ...(telemetry.reason_codes ?? [])];
  return candidates.find((code) => code && CAUSE_LABELS[code]) ?? null;
}

function simple(
  title: string,
  cause: string,
  tone: MonitorTone,
  detail: string | null = null,
): MonitorStatus {
  return { title, cause, tone, detail, isAlerting: false, causeCode: null };
}

/**
 * Order matters: no alert is possible while lost, paused or uncalibrated; after that a held alert
 * outranks a sensor problem, and "Normal" is only said when the engine can judge the driver.
 */
export function resolveMonitorStatus(
  phase: MonitorPhase,
  telemetry: FrameTelemetry | null,
  calibration: CalibrationStep | null = null,
): MonitorStatus {
  if (phase === "lost") {
    return simple("Camera lost", "Drowsiness can't be detected", "critical");
  }
  if (phase === "paused") return simple("Paused", "No alerts while paused", "neutral");
  if (phase === "ready") return simple("Ready", "Not monitoring yet", "neutral");
  if (phase === "starting" || !telemetry) {
    return simple("Starting", "Waiting for the camera", "neutral");
  }

  const op = telemetry.operational_state;
  if (op === "ERROR") return simple("Error", "Monitoring stopped", "critical");
  if (calibration || op === "CALIBRATING") {
    return simple(
      calibration ? `Calibrating ${calibration.step} / ${calibration.total}` : "Calibrating",
      calibration?.instruction || "Follow the steps on screen",
      "info",
    );
  }
  if (op === "CALIBRATION_REQUIRED") {
    return simple(
      "Calibration required",
      "Calibrate to turn on alerts",
      "info",
      "Alerts need your personal eye profile.",
    );
  }

  const display = telemetry.display;
  const faceLostText = display?.face_lost_ms
    ? `No face for ${Math.round(display.face_lost_ms / 1000)} s`
    : "Face not visible";
  const canJudge =
    telemetry.state !== "MONITORING_UNAVAILABLE" &&
    canJudgeDriver(op ?? OperationalState.MONITORING_ACTIVE, telemetry.drowsiness_state);

  // Face tracked but eyes unmeasurable: never present this as "Normal" (C3).
  const eyesUnmeasurable =
    telemetry.face_detected && (telemetry.reason_codes ?? []).includes("OCULAR_UNAVAILABLE");

  const isLowFrameRate = (telemetry.reason_codes ?? []).includes("LOW_FRAME_RATE");

  const level = heldAlertLevel(telemetry);
  if (level !== "NORMAL") {
    const { title, tone, severity } = ALERT_LEVELS[level];
    const causeCode = resolveCauseCode(telemetry);
    const recovering = display?.is_recovering ?? telemetry.is_recovering ?? false;
    const notes = [`Severity ${severity} of 3`];
    if (recovering) notes.push("keep your eyes open to clear it");
    if (!canJudge) {
      notes.push(
        !telemetry.face_detected
          ? faceLostText.toLowerCase()
          : eyesUnmeasurable
            ? "eyes not measurable"
            : isLowFrameRate
              ? "frame rate too low"
              : "camera input unreliable",
      );
    }
    return {
      title: recovering ? `${title}, recovering` : title,
      cause: causeLabel(causeCode) ?? "Signs of drowsiness",
      detail: notes.join(", "),
      tone,
      isAlerting: true,
      causeCode,
    };
  }

  if (eyesUnmeasurable) {
    return simple("Eyes not measurable", "Head and yawn checks only", "attention");
  }
  if (!canJudge) {
    if (!telemetry.face_detected) {
      return simple("No face", "Center your face in the camera", "neutral", faceLostText);
    }
    if (isLowFrameRate) {
      return simple("Frame rate too low", "Short blinks cannot be measured", "attention");
    }
    return op === "DEGRADED"
      ? simple("Degraded", "Camera input unreliable", "attention")
      : simple("Not enough data", "Not enough signal yet", "neutral");
  }
  return simple("Normal", "No fatigue indicators", "safe");
}

/** Frame colour of the camera picture, following the shown status. */
export function cameraAlertState(status: MonitorStatus): AlertState {
  if (status.tone === "critical") return "CRITICAL";
  if (status.tone === "warning" || status.tone === "attention") return "WARNING";
  return status.tone === "safe" ? "NORMAL" : "MONITORING_UNAVAILABLE";
}

export type GaugeId = "perclos" | "eyes-closed" | "off-road" | "head-down";

/** Which gauge lights up for which cause. */
const CAUSE_GAUGE: Record<string, GaugeId> = {
  SEVERE_PERCLOS_CRISIS: "perclos",
  PERCLOS_ELEVATED: "perclos",
  MILD_PERCLOS: "perclos",
  SUSTAINED_EYE_CLOSURE: "eyes-closed",
  EXTENDED_CLOSURE: "eyes-closed",
  PERSISTENT_DISTRACTION: "off-road",
  SUSPECTED_HEAD_SLUMP: "head-down",
  NODDING_MICROSLEEP: "head-down",
};

export function gaugeForCause(status: MonitorStatus): GaugeId | null {
  return (status.isAlerting && status.causeCode && CAUSE_GAUGE[status.causeCode]) || null;
}

export interface GaugeRow {
  id: GaugeId;
  label: string;
  value: string;
  caption: string;
  /** 0..1, how close the value is to its limit. */
  ratio: number;
  tone: MonitorTone;
}

const UNKNOWN_VALUE = "--";

export function perclosTone(
  pct: number,
  limits: { attention: number; warning: number },
): MonitorTone {
  if (pct >= limits.warning) return "critical";
  return pct >= limits.attention ? "attention" : "safe";
}

/** The four quantities that raise alerts, each against the limit the engine is using right now. */
export function buildGaugeRows(telemetry: FrameTelemetry | null): GaugeRow[] {
  const display = telemetry?.display;
  const eye = telemetry?.eye_metrics;
  const limits = display?.limits;

  const perclos: GaugeRow = {
    id: "perclos",
    label: "PERCLOS, 60 s",
    value: UNKNOWN_VALUE,
    caption: eye ? `warming up ${Math.round(eye.perclos_coverage_pct ?? 0)}%` : "",
    ratio: 0,
    tone: "neutral",
  };
  if (eye?.perclos_reliable) {
    perclos.value = `${eye.perclos_pct.toFixed(1)}%`;
    perclos.caption = limits ? `of ${Math.round(limits.perclos_warning_pct)}%` : "";
    perclos.ratio = limits ? clampRatio(eye.perclos_pct / limits.perclos_warning_pct) : 0;
    perclos.tone = limits
      ? perclosTone(eye.perclos_pct, {
          attention: limits.perclos_attention_pct,
          warning: limits.perclos_warning_pct,
        })
      : "safe";
  }

  const timer = (
    id: GaugeId,
    label: string,
    valueMs: number | undefined,
    limitMs: number | undefined,
    note: "" | "mirror" | "nodding" = "",
  ): GaugeRow => {
    if (valueMs === undefined || !limitMs) {
      return { id, label, value: UNKNOWN_VALUE, caption: "", ratio: 0, tone: "neutral" };
    }
    const ratio = note === "nodding" ? 1 : clampRatio(valueMs / limitMs);
    return {
      id,
      label,
      value: `${(valueMs / 1000).toFixed(1)} s`,
      caption:
        note === "nodding"
          ? "nodding"
          : `of ${(limitMs / 1000).toFixed(1)} s${note === "mirror" ? ", mirror" : ""}`,
      ratio,
      tone: ratio >= 1 ? "critical" : ratio >= 0.6 ? "attention" : "safe",
    };
  };

  return [
    perclos,
    timer("eyes-closed", "Eyes closed", display?.eyes_closed_ms, limits?.eyes_closed_ms),
    timer(
      "off-road",
      "Off-road",
      display?.off_road_ms,
      limits?.off_road_ms,
      display?.in_mirror_zone ? "mirror" : "",
    ),
    timer(
      "head-down",
      "Head down",
      display?.head_down_ms,
      limits?.head_down_ms,
      display?.is_nodding ? "nodding" : "",
    ),
  ];
}

export function clampRatio(value: number): number {
  return Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
}

export function formatClock(totalSeconds: number): string {
  const s = Math.max(0, Math.floor(totalSeconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
