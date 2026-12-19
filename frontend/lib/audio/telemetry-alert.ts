import { type FrameTelemetry, resolveActiveAlertState } from "@/types/telemetry";
import type { AlertSoundContext } from "./audio-engine";

/**
 * What the audio engine should follow for one telemetry frame: the alert level held by the engine's
 * alert manager (ATTENTION stays ATTENTION), and whether the critical hazard is happening right now.
 */
export function resolveAlertSoundInput(telemetry: FrameTelemetry): {
  state: string;
  context: AlertSoundContext;
} {
  const display = telemetry.display;
  // A backend that does not send `display` yet still sounds its WARNING / CRITICAL alarms.
  if (!display) return { state: resolveActiveAlertState(telemetry), context: {} };
  return {
    state: display.held_alert_state,
    context: {
      isRecovering: display.is_recovering,
      criticalLive: telemetry.drowsiness_state === "CRITICAL_WARNING",
      reasonCode: display.active_reason_code,
    },
  };
}
