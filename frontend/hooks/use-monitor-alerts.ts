"use client";

import { useCallback, useRef, useState, type RefObject } from "react";
import type { useMonitorSessionLifecycle } from "@/hooks/use-monitor-session-lifecycle";
import {
  DrowsinessState,
  type AlertTransition,
  type DecisionResult,
  type DetectionTelemetry,
} from "@/lib/ai";
import type { DriveGuardAudioEngine } from "@/lib/audio/audio-engine";
import { logPythonAlert } from "@/lib/monitor/log-python-alert";
import type { AlertState, SafetyEvent } from "@/types/telemetry";

/** Remembered event ids: enough to drop any repeat delivered over the socket and the poller. */
const HANDLED_EVENTS_MAX = 200;

const ANNOUNCEMENTS: Partial<Record<AlertState, string>> = {
  CRITICAL:
    "Critical drowsiness alert! Prolonged eye closure or high fatigue detected. Pull over safely.",
  WARNING: "Drowsiness warning: elevated eyelid closure detected.",
  MONITORING_UNAVAILABLE: "Monitoring unavailable: driver face not visible in camera frame.",
  NORMAL: "Driver monitoring state returned to normal.",
};

interface MonitorAlertOptions {
  audioEngine: DriveGuardAudioEngine | null | undefined;
  /** False while paused, stopped or not yet started: no alert audio may play. */
  isMonitoringAudioAllowedRef: RefObject<boolean>;
  session: Pick<
    ReturnType<typeof useMonitorSessionLifecycle>,
    "activeSessionCodeRef" | "sessionStatsRef"
  >;
}

/** Turns alerts from either engine into sound, a screen-reader announcement and session counts. */
export function useMonitorAlerts({
  audioEngine,
  isMonitoringAudioAllowedRef,
  session: { activeSessionCodeRef, sessionStatsRef },
}: MonitorAlertOptions) {
  const [srAnnouncement, setSrAnnouncement] = useState("");
  const lastAnnouncedStateRef = useRef<AlertState>("NORMAL");
  const handledEventIdsRef = useRef<Set<string>>(new Set());

  const announce = useCallback((state: AlertState) => {
    if (state === lastAnnouncedStateRef.current) return;
    lastAnnouncedStateRef.current = state;
    const message = ANNOUNCEMENTS[state];
    if (message) setSrAnnouncement(message);
  }, []);

  const countAlert = useCallback(
    (severity: "CRITICAL" | "WARNING") => {
      if (severity === "CRITICAL") sessionStatsRef.current.criticalCount++;
      else sessionStatsRef.current.warningCount++;
    },
    [sessionStatsRef]
  );

  /** Local Python AI: the event may arrive twice (socket and poller), so each id counts once. */
  const handleSafetyEvent = useCallback(
    (event: SafetyEvent) => {
      const handled = handledEventIdsRef.current;
      if (handled.has(event.event_id)) return;
      handled.add(event.event_id);
      if (handled.size > HANDLED_EVENTS_MAX) {
        const [oldest] = handled;
        handled.delete(oldest);
      }

      const timestampMs =
        typeof event.timestamp === "number" && !Number.isNaN(event.timestamp)
          ? Math.round(event.timestamp * 1000)
          : Date.now();
      if (isMonitoringAudioAllowedRef.current) {
        audioEngine?.setRiskState(event.new_state, event.event_id, timestampMs);
      }
      announce(event.new_state);

      if (event.new_state !== "CRITICAL" && event.new_state !== "WARNING") return;
      countAlert(event.new_state);
      const sessionCode = activeSessionCodeRef.current;
      if (sessionCode) logPythonAlert(event, event.new_state, sessionCode, timestampMs);
    },
    [audioEngine, isMonitoringAudioAllowedRef, activeSessionCodeRef, announce, countAlert]
  );

  /** Browser AI: called on alert changes only. The offline event queue saves the alert. */
  const handleBrowserSafetyAlert = useCallback(
    (decision: DecisionResult, telemetry: DetectionTelemetry, transition?: AlertTransition) => {
      const isCritical = decision.state === DrowsinessState.CRITICAL_WARNING;
      const isWarning = decision.state === DrowsinessState.DROWSINESS_WARNING;
      if (!isCritical && !isWarning) return;

      const severity = isCritical ? "CRITICAL" : "WARNING";
      if (isMonitoringAudioAllowedRef.current) {
        const eventId =
          transition?.eventId ??
          `evt_browser_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
        audioEngine?.setRiskState(
          transition?.newState ?? severity,
          eventId,
          telemetry.timestampMs || Date.now(),
          {
            criticalLive: isCritical,
            isRecovering: decision.isAlertRecovering,
            reasonCode: transition?.reasonCode,
          }
        );
      }
      announce(severity);
      countAlert(severity);
    },
    [audioEngine, isMonitoringAudioAllowedRef, announce, countAlert]
  );

  const resetAlerts = useCallback(() => {
    setSrAnnouncement("");
    lastAnnouncedStateRef.current = "NORMAL";
    handledEventIdsRef.current.clear();
  }, []);

  return { srAnnouncement, handleSafetyEvent, handleBrowserSafetyAlert, resetAlerts };
}
