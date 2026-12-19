"use client";

import { useEffect, useRef, type RefObject } from "react";
import type { RuntimeMode } from "@/components/monitor/monitor-types";
import type { useMonitorSessionLifecycle } from "@/hooks/use-monitor-session-lifecycle";
import type { DriveGuardAudioEngine } from "@/lib/audio/audio-engine";

interface SessionFlushOptions {
  runtimeMode: RuntimeMode;
  streamDurationSec: number;
  queueBrowserSessionEnd: (durationSec: number) => void;
  audioEngine: DriveGuardAudioEngine | null | undefined;
  isMonitoringAudioAllowedRef: RefObject<boolean>;
  session: Pick<
    ReturnType<typeof useMonitorSessionLifecycle>,
    "activeSessionCodeRef" | "sessionStartWallMsRef" | "buildSessionEndPayload"
  >;
}

/**
 * Ends the open session when the page is closed or the screen is left, and silences the alarm.
 *
 * The effect must run once: re-running its cleanup would end the live session. It therefore reads
 * changing values, such as the timer that ticks every second, through a ref.
 */
export function useSessionFlush(options: SessionFlushOptions): void {
  const latestRef = useRef(options);
  useEffect(() => {
    latestRef.current = options;
  });

  useEffect(() => {
    const flushActiveSession = () => {
      const { session, runtimeMode, streamDurationSec, queueBrowserSessionEnd } = latestRef.current;
      const code = session.activeSessionCodeRef.current;
      if (!code) return;
      session.activeSessionCodeRef.current = null;
      const startedAtMs = session.sessionStartWallMsRef.current;
      const elapsedSec =
        startedAtMs > 0
          ? Math.max(1, Math.round((Date.now() - startedAtMs) / 1000))
          : Math.max(1, streamDurationSec);
      if (runtimeMode === "browser") {
        queueBrowserSessionEnd(elapsedSec);
        return;
      }
      fetch("/api/sessions/end", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(session.buildSessionEndPayload(code, elapsedSec)),
        keepalive: true,
      }).catch(() => {});
    };

    window.addEventListener("pagehide", flushActiveSession);
    return () => {
      window.removeEventListener("pagehide", flushActiveSession);
      const { audioEngine, isMonitoringAudioAllowedRef } = latestRef.current;
      isMonitoringAudioAllowedRef.current = false;
      audioEngine?.resetSilent();
      flushActiveSession();
    };
  }, []);
}
