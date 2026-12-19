"use client";

/**
 * DriveGuard — shared safety behaviour for the monitor screens (audit D2).
 *
 * `UnifiedLiveMonitor` and `LocalMonitorShell` both:
 *  - repeat the monitoring-lost warning tone while monitoring is lost, but only while monitoring
 *    audio is allowed (never while paused or stopped);
 *  - pause Browser AI when the tab is hidden (browsers stop animation frames in background tabs,
 *    so the driver can no longer be watched), through the same path as the Pause button, and
 *    leave resuming to the driver.
 *
 * Whether monitoring is lost is decided by `isBrowserMonitoringLost` (or, for Local Python AI,
 * by the telemetry watchdog) and passed in, so this hook holds no detection logic.
 */

import { useEffect, useRef, type RefObject } from "react";

import type { DriveGuardAudioEngine } from "@/lib/audio/audio-engine";

export interface MonitorSafetyOptions {
  isMonitoringLost: boolean;
  audioEngine: DriveGuardAudioEngine | null | undefined;
  /** False while paused, stopped or not yet started: no alert audio may play. */
  isMonitoringAudioAllowedRef: RefObject<boolean>;
  /** Pause on a hidden tab only when true (e.g. Browser AI is the active engine). */
  pauseWhenHidden: boolean;
  /** Monitoring is currently running, so there is something to pause. */
  isActive: boolean;
  /** Pause exactly like the Pause button, and record that the pause was caused by backgrounding. */
  onBackgroundPause: () => void;
}

export function useMonitorSafetyState({
  isMonitoringLost,
  audioEngine,
  isMonitoringAudioAllowedRef,
  pauseWhenHidden,
  isActive,
  onBackgroundPause,
}: MonitorSafetyOptions): void {
  // Repeat a warning tone for as long as monitoring is lost.
  useEffect(() => {
    audioEngine?.setMonitoringLost(
      isMonitoringLost && Boolean(isMonitoringAudioAllowedRef.current)
    );
  }, [isMonitoringLost, audioEngine, isMonitoringAudioAllowedRef]);

  // Latest callback, so the listener is not re-attached on every render.
  const onBackgroundPauseRef = useRef(onBackgroundPause);
  useEffect(() => {
    onBackgroundPauseRef.current = onBackgroundPause;
  }, [onBackgroundPause]);

  useEffect(() => {
    if (!pauseWhenHidden || !isActive) return;
    const handleVisibilityChange = () => {
      if (document.hidden) onBackgroundPauseRef.current();
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => document.removeEventListener("visibilitychange", handleVisibilityChange);
  }, [pauseWhenHidden, isActive]);
}
