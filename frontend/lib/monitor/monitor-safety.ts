/**
 * DriveGuard — one "monitoring lost" rule for every monitor screen (audit D2).
 *
 * The live monitor (`UnifiedLiveMonitor`) and the offline monitor (`LocalMonitorShell`) used to
 * work this out separately, and the copies drifted apart (C1, C2). Both now call this function.
 * It is pure so it can be tested without React.
 */

import type { ProcessingHealth } from "@/lib/ai/browser-detection-engine";
import type { CameraState } from "@/types/camera";

export interface BrowserMonitoringLostInput {
  /** A monitoring session is under way (what counts as "under way" is the screen's choice). */
  sessionActive: boolean;
  cameraState: CameraState;
  /** The camera is delivering no new frames (see `useCamera`). */
  isFeedStalled: boolean;
  /** The Browser AI engine is running its processing loop. */
  engineRunning: boolean;
  /** C1: repeated MediaPipe inference failures. */
  processingHealth: ProcessingHealth;
}

/**
 * True when Browser AI can no longer watch the driver during a session: the camera failed, the
 * feed stalled, or frames keep failing to process. The screen must then show the last reading as
 * stale and sound the monitoring-lost tone, never present it as current.
 */
export function isBrowserMonitoringLost(input: BrowserMonitoringLostInput): boolean {
  if (!input.sessionActive) return false;
  return (
    input.cameraState === "connection-error" ||
    input.isFeedStalled ||
    (input.engineRunning && input.processingHealth === "PERSISTENT_FAILURE")
  );
}
