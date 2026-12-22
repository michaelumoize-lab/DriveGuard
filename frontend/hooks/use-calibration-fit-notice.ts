"use client";

import { useState } from "react";
import type { MonitorPhase, MonitorStatus } from "@/lib/monitor/monitor-view-model";
import type { CalibrationFit } from "@/types/telemetry";

/** What to say about the calibration: advice to recalibrate, a small note, or nothing. */
export type CalibrationFitNoticeKind = "mismatch" | "unverified" | null;

interface CalibrationFitNoticeOptions {
  fit: CalibrationFit | null | undefined;
  phase: MonitorPhase;
  status: MonitorStatus;
  /** Whose calibration this is (driver slot or engine); a change forgets the last result. */
  profileKey: string;
}

/**
 * Decides when the calibration advice is shown. Never during an alert: it must not talk a sleepy
 * driver out of a real alarm. A badly fitting calibration can hold an alert for a whole drive, so
 * the result is kept and shown once monitoring is stopped. Dismissing lasts until the next check.
 */
export function useCalibrationFitNotice({
  fit,
  phase,
  status,
  profileKey,
}: CalibrationFitNoticeOptions): { kind: CalibrationFitNoticeKind; dismiss: () => void } {
  const [last, setLast] = useState({
    profileKey,
    fitStatus: null as CalibrationFit["status"] | null,
    isDismissed: false,
  });

  const isLive = phase === "live";
  const kept = last.profileKey === profileKey ? last.fitStatus : null;
  const fitStatus = isLive ? (fit?.status ?? null) : kept;
  const isDismissed = last.isDismissed && fitStatus === "MISMATCH";
  if (
    last.profileKey !== profileKey ||
    last.fitStatus !== fitStatus ||
    last.isDismissed !== isDismissed
  ) {
    setLast({ profileKey, fitStatus, isDismissed });
  }

  let kind: CalibrationFitNoticeKind = null;
  const canAdvise = (isLive && !status.isAlerting) || phase === "ready";
  if (canAdvise && fitStatus === "MISMATCH" && !isDismissed) kind = "mismatch";
  else if (canAdvise && isLive && fitStatus === "UNVERIFIED") kind = "unverified";

  return { kind, dismiss: () => setLast((prev) => ({ ...prev, isDismissed: true })) };
}
