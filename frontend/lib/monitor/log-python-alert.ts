import type { SafetyEvent } from "@/types/telemetry";

/** Values reported when an alert arrives without its own measurement. */
const FALLBACK_EAR = 0.18;
const FALLBACK_BY_SEVERITY = {
  CRITICAL: { perclosPct: 24.0, riskScore: 0.85 },
  WARNING: { perclosPct: 14.0, riskScore: 0.58 },
} as const;

function numberOr(value: unknown, fallback: number): number {
  return typeof value === "number" && !Number.isNaN(value) ? value : fallback;
}

/** Saves an alert raised by Local Python AI. A failed request never disturbs monitoring. */
export function logPythonAlert(
  event: SafetyEvent,
  severity: "CRITICAL" | "WARNING",
  sessionCode: string,
  timestampMs: number
): void {
  const { metrics } = event;
  const fallback = FALLBACK_BY_SEVERITY[severity];
  fetch("/api/alerts/log", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      eventId: event.event_id,
      sessionCode,
      severity,
      riskScore: typeof metrics?.risk_score === "number" ? metrics.risk_score : fallback.riskScore,
      earValue: numberOr(metrics?.ear, FALLBACK_EAR),
      perclosPct: numberOr(metrics?.perclos, fallback.perclosPct),
      poseZone: String(metrics?.pose_zone ?? "CENTER"),
      reasons: Array.isArray(metrics?.reasons) ? metrics.reasons : [`${severity}_TRANSITION`],
      cascadeDecision: "GEOMETRIC_AUTHORITATIVE",
      timestampMs,
    }),
  }).catch(() => {});
}
