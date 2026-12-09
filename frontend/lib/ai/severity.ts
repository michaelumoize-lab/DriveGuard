/**
 * DriveGuard — Normalised alert severity score (G8).
 *
 * `riskScore` (alerts table) and `risk_score` (live telemetry) are NOT computed risk
 * probabilities. DriveGuard's decisions are rule-based (DecisionEngine); there is no
 * probabilistic risk model. The field holds the alert severity level mapped to [0, 1]:
 *
 *   NORMAL 0.00 · ATTENTION 0.33 · WARNING 0.67 · CRITICAL 1.00
 *
 * The column name is kept for database / API compatibility (non-nullable Prisma column).
 * `formatSeverity` also reads alerts stored before this change (0.95 / 0.65 / 0.45 / 0.05).
 */

export type SeverityLevelName = "NORMAL" | "ATTENTION" | "WARNING" | "CRITICAL";

export const SEVERITY_SCORE: Record<SeverityLevelName, number> = {
  NORMAL: 0.0,
  ATTENTION: 0.33,
  WARNING: 0.67,
  CRITICAL: 1.0,
};

const SEVERITY_INDEX: Record<SeverityLevelName, number> = {
  NORMAL: 0,
  ATTENTION: 1,
  WARNING: 2,
  CRITICAL: 3,
};

/** Map any DriveGuard state name (DrowsinessState, ManagedAlertState, display state) to a level. */
export function severityLevelForState(state: string | null | undefined): SeverityLevelName {
  switch (String(state ?? "").toUpperCase()) {
    case "CRITICAL":
    case "CRITICAL_WARNING":
      return "CRITICAL";
    case "WARNING":
    case "DROWSINESS_WARNING":
      return "WARNING";
    case "ATTENTION":
      return "ATTENTION";
    default:
      return "NORMAL";
  }
}

/** Normalised severity score in [0, 1] for a state name. */
export function severityScoreForState(state: string | null | undefined): number {
  return SEVERITY_SCORE[severityLevelForState(state)];
}

/** Severity level for a stored score (works for current and pre-G8 values). */
export function severityLevelForScore(score: number | null | undefined): SeverityLevelName {
  const s = Number(score);
  if (!Number.isFinite(s)) return "NORMAL";
  if (s >= 0.85) return "CRITICAL";
  if (s >= 0.5) return "WARNING";
  if (s >= 0.2) return "ATTENTION";
  return "NORMAL";
}

/** Human-readable severity, e.g. { label: "Warning", step: "2/3" }. */
export function formatSeverity(score: number | null | undefined): {
  level: SeverityLevelName;
  label: string;
  step: string;
  fraction: number;
} {
  const level = severityLevelForScore(score);
  const idx = SEVERITY_INDEX[level];
  return {
    level,
    label: level.charAt(0) + level.slice(1).toLowerCase(),
    step: `${idx}/3`,
    fraction: idx / 3,
  };
}
