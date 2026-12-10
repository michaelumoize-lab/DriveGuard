/**
 * Server-side input sanitisation and clamping for session-end aggregate fields
 * submitted to POST /api/sessions/end.
 */

export interface SanitizedSessionEndAggregates {
  attentionSeconds: number | null;
  warningSeconds: number | null;
  criticalSeconds: number | null;
  degradedSeconds: number | null;
  yawnCount: number | null;
  offRoadSeconds: number | null;
  avgQualityScore: number | null;
}

const MAX_FALLBACK_SESSION_SECONDS = 86400; // 24 hours
const MAX_YAWN_COUNT = 10000;

export function sanitizeNum(
  val: unknown,
  fallback: number,
  min?: number,
  max?: number
): number {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  if (min !== undefined && n < min) return min;
  if (max !== undefined && n > max) return max;
  return n;
}

function sanitizeOptionalNum(
  val: unknown,
  min: number,
  max: number,
  decimals: number = 3
): number | null {
  if (val === undefined || val === null || val === "") {
    return null;
  }
  const n = Number(val);
  if (!Number.isFinite(n)) {
    return null;
  }
  const clamped = Math.max(min, Math.min(max, n));
  return Number(clamped.toFixed(decimals));
}

function sanitizeOptionalInt(
  val: unknown,
  min: number,
  max: number
): number | null {
  if (val === undefined || val === null || val === "") {
    return null;
  }
  const n = Number(val);
  if (!Number.isFinite(n)) {
    return null;
  }
  const clamped = Math.max(min, Math.min(max, n));
  return Math.round(clamped);
}

export function sanitizeSessionEndAggregates(
  body: Record<string, unknown>,
  resolvedDurationSeconds: number
): SanitizedSessionEndAggregates {
  const maxStateSeconds =
    Number.isFinite(resolvedDurationSeconds) && resolvedDurationSeconds > 0
      ? Math.min(MAX_FALLBACK_SESSION_SECONDS, resolvedDurationSeconds)
      : MAX_FALLBACK_SESSION_SECONDS;

  const attentionSeconds = sanitizeOptionalNum(body.attentionSeconds, 0, maxStateSeconds, 3);
  const warningSeconds = sanitizeOptionalNum(body.warningSeconds, 0, maxStateSeconds, 3);
  const criticalSeconds = sanitizeOptionalNum(body.criticalSeconds, 0, maxStateSeconds, 3);
  const degradedSeconds = sanitizeOptionalNum(body.degradedSeconds, 0, maxStateSeconds, 3);
  const offRoadSeconds = sanitizeOptionalNum(body.offRoadSeconds, 0, maxStateSeconds, 3);
  const avgQualityScore = sanitizeOptionalNum(body.avgQualityScore, 0, 1, 3);
  const yawnCount = sanitizeOptionalInt(body.yawnCount ?? body.totalYawns, 0, MAX_YAWN_COUNT);

  return {
    attentionSeconds,
    warningSeconds,
    criticalSeconds,
    degradedSeconds,
    yawnCount,
    offRoadSeconds,
    avgQualityScore,
  };
}
