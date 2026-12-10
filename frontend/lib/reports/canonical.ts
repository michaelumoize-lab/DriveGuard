/**
 * DriveGuard — Deterministic Canonical Serialisation for Verifiable Session Reports.
 *
 * Server-only module. Produces stable UTF-8 JSON representations with:
 * - Fixed, explicit key order (independent of JS object property insertion order)
 * - Numbers rounded deterministically to 3 decimal places (-0 normalised to 0)
 * - Alert reason codes sorted lexicographically (locale-independent)
 * - Zero personally identifiable information (no driver name, email, or userId)
 *
 * Honesty note: Canonical hashing and signing prove the report summary and alert
 * records were NOT modified AFTER sealing by the server. They do not prove the
 * underlying sensor measurements were true prior to sealing.
 */

import { assertServerOnly } from "./server-guard";

assertServerOnly("lib/reports/canonical");

export const REPORT_SCHEMA_VERSION = 1;
export const CANONICAL_DECIMAL_PLACES = 3;

export interface ReportSummarySnapshot {
  schemaVersion: number;
  sessionId: string;
  sessionCode: string;
  engineType: "BROWSER" | "PYTHON" | null;
  sensitivityLevel: string;
  startedAt: string;
  endedAt: string | null;
  durationSeconds: number;
  normalSeconds: number | null;
  attentionSeconds: number | null;
  warningSeconds: number | null;
  criticalSeconds: number | null;
  degradedSeconds: number | null;
  averagePerclosPct: number | null;
  maxPerclosPct: number | null;
  totalBlinks: number;
  averageBlinkRate: number | null;
  yawnCount: number | null;
  offRoadSeconds: number | null;
  avgQualityScore: number | null;
  normalFramesCount: number;
  warningAlertsCount: number;
  criticalAlertsCount: number;
  mirrorSuppressions: number;
  alertCount: number;
}

export interface CanonicalAlertInput {
  timestampMs: number;
  severity: string;
  perclosPct: number;
  earValue: number;
  poseZone: string;
  reasons: readonly string[];
  eventId?: string | null;
}

export interface SummarySourceSession {
  id: string;
  sessionCode: string;
  engineType?: string | null;
  startedAt: Date | string;
  endedAt?: Date | string | null;
  durationSeconds: number;
  averagePerclosPct?: number | null;
  maxPerclosPct?: number | null;
  totalBlinks: number;
  averageBlinkRate?: number | null;
  normalFramesCount: number;
  warningAlertsCount: number;
  criticalAlertsCount: number;
  mirrorSuppressions: number;
  attentionSeconds?: number | null;
  warningSeconds?: number | null;
  criticalSeconds?: number | null;
  degradedSeconds?: number | null;
  yawnCount?: number | null;
  offRoadSeconds?: number | null;
  avgQualityScore?: number | null;
}

export function roundFixed(
  val: number,
  decimals: number = CANONICAL_DECIMAL_PLACES
): number {
  if (!Number.isFinite(val)) {
    throw new Error(`Cannot canonicalise non-finite numeric value: ${String(val)}`);
  }
  const rounded = Number(val.toFixed(decimals));
  return Object.is(rounded, -0) ? 0 : rounded;
}

function normalizeNullableFloat(
  val: number | null | undefined,
  decimals: number = CANONICAL_DECIMAL_PLACES
): number | null {
  if (val === null || val === undefined) return null;
  if (!Number.isFinite(val)) return null;
  return roundFixed(val, decimals);
}

function normalizeRequiredInt(val: number): number {
  if (!Number.isFinite(val)) return 0;
  const rounded = Math.round(val);
  return Object.is(rounded, -0) ? 0 : rounded;
}

function normalizeNullableInt(val: number | null | undefined): number | null {
  if (val === null || val === undefined) return null;
  if (!Number.isFinite(val)) return null;
  const rounded = Math.round(val);
  return Object.is(rounded, -0) ? 0 : rounded;
}

function normalizeIsoTimestamp(val: Date | string | null | undefined): string | null {
  if (val === null || val === undefined) return null;
  const d = val instanceof Date ? val : new Date(val);
  if (Number.isNaN(d.getTime())) {
    throw new Error(`Invalid timestamp for canonical report summary: ${String(val)}`);
  }
  return d.toISOString();
}

function normalizeEngineType(val: string | null | undefined): "BROWSER" | "PYTHON" | null {
  if (val === "BROWSER" || val === "PYTHON") return val;
  return null;
}

/**
 * Locale-independent lexicographic UTF-16 code unit sort.
 */
function sortReasons(reasons: readonly string[]): string[] {
  return reasons
    .map((r) => String(r))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

/**
 * Serialise an ordered list of `[key, value]` entries into a compact UTF-8 JSON object
 * string with strictly guaranteed key order.
 */
function stringifyOrderedEntries(entries: ReadonlyArray<readonly [string, unknown]>): string {
  const parts = entries.map(([k, v]) => `${JSON.stringify(k)}:${JSON.stringify(v)}`);
  return `{${parts.join(",")}}`;
}

/**
 * Construct a frozen, PII-free `ReportSummarySnapshot` from a completed DrivingSession row.
 */
export function buildReportSummarySnapshot(
  session: SummarySourceSession,
  alertCount: number,
  sensitivityLevel: string = "STANDARD"
): ReportSummarySnapshot {
  const durationSeconds = Math.max(0, normalizeRequiredInt(session.durationSeconds));
  const attentionSeconds = normalizeNullableFloat(session.attentionSeconds);
  const warningSeconds = normalizeNullableFloat(session.warningSeconds);
  const criticalSeconds = normalizeNullableFloat(session.criticalSeconds);
  const degradedSeconds = normalizeNullableFloat(session.degradedSeconds);

  const hasStateBreakdown =
    attentionSeconds !== null &&
    warningSeconds !== null &&
    criticalSeconds !== null &&
    degradedSeconds !== null;

  const normalSeconds = hasStateBreakdown
    ? roundFixed(
        Math.max(
          0,
          durationSeconds -
            (attentionSeconds + warningSeconds + criticalSeconds + degradedSeconds)
        )
      )
    : null;

  const startedAt = normalizeIsoTimestamp(session.startedAt);
  if (!startedAt) {
    throw new Error("DrivingSession.startedAt is required to build a report summary.");
  }

  return {
    schemaVersion: REPORT_SCHEMA_VERSION,
    sessionId: String(session.id),
    sessionCode: String(session.sessionCode),
    engineType: normalizeEngineType(session.engineType),
    sensitivityLevel: String(sensitivityLevel || "STANDARD").toUpperCase(),
    startedAt,
    endedAt: normalizeIsoTimestamp(session.endedAt),
    durationSeconds,
    normalSeconds,
    attentionSeconds,
    warningSeconds,
    criticalSeconds,
    degradedSeconds,
    averagePerclosPct: normalizeNullableFloat(session.averagePerclosPct),
    maxPerclosPct: normalizeNullableFloat(session.maxPerclosPct),
    totalBlinks: Math.max(0, normalizeRequiredInt(session.totalBlinks)),
    averageBlinkRate: normalizeNullableFloat(session.averageBlinkRate),
    yawnCount: normalizeNullableInt(session.yawnCount),
    offRoadSeconds: normalizeNullableFloat(session.offRoadSeconds),
    avgQualityScore: normalizeNullableFloat(session.avgQualityScore),
    normalFramesCount: Math.max(0, normalizeRequiredInt(session.normalFramesCount)),
    warningAlertsCount: Math.max(0, normalizeRequiredInt(session.warningAlertsCount)),
    criticalAlertsCount: Math.max(0, normalizeRequiredInt(session.criticalAlertsCount)),
    mirrorSuppressions: Math.max(0, normalizeRequiredInt(session.mirrorSuppressions)),
    alertCount: Math.max(0, normalizeRequiredInt(alertCount)),
  };
}

/**
 * Deterministically serialise a `ReportSummarySnapshot` into UTF-8 JSON with fixed
 * alphabetical key order and 3-decimal numeric normalisation.
 */
export function canonicalizeSummary(summary: ReportSummarySnapshot): string {
  const entries: ReadonlyArray<readonly [string, unknown]> = [
    ["alertCount", normalizeRequiredInt(summary.alertCount)],
    ["attentionSeconds", normalizeNullableFloat(summary.attentionSeconds)],
    ["averageBlinkRate", normalizeNullableFloat(summary.averageBlinkRate)],
    ["averagePerclosPct", normalizeNullableFloat(summary.averagePerclosPct)],
    ["avgQualityScore", normalizeNullableFloat(summary.avgQualityScore)],
    ["criticalAlertsCount", normalizeRequiredInt(summary.criticalAlertsCount)],
    ["criticalSeconds", normalizeNullableFloat(summary.criticalSeconds)],
    ["degradedSeconds", normalizeNullableFloat(summary.degradedSeconds)],
    ["durationSeconds", normalizeRequiredInt(summary.durationSeconds)],
    ["endedAt", summary.endedAt === null ? null : normalizeIsoTimestamp(summary.endedAt)],
    ["engineType", normalizeEngineType(summary.engineType)],
    ["maxPerclosPct", normalizeNullableFloat(summary.maxPerclosPct)],
    ["mirrorSuppressions", normalizeRequiredInt(summary.mirrorSuppressions)],
    ["normalFramesCount", normalizeRequiredInt(summary.normalFramesCount)],
    ["normalSeconds", normalizeNullableFloat(summary.normalSeconds)],
    ["offRoadSeconds", normalizeNullableFloat(summary.offRoadSeconds)],
    ["schemaVersion", normalizeRequiredInt(summary.schemaVersion)],
    ["sensitivityLevel", String(summary.sensitivityLevel).toUpperCase()],
    ["sessionCode", String(summary.sessionCode)],
    ["sessionId", String(summary.sessionId)],
    ["startedAt", normalizeIsoTimestamp(summary.startedAt)],
    ["totalBlinks", normalizeRequiredInt(summary.totalBlinks)],
    ["warningAlertsCount", normalizeRequiredInt(summary.warningAlertsCount)],
    ["warningSeconds", normalizeNullableFloat(summary.warningSeconds)],
    ["yawnCount", normalizeNullableInt(summary.yawnCount)],
  ];

  return stringifyOrderedEntries(entries);
}

/**
 * Deterministically serialise one alert record using strictly the 7 canonical fields:
 * `earValue`, `eventId`, `perclosPct`, `poseZone`, `reasons` (sorted), `severity`, `timestampMs`.
 */
export function canonicalizeAlert(alert: CanonicalAlertInput): string {
  const entries: ReadonlyArray<readonly [string, unknown]> = [
    ["earValue", roundFixed(alert.earValue)],
    ["eventId", alert.eventId === undefined || alert.eventId === null ? null : String(alert.eventId)],
    ["perclosPct", roundFixed(alert.perclosPct)],
    ["poseZone", String(alert.poseZone)],
    ["reasons", sortReasons(alert.reasons ?? [])],
    ["severity", String(alert.severity)],
    ["timestampMs", roundFixed(alert.timestampMs)],
  ];

  return stringifyOrderedEntries(entries);
}
