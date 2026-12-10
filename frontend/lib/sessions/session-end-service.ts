/**
 * DriveGuard — Server-side Driving Session End Service.
 *
 * Guarantees idempotent finalization via row locking (`FOR UPDATE`), strict user
 * ownership checks, no double counting on retries, and clamped Phase 1 aggregates.
 */

import {
  sanitizeNum,
  sanitizeSessionEndAggregates,
  type SanitizedSessionEndAggregates,
} from "./sanitize-session-aggregates";

interface LockedSessionRow {
  id: string;
  userId: string;
  sessionCode: string;
  status: string;
  finalizeToken: string | null;
  durationSeconds: number;
  averageFps: number | null;
  averageLatencyMs: number | null;
  averagePerclosPct: number | null;
  maxPerclosPct: number | null;
  totalBlinks: number;
  averageBlinkRate: number | null;
  normalFramesCount: number;
  warningAlertsCount: number;
  criticalAlertsCount: number;
  mirrorSuppressions: number;
  attentionSeconds: number | null;
  warningSeconds: number | null;
  criticalSeconds: number | null;
  degradedSeconds: number | null;
  yawnCount: number | null;
  offRoadSeconds: number | null;
  avgQualityScore: number | null;
}

export interface NormalizedSessionEndParams {
  userId: string;
  sessionCode: string | null;
  clientSessionId: string | null;
  finalizeToken: string | null;
  endedAt: Date;
  durationSeconds: number;
  averageFps: number;
  averageLatencyMs: number;
  averagePerclosPct: number;
  maxPerclosPct: number;
  totalBlinks: number;
  averageBlinkRate: number;
  normalFramesCount: number;
  warningAlertsCount: number;
  criticalAlertsCount: number;
  mirrorSuppressions: number;
  aggregates: SanitizedSessionEndAggregates;
}

export type SessionEndOutcome =
  | { status: 200; deduplicated: boolean; session: unknown }
  | { status: 400 | 404; error: string };

export interface SessionEndDbClient {
  finalizeSession(
    params: NormalizedSessionEndParams
  ): Promise<{ found: false } | { found: true; deduplicated: boolean; session: unknown }>;
}

async function loadPrismaClient() {
  const mod = await import("@/lib/prisma");
  return mod.prisma;
}

const defaultPrismaSessionEndDb: SessionEndDbClient = {
  async finalizeSession(params) {
    const prisma = await loadPrismaClient();
    return prisma.$transaction(async (tx) => {
      const rows = params.clientSessionId
        ? await tx.$queryRaw<LockedSessionRow[]>`
            SELECT
              id,
              "userId",
              "sessionCode",
              status::text AS status,
              "finalizeToken",
              "durationSeconds",
              "averageFps",
              "averageLatencyMs",
              "averagePerclosPct",
              "maxPerclosPct",
              "totalBlinks",
              "averageBlinkRate",
              "normalFramesCount",
              "warningAlertsCount",
              "criticalAlertsCount",
              "mirrorSuppressions",
              "attentionSeconds",
              "warningSeconds",
              "criticalSeconds",
              "degradedSeconds",
              "yawnCount",
              "offRoadSeconds",
              "avgQualityScore"
            FROM public.driving_sessions
            WHERE "clientSessionId" = ${params.clientSessionId}
            LIMIT 1
            FOR UPDATE
          `
        : await tx.$queryRaw<LockedSessionRow[]>`
            SELECT
              id,
              "userId",
              "sessionCode",
              status::text AS status,
              "finalizeToken",
              "durationSeconds",
              "averageFps",
              "averageLatencyMs",
              "averagePerclosPct",
              "maxPerclosPct",
              "totalBlinks",
              "averageBlinkRate",
              "normalFramesCount",
              "warningAlertsCount",
              "criticalAlertsCount",
              "mirrorSuppressions",
              "attentionSeconds",
              "warningSeconds",
              "criticalSeconds",
              "degradedSeconds",
              "yawnCount",
              "offRoadSeconds",
              "avgQualityScore"
            FROM public.driving_sessions
            WHERE "sessionCode" = ${params.sessionCode!}
            LIMIT 1
            FOR UPDATE
          `;

      const existing = rows[0];
      if (!existing || existing.userId !== params.userId) {
        return { found: false as const };
      }

      // Already finalized: return existing record idempotently without mutating stats
      if (existing.status === "COMPLETED") {
        const finalizedSession = await tx.drivingSession.findUnique({
          where: { id: existing.id },
        });
        return {
          found: true as const,
          deduplicated: true,
          session: finalizedSession,
        };
      }

      const updated = await tx.drivingSession.update({
        where: { id: existing.id },
        data: {
          status: "COMPLETED",
          finalizeToken: params.finalizeToken ?? existing.finalizeToken,
          endedAt: params.endedAt,
          durationSeconds: Math.max(
            existing.durationSeconds,
            Math.round(params.durationSeconds)
          ),
          averageFps: params.averageFps > 0 ? params.averageFps : existing.averageFps,
          averageLatencyMs:
            params.averageLatencyMs > 0
              ? params.averageLatencyMs
              : existing.averageLatencyMs,
          averagePerclosPct:
            params.averagePerclosPct > 0
              ? params.averagePerclosPct
              : existing.averagePerclosPct,
          maxPerclosPct: Math.max(existing.maxPerclosPct || 0, params.maxPerclosPct),
          totalBlinks:
            params.totalBlinks > 0 ? params.totalBlinks : existing.totalBlinks,
          averageBlinkRate:
            params.averageBlinkRate > 0
              ? params.averageBlinkRate
              : existing.averageBlinkRate,
          normalFramesCount: Math.max(
            existing.normalFramesCount,
            Math.round(params.normalFramesCount)
          ),
          warningAlertsCount: Math.max(
            existing.warningAlertsCount,
            Math.round(params.warningAlertsCount)
          ),
          criticalAlertsCount: Math.max(
            existing.criticalAlertsCount,
            Math.round(params.criticalAlertsCount)
          ),
          mirrorSuppressions: Math.max(
            existing.mirrorSuppressions,
            Math.round(params.mirrorSuppressions)
          ),
          attentionSeconds:
            params.aggregates.attentionSeconds ?? existing.attentionSeconds,
          warningSeconds: params.aggregates.warningSeconds ?? existing.warningSeconds,
          criticalSeconds:
            params.aggregates.criticalSeconds ?? existing.criticalSeconds,
          degradedSeconds:
            params.aggregates.degradedSeconds ?? existing.degradedSeconds,
          yawnCount: params.aggregates.yawnCount ?? existing.yawnCount,
          offRoadSeconds: params.aggregates.offRoadSeconds ?? existing.offRoadSeconds,
          avgQualityScore:
            params.aggregates.avgQualityScore ?? existing.avgQualityScore,
        },
      });

      return {
        found: true as const,
        deduplicated: false,
        session: updated,
      };
    });
  },
};

let sessionEndDbOverride: SessionEndDbClient | null = null;

export function __setSessionEndDbMock(mock: SessionEndDbClient | null): void {
  if (process.env.NODE_ENV === "production") {
    throw new Error("SECURITY ERROR: SessionEndDb mock cannot be activated in production.");
  }
  sessionEndDbOverride = mock;
}

function getSessionEndDb(): SessionEndDbClient {
  return sessionEndDbOverride ?? defaultPrismaSessionEndDb;
}

export async function endDrivingSessionForUser(
  userId: string,
  body: Record<string, unknown>
): Promise<SessionEndOutcome> {
  const {
    sessionCode,
    clientSessionId,
    finalizeToken,
    endedAt,
    durationSeconds,
    durationSec,
    averageFps = 0,
    averageLatencyMs = 0,
    averagePerclosPct = 0,
    maxPerclosPct,
    maxPerclos,
    totalBlinks = 0,
    averageBlinkRate = 0,
    normalFramesCount,
    totalFrames,
    warningAlertsCount = 0,
    criticalAlertsCount,
    criticalAlerts,
    mirrorSuppressions = 0,
  } = body;

  const trimmedSessionCode =
    typeof sessionCode === "string" && sessionCode.trim().length > 0
      ? sessionCode.trim()
      : null;
  const trimmedClientSessionId =
    typeof clientSessionId === "string" && clientSessionId.trim().length > 0
      ? clientSessionId.trim()
      : null;
  const normalizedFinalizeToken =
    typeof finalizeToken === "string" && finalizeToken.trim().length > 0
      ? finalizeToken.trim().slice(0, 128)
      : null;

  if (!trimmedSessionCode && !trimmedClientSessionId) {
    return { status: 400, error: "sessionCode or clientSessionId is required" };
  }

  const resolvedDuration = Math.max(0, sanitizeNum(durationSeconds ?? durationSec, 0));
  const resolvedMaxPerclos = sanitizeNum(maxPerclosPct ?? maxPerclos, 0, 0, 100);
  const resolvedNormalFrames = Math.max(
    0,
    Math.round(sanitizeNum(normalFramesCount ?? totalFrames, 0))
  );
  const resolvedCriticalAlerts = Math.max(
    0,
    Math.round(sanitizeNum(criticalAlertsCount ?? criticalAlerts, 0))
  );
  const resolvedAvgFps = Math.max(0, sanitizeNum(averageFps, 0));
  const resolvedAvgLatency = Math.max(0, sanitizeNum(averageLatencyMs, 0));
  const resolvedAvgPerclos = sanitizeNum(averagePerclosPct, 0, 0, 100);
  const resolvedTotalBlinks = Math.max(0, Math.round(sanitizeNum(totalBlinks, 0)));
  const resolvedAvgBlinkRate = Math.max(0, sanitizeNum(averageBlinkRate, 0));
  const resolvedWarningAlerts = Math.max(
    0,
    Math.round(sanitizeNum(warningAlertsCount, 0))
  );
  const resolvedMirrorSuppressions = Math.max(
    0,
    Math.round(sanitizeNum(mirrorSuppressions, 0))
  );
  const sanitizedAggregates = sanitizeSessionEndAggregates(body, resolvedDuration);

  let resolvedEndedAt = new Date();
  if (typeof endedAt === "string" && endedAt.trim().length > 0) {
    const parsed = new Date(endedAt.trim());
    if (!Number.isNaN(parsed.getTime())) resolvedEndedAt = parsed;
  } else if (typeof endedAt === "number" && Number.isFinite(endedAt) && endedAt > 0) {
    const parsed = new Date(endedAt);
    if (!Number.isNaN(parsed.getTime())) resolvedEndedAt = parsed;
  }

  const outcome = await getSessionEndDb().finalizeSession({
    userId,
    sessionCode: trimmedSessionCode,
    clientSessionId: trimmedClientSessionId,
    finalizeToken: normalizedFinalizeToken,
    endedAt: resolvedEndedAt,
    durationSeconds: resolvedDuration,
    averageFps: resolvedAvgFps,
    averageLatencyMs: resolvedAvgLatency,
    averagePerclosPct: resolvedAvgPerclos,
    maxPerclosPct: resolvedMaxPerclos,
    totalBlinks: resolvedTotalBlinks,
    averageBlinkRate: resolvedAvgBlinkRate,
    normalFramesCount: resolvedNormalFrames,
    warningAlertsCount: resolvedWarningAlerts,
    criticalAlertsCount: resolvedCriticalAlerts,
    mirrorSuppressions: resolvedMirrorSuppressions,
    aggregates: sanitizedAggregates,
  });

  if (!outcome.found) {
    return { status: 404, error: "Session not found or forbidden" };
  }

  return {
    status: 200,
    deduplicated: outcome.deduplicated,
    session: outcome.session,
  };
}
