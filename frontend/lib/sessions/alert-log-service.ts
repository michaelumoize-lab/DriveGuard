/**
 * DriveGuard — Server-side Drowsiness Alert Persistence Service.
 *
 * Enforces:
 * - Session ownership scoping (`session.userId === userId`)
 * - Immutability of sealed sessions: once a `SessionReport` exists for a session,
 *   any late-arriving alert (e.g., from offline browser queue or Python outbox)
 *   MUST be rejected with HTTP 409 `{ error: "SESSION_SEALED" }` without inserting
 *   rows or incrementing counters, so the SHA-256 hash chain cannot be broken.
 * - Atomic `eventId` deduplication via `ON CONFLICT ("eventId") DO NOTHING`.
 */

import crypto from "node:crypto";

interface InsertedAlertRow {
  id: string;
}

export interface AlertLogInput {
  sessionCode?: unknown;
  clientSessionId?: unknown;
  eventId?: unknown;
  severity?: unknown;
  riskScore?: unknown;
  earValue?: unknown;
  perclosPct?: unknown;
  poseZone?: unknown;
  reasons?: unknown;
  cascadeDecision?: unknown;
  timestampMs?: unknown;
}

export interface NormalizedAlertPayload {
  sessionId: string;
  eventId: string | null;
  timestampMs: number;
  severity: "WARNING" | "CRITICAL";
  riskScore: number;
  earValue: number;
  perclosPct: number;
  poseZone: string;
  reasons: string[];
  cascadeDecision: string;
}

export type AlertLogTxResult =
  { status: 200; alertId: string; deduplicated: boolean } | { status: 409; error: string };

export type AlertLogOutcome =
  | { status: 200; alertId: string; deduplicated: boolean }
  | { status: 400; error: string }
  | { status: 404; error: string }
  | { status: 409; error: string };

export interface AlertLogDbClient {
  findDrivingSession(lookup: {
    clientSessionId?: string;
    sessionCode?: string;
  }): Promise<{ id: string; userId: string } | null>;
  insertAlertIfUnsealed(userId: string, payload: NormalizedAlertPayload): Promise<AlertLogTxResult>;
}

async function loadPrismaClient() {
  const mod = await import("@/lib/prisma");
  return mod.prisma;
}

const defaultPrismaAlertLogDb: AlertLogDbClient = {
  async findDrivingSession(lookup) {
    const prisma = await loadPrismaClient();
    if (lookup.clientSessionId) {
      return prisma.drivingSession.findUnique({
        where: { clientSessionId: lookup.clientSessionId },
        select: { id: true, userId: true },
      });
    }
    if (lookup.sessionCode) {
      return prisma.drivingSession.findUnique({
        where: { sessionCode: lookup.sessionCode },
        select: { id: true, userId: true },
      });
    }
    return null;
  },

  async insertAlertIfUnsealed(userId, payload) {
    const prisma = await loadPrismaClient();
    return prisma.$transaction(async (tx) => {
      // Same row lock as report sealing (reports/service.ts `withSessionLock`): if a report is
      // being sealed right now, wait for it, so the check below sees it. Without the lock an
      // alert could slip in between the seal's read and its insert and break the hash chain.
      await tx.$queryRaw`SELECT id FROM public.driving_sessions WHERE id = ${payload.sessionId} FOR UPDATE`;

      // Guard inside the transaction: sealed sessions are immutable and must
      // never accept late alerts that would invalidate the report's hash chain.
      const existingReport = await tx.sessionReport.findUnique({
        where: { sessionId: payload.sessionId },
        select: { id: true },
      });
      if (existingReport) {
        return {
          status: 409 as const,
          error: "SESSION_SEALED",
        };
      }

      if (payload.eventId) {
        const generatedAlertId = `alrt_${crypto.randomUUID().replace(/-/g, "")}`;
        const inserted = await tx.$queryRaw<InsertedAlertRow[]>`
          INSERT INTO public.drowsiness_alerts (
            id,
            "sessionId",
            "eventId",
            "timestampMs",
            severity,
            "riskScore",
            "earValue",
            "perclosPct",
            "poseZone",
            reasons,
            "cascadeDecision",
            "createdAt"
          )
          VALUES (
            ${generatedAlertId},
            ${payload.sessionId},
            ${payload.eventId},
            ${payload.timestampMs},
            ${payload.severity},
            ${payload.riskScore},
            ${payload.earValue},
            ${payload.perclosPct},
            ${payload.poseZone},
            ${payload.reasons}::text[],
            ${payload.cascadeDecision},
            NOW()
          )
          ON CONFLICT ("eventId") DO NOTHING
          RETURNING id
        `;

        if (inserted.length === 1) {
          await tx.drivingSession.update({
            where: { id: payload.sessionId },
            data:
              payload.severity === "CRITICAL"
                ? { criticalAlertsCount: { increment: 1 } }
                : { warningAlertsCount: { increment: 1 } },
          });

          return {
            status: 200 as const,
            alertId: inserted[0].id,
            deduplicated: false,
          };
        }

        // Duplicate eventId (including concurrent race): verify ownership without incrementing counters
        const existingAlert = await tx.drowsinessAlert.findUnique({
          where: { eventId: payload.eventId },
          include: { session: { select: { userId: true } } },
        });

        if (!existingAlert || existingAlert.session.userId !== userId) {
          return {
            status: 409 as const,
            error: "Conflicting eventId belongs to another session",
          };
        }

        return {
          status: 200 as const,
          alertId: existingAlert.id,
          deduplicated: true,
        };
      }

      // Legacy fallback when caller does not supply eventId
      const created = await tx.drowsinessAlert.create({
        data: {
          sessionId: payload.sessionId,
          timestampMs: payload.timestampMs,
          severity: payload.severity,
          riskScore: payload.riskScore,
          earValue: payload.earValue,
          perclosPct: payload.perclosPct,
          poseZone: payload.poseZone,
          reasons: payload.reasons,
          cascadeDecision: payload.cascadeDecision,
        },
      });

      await tx.drivingSession.update({
        where: { id: payload.sessionId },
        data:
          payload.severity === "CRITICAL"
            ? { criticalAlertsCount: { increment: 1 } }
            : { warningAlertsCount: { increment: 1 } },
      });

      return {
        status: 200 as const,
        alertId: created.id,
        deduplicated: false,
      };
    });
  },
};

let alertLogDbOverride: AlertLogDbClient | null = null;

/**
 * Test-only hook to inject an in-memory AlertLogDbClient during unit tests.
 * Refuses to activate in production environments.
 */
export function __setAlertLogDbMock(mock: AlertLogDbClient | null): void {
  if (process.env.NODE_ENV === "production") {
    throw new Error("SECURITY ERROR: AlertLogDb mock cannot be activated in production.");
  }
  alertLogDbOverride = mock;
}

function getAlertLogDb(): AlertLogDbClient {
  return alertLogDbOverride ?? defaultPrismaAlertLogDb;
}

export async function logDrowsinessAlertForUser(
  userId: string,
  body: AlertLogInput
): Promise<AlertLogOutcome> {
  const {
    sessionCode,
    clientSessionId,
    eventId,
    severity = "WARNING",
    riskScore = 0.5,
    earValue = 0.2,
    perclosPct = 15.0,
    poseZone = "CENTER",
    reasons = [],
    cascadeDecision = "GEOMETRIC_AUTHORITATIVE",
    timestampMs = Date.now(),
  } = body;

  const trimmedSessionCode =
    typeof sessionCode === "string" && sessionCode.trim().length > 0 ? sessionCode.trim() : null;
  const trimmedClientSessionId =
    typeof clientSessionId === "string" && clientSessionId.trim().length > 0
      ? clientSessionId.trim()
      : null;
  const trimmedEventId =
    typeof eventId === "string" && eventId.trim().length > 0 ? eventId.trim().slice(0, 128) : null;

  if (!trimmedSessionCode && !trimmedClientSessionId) {
    return {
      status: 400,
      error: "sessionCode or clientSessionId is required",
    };
  }

  const db = getAlertLogDb();
  const drivingSession = await db.findDrivingSession(
    trimmedClientSessionId
      ? { clientSessionId: trimmedClientSessionId }
      : { sessionCode: trimmedSessionCode! }
  );

  if (!drivingSession || drivingSession.userId !== userId) {
    return { status: 404, error: "Session not found or forbidden" };
  }

  // Input validation & clamping
  const parsedRisk = Math.max(
    0.0,
    Math.min(1.0, Number.isFinite(Number(riskScore)) ? Number(riskScore) : 0.5)
  );
  const parsedEar = Math.max(0.0, Number.isFinite(Number(earValue)) ? Number(earValue) : 0.2);
  const parsedPerclos = Math.max(
    0.0,
    Math.min(100.0, Number.isFinite(Number(perclosPct)) ? Number(perclosPct) : 15.0)
  );
  const parsedTimestamp =
    Number.isFinite(Number(timestampMs)) && Number(timestampMs) > 0
      ? Number(timestampMs)
      : Date.now();
  const normalizedSeverity: "WARNING" | "CRITICAL" =
    String(severity).toUpperCase() === "CRITICAL" ? "CRITICAL" : "WARNING";
  const normalizedPoseZone = String(poseZone || "CENTER");
  const MAX_ALERT_REASONS = 20;
  const MAX_REASON_LENGTH = 128;
  const rawReasons = Array.isArray(reasons) ? reasons : reasons != null ? [reasons] : [];
  const normalizedReasons = rawReasons
    .slice(0, MAX_ALERT_REASONS)
    .map((item) => String(item).trim().slice(0, MAX_REASON_LENGTH))
    .filter((item) => item.length > 0);
  const normalizedCascade =
    String(cascadeDecision || "GEOMETRIC_AUTHORITATIVE")
      .trim()
      .slice(0, 64) || "GEOMETRIC_AUTHORITATIVE";

  return db.insertAlertIfUnsealed(userId, {
    sessionId: drivingSession.id,
    eventId: trimmedEventId,
    timestampMs: parsedTimestamp,
    severity: normalizedSeverity,
    riskScore: parsedRisk,
    earValue: parsedEar,
    perclosPct: parsedPerclos,
    poseZone: normalizedPoseZone,
    reasons: normalizedReasons,
    cascadeDecision: normalizedCascade,
  });
}
