/**
 * DriveGuard — Server-side Driving Session Start Service.
 *
 * Guarantees idempotent creation keyed by `clientSessionId` (including retries
 * that re-send the same custom `sessionCode`, such as Python outbox uploads),
 * strict ownership enforcement (`existing.userId === userId`), and `engineType`
 * validation (`BROWSER | PYTHON`).
 */

import crypto from "node:crypto";
import type { EngineType } from "@prisma/client";

export interface StartedSessionRow {
  id: string;
  sessionCode: string;
  clientSessionId: string | null;
  engineType: string | null;
  status: string;
}

export interface SessionStartInput {
  sessionCode?: unknown;
  clientSessionId?: unknown;
  engineType?: unknown;
  startedAt?: unknown;
}

export type SessionStartOutcome =
  | {
      status: 200;
      deduplicated: boolean;
      row: StartedSessionRow;
    }
  | {
      status: 400 | 403 | 500;
      error: string;
    };

export interface SessionStartDbClient {
  startWithClientSessionId(params: {
    userId: string;
    clientSessionId: string;
    customCode: string | null;
    engineType: EngineType | null;
    startedAt: Date;
  }): Promise<SessionStartOutcome>;
  startLegacySession(params: {
    userId: string;
    customCode: string | null;
    engineType: EngineType | null;
    startedAt: Date;
  }): Promise<SessionStartOutcome>;
}

export function generateCollisionResistantCode(): string {
  const timePart = Date.now().toString(36).toUpperCase();
  const randPart = crypto.randomBytes(4).toString("hex").toUpperCase();
  return `DRV-${timePart}-${randPart}`;
}

function parseOptionalEngineType(raw: unknown): { valid: boolean; value: EngineType | null } {
  if (raw === undefined || raw === null || raw === "") {
    return { valid: true, value: null };
  }
  if (typeof raw !== "string") {
    return { valid: false, value: null };
  }
  const upper = raw.trim().toUpperCase();
  if (upper === "BROWSER" || upper === "PYTHON") {
    return { valid: true, value: upper as EngineType };
  }
  return { valid: false, value: null };
}

function parseOptionalStartedAt(raw: unknown): Date {
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
    const dt = new Date(raw);
    if (!Number.isNaN(dt.getTime())) return dt;
  }
  if (typeof raw === "string" && raw.trim().length > 0) {
    const dt = new Date(raw.trim());
    if (!Number.isNaN(dt.getTime())) return dt;
  }
  return new Date();
}

async function loadPrismaClient() {
  const mod = await import("@/lib/prisma");
  return mod.prisma;
}

const defaultPrismaSessionStartDb: SessionStartDbClient = {
  async startWithClientSessionId({
    userId,
    clientSessionId,
    customCode,
    engineType,
    startedAt,
  }) {
    const prisma = await loadPrismaClient();
    let attempts = 0;
    const maxAttempts = 3;
    let preferredCode = customCode;

    while (attempts < maxAttempts) {
      attempts++;
      const codeToUse = preferredCode || generateCollisionResistantCode();
      const generatedId = `ses_${crypto.randomUUID().replace(/-/g, "")}`;

      try {
        const outcome = await prisma.$transaction(async (tx) => {
          // Check existing row by clientSessionId FIRST so retries that re-send
          // the same custom sessionCode return idempotently without tripping
          // the unique constraint on sessionCode.
          const preExisting = await tx.drivingSession.findUnique({
            where: { clientSessionId },
          });
          if (preExisting) {
            if (preExisting.userId !== userId) {
              return {
                status: 403 as const,
                error: "Forbidden: clientSessionId belongs to another user",
              };
            }
            return {
              status: 200 as const,
              deduplicated: true,
              row: {
                id: preExisting.id,
                sessionCode: preExisting.sessionCode,
                clientSessionId: preExisting.clientSessionId,
                engineType: preExisting.engineType,
                status: preExisting.status,
              },
            };
          }

          const inserted = await tx.$queryRaw<StartedSessionRow[]>`
            INSERT INTO public.driving_sessions (
              id,
              "userId",
              "engineType",
              "sessionCode",
              "clientSessionId",
              status,
              "startedAt",
              "createdAt",
              "updatedAt"
            )
            VALUES (
              ${generatedId},
              ${userId},
              ${engineType}::public."EngineType",
              ${codeToUse},
              ${clientSessionId},
              'ACTIVE'::public."SessionStatus",
              ${startedAt},
              NOW(),
              NOW()
            )
            ON CONFLICT ("clientSessionId") DO NOTHING
            RETURNING id, "sessionCode", "clientSessionId", "engineType"::text AS "engineType", status::text AS status
          `;

          if (inserted.length === 1) {
            return {
              status: 200 as const,
              deduplicated: false,
              row: inserted[0],
            };
          }

          const existing = await tx.drivingSession.findUnique({
            where: { clientSessionId },
          });

          if (!existing) {
            return {
              status: 500 as const,
              error: "Unable to resolve existing driving session",
            };
          }

          if (existing.userId !== userId) {
            return {
              status: 403 as const,
              error: "Forbidden: clientSessionId belongs to another user",
            };
          }

          return {
            status: 200 as const,
            deduplicated: true,
            row: {
              id: existing.id,
              sessionCode: existing.sessionCode,
              clientSessionId: existing.clientSessionId,
              engineType: existing.engineType,
              status: existing.status,
            },
          };
        });

        return outcome;
      } catch (err: unknown) {
        const pgCode =
          (err as { code?: string; meta?: { code?: string } })?.code ||
          (err as { meta?: { code?: string } })?.meta?.code;

        if (pgCode === "P2002" || pgCode === "23505") {
          // Concurrent retry may have inserted clientSessionId right before us,
          // or sessionCode collided with a different session. Resolve cleanly.
          const raced = await prisma.drivingSession.findUnique({
            where: { clientSessionId },
          });
          if (raced) {
            if (raced.userId !== userId) {
              return {
                status: 403,
                error: "Forbidden: clientSessionId belongs to another user",
              };
            }
            return {
              status: 200,
              deduplicated: true,
              row: {
                id: raced.id,
                sessionCode: raced.sessionCode,
                clientSessionId: raced.clientSessionId,
                engineType: raced.engineType,
                status: raced.status,
              },
            };
          }

          if (attempts < maxAttempts) {
            preferredCode = null; // generate fresh collision-resistant code
            continue;
          }
        }
        throw err;
      }
    }

    return {
      status: 500,
      error: "Failed to generate unique session code after multiple attempts",
    };
  },

  async startLegacySession({ userId, customCode, engineType, startedAt }) {
    const prisma = await loadPrismaClient();
    let drivingSession = null;
    let attempts = 0;
    const maxAttempts = 3;

    while (attempts < maxAttempts && !drivingSession) {
      attempts++;
      const codeToUse = customCode || generateCollisionResistantCode();
      try {
        drivingSession = await prisma.drivingSession.create({
          data: {
            userId,
            engineType,
            sessionCode: codeToUse,
            status: "ACTIVE",
            startedAt,
          },
        });
      } catch (err: unknown) {
        const prismaCode = (err as { code?: string })?.code;
        if (prismaCode === "P2002" && !customCode && attempts < maxAttempts) {
          continue;
        }
        throw err;
      }
    }

    if (!drivingSession) {
      return {
        status: 500,
        error: "Failed to generate unique session code after multiple attempts",
      };
    }

    return {
      status: 200,
      deduplicated: false,
      row: {
        id: drivingSession.id,
        sessionCode: drivingSession.sessionCode,
        clientSessionId: drivingSession.clientSessionId,
        engineType: drivingSession.engineType,
        status: drivingSession.status,
      },
    };
  },
};

let sessionStartDbOverride: SessionStartDbClient | null = null;

export function __setSessionStartDbMock(mock: SessionStartDbClient | null): void {
  if (process.env.NODE_ENV === "production") {
    throw new Error("SECURITY ERROR: SessionStartDb mock cannot be activated in production.");
  }
  sessionStartDbOverride = mock;
}

function getSessionStartDb(): SessionStartDbClient {
  return sessionStartDbOverride ?? defaultPrismaSessionStartDb;
}

export async function startDrivingSessionForUser(
  userId: string,
  body: SessionStartInput
): Promise<SessionStartOutcome> {
  const customCode =
    typeof body.sessionCode === "string" && body.sessionCode.trim().length > 0
      ? body.sessionCode.trim()
      : null;
  const clientSessionId =
    typeof body.clientSessionId === "string" && body.clientSessionId.trim().length > 0
      ? body.clientSessionId.trim().slice(0, 128)
      : null;

  const parsedEngine = parseOptionalEngineType(body.engineType);
  if (!parsedEngine.valid) {
    return {
      status: 400,
      error: "Invalid engineType: must be 'BROWSER' or 'PYTHON'",
    };
  }

  const startedAt = parseOptionalStartedAt(body.startedAt);
  const db = getSessionStartDb();

  if (clientSessionId) {
    return db.startWithClientSessionId({
      userId,
      clientSessionId,
      customCode,
      engineType: parsedEngine.value,
      startedAt,
    });
  }

  return db.startLegacySession({
    userId,
    customCode,
    engineType: parsedEngine.value,
    startedAt,
  });
}
