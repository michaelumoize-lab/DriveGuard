/**
 * DriveGuard — Server-Only Verifiable Session Report Domain Service.
 *
 * Orchestrates report creation (idempotent per COMPLETED session), revocation,
 * owner-scoped verification audit log retrieval (never exposing `ipHash`),
 * PDF source loading, and public token verification with PostgreSQL-backed
 * sliding-window rate limiting.
 *
 * Honesty note: Sealing proves post-seal integrity of stored summary & alerts;
 * it does not certify forensic ground truth of original camera measurements.
 */

import type { Prisma } from "@prisma/client";
import { assertServerOnly } from "./server-guard";
import {
  buildReportSummarySnapshot,
  type ReportSummarySnapshot,
  type SummarySourceSession,
} from "./canonical";
import { buildChain, formatShortCode, verifyChain, type ChainAlertInput } from "./hash-chain";
import { generateVerifyToken, hashIpAddress, signHash, verifySignature } from "./sign";

assertServerOnly("lib/reports/service");

async function loadPrismaClient() {
  const mod = await import("@/lib/prisma");
  return mod.prisma;
}

export const REPORT_VERIFY_RATE_LIMIT_MAX = 10;
export const REPORT_VERIFY_RATE_LIMIT_WINDOW_MS = 60_000;

export type VerificationStatus = "VERIFIED" | "INVALID" | "REVOKED" | "EXPIRED" | "RATE_LIMITED";

export interface SerializedOwnerReport {
  id: string;
  sessionId: string;
  verifyToken: string;
  shortCode: string;
  finalHash: string;
  keyId: string;
  schemaVersion: number;
  summary: ReportSummarySnapshot;
  revokedAt: string | null;
  expiresAt: string | null;
  createdAt: string;
}

export interface SerializedVerificationLogItem {
  id: string;
  createdAt: string;
  result: VerificationStatus;
}

export interface PublicVerificationRecord {
  date: string;
  startedAt: string;
  durationSeconds: number;
  criticalAlertsCount: number;
  shortCode: string;
}

export interface PublicVerificationOutcome {
  status: VerificationStatus;
  record: PublicVerificationRecord | null;
}

export interface ReportPdfAlertItem {
  id: string;
  timestampMs: number;
  createdAt: Date;
  severity: string;
  earValue: number;
  perclosPct: number;
  poseZone: string;
  reasons: string[];
  eventId: string | null;
}

export interface ReportPdfPayload {
  report: {
    id: string;
    sessionId: string;
    verifyToken: string;
    shortCode: string;
    finalHash: string;
    keyId: string;
    schemaVersion: number;
    summary: ReportSummarySnapshot;
    revokedAt: Date | null;
    expiresAt: Date | null;
    createdAt: Date;
  };
  driverName: string | null;
  alerts: ReportPdfAlertItem[];
}

interface StoredReportRecord {
  id: string;
  sessionId: string;
  userId: string;
  verifyToken: string;
  shortCode: string;
  finalHash: string;
  signature: string;
  keyId: string;
  schemaVersion: number;
  summary: unknown;
  revokedAt: Date | null;
  expiresAt: Date | null;
  createdAt: Date;
}

interface SessionWithAlertsAndReport extends SummarySourceSession {
  userId: string;
  status: string;
  alerts: Array<ChainAlertInput & { createdAt: Date }>;
  report: StoredReportRecord | null;
}

export interface ReportsDbClient {
  /**
   * Runs `fn` while holding the session's row lock, and with `fn`'s client inside the same
   * transaction. Alert inserts take the same lock (`alert-log-service.ts`), so no alert can be
   * added between reading a session's alerts and storing the report that seals them.
   * The client passed to `fn` must not call `withSessionLock` again.
   */
  withSessionLock<T>(sessionId: string, fn: (db: ReportsDbClient) => Promise<T>): Promise<T>;
  findSessionForReportCreate(sessionId: string): Promise<SessionWithAlertsAndReport | null>;
  findSensitivityLevel(userId: string, engineType: string | null | undefined): Promise<string>;
  createSessionReport(data: {
    sessionId: string;
    userId: string;
    verifyToken: string;
    shortCode: string;
    finalHash: string;
    signature: string;
    keyId: string;
    schemaVersion: number;
    summary: ReportSummarySnapshot;
  }): Promise<StoredReportRecord>;
  findReportBySessionId(sessionId: string): Promise<StoredReportRecord | null>;
  findReportById(reportId: string): Promise<StoredReportRecord | null>;
  setReportRevokedAt(reportId: string, revokedAt: Date): Promise<StoredReportRecord>;
  listVerificationsForReport(
    reportId: string,
    limit: number
  ): Promise<Array<{ id: string; createdAt: Date; result: VerificationStatus }>>;
  findReportForPdf(reportId: string): Promise<{
    report: StoredReportRecord;
    driverName: string | null;
    alerts: ReportPdfAlertItem[];
  } | null>;
  countRecentVerificationsByIp(ipHash: string, since: Date): Promise<number>;
  findReportForPublicVerify(verifyToken: string): Promise<{
    report: StoredReportRecord;
    alerts: ChainAlertInput[];
  } | null>;
  logVerificationAttempt(data: {
    reportId: string | null;
    ipHash: string;
    result: VerificationStatus;
  }): Promise<void>;
}

/** Sealing reads every alert and signs, so allow more than Prisma's 5 s default on a slow link. */
const SEAL_TRANSACTION_TIMEOUT_MS = 15_000;

function createPrismaReportsDb(
  getClient: () => Promise<Prisma.TransactionClient>
): ReportsDbClient {
  const db: ReportsDbClient = {
    async withSessionLock(sessionId, fn) {
      const prisma = await loadPrismaClient();
      return prisma.$transaction(
        async (tx) => {
          await tx.$queryRaw`SELECT id FROM public.driving_sessions WHERE id = ${sessionId} FOR UPDATE`;
          return fn(createPrismaReportsDb(async () => tx));
        },
        { timeout: SEAL_TRANSACTION_TIMEOUT_MS }
      );
    },

    async findSessionForReportCreate(sessionId) {
      const prisma = await getClient();
      const row = await prisma.drivingSession.findUnique({
        where: { id: sessionId },
        include: {
          alerts: {
            orderBy: [{ timestampMs: "asc" }, { id: "asc" }],
          },
          report: true,
        },
      });
      if (!row) return null;
      return row as unknown as SessionWithAlertsAndReport;
    },

    async findSensitivityLevel(userId, engineType) {
      const prisma = await getClient();
      if (engineType === "BROWSER" || engineType === "PYTHON") {
        const dp = await prisma.driverProfile.findUnique({
          where: { userId_engineType: { userId, engineType } },
          select: { sensitivityLevel: true },
        });
        if (dp?.sensitivityLevel) return dp.sensitivityLevel;
      }
      const up = await prisma.userProfile.findUnique({
        where: { userId },
        select: { sensitivityLevel: true },
      });
      return up?.sensitivityLevel ?? "STANDARD";
    },

    async createSessionReport(data) {
      const prisma = await getClient();
      const created = await prisma.sessionReport.create({
        data: {
          sessionId: data.sessionId,
          userId: data.userId,
          verifyToken: data.verifyToken,
          shortCode: data.shortCode,
          finalHash: data.finalHash,
          signature: data.signature,
          keyId: data.keyId,
          schemaVersion: data.schemaVersion,
          summary: data.summary as unknown as object,
        },
      });
      return created as unknown as StoredReportRecord;
    },

    async findReportBySessionId(sessionId) {
      const prisma = await getClient();
      const row = await prisma.sessionReport.findUnique({
        where: { sessionId },
      });
      return (row as unknown as StoredReportRecord) ?? null;
    },

    async findReportById(reportId) {
      const prisma = await getClient();
      const row = await prisma.sessionReport.findUnique({
        where: { id: reportId },
      });
      return (row as unknown as StoredReportRecord) ?? null;
    },

    async setReportRevokedAt(reportId, revokedAt) {
      const prisma = await getClient();
      const updated = await prisma.sessionReport.update({
        where: { id: reportId },
        data: { revokedAt },
      });
      return updated as unknown as StoredReportRecord;
    },

    async listVerificationsForReport(reportId, limit) {
      const prisma = await getClient();
      const rows = await prisma.reportVerification.findMany({
        where: { reportId },
        orderBy: { createdAt: "desc" },
        take: limit,
        select: {
          id: true,
          createdAt: true,
          result: true,
        },
      });
      return rows.map((r) => ({
        id: r.id,
        createdAt: r.createdAt,
        result: r.result as VerificationStatus,
      }));
    },

    async findReportForPdf(reportId) {
      const prisma = await getClient();
      const row = await prisma.sessionReport.findUnique({
        where: { id: reportId },
        include: {
          user: { select: { name: true } },
          session: {
            include: {
              alerts: {
                orderBy: [{ timestampMs: "asc" }, { id: "asc" }],
              },
            },
          },
        },
      });
      if (!row) return null;
      return {
        report: row as unknown as StoredReportRecord,
        driverName: row.user?.name ?? null,
        alerts: row.session.alerts.map((a) => ({
          id: a.id,
          timestampMs: a.timestampMs,
          createdAt: a.createdAt,
          severity: a.severity,
          earValue: a.earValue,
          perclosPct: a.perclosPct,
          poseZone: a.poseZone,
          reasons: a.reasons,
          eventId: a.eventId,
        })),
      };
    },

    async countRecentVerificationsByIp(ipHash, since) {
      const prisma = await getClient();
      return prisma.reportVerification.count({
        where: {
          ipHash,
          createdAt: { gte: since },
        },
      });
    },

    async findReportForPublicVerify(verifyToken) {
      const prisma = await getClient();
      // Data minimisation: strictly omit user relation (name, email, etc.).
      const row = await prisma.sessionReport.findUnique({
        where: { verifyToken },
        include: {
          session: {
            select: {
              alerts: {
                orderBy: [{ timestampMs: "asc" }, { id: "asc" }],
                select: {
                  id: true,
                  timestampMs: true,
                  severity: true,
                  perclosPct: true,
                  earValue: true,
                  poseZone: true,
                  reasons: true,
                  eventId: true,
                },
              },
            },
          },
        },
      });
      if (!row) return null;
      return {
        report: row as unknown as StoredReportRecord,
        alerts: row.session.alerts,
      };
    },

    async logVerificationAttempt(data) {
      const prisma = await getClient();
      await prisma.reportVerification.create({
        data: {
          reportId: data.reportId,
          ipHash: data.ipHash,
          result: data.result,
        },
      });
    },
  };
  return db;
}

const defaultPrismaReportsDb = createPrismaReportsDb(loadPrismaClient);

let reportsDbMock: ReportsDbClient | null = null;

export function __setReportsDbMock(mock: ReportsDbClient | null): void {
  if (process.env.NODE_ENV === "production") {
    throw new Error("__setReportsDbMock cannot be used in production");
  }
  reportsDbMock = mock;
}

function getDb(): ReportsDbClient {
  if (reportsDbMock && process.env.NODE_ENV !== "production") {
    return reportsDbMock;
  }
  return defaultPrismaReportsDb;
}

export function getAppBaseUrl(): string {
  const candidates = [
    process.env.APP_URL,
    process.env.BETTER_AUTH_URL,
    process.env.NEXT_PUBLIC_APP_URL,
    process.env.VERCEL_PROJECT_PRODUCTION_URL
      ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}`
      : undefined,
  ];
  for (const raw of candidates) {
    if (raw && raw.trim()) {
      return raw.trim().replace(/\/+$/, "");
    }
  }
  return "http://localhost:3000";
}

function serializeOwnerReport(report: StoredReportRecord): SerializedOwnerReport {
  return {
    id: report.id,
    sessionId: report.sessionId,
    verifyToken: report.verifyToken,
    shortCode: report.shortCode,
    finalHash: report.finalHash,
    keyId: report.keyId,
    schemaVersion: report.schemaVersion,
    summary: report.summary as ReportSummarySnapshot,
    revokedAt: report.revokedAt ? report.revokedAt.toISOString() : null,
    expiresAt: report.expiresAt ? report.expiresAt.toISOString() : null,
    createdAt: report.createdAt.toISOString(),
  };
}

function parseStoredSummary(raw: unknown): ReportSummarySnapshot | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  if (
    typeof obj.sessionId !== "string" ||
    typeof obj.sessionCode !== "string" ||
    typeof obj.startedAt !== "string" ||
    typeof obj.durationSeconds !== "number" ||
    typeof obj.criticalAlertsCount !== "number"
  ) {
    return null;
  }
  return obj as unknown as ReportSummarySnapshot;
}

function toPublicRecord(
  summary: ReportSummarySnapshot,
  shortCode: string
): PublicVerificationRecord {
  const startedDate = new Date(summary.startedAt);
  const isoDate = Number.isNaN(startedDate.getTime())
    ? summary.startedAt.slice(0, 10)
    : startedDate.toISOString().slice(0, 10);

  return {
    date: isoDate,
    startedAt: summary.startedAt,
    durationSeconds: Math.max(0, Math.round(summary.durationSeconds)),
    criticalAlertsCount: Math.max(0, Math.round(summary.criticalAlertsCount)),
    shortCode,
  };
}

type CreateReportOutcome =
  | { ok: true; created: boolean; report: SerializedOwnerReport }
  | { ok: false; status: 400 | 404; error: string };

export async function createOrGetSessionReport(
  userId: string,
  sessionId: string
): Promise<CreateReportOutcome> {
  const db = getDb();
  try {
    // The alerts are read and sealed under the session's row lock, so a late alert either lands
    // before the read (and is sealed) or waits and is refused with SESSION_SEALED.
    return await db.withSessionLock(sessionId, (lockedDb) =>
      sealSessionReport(lockedDb, userId, sessionId)
    );
  } catch (err: unknown) {
    // Two report requests for one session: the second sees the first one's report.
    if ((err as { code?: string })?.code === "P2002") {
      const existing = await db.findReportBySessionId(sessionId);
      if (existing && existing.userId === userId) {
        return { ok: true, created: false, report: serializeOwnerReport(existing) };
      }
    }
    throw err;
  }
}

async function sealSessionReport(
  db: ReportsDbClient,
  userId: string,
  sessionId: string
): Promise<CreateReportOutcome> {
  const drivingSession = await db.findSessionForReportCreate(sessionId);

  if (!drivingSession || drivingSession.userId !== userId) {
    return { ok: false, status: 404, error: "Session not found" };
  }

  if (drivingSession.status !== "COMPLETED") {
    return {
      ok: false,
      status: 400,
      error: "Only completed driving sessions can generate a verifiable report.",
    };
  }

  if (drivingSession.report) {
    return {
      ok: true,
      created: false,
      report: serializeOwnerReport(drivingSession.report),
    };
  }

  const sensitivityLevel = await db.findSensitivityLevel(userId, drivingSession.engineType);
  const summary = buildReportSummarySnapshot(
    drivingSession,
    drivingSession.alerts.length,
    sensitivityLevel
  );
  const chain = buildChain(summary, drivingSession.alerts);
  const signed = signHash(chain.finalHash);
  const verifyToken = generateVerifyToken();

  const created = await db.createSessionReport({
    sessionId: drivingSession.id,
    userId,
    verifyToken,
    shortCode: chain.shortCode,
    finalHash: chain.finalHash,
    signature: signed.signature,
    keyId: signed.keyId,
    schemaVersion: summary.schemaVersion,
    summary,
  });
  return {
    ok: true,
    created: true,
    report: serializeOwnerReport(created),
  };
}

export async function revokeSessionReport(
  userId: string,
  reportId: string
): Promise<
  | { ok: true; alreadyRevoked: boolean; report: SerializedOwnerReport }
  | { ok: false; status: 404; error: string }
> {
  const db = getDb();
  const report = await db.findReportById(reportId);
  if (!report || report.userId !== userId) {
    return { ok: false, status: 404, error: "Report not found" };
  }

  if (report.revokedAt) {
    return {
      ok: true,
      alreadyRevoked: true,
      report: serializeOwnerReport(report),
    };
  }

  const updated = await db.setReportRevokedAt(report.id, new Date());
  return {
    ok: true,
    alreadyRevoked: false,
    report: serializeOwnerReport(updated),
  };
}

export async function listReportVerifications(
  userId: string,
  reportId: string,
  limit: number = 50
): Promise<
  | { ok: true; verifications: SerializedVerificationLogItem[] }
  | { ok: false; status: 404; error: string }
> {
  const db = getDb();
  const report = await db.findReportById(reportId);
  if (!report || report.userId !== userId) {
    return { ok: false, status: 404, error: "Report not found" };
  }

  const safeLimit = Math.max(1, Math.min(200, Math.round(limit)));
  const rows = await db.listVerificationsForReport(report.id, safeLimit);

  // Explicitly map only timestamp & result — never expose ipHash to any client.
  return {
    ok: true,
    verifications: rows.map((r) => ({
      id: r.id,
      createdAt: r.createdAt.toISOString(),
      result: r.result,
    })),
  };
}

export async function loadReportForPdf(
  userId: string,
  reportId: string
): Promise<{ ok: true; payload: ReportPdfPayload } | { ok: false; status: 404; error: string }> {
  const db = getDb();
  const loaded = await db.findReportForPdf(reportId);
  if (!loaded || loaded.report.userId !== userId) {
    return { ok: false, status: 404, error: "Report not found" };
  }

  const summary = parseStoredSummary(loaded.report.summary);
  if (!summary) {
    return { ok: false, status: 404, error: "Report summary unavailable" };
  }

  return {
    ok: true,
    payload: {
      report: {
        id: loaded.report.id,
        sessionId: loaded.report.sessionId,
        verifyToken: loaded.report.verifyToken,
        shortCode: loaded.report.shortCode,
        finalHash: loaded.report.finalHash,
        keyId: loaded.report.keyId,
        schemaVersion: loaded.report.schemaVersion,
        summary,
        revokedAt: loaded.report.revokedAt,
        expiresAt: loaded.report.expiresAt,
        createdAt: loaded.report.createdAt,
      },
      driverName: loaded.driverName,
      alerts: loaded.alerts,
    },
  };
}

/**
 * Public, unauthenticated verification handler for `/verify/[token]`.
 *
 * - Rate-limits strictly via PostgreSQL `report_verifications` (serverless-safe).
 * - Stores only a salted SHA-256 `ipHash`, never the raw IP address.
 * - Recomputes the SHA-256 hash chain over current DB alerts and checks the
 *   Ed25519 signature before returning `VERIFIED`.
 * - Returns strictly minimal, non-PII fields (`date`, `startedAt`, `durationSeconds`,
 *   `criticalAlertsCount`, `shortCode`).
 */
export async function verifyPublicReportToken(
  rawToken: string,
  clientIp: string,
  options?: {
    now?: Date;
    rateLimitMax?: number;
    rateLimitWindowMs?: number;
    publicKeyPem?: string;
  }
): Promise<PublicVerificationOutcome> {
  const db = getDb();
  const now = options?.now ?? new Date();
  const limitMax = options?.rateLimitMax ?? REPORT_VERIFY_RATE_LIMIT_MAX;
  const windowMs = options?.rateLimitWindowMs ?? REPORT_VERIFY_RATE_LIMIT_WINDOW_MS;

  const ipHash = hashIpAddress(clientIp);
  const windowStart = new Date(now.getTime() - windowMs);
  const token = String(rawToken || "").trim();

  const recentAttempts = await db.countRecentVerificationsByIp(ipHash, windowStart);
  if (recentAttempts >= limitMax) {
    const existing = token ? await db.findReportForPublicVerify(token) : null;
    await db.logVerificationAttempt({
      reportId: existing?.report.id ?? null,
      ipHash,
      result: "RATE_LIMITED",
    });
    return { status: "RATE_LIMITED", record: null };
  }

  if (!token || token.length > 128) {
    await db.logVerificationAttempt({
      reportId: null,
      ipHash,
      result: "INVALID",
    });
    return { status: "INVALID", record: null };
  }

  const found = await db.findReportForPublicVerify(token);
  if (!found) {
    await db.logVerificationAttempt({
      reportId: null,
      ipHash,
      result: "INVALID",
    });
    return { status: "INVALID", record: null };
  }

  const { report, alerts } = found;
  const summary = parseStoredSummary(report.summary);
  const minimalRecord = summary ? toPublicRecord(summary, report.shortCode) : null;

  if (report.revokedAt !== null) {
    await db.logVerificationAttempt({
      reportId: report.id,
      ipHash,
      result: "REVOKED",
    });
    return { status: "REVOKED", record: null };
  }

  if (report.expiresAt !== null && report.expiresAt.getTime() <= now.getTime()) {
    await db.logVerificationAttempt({
      reportId: report.id,
      ipHash,
      result: "EXPIRED",
    });
    return { status: "EXPIRED", record: null };
  }

  if (!summary) {
    await db.logVerificationAttempt({
      reportId: report.id,
      ipHash,
      result: "INVALID",
    });
    return { status: "INVALID", record: null };
  }

  let chainValid = false;
  let shortCodeMatches = false;
  try {
    const chainCheck = verifyChain(summary, alerts, report.finalHash);
    chainValid = chainCheck.valid;
    shortCodeMatches =
      formatShortCode(report.finalHash).toLowerCase() ===
      String(report.shortCode || "").toLowerCase();
  } catch {
    chainValid = false;
    shortCodeMatches = false;
  }

  const sigValid =
    chainValid &&
    shortCodeMatches &&
    verifySignature(report.finalHash, report.signature, {
      publicKeyPem: options?.publicKeyPem,
      reportKeyId: report.keyId,
    });

  const finalStatus: VerificationStatus = sigValid ? "VERIFIED" : "INVALID";
  await db.logVerificationAttempt({
    reportId: report.id,
    ipHash,
    result: finalStatus,
  });

  return {
    status: finalStatus,
    record: finalStatus === "VERIFIED" ? minimalRecord : null,
  };
}
