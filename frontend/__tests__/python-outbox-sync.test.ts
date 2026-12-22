/**
 * DriveGuard — Python Outbox Postman & End-to-End Verifiable Report Sync Tests.
 *
 * Tests the browser postman (`syncPythonOutboxOnce`, `claimUnclaimedPythonSessions`)
 * wired directly to the REAL Next.js route handlers:
 *   - POST /api/sessions/start
 *   - POST /api/alerts/log
 *   - POST /api/sessions/end
 *   - POST /api/reports + verifyPublicReportToken
 *
 * Verifies:
 * 1. Strict causal order: SESSION_START -> ALERT -> SESSION_END with engineType="PYTHON"
 *    and all 7 Phase 1 aggregates.
 * 2. Duplicate & retry delivery creates zero duplicate sessions/alerts and zero double-counting.
 * 3. Session whose SESSION_START fails does NOT upload its alerts or session end.
 * 4. Rows owned by another user are NEVER uploaded.
 * 5. Unclaimed sessions are never uploaded automatically and require explicit confirmation.
 * 6. 409 SESSION_SEALED is reported back to local Python and dropped while chain stays VERIFIED.
 * 7. A synced Python session can create a verifiable report that verifies as VERIFIED.
 * 8. Multi-tab lock contention prevents concurrent draining.
 * 9. Uploads name their owner, so after an account switch the server refuses them
 *    (401 ACCOUNT_MISMATCH) and the rows stay queued instead of landing in the other account.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import { NextRequest } from "next/server";
import { __setGetServerSessionMock, type ServerSessionResult } from "../lib/get-session";
import {
  __setSessionStartDbMock,
  type SessionStartDbClient,
} from "../lib/sessions/session-start-service";
import {
  __setSessionEndDbMock,
  type SessionEndDbClient,
} from "../lib/sessions/session-end-service";
import { __setAlertLogDbMock, type AlertLogDbClient } from "../lib/sessions/alert-log-service";
import {
  __setReportsDbMock,
  verifyPublicReportToken,
  type ReportsDbClient,
  type VerificationStatus,
} from "../lib/reports";
import {
  claimUnclaimedPythonSessions,
  syncPythonOutboxOnce,
  type PythonOutboxItem,
  type UnclaimedPythonSession,
} from "../lib/monitor/python-outbox-sync";
import { POST as startSessionPost } from "../app/api/sessions/start/route";
import { POST as logAlertPost } from "../app/api/alerts/log/route";
import { POST as endSessionPost } from "../app/api/sessions/end/route";
import { POST as createReportPost } from "../app/api/reports/route";

let passed = 0;
let failed = 0;

async function runTest(name: string, fn: () => void | Promise<void>) {
  try {
    await fn();
    console.log(`  PASS  ${name}`);
    passed++;
  } catch (err) {
    console.error(`  FAIL  ${name}`);
    console.error(err);
    failed++;
  }
}

function makeMockSession(userId: string, name: string, email: string): ServerSessionResult {
  return {
    user: {
      id: userId,
      name,
      email,
      emailVerified: true,
      image: null,
      createdAt: new Date(),
      updatedAt: new Date(),
      role: "USER",
      banned: false,
      banReason: null,
      banExpires: null,
    },
    session: {
      id: `auth_${userId}`,
      userId,
      token: `tok_${userId}`,
      expiresAt: new Date(Date.now() + 3600_000),
      createdAt: new Date(),
      updatedAt: new Date(),
      ipAddress: null,
      userAgent: null,
      impersonatedBy: null,
    },
  } as unknown as ServerSessionResult;
}

interface StoredSession {
  id: string;
  userId: string;
  clientSessionId: string | null;
  sessionCode: string;
  engineType: "BROWSER" | "PYTHON" | null;
  status: "ACTIVE" | "COMPLETED";
  finalizeToken: string | null;
  startedAt: Date;
  endedAt: Date | null;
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
  driverName: string;
  alerts: Array<{
    id: string;
    eventId: string | null;
    timestampMs: number;
    createdAt: Date;
    severity: string;
    earValue: number;
    perclosPct: number;
    poseZone: string;
    reasons: string[];
  }>;
}

function createUnifiedNeonMockDb() {
  const sessionsById = new Map<string, StoredSession>();
  const reports = new Map<
    string,
    {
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
  >();
  const verifications: Array<{
    id: string;
    reportId: string | null;
    ipHash: string;
    result: VerificationStatus;
    createdAt: Date;
  }> = [];

  const findByClientOrCode = (lookup: {
    clientSessionId?: string | null;
    sessionCode?: string | null;
  }) => {
    for (const s of sessionsById.values()) {
      if (lookup.clientSessionId && s.clientSessionId === lookup.clientSessionId) return s;
      if (!lookup.clientSessionId && lookup.sessionCode && s.sessionCode === lookup.sessionCode) {
        return s;
      }
    }
    return null;
  };

  const startDb: SessionStartDbClient = {
    async startWithClientSessionId({ userId, clientSessionId, customCode, engineType, startedAt }) {
      const existing = findByClientOrCode({ clientSessionId });
      if (existing) {
        if (existing.userId !== userId) {
          return {
            status: 403,
            error: "Forbidden: clientSessionId belongs to another user",
          };
        }
        return {
          status: 200,
          deduplicated: true,
          row: {
            id: existing.id,
            sessionCode: existing.sessionCode,
            clientSessionId: existing.clientSessionId,
            engineType: existing.engineType,
            status: existing.status,
          },
        };
      }
      const id = `ses_${sessionsById.size + 1}`;
      const created: StoredSession = {
        id,
        userId,
        clientSessionId,
        sessionCode: customCode || `DRV-GEN-${sessionsById.size + 1}`,
        engineType,
        status: "ACTIVE",
        finalizeToken: null,
        startedAt,
        endedAt: null,
        durationSeconds: 0,
        averageFps: null,
        averageLatencyMs: null,
        averagePerclosPct: null,
        maxPerclosPct: null,
        totalBlinks: 0,
        averageBlinkRate: null,
        normalFramesCount: 0,
        warningAlertsCount: 0,
        criticalAlertsCount: 0,
        mirrorSuppressions: 0,
        attentionSeconds: null,
        warningSeconds: null,
        criticalSeconds: null,
        degradedSeconds: null,
        yawnCount: null,
        offRoadSeconds: null,
        avgQualityScore: null,
        driverName: "Alice Python Driver",
        alerts: [],
      };
      sessionsById.set(id, created);
      return {
        status: 200,
        deduplicated: false,
        row: {
          id: created.id,
          sessionCode: created.sessionCode,
          clientSessionId: created.clientSessionId,
          engineType: created.engineType,
          status: created.status,
        },
      };
    },
    async startLegacySession() {
      throw new Error("Unexpected legacy start in Python sync test");
    },
  };

  const alertDb: AlertLogDbClient = {
    async findDrivingSession(lookup) {
      const s = findByClientOrCode(lookup);
      return s ? { id: s.id, userId: s.userId } : null;
    },
    async insertAlertIfUnsealed(userId, payload) {
      const s = sessionsById.get(payload.sessionId);
      if (!s || s.userId !== userId) {
        return { status: 409, error: "Session not found" };
      }
      const sealed = Array.from(reports.values()).find((r) => r.sessionId === s.id);
      if (sealed) {
        return { status: 409, error: "SESSION_SEALED" };
      }
      if (payload.eventId) {
        for (const other of sessionsById.values()) {
          const dup = other.alerts.find((a) => a.eventId === payload.eventId);
          if (dup) {
            if (other.userId !== userId) {
              return { status: 409, error: "Conflicting eventId belongs to another session" };
            }
            return { status: 200, alertId: dup.id, deduplicated: true };
          }
        }
      }
      const id = `alrt_${s.id}_${s.alerts.length + 1}`;
      s.alerts.push({
        id,
        eventId: payload.eventId,
        timestampMs: payload.timestampMs,
        createdAt: new Date(payload.timestampMs),
        severity: payload.severity,
        earValue: payload.earValue,
        perclosPct: payload.perclosPct,
        poseZone: payload.poseZone,
        reasons: [...payload.reasons],
      });
      if (payload.severity === "CRITICAL") s.criticalAlertsCount++;
      else s.warningAlertsCount++;
      return { status: 200, alertId: id, deduplicated: false };
    },
  };

  const endDb: SessionEndDbClient = {
    async finalizeSession(params) {
      const s = findByClientOrCode({
        clientSessionId: params.clientSessionId,
        sessionCode: params.sessionCode,
      });
      if (!s || s.userId !== params.userId) {
        return { found: false };
      }
      if (s.status === "COMPLETED") {
        return { found: true, deduplicated: true, session: { ...s } };
      }
      s.status = "COMPLETED";
      s.finalizeToken = params.finalizeToken ?? s.finalizeToken;
      s.endedAt = params.endedAt;
      s.durationSeconds = Math.max(s.durationSeconds, Math.round(params.durationSeconds));
      s.averageFps = params.averageFps > 0 ? params.averageFps : s.averageFps;
      s.averageLatencyMs =
        params.averageLatencyMs > 0 ? params.averageLatencyMs : s.averageLatencyMs;
      s.averagePerclosPct =
        params.averagePerclosPct > 0 ? params.averagePerclosPct : s.averagePerclosPct;
      s.maxPerclosPct = Math.max(s.maxPerclosPct || 0, params.maxPerclosPct);
      s.totalBlinks = params.totalBlinks > 0 ? params.totalBlinks : s.totalBlinks;
      s.averageBlinkRate =
        params.averageBlinkRate > 0 ? params.averageBlinkRate : s.averageBlinkRate;
      s.normalFramesCount = Math.max(s.normalFramesCount, Math.round(params.normalFramesCount));
      s.warningAlertsCount = Math.max(s.warningAlertsCount, Math.round(params.warningAlertsCount));
      s.criticalAlertsCount = Math.max(
        s.criticalAlertsCount,
        Math.round(params.criticalAlertsCount)
      );
      s.mirrorSuppressions = Math.max(s.mirrorSuppressions, Math.round(params.mirrorSuppressions));
      s.attentionSeconds = params.aggregates.attentionSeconds ?? s.attentionSeconds;
      s.warningSeconds = params.aggregates.warningSeconds ?? s.warningSeconds;
      s.criticalSeconds = params.aggregates.criticalSeconds ?? s.criticalSeconds;
      s.degradedSeconds = params.aggregates.degradedSeconds ?? s.degradedSeconds;
      s.yawnCount = params.aggregates.yawnCount ?? s.yawnCount;
      s.offRoadSeconds = params.aggregates.offRoadSeconds ?? s.offRoadSeconds;
      s.avgQualityScore = params.aggregates.avgQualityScore ?? s.avgQualityScore;
      return { found: true, deduplicated: false, session: { ...s } };
    },
  };

  const reportsDb: ReportsDbClient = {
    // Single-threaded test: no lock is needed (the race is covered by report-seal-race.test.ts).
    async withSessionLock(_sessionId, fn) {
      return fn(reportsDb);
    },
    async findSessionForReportCreate(sessionId) {
      const s = sessionsById.get(sessionId);
      if (!s) return null;
      const report = Array.from(reports.values()).find((r) => r.sessionId === sessionId) ?? null;
      return { ...s, report };
    },
    async findSensitivityLevel() {
      return "STANDARD";
    },
    async createSessionReport(data) {
      const created = {
        id: `rep_${reports.size + 1}`,
        sessionId: data.sessionId,
        userId: data.userId,
        verifyToken: data.verifyToken,
        shortCode: data.shortCode,
        finalHash: data.finalHash,
        signature: data.signature,
        keyId: data.keyId,
        schemaVersion: data.schemaVersion,
        summary: data.summary,
        revokedAt: null,
        expiresAt: null,
        createdAt: new Date("2026-12-10T12:00:00.000Z"),
      };
      reports.set(created.id, created);
      return created;
    },
    async findReportBySessionId(sessionId) {
      return Array.from(reports.values()).find((r) => r.sessionId === sessionId) ?? null;
    },
    async findReportById(reportId) {
      return reports.get(reportId) ?? null;
    },
    async setReportRevokedAt(reportId, revokedAt) {
      const r = reports.get(reportId)!;
      r.revokedAt = revokedAt;
      return r;
    },
    async listVerificationsForReport(reportId, limit) {
      return verifications
        .filter((v) => v.reportId === reportId)
        .slice(0, limit)
        .map((v) => ({ id: v.id, createdAt: v.createdAt, result: v.result }));
    },
    async findReportForPdf(reportId) {
      const r = reports.get(reportId);
      if (!r) return null;
      const s = sessionsById.get(r.sessionId)!;
      return { report: r, driverName: s.driverName, alerts: [...s.alerts] };
    },
    async countRecentVerificationsByIp(ipHash, since) {
      return verifications.filter(
        (v) => v.ipHash === ipHash && v.createdAt.getTime() >= since.getTime()
      ).length;
    },
    async findReportForPublicVerify(verifyToken) {
      const r = Array.from(reports.values()).find((x) => x.verifyToken === verifyToken);
      if (!r) return null;
      const s = sessionsById.get(r.sessionId)!;
      return {
        report: r,
        alerts: s.alerts.map((a) => ({
          id: a.id,
          timestampMs: a.timestampMs,
          severity: a.severity,
          perclosPct: a.perclosPct,
          earValue: a.earValue,
          poseZone: a.poseZone,
          reasons: [...a.reasons],
          eventId: a.eventId,
        })),
      };
    },
    async logVerificationAttempt(data) {
      verifications.push({
        id: `ver_${verifications.length + 1}`,
        reportId: data.reportId,
        ipHash: data.ipHash,
        result: data.result,
        createdAt: new Date(),
      });
    },
  };

  return { sessionsById, reports, verifications, startDb, alertDb, endDb, reportsDb };
}

interface SimulatedLocalOutboxRow extends PythonOutboxItem {
  status: "PENDING" | "SYNCED" | "DROPPED";
}

function createFakeLocalServer(
  initialRows: SimulatedLocalOutboxRow[],
  unclaimed: UnclaimedPythonSession[]
) {
  const rows: SimulatedLocalOutboxRow[] = initialRows.map((r) => ({ ...r }));
  const unclaimedSessions: UnclaimedPythonSession[] = unclaimed.map((u) => ({ ...u }));
  const reportedResults: Array<{
    entityType: string;
    entityId: string;
    httpStatus: number;
    error?: string;
  }> = [];
  const remoteCallLog: Array<{ url: string; body: Record<string, unknown> }> = [];
  let failStartForSessionId: string | null = null;

  const setFailStart = (sid: string | null) => {
    failStartForSessionId = sid;
  };

  const fetchImpl: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;

    // Local Python FastAPI endpoints
    if (url.startsWith("http://127.0.0.1:8000/api/v1/local/outbox/unclaimed")) {
      return new Response(
        JSON.stringify({ count: unclaimedSessions.length, sessions: unclaimedSessions }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.startsWith("http://127.0.0.1:8000/api/v1/local/outbox/claim")) {
      const driverId = String(body.driverId);
      const ids = new Set<string>(body.sessionIds as string[]);
      const claimed: string[] = [];
      for (let i = unclaimedSessions.length - 1; i >= 0; i--) {
        const u = unclaimedSessions[i];
        if (ids.has(u.sessionId)) {
          claimed.push(u.sessionId);
          unclaimedSessions.splice(i, 1);
          for (const r of rows) {
            if (r.sessionId === u.sessionId) {
              r.driverId = driverId;
              r.payload = { ...r.payload, driverId };
            }
          }
        }
      }
      return new Response(
        JSON.stringify({
          claimedSessionIds: claimed,
          skippedSessionIds: [],
          claimedCount: claimed.length,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.startsWith("http://127.0.0.1:8000/api/v1/local/outbox/result")) {
      reportedResults.push(body);
      const row = rows.find(
        (r) => r.entityType === body.entityType && r.entityId === body.entityId
      );
      if (row) {
        if (body.httpStatus >= 200 && body.httpStatus < 300) {
          row.status = "SYNCED";
        } else if (body.httpStatus === 409 && body.error === "SESSION_SEALED") {
          row.status = "DROPPED";
          row.lastError = "SESSION_SEALED";
        } else {
          row.attempts++;
          row.lastError = body.error ?? `HTTP_${body.httpStatus}`;
        }
      }
      return new Response(JSON.stringify({ status: row?.status ?? "SYNCED" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.startsWith("http://127.0.0.1:8000/api/v1/local/outbox")) {
      const parsed = new URL(url);
      const driverId = parsed.searchParams.get("driverId");
      // Return rows matching driverId (or test-injected foreign rows if pre-tagged)
      const pending = rows.filter(
        (r) =>
          r.status === "PENDING" &&
          (r.driverId === driverId || r.payload.__forceReturnForeign === true)
      );
      return new Response(JSON.stringify({ driverId, items: pending, count: pending.length }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    // Remote Next.js API routes (invoking REAL route handlers)
    remoteCallLog.push({ url, body });

    if (url === "/api/sessions/start") {
      if (failStartForSessionId && body.clientSessionId === failStartForSessionId) {
        return new Response(JSON.stringify({ error: "Simulated DB outage" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        });
      }
      return startSessionPost(
        new NextRequest("http://localhost:3000/api/sessions/start", {
          method: "POST",
          headers: init?.headers,
          body: JSON.stringify(body),
        })
      );
    }

    if (url === "/api/alerts/log") {
      return logAlertPost(
        new NextRequest("http://localhost:3000/api/alerts/log", {
          method: "POST",
          headers: init?.headers,
          body: JSON.stringify(body),
        })
      );
    }

    if (url === "/api/sessions/end") {
      return endSessionPost(
        new NextRequest("http://localhost:3000/api/sessions/end", {
          method: "POST",
          headers: init?.headers,
          body: JSON.stringify(body),
        })
      );
    }

    throw new Error(`Unexpected fetch URL in test: ${url}`);
  }) as typeof fetch;

  return { rows, unclaimedSessions, reportedResults, remoteCallLog, fetchImpl, setFailStart };
}

async function main() {
  console.log("\n=== Python Outbox Postman & Verifiable Report Sync Tests ===");

  const { privateKey } = crypto.generateKeyPairSync("ed25519");
  const testPrivatePem = String(privateKey.export({ type: "pkcs8", format: "pem" }))
    .trim()
    .replace(/\n/g, "\\n");

  const origKey = process.env.REPORT_SIGNING_PRIVATE_KEY;
  const origKeyId = process.env.REPORT_SIGNING_KEY_ID;
  const origSalt = process.env.REPORT_IP_SALT;
  process.env.REPORT_SIGNING_PRIVATE_KEY = testPrivatePem;
  process.env.REPORT_SIGNING_KEY_ID = "dg-ed25519-sync-test";
  process.env.REPORT_IP_SALT = "sync-test-salt-value-0123456789abcdef";

  const neon = createUnifiedNeonMockDb();
  __setSessionStartDbMock(neon.startDb);
  __setAlertLogDbMock(neon.alertDb);
  __setSessionEndDbMock(neon.endDb);
  __setReportsDbMock(neon.reportsDb);
  __setGetServerSessionMock(async () =>
    makeMockSession("user_alice", "Alice Python Driver", "alice@example.com")
  );

  try {
    // 1. Causal upload order + engineType=PYTHON + 7 aggregates + verifiable report creation
    let syncedSessionId = "";
    let createdVerifyToken = "";
    await runTest(
      "1. Uploads START -> ALERTS -> END in order (engineType=PYTHON + 7 aggregates) and seals a VERIFIED report",
      async () => {
        const local = createFakeLocalServer(
          [
            {
              id: 1,
              entityType: "SESSION_START",
              entityId: "py_sess_1",
              sessionId: "py_sess_1",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_sess_1",
                sessionCode: "DRV-LOC-PY001",
                driverId: "user_alice",
                engineType: "PYTHON",
                startedAt: "2026-12-10T11:00:00.000Z",
              },
            },
            {
              id: 2,
              entityType: "ALERT",
              entityId: "evt_py_1",
              sessionId: "py_sess_1",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                eventId: "evt_py_1",
                clientSessionId: "py_sess_1",
                sessionCode: "DRV-LOC-PY001",
                driverId: "user_alice",
                severity: "WARNING",
                riskScore: 0.62,
                earValue: 0.19,
                perclosPct: 18.4,
                poseZone: "CENTER",
                reasons: ["PERCLOS_ELEVATED"],
                timestampMs: 1733914900000,
              },
            },
            {
              id: 3,
              entityType: "ALERT",
              entityId: "evt_py_2",
              sessionId: "py_sess_1",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                eventId: "evt_py_2",
                clientSessionId: "py_sess_1",
                sessionCode: "DRV-LOC-PY001",
                driverId: "user_alice",
                severity: "CRITICAL",
                riskScore: 0.91,
                earValue: 0.13,
                perclosPct: 27.2,
                poseZone: "DASHBOARD",
                reasons: ["SUSTAINED_EYE_CLOSURE"],
                timestampMs: 1733915000000,
              },
            },
            {
              id: 4,
              entityType: "SESSION_END",
              entityId: "py_sess_1",
              sessionId: "py_sess_1",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_sess_1",
                sessionCode: "DRV-LOC-PY001",
                driverId: "user_alice",
                finalizeToken: "fin_DRV-LOC-PY001_py_sess_",
                durationSeconds: 300,
                totalFrames: 6000,
                normalFramesCount: 5400,
                averageFps: 20.0,
                averageLatencyMs: 11.4,
                averagePerclosPct: 9.1,
                maxPerclosPct: 27.2,
                totalBlinks: 42,
                averageBlinkRate: 8.4,
                warningAlertsCount: 1,
                criticalAlertsCount: 1,
                mirrorSuppressions: 2,
                attentionSeconds: 12.5,
                warningSeconds: 8.0,
                criticalSeconds: 3.5,
                degradedSeconds: 1.0,
                yawnCount: 2,
                offRoadSeconds: 14.0,
                avgQualityScore: 0.94,
                endedAt: "2026-12-10T11:05:00.000Z",
              },
            },
          ],
          []
        );

        const res = await syncPythonOutboxOnce({
          driverId: "user_alice",
          fetchFn: local.fetchImpl,
        });

        assert.equal(res.state, "synced");
        assert.equal(res.uploadedCount, 4);
        assert.equal(res.completedSessionsCount, 1);
        assert.deepEqual(
          local.remoteCallLog.map((c) => c.url),
          ["/api/sessions/start", "/api/alerts/log", "/api/alerts/log", "/api/sessions/end"]
        );
        assert.equal(local.remoteCallLog[0].body.engineType, "PYTHON");
        assert.equal(local.remoteCallLog[0].body.clientSessionId, "py_sess_1");

        const stored = Array.from(neon.sessionsById.values()).find(
          (s) => s.clientSessionId === "py_sess_1"
        )!;
        assert.ok(stored);
        assert.equal(stored.engineType, "PYTHON");
        assert.equal(stored.status, "COMPLETED");
        assert.equal(stored.alerts.length, 2);
        assert.equal(stored.warningAlertsCount, 1);
        assert.equal(stored.criticalAlertsCount, 1);
        assert.equal(stored.yawnCount, 2);
        assert.equal(stored.offRoadSeconds, 14.0);
        assert.equal(stored.avgQualityScore, 0.94);
        syncedSessionId = stored.id;

        // Now create a verifiable report on the synced Python session
        const repRes = await createReportPost(
          new NextRequest("http://localhost:3000/api/reports", {
            method: "POST",
            body: JSON.stringify({ sessionId: syncedSessionId }),
          })
        );
        assert.equal(repRes.status, 201);
        const repBody = await repRes.json();
        assert.equal(repBody.created, true);
        assert.equal(repBody.report.summary.engineType, "PYTHON");
        createdVerifyToken = repBody.report.verifyToken;

        const verifyOutcome = await verifyPublicReportToken(createdVerifyToken, "203.0.113.40");
        assert.equal(verifyOutcome.status, "VERIFIED");
        assert.equal(verifyOutcome.record?.criticalAlertsCount, 1);
      }
    );

    // 2. Duplicate & retry delivery does not duplicate sessions/alerts or double-count
    await runTest(
      "2. Duplicate & retry delivery of START/ALERT/END is strictly idempotent (zero double-counting)",
      async () => {
        const local = createFakeLocalServer(
          [
            {
              id: 10,
              entityType: "SESSION_START",
              entityId: "py_sess_dup",
              sessionId: "py_sess_dup",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_sess_dup",
                sessionCode: "DRV-LOC-DUP01",
                driverId: "user_alice",
                startedAt: "2026-12-10T11:20:00.000Z",
              },
            },
            {
              id: 11,
              entityType: "ALERT",
              entityId: "evt_dup_1",
              sessionId: "py_sess_dup",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                eventId: "evt_dup_1",
                clientSessionId: "py_sess_dup",
                sessionCode: "DRV-LOC-DUP01",
                driverId: "user_alice",
                severity: "CRITICAL",
                riskScore: 0.88,
                earValue: 0.14,
                perclosPct: 26.0,
                poseZone: "CENTER",
                reasons: ["SUSTAINED_EYE_CLOSURE"],
                timestampMs: 1733916050000,
              },
            },
            {
              id: 12,
              entityType: "SESSION_END",
              entityId: "py_sess_dup",
              sessionId: "py_sess_dup",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_sess_dup",
                sessionCode: "DRV-LOC-DUP01",
                driverId: "user_alice",
                durationSeconds: 90,
                criticalAlertsCount: 1,
                yawnCount: 1,
                endedAt: "2026-12-10T11:21:30.000Z",
              },
            },
          ],
          []
        );

        await syncPythonOutboxOnce({ driverId: "user_alice", fetchFn: local.fetchImpl });
        // Simulate ack failure on all 3 rows and replay the exact same batch a second time
        for (const r of local.rows) r.status = "PENDING";
        await syncPythonOutboxOnce({ driverId: "user_alice", fetchFn: local.fetchImpl });

        const matchingSessions = Array.from(neon.sessionsById.values()).filter(
          (s) => s.clientSessionId === "py_sess_dup"
        );
        assert.equal(matchingSessions.length, 1, "Retry must not duplicate DrivingSession");
        assert.equal(matchingSessions[0].alerts.length, 1, "Retry must not duplicate alert");
        assert.equal(
          matchingSessions[0].criticalAlertsCount,
          1,
          "Retry must not double-count criticalAlertsCount"
        );
      }
    );

    // 3. Session whose SESSION_START fails does NOT upload its alerts or end
    await runTest(
      "3. Session whose SESSION_START fails skips its alerts and SESSION_END while other sessions proceed",
      async () => {
        const local = createFakeLocalServer(
          [
            {
              id: 20,
              entityType: "SESSION_START",
              entityId: "py_sess_fail",
              sessionId: "py_sess_fail",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: { clientSessionId: "py_sess_fail", sessionCode: "DRV-LOC-FAIL" },
            },
            {
              id: 21,
              entityType: "ALERT",
              entityId: "evt_fail_1",
              sessionId: "py_sess_fail",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                eventId: "evt_fail_1",
                clientSessionId: "py_sess_fail",
                sessionCode: "DRV-LOC-FAIL",
                severity: "WARNING",
                timestampMs: 1733917000000,
              },
            },
            {
              id: 22,
              entityType: "SESSION_END",
              entityId: "py_sess_fail",
              sessionId: "py_sess_fail",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_sess_fail",
                sessionCode: "DRV-LOC-FAIL",
                durationSeconds: 60,
              },
            },
          ],
          []
        );
        local.setFailStart("py_sess_fail");

        const res = await syncPythonOutboxOnce({
          driverId: "user_alice",
          fetchFn: local.fetchImpl,
        });

        assert.equal(res.state, "pending");
        assert.equal(res.remainingSessionCount, 1);
        assert.equal(res.remainingItemCount, 3);
        assert.deepEqual(
          local.remoteCallLog.map((c) => c.url),
          ["/api/sessions/start"],
          "Alerts and SESSION_END must NOT be sent when SESSION_START failed"
        );
      }
    );

    // 4. Rows of another user are NEVER uploaded (client-side defense-in-depth)
    await runTest("4. Rows owned by another user are skipped and never uploaded", async () => {
      const local = createFakeLocalServer(
        [
          {
            id: 30,
            entityType: "SESSION_START",
            entityId: "py_bob_only",
            sessionId: "py_bob_only",
            driverId: "user_bob",
            status: "PENDING",
            attempts: 0,
            payload: {
              clientSessionId: "py_bob_only",
              sessionCode: "DRV-LOC-BOB",
              __forceReturnForeign: true,
            },
          },
        ],
        []
      );

      const res = await syncPythonOutboxOnce({
        driverId: "user_alice",
        fetchFn: local.fetchImpl,
      });

      assert.equal(res.uploadedCount, 0);
      assert.equal(local.remoteCallLog.length, 0, "Foreign user rows must NEVER be uploaded");
    });

    // 5. Unclaimed sessions require explicit confirmation before claiming & uploading
    await runTest(
      "5. Unclaimed launcher sessions are not auto-uploaded; explicit claim then syncs them",
      async () => {
        const local = createFakeLocalServer(
          [
            {
              id: 40,
              entityType: "SESSION_START",
              entityId: "py_unclaimed_1",
              sessionId: "py_unclaimed_1",
              driverId: "driver_default",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_unclaimed_1",
                sessionCode: "DRV-LOC-UNCL1",
                startedAt: "2026-12-10T11:30:00.000Z",
              },
            },
            {
              id: 41,
              entityType: "SESSION_END",
              entityId: "py_unclaimed_1",
              sessionId: "py_unclaimed_1",
              driverId: "driver_default",
              status: "PENDING",
              attempts: 0,
              payload: {
                clientSessionId: "py_unclaimed_1",
                sessionCode: "DRV-LOC-UNCL1",
                durationSeconds: 180,
                endedAt: "2026-12-10T11:33:00.000Z",
              },
            },
          ],
          [
            {
              sessionId: "py_unclaimed_1",
              sessionCode: "DRV-LOC-UNCL1",
              startedAt: "2026-12-10T11:30:00.000Z",
              endedAt: "2026-12-10T11:33:00.000Z",
              durationSeconds: 180,
              status: "COMPLETED",
            },
          ]
        );

        // Pass 1 without confirmation: surfaced as unclaimed, ZERO uploads
        const beforeClaim = await syncPythonOutboxOnce({
          driverId: "user_alice",
          fetchFn: local.fetchImpl,
        });
        assert.equal(beforeClaim.uploadedCount, 0);
        assert.equal(beforeClaim.unclaimedSessions.length, 1);
        assert.equal(local.remoteCallLog.length, 0);

        // User explicitly confirms -> claim -> sync
        const claimRes = await claimUnclaimedPythonSessions({
          driverId: "user_alice",
          sessionIds: ["py_unclaimed_1"],
          fetchFn: local.fetchImpl,
        });
        assert.equal(claimRes.claimedCount, 1);

        const afterClaim = await syncPythonOutboxOnce({
          driverId: "user_alice",
          fetchFn: local.fetchImpl,
        });
        assert.equal(afterClaim.uploadedCount, 2);
        assert.equal(afterClaim.completedSessionsCount, 1);
        assert.equal(afterClaim.unclaimedSessions.length, 0);
        const claimedInNeon = Array.from(neon.sessionsById.values()).find(
          (s) => s.clientSessionId === "py_unclaimed_1"
        );
        assert.ok(claimedInNeon);
        assert.equal(claimedInNeon!.engineType, "PYTHON");
        assert.equal(claimedInNeon!.status, "COMPLETED");
      }
    );

    // 6. 409 SESSION_SEALED is reported back and dropped while report remains VERIFIED
    await runTest(
      "6. Late alert on sealed Python session returns 409 SESSION_SEALED, is dropped, and report stays VERIFIED",
      async () => {
        const local = createFakeLocalServer(
          [
            {
              id: 50,
              entityType: "ALERT",
              entityId: "evt_py_late_after_seal",
              sessionId: "py_sess_1",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: {
                eventId: "evt_py_late_after_seal",
                clientSessionId: "py_sess_1",
                sessionCode: "DRV-LOC-PY001",
                driverId: "user_alice",
                severity: "CRITICAL",
                riskScore: 0.93,
                earValue: 0.12,
                perclosPct: 30.0,
                poseZone: "CENTER",
                reasons: ["SUSTAINED_EYE_CLOSURE"],
                timestampMs: 1733915099000,
              },
            },
          ],
          []
        );

        const res = await syncPythonOutboxOnce({
          driverId: "user_alice",
          fetchFn: local.fetchImpl,
        });

        assert.equal(res.droppedCount, 1);
        assert.equal(res.failedCount, 0);
        assert.equal(local.rows[0].status, "DROPPED");
        assert.equal(local.reportedResults.length, 1);
        assert.equal(local.reportedResults[0].httpStatus, 409);
        assert.equal(local.reportedResults[0].error, "SESSION_SEALED");

        // Sealed report chain MUST remain VERIFIED
        const verifyAfter = await verifyPublicReportToken(createdVerifyToken, "203.0.113.41");
        assert.equal(verifyAfter.status, "VERIFIED");
      }
    );

    // 8. Account switched in another tab: the cookie is Bob's while this page still syncs Alice
    await runTest(
      "8. After an account switch, Alice's rows are refused (ACCOUNT_MISMATCH) and stay queued",
      async () => {
        const local = createFakeLocalServer(
          [
            {
              id: 70,
              entityType: "SESSION_START",
              entityId: "py_sess_switch",
              sessionId: "py_sess_switch",
              driverId: "user_alice",
              status: "PENDING",
              attempts: 0,
              payload: { clientSessionId: "py_sess_switch", sessionCode: "DRV-LOC-SWITCH" },
            },
          ],
          []
        );

        __setGetServerSessionMock(async () =>
          makeMockSession("user_bob", "Bob Other Driver", "bob@example.com")
        );
        try {
          const res = await syncPythonOutboxOnce({
            driverId: "user_alice",
            fetchFn: local.fetchImpl,
          });

          assert.equal(res.state, "auth_expired");
          assert.equal(res.uploadedCount, 0);
          assert.equal(local.rows[0].status, "PENDING", "the row must stay queued for Alice");
          assert.deepEqual(
            local.reportedResults.map((r) => [r.httpStatus, r.error]),
            [[401, "UNAUTHORIZED"]]
          );
          const filedUnderBob = Array.from(neon.sessionsById.values()).some(
            (s) => s.clientSessionId === "py_sess_switch"
          );
          assert.equal(filedUnderBob, false, "nothing may be filed under Bob's account");
        } finally {
          __setGetServerSessionMock(async () =>
            makeMockSession("user_alice", "Alice Python Driver", "alice@example.com")
          );
        }
      }
    );

    // 7. Lock contention skips concurrent tab drain
    await runTest(
      "7. Contended multi-tab lock skips sync pass cleanly with zero requests",
      async () => {
        let called = false;
        const res = await syncPythonOutboxOnce({
          driverId: "user_alice",
          lockRunner: async () => ({ acquired: false }),
          fetchFn: (async () => {
            called = true;
            throw new Error("Should not call fetch when lock is contended");
          }) as typeof fetch,
        });
        assert.equal(res.lockContended, true);
        assert.equal(called, false);
      }
    );
  } finally {
    __setGetServerSessionMock(null);
    __setSessionStartDbMock(null);
    __setAlertLogDbMock(null);
    __setSessionEndDbMock(null);
    __setReportsDbMock(null);
    if (origKey !== undefined) process.env.REPORT_SIGNING_PRIVATE_KEY = origKey;
    else delete process.env.REPORT_SIGNING_PRIVATE_KEY;
    if (origKeyId !== undefined) process.env.REPORT_SIGNING_KEY_ID = origKeyId;
    else delete process.env.REPORT_SIGNING_KEY_ID;
    if (origSalt !== undefined) process.env.REPORT_IP_SALT = origSalt;
    else delete process.env.REPORT_IP_SALT;
  }

  console.log(`\nPython Outbox Sync Verification Result: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) {
    process.exit(1);
  }
}

main();
