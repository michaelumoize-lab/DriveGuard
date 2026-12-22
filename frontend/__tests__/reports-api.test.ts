/**
 * DriveGuard — Phase 4 Verifiable Session Reports API, PDF & Public Verification Tests.
 *
 * Verifies against an isolated in-memory mock DB (zero Neon writes):
 * 1. Unauthenticated requests to owner endpoints return 401.
 * 2. Cross-user access returns 404 without leaking report/session existence.
 * 3. Non-completed (ACTIVE) session returns 400 on POST /api/reports.
 * 4. POST /api/reports is idempotent (1st call 201 created=true, 2nd call 200 created=false).
 * 5. GET /api/reports/public-key returns { keyId, publicKeyPem } publicly without auth.
 * 6. GET /api/reports/[id]/pdf streams a valid PDF binary (%PDF-) with attachment header.
 * 7. verifyPublicReportToken returns VERIFIED for an intact report, INVALID if DB alerts
 *    are tampered with, and strictly omits userId/email/name/reasons/ipHash.
 * 8. POST /api/reports/[id]/revoke sets revokedAt and causes verify to return REVOKED.
 * 9. GET /api/reports/[id]/verifications lists timestamps & results without ever leaking ipHash.
 * 10. Database-backed rate limit returns RATE_LIMITED after threshold (10/min per ipHash).
 */

import "dotenv/config";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { NextRequest } from "next/server";
import { __setGetServerSessionMock, type ServerSessionResult } from "../lib/get-session";
import {
  __setReportsDbMock,
  extractTrustedClientIp,
  verifyPublicReportToken,
  type ReportsDbClient,
  type VerificationStatus,
} from "../lib/reports";
import { __setAlertLogDbMock, type AlertLogDbClient } from "../lib/sessions/alert-log-service";
import {
  OfflineEventQueue,
  OFFLINE_ALERTS_STORAGE_KEY,
  getUnsyncedOfflineSessionCounts,
} from "../lib/ai/offline-event-queue";
import { POST as logAlertPost } from "../app/api/alerts/log/route";
import { POST as createReportPost } from "../app/api/reports/route";
import { GET as downloadReportPdfGet } from "../app/api/reports/[id]/pdf/route";
import { POST as revokeReportPost } from "../app/api/reports/[id]/revoke/route";
import { GET as listVerificationsGet } from "../app/api/reports/[id]/verifications/route";
import { GET as publicKeyGet } from "../app/api/reports/public-key/route";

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
      id: `auth_sess_${userId}`,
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

interface MockStoredReport {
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

function createInMemoryReportsDb() {
  const sessions = new Map<
    string,
    {
      id: string;
      userId: string;
      sessionCode: string;
      engineType: "BROWSER" | "PYTHON" | null;
      status: "ACTIVE" | "COMPLETED";
      startedAt: Date;
      endedAt: Date | null;
      durationSeconds: number;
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
        timestampMs: number;
        createdAt: Date;
        severity: string;
        earValue: number;
        perclosPct: number;
        poseZone: string;
        reasons: string[];
        eventId: string | null;
      }>;
    }
  >();

  const reports = new Map<string, MockStoredReport>();
  const verifications: Array<{
    id: string;
    reportId: string | null;
    ipHash: string;
    result: VerificationStatus;
    createdAt: Date;
  }> = [];

  sessions.set("ses_completed_1", {
    id: "ses_completed_1",
    userId: "user_alice",
    sessionCode: "DRV-ALICE-001",
    engineType: "BROWSER",
    status: "COMPLETED",
    startedAt: new Date("2026-12-10T09:00:00.000Z"),
    endedAt: new Date("2026-12-10T09:10:00.000Z"),
    durationSeconds: 600,
    averagePerclosPct: 8.2,
    maxPerclosPct: 26.5,
    totalBlinks: 95,
    averageBlinkRate: 9.5,
    normalFramesCount: 6500,
    warningAlertsCount: 1,
    criticalAlertsCount: 1,
    mirrorSuppressions: 3,
    attentionSeconds: 20.5,
    warningSeconds: 12.0,
    criticalSeconds: 4.5,
    degradedSeconds: 3.0,
    yawnCount: 2,
    offRoadSeconds: 18.0,
    avgQualityScore: 0.93,
    driverName: "Alice Secret Driver",
    alerts: [
      {
        id: "alrt_1",
        timestampMs: 1733821320000,
        createdAt: new Date("2026-12-10T09:02:00.000Z"),
        severity: "WARNING",
        earValue: 0.19,
        perclosPct: 17.5,
        poseZone: "CENTER",
        reasons: ["PERCLOS_ELEVATED"],
        eventId: "evt_alice_1",
      },
      {
        id: "alrt_2",
        timestampMs: 1733821500000,
        createdAt: new Date("2026-12-10T09:05:00.000Z"),
        severity: "CRITICAL",
        earValue: 0.13,
        perclosPct: 26.5,
        poseZone: "DASHBOARD",
        reasons: ["SUSTAINED_EYE_CLOSURE", "NODDING_MICROSLEEP"],
        eventId: "evt_alice_2",
      },
    ],
  });

  sessions.set("ses_active_1", {
    id: "ses_active_1",
    userId: "user_alice",
    sessionCode: "DRV-ALICE-ACTIVE",
    engineType: "BROWSER",
    status: "ACTIVE",
    startedAt: new Date("2026-12-10T10:00:00.000Z"),
    endedAt: null,
    durationSeconds: 0,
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
    driverName: "Alice Secret Driver",
    alerts: [],
  });

  const db: ReportsDbClient = {
    // Single-threaded test: no lock is needed (the race is covered by report-seal-race.test.ts).
    async withSessionLock(_sessionId, fn) {
      return fn(db);
    },
    async findSessionForReportCreate(sessionId) {
      const s = sessions.get(sessionId);
      if (!s) return null;
      const report = Array.from(reports.values()).find((r) => r.sessionId === sessionId) ?? null;
      return { ...s, report };
    },
    async findSensitivityLevel() {
      return "STANDARD";
    },
    async createSessionReport(data) {
      const existing = Array.from(reports.values()).find((r) => r.sessionId === data.sessionId);
      if (existing) {
        const err = new Error("Unique constraint") as Error & { code?: string };
        err.code = "P2002";
        throw err;
      }
      const created: MockStoredReport = {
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
        createdAt: new Date("2026-12-10T09:11:00.000Z"),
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
      const r = reports.get(reportId);
      if (!r) throw new Error("Missing report");
      r.revokedAt = revokedAt;
      return r;
    },
    async listVerificationsForReport(reportId, limit) {
      return verifications
        .filter((v) => v.reportId === reportId)
        .sort((a, b) => b.createdAt.getTime() - a.createdAt.getTime())
        .slice(0, limit)
        .map((v) => ({ id: v.id, createdAt: v.createdAt, result: v.result }));
    },
    async findReportForPdf(reportId) {
      const r = reports.get(reportId);
      if (!r) return null;
      const s = sessions.get(r.sessionId);
      if (!s) return null;
      return {
        report: r,
        driverName: s.driverName,
        alerts: [...s.alerts],
      };
    },
    async countRecentVerificationsByIp(ipHash, since) {
      return verifications.filter(
        (v) => v.ipHash === ipHash && v.createdAt.getTime() >= since.getTime()
      ).length;
    },
    async findReportForPublicVerify(verifyToken) {
      const r = Array.from(reports.values()).find((item) => item.verifyToken === verifyToken);
      if (!r) return null;
      const s = sessions.get(r.sessionId);
      if (!s) return null;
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

  const alertLogDb: AlertLogDbClient = {
    async findDrivingSession(lookup) {
      const match = Array.from(sessions.values()).find((s) =>
        lookup.sessionCode ? s.sessionCode === lookup.sessionCode : false
      );
      return match ? { id: match.id, userId: match.userId } : null;
    },
    async insertAlertIfUnsealed(userId, payload) {
      const s = sessions.get(payload.sessionId);
      if (!s || s.userId !== userId) {
        return { status: 409, error: "Session not found" };
      }
      const existingReport = Array.from(reports.values()).find(
        (r) => r.sessionId === payload.sessionId
      );
      if (existingReport) {
        return { status: 409, error: "SESSION_SEALED" };
      }
      const newId = `alrt_${s.alerts.length + 1}`;
      s.alerts.push({
        id: newId,
        timestampMs: payload.timestampMs,
        createdAt: new Date(),
        severity: payload.severity,
        earValue: payload.earValue,
        perclosPct: payload.perclosPct,
        poseZone: payload.poseZone,
        reasons: [...payload.reasons],
        eventId: payload.eventId,
      });
      return { status: 200, alertId: newId, deduplicated: false };
    },
  };

  return { db, alertLogDb, sessions, reports, verifications };
}

async function main() {
  console.log("\n=== Phase 4: Verifiable Session Reports API & PDF Tests ===");

  const { privateKey } = crypto.generateKeyPairSync("ed25519");
  const testPrivatePem = String(privateKey.export({ type: "pkcs8", format: "pem" }))
    .trim()
    .replace(/\n/g, "\\n");

  const origKey = process.env.REPORT_SIGNING_PRIVATE_KEY;
  const origKeyId = process.env.REPORT_SIGNING_KEY_ID;
  const origSalt = process.env.REPORT_IP_SALT;
  const origAppUrl = process.env.APP_URL;

  process.env.REPORT_SIGNING_PRIVATE_KEY = testPrivatePem;
  process.env.REPORT_SIGNING_KEY_ID = "dg-ed25519-phase4-test";
  process.env.REPORT_IP_SALT = "phase4-test-ip-salt-value-0123456789abcdef";
  process.env.APP_URL = "https://driveguard.example.test";

  const store = createInMemoryReportsDb();
  __setReportsDbMock(store.db);
  __setAlertLogDbMock(store.alertLogDb);

  try {
    // 1. Unauthenticated -> 401 across all owner routes
    await runTest("1. Unauthenticated requests return 401 on all owner report routes", async () => {
      __setGetServerSessionMock(async () => null);

      const r1 = await createReportPost(
        new NextRequest("http://localhost:3000/api/reports", {
          method: "POST",
          body: JSON.stringify({ sessionId: "ses_completed_1" }),
        })
      );
      assert.equal(r1.status, 401);

      const r2 = await downloadReportPdfGet(
        new NextRequest("http://localhost:3000/api/reports/rep_1/pdf"),
        { params: Promise.resolve({ id: "rep_1" }) }
      );
      assert.equal(r2.status, 401);

      const r3 = await revokeReportPost(
        new NextRequest("http://localhost:3000/api/reports/rep_1/revoke", {
          method: "POST",
        }),
        { params: Promise.resolve({ id: "rep_1" }) }
      );
      assert.equal(r3.status, 401);

      const r4 = await listVerificationsGet(
        new NextRequest("http://localhost:3000/api/reports/rep_1/verifications"),
        { params: Promise.resolve({ id: "rep_1" }) }
      );
      assert.equal(r4.status, 401);
    });

    // 2. Public key endpoint works without auth
    await runTest(
      "2. GET /api/reports/public-key returns { keyId, publicKeyPem } publicly",
      async () => {
        __setGetServerSessionMock(async () => null);
        const res = await publicKeyGet();
        assert.equal(res.status, 200);
        const body = await res.json();
        assert.equal(body.keyId, "dg-ed25519-phase4-test");
        assert.ok(body.publicKeyPem.includes("BEGIN PUBLIC KEY"));
        assert.equal(body.publicKeyPem.includes("PRIVATE KEY"), false);
      }
    );

    // 3. Non-completed session -> 400
    await runTest(
      "3. POST /api/reports rejects non-completed ACTIVE session with 400",
      async () => {
        __setGetServerSessionMock(async () =>
          makeMockSession("user_alice", "Alice Secret Driver", "alice@example.com")
        );
        const res = await createReportPost(
          new NextRequest("http://localhost:3000/api/reports", {
            method: "POST",
            body: JSON.stringify({ sessionId: "ses_active_1" }),
          })
        );
        assert.equal(res.status, 400);
      }
    );

    // 4. Idempotent create
    let createdReportId = "";
    let createdVerifyToken = "";
    await runTest(
      "4. POST /api/reports creates report (201) and returns same report idempotently (200)",
      async () => {
        __setGetServerSessionMock(async () =>
          makeMockSession("user_alice", "Alice Secret Driver", "alice@example.com")
        );
        const res1 = await createReportPost(
          new NextRequest("http://localhost:3000/api/reports", {
            method: "POST",
            body: JSON.stringify({ sessionId: "ses_completed_1" }),
          })
        );
        assert.equal(res1.status, 201);
        const body1 = await res1.json();
        assert.equal(body1.created, true);
        assert.match(body1.report.shortCode, /^[0-9a-f]{4}-[0-9a-f]{4}$/);
        createdReportId = body1.report.id;
        createdVerifyToken = body1.report.verifyToken;

        const res2 = await createReportPost(
          new NextRequest("http://localhost:3000/api/reports", {
            method: "POST",
            body: JSON.stringify({ sessionId: "ses_completed_1" }),
          })
        );
        assert.equal(res2.status, 200);
        const body2 = await res2.json();
        assert.equal(body2.created, false);
        assert.equal(body2.report.id, createdReportId);
        assert.equal(body2.report.verifyToken, createdVerifyToken);
        assert.equal(body2.report.finalHash, body1.report.finalHash);
      }
    );

    // 5. Another user's session / report -> 404 without leaking existence
    await runTest(
      "5. Another user receives 404 on create, PDF, revoke, and verifications",
      async () => {
        __setGetServerSessionMock(async () =>
          makeMockSession("user_bob", "Bob Other", "bob@example.com")
        );

        const rCreate = await createReportPost(
          new NextRequest("http://localhost:3000/api/reports", {
            method: "POST",
            body: JSON.stringify({ sessionId: "ses_completed_1" }),
          })
        );
        assert.equal(rCreate.status, 404);

        const rPdf = await downloadReportPdfGet(
          new NextRequest(`http://localhost:3000/api/reports/${createdReportId}/pdf`),
          { params: Promise.resolve({ id: createdReportId }) }
        );
        assert.equal(rPdf.status, 404);

        const rRevoke = await revokeReportPost(
          new NextRequest(`http://localhost:3000/api/reports/${createdReportId}/revoke`, {
            method: "POST",
          }),
          { params: Promise.resolve({ id: createdReportId }) }
        );
        assert.equal(rRevoke.status, 404);

        const rVer = await listVerificationsGet(
          new NextRequest(`http://localhost:3000/api/reports/${createdReportId}/verifications`),
          { params: Promise.resolve({ id: createdReportId }) }
        );
        assert.equal(rVer.status, 404);
      }
    );

    // 6. Owner downloads PDF
    await runTest(
      "6. GET /api/reports/[id]/pdf streams a valid PDF attachment for owner",
      async () => {
        __setGetServerSessionMock(async () =>
          makeMockSession("user_alice", "Alice Secret Driver", "alice@example.com")
        );
        const res = await downloadReportPdfGet(
          new NextRequest(`http://localhost:3000/api/reports/${createdReportId}/pdf`),
          { params: Promise.resolve({ id: createdReportId }) }
        );
        assert.equal(res.status, 200);
        assert.equal(res.headers.get("Content-Type"), "application/pdf");
        assert.ok((res.headers.get("Content-Disposition") ?? "").includes("attachment; filename="));
        const bytes = new Uint8Array(await res.arrayBuffer());
        assert.ok(bytes.length > 1000, `Expected non-trivial PDF size, got ${bytes.length}`);
        const header = new TextDecoder().decode(bytes.slice(0, 5));
        assert.equal(header, "%PDF-");
      }
    );

    // 7. Public verify succeeds and contains ZERO PII or alert reasons
    await runTest(
      "7. verifyPublicReportToken returns VERIFIED with minimal fields and zero PII",
      async () => {
        const outcome = await verifyPublicReportToken(createdVerifyToken, "203.0.113.10");
        assert.equal(outcome.status, "VERIFIED");
        assert.ok(outcome.record);
        assert.equal(outcome.record!.date, "2026-12-10");
        assert.equal(outcome.record!.durationSeconds, 600);
        assert.equal(outcome.record!.criticalAlertsCount, 1);

        const serialized = JSON.stringify(outcome);
        assert.equal(serialized.includes("user_alice"), false);
        assert.equal(serialized.includes("Alice"), false);
        assert.equal(serialized.includes("alice@example.com"), false);
        assert.equal(serialized.includes("PERCLOS_ELEVATED"), false);
        assert.equal(serialized.includes("SUSTAINED_EYE_CLOSURE"), false);
        assert.equal(serialized.includes("203.0.113.10"), false);

        // Verify stored audit row hashed the IP instead of storing raw IP
        assert.equal(store.verifications.length, 1);
        assert.equal(store.verifications[0].ipHash.includes("203.0.113.10"), false);
        assert.match(store.verifications[0].ipHash, /^[0-9a-f]{64}$/);
      }
    );

    // 8. Tampering with DB alert causes verify to return INVALID with record: null
    await runTest(
      "8. Mutating a stored alert in DB causes verifyPublicReportToken to return INVALID (record: null)",
      async () => {
        const ses = store.sessions.get("ses_completed_1")!;
        const origEar = ses.alerts[0].earValue;
        ses.alerts[0].earValue = 0.25;
        try {
          const outcome = await verifyPublicReportToken(createdVerifyToken, "203.0.113.11");
          assert.equal(outcome.status, "INVALID");
          assert.equal(outcome.record, null);
        } finally {
          ses.alerts[0].earValue = origEar;
        }
      }
    );

    // 8b. Alert logged after sealing returns 409 SESSION_SEALED, inserts nothing, chain remains VERIFIED
    await runTest(
      "8b. POST /api/alerts/log on a sealed session returns 409 SESSION_SEALED and preserves VERIFIED chain",
      async () => {
        __setGetServerSessionMock(async () =>
          makeMockSession("user_alice", "Alice Secret Driver", "alice@example.com")
        );
        const ses = store.sessions.get("ses_completed_1")!;
        const countBefore = ses.alerts.length;

        const lateRes = await logAlertPost(
          new NextRequest("http://localhost:3000/api/alerts/log", {
            method: "POST",
            body: JSON.stringify({
              sessionCode: "DRV-ALICE-001",
              eventId: "evt_late_offline_alert",
              severity: "CRITICAL",
              riskScore: 0.91,
              earValue: 0.14,
              perclosPct: 29.0,
              poseZone: "CENTER",
              reasons: ["SUSTAINED_EYE_CLOSURE"],
              timestampMs: 1733821550000,
            }),
          })
        );
        assert.equal(lateRes.status, 409);
        const lateBody = await lateRes.json();
        assert.equal(lateBody.error, "SESSION_SEALED");
        assert.equal(ses.alerts.length, countBefore, "No alert row may be inserted after sealing");

        const stillValid = await verifyPublicReportToken(createdVerifyToken, "203.0.113.15");
        assert.equal(stillValid.status, "VERIFIED");
        assert.ok(stillValid.record);
      }
    );

    // 8c. Browser OfflineEventQueue treats 409 SESSION_SEALED as final (drop, never retry) & unsynced counter works
    await runTest(
      "8c. OfflineEventQueue drops 409 SESSION_SEALED permanently and unsynced session counter detects pending items",
      async () => {
        const memStorage = new Map<string, string>();
        const fakeLocalStorage = {
          getItem: (k: string) => memStorage.get(k) ?? null,
          setItem: (k: string, v: string) => {
            memStorage.set(k, v);
          },
          removeItem: (k: string) => {
            memStorage.delete(k);
          },
          clear: () => memStorage.clear(),
          key: (i: number) => Array.from(memStorage.keys())[i] ?? null,
          get length() {
            return memStorage.size;
          },
        };

        const origLocalStorage = (globalThis as Record<string, unknown>).localStorage;
        const origFetch = globalThis.fetch;
        let fetchCalls = 0;

        (globalThis as Record<string, unknown>).localStorage = fakeLocalStorage;
        globalThis.fetch = (async () => {
          fetchCalls++;
          return new Response(JSON.stringify({ error: "SESSION_SEALED" }), {
            status: 409,
            headers: { "Content-Type": "application/json" },
          });
        }) as typeof fetch;

        try {
          // Seed localStorage directly to test read-only dashboard counter
          fakeLocalStorage.setItem(
            OFFLINE_ALERTS_STORAGE_KEY,
            JSON.stringify([
              {
                eventId: "evt_pending_for_alice",
                sessionCode: "DRV-ALICE-001",
                severity: "WARNING",
                riskScore: 0.6,
                earValue: 0.19,
                perclosPct: 16.0,
                poseZone: "CENTER",
                reasons: ["PERCLOS_ELEVATED"],
                cascadeDecision: "GEOMETRIC_AUTHORITATIVE",
                timestampMs: 1733821560000,
                attempts: 0,
              },
              {
                eventId: "evt_other_session",
                sessionCode: "DRV-OTHER-999",
                severity: "WARNING",
                riskScore: 0.6,
                earValue: 0.19,
                perclosPct: 16.0,
                poseZone: "CENTER",
                reasons: ["PERCLOS_ELEVATED"],
                cascadeDecision: "GEOMETRIC_AUTHORITATIVE",
                timestampMs: 1733821560000,
                attempts: 0,
              },
            ])
          );

          const counts = getUnsyncedOfflineSessionCounts({ sessionCode: "DRV-ALICE-001" });
          assert.equal(counts.alerts, 1);
          assert.equal(counts.total, 1);

          // Now flush through OfflineEventQueue and confirm 409 SESSION_SEALED drops items without retry
          const queue = new OfflineEventQueue({ autoFlushIntervalMs: 0 });
          try {
            await queue.flush();
            assert.equal(queue.pendingCount, 0, "409 SESSION_SEALED must drop alerts permanently");
            assert.equal(queue.consecutiveFailures, 0);
            assert.equal(
              fetchCalls,
              2,
              "Each queued alert should be attempted exactly once and dropped"
            );

            const countsAfter = getUnsyncedOfflineSessionCounts({ sessionCode: "DRV-ALICE-001" });
            assert.equal(countsAfter.total, 0);
          } finally {
            queue.dispose();
          }
        } finally {
          if (origLocalStorage === undefined) {
            delete (globalThis as Record<string, unknown>).localStorage;
          } else {
            (globalThis as Record<string, unknown>).localStorage = origLocalStorage;
          }
          globalThis.fetch = origFetch;
        }
      }
    );

    // 8d. Expired report returns EXPIRED with record: null (reveals no data)
    await runTest("8d. Expired report returns EXPIRED with record: null", async () => {
      const rep = store.reports.get(createdReportId)!;
      const origExpiresAt = rep.expiresAt;
      rep.expiresAt = new Date("2020-01-01T00:00:00.000Z");
      try {
        const outcome = await verifyPublicReportToken(createdVerifyToken, "203.0.113.16");
        assert.equal(outcome.status, "EXPIRED");
        assert.equal(outcome.record, null, "EXPIRED report must not reveal any record metadata");
      } finally {
        rep.expiresAt = origExpiresAt;
      }
    });

    // 9. Revoking report makes verify return REVOKED with record: null, and verification log hides ipHash
    await runTest(
      "9. POST /api/reports/[id]/revoke makes verify return REVOKED (record: null); verifications log omits ipHash",
      async () => {
        __setGetServerSessionMock(async () =>
          makeMockSession("user_alice", "Alice Secret Driver", "alice@example.com")
        );
        const revRes = await revokeReportPost(
          new NextRequest(`http://localhost:3000/api/reports/${createdReportId}/revoke`, {
            method: "POST",
          }),
          { params: Promise.resolve({ id: createdReportId }) }
        );
        assert.equal(revRes.status, 200);
        const revBody = await revRes.json();
        assert.ok(revBody.report.revokedAt);

        const afterRevoke = await verifyPublicReportToken(createdVerifyToken, "203.0.113.12");
        assert.equal(afterRevoke.status, "REVOKED");
        assert.equal(
          afterRevoke.record,
          null,
          "REVOKED report must not reveal any record metadata"
        );

        const logRes = await listVerificationsGet(
          new NextRequest(`http://localhost:3000/api/reports/${createdReportId}/verifications`),
          { params: Promise.resolve({ id: createdReportId }) }
        );
        assert.equal(logRes.status, 200);
        const logBody = await logRes.json();
        assert.equal(logBody.verifications.length, 5);
        for (const item of logBody.verifications) {
          assert.equal("ipHash" in item, false, "ipHash must NEVER be returned to client");
          assert.ok(item.createdAt);
          assert.ok(item.result);
        }
      }
    );

    // 10. Rate limit returns RATE_LIMITED after threshold & spoofed x-forwarded-for cannot reset it
    await runTest(
      "10. Rate limit returns RATE_LIMITED after 10 attempts and spoofed x-forwarded-for cannot bypass it",
      async () => {
        // 10a. Spoofing x-forwarded-for when platform sets x-real-ip cannot reset limit
        const realClientIp = "198.51.100.77";
        for (let i = 0; i < 10; i++) {
          const hdrs = new Headers({
            "x-forwarded-for": `10.0.0.${i + 1}, ${realClientIp}`,
            "x-real-ip": realClientIp,
          });
          const extracted = extractTrustedClientIp(hdrs);
          assert.equal(extracted, realClientIp);
          const res = await verifyPublicReportToken(createdVerifyToken, extracted);
          assert.equal(res.status, "REVOKED");
          assert.equal(res.record, null);
        }
        const spoofed11th = extractTrustedClientIp(
          new Headers({
            "x-forwarded-for": "203.0.113.250",
            "x-real-ip": realClientIp,
          })
        );
        assert.equal(spoofed11th, realClientIp);
        const blockedRealIp = await verifyPublicReportToken(createdVerifyToken, spoofed11th);
        assert.equal(blockedRealIp.status, "RATE_LIMITED");
        assert.equal(blockedRealIp.record, null);

        // 10b. Without x-real-ip, spoofed leftmost x-forwarded-for entries cannot reset limit
        // because extractTrustedClientIp reads the rightmost (proxy-appended) IP.
        const proxyAppendedIp = "198.51.100.88";
        for (let i = 0; i < 10; i++) {
          const hdrs = new Headers({
            "x-forwarded-for": `192.0.2.${i + 1}, ${proxyAppendedIp}`,
          });
          const extracted = extractTrustedClientIp(hdrs);
          assert.equal(extracted, proxyAppendedIp);
          const res = await verifyPublicReportToken(createdVerifyToken, extracted);
          assert.equal(res.status, "REVOKED");
        }
        const spoofedXff11th = extractTrustedClientIp(
          new Headers({
            "x-forwarded-for": `192.0.2.99, 198.51.100.1, ${proxyAppendedIp}`,
          })
        );
        assert.equal(spoofedXff11th, proxyAppendedIp);
        const blockedXff = await verifyPublicReportToken(createdVerifyToken, spoofedXff11th);
        assert.equal(blockedXff.status, "RATE_LIMITED");
        assert.equal(blockedXff.record, null);

        // 10c. x-vercel-forwarded-for takes precedence over spoofed x-forwarded-for
        assert.equal(
          extractTrustedClientIp(
            new Headers({
              "x-vercel-forwarded-for": "198.51.100.200",
              "x-forwarded-for": "1.2.3.4",
              "x-real-ip": "5.6.7.8",
            })
          ),
          "198.51.100.200"
        );
      }
    );

    // 11. Verify page, alert-log service, and dashboard UI privacy & architecture contracts
    await runTest(
      "11. /verify/[token], /api/alerts/log, and dashboard UI enforce privacy, IP trust, and sealed-session guards",
      () => {
        const frontendRoot = path.resolve(__dirname, "..");
        const verifyPageSrc = fs.readFileSync(
          path.join(frontendRoot, "app", "verify", "[token]", "page.tsx"),
          "utf8"
        );
        const reportCardSrc = fs.readFileSync(
          path.join(frontendRoot, "components", "dashboard", "session-report-card.tsx"),
          "utf8"
        );
        const alertLogServiceSrc = fs.readFileSync(
          path.join(frontendRoot, "lib", "sessions", "alert-log-service.ts"),
          "utf8"
        );

        // Verify page must be noindex, dynamic Server Component, no auth redirect, no PII fields,
        // only render record on VERIFIED, and use extractTrustedClientIp
        assert.equal(verifyPageSrc.includes('"use client"'), false);
        assert.ok(verifyPageSrc.includes("index: false"), "Verify page must set robots noindex");
        assert.ok(verifyPageSrc.includes('dynamic = "force-dynamic"'));
        assert.ok(verifyPageSrc.includes("REPORT_DISCLAIMER_TEXT"));
        assert.ok(verifyPageSrc.includes("extractTrustedClientIp"));
        assert.ok(verifyPageSrc.includes('outcome.status === "VERIFIED" && outcome.record'));
        assert.equal(
          verifyPageSrc.includes("getServerSession"),
          false,
          "Verify page must remain public"
        );
        assert.equal(
          verifyPageSrc.includes("driverName"),
          false,
          "Verify page must never display driver name"
        );
        assert.equal(
          verifyPageSrc.includes("email"),
          false,
          "Verify page must never display email"
        );
        assert.equal(
          verifyPageSrc.includes("userId"),
          false,
          "Verify page must never display userId"
        );
        assert.equal(
          verifyPageSrc.includes("ipHash"),
          false,
          "Verify page must never display ipHash"
        );

        // Alert log service must check sessionReport inside the transaction and return SESSION_SEALED
        assert.ok(alertLogServiceSrc.includes("tx.sessionReport.findUnique"));
        assert.ok(alertLogServiceSrc.includes('"SESSION_SEALED"'));

        // Report card must stay free of hashing/signing logic, warn on unsynced offline items,
        // and include confirmation dialog + disclaimer
        assert.equal(reportCardSrc.includes("node:crypto"), false);
        assert.equal(reportCardSrc.includes("createHash"), false);
        assert.equal(reportCardSrc.includes("signHash"), false);
        assert.ok(reportCardSrc.includes("getUnsyncedOfflineSessionCounts"));
        assert.ok(
          reportCardSrc.includes("AlertDialog"),
          "Revoke/unsynced confirm must use confirmation dialog"
        );
        assert.ok(
          reportCardSrc.includes(
            "Supporting record generated by an academic prototype. Not certified forensic evidence."
          ),
          "Report card must include prototype disclaimer"
        );
      }
    );
  } finally {
    __setGetServerSessionMock(null);
    __setReportsDbMock(null);
    __setAlertLogDbMock(null);
    if (origKey !== undefined) process.env.REPORT_SIGNING_PRIVATE_KEY = origKey;
    else delete process.env.REPORT_SIGNING_PRIVATE_KEY;
    if (origKeyId !== undefined) process.env.REPORT_SIGNING_KEY_ID = origKeyId;
    else delete process.env.REPORT_SIGNING_KEY_ID;
    if (origSalt !== undefined) process.env.REPORT_IP_SALT = origSalt;
    else delete process.env.REPORT_IP_SALT;
    if (origAppUrl !== undefined) process.env.APP_URL = origAppUrl;
    else delete process.env.APP_URL;
  }

  console.log(`\nPhase 4 Verification Result: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) {
    process.exit(1);
  }
}

main();
