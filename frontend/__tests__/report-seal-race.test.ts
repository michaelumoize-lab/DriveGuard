/**
 * DriveGuard — report sealing vs. late alert race.
 *
 * Sealing reads a session's alerts, hashes them and stores the report. An alert logged in between
 * would be missing from the chain, and public verification (which rehashes the stored alerts)
 * would then report INVALID for good. Both paths therefore lock the session row:
 * `createOrGetSessionReport` through `ReportsDbClient.withSessionLock`, and the alert insert with
 * `SELECT ... FOR UPDATE` on the same row.
 *
 * The in-memory doubles below share one lock per session, standing in for that row lock. The real
 * SQL is only checked by reading the source (last test); it is not run against Postgres here.
 *
 * 1. An alert sent while a report is being sealed waits, then gets 409 SESSION_SEALED; the report
 *    verifies.
 * 2. A report requested while an alert is being stored waits, then includes that alert; the
 *    report verifies.
 * 3. Both Prisma implementations lock `driving_sessions` FOR UPDATE.
 */

import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {
  __setReportsDbMock,
  createOrGetSessionReport,
  verifyPublicReportToken,
  type ReportsDbClient,
  type VerificationStatus,
} from "../lib/reports";
import {
  __setAlertLogDbMock,
  logDrowsinessAlertForUser,
  type AlertLogDbClient,
} from "../lib/sessions/alert-log-service";

let passed = 0;
let failed = 0;

async function runTest(name: string, fn: () => Promise<void>) {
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

function deferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

/** Lets every pending promise callback and I/O callback run. */
async function settle(): Promise<void> {
  for (let i = 0; i < 20; i++) {
    await new Promise<void>((r) => setImmediate(r));
  }
}

const USER_ID = "user_race";
const SESSION_ID = "ses_race_1";
const SESSION_CODE = "DRV-RACE-001";

interface StoredAlert {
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

interface StoredReport {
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

/**
 * One completed session in memory. `holdNextSessionRead` / `holdNextAlertInsert` pause the next
 * report read or alert insert while it holds the session lock, to open the race window.
 */
function createStore() {
  const session = {
    id: SESSION_ID,
    userId: USER_ID,
    sessionCode: SESSION_CODE,
    engineType: "BROWSER" as const,
    status: "COMPLETED" as const,
    startedAt: new Date("2026-12-20T08:00:00.000Z"),
    endedAt: new Date("2026-12-20T08:30:00.000Z"),
    durationSeconds: 1800,
    averagePerclosPct: 7.5,
    maxPerclosPct: 22,
    totalBlinks: 300,
    averageBlinkRate: 10,
    normalFramesCount: 30000,
    warningAlertsCount: 1,
    criticalAlertsCount: 0,
    mirrorSuppressions: 0,
    attentionSeconds: 10,
    warningSeconds: 5,
    criticalSeconds: 0,
    degradedSeconds: 0,
    yawnCount: 1,
    offRoadSeconds: 4,
    avgQualityScore: 0.9,
  };
  const alerts: StoredAlert[] = [
    {
      id: "alrt_1",
      timestampMs: 1766217900000,
      createdAt: new Date("2026-12-20T08:05:00.000Z"),
      severity: "WARNING",
      earValue: 0.19,
      perclosPct: 16,
      poseZone: "CENTER",
      reasons: ["PERCLOS_ELEVATED"],
      eventId: "evt_race_1",
    },
  ];
  const reports: StoredReport[] = [];
  const verifications: Array<{ ipHash: string; createdAt: Date }> = [];

  // Stand-in for the Postgres row lock on driving_sessions(id = SESSION_ID).
  let lockTail: Promise<void> = Promise.resolve();
  async function withLock<T>(fn: () => Promise<T>): Promise<T> {
    const previous = lockTail;
    const released = deferred();
    lockTail = previous.then(() => released.promise);
    await previous;
    try {
      return await fn();
    } finally {
      released.resolve();
    }
  }

  const hooks = {
    sessionReadReached: deferred(),
    holdSessionRead: null as Promise<void> | null,
    alertInsertReached: deferred(),
    holdAlertInsert: null as Promise<void> | null,
  };

  const notUsed = (name: string) => async (): Promise<never> => {
    throw new Error(`${name} is not used by this test`);
  };

  const reportsDb: ReportsDbClient = {
    async withSessionLock(sessionId, fn) {
      assert.equal(sessionId, SESSION_ID);
      return withLock(() => fn(reportsDb));
    },
    async findSessionForReportCreate(sessionId) {
      if (sessionId !== SESSION_ID) return null;
      // Snapshot, as a database read would return.
      const snapshot = {
        ...session,
        alerts: alerts.map((a) => ({ ...a, reasons: [...a.reasons] })),
        report: reports[0] ?? null,
      };
      hooks.sessionReadReached.resolve();
      if (hooks.holdSessionRead) {
        const hold = hooks.holdSessionRead;
        hooks.holdSessionRead = null;
        await hold;
      }
      return snapshot;
    },
    async findSensitivityLevel() {
      return "STANDARD";
    },
    async createSessionReport(data) {
      if (reports.some((r) => r.sessionId === data.sessionId)) {
        throw Object.assign(new Error("Unique constraint"), { code: "P2002" });
      }
      const created: StoredReport = {
        id: `rep_${reports.length + 1}`,
        ...data,
        revokedAt: null,
        expiresAt: null,
        createdAt: new Date(),
      };
      reports.push(created);
      return created;
    },
    async findReportBySessionId(sessionId) {
      return reports.find((r) => r.sessionId === sessionId) ?? null;
    },
    findReportById: notUsed("findReportById"),
    setReportRevokedAt: notUsed("setReportRevokedAt"),
    listVerificationsForReport: notUsed("listVerificationsForReport"),
    findReportForPdf: notUsed("findReportForPdf"),
    async countRecentVerificationsByIp(ipHash, since) {
      return verifications.filter((v) => v.ipHash === ipHash && v.createdAt >= since).length;
    },
    async findReportForPublicVerify(verifyToken) {
      const report = reports.find((r) => r.verifyToken === verifyToken);
      if (!report) return null;
      return { report, alerts: alerts.map((a) => ({ ...a, reasons: [...a.reasons] })) };
    },
    async logVerificationAttempt(data: { ipHash: string; result: VerificationStatus }) {
      verifications.push({ ipHash: data.ipHash, createdAt: new Date() });
    },
  };

  const alertLogDb: AlertLogDbClient = {
    async findDrivingSession(lookup) {
      return lookup.sessionCode === SESSION_CODE ? { id: SESSION_ID, userId: USER_ID } : null;
    },
    async insertAlertIfUnsealed(_userId, payload) {
      return withLock(async () => {
        hooks.alertInsertReached.resolve();
        if (hooks.holdAlertInsert) {
          const hold = hooks.holdAlertInsert;
          hooks.holdAlertInsert = null;
          await hold;
        }
        if (reports.some((r) => r.sessionId === payload.sessionId)) {
          return { status: 409 as const, error: "SESSION_SEALED" };
        }
        const id = `alrt_${alerts.length + 1}`;
        alerts.push({
          id,
          timestampMs: payload.timestampMs,
          createdAt: new Date(),
          severity: payload.severity,
          earValue: payload.earValue,
          perclosPct: payload.perclosPct,
          poseZone: payload.poseZone,
          reasons: [...payload.reasons],
          eventId: payload.eventId,
        });
        if (payload.severity === "CRITICAL") session.criticalAlertsCount++;
        else session.warningAlertsCount++;
        return { status: 200 as const, alertId: id, deduplicated: false };
      });
    },
  };

  return { reportsDb, alertLogDb, alerts, reports, hooks };
}

function lateAlert(eventId: string) {
  return {
    sessionCode: SESSION_CODE,
    eventId,
    severity: "CRITICAL",
    riskScore: 1,
    earValue: 0.12,
    perclosPct: 28,
    poseZone: "DASHBOARD",
    reasons: ["SUSTAINED_EYE_CLOSURE"],
    timestampMs: 1766218800000,
  };
}

async function main() {
  console.log("\n=== Report sealing vs. late alert race ===");

  const { privateKey } = crypto.generateKeyPairSync("ed25519");
  const original = {
    key: process.env.REPORT_SIGNING_PRIVATE_KEY,
    keyId: process.env.REPORT_SIGNING_KEY_ID,
    salt: process.env.REPORT_IP_SALT,
  };
  process.env.REPORT_SIGNING_PRIVATE_KEY = String(
    privateKey.export({ type: "pkcs8", format: "pem" })
  );
  process.env.REPORT_SIGNING_KEY_ID = "dg-ed25519-seal-race-test";
  process.env.REPORT_IP_SALT = "seal-race-test-ip-salt-0123456789abcdef";

  try {
    await runTest(
      "1. Alert sent while a report is being sealed gets SESSION_SEALED and the report verifies",
      async () => {
        const store = createStore();
        __setReportsDbMock(store.reportsDb);
        __setAlertLogDbMock(store.alertLogDb);

        const release = deferred();
        store.hooks.holdSessionRead = release.promise;

        const reportPromise = createOrGetSessionReport(USER_ID, SESSION_ID);
        await store.hooks.sessionReadReached.promise;

        // The report has read one alert and is paused before storing the seal.
        const alertPromise = logDrowsinessAlertForUser(USER_ID, lateAlert("evt_race_late"));
        await settle();
        assert.equal(store.alerts.length, 1, "the alert must wait for the seal to finish");

        release.resolve();
        const [reportOutcome, alertOutcome] = await Promise.all([reportPromise, alertPromise]);

        assert.ok(reportOutcome.ok && reportOutcome.created);
        assert.deepEqual(alertOutcome, { status: 409, error: "SESSION_SEALED" });
        assert.equal(store.alerts.length, 1);

        const verified = await verifyPublicReportToken(
          store.reports[0].verifyToken,
          "198.51.100.7"
        );
        assert.equal(verified.status, "VERIFIED");
      }
    );

    await runTest(
      "2. Report requested while an alert is being stored includes that alert and verifies",
      async () => {
        const store = createStore();
        __setReportsDbMock(store.reportsDb);
        __setAlertLogDbMock(store.alertLogDb);

        const release = deferred();
        store.hooks.holdAlertInsert = release.promise;

        const alertPromise = logDrowsinessAlertForUser(USER_ID, lateAlert("evt_race_first"));
        await store.hooks.alertInsertReached.promise;

        const reportPromise = createOrGetSessionReport(USER_ID, SESSION_ID);
        await settle();
        assert.equal(store.reports.length, 0, "the seal must wait for the alert to be stored");

        release.resolve();
        const [alertOutcome, reportOutcome] = await Promise.all([alertPromise, reportPromise]);

        assert.equal(alertOutcome.status, 200);
        assert.ok(reportOutcome.ok && reportOutcome.created);
        assert.equal(reportOutcome.report.summary.criticalAlertsCount, 1);
        assert.equal(store.alerts.length, 2);

        const verified = await verifyPublicReportToken(
          store.reports[0].verifyToken,
          "198.51.100.8"
        );
        assert.equal(verified.status, "VERIFIED");
      }
    );

    await runTest("3. Both Prisma paths lock the driving_sessions row FOR UPDATE", async () => {
      const root = path.resolve(__dirname, "..");
      const lockRe = /SELECT id FROM public\.driving_sessions WHERE id = \$\{[^}]+\} FOR UPDATE/;
      const serviceSrc = fs.readFileSync(path.join(root, "lib/reports/service.ts"), "utf8");
      const alertSrc = fs.readFileSync(
        path.join(root, "lib/sessions/alert-log-service.ts"),
        "utf8"
      );
      assert.match(serviceSrc, lockRe, "report sealing must lock the session row");
      assert.match(alertSrc, lockRe, "alert insert must lock the session row");
      assert.ok(
        alertSrc.indexOf("FOR UPDATE") < alertSrc.indexOf("tx.sessionReport.findUnique"),
        "alert insert must take the lock before checking for a report"
      );
    });
  } finally {
    __setReportsDbMock(null);
    __setAlertLogDbMock(null);
    for (const [name, value] of [
      ["REPORT_SIGNING_PRIVATE_KEY", original.key],
      ["REPORT_SIGNING_KEY_ID", original.keyId],
      ["REPORT_IP_SALT", original.salt],
    ] as const) {
      if (value !== undefined) process.env[name] = value;
      else delete process.env[name];
    }
  }

  console.log(`\nReport seal race: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) process.exit(1);
}

void main();
