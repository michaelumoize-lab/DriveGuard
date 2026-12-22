/**
 * DriveGuard — a session check that fails is an outage, not a sign-out.
 *
 * Before: any error from `auth.api.getSession` (an unreachable database included) came back as
 * `null`, so API routes answered 401 and the dashboard sent the user to the sign-in page. The
 * offline queues read 401 as "sign in again" and stopped syncing.
 *
 * 1. Better Auth errors are classified: 401 is signed out, a 500 or any other error is unavailable,
 *    Next.js `DYNAMIC_SERVER_USAGE` is passed through.
 * 2. During an outage the sync routes answer 5xx (retried by the queues), never 401.
 * 3. Public pages' lenient lookup shows them signed out during an outage.
 * 4. Nobody signed in still gives 401.
 */

import "dotenv/config";
import assert from "node:assert/strict";
import { APIError } from "better-auth/api";
import { NextRequest } from "next/server";
import {
  AuthUnavailableError,
  __setGetServerSessionMock,
  classifySessionLookupError,
  getOptionalServerSession,
  getServerSession,
} from "../lib/get-session";
import { POST as logAlertPost } from "../app/api/alerts/log/route";
import { POST as endSessionPost } from "../app/api/sessions/end/route";
import { POST as startSessionPost } from "../app/api/sessions/start/route";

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

function post(path: string, body: unknown): NextRequest {
  return new NextRequest(`http://localhost:3000${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

const SYNC_ROUTES = [
  ["/api/sessions/start", startSessionPost, { clientSessionId: "cs_outage_1" }],
  ["/api/alerts/log", logAlertPost, { sessionCode: "DRV-OUTAGE", eventId: "evt_outage_1" }],
  ["/api/sessions/end", endSessionPost, { sessionCode: "DRV-OUTAGE", durationSeconds: 60 }],
] as const;

async function main() {
  console.log("\n=== Session check outage vs. signed out ===");

  try {
    await runTest("1. Session lookup errors are classified", () => {
      assert.equal(classifySessionLookupError(new APIError("UNAUTHORIZED")), "SIGNED_OUT");
      assert.equal(
        classifySessionLookupError(new APIError("INTERNAL_SERVER_ERROR")),
        "UNAVAILABLE",
        "Better Auth wraps database errors as 500"
      );
      assert.equal(
        classifySessionLookupError(new Error("Connection terminated unexpectedly")),
        "UNAVAILABLE"
      );
      assert.equal(classifySessionLookupError({ digest: "DYNAMIC_SERVER_USAGE" }), "RETHROW");
    });

    await runTest("2. During an outage the sync routes answer 5xx, never 401", async () => {
      __setGetServerSessionMock(async () => {
        throw new AuthUnavailableError(new Error("Neon unreachable"));
      });
      await assert.rejects(getServerSession(), AuthUnavailableError);

      for (const [path, handler, body] of SYNC_ROUTES) {
        const res = await handler(post(path, body));
        assert.ok(res.status >= 500, `${path} must answer 5xx (got ${res.status})`);
      }
    });

    await runTest("3. Public pages' lenient lookup shows signed out during an outage", async () => {
      __setGetServerSessionMock(async () => {
        throw new AuthUnavailableError(new Error("Neon unreachable"));
      });
      assert.equal(await getOptionalServerSession(), null);

      __setGetServerSessionMock(async () => {
        throw new TypeError("a programming error");
      });
      await assert.rejects(getOptionalServerSession(), TypeError, "only outages are softened");
    });

    await runTest("4. Nobody signed in still gives 401", async () => {
      __setGetServerSessionMock(async () => null);
      for (const [path, handler, body] of SYNC_ROUTES) {
        const res = await handler(post(path, body));
        assert.equal(res.status, 401, `${path} must answer 401 when signed out`);
      }
    });
  } finally {
    __setGetServerSessionMock(null);
  }

  console.log(`\nSession outage: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) process.exit(1);
}

void main();
