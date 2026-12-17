/**
 * DriveGuard — Regression tests for the December 2026 audit fixes:
 *   1. Siren keeps sounding when the driver's face leaves the frame during an alarm
 *   2. Camera loss is detected and sounds its own warning
 *   3. Offline drives stay with the account that recorded them
 *
 * Run with: npx tsx __tests__/audit-fixes.test.ts
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import { NextRequest } from "next/server";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { DriverStatusPill } from "../components/monitor/driver-view";
import { BrowserDetectionEngine } from "../lib/ai/browser-detection-engine";
import {
  getUnsyncedOfflineSessionCounts,
  OFFLINE_STARTS_STORAGE_KEY,
  OfflineEventQueue,
} from "../lib/ai/offline-event-queue";
import { convertBrowserTelemetryToFrameTelemetry } from "../lib/ai/telemetry-adapter";
import { DriveGuardAudioEngine } from "../lib/audio/audio-engine";
import { resolveAlertSoundInput } from "../lib/audio/telemetry-alert";
import type { ServerSessionResult } from "../lib/get-session";
import { normalizeLocalTelemetryPayload } from "../lib/monitor/engine-adapter";
import { resolveMonitorStatus } from "../lib/monitor/monitor-view-model";
import {
  TELEMETRY_LOST_AFTER_MS,
  TELEMETRY_STARTUP_GRACE_MS,
  TelemetryWatchdog,
} from "../lib/monitor/telemetry-watchdog";
import { EXPECTED_USER_HEADER } from "../lib/sessions/expected-user";
import { resolveActiveAlertState, resolveEffectiveDisplayState } from "../types/telemetry";

const tests: { name: string; fn: () => void | Promise<void> }[] = [];
const test = (name: string, fn: () => void | Promise<void>) => tests.push({ name, fn });

interface AudioInternals {
  isCriticalLoopActive: boolean;
  createSource: (tone: string, output: unknown) => object;
  criticalGain: object;
  masterGain: object;
  initialize: () => boolean;
}

/** Real engine logic with the sound output replaced by counters. */
function makeAudio() {
  const engine = new DriveGuardAudioEngine();
  const internals = engine as unknown as AudioInternals;
  const played = { critical: 0, lost: 0 };
  internals.masterGain = {};
  internals.criticalGain = {};
  internals.createSource = (tone) => {
    if (tone === "CRITICAL") played.critical++;
    if (tone === "SYSTEM") played.lost++;
    return { start() {}, stop() {}, disconnect() {} };
  };
  internals.initialize = () => true;
  return { engine, internals, played };
}

test("Siren keeps sounding when the face disappears with eyes closed (real engine replay)", () => {
  const fixtures = JSON.parse(
    fs.readFileSync(path.resolve(__dirname, "../../scripts/validation/parity_fixtures.json"), "utf8")
  );
  const detector = new BrowserDetectionEngine({
    profile: fixtures.calibrated_profile,
    sensitivityLevel: "STANDARD",
  });
  const { engine: audio, internals } = makeAudio();
  let criticalFrames = 0;

  for (const frame of fixtures.sequences.face_lost_while_closed.frames) {
    const { telemetry, transition } = detector.evaluateFrameLandmarks(
      frame.landmarks,
      frame.timestamp_ms,
      fixtures.frame_width,
      fixtures.frame_height,
      frame.facial_matrix_flat
    );
    const converted = convertBrowserTelemetryToFrameTelemetry(telemetry);
    // Same order as the live monitor: transition callback first, then the telemetry effect.
    if (transition && (transition.newState === "CRITICAL" || transition.newState === "WARNING")) {
      audio.setRiskState(transition.newState, transition.eventId, converted.timestamp_ms);
    }
    const { state, context } = resolveAlertSoundInput(converted);
    audio.setRiskState(state, undefined, converted.timestamp_ms, context);

    if (telemetry.alertState === "CRITICAL_WARNING") {
      criticalFrames++;
      assert.equal(telemetry.hasFace, false);
      assert.equal(internals.isCriticalLoopActive, true, `siren off at ${frame.timestamp_ms}ms`);
      assert.equal(resolveEffectiveDisplayState(converted, { isConnected: true }), "CRITICAL");
      assert.equal(converted.risk_score, 1);
    }
  }
  assert.ok(criticalFrames > 1, "replay must hold CRITICAL over several frames");
  audio.resetSilent();
  detector.dispose();
});

test("Python telemetry keeps a live alarm without a face, and plain face loss stays quiet", () => {
  const raw = {
    session_id: "s",
    frame_id: 1,
    state: "MONITORING_UNAVAILABLE",
    operational_state: "DEGRADED",
    face_detected: false,
  };
  const resolve = (extra: object) =>
    resolveActiveAlertState(normalizeLocalTelemetryPayload({ ...raw, ...extra }));
  assert.equal(resolve({ drowsiness_state: "CRITICAL_WARNING" }), "CRITICAL");
  assert.equal(resolve({ drowsiness_state: "DROWSINESS_WARNING" }), "WARNING");
  assert.equal(resolve({ drowsiness_state: "NORMAL" }), "MONITORING_UNAVAILABLE");
  assert.equal(resolve({ drowsiness_state: "INSUFFICIENT_DATA" }), "MONITORING_UNAVAILABLE");
  assert.equal(
    resolve({ drowsiness_state: "CRITICAL_WARNING", operational_state: "CALIBRATING" }),
    "MONITORING_UNAVAILABLE"
  );
});

test("Watchdog reports lost when /status only repeats the last frame", () => {
  const dog = new TelemetryWatchdog();
  assert.equal(dog.isLost(1e9), false, "never lost before start");
  dog.arm(0);
  assert.equal(dog.isLost(TELEMETRY_STARTUP_GRACE_MS), false);
  assert.equal(dog.isLost(TELEMETRY_STARTUP_GRACE_MS + 1), true, "no first frame");

  assert.equal(dog.noteFrame({ session_id: "a", frame_id: 1 }, 1000), true);
  assert.equal(dog.noteFrame({ session_id: "a", frame_id: 1 }, 3000), false, "repeat is not new");
  assert.equal(dog.isLost(1000 + TELEMETRY_LOST_AFTER_MS + 1), true);
  assert.equal(dog.noteFrame({ session_id: "a", frame_id: 2 }, 9000), true);
  assert.equal(dog.isLost(9001), false, "recovers on a new frame");
  dog.disarm();
  assert.equal(dog.isLost(1e9), false);
});

test("Camera-lost tone starts once, stops, and never replaces the critical siren", () => {
  const { engine, internals, played } = makeAudio();
  engine.setMonitoringLost(true);
  engine.setMonitoringLost(true);
  assert.equal(played.lost, 1);
  engine.setMonitoringLost(false);
  assert.equal(engine.isMonitoringLost, false);

  engine.setRiskState("CRITICAL");
  engine.setMonitoringLost(true);
  assert.equal(played.lost, 1, "silent while the siren sounds");
  assert.equal(internals.isCriticalLoopActive, true);
  engine.resetSilent();
  assert.equal(engine.isMonitoringLost, false, "stop clears the lost tone");
});

test("Driver view never says 'Normal' when the driver is not being assessed", () => {
  const render = (operational_state: string, state: string) =>
    renderToStaticMarkup(
      createElement(DriverStatusPill, {
        status: resolveMonitorStatus(
          "live",
          normalizeLocalTelemetryPayload({
          session_id: "s",
          frame_id: 1,
          state,
          drowsiness_state: state === "NORMAL" ? "NORMAL" : "INSUFFICIENT_DATA",
          operational_state,
          })
        ),
      })
    );
  assert.match(render("MONITORING_ACTIVE", "NORMAL"), /Normal/);
  for (const op of ["DEGRADED", "CALIBRATION_REQUIRED", "CALIBRATING", "ERROR"]) {
    assert.doesNotMatch(render(op, "MONITORING_UNAVAILABLE"), /Normal/, op);
  }
});

const settle = () => new Promise((resolve) => setTimeout(resolve, 20));
const jsonResponse = (status: number, body: object = {}) =>
  new Response(JSON.stringify(body), { status });

async function withBrowser(
  run: (ctx: { store: Map<string, string>; setFetch: (f: typeof fetch) => void }) => Promise<void>
) {
  const store = new Map<string, string>();
  const originalFetch = globalThis.fetch;
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
      removeItem: (k: string) => void store.delete(k),
      key: (i: number) => [...store.keys()][i] ?? null,
      get length() {
        return store.size;
      },
    },
  });
  try {
    await run({ store, setFetch: (f) => void (globalThis.fetch = f) });
  } finally {
    globalThis.fetch = originalFetch;
    Reflect.deleteProperty(globalThis, "localStorage");
  }
}

const startOf = (id: string) => ({
  clientSessionId: `client-${id}`,
  sessionCode: `DRV-${id}`,
  engineType: "BROWSER" as const,
  startedAt: "2026-12-12T10:00:00.000Z",
});

test("User B never uploads user A's offline drive; A still can later", async () => {
  await withBrowser(async ({ store, setFetch }) => {
    setFetch(async () => {
      throw new TypeError("offline");
    });
    const queueA = new OfflineEventQueue({ ownerId: "user-a" });
    queueA.enqueueSessionStart(startOf("A"));
    await settle();
    queueA.dispose();
    assert.equal(getUnsyncedOfflineSessionCounts({ sessionCode: "DRV-A" }).starts, 1);

    const sent: { owner: string | null; body: string }[] = [];
    setFetch(async (_url, init) => {
      sent.push({
        owner: new Headers(init?.headers).get(EXPECTED_USER_HEADER),
        body: String(init?.body),
      });
      return jsonResponse(200);
    });
    const queueB = new OfflineEventQueue({ ownerId: "user-b" });
    await queueB.flush();
    assert.equal(sent.length, 0);
    queueB.enqueueSessionStart(startOf("B"));
    await settle();
    queueB.dispose();
    assert.deepEqual(sent.map((s) => s.owner), ["user-b"]);
    assert.ok(store.get(`${OFFLINE_STARTS_STORAGE_KEY}:user-a`)?.includes("DRV-A"));

    const queueA2 = new OfflineEventQueue({ ownerId: "user-a" });
    await queueA2.flush();
    queueA2.dispose();
    assert.equal(sent.length, 2);
    assert.equal(sent[1].owner, "user-a");
    assert.ok(sent[1].body.includes("DRV-A"));
  });
});

test("Items stored without an owner are not uploaded under whoever signs in next", async () => {
  await withBrowser(async ({ store, setFetch }) => {
    store.set(OFFLINE_STARTS_STORAGE_KEY, JSON.stringify([{ ...startOf("OLD"), attempts: 0 }]));
    let calls = 0;
    setFetch(async () => {
      calls++;
      return jsonResponse(200);
    });
    const queue = new OfflineEventQueue({ ownerId: "user-b" });
    await queue.flush();
    queue.dispose();
    assert.equal(calls, 0);
    assert.ok(store.has(OFFLINE_STARTS_STORAGE_KEY), "kept, not deleted");
  });
});

test("An account switch in another tab is refused by the server and the item is kept", async () => {
  // Unreachable database: these requests must be refused before any query is made.
  process.env.DATABASE_URL = "postgresql://test:test@127.0.0.1:1/test";
  process.env.BETTER_AUTH_SECRET = "audit-fixes-test-secret-0123456789abcdef";
  const { __setGetServerSessionMock } = await import("../lib/get-session");
  const { POST: startRoute } = await import("../app/api/sessions/start/route");
  const { POST: endRoute } = await import("../app/api/sessions/end/route");
  const { POST: alertRoute } = await import("../app/api/alerts/log/route");

  __setGetServerSessionMock(
    async () => ({ user: { id: "user-b" }, session: {} }) as unknown as ServerSessionResult
  );
  try {
    for (const route of [startRoute, endRoute, alertRoute]) {
      const res = await route(
        new NextRequest("http://localhost:3000/api/test", {
          method: "POST",
          headers: { "Content-Type": "application/json", [EXPECTED_USER_HEADER]: "user-a" },
          body: "{}",
        })
      );
      assert.equal(res.status, 401);
      assert.equal((await res.json()).error, "ACCOUNT_MISMATCH");
    }
  } finally {
    __setGetServerSessionMock(null);
  }

  await withBrowser(async ({ setFetch }) => {
    setFetch(async () => jsonResponse(401, { error: "ACCOUNT_MISMATCH" }));
    const queue = new OfflineEventQueue({ ownerId: "user-a" });
    queue.enqueueSessionStart(startOf("A"));
    await settle();
    assert.equal(queue.pendingCount, 1);
    queue.dispose();
  });
});

(async () => {
  let failed = 0;
  for (const { name, fn } of tests) {
    try {
      await fn();
      console.log(`  ✓ ${name}`);
    } catch (err) {
      failed++;
      console.error(`  ✗ ${name}`, err);
    }
  }
  console.log(`\naudit-fixes: ${tests.length - failed}/${tests.length} passed`);
  process.exit(failed ? 1 : 0);
})();
