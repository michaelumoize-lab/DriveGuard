/**
 * DriveGuard — the browser offline queue keeps data through outages.
 *
 * Before: an item was discarded after 10 failed attempts (a few minutes of 5xx), 408 and 429 were
 * treated as final, only the newest 200 alerts and 50 starts/ends were saved, and a full browser
 * storage failed silently.
 *
 * 1. Repeated 503s never discard an item; its attempts and first failure time are saved.
 * 2. 408 and 429 are retried; other 4xx (e.g. 400) are still final.
 * 3. An item failing for longer than `maxRetryAgeMs` is given up, counted, and the queue moves on.
 * 4. All queued alerts are saved (more than the old 200 cap).
 * 5. A storage write that fails is reported; items stay queued and are saved once storage works.
 */

import assert from "node:assert/strict";
import {
  DEFAULT_MAX_RETRY_AGE_MS,
  OFFLINE_ALERTS_STORAGE_KEY,
  OfflineEventQueue,
  isRetryableHttpStatus,
  type BufferedAlertEvent,
} from "../lib/ai/offline-event-queue";

let passed = 0;
let failed = 0;

async function runTest(name: string, fn: () => Promise<void> | void) {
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

const memStorage = new Map<string, string>();
let storageRefuses = false;
const fakeLocalStorage = {
  getItem: (k: string) => memStorage.get(k) ?? null,
  setItem: (k: string, v: string) => {
    if (storageRefuses) {
      throw Object.assign(new Error("The quota has been exceeded."), {
        name: "QuotaExceededError",
      });
    }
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

/** Responds with the given statuses in turn (the last one repeats); counts calls per URL. */
function scriptFetch(statuses: number[]) {
  const calls: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    calls.push(String(input));
    const status = statuses[Math.min(calls.length - 1, statuses.length - 1)];
    return new Response(JSON.stringify(status < 300 ? { success: true } : { error: "x" }), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  }) as typeof fetch;
  return calls;
}

function alert(eventId: string): Omit<BufferedAlertEvent, "attempts"> {
  return {
    eventId,
    sessionCode: "DRV-QUEUE-001",
    severity: "WARNING",
    riskScore: 0.67,
    earValue: 0.19,
    perclosPct: 16,
    poseZone: "CENTER",
    reasons: ["PERCLOS_ELEVATED"],
    cascadeDecision: "GEOMETRIC_AUTHORITATIVE",
    timestampMs: 1766217900000,
  };
}

function storedAlerts(): BufferedAlertEvent[] {
  return JSON.parse(memStorage.get(OFFLINE_ALERTS_STORAGE_KEY) ?? "[]");
}

/** A queue that never retries on its own, so each test drives flushes itself. */
function makeQueue(options: { maxRetryAgeMs?: number } = {}) {
  return new OfflineEventQueue({
    autoFlushIntervalMs: 0,
    baseRetryDelayMs: 3_600_000,
    maxRetryDelayMs: 3_600_000,
    ...options,
  });
}

async function main() {
  console.log("\n=== Offline queue retention ===");

  const origLocalStorage = (globalThis as Record<string, unknown>).localStorage;
  const origFetch = globalThis.fetch;
  (globalThis as Record<string, unknown>).localStorage = fakeLocalStorage;

  try {
    await runTest("0. Retryable statuses are 408, 429 and 5xx", () => {
      for (const s of [408, 429, 500, 502, 503, 504]) assert.equal(isRetryableHttpStatus(s), true);
      for (const s of [400, 403, 404, 409, 422]) assert.equal(isRetryableHttpStatus(s), false);
    });

    await runTest("1. Repeated 503s never discard an item", async () => {
      memStorage.clear();
      const calls = scriptFetch([503]);
      const queue = makeQueue();
      try {
        queue.enqueueAlert(alert("evt_outage"));
        for (let i = 0; i < 29; i++) await queue.flush();
        assert.ok(calls.length >= 25, `expected many attempts, got ${calls.length}`);
        assert.equal(queue.pendingCount, 1, "the alert must survive more than 10 failures");
        assert.equal(queue.abandonedCount, 0);
        const [saved] = storedAlerts();
        assert.equal(saved.eventId, "evt_outage");
        assert.equal(saved.attempts, calls.length);
        assert.equal(typeof saved.firstFailedAtMs, "number");

        scriptFetch([200]);
        await queue.flush();
        assert.equal(queue.pendingCount, 0, "it is sent once the server recovers");
      } finally {
        queue.dispose();
      }
    });

    await runTest("2. 408 and 429 are retried; 400 is still final", async () => {
      for (const status of [408, 429]) {
        memStorage.clear();
        scriptFetch([status]);
        const queue = makeQueue();
        try {
          queue.enqueueAlert(alert(`evt_${status}`));
          await queue.flush();
          assert.equal(queue.pendingCount, 1, `${status} must keep the alert queued`);
        } finally {
          queue.dispose();
        }
      }

      memStorage.clear();
      scriptFetch([400]);
      const queue = makeQueue();
      try {
        queue.enqueueAlert(alert("evt_400"));
        await queue.flush();
        assert.equal(queue.pendingCount, 0, "400 means the server will never accept it");
      } finally {
        queue.dispose();
      }
    });

    await runTest("3. An item failing longer than maxRetryAgeMs is given up", async () => {
      memStorage.clear();
      const tooOld = Date.now() - DEFAULT_MAX_RETRY_AGE_MS - 60_000;
      memStorage.set(
        OFFLINE_ALERTS_STORAGE_KEY,
        JSON.stringify([
          { ...alert("evt_stuck"), attempts: 5000, firstFailedAtMs: tooOld },
          { ...alert("evt_next"), attempts: 0 },
        ])
      );
      const calls = scriptFetch([500, 200]);
      const queue = makeQueue();
      const origError = console.error;
      const logged: string[] = [];
      console.error = (msg: unknown) => logged.push(String(msg));
      try {
        await queue.flush();
        assert.equal(queue.abandonedCount, 1);
        assert.ok(logged.some((m) => m.includes("Giving up on alert evt_stuck")));
        assert.deepEqual(
          storedAlerts().map((a) => a.eventId),
          ["evt_next"]
        );

        await queue.flush();
        assert.equal(queue.pendingCount, 0, "the next alert is sent");
        assert.equal(calls.length, 2);
      } finally {
        console.error = origError;
        queue.dispose();
      }
    });

    await runTest("4. All queued alerts are saved, not just the newest 200", async () => {
      memStorage.clear();
      globalThis.fetch = (async () => {
        throw new TypeError("Failed to fetch");
      }) as typeof fetch;
      const queue = makeQueue();
      try {
        for (let i = 0; i < 500; i++) queue.enqueueAlert(alert(`evt_bulk_${i}`));
        await queue.flush();
        assert.equal(queue.pendingCount, 500);
        const saved = storedAlerts();
        assert.equal(saved.length, 500);
        assert.equal(saved[0].eventId, "evt_bulk_0", "the oldest alert is kept");
      } finally {
        queue.dispose();
      }
    });

    await runTest("5. A refused storage write is reported and recovered", async () => {
      memStorage.clear();
      globalThis.fetch = (async () => {
        throw new TypeError("Failed to fetch");
      }) as typeof fetch;
      const queue = makeQueue();
      const origError = console.error;
      const logged: string[] = [];
      console.error = (msg: unknown) => logged.push(String(msg));
      try {
        storageRefuses = true;
        queue.enqueueAlert(alert("evt_full_1"));
        queue.enqueueAlert(alert("evt_full_2"));
        assert.equal(queue.isStorageFull, true);
        assert.equal(queue.pendingCount, 2, "items stay queued in memory");
        assert.equal(
          logged.filter((m) => m.includes("Browser storage refused")).length,
          1,
          "reported once, not on every write"
        );

        storageRefuses = false;
        queue.enqueueAlert(alert("evt_full_3"));
        assert.equal(queue.isStorageFull, false);
        assert.equal(storedAlerts().length, 3, "everything is saved once storage works again");
      } finally {
        storageRefuses = false;
        console.error = origError;
        queue.dispose();
      }
    });
  } finally {
    globalThis.fetch = origFetch;
    (globalThis as Record<string, unknown>).localStorage = origLocalStorage;
  }

  console.log(`\nOffline queue retention: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) process.exit(1);
}

void main();
