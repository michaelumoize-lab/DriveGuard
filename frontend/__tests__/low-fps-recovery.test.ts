/**
 * E6: alerts must be able to clear when the camera delivers fewer than ~4 frames per second.
 *
 * Mirrors backend/tests/test_low_fps_recovery.py. A frame gap above maxRecoveryInterruptionMs
 * (1500 ms) is a camera freeze and restarts recovery; a shorter gap above maxSamplingGapMs
 * (250 ms) is a slow camera: recovery continues but credits at most 250 ms per frame.
 */

import assert from "node:assert/strict";

import { DecisionEngine, DrowsinessState, type TemporalMetrics } from "../lib/ai";

const RECOVERY_CRITICAL_MS = 2000;
const RECOVERY_START_MS = 1000;

function metrics(timestampMs: number, overrides: Partial<TemporalMetrics> = {}): TemporalMetrics {
  return {
    timestampMs,
    hasFace: true,
    faceLostDurationMs: 0,
    activeClosureDurationMs: 0,
    activeOffRoadDwellMs: 0,
    isMirrorCheckContext: false,
    isDashboardCheckContext: false,
    isNoddingMicrosleep: false,
    blinkCount60s: 0,
    blinkCount30s: 0,
    meanBlinkDurationMs60s: 0,
    prolongedBlinkCount60s: 0,
    severeBlinkCount60s: 0,
    meanRcr60s: 1.0,
    yawnCount60s: 0,
    yawnCount30s: 0,
    activeYawnDurationMs: 0,
    perclosPct: 0,
    perclosCoveragePct: 100,
    perclosIsReliable: true,
    effectivePerclosPct: 0,
    isEyeClosed: false,
    completedBlink: null,
    downwardDwellMs: 0,
    ...overrides,
  } as unknown as TemporalMetrics;
}

function triggerCritical(engine: DecisionEngine): void {
  engine.evaluate(metrics(100, { activeClosureDurationMs: 1600, isEyeClosed: true }));
  assert.equal(engine.currentState, DrowsinessState.CRITICAL_WARNING);
}

/** Returns [ms to NORMAL, ms to alert cleared] from RECOVERY_START_MS, or null if never (30 s). */
function recoverAt(
  frameIntervalMs: number,
  options: ConstructorParameters<typeof DecisionEngine>[0] = {}
): [number | null, number | null] {
  const engine = new DecisionEngine({ recoveryCriticalMs: RECOVERY_CRITICAL_MS, ...options });
  triggerCritical(engine);
  let normalAt: number | null = null;
  let clearedAt: number | null = null;
  for (let ts = RECOVERY_START_MS; ts <= RECOVERY_START_MS + 30_000; ts += frameIntervalMs) {
    const res = engine.evaluate(metrics(ts));
    if (normalAt === null && res.state === DrowsinessState.NORMAL)
      normalAt = ts - RECOVERY_START_MS;
    if (clearedAt === null && !res.alertActive) clearedAt = ts - RECOVERY_START_MS;
    if (normalAt !== null && clearedAt !== null) break;
  }
  return [normalAt, clearedAt];
}

let passed = 0;
let failed = 0;
function test(name: string, fn: () => void): void {
  try {
    fn();
    passed++;
    console.log(`  ✓ ${name}`);
  } catch (err) {
    failed++;
    console.error(`  ✗ ${name}\n    ${(err as Error).message}`);
  }
}

console.log("E6 low-FPS recovery");

test("old rule (freeze limit 250 ms) never clears at 3 FPS", () => {
  const [normalAt, clearedAt] = recoverAt(1000 / 3, { maxRecoveryInterruptionMs: 250 });
  assert.equal(normalAt, null);
  assert.equal(clearedAt, null);
});

test("alert clears at 3 FPS and 2 FPS", () => {
  for (const fps of [3, 2]) {
    const [normalAt, clearedAt] = recoverAt(1000 / fps);
    assert.notEqual(normalAt, null, `state never returned to NORMAL at ${fps} FPS`);
    assert.notEqual(clearedAt, null, `alert never cleared at ${fps} FPS`);
  }
});

test("low-FPS recovery is never faster than full rate (and matches Python timings)", () => {
  const [fullNormal, fullCleared] = recoverAt(1000 / 30);
  assert.ok(fullNormal !== null && fullCleared !== null);
  assert.ok(fullNormal >= RECOVERY_CRITICAL_MS - 1e-6);
  // Same values backend/tests/test_low_fps_recovery.py produces.
  const expected: Record<number, number> = { 10: 2000, 5: 2000, 3: 2666.667, 2: 4000, 1: 8000 };
  for (const fps of [10, 5, 3, 2, 1]) {
    const [normalAt, clearedAt] = recoverAt(1000 / fps);
    assert.ok(normalAt !== null && clearedAt !== null, `no recovery at ${fps} FPS`);
    assert.ok(normalAt >= fullNormal - 1e-6, `${fps} FPS recovered faster than 30 FPS`);
    assert.ok(clearedAt >= fullCleared - 1e-6, `${fps} FPS cleared the alert faster than 30 FPS`);
    assert.ok(
      Math.abs(normalAt - expected[fps]) < 0.01,
      `${fps} FPS: ${normalAt} != ${expected[fps]}`
    );
  }
});

test("a slow frame credits only the 250 ms sampling gap", () => {
  const engine = new DecisionEngine({ recoveryCriticalMs: RECOVERY_CRITICAL_MS });
  triggerCritical(engine);
  engine.evaluate(metrics(1000));
  engine.evaluate(metrics(1600)); // 600 ms gap: kept, 350 ms not credited
  // Recovery effectively started at 1350 ms; with 50 ms frames afterwards NORMAL needs ts >= 3350 ms.
  for (let ts = 1650; ts < 3350; ts += 50) {
    assert.equal(
      engine.evaluate(metrics(ts)).state,
      DrowsinessState.CRITICAL_WARNING,
      `early at ${ts}`
    );
  }
  assert.equal(engine.evaluate(metrics(3350)).state, DrowsinessState.NORMAL);
});

test("a camera freeze (> 1500 ms) still restarts recovery", () => {
  const engine = new DecisionEngine({ recoveryCriticalMs: RECOVERY_CRITICAL_MS });
  triggerCritical(engine);
  engine.evaluate(metrics(1000));
  engine.evaluate(metrics(1900));
  // 2000 ms freeze, then frames every 100 ms: needs a fresh 2000 ms from 3900 ms.
  for (let ts = 3900; ts < 5900; ts += 100) {
    assert.equal(engine.evaluate(metrics(ts)).state, DrowsinessState.CRITICAL_WARNING);
  }
  assert.equal(engine.evaluate(metrics(5900)).state, DrowsinessState.NORMAL);
});

test("freeze limit is never below the sampling gap", () => {
  const engine = new DecisionEngine({ maxSamplingGapMs: 400, maxRecoveryInterruptionMs: 100 });
  assert.equal(engine.maxRecoveryInterruptionMs, 400);
});

// Reliable face and head pose, but blink timing has a sampling gap (eyes flagged unavailable).
const blinkGapConfidence = {
  overallConfidence: 0.9,
  ocularViable: false,
  headPoseViable: true,
  yawnViable: true,
  isReliable: true,
  isOcularAvailable: false,
  isCalibrated: true,
  isCalibrating: false,
} as Parameters<DecisionEngine["evaluate"]>[1];

test("verified-open eyes count as observed during a blink-timing gap", () => {
  const engine = new DecisionEngine({ recoveryCriticalMs: RECOVERY_CRITICAL_MS });
  triggerCritical(engine);
  let ts = 1000;
  for (; ts < 1000 + RECOVERY_CRITICAL_MS; ts += 100) {
    assert.equal(
      engine.evaluate(metrics(ts), blinkGapConfidence).state,
      DrowsinessState.CRITICAL_WARNING
    );
  }
  assert.equal(engine.evaluate(metrics(ts), blinkGapConfidence).state, DrowsinessState.NORMAL);
});

test("unmeasurable eyes (isEyeClosed=null) still block de-escalation", () => {
  const engine = new DecisionEngine({ recoveryCriticalMs: RECOVERY_CRITICAL_MS });
  triggerCritical(engine);
  for (let ts = 1000; ts < 8000; ts += 100) {
    const res = engine.evaluate(
      metrics(ts, { isEyeClosed: null } as Partial<TemporalMetrics>),
      blinkGapConfidence
    );
    assert.equal(res.state, DrowsinessState.CRITICAL_WARNING);
  }
});

console.log(`\nLow-FPS recovery: ${passed}/${passed + failed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
