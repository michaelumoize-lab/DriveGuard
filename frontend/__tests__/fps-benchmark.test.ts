/**
 * DriveGuard — FPS benchmark scoring tests (G7).
 *
 * The runner needs a camera and a real browser; these tests cover the measurement maths and the
 * verdict / recommendation rules with simulated timings.
 *
 * Run with: npx tsx __tests__/fps-benchmark.test.ts
 */

import assert from "node:assert/strict";

import { type FrameTimingSample } from "../lib/ai/browser-detection-engine";
import {
  type BenchmarkRateResult,
  percentile,
  recommend,
  reportToMarkdown,
  schedulerCeilingFps,
  summarizeRate,
} from "../lib/ai/fps-benchmark";

type TestFn = () => void;
const tests: { name: string; fn: TestFn }[] = [];
const test = (name: string, fn: TestFn) => tests.push({ name, fn });

function samples(
  fps: number,
  seconds: number,
  totalMs: number,
  detectMs = totalMs * 0.8,
  faceShare = 1
): FrameTimingSample[] {
  const n = Math.round(fps * seconds);
  return Array.from({ length: n }, (_, i) => ({
    timestampMs: (i * 1000) / fps,
    detectMs,
    totalMs,
    hasFace: i / n < faceShare,
  }));
}
const smoothUi = (seconds: number, hz = 60) =>
  Array.from({ length: seconds * hz }, () => 1000 / hz);

test("1. percentile and scheduler ceiling", () => {
  assert.equal(percentile([5, 1, 3, 2, 4], 50), 3);
  assert.equal(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95), 10);
  assert.equal(percentile([], 95), 0);
  // 60 Hz screen: rates round down to 60 / n
  assert.equal(schedulerCeilingFps(12, 60), 12);
  assert.equal(schedulerCeilingFps(15, 60), 15);
  assert.equal(schedulerCeilingFps(20, 60), 20);
  assert.equal(schedulerCeilingFps(24, 60), 20);
  assert.equal(schedulerCeilingFps(24, 120), 24);
});

test("2. Light load, keeps up -> OK", () => {
  const r = summarizeRate({
    requestedFps: 15,
    samples: samples(15, 20, 12),
    uiFrameDeltasMs: smoothUi(20),
    measuredMs: 20000,
    refreshHz: 60,
    interrupted: false,
  });
  assert.equal(r.verdict, "OK");
  assert.equal(r.achievedFps, 15);
  assert.equal(r.mainThreadBusyPct, 18); // 15 frames x 12 ms per second
  assert.equal(r.processingCapacityFps, 83.3);
  assert.equal(r.schedulerLimited, false);
});

test("3. 24 FPS requested on a 60 Hz screen achieves 20 -> scheduler-limited, still OK", () => {
  const r = summarizeRate({
    requestedFps: 24,
    samples: samples(20, 20, 12),
    uiFrameDeltasMs: smoothUi(20),
    measuredMs: 20000,
    refreshHz: 60,
    interrupted: false,
  });
  assert.equal(r.schedulerLimited, true);
  assert.equal(r.verdict, "OK");
  assert.ok(r.notes.some((n) => n.includes("frame scheduler")));
});

test("4. Heavy frames that cannot keep up -> OVERLOADED or HEAVY, not OK", () => {
  const ui = [...smoothUi(18), ...Array.from({ length: 200 }, () => 70)];
  const r = summarizeRate({
    requestedFps: 24,
    samples: samples(14, 20, 55),
    uiFrameDeltasMs: ui,
    measuredMs: 20000,
    refreshHz: 60,
    interrupted: false,
  });
  assert.notEqual(r.verdict, "OK");
  assert.equal(r.schedulerLimited, false, "a busy processor is not blamed on the scheduler");
  assert.equal(r.verdict, "OVERLOADED"); // 14 x 55 ms = 77 % busy
  assert.ok(r.notes.some((n) => n.startsWith("Did not keep up")));
});

test("5. Hidden tab or too few frames -> INVALID; missing face noted", () => {
  const hidden = summarizeRate({
    requestedFps: 12,
    samples: samples(12, 20, 10),
    uiFrameDeltasMs: smoothUi(20),
    measuredMs: 20000,
    refreshHz: 60,
    interrupted: true,
  });
  assert.equal(hidden.verdict, "INVALID");
  const few = summarizeRate({
    requestedFps: 12,
    samples: samples(12, 0.5, 10),
    uiFrameDeltasMs: smoothUi(1),
    measuredMs: 20000,
    refreshHz: 60,
    interrupted: false,
  });
  assert.equal(few.verdict, "INVALID");
  const noFace = summarizeRate({
    requestedFps: 12,
    samples: samples(12, 20, 10, 8, 0.5),
    uiFrameDeltasMs: smoothUi(20),
    measuredMs: 20000,
    refreshHz: 60,
    interrupted: false,
  });
  assert.equal(noFace.faceDetectedPct, 50);
  assert.ok(noFace.notes.some((n) => n.includes("Face not detected")));
});

test("6. Recommendation: lowest requested rate reaching the best safe achieved rate", () => {
  const mk = (
    req: number,
    ach: number,
    verdict: BenchmarkRateResult["verdict"]
  ): BenchmarkRateResult => ({
    requestedFps: req,
    measuredSeconds: 20,
    framesProcessed: ach * 20,
    achievedFps: ach,
    detectMsMedian: 10,
    detectMsP95: 12,
    totalMsMedian: 12,
    totalMsP95: 14,
    mainThreadBusyPct: 20,
    processingCapacityFps: 70,
    uiFrameP95Ms: 17,
    uiLongFramePct: 0,
    faceDetectedPct: 100,
    schedulerLimited: req !== ach,
    verdict,
    notes: [],
  });
  // 24 achieves only 20 (scheduler) -> recommend 20, not 24
  assert.equal(
    recommend([mk(12, 12, "OK"), mk(15, 15, "OK"), mk(20, 20, "OK"), mk(24, 20, "OK")]).fps,
    20
  );
  // 20 overloaded -> 15
  assert.equal(
    recommend([
      mk(12, 12, "OK"),
      mk(15, 15, "OK"),
      mk(20, 17, "OVERLOADED"),
      mk(24, 16, "OVERLOADED"),
    ]).fps,
    15
  );
  // nothing safe -> keep default
  const none = recommend([mk(12, 9, "HEAVY")]);
  assert.equal(none.fps, null);
  assert.ok(none.text.includes("Keep the current default"));
  const md = reportToMarkdown({
    environment: {
      userAgent: "test",
      logicalCores: 8,
      videoWidth: 640,
      videoHeight: 480,
      estimatedRefreshHz: 60,
      startedAt: "2026-12-09T00:00:00Z",
    },
    secondsPerRate: 20,
    results: [mk(24, 20, "OK")],
    recommendedFps: 24,
    recommendation: "x",
  });
  assert.ok(md.includes("| 24 | 20 * |"));
});

let passed = 0;
let failed = 0;
for (const t of tests) {
  try {
    t.fn();
    passed++;
    console.log(`  [PASS] ${t.name}`);
  } catch (err) {
    failed++;
    console.error(`  [FAIL] ${t.name}: ${(err as Error).message}`);
  }
}
console.log(`FPS Benchmark Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
