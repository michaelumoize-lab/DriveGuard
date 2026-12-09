/**
 * DriveGuard — Quick-fix regression tests (G6, G8, L9; G9 is covered in backend/tests).
 *
 *   1. G8: one normalised severity scale (NORMAL 0, ATTENTION 0.33, WARNING 0.67, CRITICAL 1.0)
 *   2. G8: formatSeverity reads current and pre-G8 stored values (0.95 / 0.65 / 0.45 / 0.05)
 *   3. G8: the telemetry adapter emits the severity scale as risk_score
 *   4. G8: frontend and backend severity scales match
 *   5. G6: the profile inspector names zones with sample_count = 0 as estimated
 *   6. L9: the MediaPipe CDN fallback is pinned to the installed tasks-vision version
 *
 * Run with: npx tsx __tests__/quick-fixes-g6-g8-g9-l9.test.ts
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import {
  formatSeverity,
  SEVERITY_SCORE,
  severityLevelForScore,
  severityScoreForState,
} from "../lib/ai/severity";
import { convertBrowserTelemetryToFrameTelemetry } from "../lib/ai/telemetry-adapter";
import { DrowsinessState, OperationalState, PoseZone } from "../lib/ai/types";

type TestFn = () => void;
const tests: { name: string; fn: TestFn }[] = [];
function test(name: string, fn: TestFn) {
  tests.push({ name, fn });
}

const ROOT = join(__dirname, "..");
const read = (rel: string) => readFileSync(join(ROOT, rel), "utf8");

test("G8: severity scale maps every state name", () => {
  assert.equal(severityScoreForState("NORMAL"), 0.0);
  assert.equal(severityScoreForState("ATTENTION"), 0.33);
  assert.equal(severityScoreForState("WARNING"), 0.67);
  assert.equal(severityScoreForState("DROWSINESS_WARNING"), 0.67);
  assert.equal(severityScoreForState("CRITICAL"), 1.0);
  assert.equal(severityScoreForState("CRITICAL_WARNING"), 1.0);
  assert.equal(severityScoreForState(null), 0.0);
});

test("G8: formatSeverity reads current and legacy stored scores", () => {
  for (const [score, level] of [
    [SEVERITY_SCORE.CRITICAL, "CRITICAL"],
    [SEVERITY_SCORE.WARNING, "WARNING"],
    [SEVERITY_SCORE.ATTENTION, "ATTENTION"],
    [SEVERITY_SCORE.NORMAL, "NORMAL"],
    [0.95, "CRITICAL"], // pre-G8 browser CRITICAL
    [0.88, "CRITICAL"], // pre-G8 Python local CRITICAL
    [0.65, "WARNING"], // pre-G8 browser WARNING
    [0.58, "WARNING"], // pre-G8 Python local WARNING
    [0.45, "ATTENTION"], // pre-G8 ATTENTION
    [0.05, "NORMAL"], // pre-G8 NORMAL
  ] as const) {
    assert.equal(severityLevelForScore(score), level, `score ${score}`);
  }
  assert.deepEqual(formatSeverity(0.67), { level: "WARNING", label: "Warning", step: "2/3", fraction: 2 / 3 });
  assert.equal(formatSeverity(Number.NaN).level, "NORMAL");
});

test("G8: telemetry adapter emits the severity scale as risk_score", () => {
  const base = {
    frameId: 1,
    timestampMs: 1000,
    hasFace: true,
    operationalState: OperationalState.MONITORING_ACTIVE,
    reasons: [],
    ear: 0.28,
    perclosPct: 0,
    poseZone: PoseZone.CENTER,
    blinkCount: 0,
  };
  const cases: [DrowsinessState, number][] = [
    [DrowsinessState.NORMAL, 0.0],
    [DrowsinessState.ATTENTION, 0.33],
    [DrowsinessState.DROWSINESS_WARNING, 0.67],
    [DrowsinessState.CRITICAL_WARNING, 1.0],
  ];
  for (const [alertState, expected] of cases) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const frame = convertBrowserTelemetryToFrameTelemetry({ ...base, alertState } as any);
    assert.equal(frame.risk_score, expected, alertState);
  }
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const lost = convertBrowserTelemetryToFrameTelemetry({ ...base, hasFace: false, alertState: DrowsinessState.NORMAL } as any);
  assert.equal(lost.risk_score, 0.0);
});

test("G8: frontend and backend severity scales match", () => {
  const py = read("../backend/app/ai/severity.py");
  const value = (name: string) => Number(new RegExp(`${name}: float = ([0-9.]+)`).exec(py)?.[1]);
  assert.equal(value("SEVERITY_SCORE_NORMAL"), SEVERITY_SCORE.NORMAL);
  assert.equal(value("SEVERITY_SCORE_ATTENTION"), SEVERITY_SCORE.ATTENTION);
  assert.equal(value("SEVERITY_SCORE_WARNING"), SEVERITY_SCORE.WARNING);
  assert.equal(value("SEVERITY_SCORE_CRITICAL"), SEVERITY_SCORE.CRITICAL);
  // The browser engine no longer hard-codes 0.95 / 0.65 for queued alerts.
  const engine = read("lib/ai/browser-detection-engine.ts");
  assert.ok(engine.includes("riskScore: severityScoreForState(transition.newState)"));
  assert.ok(!/riskScore:\s*transition\.newState === ManagedAlertState\.CRITICAL \? 0\.95/.test(engine));
});

test("G6: profile inspector names estimated (sample_count = 0) zones", () => {
  const src = read("components/calibration/calibration-profile-inspector.tsx");
  assert.ok(src.includes("zbMap?.[zone.key]?.sample_count === 0"));
  assert.ok(src.includes("not measured"));
  assert.ok(src.includes('"Estimated"'));
});

test("L9: MediaPipe CDN fallback is pinned to the installed version", () => {
  const svc = read("lib/ai/mediapipe-service.ts");
  assert.ok(!svc.includes("tasks-vision@latest"), "CDN must not use @latest");
  const pinned = /MEDIAPIPE_TASKS_VISION_VERSION = "([^"]+)"/.exec(svc)?.[1];
  const installed = JSON.parse(read("node_modules/@mediapipe/tasks-vision/package.json")).version;
  assert.equal(pinned, installed, "pinned CDN version must equal the installed package version");
  assert.ok(svc.includes("tasks-vision@${MEDIAPIPE_TASKS_VISION_VERSION}/wasm"));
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
console.log(`Quick-Fix (G6/G8/G9/L9) Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
