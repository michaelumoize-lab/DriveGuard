/**
 * Calibration fit check in the real Browser AI engine: which frames count, when it restarts, and
 * what reaches the telemetry. The calculation itself is compared with Python in the parity harness.
 *
 * Run with: npx tsx __tests__/calibration-fit.test.ts
 */

import assert from "node:assert/strict";

import { BrowserDetectionEngine } from "../lib/ai/browser-detection-engine";
import { CalibrationFitChecker, classifyFit, upperQuartile } from "../lib/ai/calibration-fit";
import { convertBrowserTelemetryToFrameTelemetry } from "../lib/ai/telemetry-adapter";
import { normalizeLocalTelemetryPayload } from "../lib/monitor/engine-adapter";
import { loadParityFixtures } from "./helpers/parity-fixtures";

const fixtures = loadParityFixtures();
const REFERENCE = { closureLimit: 0.21, openEar: 0.285 };
/** Enough 200 ms frames for 20 s of usable time. */
const FRAMES_FOR_A_RESULT = 102;

function makeEngine(profile: Record<string, unknown> | null = fixtures.calibrated_profile) {
  return new BrowserDetectionEngine({ profile, sensitivityLevel: "STANDARD" });
}

/** The same recorded face for `frames` frames, 200 ms apart; returns the last frame's result. */
function drive(
  engine: BrowserDetectionEngine,
  face: string,
  startMs: number,
  frames = FRAMES_FOR_A_RESULT
) {
  const { landmarks, facial_matrix_flat } = fixtures.static_fixtures[face];
  let telemetry = null;
  for (let i = 0; i < frames; i++) {
    telemetry = engine.evaluateFrameLandmarks(
      landmarks,
      startMs + i * 200,
      fixtures.frame_width,
      fixtures.frame_height,
      facial_matrix_flat
    ).telemetry;
  }
  return telemetry!;
}

/** The calibrated profile with another open-eye level, as if recorded on a different day. */
function profileWithOpenEar(openEar: number) {
  const profile = structuredClone(fixtures.calibrated_profile);
  profile.center_ear_median = openEar;
  profile.active_center_ear_median = openEar;
  for (const zone of Object.values(profile.zone_baselines) as { ear_median: number }[]) {
    zone.ear_median = openEar;
  }
  return profile;
}

const tests: { name: string; fn: () => void }[] = [];
const test = (name: string, fn: () => void) => tests.push({ name, fn });

test("Open eyes are compared with both limits", () => {
  assert.equal(classifyFit(0.285, REFERENCE).status, "OK");
  assert.equal(classifyFit(0.23, REFERENCE).reason, "TOO_CLOSE");
  assert.equal(classifyFit(0.39, REFERENCE).reason, "TOO_FAR");
  assert.equal(upperQuartile([0.4, 0.1, 0.3, 0.2, 0.5]), 0.4);
});

test("Too few usable frames within a minute is reported, not guessed", () => {
  const checker = new CalibrationFitChecker();
  for (let t = 0; t < 60_000; t += 100) checker.update(t, 0.23, false, REFERENCE);
  assert.equal(checker.update(60_000, 0.23, false, REFERENCE)?.status, "UNVERIFIED");
});

test("A fitting calibration reports OK in telemetry and in the recording", () => {
  const engine = makeEngine();
  assert.equal(drive(engine, "neutral", 1000, 1).calibrationFit?.status, "CHECKING");
  const telemetry = drive(engine, "neutral", 1200);
  assert.equal(telemetry.calibrationFit?.status, "OK");
  const row = engine.getRecordedFrames().at(-1);
  assert.equal(row?.calibration_fit_status, "OK");
  assert.ok(Math.abs((row?.calibration_fit_open_ear ?? 0) - 0.285) < 0.01);
  engine.dispose();
});

test("A profile recorded with narrower eyes is reported, and no alert or limit changes", () => {
  const engine = makeEngine(profileWithOpenEar(0.2));
  const before = drive(engine, "neutral", 1000, 1);
  const telemetry = drive(engine, "neutral", 1200);
  assert.deepEqual(
    [telemetry.calibrationFit?.status, telemetry.calibrationFit?.reason],
    ["MISMATCH", "TOO_FAR"]
  );
  assert.equal(telemetry.earClosureThreshold, before.earClosureThreshold);
  assert.equal(telemetry.display?.held_alert_state, "NORMAL");
  assert.equal(telemetry.operationalState, "MONITORING_ACTIVE");
  engine.dispose();
});

test("A turned head and a yawn are not used for the check", () => {
  for (const face of ["yaw_left_25", "yawn"]) {
    const engine = makeEngine();
    assert.equal(drive(engine, face, 1000).calibrationFit?.status, "CHECKING", face);
    engine.dispose();
  }
});

test("Nothing is checked while uncalibrated or calibrating, and it restarts afterwards", () => {
  const uncalibrated = makeEngine(null);
  assert.equal(drive(uncalibrated, "neutral", 1000, 2).calibrationFit, null);
  uncalibrated.dispose();

  const engine = makeEngine();
  assert.equal(drive(engine, "neutral", 1000).calibrationFit?.status, "OK");
  engine.startCalibration();
  assert.equal(drive(engine, "neutral", 30_000, 2).calibrationFit, null);
  engine.cancelCalibration();
  assert.equal(drive(engine, "neutral", 31_000, 2).calibrationFit?.status, "CHECKING");
  engine.dispose();
});

test("A new profile is checked again", () => {
  const engine = makeEngine();
  assert.equal(drive(engine, "neutral", 1000).calibrationFit?.status, "OK");
  engine.setProfile(profileWithOpenEar(0.3));
  assert.equal(drive(engine, "neutral", 30_000, 2).calibrationFit?.status, "CHECKING");
  engine.dispose();
});

test("Both engines' results reach the screens in the same form", () => {
  const engine = makeEngine();
  const fit = drive(engine, "neutral", 1000);
  assert.deepEqual(
    convertBrowserTelemetryToFrameTelemetry(fit).calibration_fit,
    fit.calibrationFit
  );
  engine.dispose();
  const python = { status: "MISMATCH", reason: "TOO_CLOSE", open_ear: 0.22 };
  assert.deepEqual(
    normalizeLocalTelemetryPayload({ calibration_fit: python }).calibration_fit,
    python
  );
  assert.equal(normalizeLocalTelemetryPayload({}).calibration_fit, null);
});

let failed = 0;
for (const { name, fn } of tests) {
  try {
    fn();
    console.log(`  ok  ${name}`);
  } catch (error) {
    failed++;
    console.error(`FAIL  ${name}\n`, error);
  }
}
console.log(`\nCalibration fit: ${tests.length - failed}/${tests.length} passed`);
if (failed) process.exit(1);
