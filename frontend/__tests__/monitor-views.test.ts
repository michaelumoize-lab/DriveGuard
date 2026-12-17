/**
 * Driver and detailed monitor views: status, gauges and session history.
 *
 * Run with: npx tsx __tests__/monitor-views.test.ts
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import { BrowserDetectionEngine } from "../lib/ai/browser-detection-engine";
import { convertBrowserTelemetryToFrameTelemetry } from "../lib/ai/telemetry-adapter";
import { normalizeLocalTelemetryPayload } from "../lib/monitor/engine-adapter";
import { MonitorHistory } from "../lib/monitor/monitor-history";
import {
  buildGaugeRows,
  gaugeForCause,
  resolveCalibrationStep,
  resolveMonitorPhase,
  resolveMonitorStatus,
} from "../lib/monitor/monitor-view-model";
import type { FrameTelemetry } from "../types/telemetry";

const ROOT = path.resolve(__dirname, "../..");
const fixtures = JSON.parse(
  fs.readFileSync(path.join(ROOT, "scripts/validation/parity_fixtures.json"), "utf8")
);

/** Recorded landmarks through the real browser engine. */
function replay(sequence: string): FrameTelemetry[] {
  const detector = new BrowserDetectionEngine({
    profile: fixtures.calibrated_profile,
    sensitivityLevel: "STANDARD",
  });
  const frames = fixtures.sequences[sequence].frames.map(
    (frame: { landmarks: never; timestamp_ms: number; facial_matrix_flat: number[] | null }) =>
      convertBrowserTelemetryToFrameTelemetry(
        detector.evaluateFrameLandmarks(
          frame.landmarks,
          frame.timestamp_ms,
          fixtures.frame_width,
          fixtures.frame_height,
          frame.facial_matrix_flat
        ).telemetry
      )
  );
  detector.dispose();
  return frames;
}

const tests: { name: string; fn: () => void }[] = [];
const test = (name: string, fn: () => void) => tests.push({ name, fn });

test("Closed eyes reach Critical, name the cause and fill the matching gauge", () => {
  const critical = replay("sustained_closure_presets").find(
    (t) => t.display?.held_alert_state === "CRITICAL"
  );
  assert.ok(critical, "replay must reach CRITICAL");
  const status = resolveMonitorStatus("live", critical);
  assert.equal(status.title, "Critical");
  assert.equal(status.tone, "critical");
  assert.equal(gaugeForCause(status), "eyes-closed");

  const gauge = buildGaugeRows(critical).find((row) => row.id === "eyes-closed");
  assert.equal(gauge?.ratio, 1);
  assert.equal(gauge?.caption, "of 1.5 s");
});

test("An alarm stays on screen after the face is lost, and plain face loss is never Normal", () => {
  const heldWithoutFace = replay("face_lost_while_closed").find(
    (t) => !t.face_detected && t.display?.held_alert_state === "CRITICAL"
  );
  assert.ok(heldWithoutFace);
  assert.equal(resolveMonitorStatus("live", heldWithoutFace).title, "Critical");

  for (const t of replay("face_loss_escalation").filter((frame) => !frame.face_detected)) {
    assert.notEqual(resolveMonitorStatus("live", t).tone, "safe");
  }
});

test("Mirror glances show the longer mirror limit", () => {
  const inMirror = replay("mirror_distraction_3500ms").find((t) => t.display?.in_mirror_zone);
  const gauge = buildGaugeRows(inMirror ?? null).find((row) => row.id === "off-road");
  assert.equal(gauge?.caption, "of 5.0 s, mirror");
});

test("Lost, paused and ready outrank old telemetry", () => {
  const normal = replay("normal_blink")[0];
  assert.equal(resolveMonitorPhase("active", true, true), "lost");
  assert.equal(resolveMonitorPhase("paused", true, false), "paused");
  assert.equal(resolveMonitorPhase("active", false, false), "starting");
  assert.equal(resolveMonitorPhase("stopped", true, false), "ready");
  assert.equal(resolveMonitorStatus("lost", normal).title, "Camera lost");
  assert.equal(resolveMonitorStatus("paused", normal).title, "Paused");
  assert.equal(resolveMonitorStatus("ready", normal).title, "Ready");
});

test("Calibration steps read the same from both engines", () => {
  const python = resolveCalibrationStep(null, {
    phase_index: 2,
    total_phases: 4,
    instruction: "STEP 2/4 [LEFT MIRROR]: Glance at the left mirror",
    is_completed: false,
  } as Parameters<typeof resolveCalibrationStep>[1]);
  assert.deepEqual(python, { step: 2, total: 4, instruction: "Glance at the left mirror" });
  assert.equal(resolveCalibrationStep(null, null), null);
});

test("History stops its clock while paused and starts again on a new session", () => {
  const base = replay("normal_blink")[0];
  const at = (timestamp_ms: number): FrameTelemetry => ({ ...base, timestamp_ms });
  const history = new MonitorHistory();
  history.update(at(1000));
  history.update(at(3000));
  history.pause();
  history.update(at(63000));
  assert.equal(history.snapshot().clockS, 2, "a 60 s pause is not session time");
  history.update(at(64000));
  assert.equal(history.snapshot().clockS, 3);
  history.update(at(500));
  assert.equal(history.snapshot().clockS, 0);
});

test("History counts rises, not recoveries", () => {
  const history = new MonitorHistory();
  replay("sustained_closure_presets").forEach((t) => history.update(t));
  const { alertsRaised, recentAlerts, severityRuns } = history.snapshot();
  assert.ok(alertsRaised >= 1);
  assert.ok(recentAlerts.some((alert) => alert.label.startsWith("Critical")));
  assert.equal(severityRuns[0].startS, 0);
});

test("Python and browser engines send the same display fields", () => {
  const source = fs.readFileSync(
    path.join(ROOT, "backend/app/services/local_camera_controller.py"),
    "utf8"
  );
  const body = source.split("def _build_display_metrics")[1].split("\n    def ")[0];
  const pythonKeys = [...body.matchAll(/^\s+"(\w+)":/gm)].map((match) => match[1]).sort();
  const display = replay("normal_blink")[0].display;
  assert.ok(display);
  assert.deepEqual(pythonKeys, [...Object.keys(display), ...Object.keys(display.limits)].sort());
});

test("Display values survive the Python telemetry normalizer", () => {
  const display = replay("normal_blink")[0].display;
  assert.deepEqual(
    normalizeLocalTelemetryPayload({ session_id: "s", frame_id: 1, display }).display,
    display
  );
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
console.log(`\nMonitor views: ${tests.length - failed}/${tests.length} passed`);
if (failed) process.exit(1);
