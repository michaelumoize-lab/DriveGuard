/**
 * DriveGuard — Regression tests for the monitoring safety-state remediation:
 *   C1  Browser frame-processing failures are told apart from "no face" and from a working engine
 *   C2  The dashboard monitor pauses (and says so) when its tab is hidden
 *   C3  Unmeasurable eyes are never reported as normal eye metrics
 *   C6  The calibration save contract rejects ambiguous or malformed payloads
 *   E1  Informational profile fields stay out of the live decision path
 *
 * Run with: npx tsx __tests__/monitoring-safety-state.test.ts
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  BrowserDetectionEngine,
  PERSISTENT_FAILURE_AFTER_MS,
  PERSISTENT_FAILURE_FRAME_COUNT,
  type ProcessingHealth,
} from "../lib/ai/browser-detection-engine";
import type { VideoDetectionOutcome } from "../lib/ai/mediapipe-service";
import { DecisionEngine, type ConfidenceAssessment } from "../lib/ai/decision-engine";
import {
  DrowsinessState,
  OperationalState,
  ReasonCode,
  type TemporalMetrics,
} from "../lib/ai/types";
import { resolveMonitoringState } from "../lib/ai/monitoring-state";
import { resolveMonitorStatus } from "../lib/monitor/monitor-view-model";
import { isBrowserMonitoringLost } from "../lib/monitor/monitor-safety";
import { buildSavedProfileRecord } from "../lib/calibration/profile-record";
import {
  parseCalibrationSavePayload,
  UNMEASURED_TEMPORAL_DEFAULTS,
} from "../lib/calibration/save-payload";

const tests: { name: string; fn: () => void | Promise<void> }[] = [];
const test = (name: string, fn: () => void | Promise<void>) => tests.push({ name, fn });

// The frame loop reads HTMLMediaElement.HAVE_CURRENT_DATA; Node has no DOM.
(globalThis as unknown as { HTMLMediaElement: { HAVE_CURRENT_DATA: number } }).HTMLMediaElement = {
  HAVE_CURRENT_DATA: 2,
};

interface EngineInternals {
  _status: string;
  _videoElement: unknown;
  _frameId: number;
  _mediaPipeService: { detectForVideoResult: (v: unknown, t: number) => VideoDetectionOutcome };
  _processCurrentFrame: (t: number) => void;
}

const FAKE_VIDEO = { readyState: 4, videoWidth: 640, videoHeight: 480 };

/** A running engine whose MediaPipe service returns whatever `next` says. */
function makeRunningEngine(onHealth: ProcessingHealth[], errors: Error[]) {
  const engine = new BrowserDetectionEngine({
    onProcessingHealthChange: (h) => onHealth.push(h),
    onError: (e) => errors.push(e),
  });
  const internals = engine as unknown as EngineInternals;
  let next: VideoDetectionOutcome = { status: "error", error: new Error("WASM graph aborted") };
  internals._mediaPipeService = { detectForVideoResult: () => next };
  internals._status = "running";
  internals._videoElement = FAKE_VIDEO;
  return {
    engine,
    internals,
    setNext: (o: VideoDetectionOutcome) => {
      next = o;
    },
  };
}

// ---------------------------------------------------------------- C1

test("C1: one failed frame is TRANSIENT, not lost monitoring, and raises no error", () => {
  const health: ProcessingHealth[] = [];
  const errors: Error[] = [];
  const { engine, internals } = makeRunningEngine(health, errors);
  internals._processCurrentFrame(1000);
  assert.equal(engine.processingHealth, "TRANSIENT_FAILURE");
  assert.deepEqual(health, ["TRANSIENT_FAILURE"]);
  assert.equal(errors.length, 0);
});

test("C1: repeated failures become PERSISTENT with exactly one error notification", () => {
  const health: ProcessingHealth[] = [];
  const errors: Error[] = [];
  const { engine, internals } = makeRunningEngine(health, errors);
  for (let i = 0; i < PERSISTENT_FAILURE_FRAME_COUNT + 20; i++)
    internals._processCurrentFrame(1000 + i * 80);
  assert.equal(engine.processingHealth, "PERSISTENT_FAILURE");
  assert.deepEqual(
    health,
    ["TRANSIENT_FAILURE", "PERSISTENT_FAILURE"],
    "health changes are reported once each"
  );
  assert.equal(errors.length, 1, "no per-frame error storm");
  assert.match(errors[0].message, /WASM graph aborted/);
});

test("C1: time without a good frame also makes the failure persistent", () => {
  const engine = new BrowserDetectionEngine();
  engine.noteFrameSuccess(0);
  engine.noteFrameFailure(new Error("x"), 100);
  assert.equal(engine.processingHealth, "TRANSIENT_FAILURE");
  engine.noteFrameFailure(new Error("x"), PERSISTENT_FAILURE_AFTER_MS + 1);
  assert.equal(engine.processingHealth, "PERSISTENT_FAILURE");
});

test("C1: a MediaPipe failure is NOT fed into the pipeline as 'no face'", () => {
  const { internals } = makeRunningEngine([], []);
  const before = internals._frameId;
  for (let i = 0; i < 10; i++) internals._processCurrentFrame(1000 + i * 80);
  assert.equal(internals._frameId, before, "failed inferences never reach the feature extractor");
});

test("C1: a good frame after a persistent failure restores OK", () => {
  const health: ProcessingHealth[] = [];
  const { engine, internals, setNext } = makeRunningEngine(health, []);
  for (let i = 0; i < PERSISTENT_FAILURE_FRAME_COUNT; i++)
    internals._processCurrentFrame(1000 + i * 80);
  assert.equal(engine.processingHealth, "PERSISTENT_FAILURE");
  // A successful detection with no face is still a successfully processed frame.
  setNext({
    status: "ok",
    result: { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [] } as never,
  });
  internals._processCurrentFrame(5000);
  assert.equal(engine.processingHealth, "OK");
  assert.equal(health[health.length - 1], "OK");
});

test("C1: exceptions thrown later in the pipeline follow the same escalation", () => {
  const errors: Error[] = [];
  const { engine, internals, setNext } = makeRunningEngine([], errors);
  setNext({
    status: "ok",
    result: { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [] } as never,
  });
  (engine as unknown as { evaluateFrameLandmarks: () => never }).evaluateFrameLandmarks = () => {
    throw new Error("feature math blew up");
  };
  const originalWarn = console.warn;
  let warnings = 0;
  console.warn = () => {
    warnings++;
  };
  try {
    for (let i = 0; i < 30; i++) internals._processCurrentFrame(1000 + i * 80);
  } finally {
    console.warn = originalWarn;
  }
  assert.equal(engine.processingHealth, "PERSISTENT_FAILURE");
  assert.equal(errors.length, 1);
  assert.equal(warnings, 1, "the console is warned once per episode, not per frame");
});

test("C1: not-ready video frames are neither failures nor successes", () => {
  const { engine, internals, setNext } = makeRunningEngine([], []);
  setNext({ status: "not-ready" });
  internals._processCurrentFrame(1000);
  assert.equal(engine.processingHealth, "OK");
});

test("C1: pause/stop clear a failure episode", () => {
  const { engine, internals } = makeRunningEngine([], []);
  for (let i = 0; i < PERSISTENT_FAILURE_FRAME_COUNT; i++)
    internals._processCurrentFrame(1000 + i * 80);
  engine.pause();
  assert.equal(engine.processingHealth, "OK");
});

test("C1/D2: the shared rule treats a persistent failure as lost monitoring", () => {
  const base = {
    sessionActive: true,
    cameraState: "active" as const,
    isFeedStalled: false,
    engineRunning: true,
    processingHealth: "OK" as const,
  };
  assert.equal(isBrowserMonitoringLost(base), false);
  assert.equal(isBrowserMonitoringLost({ ...base, processingHealth: "TRANSIENT_FAILURE" }), false);
  assert.equal(isBrowserMonitoringLost({ ...base, processingHealth: "PERSISTENT_FAILURE" }), true);
  assert.equal(isBrowserMonitoringLost({ ...base, cameraState: "connection-error" }), true);
  assert.equal(isBrowserMonitoringLost({ ...base, isFeedStalled: true }), true);
  // Engine stopped: stale processing health no longer counts, but a camera error still does.
  assert.equal(
    isBrowserMonitoringLost({
      ...base,
      engineRunning: false,
      processingHealth: "PERSISTENT_FAILURE",
    }),
    false
  );
  assert.equal(
    isBrowserMonitoringLost({ ...base, engineRunning: false, cameraState: "connection-error" }),
    true
  );
  // No session: never "lost".
  assert.equal(
    isBrowserMonitoringLost({ ...base, sessionActive: false, cameraState: "connection-error" }),
    false
  );

  for (const rel of [
    "../components/monitor/unified-live-monitor.tsx",
    "../components/pwa/local-monitor-shell.tsx",
  ]) {
    const src = fs.readFileSync(path.resolve(__dirname, rel), "utf8");
    assert.match(
      src,
      /isBrowserMonitoringLost\(\{[\s\S]{0,240}processingHealth: browserProcessingHealth/,
      `${rel} uses the shared rule`
    );
    assert.match(src, /useMonitorSafetyState\(\{/, `${rel} uses the shared safety hook`);
  }
  const hook = fs.readFileSync(
    path.resolve(__dirname, "../hooks/use-browser-detection.ts"),
    "utf8"
  );
  assert.doesNotMatch(
    hook,
    /onError: \(err\) => \{\s*setEngineStatus\("error"\)/,
    "a per-frame error must not latch the hook into 'error'"
  );
});

// ---------------------------------------------------------------- C2

test("C2: hide → pause → resume never runs two processing loops", () => {
  const pending = new Map<number, () => void>();
  let nextId = 1;
  const g = globalThis as unknown as {
    requestAnimationFrame: (cb: () => void) => number;
    cancelAnimationFrame: (id: number) => void;
  };
  g.requestAnimationFrame = (cb) => {
    const id = nextId++;
    pending.set(id, cb);
    return id;
  };
  g.cancelAnimationFrame = (id) => {
    pending.delete(id);
  };

  const engine = new BrowserDetectionEngine();
  engine.start(FAKE_VIDEO as unknown as HTMLVideoElement);
  assert.equal(pending.size, 1, "one loop while running");
  engine.pause(); // what the visibility handler triggers
  assert.equal(pending.size, 0, "no loop while hidden/paused");
  engine.resume();
  engine.resume(); // a double Resume click must not start a second loop
  assert.equal(pending.size, 1, "exactly one loop after resuming");
  engine.start(FAKE_VIDEO as unknown as HTMLVideoElement); // start while running is a no-op
  assert.equal(pending.size, 1);
  engine.stop();
  assert.equal(pending.size, 0);
});

test("C2: the paused screen says monitoring stopped because the tab was hidden", async () => {
  const { createElement } = await import("react");
  const { renderToStaticMarkup } = await import("react-dom/server");
  const { PausedScreen } = await import("../components/monitor/standby-screens");
  const bg = renderToStaticMarkup(
    createElement(PausedScreen, { clockS: 12, onResume: () => {}, reason: "background" })
  );
  assert.match(bg, /tab was hidden/);
  assert.match(bg, /role="alert"/);
  assert.match(bg, /Resume monitoring/);
  const manual = renderToStaticMarkup(
    createElement(PausedScreen, { clockS: 12, onResume: () => {} })
  );
  assert.doesNotMatch(manual, /tab was hidden/);
});

test("C2/D2: both monitors pause Browser AI on visibilitychange through the shared hook", () => {
  const hook = fs.readFileSync(
    path.resolve(__dirname, "../hooks/use-monitor-safety-state.ts"),
    "utf8"
  );
  assert.match(hook, /addEventListener\("visibilitychange"/);
  assert.match(hook, /if \(document\.hidden\) onBackgroundPauseRef\.current\(\)/);
  assert.match(hook, /removeEventListener\("visibilitychange"/);
  assert.match(
    hook,
    /setMonitoringLost\(\s*isMonitoringLost && Boolean\(isMonitoringAudioAllowedRef\.current\)\s*\)/
  );
  // Resume stays the driver's choice: nothing resumes automatically on visibility.
  assert.doesNotMatch(hook, /!document\.hidden/);

  for (const rel of [
    "../components/monitor/unified-live-monitor.tsx",
    "../components/pwa/local-monitor-shell.tsx",
  ]) {
    const src = fs.readFileSync(path.resolve(__dirname, rel), "utf8");
    assert.match(src, /isActive: cameraState === "active"/, `${rel} pauses only active monitoring`);
    assert.match(
      src,
      /onBackgroundPause: \(\) => \{\s*handlePauseCamera\(\);\s*setBackgroundSuspended\(true\);/,
      `${rel} pauses like the Pause button`
    );
    assert.doesNotMatch(
      src,
      /addEventListener\("visibilitychange"/,
      `${rel} has no second, drifting copy`
    );
  }
  const unified = fs.readFileSync(
    path.resolve(__dirname, "../components/monitor/unified-live-monitor.tsx"),
    "utf8"
  );
  assert.match(
    unified,
    /pauseWhenHidden: runtimeMode === "browser"/,
    "Local Python AI keeps running in the background"
  );
});

// ---------------------------------------------------------------- C3
// Twin of backend/tests/test_ocular_unavailable_state.py: same inputs, same expected outputs.

const c3Conf = (ocular = false, calibrated = true): ConfidenceAssessment => ({
  overallConfidence: 0.7,
  ocularViable: ocular,
  headPoseViable: true,
  yawnViable: true,
  isReliable: true,
  isOcularAvailable: ocular,
  isCalibrated: calibrated,
  isCalibrating: false,
});

const c3Metrics = (
  ts: number,
  opts: { eyeClosed: boolean | null; hasFace?: boolean; offRoadMs?: number }
): TemporalMetrics => ({
  timestampMs: ts,
  activeClosureDurationMs: 0,
  activeOffRoadDwellMs: opts.offRoadMs ?? 0,
  isMirrorCheckContext: false,
  isDashboardCheckContext: false,
  isNoddingMicrosleep: false,
  blinkCount60s: 0,
  blinkCount30s: 0,
  meanBlinkDurationMs60s: 0,
  prolongedBlinkCount60s: 0,
  severeBlinkCount60s: 0,
  meanRcr60s: 1,
  yawnCount60s: 0,
  yawnCount30s: 0,
  activeYawnDurationMs: 0,
  perclosPct: 0,
  perclosCoveragePct: 100,
  perclosIsReliable: false,
  effectivePerclosPct: null,
  hasFace: opts.hasFace ?? true,
  faceLostDurationMs: (opts.hasFace ?? true) ? 0 : 100,
  isEyeClosed: opts.eyeClosed,
  completedBlink: null,
  downwardDwellMs: 0,
});

const codesOf = (r: { reasons: { code: ReasonCode }[] }) => r.reasons.map((x) => x.code);

test("C3 parity: unmeasurable eyes never emit ALERT_NORMAL and degrade after the grace", () => {
  const engine = new DecisionEngine();
  const byTs = new Map<number, ReturnType<DecisionEngine["evaluate"]>>();
  for (let ts = 0; ts < 1600; ts += 100) {
    const res = engine.evaluate(c3Metrics(ts, { eyeClosed: null }), c3Conf());
    byTs.set(ts, res);
    assert.ok(!codesOf(res).includes(ReasonCode.ALERT_NORMAL), `ALERT_NORMAL emitted at ${ts} ms`);
    assert.equal(res.primaryReason?.code, ReasonCode.OCULAR_UNAVAILABLE);
    assert.equal(res.state, DrowsinessState.NORMAL);
  }
  assert.equal(byTs.get(900)!.operationalState, OperationalState.MONITORING_ACTIVE);
  assert.equal(byTs.get(1000)!.operationalState, OperationalState.DEGRADED);
  assert.equal(byTs.get(1500)!.operationalState, OperationalState.DEGRADED);
});

test("C3 parity: measurable eyes restore normal and reset the timer", () => {
  const engine = new DecisionEngine();
  for (let ts = 0; ts < 1200; ts += 100)
    engine.evaluate(c3Metrics(ts, { eyeClosed: null }), c3Conf());
  let res = engine.evaluate(c3Metrics(1200, { eyeClosed: false }), c3Conf(true));
  assert.equal(res.primaryReason?.code, ReasonCode.ALERT_NORMAL);
  assert.equal(res.operationalState, OperationalState.MONITORING_ACTIVE);
  res = engine.evaluate(c3Metrics(1300, { eyeClosed: null }), c3Conf());
  assert.equal(res.operationalState, OperationalState.MONITORING_ACTIVE);
});

test("C3 parity: an elevated head-pose reason stays primary", () => {
  const engine = new DecisionEngine();
  let res = engine.evaluate(c3Metrics(0, { eyeClosed: null, offRoadMs: 8000 }), c3Conf());
  for (let ts = 100; ts < 1600; ts += 100) {
    res = engine.evaluate(c3Metrics(ts, { eyeClosed: null, offRoadMs: 8000 }), c3Conf());
  }
  assert.equal(res.primaryReason?.code, ReasonCode.PERSISTENT_DISTRACTION);
  assert.ok(codesOf(res).includes(ReasonCode.OCULAR_UNAVAILABLE));
  assert.notEqual(res.state, DrowsinessState.NORMAL);
});

test("C3 parity: face lost and uncalibrated do not report OCULAR_UNAVAILABLE", () => {
  let res = new DecisionEngine().evaluate(
    c3Metrics(0, { eyeClosed: null, hasFace: false }),
    c3Conf()
  );
  assert.ok(!codesOf(res).includes(ReasonCode.OCULAR_UNAVAILABLE));
  res = new DecisionEngine().evaluate(c3Metrics(0, { eyeClosed: null }), c3Conf(false, false));
  assert.ok(!codesOf(res).includes(ReasonCode.OCULAR_UNAVAILABLE));
  assert.equal(res.operationalState, OperationalState.CALIBRATION_REQUIRED);
});

test("C3 parity: reset clears the ocular-unavailable timer", () => {
  const engine = new DecisionEngine();
  for (let ts = 0; ts < 1200; ts += 100)
    engine.evaluate(c3Metrics(ts, { eyeClosed: null }), c3Conf());
  engine.reset();
  const res = engine.evaluate(c3Metrics(5000, { eyeClosed: null }), c3Conf());
  assert.equal(res.operationalState, OperationalState.MONITORING_ACTIVE);
});

test("C3: the monitor status never says Normal when the eyes are unmeasurable", () => {
  const base = {
    face_detected: true,
    state: "NORMAL",
    drowsiness_state: "NORMAL",
    reason_codes: ["OCULAR_UNAVAILABLE"],
  };
  for (const op of ["MONITORING_ACTIVE", "DEGRADED"]) {
    const status = resolveMonitorStatus("live", { ...base, operational_state: op } as never);
    assert.equal(status.title, "Eyes not measurable", `op=${op}`);
    assert.notEqual(status.tone, "safe");
  }
  const normal = resolveMonitorStatus("live", {
    ...base,
    reason_codes: ["ALERT_NORMAL"],
    operational_state: "MONITORING_ACTIVE",
  } as never);
  assert.equal(normal.title, "Normal");
});

test("A slow camera is named, and never shown as Normal", () => {
  const slow = {
    face_detected: true,
    state: "NORMAL",
    drowsiness_state: "NORMAL",
    reason_codes: ["LOW_FRAME_RATE"],
    operational_state: "DEGRADED",
  };
  const status = resolveMonitorStatus("live", slow as never);
  assert.match(`${status.title} ${status.cause}`, /slow|frame rate/i);
  assert.notEqual(status.tone, "safe");

  const alerting = resolveMonitorStatus("live", {
    ...slow,
    state: "WARNING",
    drowsiness_state: "DROWSINESS_WARNING",
  } as never);
  assert.equal(alerting.isAlerting, true, "a slow camera never hides an alert");
  assert.match(alerting.detail ?? "", /frame rate too low/);
});

test("One status per frame: alerts outrank sensor trouble, Normal needs a full signal", () => {
  const cases = [
    ["MONITORING_ACTIVE", "NORMAL", "NORMAL"],
    ["MONITORING_ACTIVE", "INSUFFICIENT_DATA", "MONITORING_UNAVAILABLE"],
    ["DEGRADED", "NORMAL", "MONITORING_UNAVAILABLE"],
    ["DEGRADED", "CRITICAL_WARNING", "CRITICAL"],
    ["CALIBRATING", "CRITICAL_WARNING", "MONITORING_UNAVAILABLE"],
    ["ERROR", "NORMAL", "MONITORING_UNAVAILABLE"],
    [undefined, undefined, "MONITORING_UNAVAILABLE"],
  ] as const;
  for (const [operational, drowsiness, expected] of cases) {
    assert.equal(
      resolveMonitoringState(operational, drowsiness),
      expected,
      `${operational}/${drowsiness}`
    );
  }
});

// ---------------------------------------------------------------- C6

/** Shape the Browser client sends (BrowserProfileStore.syncToServer). */
const browserPayload = () => ({
  engineType: "BROWSER",
  baseServerVersion: 3,
  clientCalibratedAt: "2026-12-01T10:00:00.000Z",
  isCalibrated: true,
  calibrationMode: "FOUR_ZONE",
  centerEarMedian: 0.29,
  centerEarMadScaled: 0.017,
  blinkDurationMedianMs: 210,
  blinkDurationMadMs: 35,
  blinkRcrMedian: 1.1,
  blinkRcrMad: 0.2,
  blinkFreqMedianPerMin: 14,
  blinkFreqMadPerMin: 4,
  baselinePerclosPct: 2.8,
  blinkAmplitudeMedian: 0.16,
  temporalBlinksSampled: 12,
  temporalWindowSec: 90,
  sensitivityLevel: "STANDARD",
  neutralPitchDeg: -3,
  neutralYawDeg: 1.5,
  neutralRotMat: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  calibrationIsMirrored: false,
  calibrationReliability: 0.9,
  zoneBaselines: { CENTER: { ear_median: 0.29 } },
});

test("C6: the Browser and Python client payloads are accepted unchanged", () => {
  const b = parseCalibrationSavePayload(browserPayload());
  assert.ok(b.ok, b.ok ? "" : b.error);
  assert.deepEqual(b.ok && b.value.defaultedFields, []);
  // Python adapter shape (engine-adapter.ts): profileUuid, temporalWindowSec 0, mirrored null.
  const py = parseCalibrationSavePayload({
    ...browserPayload(),
    engineType: "PYTHON",
    profileUuid: "a3c1e0d2-0000-4000-8000-000000000001",
    baseServerVersion: undefined,
    temporalWindowSec: 0,
    calibrationIsMirrored: null,
  });
  assert.ok(py.ok, py.ok ? "" : py.error);
  assert.equal(py.ok && py.value.payload.engineType, "PYTHON");
});

test("C6: engineType is required (no silent PYTHON default)", () => {
  const { engineType: _omit, ...rest } = browserPayload();
  void _omit;
  const r = parseCalibrationSavePayload(rest);
  assert.equal(r.ok, false);
  assert.match(!r.ok ? r.error : "", /engineType/);
  assert.equal(parseCalibrationSavePayload({ ...browserPayload(), engineType: "" }).ok, false);
  assert.equal(parseCalibrationSavePayload({ ...browserPayload(), engineType: "ONNX" }).ok, false);
  const lower = parseCalibrationSavePayload({ ...browserPayload(), engineType: " browser " });
  assert.equal(lower.ok && lower.value.payload.engineType, "BROWSER");
});

test("C6: wrong types, NaN and implausible values are rejected, not coerced", () => {
  const bad: Record<string, unknown>[] = [
    { centerEarMedian: undefined },
    { centerEarMedian: "0.29" },
    { centerEarMedian: 0 },
    { blinkDurationMedianMs: "abc" },
    { blinkDurationMedianMs: -5 },
    { baselinePerclosPct: 140 },
    { calibrationReliability: 1.5 },
    { temporalBlinksSampled: 2.5 },
    { neutralYawDeg: 400 },
    { isCalibrated: "yes" },
    { baseServerVersion: -1 },
    { zoneBaselines: [1, 2] },
  ];
  for (const patch of bad) {
    const r = parseCalibrationSavePayload({ ...browserPayload(), ...patch });
    assert.equal(r.ok, false, `should reject ${JSON.stringify(patch)}`);
  }
  assert.equal(parseCalibrationSavePayload(null).ok, false);
  // JSON cannot carry NaN; a NaN produced in code is still rejected.
  assert.equal(
    parseCalibrationSavePayload({ ...browserPayload(), blinkRcrMedian: Number.NaN }).ok,
    false
  );
});

test("C6: omitted temporal fields are defaulted AND recorded as defaulted", () => {
  const p = browserPayload() as Record<string, unknown>;
  delete p.blinkFreqMedianPerMin;
  delete p.baselinePerclosPct;
  p.blinkDurationMadMs = null;
  const r = parseCalibrationSavePayload(p);
  assert.ok(r.ok);
  if (!r.ok) return;
  assert.deepEqual([...r.value.defaultedFields].sort(), [
    "baselinePerclosPct",
    "blinkDurationMadMs",
    "blinkFreqMedianPerMin",
  ]);
  assert.equal(
    r.value.temporal.blinkFreqMedianPerMin,
    UNMEASURED_TEMPORAL_DEFAULTS.blinkFreqMedianPerMin
  );
  assert.equal(r.value.temporal.blinkDurationMedianMs, 210, "sent values are kept");
});

test("C6: sampled blinks without a measured amplitude are rejected", () => {
  const p = browserPayload() as Record<string, unknown>;
  delete p.blinkAmplitudeMedian;
  const r = parseCalibrationSavePayload(p);
  assert.equal(r.ok, false);
  assert.match(!r.ok ? r.error : "", /blinkAmplitudeMedian/);
  // With no blinks sampled the default amplitude is never used at runtime, so it is allowed.
  const ok = parseCalibrationSavePayload({ ...p, temporalBlinksSampled: 0 });
  assert.ok(ok.ok && ok.value.defaultedFields.includes("blinkAmplitudeMedian"));
});

test("C6: the save route uses the typed contract and the record stores defaultedFields", () => {
  const src = fs.readFileSync(
    path.resolve(__dirname, "../app/api/calibration/save/route.ts"),
    "utf8"
  );
  assert.match(src, /parseCalibrationSavePayload\(body\)/);
  const parsed = parseCalibrationSavePayload({ ...browserPayload(), blinkFreqMadPerMin: null });
  assert.ok(parsed.ok);
  const record = buildSavedProfileRecord(parsed.value, new Date(0));
  const zones = record.fields.zoneBaselines as { _temporalBaseline: Record<string, unknown> };
  assert.deepEqual(zones._temporalBaseline.defaultedFields, ["blinkFreqMadPerMin"]);
  assert.equal(
    record.fields.blinkFreqMadPerMin,
    null,
    "an omitted value is stored as not measured"
  );
  assert.doesNotMatch(src, /Legacy payloads omitting engineType default to PYTHON/);
});

// ---------------------------------------------------------------- E1

test("E1: informational profile fields are not read by the live Browser AI decision path", () => {
  // Twin of the Python guard in backend/tests/test_ocular_unavailable_state.py. If a live module
  // starts reading one of these, update docs/LIMITATIONS_AND_FUTURE_WORK.md (row E1) and parity.
  const live = [
    "alert-state-manager",
    "blink-detector",
    "browser-detection-engine",
    "confidence",
    "decision-engine",
    "ear",
    "feature-extractor",
    "head-pose",
    "mar",
    "perclos",
    "severity",
    "telemetry-adapter",
    "temporal-analyzer",
  ];
  const pattern =
    /\b(blinkDurationMedianMs|blinkDurationMadMs|blinkRcrMedian|blinkRcrMad|blinkFreqMedianPerMin|blinkFreqMadPerMin|baselinePerclosPct)\b/;
  const offenders = live.filter((m) =>
    pattern.test(fs.readFileSync(path.resolve(__dirname, `../lib/ai/${m}.ts`), "utf8"))
  );
  assert.deepEqual(offenders, []);
});

(async () => {
  let passed = 0;
  let failed = 0;
  for (const t of tests) {
    try {
      await t.fn();
      passed++;
      console.log(`  ✓ ${t.name}`);
    } catch (err) {
      failed++;
      console.error(`  ✗ ${t.name}\n    ${(err as Error).message}`);
    }
  }
  console.log(`Monitoring safety-state tests: ${passed}/${passed + failed} passed`);
  if (failed > 0) process.exit(1);
})();
