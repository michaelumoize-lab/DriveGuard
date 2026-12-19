/**
 * DriveGuard — G1 regression tests: Browser AI port of the Python safety fixes (commit 431d72e).
 *
 * Covers the ported logic that the golden parity sequences do not reach directly:
 *   1. Asymmetric binocular closure (isBinocularClosed) — winks never count
 *   2. PERCLOS P80 line helpers (estimateClosedFraction / computePerclosP80Threshold)
 *   3. Personal DASHBOARD pitch boundary
 *   4. Prolonged-blink rule: count + fraction, means exclude microsleep closures
 *   5. Face loss after a head drop -> SUSPECTED_HEAD_SLUMP warning; never de-escalates
 *   6. clearEventHistory() forgets calibration blinks
 *   7. Calibration Fix 11: time-based steps, mirror steps need >= 14 deg, open-eye filter
 *   8. Calibration Fix 12: blinks measured during CENTER feed the profile
 *
 * Run with: npx tsx __tests__/g1-python-parity-port.test.ts
 */

import assert from "node:assert/strict";

import { isBinocularClosed } from "../lib/ai/ear";
import {
  computePerclosP80Threshold,
  estimateClosedFraction,
  POPULATION_CLOSED_FRACTION,
} from "../lib/ai/perclos";
import { DEFAULT_DASHBOARD_PITCH_DEG, personalDashboardPitchBoundary } from "../lib/ai/head-pose";
import { DecisionEngine } from "../lib/ai/decision-engine";
import { TemporalAnalyzer } from "../lib/ai/temporal-analyzer";
import {
  filterOpenEyeSamples,
  GuidedCalibrationEngine,
  RECOMMENDED_MIN_COLLECTION_SEC,
} from "../lib/ai/pdbp-calibration";
import {
  BlinkClassification,
  type BlinkEvent,
  BlinkState,
  type DriverFeatures,
  DrowsinessState,
  PoseZone,
  ReasonCode,
  type TemporalMetrics,
} from "../lib/ai/types";

type TestFn = () => void;
const tests: { name: string; fn: TestFn }[] = [];
function test(name: string, fn: TestFn) {
  tests.push({ name, fn });
}

const CONF = {
  overallConfidence: 0.95,
  ocularViable: true,
  headPoseViable: true,
  yawnViable: true,
  isReliable: true,
  isOcularAvailable: true,
  isCalibrated: true,
  isCalibrating: false,
};

function makeMetrics(ts: number, overrides: Partial<TemporalMetrics> = {}): TemporalMetrics {
  return {
    timestampMs: ts,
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
    meanRcr60s: 1,
    yawnCount60s: 0,
    yawnCount30s: 0,
    activeYawnDurationMs: 0,
    perclosPct: 0,
    perclosCoveragePct: 100,
    perclosIsReliable: true,
    effectivePerclosPct: 0,
    hasFace: true,
    faceLostDurationMs: 0,
    isEyeClosed: false,
    completedBlink: null,
    downwardDwellMs: 0,
    ...overrides,
  };
}

function makeBlink(endTs: number, durationMs: number, cls: BlinkClassification): BlinkEvent {
  return {
    startTsMs: endTs - durationMs,
    minTsMs: endTs - durationMs / 2,
    endTsMs: endTs,
    durationMs,
    openEarBefore: 0.3,
    minEar: 0.1,
    amplitude: 0.2,
    closingVelocityPerS: 1,
    reopeningVelocityPerS: 1,
    rcr: 1,
    classification: cls,
    isBinocular: true,
    isKinematicsReliable: true,
  };
}

/** Minimal DriverFeatures for TemporalAnalyzer: open eyes, valid pose, optional completed blink. */
function makeFeatures(
  ts: number,
  opts: { hasFace?: boolean; relPitchDeg?: number; completedBlink?: BlinkEvent | null } = {}
): DriverFeatures {
  const hasFace = opts.hasFace ?? true;
  const relPitch = opts.relPitchDeg ?? 0;
  return {
    timestampMs: ts,
    hasFace,
    ear: {
      leftEar: 0.3,
      rightEar: 0.3,
      weightedEar: 0.3,
      compensatedEar: 0.3,
      closureThreshold: 0.2,
      isLeftClosed: false,
      isRightClosed: false,
      isClosed: false,
      isValid: hasFace,
      rawEar: 0.3,
      isLeftValid: hasFace,
      isRightValid: hasFace,
      isGeometricValid: hasFace,
    },
    headPose: {
      pitchDeg: relPitch,
      yawDeg: 0,
      rollDeg: 0,
      zone: hasFace ? (relPitch <= -6 ? PoseZone.DASHBOARD : PoseZone.CENTER) : PoseZone.UNKNOWN,
      isLookingAway: false,
      isValid: hasFace,
      relPitchDeg: relPitch,
      relYawDeg: 0,
      relRollDeg: 0,
      rotMat: null,
    },
    mar: {
      mar: 0.1,
      isValid: hasFace,
      isYawnInProgress: false,
      observedYawnDurationMs: 0,
      completedYawn: null,
      totalYawnCount: 0,
    },
    blink: {
      state: BlinkState.OPEN,
      isEyeClosed: false,
      currentClosureDurationMs: 0,
      completedBlink: opts.completedBlink ?? null,
      recentBlinkDurationMs: null,
      recentBlinkRcr: null,
      totalBlinkCount: 0,
      samplingGapDetected: false,
    },
    perclos: {
      perclosPct: 0,
      coveragePct: 100,
      isReliable: true,
      effectivePerclosPct: 0,
    },
    summaryText: "",
  } as unknown as DriverFeatures;
}

// ---------------------------------------------------------------------------
// 1. Asymmetric closure
// ---------------------------------------------------------------------------
test("1. isBinocularClosed: strict, asymmetric (inside band) and wink cases", () => {
  const c = 0.2;
  const r = 0.23;
  assert.equal(isBinocularClosed(0.1, 0.15, 0.125, c, r), true, "both below closure");
  assert.equal(
    isBinocularClosed(0.1, 0.22, 0.16, c, r),
    true,
    "one shut, other drooping inside band"
  );
  assert.equal(isBinocularClosed(0.1, 0.29, 0.195, c, r), false, "wink: other eye above reopen");
  assert.equal(
    isBinocularClosed(0.1, 0.22, 0.16, c, null),
    false,
    "no reopen threshold -> strict only"
  );
  assert.equal(isBinocularClosed(0.19, 0.22, 0.205, c, r), false, "weighted EAR above closure");
});

// ---------------------------------------------------------------------------
// 2. P80 helpers
// ---------------------------------------------------------------------------
test("2. P80 line: population fraction, measured amplitude clamp, never above closure threshold", () => {
  assert.equal(
    estimateClosedFraction(0.2, 2, 0.3),
    POPULATION_CLOSED_FRACTION,
    "< 3 blinks -> population"
  );
  assert.ok(Math.abs(estimateClosedFraction(0.21, 5, 0.3) - 0.7) < 1e-12, "0.21 / 0.30 = 0.70");
  assert.equal(estimateClosedFraction(0.05, 5, 0.3), 0.55, "clamped to minimum 0.55");
  assert.equal(estimateClosedFraction(0.3, 5, 0.3), 0.9, "clamped to maximum 0.90");

  // 0.285 * (1 - 0.8 * 0.75) = 0.114
  assert.ok(
    Math.abs(computePerclosP80Threshold(0.285, Number.POSITIVE_INFINITY, 0.75) - 0.114) < 1e-12
  );
  assert.equal(computePerclosP80Threshold(0.285, 0.1, 0.75), 0.1, "capped at closure threshold");
  assert.equal(
    computePerclosP80Threshold(Number.NaN, 0.2, 0.75),
    0.2,
    "invalid open EAR -> closure threshold"
  );
});

// ---------------------------------------------------------------------------
// 3. Personal DASHBOARD boundary
// ---------------------------------------------------------------------------
test("3. personalDashboardPitchBoundary: midpoint, clamps and fallbacks", () => {
  assert.equal(personalDashboardPitchBoundary(0, -15, 40), -7.5, "midpoint of 0 and -15");
  assert.equal(personalDashboardPitchBoundary(2, -40, 40), -14, "clamped to -14");
  assert.equal(
    personalDashboardPitchBoundary(0, -7, 40),
    DEFAULT_DASHBOARD_PITCH_DEG,
    "shallow glance"
  );
  assert.equal(
    personalDashboardPitchBoundary(0, -15, 5),
    DEFAULT_DASHBOARD_PITCH_DEG,
    "too few samples"
  );
  assert.equal(
    personalDashboardPitchBoundary(null, -15, 40),
    DEFAULT_DASHBOARD_PITCH_DEG,
    "no CENTER"
  );
});

// ---------------------------------------------------------------------------
// 4. Prolonged-blink rule
// ---------------------------------------------------------------------------
test("4. Prolonged-blink WARNING needs >= 3 PROLONGED blinks AND >= 30 % of blinks", () => {
  // 3 prolonged out of 15 blinks = 20 % -> no PROLONGED_BLINK (old rule fired on count alone)
  const lowFrac = new DecisionEngine().evaluate(
    makeMetrics(1000, {
      blinkCount60s: 15,
      prolongedBlinkCount60s: 3,
      prolongedOnlyCount60s: 3,
      blinkCountExclMicrosleep60s: 15,
      meanBlinkDurationExclMicrosleepMs60s: 300,
      meanBlinkDurationMs60s: 300,
    }),
    CONF
  );
  assert.ok(!lowFrac.reasons.some((r) => r.code === ReasonCode.PROLONGED_BLINK));

  // 4 prolonged out of 10 blinks = 40 % -> PROLONGED_BLINK WARNING
  const highFrac = new DecisionEngine().evaluate(
    makeMetrics(1000, {
      blinkCount60s: 10,
      prolongedBlinkCount60s: 4,
      prolongedOnlyCount60s: 4,
      blinkCountExclMicrosleep60s: 10,
      meanBlinkDurationExclMicrosleepMs60s: 400,
      meanBlinkDurationMs60s: 400,
    }),
    CONF
  );
  assert.equal(highFrac.state, DrowsinessState.DROWSINESS_WARNING);
  assert.ok(highFrac.reasons.some((r) => r.code === ReasonCode.PROLONGED_BLINK));
});

test("4b. One long microsleep does not hold PROLONGED_BLINK via the all-blink mean", () => {
  const ta = new TemporalAnalyzer();
  let ts = 0;
  // Three normal 200 ms blinks and one 3700 ms microsleep closure inside the 60 s window.
  const blinks = [
    makeBlink(1000, 200, BlinkClassification.NORMAL),
    makeBlink(3000, 200, BlinkClassification.NORMAL),
    makeBlink(7000, 3700, BlinkClassification.MICROSLEEP_CANDIDATE),
    makeBlink(9000, 200, BlinkClassification.NORMAL),
  ];
  let metrics = ta.update(makeFeatures(ts));
  for (const b of blinks) {
    ts = b.endTsMs;
    metrics = ta.update(makeFeatures(ts, { completedBlink: b }));
  }
  assert.equal(metrics.blinkCount60s, 4);
  assert.ok(metrics.meanBlinkDurationMs60s >= 500, "all-blink mean is dragged above 500 ms");
  assert.equal(metrics.blinkCountExclMicrosleep60s, 3);
  assert.equal(metrics.meanBlinkDurationExclMicrosleepMs60s, 200);
  assert.equal(metrics.prolongedOnlyCount60s, 0);

  const decision = new DecisionEngine().evaluate({ ...metrics, timestampMs: ts + 100 }, CONF);
  assert.ok(!decision.reasons.some((r) => r.code === ReasonCode.PROLONGED_BLINK));
});

// ---------------------------------------------------------------------------
// 5. Face loss after head drop
// ---------------------------------------------------------------------------
test("5. Face loss right after a head drop -> SUSPECTED_HEAD_SLUMP WARNING after the 1 s grace", () => {
  const ta = new TemporalAnalyzer();
  const de = new DecisionEngine();
  let ts = 0;
  for (; ts <= 500; ts += 100) {
    de.evaluate(ta.update(makeFeatures(ts, { relPitchDeg: 0 })), CONF);
  }
  // Head drops to -16 deg for 400 ms, then the face leaves the frame.
  for (; ts <= 900; ts += 100) {
    de.evaluate(ta.update(makeFeatures(ts, { relPitchDeg: -16 })), CONF);
  }
  let last = null;
  for (; ts <= 2300; ts += 100) {
    const m = ta.update(makeFeatures(ts, { hasFace: false }));
    assert.equal(m.faceLostAfterHeadDrop, true);
    last = de.evaluate(m, CONF);
  }
  assert.ok(last);
  assert.equal(last.state, DrowsinessState.DROWSINESS_WARNING);
  assert.equal(last.primaryReason?.code, ReasonCode.SUSPECTED_HEAD_SLUMP);
  assert.equal(last.operationalState, "DEGRADED");
});

test("5b. Generic face loss: grace hold, then ATTENTION at 3 s, WARNING at 10 s", () => {
  const de = new DecisionEngine();
  de.evaluate(makeMetrics(0), CONF);
  const at2 = de.evaluate(makeMetrics(2000, { hasFace: false, faceLostDurationMs: 1900 }), CONF);
  assert.equal(at2.state, DrowsinessState.INSUFFICIENT_DATA);
  const at3 = de.evaluate(makeMetrics(3100, { hasFace: false, faceLostDurationMs: 3000 }), CONF);
  assert.equal(at3.state, DrowsinessState.ATTENTION);
  const at10 = de.evaluate(makeMetrics(10100, { hasFace: false, faceLostDurationMs: 10000 }), CONF);
  assert.equal(at10.state, DrowsinessState.DROWSINESS_WARNING);
  assert.equal(at10.primaryReason?.code, ReasonCode.FACE_LOST);
});

// ---------------------------------------------------------------------------
// 6. clearEventHistory
// ---------------------------------------------------------------------------
test("6. clearEventHistory forgets completed blinks without re-ingesting the last one", () => {
  const ta = new TemporalAnalyzer();
  const b = makeBlink(1000, 600, BlinkClassification.PROLONGED);
  ta.update(makeFeatures(500));
  assert.equal(ta.update(makeFeatures(1000, { completedBlink: b })).blinkCount60s, 1);
  ta.clearEventHistory();
  // The same completed blink is still reported by the detector snapshot: it must not return.
  assert.equal(ta.update(makeFeatures(1100, { completedBlink: b })).blinkCount60s, 0);
});

// ---------------------------------------------------------------------------
// 7 & 8. Calibration (Fix 11 / Fix 12)
// ---------------------------------------------------------------------------
test("7. filterOpenEyeSamples drops blink dips and noise spikes, keeps steady open samples", () => {
  const values = [0.3, 0.31, 0.29, 0.3, 0.12, 0.3, 0.45, 0.3, 0.29, 0.31];
  const kept = filterOpenEyeSamples(values).map((i) => values[i]);
  assert.ok(!kept.includes(0.12));
  assert.ok(!kept.includes(0.45));
  assert.equal(kept.length, 8);
  assert.deepEqual(filterOpenEyeSamples([0.3, 0.1]), [0, 1], "too few samples -> keep all");
});

test("7b. Mirror calibration steps require >= 14 deg relative yaw", () => {
  const cal = new GuidedCalibrationEngine({ driverId: "mirror_driver", minSamplesPerZone: 12 });
  let ts = 0;
  for (let i = 0; i < 12; i++, ts += 100) cal.update(ts, 0.3, 0, 0, true, true, null);
  // Now on LEFT_MIRROR. 10 deg is a head shift, not a mirror glance.
  const p10 = cal.update((ts += 100), 0.3, 0, 10, true, true, null);
  assert.equal(p10.currentZone, PoseZone.LEFT_MIRROR);
  assert.equal(p10.inZone, false);
  cal.update((ts += 100), 0.3, 0, 13, true, true, null);
  const p16 = cal.update((ts += 100), 0.3, 0, 16, true, true, null);
  assert.equal(p16.inZone, true);
});

test("8. Time-based calibration: CENTER needs 20 s; blinks measured during CENTER feed the profile", () => {
  const cal = new GuidedCalibrationEngine({
    driverId: "timed_driver",
    minCollectionSecByZone: RECOMMENDED_MIN_COLLECTION_SEC,
  });
  let ts = 0;
  const step = 100; // 10 FPS
  let progress = cal.update(ts, 0.3, 0, 0, true, true, null);

  // CENTER: open eyes 0.30 with a 200 ms blink (two frames at 0.12) every 3 s.
  for (let i = 1; i <= 230; i++) {
    ts += step;
    const inBlink = i > 20 && i % 30 === 0 ? true : i > 20 && i % 30 === 1;
    progress = cal.update(ts, inBlink ? 0.12 : 0.3, 0, 0, true, true, null);
    if (ts === 10_000) {
      assert.equal(progress.currentZone, PoseZone.CENTER, "still on CENTER at 10 s (old: ~4 s)");
      assert.ok(progress.zoneProgressPct >= 45 && progress.zoneProgressPct <= 55);
    }
    if (progress.currentZone !== PoseZone.CENTER) break;
  }
  assert.equal(progress.currentZone, PoseZone.LEFT_MIRROR, "CENTER completes after ~20 s");
  assert.ok(ts >= 20_000 && ts <= 21_000, `CENTER completed at ${ts} ms`);
  assert.ok(cal.blinksSampled >= 5, `blinks measured during CENTER: ${cal.blinksSampled}`);

  // Peripheral zones: 5 s each.
  const zones: Array<[PoseZone, number, number]> = [
    [PoseZone.LEFT_MIRROR, 0, 22],
    [PoseZone.RIGHT_MIRROR, 0, -22],
    [PoseZone.DASHBOARD, -14, 0],
  ];
  for (const [zone, pitch, yaw] of zones) {
    for (let i = 0; i < 80 && progress.currentZone === zone && !progress.isCompleted; i++) {
      ts += step;
      progress = cal.update(ts, 0.29, pitch, yaw, true, true, null);
    }
  }
  assert.equal(progress.isCompleted, true);
  assert.equal(progress.rejectedReason, undefined);
  const profile = progress.profile;
  assert.ok(profile);
  assert.equal(profile.calibrationMode, "FOUR_ZONE");
  assert.equal(profile.temporalBlinksSampled, cal.blinksSampled);
  assert.equal(profile.blinkDurationMedianMs, 200, "measured blink duration");
  assert.ok(profile.blinkFreqMedianPerMin >= 15 && profile.blinkFreqMedianPerMin <= 25);
  assert.ok(Math.abs(profile.blinkAmplitudeMedian - 0.18) < 1e-6, "amplitude 0.30 - 0.12");
  assert.ok(
    Math.abs(profile.centerEarMedian - 0.3) < 1e-6,
    "blink dips excluded from the open-eye median"
  );
  assert.ok(
    profile.baselinePerclosPct > 0 && profile.baselinePerclosPct <= 15,
    "measured P80 baseline"
  );
});

// ---------------------------------------------------------------------------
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
console.log(`G1 Python-Parity Port Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
