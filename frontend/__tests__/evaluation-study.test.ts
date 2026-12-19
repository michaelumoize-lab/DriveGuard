/**
 * DriveGuard — Evaluation tooling tests (G2 / G11).
 *
 *   1. Labels: parsing, unknown labels and overlaps rejected
 *   2. Label sync: the right-mirror cue recovers an unknown recording offset
 *   3. Replay + scoring on a short synthetic session: closure, nod and look-away detected with
 *      the latencies the STANDARD rules imply; mirror / dashboard glances raise no alarm
 *   4. Older recordings without the replay columns fall back to an estimated P80 line
 *   5. Fixed-threshold baseline really uses the fixed threshold everywhere
 *   6. Scoring rules: pre-alerted events excluded, false alarms counted only in negative time
 *   7. Wilson interval sanity values
 *   8. The committed label template matches the session script
 *
 * Synthetic data here tests the TOOLING only; it is not evidence about the engine.
 * Run with: npx tsx __tests__/evaluation-study.test.ts
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import { ManagedAlertState } from "../lib/ai/alert-state-manager";
import { DrowsinessState } from "../lib/ai/types";
import { computeSync, parseLabelsCsv, shiftLabels } from "../scripts/evaluation/labels";
import {
  aggregate,
  aggregateStates,
  scoreSession,
  scoreStateSegments,
} from "../scripts/evaluation/metrics";
import { replaySession, type ReplayFrame } from "../scripts/evaluation/replay";
import {
  generateSyntheticSession,
  labelsToCsv,
  standardProtocolTimeline,
  timelineToLabels,
  type TimelineStep,
} from "../scripts/evaluation/synthetic";
import {
  buildReport,
  evaluateStudy,
  hasRecordedAlerts,
  mainConfigs,
  recordedConfig,
  recordedFrames,
  recordedReplayAgreement,
  stateSegmentsCsv,
  sweepConfigs,
  wilson95,
} from "../scripts/evaluate-study";

type TestFn = () => void;
const tests: { name: string; fn: TestFn }[] = [];
function test(name: string, fn: TestFn) {
  tests.push({ name, fn });
}

const SHORT: TimelineStep[] = [
  { label: "SYNC_RIGHT_MIRROR", durationS: 3, note: "sync" },
  { label: "NORMAL_DRIVING", durationS: 40, note: "" },
  { label: "MIRROR_CHECK", durationS: 1.5, note: "left mirror" },
  { label: "NORMAL_DRIVING", durationS: 8, note: "" },
  { label: "DASHBOARD_GLANCE", durationS: 1.5, note: "speedometer" },
  { label: "NORMAL_DRIVING", durationS: 8, note: "" },
  { label: "EYE_CLOSURE", durationS: 3, note: "close both eyes for 3 s" },
  { label: "NORMAL_DRIVING", durationS: 65, note: "" },
  { label: "HEAD_NOD", durationS: 1.5, note: "nod" },
  { label: "NORMAL_DRIVING", durationS: 65, note: "" },
  { label: "LOOK_AWAY", durationS: 5, note: "phone" },
  { label: "NORMAL_DRIVING", durationS: 20, note: "" },
];

const session = generateSyntheticSession(SHORT, { leadInS: 3.1 });
const sync = computeSync(session.rows, session.labels);
const labels = shiftLabels(session.labels, sync.offsetS);
const calibrated = replaySession(session.rows, {
  sensitivity: "STANDARD",
  thresholdMode: "calibrated",
});
const score = scoreSession(calibrated.frames, labels);

test("1. Labels: parse, reject unknown labels and overlaps", () => {
  const ok = parseLabelsCsv(
    "start_s,end_s,label,note\n0,3,SYNC_RIGHT_MIRROR,cue\n3,10,NORMAL_DRIVING,\n10,12,EYE_CLOSURE,2 s, deliberate\n"
  );
  assert.equal(ok.length, 3);
  assert.equal(ok[2].note, "2 s, deliberate");
  assert.throws(() => parseLabelsCsv("start_s,end_s,label\n0,3,SLEEPING\n"), /unknown label/);
  assert.throws(
    () => parseLabelsCsv("start_s,end_s,label\n0,5,NORMAL_DRIVING\n4,6,EYE_CLOSURE\n"),
    /overlapping/
  );
  assert.throws(() => parseLabelsCsv("start_s,end_s,label\n5,4,NORMAL_DRIVING\n"), /invalid times/);
});

test("2. Sync cue recovers the recording offset", () => {
  assert.equal(sync.method, "SYNC_RIGHT_MIRROR");
  assert.ok(Math.abs(sync.offsetS - 3.1) < 0.1, `offset ${sync.offsetS}`);
  const noCue = computeSync(
    session.rows,
    labels.filter((l) => l.label !== "SYNC_RIGHT_MIRROR")
  );
  assert.equal(noCue.offsetS, 0);
});

test("3. Replay + scoring: closure, nod, look-away detected; glances silent", () => {
  const byLabel = (l: string) => score.events.find((e) => e.label === l)!;
  const closure = byLabel("EYE_CLOSURE");
  assert.equal(closure.status.ATTENTION, "DETECTED");
  assert.equal(closure.status.WARNING, "DETECTED");
  assert.equal(closure.maxLevel, ManagedAlertState.CRITICAL);
  // STANDARD: ATTENTION after 0.5 s of closure, CRITICAL after 1.5 s
  assert.ok(
    Math.abs((closure.latencyS.ATTENTION as number) - 0.5) < 0.2,
    `attention ${closure.latencyS.ATTENTION}`
  );
  assert.ok(
    Math.abs((closure.latencyS.WARNING as number) - 1.5) < 0.2,
    `warning ${closure.latencyS.WARNING}`
  );
  const nod = byLabel("HEAD_NOD");
  assert.equal(nod.status.WARNING, "DETECTED");
  assert.ok((nod.latencyS.WARNING as number) < 1.0, `nod ${nod.latencyS.WARNING}`);
  const away = byLabel("LOOK_AWAY");
  assert.equal(away.status.WARNING, "DETECTED");
  assert.ok(
    Math.abs((away.latencyS.WARNING as number) - 3.5) < 0.3,
    `look-away ${away.latencyS.WARNING}`
  );
  assert.equal(score.falseAlarms.filter((f) => f.level !== ManagedAlertState.ATTENTION).length, 0);
  assert.ok(calibrated.totalBlinks > 5, "natural blinks are counted");
  assert.equal(calibrated.perclosLineSource, "recorded");
});

test("4. Old recordings: P80 line estimated from the session's open-eye EAR", () => {
  const old = generateSyntheticSession(SHORT, { leadInS: 3.1, includeReplayColumns: false });
  const res = replaySession(old.rows, { sensitivity: "STANDARD", thresholdMode: "calibrated" });
  assert.equal(res.perclosLineSource, "estimated");
  assert.ok(
    res.estimatedOpenEarMedian !== null && Math.abs(res.estimatedOpenEarMedian - 0.3) < 0.01
  );
  const s = scoreSession(res.frames, labels);
  assert.equal(s.events.find((e) => e.label === "EYE_CLOSURE")!.status.WARNING, "DETECTED");
});

test("5. Fixed-threshold baseline uses the fixed threshold in every zone", () => {
  const fixed = replaySession(session.rows, {
    sensitivity: "STANDARD",
    thresholdMode: "fixed",
    fixedClosureThreshold: 0.18,
  });
  assert.ok(fixed.frames.every((f) => Math.abs(f.closureThreshold - 0.18) < 1e-9));
  assert.equal(fixed.perclosLineSource, "fixed");
  const scaled = replaySession(session.rows, {
    sensitivity: "STANDARD",
    thresholdMode: "calibrated",
    closureThresholdScale: 1.1,
  });
  const center = scaled.frames.find((f) => f.poseZone === "CENTER")!;
  assert.ok(
    Math.abs(center.closureThreshold - 0.21 * 1.1) < 1e-6,
    `scaled ${center.closureThreshold}`
  );
});

test("6. Scoring: pre-alerted events excluded; false alarms only in negative time", () => {
  const mk = (tS: number, alert: ManagedAlertState): ReplayFrame => ({
    timestampMs: tS * 1000,
    hasFace: true,
    isCalibratedFrame: true,
    closureThreshold: 0.2,
    isClosed: false,
    activeClosureMs: 0,
    perclosPct: 0,
    perclosReliable: true,
    poseZone: "CENTER",
    decisionState: DrowsinessState.NORMAL,
    alertState: alert,
    reasonCode: alert === ManagedAlertState.NORMAL ? null : "TEST",
  });
  const frames: ReplayFrame[] = [];
  for (let t = 0; t <= 60; t += 0.1) {
    const tt = Math.round(t * 10) / 10;
    let a = ManagedAlertState.NORMAL;
    if (tt >= 10 && tt < 12) a = ManagedAlertState.WARNING; // false alarm in normal driving
    if (tt >= 29 && tt < 34) a = ManagedAlertState.CRITICAL; // already alerting before the closure at 30 s
    frames.push(mk(tt, a));
  }
  const lab = parseLabelsCsv(
    "start_s,end_s,label\n0,30,NORMAL_DRIVING\n30,32,EYE_CLOSURE\n32,60,NORMAL_DRIVING\n"
  );
  const s = scoreSession(frames, lab);
  assert.equal(s.events[0].status.WARNING, "PRE_ALERTED");
  assert.equal(
    s.falseAlarms.length,
    2,
    "onsets at 10 s and 29 s (29 s is before the event tolerance window)"
  );
  assert.equal(s.falseAlarms[0].timeS, 10);
  const agg = aggregate([s]);
  assert.equal(agg.byType.EYE_CLOSURE.WARNING.eligible, 0);
  assert.equal(agg.byType.EYE_CLOSURE.WARNING.preAlerted, 1);
  assert.ok(Math.abs((agg.falseAlarmsPerHour.WARNING as number) - 2 / (58 / 3600)) < 1e-6);
});

test("7. Wilson 95 % interval", () => {
  const [lo0, hi0] = wilson95(0, 10)!;
  assert.equal(lo0, 0);
  assert.ok(Math.abs(hi0 - 0.2775) < 0.002, `hi ${hi0}`);
  const [lo10] = wilson95(10, 10)!;
  assert.ok(Math.abs(lo10 - 0.7225) < 0.002, `lo ${lo10}`);
  assert.equal(wilson95(0, 0), null);
});

test("8. Committed label template matches the session script", () => {
  const templatePath = path.join(
    __dirname,
    "..",
    "..",
    "docs",
    "evaluation",
    "labels_template.csv"
  );
  const expected = labelsToCsv(timelineToLabels(standardProtocolTimeline()));
  assert.equal(fs.readFileSync(templatePath, "utf-8").replace(/\r\n/g, "\n"), expected);
  const parsed = parseLabelsCsv(expected);
  assert.equal(parsed.filter((l) => l.label === "EYE_CLOSURE").length, 5);
});

test("9. Sweep: look-away limit changes when the look-away warning fires", () => {
  const ids = sweepConfigs().map((c) => c.id);
  for (const id of ["lookAway2000ms", "lookAway2500ms", "lookAway3000ms", "lookAway4000ms"])
    assert.ok(ids.includes(id), id);
  const latency = (ms: number) => {
    const res = replaySession(session.rows, {
      sensitivity: "STANDARD",
      thresholdMode: "calibrated",
      decisionOverrides: { offRoadDistractionLimitMs: ms },
    });
    return scoreSession(res.frames, labels).events.find((e) => e.label === "LOOK_AWAY")!.latencyS
      .WARNING as number;
  };
  const l2 = latency(2000);
  const l4 = latency(4000);
  assert.ok(Math.abs(l2 - 2.0) < 0.3, `2.0 s limit -> ${l2}`);
  assert.ok(Math.abs(l4 - 4.0) < 0.3, `4.0 s limit -> ${l4}`);
});

// --- Offline video runs (scripts/run_video_eval.py): state labels and recorded engine output ---

const stateFrame = (tS: number, alert: ManagedAlertState): ReplayFrame => ({
  timestampMs: tS * 1000,
  hasFace: true,
  isCalibratedFrame: true,
  closureThreshold: 0.2,
  isClosed: false,
  activeClosureMs: 0,
  perclosPct: 0,
  perclosReliable: true,
  poseZone: "CENTER",
  decisionState: DrowsinessState.NORMAL,
  alertState: alert,
  reasonCode: alert === ManagedAlertState.NORMAL ? null : "TEST",
});

test("10. State labels parse and are ignored by event / false-alarm scoring", () => {
  const lab = parseLabelsCsv("start_s,end_s,label\n0,20,EXCLUDE\n20,600,DROWSY_STATE\n");
  assert.equal(lab[1].label, "DROWSY_STATE");
  const frames: ReplayFrame[] = [];
  for (let t = 0; t <= 600; t += 0.5)
    frames.push(
      stateFrame(t, t >= 100 && t < 110 ? ManagedAlertState.WARNING : ManagedAlertState.NORMAL)
    );
  const s = scoreSession(frames, lab);
  assert.equal(s.events.length, 0);
  assert.equal(s.falseAlarms.length, 0, "alerts in a state segment are not false alarms");
  assert.equal(s.negativeSeconds, 0);
});

test("11. State scoring: onsets, time at level, first alert, within-participant comparison", () => {
  const lab = parseLabelsCsv("start_s,end_s,label\n0,100,DROWSY_STATE\n");
  const frames: ReplayFrame[] = [];
  for (let t = 0; t < 100; t += 0.1) {
    const tt = Math.round(t * 10) / 10;
    let a = ManagedAlertState.NORMAL;
    if (tt >= 10 && tt < 20) a = ManagedAlertState.ATTENTION;
    if (tt >= 30 && tt < 35) a = ManagedAlertState.WARNING;
    if (tt >= 60 && tt < 65) a = ManagedAlertState.CRITICAL;
    frames.push(stateFrame(tt, a));
  }
  const [st] = scoreStateSegments(frames, lab);
  assert.equal(st.onsets.ATTENTION, 3);
  assert.equal(st.onsets.WARNING, 2);
  assert.ok(Math.abs((st.firstAlertS.WARNING as number) - 30) < 1e-6);
  assert.ok(
    Math.abs((st.timeAtPct.ATTENTION as number) - 20) < 0.5,
    `ATTENTION time ${st.timeAtPct.ATTENTION}`
  );
  assert.ok(
    Math.abs((st.timeAtPct.WARNING as number) - 10) < 0.5,
    `WARNING time ${st.timeAtPct.WARNING}`
  );

  const quiet = scoreStateSegments(
    [stateFrame(0, ManagedAlertState.NORMAL), stateFrame(100, ManagedAlertState.NORMAL)],
    parseLabelsCsv("start_s,end_s,label\n0,101,ALERT_STATE\n")
  );
  const agg = aggregateStates([
    { participant: "P1", states: [st] },
    { participant: "P1", states: quiet },
  ]);
  const drowsyVsAlert = agg.pairwise.find(
    (p) => p.higher === "DROWSY_STATE" && p.lower === "ALERT_STATE" && p.level === "WARNING"
  );
  assert.ok(drowsyVsAlert);
  assert.equal(drowsyVsAlert.participants, 1);
  assert.equal(drowsyVsAlert.higherWins, 1);
  assert.equal(agg.byState.find((s) => s.label === "DROWSY_STATE")?.segmentsAlerted.WARNING, 1);
});

test("12. Recorded engine output: frames mirror the recording; agreement with replay is reported", () => {
  const rows = session.rows.map((r) => ({ ...r }));
  assert.equal(hasRecordedAlerts(rows), false, "synthetic rows carry no alert_state");
  const replay = replaySession(rows, { sensitivity: "STANDARD", thresholdMode: "calibrated" });
  // Pretend the engine recorded exactly what the replay decided, with Python-style reason text.
  const recordedRows = rows.map((r, i) => ({
    ...r,
    alert_state: replay.frames[i].alertState,
    drowsiness_state: replay.frames[i].decisionState,
    primary_reason: replay.frames[i].reasonCode
      ? `[${replay.frames[i].reasonCode}] message (value: 1.00)`
      : null,
  }));
  assert.equal(hasRecordedAlerts(recordedRows), true);
  const rec = recordedFrames(recordedRows);
  assert.deepEqual(
    rec.frames.map((f) => f.alertState),
    replay.frames.map((f) => f.alertState)
  );
  assert.equal(
    rec.frames.find((f) => f.reasonCode)?.reasonCode,
    replay.frames.find((f) => f.reasonCode)?.reasonCode
  );

  const studySession = {
    participant: "P1",
    session: "s",
    dir: ".",
    telemetryPath: "x",
    rows: recordedRows,
    labels,
    sync,
  };
  const results = evaluateStudy([studySession], [recordedConfig(), mainConfigs()[0]]);
  assert.equal(results[0].named.id, "recorded_engine");
  const scoreRecorded = results[0].perSession[0].score;
  const scoreReplay = results[1].perSession[0].score;
  assert.deepEqual(
    scoreRecorded.events.map((e) => e.status),
    scoreReplay.events.map((e) => e.status)
  );
  const agreement = recordedReplayAgreement(results);
  assert.equal(agreement.length, 1);
  assert.equal(agreement[0].agreePct, 100);
  const report = buildReport(results, [studySession], { synthetic: true, studyRoot: "." });
  assert.ok(report.includes("Recorded engine vs. Browser AI replay"));
});

test("13. Report: dataset sources, state section and dataset limitations", () => {
  const frames: ReplayFrame[] = [];
  const rows = [];
  for (let t = 0; t <= 120; t += 0.5) {
    frames.push(stateFrame(t, ManagedAlertState.NORMAL));
    rows.push({
      timestamp_ms: t * 1000,
      face_detected: true,
      pose_zone: "CENTER",
      ear_left: 0.3,
      ear_right: 0.3,
      ear_weighted: 0.3,
      ear_compensated: 0.3,
      ear_closure_threshold: 0.2,
      alert_state: "NORMAL",
    });
  }
  const lab = parseLabelsCsv("start_s,end_s,label\n0,20,EXCLUDE\n20,121,ALERT_STATE\n");
  const manifest = {
    engine: "PYTHON",
    dataset: { name: "UTA-RLDD", clip_type: "alert" },
    calibration: { mode: "center_from_start", completed: true, center_only: true },
  };
  const s = {
    participant: "01",
    session: "alert",
    dir: ".",
    telemetryPath: "x",
    rows,
    labels: lab,
    sync: { offsetS: 0, method: "none" as const, detail: "" },
    manifest,
  };
  const results = evaluateStudy([s], [recordedConfig(), ...mainConfigs()]);
  const report = buildReport(results, [s], { synthetic: false, studyRoot: "." });
  assert.ok(report.includes("**Sources:** UTA-RLDD"));
  assert.ok(report.includes("## Real drowsiness — state level"));
  assert.ok(report.includes("UTA-RLDD states are self-reported"));
  assert.ok(!report.includes("## Main results (G2)"), "no event table without event labels");
  assert.ok(
    !report.includes("Scripted, acted events"),
    "own-study limitation omitted for dataset-only runs"
  );
  assert.ok(
    stateSegmentsCsv(results).split("\n")[1].startsWith("recorded_engine,01,alert,ALERT_STATE")
  );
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
console.log(`Evaluation Tooling Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
