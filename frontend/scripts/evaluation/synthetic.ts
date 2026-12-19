/**
 * DriveGuard — Scripted session timeline + synthetic recording generator (G2 tooling).
 *
 * `standardProtocolTimeline()` is THE session script of docs/evaluation/EVALUATION_PROTOCOL.md
 * (the template labels.csv is written from it, so script and labels cannot drift apart).
 *
 * `generateSyntheticSession()` turns a timeline into recorder-format rows with idealised
 * signals. It exists to test the evaluation tooling end to end. Results on synthetic data
 * are NOT evidence about real-world performance and must never be reported as such.
 */

import { type LabelSegment, type LabelName } from "./labels";
import type { ReplayInputRow } from "./replay";

export interface TimelineStep {
  label: LabelName;
  durationS: number;
  note: string;
}

function step(label: LabelName, durationS: number, note = ""): TimelineStep {
  return { label, durationS, note };
}

/**
 * Gap after events that close the eyes. PERCLOS uses a 60 s sliding window and CRITICAL only
 * recovers once the decision is back to NORMAL, so a closure must leave the window before the
 * next event starts; otherwise the next event begins already alerted and is not independent.
 */
export const GAP_AFTER_EYE_CLOSURE_S = 65;
/** Gap after events without eye closure (look-away, talking). */
export const GAP_AFTER_OTHER_EVENT_S = 30;
/** A completed yawn holds ATTENTION for 30 s (DecisionEngine yawnCount30s), plus recovery. */
export const GAP_AFTER_YAWN_S = 40;

/**
 * Standard scripted session (~14 min). Each participant records it twice (sessions A and B), so
 * every eye-closure duration is measured twice per participant.
 */
export function standardProtocolTimeline(): TimelineStep[] {
  const s: TimelineStep[] = [];
  const gap = (sec: number) =>
    s.push(step("NORMAL_DRIVING", sec, "look at the road, blink naturally"));

  s.push(step("SYNC_RIGHT_MIRROR", 3, "sync cue: hold a look at the RIGHT mirror for 3 s"));
  gap(60);

  // Normal glances (negatives): 3 rounds of left mirror, right mirror, dashboard
  for (let round = 1; round <= 3; round++) {
    s.push(step("MIRROR_CHECK", 1.5, `left mirror glance (round ${round})`));
    gap(8);
    s.push(step("MIRROR_CHECK", 1.5, `right mirror glance (round ${round})`));
    gap(8);
    s.push(step("DASHBOARD_GLANCE", 1.5, `speedometer glance (round ${round})`));
    gap(8);
  }

  s.push(step("TALKING", 30, "talk continuously (answer questions / read aloud)"));
  gap(GAP_AFTER_OTHER_EVENT_S);

  // Eye closures (positives), one of each nominal duration per session
  for (const d of [0.5, 1.0, 1.5, 2.0, 3.0]) {
    s.push(step("EYE_CLOSURE", d, `close both eyes for ${d} s`));
    gap(GAP_AFTER_EYE_CLOSURE_S);
  }

  for (let rep = 1; rep <= 2; rep++) {
    s.push(step("HEAD_NOD", 1.5, `slow nod down with eyes closed, then recover (rep ${rep})`));
    gap(GAP_AFTER_EYE_CLOSURE_S);
  }

  for (let rep = 1; rep <= 2; rep++) {
    s.push(
      step("LOOK_AWAY", 5, `look down at the phone / passenger footwell for 5 s (rep ${rep})`)
    );
    gap(GAP_AFTER_OTHER_EVENT_S);
  }

  for (let rep = 1; rep <= 2; rep++) {
    s.push(step("YAWN", 4, `yawn (rep ${rep})`));
    gap(GAP_AFTER_YAWN_S);
  }

  return s;
}

export function timelineToLabels(timeline: TimelineStep[], startS = 0): LabelSegment[] {
  const out: LabelSegment[] = [];
  let t = startS;
  for (const st of timeline) {
    out.push({ startS: round3(t), endS: round3(t + st.durationS), label: st.label, note: st.note });
    t += st.durationS;
  }
  return out;
}

export function labelsToCsv(labels: LabelSegment[]): string {
  const lines = ["start_s,end_s,label,note"];
  for (const l of labels)
    lines.push(`${l.startS},${l.endS},${l.label},${l.note.replace(/,/g, ";")}`);
  return lines.join("\n") + "\n";
}

function round3(x: number): number {
  return Math.round(x * 1000) / 1000;
}

/** Small deterministic PRNG (mulberry32) so synthetic sessions are reproducible. */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SyntheticOptions {
  fps: number;
  seed: number;
  openEar: number;
  /** Natural blink every ~N seconds. */
  blinkIntervalS: number;
  /** Seconds of unlabelled lead-in before the timeline starts (tests the sync cue). */
  leadInS: number;
  /** Write the reopen / P80 columns (false simulates an older recording). */
  includeReplayColumns: boolean;
}

export const DEFAULT_SYNTHETIC: SyntheticOptions = {
  fps: 15,
  seed: 7,
  openEar: 0.3,
  blinkIntervalS: 4,
  leadInS: 2.4,
  includeReplayColumns: true,
};

const ZONE_THRESHOLDS: Record<string, number> = {
  CENTER: 0.21,
  LEFT_MIRROR: 0.195,
  RIGHT_MIRROR: 0.195,
  DASHBOARD: 0.185,
  OUT_OF_BOUNDS: 0.21,
};

/**
 * Generate recorder-format rows for `timeline`, plus the labels as they would be written by hand
 * (times relative to the timeline start, i.e. WITHOUT the lead-in; the sync cue recovers it).
 */
export function generateSyntheticSession(
  timeline: TimelineStep[],
  opts: Partial<SyntheticOptions> = {}
): { rows: ReplayInputRow[]; labels: LabelSegment[] } {
  const o = { ...DEFAULT_SYNTHETIC, ...opts };
  const rand = rng(o.seed);
  const labels = timelineToLabels(timeline);
  const totalS = o.leadInS + (labels.length ? labels[labels.length - 1].endS : 0);
  const rows: ReplayInputRow[] = [];
  const p80 = o.openEar * (1 - 0.8 * 0.75);
  const t0Ms = 1_700_000_000_000;
  let nextBlinkS = 1.5;

  const segAt = (tS: number): LabelSegment | null => {
    const tl = tS - o.leadInS;
    for (const l of labels) if (tl >= l.startS && tl < l.endS) return l;
    return null;
  };

  for (let tS = 0; tS < totalS; tS += 1 / o.fps) {
    const jitter = (rand() - 0.5) * 0.012;
    const ts = t0Ms + (tS + jitter) * 1000;
    const seg = segAt(tS);
    const label = seg?.label ?? "NORMAL_DRIVING";
    const inSeg = seg ? tS - o.leadInS - seg.startS : 0;
    const segDur = seg ? seg.endS - seg.startS : 0;

    let ear = o.openEar + (rand() - 0.5) * 0.016;
    let relPitch = (rand() - 0.5) * 2;
    let relYaw = (rand() - 0.5) * 2;
    let zone = "CENTER";
    let mar = 0.08 + rand() * 0.04;

    // natural blinks (~150 ms) during negative / unlabelled time
    if (label === "NORMAL_DRIVING" || label === "TALKING" || label === "EXCLUDE") {
      if (tS >= nextBlinkS && tS < nextBlinkS + 0.15) ear = 0.08 + rand() * 0.02;
      if (tS >= nextBlinkS + 0.15) nextBlinkS = tS + o.blinkIntervalS * (0.7 + rand() * 0.6);
    }

    switch (label) {
      case "SYNC_RIGHT_MIRROR":
        relYaw = -28;
        zone = "RIGHT_MIRROR";
        break;
      case "MIRROR_CHECK": {
        const left = (seg?.note ?? "").includes("left");
        relYaw = left ? 26 : -26;
        zone = left ? "LEFT_MIRROR" : "RIGHT_MIRROR";
        ear = o.openEar * 0.93 + (rand() - 0.5) * 0.016;
        break;
      }
      case "DASHBOARD_GLANCE":
        relPitch = -16;
        zone = "DASHBOARD";
        ear = o.openEar * 0.88 + (rand() - 0.5) * 0.016;
        break;
      case "TALKING":
        mar = 0.25 + 0.2 * Math.abs(Math.sin(2 * Math.PI * 4 * tS));
        break;
      case "EYE_CLOSURE":
        ear = 0.07 + rand() * 0.02;
        break;
      case "HEAD_NOD":
        relPitch = -26;
        zone = "DASHBOARD";
        ear = 0.07 + rand() * 0.02;
        break;
      case "LOOK_AWAY":
        relPitch = -30;
        relYaw = -35;
        zone = "OUT_OF_BOUNDS";
        break;
      case "YAWN": {
        const ramp = Math.min(1, inSeg / 0.8, (segDur - inSeg) / 0.8);
        mar = 0.1 + 0.75 * Math.max(0, ramp);
        if (ramp > 0.6) ear = o.openEar * 0.78; // eyes narrow but stay above the closure threshold
        break;
      }
      default:
        break;
    }

    const thr = ZONE_THRESHOLDS[zone] ?? 0.21;
    const row: ReplayInputRow = {
      timestamp_ms: Math.round(ts * 100) / 100,
      face_detected: true,
      presence_confidence: 0.96,
      pose_zone: zone,
      pitch_deg: relPitch - 4,
      yaw_deg: relYaw + 1,
      roll_deg: 0,
      rel_pitch_deg: relPitch,
      rel_yaw_deg: relYaw,
      rel_roll_deg: 0,
      ear_left: ear + (rand() - 0.5) * 0.006,
      ear_right: ear + (rand() - 0.5) * 0.006,
      ear_weighted: ear,
      ear_compensated: ear,
      ear_closure_threshold: thr,
      is_geometric_valid: true,
      mar,
      luminance: 125,
      blur_variance: 180,
    };
    if (o.includeReplayColumns) {
      row.ear_reopen_threshold = thr + 0.035;
      row.perclos_threshold = Math.min(thr, p80);
    }
    rows.push(row);
  }
  return { rows, labels };
}
