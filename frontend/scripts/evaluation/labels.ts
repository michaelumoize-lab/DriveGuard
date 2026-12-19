/**
 * DriveGuard — Ground-truth labels for evaluation sessions (G2).
 *
 * One `labels.csv` per recorded session, times in seconds from the FIRST recorded frame:
 *
 *   start_s,end_s,label,note
 *   0,3,SYNC_RIGHT_MIRROR,look at the right mirror for 3 s
 *   3,60,NORMAL_DRIVING,
 *   60,62,EYE_CLOSURE,2 s closure
 *
 * Labels describe what the participant actually did (ground truth), never what the system
 * is expected to output. See docs/evaluation/EVALUATION_PROTOCOL.md.
 *
 * STATE labels describe a whole stretch of recording by the participant's condition rather than
 * a discrete event (UTA-RLDD videos: alert / low vigilance / drowsy, self-reported). They are
 * scored separately (alert rate and time at alert per state), never as events or false alarms.
 */

import fs from "node:fs";

/** Situations where NO drowsiness alert should occur. Alerts here are false alarms. */
export const NEGATIVE_LABELS = [
  "NORMAL_DRIVING",
  "MIRROR_CHECK",
  "DASHBOARD_GLANCE",
  "TALKING",
] as const;
/** Events the system should respond to. */
export const POSITIVE_LABELS = ["EYE_CLOSURE", "HEAD_NOD", "LOOK_AWAY", "YAWN"] as const;
/** Whole-segment driver condition (public datasets such as UTA-RLDD); scored per state. */
export const STATE_LABELS = ["ALERT_STATE", "LOW_VIGILANCE", "DROWSY_STATE"] as const;
/** Ignored by scoring (setup, calibration, the sync cue, anything off-script). */
export const IGNORED_LABELS = ["SYNC_RIGHT_MIRROR", "EXCLUDE"] as const;

export type NegativeLabel = (typeof NEGATIVE_LABELS)[number];
export type PositiveLabel = (typeof POSITIVE_LABELS)[number];
export type StateLabel = (typeof STATE_LABELS)[number];
export type LabelName =
  NegativeLabel | PositiveLabel | StateLabel | (typeof IGNORED_LABELS)[number];

export interface LabelSegment {
  startS: number;
  endS: number;
  label: LabelName;
  note: string;
}

const ALL_LABELS = new Set<string>([
  ...NEGATIVE_LABELS,
  ...POSITIVE_LABELS,
  ...STATE_LABELS,
  ...IGNORED_LABELS,
]);

export function isNegative(l: LabelName): l is NegativeLabel {
  return (NEGATIVE_LABELS as readonly string[]).includes(l);
}

export function isPositive(l: LabelName): l is PositiveLabel {
  return (POSITIVE_LABELS as readonly string[]).includes(l);
}

export function isState(l: LabelName): l is StateLabel {
  return (STATE_LABELS as readonly string[]).includes(l);
}

export function parseLabelsCsv(text: string, sourceName = "labels.csv"): LabelSegment[] {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));
  if (lines.length === 0) throw new Error(`${sourceName}: empty labels file`);
  const header = lines[0]
    .toLowerCase()
    .split(",")
    .map((h) => h.trim());
  const iStart = header.indexOf("start_s");
  const iEnd = header.indexOf("end_s");
  const iLabel = header.indexOf("label");
  const iNote = header.indexOf("note");
  if (iStart < 0 || iEnd < 0 || iLabel < 0) {
    throw new Error(`${sourceName}: header must contain start_s,end_s,label (got "${lines[0]}")`);
  }
  const segments: LabelSegment[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",");
    const startS = Number(cols[iStart]);
    const endS = Number(cols[iEnd]);
    const label = String(cols[iLabel] ?? "")
      .trim()
      .toUpperCase();
    if (!Number.isFinite(startS) || !Number.isFinite(endS) || endS <= startS) {
      throw new Error(`${sourceName} line ${i + 1}: invalid times "${lines[i]}"`);
    }
    if (!ALL_LABELS.has(label)) {
      throw new Error(`${sourceName} line ${i + 1}: unknown label "${label}"`);
    }
    const note = iNote >= 0 ? cols.slice(iNote).join(",").trim() : "";
    segments.push({ startS, endS, label: label as LabelName, note });
  }
  segments.sort((a, b) => a.startS - b.startS);
  for (let i = 1; i < segments.length; i++) {
    if (segments[i].startS < segments[i - 1].endS - 1e-9) {
      throw new Error(
        `${sourceName}: overlapping segments ${segments[i - 1].label} (${segments[i - 1].startS}-${segments[i - 1].endS}) and ` +
          `${segments[i].label} (${segments[i].startS}-${segments[i].endS})`
      );
    }
  }
  return segments;
}

export function loadLabels(filePath: string): LabelSegment[] {
  return parseLabelsCsv(fs.readFileSync(filePath, "utf-8"), filePath);
}

export interface SyncRow {
  timestamp_ms: number;
  face_detected: boolean;
  pose_zone?: string | null;
}

export interface SyncResult {
  /** Seconds added to every label time. */
  offsetS: number;
  method: "SYNC_RIGHT_MIRROR" | "none";
  detail: string;
}

/**
 * Align labels to the recording using the SYNC_RIGHT_MIRROR cue: the first time the recorded
 * pose zone stays RIGHT_MIRROR for >= minHoldS is taken as the true start of the cue.
 * Without a cue the labels are used as written (offset 0).
 */
export function computeSync(rows: SyncRow[], labels: LabelSegment[], minHoldS = 1.5): SyncResult {
  const cue = labels.find((l) => l.label === "SYNC_RIGHT_MIRROR");
  if (!cue || rows.length === 0) {
    return {
      offsetS: 0,
      method: "none",
      detail: "no SYNC_RIGHT_MIRROR label; label times used as written",
    };
  }
  const t0 = rows[0].timestamp_ms;
  let runStart: number | null = null;
  for (const r of rows) {
    const tS = (r.timestamp_ms - t0) / 1000;
    if (r.face_detected && r.pose_zone === "RIGHT_MIRROR") {
      if (runStart === null) runStart = tS;
      if (tS - runStart >= minHoldS) {
        const offsetS = runStart - cue.startS;
        return {
          offsetS,
          method: "SYNC_RIGHT_MIRROR",
          detail: `right-mirror cue found at ${runStart.toFixed(2)} s (label ${cue.startS} s) -> offset ${offsetS >= 0 ? "+" : ""}${offsetS.toFixed(2)} s`,
        };
      }
    } else {
      runStart = null;
    }
  }
  throw new Error(
    `SYNC_RIGHT_MIRROR label present but no RIGHT_MIRROR hold of >= ${minHoldS} s was found in the recording`
  );
}

export function shiftLabels(labels: LabelSegment[], offsetS: number): LabelSegment[] {
  return labels.map((l) => ({ ...l, startS: l.startS + offsetS, endS: l.endS + offsetS }));
}
