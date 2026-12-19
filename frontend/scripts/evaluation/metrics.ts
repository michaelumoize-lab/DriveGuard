/**
 * DriveGuard — Evaluation metrics (G2).
 *
 * Scores a replayed session against its ground-truth labels:
 *   - Detection rate per positive event type (and per eye-closure duration bin), at two alert
 *     levels: ">= ATTENTION" (any prompt) and ">= WARNING" (a real warning).
 *   - Alert latency: first frame at the level, minus the labelled event start.
 *   - False alarms per hour: alert onsets that start inside NEGATIVE segments.
 *   - Share of negative time spent at >= WARNING.
 *
 * What the driver experiences is the managed alert state (AlertStateManager), so all scoring
 * uses `ReplayFrame.alertState`, not the raw per-frame decision.
 */

import { ManagedAlertState } from "../../lib/ai/alert-state-manager";
import {
  isNegative,
  isPositive,
  isState,
  type LabelSegment,
  NEGATIVE_LABELS,
  POSITIVE_LABELS,
  type PositiveLabel,
  STATE_LABELS,
  type StateLabel,
} from "./labels";
import type { ReplayFrame } from "./replay";

export const LEVELS = ["ATTENTION", "WARNING"] as const;
export type ScoredLevel = (typeof LEVELS)[number];

const SEVERITY: Record<ManagedAlertState, number> = {
  [ManagedAlertState.NORMAL]: 0,
  [ManagedAlertState.ATTENTION]: 1,
  [ManagedAlertState.WARNING]: 2,
  [ManagedAlertState.CRITICAL]: 3,
};
const LEVEL_SEVERITY: Record<ScoredLevel, number> = { ATTENTION: 1, WARNING: 2 };

export interface ScoringOptions {
  /** Seconds before the labelled start still accepted (label timing tolerance). Default 0.5. */
  preToleranceS: number;
  /** Seconds after the labelled end in which a response still counts. Default 2.0. */
  responseTailS: number;
  /** Seconds after a positive event during which new onsets are not false alarms. Default 5.0. */
  recoveryTailS: number;
}

export const DEFAULT_SCORING: ScoringOptions = {
  preToleranceS: 0.5,
  responseTailS: 2.0,
  recoveryTailS: 5.0,
};

export interface EventOutcome {
  label: PositiveLabel;
  startS: number;
  endS: number;
  durationS: number;
  note: string;
  /** Highest managed alert level reached in the response window. */
  maxLevel: ManagedAlertState;
  /** "PRE_ALERTED": already at >= level when the event began (excluded from the rate). */
  status: Record<ScoredLevel, "DETECTED" | "MISSED" | "PRE_ALERTED">;
  latencyS: Record<ScoredLevel, number | null>;
}

export interface FalseAlarm {
  timeS: number;
  level: ManagedAlertState;
  inLabel: string;
  reasonCode: string | null;
}

export interface SessionScore {
  events: EventOutcome[];
  falseAlarms: FalseAlarm[];
  negativeSeconds: number;
  /** Seconds of negative time at >= WARNING. */
  negativeWarningSeconds: number;
  /** Recording seconds not covered by any label. */
  unlabelledSeconds: number;
}

function severity(s: ManagedAlertState): number {
  return SEVERITY[s] ?? 0;
}

function relTimes(frames: ReplayFrame[]): number[] {
  const t0 = frames[0]?.timestampMs ?? 0;
  return frames.map((f) => (f.timestampMs - t0) / 1000);
}

/** Alert onsets: frames where the managed alert severity rises above the previous frame. */
export function alertOnsets(
  frames: ReplayFrame[]
): { timeS: number; level: ManagedAlertState; reasonCode: string | null }[] {
  const t = relTimes(frames);
  const out: { timeS: number; level: ManagedAlertState; reasonCode: string | null }[] = [];
  let prev = 0;
  for (let i = 0; i < frames.length; i++) {
    const s = severity(frames[i].alertState);
    if (s > prev && s > 0)
      out.push({ timeS: t[i], level: frames[i].alertState, reasonCode: frames[i].reasonCode });
    prev = s;
  }
  return out;
}

function labelAt(labels: LabelSegment[], tS: number): LabelSegment | null {
  for (const l of labels) if (tS >= l.startS && tS < l.endS) return l;
  return null;
}

export function scoreSession(
  frames: ReplayFrame[],
  labels: LabelSegment[],
  options: ScoringOptions = DEFAULT_SCORING
): SessionScore {
  const t = relTimes(frames);
  const sevAt = (tS: number): number => {
    // severity of the last frame at or before tS
    let lo = 0;
    let hi = t.length - 1;
    let idx = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (t[mid] <= tS) {
        idx = mid;
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return idx >= 0 ? severity(frames[idx].alertState) : 0;
  };

  // 1. Positive events
  const events: EventOutcome[] = [];
  for (const l of labels) {
    if (!isPositive(l.label)) continue;
    const winStart = l.startS - options.preToleranceS;
    const winEnd = l.endS + options.responseTailS;
    let maxSev = 0;
    let maxLevel = ManagedAlertState.NORMAL;
    const firstAt: Record<ScoredLevel, number | null> = { ATTENTION: null, WARNING: null };
    for (let i = 0; i < frames.length; i++) {
      if (t[i] < winStart || t[i] > winEnd) continue;
      const s = severity(frames[i].alertState);
      if (s > maxSev) {
        maxSev = s;
        maxLevel = frames[i].alertState;
      }
      for (const lv of LEVELS)
        if (firstAt[lv] === null && s >= LEVEL_SEVERITY[lv]) firstAt[lv] = t[i];
    }
    const before = sevAt(winStart);
    const status = {} as EventOutcome["status"];
    const latencyS = {} as EventOutcome["latencyS"];
    for (const lv of LEVELS) {
      if (before >= LEVEL_SEVERITY[lv]) {
        status[lv] = "PRE_ALERTED";
        latencyS[lv] = null;
      } else if (firstAt[lv] !== null) {
        status[lv] = "DETECTED";
        latencyS[lv] = (firstAt[lv] as number) - l.startS;
      } else {
        status[lv] = "MISSED";
        latencyS[lv] = null;
      }
    }
    events.push({
      label: l.label,
      startS: l.startS,
      endS: l.endS,
      durationS: l.endS - l.startS,
      note: l.note,
      maxLevel,
      status,
      latencyS,
    });
  }

  // 2. False alarms: onsets inside negative segments, outside recovery tails of positive events
  const positives = labels.filter((l) => isPositive(l.label));
  const inRecoveryTail = (tS: number) =>
    positives.some(
      (p) => tS >= p.startS - options.preToleranceS && tS <= p.endS + options.recoveryTailS
    );
  const falseAlarms: FalseAlarm[] = [];
  for (const o of alertOnsets(frames)) {
    const l = labelAt(labels, o.timeS);
    if (!l || !isNegative(l.label) || inRecoveryTail(o.timeS)) continue;
    falseAlarms.push({
      timeS: o.timeS,
      level: o.level,
      inLabel: l.label,
      reasonCode: o.reasonCode,
    });
  }

  // 3. Time accounting
  let negativeSeconds = 0;
  for (const l of labels) if (isNegative(l.label)) negativeSeconds += l.endS - l.startS;
  let negativeWarningSeconds = 0;
  let unlabelledSeconds = 0;
  for (let i = 1; i < frames.length; i++) {
    const dt = Math.min(t[i] - t[i - 1], 0.5); // ignore long recording gaps
    const l = labelAt(labels, t[i - 1]);
    if (!l) unlabelledSeconds += dt;
    else if (isNegative(l.label) && severity(frames[i - 1].alertState) >= 2)
      negativeWarningSeconds += dt;
  }

  return { events, falseAlarms, negativeSeconds, negativeWarningSeconds, unlabelledSeconds };
}

// ---------------------------------------------------------------------------
// Aggregation across sessions
// ---------------------------------------------------------------------------

export interface RateSummary {
  detected: number;
  eligible: number;
  preAlerted: number;
  rate: number | null;
  medianLatencyS: number | null;
  p90LatencyS: number | null;
}

export interface AggregateScore {
  sessions: number;
  negativeHours: number;
  falseAlarmsPerHour: Record<ScoredLevel, number | null>;
  falseAlarmCounts: Record<ScoredLevel, number>;
  negativeWarningPct: number | null;
  byType: Record<PositiveLabel, Record<ScoredLevel, RateSummary>>;
  /** EYE_CLOSURE detection by nominal duration bin (seconds). */
  closureByDuration: { binS: number; summary: Record<ScoredLevel, RateSummary> }[];
  falseAlarmReasons: Record<string, number>;
}

/** Nominal closure-duration bins used by the protocol (0.5, 1, 1.5, 2, 3, 4 s). */
export const CLOSURE_BINS_S = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0];

export function closureBin(durationS: number): number {
  let best = CLOSURE_BINS_S[0];
  for (const b of CLOSURE_BINS_S)
    if (Math.abs(b - durationS) < Math.abs(best - durationS)) best = b;
  return best;
}

function quantile(values: number[], q: number): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

function summarise(events: EventOutcome[], lv: ScoredLevel): RateSummary {
  const detected = events.filter((e) => e.status[lv] === "DETECTED");
  const preAlerted = events.filter((e) => e.status[lv] === "PRE_ALERTED").length;
  const eligible = events.length - preAlerted;
  const lat = detected.map((e) => e.latencyS[lv] as number);
  return {
    detected: detected.length,
    eligible,
    preAlerted,
    rate: eligible > 0 ? detected.length / eligible : null,
    medianLatencyS: quantile(lat, 0.5),
    p90LatencyS: quantile(lat, 0.9),
  };
}

export function aggregate(scores: SessionScore[]): AggregateScore {
  const events = scores.flatMap((s) => s.events);
  const fas = scores.flatMap((s) => s.falseAlarms);
  const negSec = scores.reduce((a, s) => a + s.negativeSeconds, 0);
  const negWarnSec = scores.reduce((a, s) => a + s.negativeWarningSeconds, 0);
  const negativeHours = negSec / 3600;

  const falseAlarmCounts = {
    ATTENTION: fas.length,
    WARNING: fas.filter((f) => severity(f.level) >= 2).length,
  };
  const falseAlarmsPerHour = {
    ATTENTION: negativeHours > 0 ? falseAlarmCounts.ATTENTION / negativeHours : null,
    WARNING: negativeHours > 0 ? falseAlarmCounts.WARNING / negativeHours : null,
  };

  const byType = {} as AggregateScore["byType"];
  for (const label of POSITIVE_LABELS) {
    const ev = events.filter((e) => e.label === label);
    byType[label] = { ATTENTION: summarise(ev, "ATTENTION"), WARNING: summarise(ev, "WARNING") };
  }

  const closures = events.filter((e) => e.label === "EYE_CLOSURE");
  const closureByDuration = CLOSURE_BINS_S.map((binS) => {
    const ev = closures.filter((e) => closureBin(e.durationS) === binS);
    return {
      binS,
      summary: { ATTENTION: summarise(ev, "ATTENTION"), WARNING: summarise(ev, "WARNING") },
    };
  }).filter((b) => b.summary.ATTENTION.eligible + b.summary.ATTENTION.preAlerted > 0);

  const falseAlarmReasons: Record<string, number> = {};
  for (const f of fas) {
    const k = f.reasonCode ?? "UNKNOWN";
    falseAlarmReasons[k] = (falseAlarmReasons[k] ?? 0) + 1;
  }

  return {
    sessions: scores.length,
    negativeHours,
    falseAlarmsPerHour,
    falseAlarmCounts,
    negativeWarningPct: negSec > 0 ? (100 * negWarnSec) / negSec : null,
    byType,
    closureByDuration,
    falseAlarmReasons,
  };
}

// ---------------------------------------------------------------------------
// State-level scoring (whole segments labelled by driver condition, e.g. UTA-RLDD)
// ---------------------------------------------------------------------------

export interface StateSegmentScore {
  label: StateLabel;
  startS: number;
  seconds: number;
  /** Alert onsets that rise through the level inside the segment. */
  onsets: Record<ScoredLevel, number>;
  /** Share of the segment's time spent at >= level (%). */
  timeAtPct: Record<ScoredLevel, number | null>;
  /** Seconds from the segment start to the first frame at >= level. */
  firstAlertS: Record<ScoredLevel, number | null>;
}

export function scoreStateSegments(
  frames: ReplayFrame[],
  labels: LabelSegment[]
): StateSegmentScore[] {
  const t = relTimes(frames);
  const out: StateSegmentScore[] = [];
  for (const l of labels) {
    if (!isState(l.label)) continue;
    const onsets: Record<ScoredLevel, number> = { ATTENTION: 0, WARNING: 0 };
    const atSeconds: Record<ScoredLevel, number> = { ATTENTION: 0, WARNING: 0 };
    const firstAlertS: Record<ScoredLevel, number | null> = { ATTENTION: null, WARNING: null };
    let prevSev: number | null = null;
    let covered = 0;
    for (let i = 0; i < frames.length; i++) {
      if (t[i] < l.startS || t[i] >= l.endS) continue;
      const sev = severity(frames[i].alertState);
      const dt = i + 1 < frames.length ? Math.min(t[i + 1] - t[i], 0.5) : 0; // ignore long recording gaps
      covered += dt;
      for (const lv of LEVELS) {
        const need = LEVEL_SEVERITY[lv];
        if (sev >= need) {
          atSeconds[lv] += dt;
          if (firstAlertS[lv] === null) firstAlertS[lv] = t[i] - l.startS;
          if (prevSev !== null && prevSev < need) onsets[lv] += 1;
        }
      }
      prevSev = sev;
    }
    out.push({
      label: l.label,
      startS: l.startS,
      seconds: covered,
      onsets,
      timeAtPct: {
        ATTENTION: covered > 0 ? (100 * atSeconds.ATTENTION) / covered : null,
        WARNING: covered > 0 ? (100 * atSeconds.WARNING) / covered : null,
      },
      firstAlertS,
    });
  }
  return out;
}

export interface StateSummary {
  label: StateLabel;
  segments: number;
  hours: number;
  alertsPerHour: Record<ScoredLevel, number | null>;
  timeAtPct: Record<ScoredLevel, number | null>;
  /** Segments with at least one frame at >= level. */
  segmentsAlerted: Record<ScoredLevel, number>;
  medianFirstAlertS: Record<ScoredLevel, number | null>;
}

export interface StatePairwise {
  /** The state expected to produce more alerts (e.g. DROWSY_STATE) ... */
  higher: StateLabel;
  /** ... compared with this one (e.g. ALERT_STATE), within the same participant. */
  lower: StateLabel;
  level: ScoredLevel;
  /** Participants with both states recorded. */
  participants: number;
  /** Participants whose alerts per hour in `higher` exceed those in `lower`. */
  higherWins: number;
  ties: number;
}

export interface StateAggregate {
  byState: StateSummary[];
  pairwise: StatePairwise[];
}

export const STATE_PAIRS: [StateLabel, StateLabel][] = [
  ["DROWSY_STATE", "ALERT_STATE"],
  ["LOW_VIGILANCE", "ALERT_STATE"],
  ["DROWSY_STATE", "LOW_VIGILANCE"],
];

export function aggregateStates(
  perSession: { participant: string; states: StateSegmentScore[] }[]
): StateAggregate {
  const all = perSession.flatMap((p) => p.states);
  const byState: StateSummary[] = [];
  for (const label of STATE_LABELS) {
    const segs = all.filter((s) => s.label === label);
    if (segs.length === 0) continue;
    const seconds = segs.reduce((a, s) => a + s.seconds, 0);
    const hours = seconds / 3600;
    const perLevel = (lv: ScoredLevel) => {
      const secondsAt = segs.reduce((a, s) => a + ((s.timeAtPct[lv] ?? 0) * s.seconds) / 100, 0);
      const firsts = segs.map((s) => s.firstAlertS[lv]).filter((x): x is number => x !== null);
      return {
        rate: hours > 0 ? segs.reduce((a, s) => a + s.onsets[lv], 0) / hours : null,
        pct: seconds > 0 ? (100 * secondsAt) / seconds : null,
        alerted: firsts.length,
        first: quantile(firsts, 0.5),
      };
    };
    const att = perLevel("ATTENTION");
    const warn = perLevel("WARNING");
    byState.push({
      label,
      segments: segs.length,
      hours,
      alertsPerHour: { ATTENTION: att.rate, WARNING: warn.rate },
      timeAtPct: { ATTENTION: att.pct, WARNING: warn.pct },
      segmentsAlerted: { ATTENTION: att.alerted, WARNING: warn.alerted },
      medianFirstAlertS: { ATTENTION: att.first, WARNING: warn.first },
    });
  }

  // Within-participant comparison: does the more drowsy state produce more alerts per hour?
  type Totals = { onsets: Record<ScoredLevel, number>; seconds: number };
  const byParticipant = new Map<string, Map<StateLabel, Totals>>();
  for (const p of perSession) {
    const m = byParticipant.get(p.participant) ?? new Map<StateLabel, Totals>();
    for (const s of p.states) {
      const cur = m.get(s.label) ?? { onsets: { ATTENTION: 0, WARNING: 0 }, seconds: 0 };
      cur.onsets.ATTENTION += s.onsets.ATTENTION;
      cur.onsets.WARNING += s.onsets.WARNING;
      cur.seconds += s.seconds;
      m.set(s.label, cur);
    }
    byParticipant.set(p.participant, m);
  }
  const pairwise: StatePairwise[] = [];
  for (const [higher, lower] of STATE_PAIRS) {
    for (const level of LEVELS) {
      let participants = 0;
      let higherWins = 0;
      let ties = 0;
      for (const m of byParticipant.values()) {
        const hi = m.get(higher);
        const lo = m.get(lower);
        if (!hi || !lo || hi.seconds <= 0 || lo.seconds <= 0) continue;
        participants++;
        const rateHi = hi.onsets[level] / hi.seconds;
        const rateLo = lo.onsets[level] / lo.seconds;
        if (Math.abs(rateHi - rateLo) < 1e-12) ties++;
        else if (rateHi > rateLo) higherWins++;
      }
      if (participants > 0) pairwise.push({ higher, lower, level, participants, higherWins, ties });
    }
  }
  return { byState, pairwise };
}

export { NEGATIVE_LABELS, POSITIVE_LABELS, STATE_LABELS };
