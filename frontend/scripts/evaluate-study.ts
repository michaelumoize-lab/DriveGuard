/**
 * DriveGuard — Evaluation study runner (G2 evaluation + G11 threshold sensitivity).
 *
 * Replays every labelled session in a study folder through the Browser AI decision pipeline
 * (scripts/evaluation/replay.ts) under several configurations and scores it against the
 * ground-truth labels (scripts/evaluation/metrics.ts).
 *
 * Study folder layout (one folder per recorded session, anywhere below the study root):
 *
 *   <study>/P01/session_A/telemetry.csv     (Python launcher recording, or telemetry.jsonl)
 *   <study>/P01/session_A/labels.csv
 *   <study>/P02/session_A/browser_export.jsonl   (Browser AI "Export .jsonl")
 *   <study>/P02/session_A/labels.csv
 *
 * The first folder level below the study root is the participant id.
 *
 * Usage (from frontend/):
 *   npx tsx scripts/evaluate-study.ts --study ../data/evaluation/study --out ../data/evaluation/results
 *   npx tsx scripts/evaluate-study.ts --study ... --sweep          # add the G11 threshold sweep
 *   npx tsx scripts/evaluate-study.ts --write-template ../docs/evaluation/labels_template.csv
 *   npx tsx scripts/evaluate-study.ts --write-script ../docs/evaluation/SESSION_SCRIPT.md
 *   npx tsx scripts/evaluate-study.ts --synthetic-demo --out <dir> # tooling demo, NOT evidence
 *
 * Read docs/evaluation/EVALUATION_PROTOCOL.md before collecting data.
 */

import fs from "node:fs";
import path from "node:path";

import { loadTelemetryFile } from "./analyze-browser-recording";
import { computeSync, LabelSegment, loadLabels, POSITIVE_LABELS, shiftLabels, SyncResult } from "./evaluation/labels";
import { aggregate, AggregateScore, RateSummary, scoreSession, SessionScore } from "./evaluation/metrics";
import { replaySession, ReplayConfig, ReplayInputRow } from "./evaluation/replay";
import {
  generateSyntheticSession,
  labelsToCsv,
  standardProtocolTimeline,
  timelineToLabels,
} from "./evaluation/synthetic";

// ---------------------------------------------------------------------------
// Configurations
// ---------------------------------------------------------------------------

export interface NamedConfig {
  id: string;
  group: "main" | "sweep";
  description: string;
  config: ReplayConfig;
}

export function mainConfigs(): NamedConfig[] {
  return [
    { id: "calibrated_STANDARD", group: "main", description: "Personalised thresholds, STANDARD preset (default)", config: { sensitivity: "STANDARD", thresholdMode: "calibrated" } },
    { id: "calibrated_RELAXED", group: "main", description: "Personalised thresholds, RELAXED preset", config: { sensitivity: "RELAXED", thresholdMode: "calibrated" } },
    { id: "calibrated_HIGH", group: "main", description: "Personalised thresholds, HIGH preset", config: { sensitivity: "HIGH", thresholdMode: "calibrated" } },
    { id: "fixed0.20_STANDARD", group: "main", description: "Non-personalised baseline: fixed EAR 0.20, no P80, STANDARD preset", config: { sensitivity: "STANDARD", thresholdMode: "fixed", fixedClosureThreshold: 0.2 } },
  ];
}

/** G11: vary one parameter at a time around the STANDARD default. */
export function sweepConfigs(): NamedConfig[] {
  const out: NamedConfig[] = [];
  for (const scale of [0.85, 0.9, 0.95, 1.05, 1.1, 1.15]) {
    out.push({
      id: `thrScale${scale.toFixed(2)}`,
      group: "sweep",
      description: `Personalised closure threshold x${scale.toFixed(2)}`,
      config: { sensitivity: "STANDARD", thresholdMode: "calibrated", closureThresholdScale: scale },
    });
  }
  for (const ms of [1000, 1250, 1750, 2000]) {
    out.push({
      id: `sustained${ms}ms`,
      group: "sweep",
      description: `CRITICAL sustained-closure limit ${ms} ms (default 1500)`,
      config: { sensitivity: "STANDARD", thresholdMode: "calibrated", decisionOverrides: { sustainedClosureThresholdMs: ms } },
    });
  }
  // Look-away (off-road head orientation) limit; research links glances > 2 s to higher crash risk.
  // The mirror-zone limit stays at its preset value (5000 ms) or this limit, whichever is longer.
  for (const ms of [2000, 2500, 3000, 4000]) {
    out.push({
      id: `lookAway${ms}ms`,
      group: "sweep",
      description: `Look-away warning limit ${(ms / 1000).toFixed(1)} s (default 3.5)`,
      config: { sensitivity: "STANDARD", thresholdMode: "calibrated", decisionOverrides: { offRoadDistractionLimitMs: ms } },
    });
  }
  for (const thr of [0.16, 0.18, 0.22, 0.24]) {
    out.push({
      id: `fixed${thr.toFixed(2)}`,
      group: "sweep",
      description: `Fixed EAR threshold ${thr.toFixed(2)} (non-personalised)`,
      config: { sensitivity: "STANDARD", thresholdMode: "fixed", fixedClosureThreshold: thr },
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Session discovery & loading
// ---------------------------------------------------------------------------

export interface StudySession {
  participant: string;
  session: string;
  dir: string;
  telemetryPath: string;
  rows: ReplayInputRow[];
  labels: LabelSegment[];
  sync: SyncResult;
}

function findTelemetry(dir: string): string | null {
  for (const name of ["telemetry.jsonl", "telemetry.csv"]) {
    const p = path.join(dir, name);
    if (fs.existsSync(p)) return p;
  }
  const jsonl = fs.readdirSync(dir).filter((f) => f.toLowerCase().endsWith(".jsonl"));
  if (jsonl.length === 1) return path.join(dir, jsonl[0]);
  if (jsonl.length > 1) throw new Error(`${dir}: several .jsonl files; keep one recording per session folder`);
  return null;
}

export function discoverSessions(studyRoot: string): StudySession[] {
  if (!fs.existsSync(studyRoot)) throw new Error(`Study folder not found: ${studyRoot}`);
  const out: StudySession[] = [];
  const walk = (dir: string) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    if (entries.some((e) => e.isFile() && e.name.toLowerCase() === "labels.csv")) {
      const telemetryPath = findTelemetry(dir);
      if (!telemetryPath) throw new Error(`${dir}: labels.csv found but no telemetry recording`);
      const rel = path.relative(studyRoot, dir).split(path.sep);
      const { rows } = loadTelemetryFile(telemetryPath);
      if (rows.length === 0) throw new Error(`${telemetryPath}: no telemetry rows`);
      const labels = loadLabels(path.join(dir, "labels.csv"));
      const sync = computeSync(rows, labels);
      out.push({
        participant: rel[0] || path.basename(dir),
        session: rel.slice(1).join("/") || path.basename(dir),
        dir,
        telemetryPath,
        rows: rows as unknown as ReplayInputRow[],
        labels: shiftLabels(labels, sync.offsetS),
        sync,
      });
      return;
    }
    for (const e of entries) if (e.isDirectory()) walk(path.join(dir, e.name));
  };
  walk(studyRoot);
  out.sort((a, b) => (a.participant + a.session).localeCompare(b.participant + b.session));
  return out;
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

export interface ConfigResult {
  named: NamedConfig;
  perSession: { session: StudySession; score: SessionScore; uncalibratedFrames: number; perclosLineSource: string }[];
  aggregate: AggregateScore;
}

export function evaluateStudy(sessions: StudySession[], configs: NamedConfig[]): ConfigResult[] {
  return configs.map((named) => {
    const perSession = sessions.map((session) => {
      const replay = replaySession(session.rows, named.config);
      return {
        session,
        score: scoreSession(replay.frames, session.labels),
        uncalibratedFrames: replay.uncalibratedFrames,
        perclosLineSource: replay.perclosLineSource,
      };
    });
    return { named, perSession, aggregate: aggregate(perSession.map((p) => p.score)) };
  });
}

/** Wilson score 95 % interval for a binomial proportion. */
export function wilson95(k: number, n: number): [number, number] | null {
  if (n <= 0) return null;
  const z = 1.959964;
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

const pct = (x: number | null) => (x === null ? "—" : `${(100 * x).toFixed(0)} %`);
const sec = (x: number | null) => (x === null ? "—" : `${x.toFixed(2)} s`);
const f1 = (x: number | null) => (x === null ? "—" : x.toFixed(1));

function rateCell(r: RateSummary): string {
  if (r.eligible === 0) return r.preAlerted > 0 ? `— (${r.preAlerted} pre-alerted)` : "—";
  const ci = wilson95(r.detected, r.eligible);
  const ciTxt = ci ? ` [${(100 * ci[0]).toFixed(0)}–${(100 * ci[1]).toFixed(0)}]` : "";
  return `${r.detected}/${r.eligible} = ${pct(r.rate)}${ciTxt}`;
}

function csvEscape(v: unknown): string {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function summaryCsv(results: ConfigResult[]): string {
  const header = ["config", "group", "sessions", "negative_hours", "fa_per_hour_attention", "fa_per_hour_warning", "negative_time_at_warning_pct"];
  for (const t of POSITIVE_LABELS) {
    for (const lv of ["ATTENTION", "WARNING"]) header.push(`${t}_${lv}_detected`, `${t}_${lv}_eligible`, `${t}_${lv}_median_latency_s`);
  }
  const lines = [header.join(",")];
  for (const r of results) {
    const a = r.aggregate;
    const row: unknown[] = [r.named.id, r.named.group, a.sessions, a.negativeHours.toFixed(4), a.falseAlarmsPerHour.ATTENTION?.toFixed(3) ?? "", a.falseAlarmsPerHour.WARNING?.toFixed(3) ?? "", a.negativeWarningPct?.toFixed(3) ?? ""];
    for (const t of POSITIVE_LABELS) {
      for (const lv of ["ATTENTION", "WARNING"] as const) {
        const s = a.byType[t][lv];
        row.push(s.detected, s.eligible, s.medianLatencyS?.toFixed(3) ?? "");
      }
    }
    lines.push(row.map(csvEscape).join(","));
  }
  return lines.join("\n") + "\n";
}

export function eventsCsv(results: ConfigResult[]): string {
  const lines = ["config,participant,session,label,start_s,duration_s,note,max_level,attention_status,attention_latency_s,warning_status,warning_latency_s"];
  for (const r of results) {
    for (const p of r.perSession) {
      for (const e of p.score.events) {
        lines.push(
          [r.named.id, p.session.participant, p.session.session, e.label, e.startS.toFixed(2), e.durationS.toFixed(2), e.note, e.maxLevel, e.status.ATTENTION, e.latencyS.ATTENTION?.toFixed(3) ?? "", e.status.WARNING, e.latencyS.WARNING?.toFixed(3) ?? ""]
            .map(csvEscape)
            .join(",")
        );
      }
    }
  }
  return lines.join("\n") + "\n";
}

export function falseAlarmsCsv(results: ConfigResult[]): string {
  const lines = ["config,participant,session,time_s,level,during_label,reason_code"];
  for (const r of results) {
    for (const p of r.perSession) {
      for (const f of p.score.falseAlarms) {
        lines.push([r.named.id, p.session.participant, p.session.session, f.timeS.toFixed(2), f.level, f.inLabel, f.reasonCode ?? ""].map(csvEscape).join(","));
      }
    }
  }
  return lines.join("\n") + "\n";
}

export function buildReport(results: ConfigResult[], sessions: StudySession[], opts: { synthetic: boolean; studyRoot: string }): string {
  const L: string[] = [];
  L.push(`# DriveGuard — Evaluation Results${opts.synthetic ? " (SYNTHETIC DEMO — NOT EVIDENCE)" : ""}`);
  L.push("");
  if (opts.synthetic) {
    L.push("> **These numbers come from generated, idealised signals.** They only show that the evaluation");
    L.push("> tooling works end to end. They say nothing about real-world performance and must not be reported.");
    L.push("");
  }
  L.push(`Generated ${new Date().toISOString()} from \`${opts.studyRoot}\`.`);
  L.push("");
  const participants = new Set(sessions.map((s) => s.participant));
  const totalH = sessions.reduce((a, s) => a + (s.rows[s.rows.length - 1].timestamp_ms - s.rows[0].timestamp_ms) / 3.6e6, 0);
  L.push(`**Data:** ${sessions.length} session(s), ${participants.size} participant(s), ${totalH.toFixed(2)} h recorded.`);
  L.push("");
  L.push("**Method:** each recording is replayed frame by frame through the Browser AI decision pipeline");
  L.push("(feature-level replay; see `frontend/scripts/evaluation/replay.ts`). Detection: the managed alert");
  L.push("reaches the level within [start − 0.5 s, end + 2 s] of a labelled event. Events that start while the");
  L.push("alert is already at that level are *pre-alerted* and excluded from the rate. False alarms: alert");
  L.push("onsets inside normal-driving, mirror, dashboard or talking segments (5 s after an event excluded).");
  L.push("Brackets are Wilson 95 % confidence intervals.");
  L.push("");

  L.push("## Sessions");
  L.push("");
  L.push("| Participant | Session | Duration | Label sync | Frames without calibration | P80 line |");
  L.push("|---|---|---|---|---|---|");
  const main = results.find((r) => r.named.id === "calibrated_STANDARD") ?? results[0];
  for (const s of sessions) {
    const p = main.perSession.find((x) => x.session === s);
    const dur = (s.rows[s.rows.length - 1].timestamp_ms - s.rows[0].timestamp_ms) / 60000;
    L.push(`| ${s.participant} | ${s.session} | ${dur.toFixed(1)} min | ${s.sync.method === "none" ? "none" : `${s.sync.offsetS >= 0 ? "+" : ""}${s.sync.offsetS.toFixed(2)} s`} | ${p?.uncalibratedFrames ?? 0} | ${p?.perclosLineSource ?? "—"} |`);
  }
  L.push("");

  const table = (rs: ConfigResult[]) => {
    L.push("| Configuration | False alarms / h (≥ ATTENTION) | False alarms / h (≥ WARNING) | Eye closure ≥ ATTENTION | Eye closure ≥ WARNING | Head nod ≥ WARNING | Look-away ≥ WARNING | Yawn ≥ ATTENTION |");
    L.push("|---|---|---|---|---|---|---|---|");
    for (const r of rs) {
      const a = r.aggregate;
      L.push(`| ${r.named.description} | ${f1(a.falseAlarmsPerHour.ATTENTION)} (${a.falseAlarmCounts.ATTENTION}) | ${f1(a.falseAlarmsPerHour.WARNING)} (${a.falseAlarmCounts.WARNING}) | ${rateCell(a.byType.EYE_CLOSURE.ATTENTION)} | ${rateCell(a.byType.EYE_CLOSURE.WARNING)} | ${rateCell(a.byType.HEAD_NOD.WARNING)} | ${rateCell(a.byType.LOOK_AWAY.WARNING)} | ${rateCell(a.byType.YAWN.ATTENTION)} |`);
    }
    L.push("");
  };

  L.push("## Main results (G2)");
  L.push("");
  table(results.filter((r) => r.named.group === "main"));
  L.push(`Negative (normal-driving) time scored: ${(main.aggregate.negativeHours * 60).toFixed(1)} min.`);
  L.push("");

  L.push("### Eye closure by duration — default configuration");
  L.push("");
  L.push("| Nominal duration | ≥ ATTENTION | median delay | ≥ WARNING | median delay |");
  L.push("|---|---|---|---|---|");
  for (const b of main.aggregate.closureByDuration) {
    L.push(`| ${b.binS} s | ${rateCell(b.summary.ATTENTION)} | ${sec(b.summary.ATTENTION.medianLatencyS)} | ${rateCell(b.summary.WARNING)} | ${sec(b.summary.WARNING.medianLatencyS)} |`);
  }
  L.push("");

  L.push("### Alert delay — default configuration");
  L.push("");
  L.push("| Event | Median delay to ≥ ATTENTION | 90th pct | Median delay to ≥ WARNING | 90th pct |");
  L.push("|---|---|---|---|---|");
  for (const t of POSITIVE_LABELS) {
    const s = main.aggregate.byType[t];
    L.push(`| ${t} | ${sec(s.ATTENTION.medianLatencyS)} | ${sec(s.ATTENTION.p90LatencyS)} | ${sec(s.WARNING.medianLatencyS)} | ${sec(s.WARNING.p90LatencyS)} |`);
  }
  L.push("");

  L.push("### False-alarm causes — default configuration");
  L.push("");
  const reasons = Object.entries(main.aggregate.falseAlarmReasons).sort((a, b) => b[1] - a[1]);
  if (reasons.length === 0) L.push("No false alarms.");
  else {
    L.push("| Rule | Count |");
    L.push("|---|---|");
    for (const [k, v] of reasons) L.push(`| ${k} | ${v} |`);
  }
  L.push("");

  if (participants.size > 1) {
    L.push("### Per participant — default configuration");
    L.push("");
    L.push("| Participant | False alarms (≥ WARNING) | Eye closures ≥ ATTENTION | Eye closures ≥ WARNING |");
    L.push("|---|---|---|---|");
    for (const pid of [...participants].sort()) {
      const agg = aggregate(main.perSession.filter((p) => p.session.participant === pid).map((p) => p.score));
      L.push(`| ${pid} | ${agg.falseAlarmCounts.WARNING} | ${rateCell(agg.byType.EYE_CLOSURE.ATTENTION)} | ${rateCell(agg.byType.EYE_CLOSURE.WARNING)} |`);
    }
    L.push("");
  }

  const sweep = results.filter((r) => r.named.group === "sweep");
  if (sweep.length > 0) {
    L.push("## Threshold sensitivity (G11)");
    L.push("");
    L.push("One parameter changed at a time around the default (personalised thresholds, STANDARD).");
    L.push("");
    table([main, ...sweep]);
  }

  L.push("## Limitations of this analysis");
  L.push("");
  L.push("- Scripted, acted events (deliberate closures, forced yawns) are not real drowsiness. The results show how the");
  L.push("  system responds to the *signs* it is designed to detect, not its accuracy on genuinely drowsy drivers.");
  L.push("- Feature-level replay: EAR, head pose and MAR are taken from the recording, so landmark-detection errors are");
  L.push("  included as recorded, but configurations cannot change the landmark stage.");
  L.push("- Label times come from the session script (aligned with the right-mirror cue) and may be off by a fraction");
  L.push("  of a second; the 0.5 s tolerance absorbs most of this.");
  L.push("");
  return L.join("\n");
}

export function writeOutputs(outDir: string, results: ConfigResult[], sessions: StudySession[], opts: { synthetic: boolean; studyRoot: string }): void {
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, "report.md"), buildReport(results, sessions, opts), "utf-8");
  fs.writeFileSync(path.join(outDir, "summary.csv"), summaryCsv(results), "utf-8");
  fs.writeFileSync(path.join(outDir, "events.csv"), eventsCsv(results), "utf-8");
  fs.writeFileSync(path.join(outDir, "false_alarms.csv"), falseAlarmsCsv(results), "utf-8");
}

/** Printable operator script (mm:ss cues) generated from the same timeline as the label template. */
export function sessionScriptMarkdown(): string {
  const labels = timelineToLabels(standardProtocolTimeline());
  const mmss = (t: number) => `${String(Math.floor(t / 60)).padStart(2, "0")}:${(t % 60).toFixed(1).padStart(4, "0")}`;
  const L: string[] = [];
  L.push("# DriveGuard — Evaluation Session Script");
  L.push("");
  L.push("Generated from `frontend/scripts/evaluation/synthetic.ts` (`standardProtocolTimeline`). Do not edit by hand:");
  L.push("regenerate with `npx tsx scripts/evaluate-study.ts --write-script ../docs/evaluation/SESSION_SCRIPT.md`.");
  L.push("");
  L.push("**Stationary setting only (parked car or desk). Never perform this script while driving.**");
  L.push("");
  L.push("Start the stopwatch at the moment recording starts. Give each cue at the time shown; the participant holds");
  L.push("the action until the next cue. The same times are in `labels_template.csv`.");
  L.push("");
  const total = labels[labels.length - 1].endS;
  L.push(`Total: ${mmss(total)} (about ${Math.round(total / 60)} min).`);
  L.push("");
  L.push("| # | Time | Until | Action | Say / do |");
  L.push("|---|---|---|---|---|");
  labels.forEach((l, i) => {
    L.push(`| ${i + 1} | ${mmss(l.startS)} | ${mmss(l.endS)} | ${l.label} | ${l.note} |`);
  });
  L.push("");
  return L.join("\n");
}

/** Write N synthetic sessions (study layout) for the tooling demo. */
export function writeSyntheticStudy(root: string, participants = 3): void {
  const timeline = standardProtocolTimeline();
  for (let p = 1; p <= participants; p++) {
    for (const s of ["A", "B"]) {
      const dir = path.join(root, `SYN${String(p).padStart(2, "0")}`, `session_${s}`);
      fs.mkdirSync(dir, { recursive: true });
      const { rows, labels } = generateSyntheticSession(timeline, {
        seed: p * 101 + s.charCodeAt(0),
        openEar: 0.27 + 0.02 * p,
        leadInS: 1.5 + p * 0.7,
      });
      fs.writeFileSync(path.join(dir, "telemetry.jsonl"), rows.map((r) => JSON.stringify(r)).join("\n") + "\n", "utf-8");
      fs.writeFileSync(path.join(dir, "labels.csv"), labelsToCsv(labels), "utf-8");
    }
  }
}

function main(): void {
  const args = process.argv.slice(2);
  const get = (flag: string) => {
    const i = args.indexOf(flag);
    return i >= 0 && args[i + 1] && !args[i + 1].startsWith("--") ? args[i + 1] : null;
  };
  const repoRoot = path.resolve(__dirname, "../..");

  const template = get("--write-template");
  if (template) {
    const out = path.resolve(process.cwd(), template);
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.writeFileSync(out, labelsToCsv(timelineToLabels(standardProtocolTimeline())), "utf-8");
    console.log(`[OK] Label template written to ${out}`);
    return;
  }

  const script = get("--write-script");
  if (script) {
    const out = path.resolve(process.cwd(), script);
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.writeFileSync(out, sessionScriptMarkdown(), "utf-8");
    console.log(`[OK] Session script written to ${out}`);
    return;
  }

  const synthetic = args.includes("--synthetic-demo");
  const outDir = path.resolve(process.cwd(), get("--out") ?? path.join(repoRoot, "data", "evaluation", synthetic ? "synthetic_demo" : "results"));
  let studyRoot = get("--study") ? path.resolve(process.cwd(), get("--study") as string) : path.join(repoRoot, "data", "evaluation", "study");
  if (synthetic) {
    studyRoot = path.join(outDir, "study");
    fs.rmSync(studyRoot, { recursive: true, force: true });
    writeSyntheticStudy(studyRoot);
  }

  const sessions = discoverSessions(studyRoot);
  if (sessions.length === 0) {
    throw new Error(`No labelled sessions under ${studyRoot} (each session folder needs labels.csv + a recording)`);
  }
  const configs = [...mainConfigs(), ...(args.includes("--sweep") ? sweepConfigs() : [])];
  console.log(`[*] ${sessions.length} session(s), ${configs.length} configuration(s)`);
  for (const s of sessions) console.log(`    ${s.participant}/${s.session}: ${s.rows.length} frames, sync ${s.sync.detail}`);

  const results = evaluateStudy(sessions, configs);
  writeOutputs(outDir, results, sessions, { synthetic, studyRoot });
  console.log(`[OK] Results written to ${outDir} (report.md, summary.csv, events.csv, false_alarms.csv)`);
}

if (require.main === module) {
  try {
    main();
  } catch (err) {
    console.error(`[ERROR] ${(err as Error).message}`);
    process.exit(1);
  }
}
