/**
 * DriveGuard — Browser AI frame-rate benchmark (audit gap G7).
 *
 * Runs the real BrowserDetectionEngine (MediaPipe Face Landmarker + features + decision + alert
 * state) on the live camera at several requested inference rates and measures, for each rate:
 *
 *   - achieved rate: frames the engine actually processed per second;
 *   - frame cost: MediaPipe detection time and whole-frame time (median, 95th percentile);
 *   - main-thread load: share of each second spent processing frames (MediaPipe WASM runs on the
 *     main thread, so this is the load DriveGuard adds to the page);
 *   - UI smoothness: 95th-percentile gap between screen frames and the share of long (> 50 ms) gaps.
 *
 * The result recommends the highest rate that keeps a safe margin. It does not change any setting:
 * the default rate is changed in code only after the measurement has been reviewed.
 *
 * Note on the scheduler: the engine starts frames on requestAnimationFrame ticks, so on a 60 Hz
 * screen a requested rate is rounded down to 60 / n (60, 30, 20, 15, 12, …). A rate that is
 * "scheduler-limited" is limited by this timing, not by the processor.
 */

import { BrowserDetectionEngine, type FrameTimingSample } from "./browser-detection-engine";

export const DEFAULT_BENCHMARK_RATES = [12, 15, 20, 24] as const;

/** Engineering limits for a rate to count as safe on this machine. */
export const BENCHMARK_LIMITS = {
  /** Max share of main-thread time used by frame processing (headroom for UI, audio, other tabs). */
  okMainThreadBusyPct: 40,
  heavyMainThreadBusyPct: 60,
  /** Max 95th-percentile screen-frame gap (ms). ~2 frames at 60 Hz. */
  okUiFrameP95Ms: 34,
  heavyUiFrameP95Ms: 50,
  /** Achieved below this share of the requested rate counts as not keeping up. */
  minAchievedRatio: 0.85,
  longFrameMs: 50,
} as const;

export type BenchmarkVerdict = "OK" | "HEAVY" | "OVERLOADED" | "INVALID";

export interface BenchmarkRateResult {
  requestedFps: number;
  measuredSeconds: number;
  framesProcessed: number;
  achievedFps: number;
  detectMsMedian: number;
  detectMsP95: number;
  totalMsMedian: number;
  totalMsP95: number;
  mainThreadBusyPct: number;
  /** Rate the processor could sustain at the 95th-percentile frame cost if nothing else ran. */
  processingCapacityFps: number;
  uiFrameP95Ms: number;
  uiLongFramePct: number;
  faceDetectedPct: number;
  /** Achieved rate fell short because of the rAF scheduler, not the processor. */
  schedulerLimited: boolean;
  verdict: BenchmarkVerdict;
  notes: string[];
}

export interface FpsBenchmarkEnvironment {
  userAgent: string;
  logicalCores: number | null;
  videoWidth: number;
  videoHeight: number;
  estimatedRefreshHz: number | null;
  startedAt: string;
}

export interface FpsBenchmarkReport {
  environment: FpsBenchmarkEnvironment;
  secondsPerRate: number;
  results: BenchmarkRateResult[];
  recommendedFps: number | null;
  recommendation: string;
}

export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

const round = (x: number, d = 1) => Number(x.toFixed(d));

/** Highest rate the rAF scheduler can deliver for a requested rate at a given refresh rate. */
export function schedulerCeilingFps(requestedFps: number, refreshHz: number): number {
  const ticks = Math.ceil(refreshHz / requestedFps - 1e-9);
  return refreshHz / Math.max(1, ticks);
}

export function summarizeRate(input: {
  requestedFps: number;
  samples: readonly FrameTimingSample[];
  uiFrameDeltasMs: readonly number[];
  measuredMs: number;
  refreshHz: number | null;
  interrupted: boolean;
}): BenchmarkRateResult {
  const { requestedFps, samples, uiFrameDeltasMs, measuredMs, refreshHz, interrupted } = input;
  const seconds = measuredMs / 1000;
  const frames = samples.length;
  const totals = samples.map((s) => s.totalMs);
  const detects = samples.map((s) => s.detectMs);
  const achievedFps = seconds > 0 ? frames / seconds : 0;
  const busyPct = measuredMs > 0 ? (100 * totals.reduce((a, b) => a + b, 0)) / measuredMs : 0;
  const totalP95 = percentile(totals, 95);
  const uiP95 = percentile(uiFrameDeltasMs, 95);
  const longPct =
    uiFrameDeltasMs.length > 0
      ? (100 * uiFrameDeltasMs.filter((d) => d > BENCHMARK_LIMITS.longFrameMs).length) /
        uiFrameDeltasMs.length
      : 0;
  const notes: string[] = [];

  const keepsUp = achievedFps >= BENCHMARK_LIMITS.minAchievedRatio * requestedFps;
  const ceiling = refreshHz ? schedulerCeilingFps(requestedFps, refreshHz) : null;
  const schedulerLimited =
    !keepsUp &&
    ceiling !== null &&
    ceiling < BENCHMARK_LIMITS.minAchievedRatio * requestedFps &&
    achievedFps >= BENCHMARK_LIMITS.minAchievedRatio * ceiling &&
    busyPct <= BENCHMARK_LIMITS.heavyMainThreadBusyPct;
  if (schedulerLimited && ceiling !== null) {
    notes.push(
      `Achieved rate limited to about ${ceiling.toFixed(0)} FPS by the frame scheduler (${refreshHz?.toFixed(0)} Hz screen), not by the processor.`
    );
  }

  let verdict: BenchmarkVerdict;
  if (interrupted || frames < 10) {
    verdict = "INVALID";
    notes.push(
      interrupted
        ? "The tab was hidden or the run was interrupted; repeat this rate."
        : "Too few frames were processed."
    );
  } else if (
    busyPct <= BENCHMARK_LIMITS.okMainThreadBusyPct &&
    uiP95 <= BENCHMARK_LIMITS.okUiFrameP95Ms &&
    (keepsUp || schedulerLimited)
  ) {
    verdict = "OK";
  } else if (
    busyPct <= BENCHMARK_LIMITS.heavyMainThreadBusyPct &&
    uiP95 <= BENCHMARK_LIMITS.heavyUiFrameP95Ms
  ) {
    verdict = "HEAVY";
  } else {
    verdict = "OVERLOADED";
  }
  if (verdict !== "INVALID" && !keepsUp && !schedulerLimited) {
    notes.push(`Did not keep up: ${achievedFps.toFixed(1)} of ${requestedFps} FPS requested.`);
  }
  if (frames > 0 && samples.filter((s) => s.hasFace).length / frames < 0.9) {
    notes.push(
      "Face not detected in more than 10 % of frames; keep the face in view during the benchmark."
    );
  }

  return {
    requestedFps,
    measuredSeconds: round(seconds, 1),
    framesProcessed: frames,
    achievedFps: round(achievedFps),
    detectMsMedian: round(percentile(detects, 50)),
    detectMsP95: round(percentile(detects, 95)),
    totalMsMedian: round(percentile(totals, 50)),
    totalMsP95: round(totalP95),
    mainThreadBusyPct: round(busyPct),
    processingCapacityFps: totalP95 > 0 ? round(1000 / totalP95) : 0,
    uiFrameP95Ms: round(uiP95),
    uiLongFramePct: round(longPct),
    faceDetectedPct:
      frames > 0 ? round((100 * samples.filter((s) => s.hasFace).length) / frames) : 0,
    schedulerLimited,
    verdict,
    notes,
  };
}

export function recommend(results: readonly BenchmarkRateResult[]): {
  fps: number | null;
  text: string;
} {
  const ok = results
    .filter((r) => r.verdict === "OK")
    .sort((a, b) => a.requestedFps - b.requestedFps);
  if (ok.length === 0) {
    return {
      fps: null,
      text: "No tested rate stayed within the limits. Keep the current default (12 FPS) and repeat with other apps closed.",
    };
  }
  // Prefer the lowest requested rate that reaches the highest achieved rate among safe runs
  // (requesting more than the scheduler can deliver adds nothing).
  const bestAchieved = Math.max(...ok.map((r) => r.achievedFps));
  const pick = ok.find((r) => r.achievedFps >= bestAchieved - 0.5) ?? ok[ok.length - 1];
  const invalid = results.filter((r) => r.verdict === "INVALID").map((r) => r.requestedFps);
  let text = `Highest safe setting on this machine: ${pick.requestedFps} FPS (achieved ${pick.achievedFps} FPS, main thread ${pick.mainThreadBusyPct} % busy).`;
  if (invalid.length > 0)
    text += ` Rates ${invalid.join(", ")} were invalid and should be repeated.`;
  return { fps: pick.requestedFps, text };
}

export function reportToMarkdown(report: FpsBenchmarkReport): string {
  const e = report.environment;
  const L: string[] = [];
  L.push("# DriveGuard — Browser AI Frame-Rate Benchmark");
  L.push("");
  L.push(`Run ${e.startedAt}, ${report.secondsPerRate} s per rate.`);
  L.push("");
  L.push(`- Browser: ${e.userAgent}`);
  L.push(`- Logical CPU cores: ${e.logicalCores ?? "unknown"}`);
  L.push(`- Camera: ${e.videoWidth} × ${e.videoHeight}`);
  L.push(
    `- Screen refresh (estimated): ${e.estimatedRefreshHz ? `${e.estimatedRefreshHz.toFixed(0)} Hz` : "unknown"}`
  );
  L.push("");
  L.push(
    "| Requested FPS | Achieved FPS | Detect ms (median / p95) | Frame ms (median / p95) | Main thread busy | UI frame p95 | Long UI frames | Verdict |"
  );
  L.push("|---|---|---|---|---|---|---|---|");
  for (const r of report.results) {
    L.push(
      `| ${r.requestedFps} | ${r.achievedFps}${r.schedulerLimited ? " *" : ""} | ${r.detectMsMedian} / ${r.detectMsP95} | ${r.totalMsMedian} / ${r.totalMsP95} | ${r.mainThreadBusyPct} % | ${r.uiFrameP95Ms} ms | ${r.uiLongFramePct} % | ${r.verdict} |`
    );
  }
  L.push("");
  if (report.results.some((r) => r.schedulerLimited)) {
    L.push("\\* Limited by the frame scheduler (screen refresh), not by the processor.");
    L.push("");
  }
  const notes = report.results.flatMap((r) => r.notes.map((n) => `- ${r.requestedFps} FPS: ${n}`));
  if (notes.length > 0) {
    L.push("Notes:");
    L.push("");
    L.push(...notes);
    L.push("");
  }
  L.push(`**Recommendation:** ${report.recommendation}`);
  L.push("");
  L.push(
    `Limits used: main thread ≤ ${BENCHMARK_LIMITS.okMainThreadBusyPct} % busy, 95th-percentile UI frame ≤ ${BENCHMARK_LIMITS.okUiFrameP95Ms} ms, achieved ≥ ${Math.round(100 * BENCHMARK_LIMITS.minAchievedRatio)} % of requested (unless scheduler-limited).`
  );
  L.push("");
  return L.join("\n");
}

// ---------------------------------------------------------------------------
// Runner (browser only)
// ---------------------------------------------------------------------------

export interface FpsBenchmarkProgress {
  phase: "refresh" | "warmup" | "measuring" | "done";
  requestedFps: number | null;
  rateIndex: number;
  rateCount: number;
  elapsedS: number;
  phaseS: number;
}

export interface RunFpsBenchmarkOptions {
  rates?: readonly number[];
  secondsPerRate?: number;
  warmupSeconds?: number;
  signal?: AbortSignal;
  onProgress?: (p: FpsBenchmarkProgress) => void;
}

function abortable(
  ms: number,
  signal?: AbortSignal,
  tick?: (elapsedMs: number) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException("Benchmark cancelled", "AbortError"));
    const start = performance.now();
    const timer = setInterval(() => {
      const el = performance.now() - start;
      tick?.(el);
      if (el >= ms) {
        clearInterval(timer);
        signal?.removeEventListener("abort", onAbort);
        resolve();
      }
    }, 250);
    const onAbort = () => {
      clearInterval(timer);
      reject(new DOMException("Benchmark cancelled", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Records gaps between screen frames while active. */
class UiFrameMonitor {
  private _id: number | null = null;
  private _last: number | null = null;
  public deltas: number[] = [];
  public start(): void {
    this.deltas = [];
    this._last = null;
    const loop = (t: number) => {
      if (this._last !== null) this.deltas.push(t - this._last);
      this._last = t;
      this._id = requestAnimationFrame(loop);
    };
    this._id = requestAnimationFrame(loop);
  }
  public stop(): number[] {
    if (this._id !== null) cancelAnimationFrame(this._id);
    this._id = null;
    return this.deltas;
  }
}

export async function runFpsBenchmark(
  video: HTMLVideoElement,
  opts: RunFpsBenchmarkOptions = {}
): Promise<FpsBenchmarkReport> {
  const rates = opts.rates ?? DEFAULT_BENCHMARK_RATES;
  const secondsPerRate = opts.secondsPerRate ?? 20;
  const warmupSeconds = opts.warmupSeconds ?? 3;
  const { signal, onProgress } = opts;

  let interrupted = false;
  const onVisibility = () => {
    if (document.visibilityState !== "visible") interrupted = true;
  };
  document.addEventListener("visibilitychange", onVisibility);

  const ui = new UiFrameMonitor();
  try {
    // 1. Estimate the screen refresh rate with nothing else running.
    onProgress?.({
      phase: "refresh",
      requestedFps: null,
      rateIndex: 0,
      rateCount: rates.length,
      elapsedS: 0,
      phaseS: 1,
    });
    ui.start();
    await abortable(1000, signal);
    const idle = ui.stop();
    const medianIdle = percentile(idle, 50);
    const estimatedRefreshHz = medianIdle > 0 ? 1000 / medianIdle : null;

    const environment: FpsBenchmarkEnvironment = {
      userAgent: navigator.userAgent,
      logicalCores:
        typeof navigator.hardwareConcurrency === "number" ? navigator.hardwareConcurrency : null,
      videoWidth: video.videoWidth,
      videoHeight: video.videoHeight,
      estimatedRefreshHz: estimatedRefreshHz ? round(estimatedRefreshHz, 1) : null,
      startedAt: new Date().toISOString(),
    };

    const results: BenchmarkRateResult[] = [];
    for (let i = 0; i < rates.length; i++) {
      const requestedFps = rates[i];
      const samples: FrameTimingSample[] = [];
      let measuring = false;
      const engine = new BrowserDetectionEngine({
        targetInferenceFps: requestedFps,
        onFrameTiming: (s) => {
          if (measuring) samples.push(s);
        },
      });
      try {
        await engine.initialize();
        interrupted = document.visibilityState !== "visible";
        engine.start(video);
        await abortable(warmupSeconds * 1000, signal, (el) =>
          onProgress?.({
            phase: "warmup",
            requestedFps,
            rateIndex: i,
            rateCount: rates.length,
            elapsedS: el / 1000,
            phaseS: warmupSeconds,
          })
        );
        measuring = true;
        ui.start();
        const t0 = performance.now();
        await abortable(secondsPerRate * 1000, signal, (el) =>
          onProgress?.({
            phase: "measuring",
            requestedFps,
            rateIndex: i,
            rateCount: rates.length,
            elapsedS: el / 1000,
            phaseS: secondsPerRate,
          })
        );
        measuring = false;
        const measuredMs = performance.now() - t0;
        const deltas = ui.stop();
        results.push(
          summarizeRate({
            requestedFps,
            samples,
            uiFrameDeltasMs: deltas,
            measuredMs,
            refreshHz: estimatedRefreshHz,
            interrupted,
          })
        );
      } finally {
        ui.stop();
        engine.dispose();
      }
    }

    const rec = recommend(results);
    onProgress?.({
      phase: "done",
      requestedFps: null,
      rateIndex: rates.length,
      rateCount: rates.length,
      elapsedS: 0,
      phaseS: 0,
    });
    return {
      environment,
      secondsPerRate,
      results,
      recommendedFps: rec.fps,
      recommendation: rec.text,
    };
  } finally {
    ui.stop();
    document.removeEventListener("visibilitychange", onVisibility);
  }
}
