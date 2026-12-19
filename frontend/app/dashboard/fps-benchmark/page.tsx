"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Camera, Download, Gauge, Info, Play, Square } from "lucide-react";
import { useCamera } from "@/hooks/use-camera";
import {
  BENCHMARK_LIMITS,
  type BenchmarkVerdict,
  DEFAULT_BENCHMARK_RATES,
  type FpsBenchmarkProgress,
  type FpsBenchmarkReport,
  reportToMarkdown,
  runFpsBenchmark,
} from "@/lib/ai/fps-benchmark";

const SECONDS_PER_RATE = 20;
const WARMUP_SECONDS = 3;

const VERDICT_VARIANT: Record<
  BenchmarkVerdict,
  "default" | "secondary" | "destructive" | "outline"
> = {
  OK: "default",
  HEAVY: "secondary",
  OVERLOADED: "destructive",
  INVALID: "outline",
};

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function FpsBenchmarkPage() {
  const { videoRef, cameraState, error, isActive, isLoading, startCamera, stopCamera } = useCamera({
    idealWidth: 640,
    idealHeight: 480,
    idealFps: 25,
    defaultFacingMode: "user",
    mirrored: true,
  });
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<FpsBenchmarkProgress | null>(null);
  const [report, setReport] = useState<FpsBenchmarkReport | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      stopCamera();
    };
  }, [stopCamera]);

  const handleRun = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !isActive) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setReport(null);
    setRunError(null);
    try {
      const result = await runFpsBenchmark(video, {
        rates: DEFAULT_BENCHMARK_RATES,
        secondsPerRate: SECONDS_PER_RATE,
        warmupSeconds: WARMUP_SECONDS,
        signal: controller.signal,
        onProgress: setProgress,
      });
      setReport(result);
    } catch (err) {
      const e = err as Error;
      setRunError(
        e.name === "AbortError" ? "Benchmark cancelled." : `Benchmark failed: ${e.message}`
      );
    } finally {
      setRunning(false);
      setProgress(null);
      abortRef.current = null;
    }
  }, [videoRef, isActive]);

  const totalS = DEFAULT_BENCHMARK_RATES.length * (SECONDS_PER_RATE + WARMUP_SECONDS) + 1;
  const doneS = progress
    ? progress.phase === "refresh"
      ? 0
      : progress.rateIndex * (SECONDS_PER_RATE + WARMUP_SECONDS) +
        1 +
        (progress.phase === "measuring" ? WARMUP_SECONDS : 0) +
        progress.elapsedS
    : 0;

  return (
    <div className="flex flex-col gap-6 p-4 md:p-6 max-w-6xl mx-auto w-full">
      <div className="flex flex-col gap-2">
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <Gauge className="size-4" aria-hidden="true" />
          <span>Engineering measurement</span>
        </div>
        <h1 className="text-2xl font-semibold tracking-tight">Frame-Rate Benchmark</h1>
        <p className="text-sm text-muted-foreground max-w-3xl">
          Runs the real Browser AI engine on your camera at {DEFAULT_BENCHMARK_RATES.join(", ")}{" "}
          frames per second and measures how many frames it actually processes, how long each frame
          takes, how busy the page gets and whether the screen stays smooth. It changes no settings.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Info className="size-4" aria-hidden="true" />
            Before you start
          </CardTitle>
        </CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          <ul className="list-disc pl-5 space-y-1">
            <li>Plug the laptop in and close other heavy apps and browser tabs.</li>
            <li>Stop the Python launcher and the Live Monitor first, so the camera is free.</li>
            <li>
              Sit in front of the camera with your face in view and keep this tab visible for the
              whole run (about {Math.round(totalS / 60)} minutes). Switching tabs pauses the
              measurement.
            </li>
            <li>The engine runs uncalibrated here: no alerts sound and nothing is saved.</li>
          </ul>
        </CardContent>
      </Card>

      <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Camera</CardTitle>
            <CardDescription>Camera state: {cameraState}</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <div className="relative aspect-video overflow-hidden rounded-lg bg-muted">
              <video
                ref={videoRef}
                playsInline
                autoPlay
                muted
                aria-label="Camera preview"
                className="h-full w-full object-cover scale-x-[-1]"
              />
              {!isActive && (
                <div className="absolute inset-0 flex items-center justify-center text-sm text-muted-foreground">
                  Camera off
                </div>
              )}
            </div>
            {error && (
              <p className="text-sm text-destructive" role="alert">
                {error.message} {error.recoveryAction}
              </p>
            )}
            <div className="flex flex-wrap gap-2">
              {!isActive ? (
                <Button onClick={() => startCamera()} disabled={isLoading}>
                  <Camera data-icon="inline-start" aria-hidden="true" />
                  {isLoading ? "Starting camera…" : "Start camera"}
                </Button>
              ) : (
                <Button variant="outline" onClick={stopCamera} disabled={running}>
                  Stop camera
                </Button>
              )}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Run</CardTitle>
            <CardDescription>
              {SECONDS_PER_RATE} s per rate after a {WARMUP_SECONDS} s warm-up.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <div className="flex flex-wrap gap-2">
              <Button onClick={handleRun} disabled={!isActive || running}>
                <Play data-icon="inline-start" aria-hidden="true" />
                {running ? "Running…" : "Start benchmark"}
              </Button>
              {running && (
                <Button variant="outline" onClick={() => abortRef.current?.abort()}>
                  <Square data-icon="inline-start" aria-hidden="true" />
                  Cancel
                </Button>
              )}
            </div>
            {running && progress && (
              <div className="flex flex-col gap-2" aria-live="polite">
                <Progress
                  value={Math.min(100, (100 * doneS) / totalS)}
                  aria-label="Benchmark progress"
                />
                <p className="text-sm text-muted-foreground">
                  {progress.phase === "refresh"
                    ? "Measuring screen refresh…"
                    : `${progress.requestedFps} FPS — ${progress.phase === "warmup" ? "warming up" : "measuring"} (${Math.floor(progress.elapsedS)} / ${progress.phaseS} s), rate ${progress.rateIndex + 1} of ${progress.rateCount}`}
                </p>
              </div>
            )}
            {runError && (
              <p className="text-sm text-destructive" role="alert">
                {runError}
              </p>
            )}
            {!running && !report && !runError && (
              <p className="text-sm text-muted-foreground">
                Start the camera, then start the benchmark.
              </p>
            )}
            {report && (
              <div className="flex flex-col gap-3">
                <p className="text-sm font-medium">{report.recommendation}</p>
                <div className="flex flex-wrap gap-2">
                  <Button
                    variant="outline"
                    onClick={() =>
                      download(
                        `driveguard_fps_benchmark_${report.environment.startedAt.replace(/[:.]/g, "-")}.md`,
                        reportToMarkdown(report),
                        "text/markdown"
                      )
                    }
                  >
                    <Download data-icon="inline-start" aria-hidden="true" />
                    Download report (.md)
                  </Button>
                  <Button
                    variant="outline"
                    onClick={() =>
                      download(
                        `driveguard_fps_benchmark_${report.environment.startedAt.replace(/[:.]/g, "-")}.json`,
                        JSON.stringify(report, null, 2),
                        "application/json"
                      )
                    }
                  >
                    <Download data-icon="inline-start" aria-hidden="true" />
                    Download data (.json)
                  </Button>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {report && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Results</CardTitle>
            <CardDescription>
              {report.environment.logicalCores ?? "?"} logical cores · camera{" "}
              {report.environment.videoWidth}×{report.environment.videoHeight} · screen ~
              {report.environment.estimatedRefreshHz?.toFixed(0) ?? "?"} Hz
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Requested</TableHead>
                    <TableHead>Achieved</TableHead>
                    <TableHead>Face detection ms (median / p95)</TableHead>
                    <TableHead>Whole frame ms (median / p95)</TableHead>
                    <TableHead>Page busy</TableHead>
                    <TableHead>Screen frame p95</TableHead>
                    <TableHead>Verdict</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {report.results.map((r) => (
                    <TableRow key={r.requestedFps}>
                      <TableCell className="font-mono">{r.requestedFps} FPS</TableCell>
                      <TableCell className="font-mono">
                        {r.achievedFps} FPS{r.schedulerLimited ? " *" : ""}
                      </TableCell>
                      <TableCell className="font-mono">
                        {r.detectMsMedian} / {r.detectMsP95}
                      </TableCell>
                      <TableCell className="font-mono">
                        {r.totalMsMedian} / {r.totalMsP95}
                      </TableCell>
                      <TableCell className="font-mono">{r.mainThreadBusyPct} %</TableCell>
                      <TableCell className="font-mono">{r.uiFrameP95Ms} ms</TableCell>
                      <TableCell>
                        <Badge variant={VERDICT_VARIANT[r.verdict]}>{r.verdict}</Badge>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            {report.results.some((r) => r.schedulerLimited) && (
              <p className="text-xs text-muted-foreground">
                * Limited by the engine&apos;s frame scheduler (it starts frames on screen
                refreshes), not by the processor.
              </p>
            )}
            {report.results
              .flatMap((r) => r.notes.map((n) => ({ fps: r.requestedFps, n })))
              .map(({ fps, n }, i) => (
                <p key={i} className="text-xs text-muted-foreground">
                  {fps} FPS: {n}
                </p>
              ))}
            <p className="text-xs text-muted-foreground">
              OK means: page busy ≤ {BENCHMARK_LIMITS.okMainThreadBusyPct} %, 95 % of screen frames
              within {BENCHMARK_LIMITS.okUiFrameP95Ms} ms, and the engine keeps up with the
              requested rate. The default (12 FPS) is changed in code only after reviewing these
              results.
            </p>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
