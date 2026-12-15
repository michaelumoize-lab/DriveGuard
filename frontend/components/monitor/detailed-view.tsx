"use client";

import React from "react";
import { Card, CardAction, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { SessionAggregatesSnapshot } from "@/lib/ai/session-aggregates";
import { EAR_TRACE_SECONDS, type MonitorHistorySnapshot } from "@/lib/monitor/monitor-history";
import {
  ALERT_LEVELS,
  buildGaugeRows,
  clampRatio,
  formatClock,
  perclosTone,
  type HeldAlertLevel,
  type MonitorStatus,
} from "@/lib/monitor/monitor-view-model";
import type { FrameTelemetry } from "@/types/telemetry";
import { LimitBar } from "./driver-view";
import { TONE } from "./monitor-tones";

/**
 * Detailed view: the desktop window's panels around the camera. Display only; every value comes
 * from the running engine or from the session history.
 */

function Panel({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle>
          <h3>{title}</h3>
        </CardTitle>
        {aside && <CardAction className="text-xs text-muted-foreground">{aside}</CardAction>}
      </CardHeader>
      <CardContent>{children}</CardContent>
    </Card>
  );
}

function Row({ label, value, alert }: { label: string; value: React.ReactNode; alert?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 text-sm">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className={cn("text-right font-semibold tabular-nums", alert && "text-warning")}>
        {value}
      </dd>
    </div>
  );
}

function readable(code: string | null | undefined): string {
  if (!code) return "--";
  const text = code.replaceAll("_", " ").toLowerCase();
  return text[0].toUpperCase() + text.slice(1);
}

export interface FrameQuality {
  label: string;
  isGood: boolean;
  luminance: number;
  blurVariance: number;
}

/** Left column: driver status, PERCLOS, frame and engine. */
export function DetailedStatusPanels({
  telemetry,
  status,
  quality,
}: {
  telemetry: FrameTelemetry | null;
  status: MonitorStatus;
  quality: FrameQuality | null;
}) {
  const tone = TONE[status.tone];
  const Icon = tone.icon;
  return (
    <>
      <Card size="sm" className={cn(status.isAlerting && cn("border-2", tone.surface))}>
        <CardHeader>
          <CardTitle>
            <h3>Driver status</h3>
          </CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-28 flex-col gap-1.5">
          <div
            className={cn("flex items-center gap-2 text-2xl font-bold tracking-tight", tone.text)}
          >
            <Icon className="size-6 shrink-0" aria-hidden="true" />
            {status.title}
          </div>
          <p className="font-semibold text-pretty">{status.cause}</p>
          {status.detail && (
            <p className="text-sm text-pretty text-muted-foreground">{status.detail}</p>
          )}
        </CardContent>
      </Card>

      <PerclosPanel telemetry={telemetry} />

      <Panel title="Frame and engine">
        <dl className="flex flex-col gap-1.5">
          <Row
            label="Frame"
            value={quality?.label ?? "--"}
            alert={quality ? !quality.isGood : false}
          />
          <Row label="Confidence" value={telemetry?.display?.confidence.toFixed(2) ?? "--"} />
          <Row
            label="Light, sharpness"
            value={
              quality
                ? `${Math.round(quality.luminance)}, ${Math.round(quality.blurVariance)}`
                : "--"
            }
          />
          <Row label="Speed" value={telemetry ? `${telemetry.fps.toFixed(0)} fps` : "--"} />
          <Row label="Operational State" value={readable(telemetry?.operational_state)} />
          <Row label="Drowsiness State" value={readable(telemetry?.drowsiness_state)} />
        </dl>
      </Panel>
    </>
  );
}

const RING_START_DEG = 135;
const RING_SWEEP_DEG = 270;

function ringPoint(ratio: number, radius: number): [string, string] {
  const angle = ((RING_START_DEG + RING_SWEEP_DEG * ratio) * Math.PI) / 180;
  // Rounded so the server and the browser render the same path.
  return [(100 + radius * Math.cos(angle)).toFixed(2), (100 + radius * Math.sin(angle)).toFixed(2)];
}

const RING_PATH = `M ${ringPoint(0, 80).join(" ")} A 80 80 0 1 1 ${ringPoint(1, 80).join(" ")}`;

function PerclosPanel({ telemetry }: { telemetry: FrameTelemetry | null }) {
  const eye = telemetry?.eye_metrics;
  const limits = telemetry?.display?.limits;
  const reliable = Boolean(eye?.perclos_reliable);
  const pct = eye?.perclos_pct ?? 0;
  const fullScale = limits?.perclos_severe_pct ?? 30;
  const tone = limits
    ? perclosTone(pct, {
        attention: limits.perclos_attention_pct,
        warning: limits.perclos_warning_pct,
      })
    : "safe";
  const ratio = reliable ? clampRatio(pct / fullScale) : 0;
  const ring = {
    d: RING_PATH,
    pathLength: 100,
    fill: "none",
    strokeWidth: 13,
    strokeLinecap: "round",
  } as const;

  return (
    <Panel title="PERCLOS, 60 s">
      <div className="relative mx-auto w-full max-w-44">
        <svg viewBox="0 0 200 170" className="w-full" aria-hidden="true">
          <path {...ring} className="stroke-foreground/12" />
          {ratio > 0.002 && (
            <path
              {...ring}
              strokeDasharray={`${ratio * 100} 200`}
              stroke="currentColor"
              className={TONE[tone].text}
            />
          )}
          {limits &&
            (
              [
                [limits.perclos_attention_pct, "attention"],
                [limits.perclos_warning_pct, "critical"],
              ] as const
            ).map(([limit, tickTone]) => {
              const [x1, y1] = ringPoint(clampRatio(limit / fullScale), 68);
              const [x2, y2] = ringPoint(clampRatio(limit / fullScale), 94);
              return (
                <line
                  key={tickTone}
                  {...{ x1, y1, x2, y2 }}
                  strokeWidth={3}
                  stroke="currentColor"
                  className={TONE[tickTone].text}
                />
              );
            })}
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span
            className={cn("text-3xl font-bold tabular-nums", !reliable && "text-muted-foreground")}
          >
            {reliable ? `${pct.toFixed(1)}%` : "--"}
          </span>
          <span className="text-xs text-muted-foreground tabular-nums">
            {reliable || !eye
              ? "eyes closed"
              : `warming up ${Math.round(eye.perclos_coverage_pct ?? 0)}%`}
          </span>
        </div>
      </div>
      {limits && (
        <p className="mt-1 text-center text-xs text-muted-foreground tabular-nums">
          Attention at {limits.perclos_attention_pct.toFixed(0)}%, warning at{" "}
          {limits.perclos_warning_pct.toFixed(0)}%
        </p>
      )}
    </Panel>
  );
}

/** Bar scale only, not a zone threshold. */
const HEAD_ANGLE_RANGE_DEG = 45;

/** Right column: alert timers, head pose, blinks. */
export function DetailedSignalPanels({ telemetry }: { telemetry: FrameTelemetry | null }) {
  const display = telemetry?.display;
  const eye = telemetry?.eye_metrics;
  const hasFace = Boolean(telemetry?.face_detected);
  const avgBlinkMs = display?.avg_blink_ms ?? null;

  return (
    <>
      <Panel title="Alert timers">
        <div className="flex flex-col gap-3.5">
          {buildGaugeRows(telemetry)
            .filter((gauge) => gauge.id !== "perclos")
            .map((gauge) => (
              <div key={gauge.id} className="flex flex-col gap-1">
                <span className="text-sm text-muted-foreground">{gauge.label}</span>
                <div className="flex items-baseline justify-between gap-2">
                  <span
                    className={cn(
                      "text-2xl leading-none font-bold tabular-nums",
                      gauge.tone === "neutral" && "text-muted-foreground",
                      (gauge.tone === "attention" || gauge.tone === "critical") &&
                        TONE[gauge.tone].text,
                    )}
                  >
                    {gauge.value}
                  </span>
                  <span className="text-xs text-muted-foreground tabular-nums">
                    {gauge.caption}
                  </span>
                </div>
                <LimitBar
                  label={gauge.label}
                  text={`${gauge.value} ${gauge.caption}`}
                  ratio={gauge.ratio}
                  fill={TONE[gauge.tone].fill}
                />
              </div>
            ))}
        </div>
      </Panel>

      <Panel
        title="Head pose"
        aside={hasFace ? readable(telemetry?.pose_zone) : telemetry ? "No face" : null}
      >
        <dl className="flex flex-col gap-2">
          <AngleRow label="Yaw" angle={hasFace ? display?.rel_yaw_deg : undefined} />
          <AngleRow label="Pitch" angle={hasFace ? display?.rel_pitch_deg : undefined} />
          <AngleRow label="Roll" angle={hasFace ? display?.rel_roll_deg : undefined} />
          <Row
            label="Mouth opening"
            value={hasFace && eye ? eye.mar_yawn.toFixed(2) : "--"}
            alert={Boolean(eye?.is_yawning)}
          />
        </dl>
      </Panel>

      <Panel title="Blinks, 60 s">
        <dl className="flex flex-col gap-1.5">
          <Row
            label="Blinks"
            value={
              display
                ? `${display.blinks_60s}${display.long_blinks_60s ? `, ${display.long_blinks_60s} long` : ""}`
                : "--"
            }
            alert={Boolean(display?.long_blinks_60s)}
          />
          <Row
            label="Average blink"
            value={
              display && avgBlinkMs !== null
                ? `${avgBlinkMs} of ${Math.round(display.limits.prolonged_blink_ms)} ms`
                : "--"
            }
            alert={Boolean(
              display && avgBlinkMs !== null && avgBlinkMs >= display.limits.prolonged_blink_ms,
            )}
          />
          <Row
            label="Yawns"
            value={
              !display
                ? "--"
                : eye?.is_yawning
                  ? `Yawning ${(display.yawn_duration_ms / 1000).toFixed(1)} s`
                  : `${display.yawns_60s}, total ${eye?.total_yawn_count ?? 0}`
            }
            alert={Boolean(eye?.is_yawning)}
          />
        </dl>
      </Panel>
    </>
  );
}

function AngleRow({ label, angle }: { label: string; angle: number | undefined }) {
  const halfWidth = clampRatio(Math.abs(angle ?? 0) / HEAD_ANGLE_RANGE_DEG) * 50;
  return (
    <div className="grid grid-cols-[3rem_1fr_2.75rem] items-center gap-2 text-sm">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="order-last text-right font-semibold tabular-nums">
        {angle === undefined ? "--" : `${angle > 0 ? "+" : ""}${Math.round(angle)}°`}
      </dd>
      <dd className="relative h-1.5 rounded-full bg-foreground/12" aria-hidden="true">
        <span
          className="absolute inset-y-0 rounded-full bg-safe"
          style={{
            width: `${halfWidth}%`,
            left: (angle ?? 0) < 0 ? `${50 - halfWidth}%` : "50%",
          }}
        />
        <span className="absolute -inset-y-0.5 left-1/2 w-px bg-foreground/50" />
      </dd>
    </div>
  );
}

const EAR_MIN = 0.05;
const EAR_MAX = 0.45;
const earY = (ear: number) => (1 - clampRatio((ear - EAR_MIN) / (EAR_MAX - EAR_MIN))) * 100;

/** Live eye openness (EAR) with the closure threshold the engine is using. */
export function EarTracePanel({
  telemetry,
  history,
}: {
  telemetry: FrameTelemetry | null;
  history: MonitorHistorySnapshot;
}) {
  const eye = telemetry?.face_detected ? telemetry.eye_metrics : null;
  const calibrated =
    telemetry?.operational_state !== "CALIBRATION_REQUIRED" &&
    telemetry?.operational_state !== "CALIBRATING";
  const threshold = eye && calibrated ? eye.ear_closure_threshold : null;

  // Start a new line after every stretch without a face.
  let path = "";
  let drawing = false;
  for (const [t, ear] of history.earTrace) {
    if (ear === null) {
      drawing = false;
      continue;
    }
    const x = (1 - (history.clockS - t) / EAR_TRACE_SECONDS) * 300;
    path += `${drawing ? "L" : "M"}${x.toFixed(1)} ${earY(ear).toFixed(1)}`;
    drawing = true;
  }

  return (
    <Panel
      title={`Eye openness (EAR), last ${EAR_TRACE_SECONDS} s`}
      aside={
        threshold !== null ? (
          <span className="flex items-center gap-1.5 tabular-nums">
            <span className="w-4 border-t-2 border-dashed border-critical" aria-hidden="true" />
            closed below {threshold.toFixed(2)}
          </span>
        ) : eye ? (
          "Not calibrated"
        ) : null
      }
    >
      <div className="flex items-center gap-4">
        <div className="w-24 shrink-0">
          <div
            className={cn(
              "text-3xl font-bold tabular-nums",
              !eye && "text-muted-foreground",
              eye?.is_eye_closed && "text-critical",
            )}
          >
            {eye ? eye.ear_raw.toFixed(2) : "--"}
          </div>
          <div className="text-xs text-muted-foreground tabular-nums">
            {eye
              ? `L ${eye.ear_left.toFixed(2)}, R ${eye.ear_right.toFixed(2)}`
              : telemetry
                ? "No face"
                : ""}
          </div>
        </div>
        <svg
          viewBox="0 0 300 100"
          preserveAspectRatio="none"
          className="h-20 min-w-0 flex-1 rounded-md bg-muted/40"
          role="img"
          aria-label={`Eye openness over the last ${EAR_TRACE_SECONDS} seconds`}
        >
          {threshold !== null && (
            <line
              x1={0}
              x2={300}
              y1={earY(threshold)}
              y2={earY(threshold)}
              strokeDasharray="6 5"
              vectorEffect="non-scaling-stroke"
              strokeWidth={1.5}
              className="stroke-critical"
            />
          )}
          <path
            d={path}
            fill="none"
            strokeWidth={2}
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
            className="stroke-safe"
          />
        </svg>
      </div>
    </Panel>
  );
}

const LEVELS = Object.keys(ALERT_LEVELS) as HeldAlertLevel[];

/** Taller means more severe, so the timeline reads without color. */
function timelineHeight(level: HeldAlertLevel): number {
  return 10 + ALERT_LEVELS[level].severity * 6;
}

/** Bottom rows: session timeline, time in each state, recent alerts. */
export function DetailedSessionPanels({
  history,
  aggregates,
}: {
  history: MonitorHistorySnapshot;
  aggregates: SessionAggregatesSnapshot;
}) {
  const { clockS, severityRuns, recentAlerts, alertsRaised } = history;
  const alertsText = `${alertsRaised} raised this session`;
  return (
    <>
      <Panel title={`Session timeline, ${formatClock(clockS)}`}>
        <div
          role="img"
          aria-label={`Alert level over the session: ${alertsText}`}
          className="relative h-7 overflow-hidden rounded-md bg-foreground/8"
        >
          {clockS > 0 &&
            severityRuns.map((run) => (
              <div
                key={run.startS}
                title={`${ALERT_LEVELS[run.level].title}, ${formatClock(run.startS)} to ${formatClock(run.endS)}`}
                className={cn(
                  "absolute bottom-0 min-w-0.5",
                  TONE[ALERT_LEVELS[run.level].tone].fill,
                )}
                style={{
                  left: `${(run.startS / clockS) * 100}%`,
                  width: `${((run.endS - run.startS) / clockS) * 100}%`,
                  height: timelineHeight(run.level),
                }}
              />
            ))}
        </div>
        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <span>0:00</span>
          <ul className="flex flex-wrap items-center gap-x-4 gap-y-1">
            {LEVELS.map((level) => (
              <li key={level} className="flex items-center gap-1.5">
                <span
                  className={cn("w-2 rounded-xs", TONE[ALERT_LEVELS[level].tone].fill)}
                  style={{ height: timelineHeight(level) / 2 }}
                  aria-hidden="true"
                />
                {ALERT_LEVELS[level].title}
              </li>
            ))}
          </ul>
          <span>now</span>
        </div>
      </Panel>

      <div className="grid gap-3 @3xl:grid-cols-[3fr_2fr]">
        <Panel title="Time in each state">
          <dl className="grid grid-cols-2 gap-x-3 gap-y-2.5 @md:grid-cols-5">
            {(
              [
                ["Attention", aggregates.attentionSeconds],
                ["Warning", aggregates.warningSeconds],
                ["Critical", aggregates.criticalSeconds],
                ["Degraded", aggregates.degradedSeconds],
                ["Off-road", aggregates.offRoadSeconds],
              ] as const
            ).map(([label, seconds]) => (
              <div key={label} className="flex flex-col">
                <dt className="text-xs text-muted-foreground">{label}</dt>
                <dd className="text-2xl font-bold tabular-nums">{formatClock(seconds)}</dd>
              </div>
            ))}
          </dl>
        </Panel>
        <Panel title="Recent alerts" aside={alertsText}>
          <ul className="flex min-h-16 flex-col gap-1 text-sm">
            {recentAlerts.length === 0 && <li className="text-muted-foreground">None yet</li>}
            {recentAlerts.map((alert) => {
              const tone = TONE[ALERT_LEVELS[alert.level].tone];
              return (
                <li key={alert.clockS} className="flex items-center gap-2">
                  <span className="w-10 text-muted-foreground tabular-nums">
                    {formatClock(alert.clockS)}
                  </span>
                  <tone.icon className={cn("size-4 shrink-0", tone.text)} aria-hidden="true" />
                  <span className="min-w-0 truncate">{alert.label}</span>
                </li>
              );
            })}
          </ul>
        </Panel>
      </div>
    </>
  );
}
