"use client";

import React from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  buildGaugeRows,
  formatClock,
  gaugeForCause,
  type MonitorStatus,
} from "@/lib/monitor/monitor-view-model";
import type { FrameTelemetry } from "@/types/telemetry";
import { TONE } from "./monitor-tones";

interface DriverStatusPillProps {
  status: MonitorStatus;
  /** Opaque background, for use over the camera in fullscreen. */
  overCamera?: boolean;
  className?: string;
}

/** The state and its cause, readable at a glance. */
export function DriverStatusPill({ status, overCamera = false, className }: DriverStatusPillProps) {
  const tone = TONE[status.tone];
  const Icon = tone.icon;
  return (
    <div
      data-tone={status.tone}
      className={cn("rounded-3xl", overCamera && "bg-background/90 backdrop-blur-sm", className)}
    >
      <div
        className={cn(
          "flex min-h-16 flex-col justify-center gap-x-6 rounded-3xl border-2 px-5 py-2 sm:flex-row sm:items-center sm:justify-between",
          tone.surface
        )}
      >
        <div
          className={cn(
            "flex min-w-0 items-center gap-2.5 text-xl font-bold tracking-tight sm:text-2xl",
            tone.text
          )}
        >
          <Icon className="size-6 shrink-0" aria-hidden="true" />
          <span>{status.title}</span>
        </div>
        <div className="min-w-0 text-base font-semibold text-pretty text-foreground sm:text-right sm:text-lg">
          {status.cause}
        </div>
      </div>
    </div>
  );
}

interface DriverGaugesProps {
  telemetry: FrameTelemetry | null;
  status: MonitorStatus;
  className?: string;
}

/** The four quantities that raise alerts, filling toward their limits. */
export function DriverGauges({ telemetry, status, className }: DriverGaugesProps) {
  const litGauge = gaugeForCause(status);
  return (
    <div
      role="group"
      aria-label="Alert gauges"
      className={cn("grid grid-cols-2 gap-2 sm:gap-3", className)}
    >
      {buildGaugeRows(telemetry).map((gauge) => {
        const lit = gauge.id === litGauge;
        const tone = TONE[lit ? status.tone : gauge.tone];
        const emphasised = lit || gauge.tone === "attention" || gauge.tone === "critical";
        return (
          <div
            key={gauge.id}
            data-lit={lit || undefined}
            className="rounded-2xl bg-card/85 backdrop-blur-sm"
          >
            <div
              className={cn(
                "flex h-full flex-col gap-1.5 rounded-2xl border px-3.5 py-2.5 sm:px-4 sm:py-3",
                lit ? cn("ring-2 ring-current/40", tone.surface, tone.text) : "border-border"
              )}
            >
              <span
                className={cn(
                  "text-xs sm:text-sm",
                  lit ? "font-semibold text-foreground" : "text-muted-foreground"
                )}
              >
                {gauge.label}
              </span>
              <div className="flex flex-wrap items-baseline justify-between gap-x-2">
                <span
                  className={cn(
                    "text-2xl leading-none font-bold tabular-nums sm:text-3xl",
                    emphasised
                      ? tone.text
                      : gauge.tone === "neutral"
                        ? "text-muted-foreground"
                        : "text-foreground"
                  )}
                >
                  {gauge.value}
                </span>
                <span className="text-xs text-muted-foreground tabular-nums">{gauge.caption}</span>
              </div>
              <LimitBar
                label={gauge.label}
                text={`${gauge.value} ${gauge.caption}`}
                ratio={gauge.ratio}
                fill={tone.fill}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

/** A thin bar filling toward a limit. */
export function LimitBar({
  label,
  text,
  ratio,
  fill,
}: {
  label: string;
  text: string;
  ratio: number;
  fill: string;
}) {
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(ratio * 100)}
      aria-valuetext={text}
      className="h-1.5 w-full overflow-hidden rounded-full bg-foreground/15"
    >
      <div
        className={cn("h-full origin-left rounded-full", fill)}
        style={{ transform: `scaleX(${ratio})` }}
      />
    </div>
  );
}

interface DriverStatusBarProps {
  status: MonitorStatus;
  clockS: number;
  isMuted: boolean;
  audioStatus: "ready" | "muted" | "blocked" | "unavailable";
  isCalibrated: boolean;
  onCalibrate: () => void;
}

/** Row above the camera: status pill, session clock and anything that limits the alerts. */
export function DriverStatusBar({
  status,
  clockS,
  isMuted,
  audioStatus,
  isCalibrated,
  onCalibrate,
}: DriverStatusBarProps) {
  return (
    <div className="flex flex-col gap-2 @3xl:flex-row @3xl:items-center @3xl:gap-5">
      <DriverStatusPill status={status} className="min-w-0 @3xl:flex-1" />
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-1">
        <span className="text-2xl font-bold tabular-nums sm:text-3xl" aria-label="Session time">
          {formatClock(clockS)}
        </span>
        {isMuted ? (
          <Badge variant="outline">Muted</Badge>
        ) : audioStatus === "blocked" ? (
          <Badge variant="outline">Sound needs a tap</Badge>
        ) : audioStatus === "unavailable" ? (
          <Badge variant="outline">No sound</Badge>
        ) : null}
        {!isCalibrated && status.tone !== "info" && <Badge variant="outline">Not calibrated</Badge>}
        {!isCalibrated && (
          <Button type="button" onClick={onCalibrate} className="min-h-11">
            Calibrate
          </Button>
        )}
      </div>
    </div>
  );
}

/** Status, gauges and controls over a fullscreen camera. */
export function FullscreenDriverOverlay({
  telemetry,
  status,
  showGauges,
  notice,
  children,
}: {
  telemetry: FrameTelemetry | null;
  status: MonitorStatus;
  showGauges: boolean;
  /** Advice shown under the status, e.g. that the calibration may not fit. */
  notice?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="pointer-events-none absolute inset-0 z-30 flex flex-col justify-between gap-3 pt-[max(0.75rem,env(safe-area-inset-top))] pr-[max(0.75rem,env(safe-area-inset-right))] pb-[max(0.75rem,env(safe-area-inset-bottom))] pl-[max(0.75rem,env(safe-area-inset-left))]">
      <div className="flex flex-col gap-2">
        <DriverStatusPill status={status} overCamera className="mx-auto w-full max-w-3xl" />
        {notice}
      </div>
      <div className="flex flex-col gap-3">
        {showGauges && (
          <DriverGauges telemetry={telemetry} status={status} className="md:grid-cols-4" />
        )}
        <div className="pointer-events-auto flex flex-wrap items-center justify-between gap-2">
          {children}
        </div>
      </div>
    </div>
  );
}
