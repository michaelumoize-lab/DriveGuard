"use client";

import React from "react";
import { CircleCheck, Play, RotateCcw, TriangleAlert, VideoOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Kbd } from "@/components/ui/kbd";
import { cn } from "@/lib/utils";
import { formatClock } from "@/lib/monitor/monitor-view-model";

/** Full-size screens shown in place of the camera picture while nothing is being monitored. */
function StandbyScreen({
  title,
  titleClassName,
  children,
  className,
  ...props
}: React.ComponentProps<"div"> & { title: string; titleClassName?: string }) {
  return (
    <div
      className={cn(
        "absolute inset-0 z-20 flex flex-col items-center justify-center-safe gap-3 overflow-y-auto bg-background/95 p-4 text-center sm:gap-4 sm:p-6",
        className,
      )}
      {...props}
    >
      <h2
        className={cn("text-3xl font-bold tracking-tight tabular-nums sm:text-5xl", titleClassName)}
      >
        {title}
      </h2>
      {children}
    </div>
  );
}

/** Keyboard hint, hidden on touch screens. */
function SpaceHint({ action }: { action: string }) {
  return (
    <p className="hidden items-center gap-2 text-base font-medium text-foreground pointer-fine:flex">
      Press{" "}
      <Kbd className="h-7 bg-primary px-3 text-sm font-semibold text-primary-foreground">Space</Kbd>{" "}
      {action}
    </p>
  );
}

export function ReadyScreen({
  onStart,
  isCalibrated,
  isMuted,
}: {
  onStart: () => void;
  isCalibrated: boolean;
  isMuted: boolean;
}) {
  return (
    <StandbyScreen title="Ready" titleClassName="text-safe">
      <SpaceHint action="to start monitoring" />
      <Button type="button" size="lg" onClick={onStart} className="min-h-11 px-6">
        <Play data-icon="inline-start" aria-hidden="true" />
        Start monitoring
      </Button>
      <ul className="flex flex-wrap justify-center gap-x-5 gap-y-1 text-sm">
        <ReadyFact ok={isCalibrated}>
          {isCalibrated ? "Eyes calibrated" : "Not calibrated, alerts are off"}
        </ReadyFact>
        <ReadyFact ok={!isMuted}>
          {isMuted ? "Muted, only the critical alarm sounds" : "Alert sound on"}
        </ReadyFact>
      </ul>
      <p className="max-w-md text-xs text-pretty text-muted-foreground sm:text-sm">
        Nothing is measured until you start. Video stays on this device.
      </p>
    </StandbyScreen>
  );
}

function ReadyFact({ ok, children }: { ok: boolean; children: React.ReactNode }) {
  const Icon = ok ? CircleCheck : TriangleAlert;
  return (
    <li className="flex items-center gap-1.5">
      <Icon
        className={cn("size-4 shrink-0", ok ? "text-safe" : "text-warning")}
        aria-hidden="true"
      />
      {children}
    </li>
  );
}

export function PausedScreen({ clockS, onResume }: { clockS: number; onResume: () => void }) {
  return (
    <StandbyScreen title={`Paused ${formatClock(clockS)}`} titleClassName="text-warning">
      <SpaceHint action="to resume monitoring" />
      <Button type="button" size="lg" onClick={onResume} className="min-h-11 px-6">
        <Play data-icon="inline-start" aria-hidden="true" />
        Resume monitoring
      </Button>
      <p className="max-w-md text-sm text-pretty text-muted-foreground">
        Monitoring is paused: there are no alerts, and this timer is stopped.
      </p>
    </StandbyScreen>
  );
}

export function CameraLostScreen({ onRestart }: { onRestart: () => void }) {
  return (
    <StandbyScreen title="Camera lost" titleClassName="text-critical" role="alert">
      <VideoOff className="order-first size-8 text-critical sm:size-10" aria-hidden="true" />
      <p className="max-w-md text-base font-semibold text-pretty sm:text-lg">
        Monitoring has stopped. Drowsiness cannot be detected.
      </p>
      <p className="max-w-md text-sm text-pretty text-muted-foreground">
        When it is safe, check the camera connection and restart.
      </p>
      <Button type="button" size="lg" onClick={onRestart} className="min-h-11 px-6">
        <RotateCcw data-icon="inline-start" aria-hidden="true" />
        Restart monitoring
      </Button>
    </StandbyScreen>
  );
}
