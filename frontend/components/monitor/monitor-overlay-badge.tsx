"use client";

import React from "react";
import { AlertTriangle, Compass, EyeOff, Flame, ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  type BackendProcessingStatus,
  type FrameTelemetry,
  resolveEffectiveDisplayState,
} from "@/types/telemetry";
import type { RuntimeMode } from "./monitor-types";

export interface MonitorOverlayStateBadgeProps {
  runtimeMode: RuntimeMode;
  browserEngineStatus: string;
  pythonConnectionStatus: string;
  effectiveTelemetry: FrameTelemetry | null;
  effectiveProcessingStatus: BackendProcessingStatus;
}

/**
 * Distinct video overlay badge per authoritative safety & operational state.
 * Always routes through `resolveEffectiveDisplayState()` so uncalibrated,
 * degraded, or face-lost frames never display a green NORMAL badge.
 */
export function MonitorOverlayStateBadge({
  runtimeMode,
  browserEngineStatus,
  pythonConnectionStatus,
  effectiveTelemetry,
  effectiveProcessingStatus,
}: MonitorOverlayStateBadgeProps) {
  if (runtimeMode === "browser") {
    if (browserEngineStatus === "idle" || browserEngineStatus === "stopped") {
      return (
        <Badge
          variant="outline"
          className="bg-black/75 backdrop-blur-md border-amber-400/50 text-amber-300 text-[10px] font-mono px-2.5 py-1"
        >
          STANDBY (BROWSER AI)
        </Badge>
      );
    }
    if (browserEngineStatus === "initializing") {
      return (
        <Badge
          variant="outline"
          className="bg-black/75 backdrop-blur-md border-primary/50 text-primary text-[10px] font-mono px-2.5 py-1"
        >
          <span className="size-1.5 rounded-full bg-primary animate-ping mr-1.5" />
          LOADING MEDIAPIPE MODEL…
        </Badge>
      );
    }
    if (browserEngineStatus === "error") {
      return (
        <Badge
          variant="outline"
          className="text-xs uppercase font-bold shadow-lg px-2.5 py-1 bg-rose-950/90 text-rose-200 border-rose-400/80 gap-1.5"
        >
          <AlertTriangle className="size-3.5 text-rose-400" />
          <span>ENGINE ERROR</span>
        </Badge>
      );
    }
  }

  const effectiveState = resolveEffectiveDisplayState(
    effectiveTelemetry,
    runtimeMode === "browser"
      ? {
          isConnected: browserEngineStatus === "running",
          isStale: false,
          backendStatus: effectiveProcessingStatus,
        }
      : {
          isConnected: pythonConnectionStatus === "connected",
          isStale: false,
          backendStatus: effectiveProcessingStatus,
        }
  );

  if (effectiveState === "ERROR") {
    return (
      <Badge
        variant="outline"
        className="text-xs uppercase font-bold shadow-lg px-2.5 py-1 bg-rose-950/90 text-rose-200 border-rose-400/80 gap-1.5"
      >
        <AlertTriangle className="size-3.5 text-rose-400" />
        <span>ENGINE ERROR</span>
      </Badge>
    );
  }

  if (effectiveState === "CALIBRATION_REQUIRED") {
    return (
      <Badge
        variant="outline"
        className="text-xs uppercase font-bold shadow-lg px-2.5 py-1 bg-amber-950/90 text-amber-200 border-amber-400/80 gap-1.5"
      >
        <Compass className="size-3.5 text-amber-400" />
        <span>CALIBRATION REQUIRED</span>
      </Badge>
    );
  }

  if (effectiveState === "CALIBRATING") {
    return (
      <Badge
        variant="outline"
        className="text-xs uppercase font-bold shadow-lg px-2.5 py-1 bg-sky-950/90 text-sky-200 border-sky-400/80 gap-1.5"
      >
        <Compass
          className="size-3.5 text-sky-400 animate-spin motion-reduce:animate-none"
          aria-hidden="true"
        />
        <span>CALIBRATING…</span>
      </Badge>
    );
  }

  if (effectiveState === "DEGRADED") {
    return (
      <Badge
        variant="outline"
        className="text-xs uppercase font-bold shadow-lg px-2.5 py-1 bg-slate-900/90 text-amber-300 border-amber-400/80 border-dashed gap-1.5"
      >
        <EyeOff className="size-3.5 text-amber-400" aria-hidden="true" />
        <span>DEGRADED / NO FACE</span>
      </Badge>
    );
  }

  if (effectiveState === "STALE") {
    return (
      <Badge
        variant="outline"
        className="bg-purple-950/90 backdrop-blur-md border-purple-400/70 border-dashed text-purple-200 text-[10px] font-mono px-2.5 py-1"
      >
        TELEMETRY STALE
      </Badge>
    );
  }

  if (effectiveState === "AWAITING_TELEMETRY" || effectiveState === "IDLE") {
    return (
      <Badge
        variant="outline"
        className="bg-black/75 backdrop-blur-md border-amber-400/50 text-amber-300 text-[10px] font-mono px-2.5 py-1"
      >
        <span
          className="size-1.5 rounded-full bg-amber-400 animate-pulse motion-reduce:animate-none mr-1.5"
          aria-hidden="true"
        />
        AWAITING BACKEND TELEMETRY
      </Badge>
    );
  }

  if (effectiveState === "CRITICAL") {
    return (
      <Badge className="text-xs uppercase font-extrabold shadow-lg px-2.5 py-1 bg-rose-600 text-white border border-rose-300 animate-pulse motion-reduce:animate-none gap-1.5">
        <Flame className="size-3.5" aria-hidden="true" />
        <span>CRITICAL FATIGUE</span>
      </Badge>
    );
  }

  if (effectiveState === "WARNING") {
    return (
      <Badge className="text-xs uppercase font-extrabold shadow-lg px-2.5 py-1 bg-amber-500 text-slate-950 gap-1.5">
        <AlertTriangle className="size-3.5" />
        <span>WARNING</span>
      </Badge>
    );
  }

  if (effectiveState === "ATTENTION") {
    return (
      <Badge className="text-xs uppercase font-extrabold shadow-lg px-2.5 py-1 bg-amber-500/80 text-slate-950 gap-1.5">
        <AlertTriangle className="size-3.5" />
        <span>ATTENTION</span>
      </Badge>
    );
  }

  if (effectiveState === "MONITORING_UNAVAILABLE") {
    return (
      <Badge
        variant="outline"
        className="text-xs uppercase font-bold shadow-lg px-2.5 py-1 bg-slate-900/90 text-amber-300 border-amber-400/80 border-dashed gap-1.5"
      >
        <EyeOff className="size-3.5 text-amber-400" />
        <span>MONITORING UNAVAILABLE</span>
      </Badge>
    );
  }

  return (
    <Badge className="text-xs uppercase font-extrabold shadow-lg px-2.5 py-1 bg-emerald-600 text-white gap-1.5">
      <ShieldCheck className="size-3.5" />
      <span>NORMAL</span>
    </Badge>
  );
}
