"use client";

import React from "react";
import Link from "next/link";
import { Compass } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { CalibrationProgress } from "@/lib/ai";
import type { CalibrationPhase } from "@/types/telemetry";
import type { RuntimeMode } from "./monitor-types";

export interface MonitorInlineCalibrationBarProps {
  runtimeMode: RuntimeMode;
  browserCalibrationPhase: CalibrationProgress | null;
  pythonCalibration: CalibrationPhase | null;
  onStartAllZones: () => void;
  onSkipZone: () => void;
  onCancelCalibration: () => void;
  onRecalibrateSingleZone: (
    zone: "CENTER" | "LEFT_MIRROR" | "RIGHT_MIRROR" | "DASHBOARD"
  ) => void;
}

const SPATIAL_ZONES = ["CENTER", "LEFT_MIRROR", "RIGHT_MIRROR", "DASHBOARD"] as const;

export function MonitorInlineCalibrationBar({
  runtimeMode,
  browserCalibrationPhase,
  pythonCalibration,
  onStartAllZones,
  onSkipZone,
  onCancelCalibration,
  onRecalibrateSingleZone,
}: MonitorInlineCalibrationBarProps) {
  const activeCal =
    runtimeMode === "browser"
      ? browserCalibrationPhase
        ? {
            is_completed: browserCalibrationPhase.isCompleted,
            phase_index: browserCalibrationPhase.stepIndex,
            total_phases: browserCalibrationPhase.totalSteps,
            current_zone: browserCalibrationPhase.currentZone,
            zone_progress_pct: browserCalibrationPhase.zoneProgressPct,
            instruction: browserCalibrationPhase.guidanceText,
            stable_samples_count: Math.round(browserCalibrationPhase.zoneProgressPct),
            target_samples_count: 100,
          }
        : null
      : pythonCalibration;

  return (
    <div className="p-3.5 rounded-2xl border border-primary/40 bg-primary/5 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Compass className="size-4 text-primary" aria-hidden="true" />
          <span className="text-xs font-semibold text-foreground">
            4-Zone Eye Calibration (
            {runtimeMode === "browser" ? "Browser AI" : "Python Local AI"})
          </span>
          {activeCal && !activeCal.is_completed && (
            <Badge className="text-[11px] font-mono tabular-nums bg-primary text-primary-foreground">
              Zone {activeCal.phase_index}/{activeCal.total_phases}: {activeCal.current_zone} (
              {Math.round(activeCal.zone_progress_pct)}%)
            </Badge>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            type="button"
            size="sm"
            onClick={onStartAllZones}
            className="min-h-11 sm:h-7 sm:min-h-0 px-3 sm:px-2.5 text-xs"
          >
            Start All 4 Zones
          </Button>
          {activeCal && !activeCal.is_completed && (
            <>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={onSkipZone}
                className="min-h-11 sm:h-7 sm:min-h-0 px-3 sm:px-2 text-xs"
              >
                Skip Zone
              </Button>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                onClick={onCancelCalibration}
                className="min-h-11 sm:h-7 sm:min-h-0 px-3 sm:px-2 text-xs text-rose-500"
              >
                Cancel
              </Button>
            </>
          )}
          <Button
            asChild
            size="sm"
            variant="ghost"
            className="min-h-11 sm:h-7 sm:min-h-0 px-3 sm:px-2 text-xs"
          >
            <Link href="/dashboard/calibration">Full Wizard</Link>
          </Button>
        </div>
      </div>

      {activeCal && !activeCal.is_completed && (
        <div
          aria-live="polite"
          className="text-xs text-foreground font-medium bg-background/80 px-3 py-1.5 rounded-lg border border-border/60 flex flex-wrap items-center justify-between gap-2"
        >
          <span>{activeCal.instruction}</span>
          <span className="font-mono tabular-nums text-[11px] text-muted-foreground shrink-0">
            Samples: {activeCal.stable_samples_count}/{activeCal.target_samples_count}
          </span>
        </div>
      )}

      {/* Single-Zone Recalibration Quick Buttons */}
      <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
        <span className="text-muted-foreground mr-1">Single zone:</span>
        {SPATIAL_ZONES.map((z) => (
          <button
            key={z}
            type="button"
            onClick={() => onRecalibrateSingleZone(z)}
            className="min-h-11 sm:min-h-7 px-2.5 sm:px-2 py-1 sm:py-0.5 rounded-md border border-border bg-card hover:bg-muted text-foreground font-mono transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {z.replace("_", " ")}
          </button>
        ))}
      </div>
    </div>
  );
}
