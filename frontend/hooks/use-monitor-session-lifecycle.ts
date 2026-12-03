"use client";

import { useCallback, useRef, useState } from "react";
import type { FrameTelemetry, SessionEndPayload } from "@/types/telemetry";
import type { TelemetryHistoryPoint } from "@/components/monitor/live-telemetry-chart";

export interface SessionStatsAccumulator {
  totalFrames: number;
  normalFramesCount: number;
  fpsSum: number;
  latencySum: number;
  perclosSum: number;
  maxPerclos: number;
  totalBlinks: number;
  blinkRateSum: number;
  warningCount: number;
  criticalCount: number;
  mirrorSuppressions: number;
  lastBlinkDurationSeen: number | null;
}

function createEmptyStats(): SessionStatsAccumulator {
  return {
    totalFrames: 0,
    normalFramesCount: 0,
    fpsSum: 0,
    latencySum: 0,
    perclosSum: 0,
    maxPerclos: 0,
    totalBlinks: 0,
    blinkRateSum: 0,
    warningCount: 0,
    criticalCount: 0,
    mirrorSuppressions: 0,
    lastBlinkDurationSeen: null,
  };
}

/**
 * Manages live monitoring session accumulators, 60-second rolling chart ring
 * buffer (~2 Hz sampling), and canonical `SessionEndPayload` summary building.
 */
export function useMonitorSessionLifecycle() {
  const activeSessionCodeRef = useRef<string | null>(null);
  const [hasActiveSession, setHasActiveSession] = useState(false);
  const sessionStartWallMsRef = useRef<number>(0);
  const sessionStatsRef = useRef<SessionStatsAccumulator>(createEmptyStats());

  const [chartHistory, setChartHistory] = useState<TelemetryHistoryPoint[]>([]);
  const lastChartSampleMsRef = useRef<number>(0);

  const resetSessionStats = useCallback(() => {
    sessionStartWallMsRef.current = Date.now();
    sessionStatsRef.current = createEmptyStats();
  }, []);

  const clearChartHistory = useCallback(() => {
    setChartHistory([]);
    lastChartSampleMsRef.current = 0;
  }, []);

  const recordTelemetryFrame = useCallback((telemetry: FrameTelemetry) => {
    const stats = sessionStatsRef.current;
    stats.totalFrames++;
    if (telemetry.state === "NORMAL") {
      stats.normalFramesCount++;
    }
    stats.fpsSum += telemetry.fps || 0;
    const inferLat =
      telemetry.timing?.infer_duration_ms ?? telemetry.inference_latency_ms ?? 0;
    stats.latencySum += inferLat;

    const perclos = telemetry.eye_metrics?.perclos_pct ?? 0;
    stats.perclosSum += perclos;
    if (perclos > stats.maxPerclos) {
      stats.maxPerclos = perclos;
    }

    const blinkRate = telemetry.eye_metrics?.blink_rate_per_min ?? 0;
    stats.blinkRateSum += blinkRate;

    const blinkDur = telemetry.eye_metrics?.blink_duration_ms ?? null;
    if (blinkDur !== null && blinkDur !== stats.lastBlinkDurationSeen) {
      stats.lastBlinkDurationSeen = blinkDur;
      stats.totalBlinks++;
    }

    if (telemetry.comparison?.is_mirror_check_suppressed) {
      stats.mirrorSuppressions++;
    }

    // Append to 60s rolling chart buffer at ~2 Hz (max 120 points = 60 seconds)
    const nowMs = Date.now();
    if (nowMs - lastChartSampleMsRef.current >= 500) {
      lastChartSampleMsRef.current = nowMs;
      const point: TelemetryHistoryPoint = {
        timeLabel: new Date(nowMs).toLocaleTimeString([], {
          minute: "2-digit",
          second: "2-digit",
        }),
        ear: Number((telemetry.eye_metrics?.ear_raw ?? 0).toFixed(3)),
        threshold: Number(
          (telemetry.eye_metrics?.ear_closure_threshold ?? 0.21).toFixed(3)
        ),
        perclos: Number(perclos.toFixed(1)),
        riskPct: Math.round((telemetry.risk_score ?? 0) * 100),
      };
      setChartHistory((prev) => {
        const next = [...prev, point];
        return next.length > 120 ? next.slice(next.length - 120) : next;
      });
    }
  }, []);

  const buildSessionEndPayload = useCallback(
    (sessionCode: string, fallbackDurationSec: number): SessionEndPayload => {
      const stats = sessionStatsRef.current;
      const elapsedSec =
        sessionStartWallMsRef.current > 0
          ? Math.max(1, Math.round((Date.now() - sessionStartWallMsRef.current) / 1000))
          : Math.max(1, fallbackDurationSec);
      const frames = Math.max(1, stats.totalFrames);

      return {
        sessionCode,
        durationSeconds: Math.max(fallbackDurationSec, elapsedSec),
        averageFps: Number((stats.fpsSum / frames).toFixed(1)),
        averageLatencyMs: Number((stats.latencySum / frames).toFixed(1)),
        averagePerclosPct: Number((stats.perclosSum / frames).toFixed(2)),
        maxPerclosPct: Number(stats.maxPerclos.toFixed(2)),
        totalBlinks: stats.totalBlinks,
        averageBlinkRate: Number((stats.blinkRateSum / frames).toFixed(1)),
        normalFramesCount: stats.normalFramesCount,
        warningAlertsCount: stats.warningCount,
        criticalAlertsCount: stats.criticalCount,
        mirrorSuppressions: stats.mirrorSuppressions,
        durationSec: Math.max(fallbackDurationSec, elapsedSec),
        totalFrames: stats.totalFrames,
        maxPerclos: Number(stats.maxPerclos.toFixed(2)),
        criticalAlerts: stats.criticalCount,
      };
    },
    []
  );

  return {
    activeSessionCodeRef,
    hasActiveSession,
    setHasActiveSession,
    sessionStartWallMsRef,
    sessionStatsRef,
    chartHistory,
    resetSessionStats,
    clearChartHistory,
    recordTelemetryFrame,
    buildSessionEndPayload,
  };
}
