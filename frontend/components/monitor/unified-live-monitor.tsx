"use client";

import React, { useState, useEffect, useRef, useCallback, useMemo } from "react";
import { toast } from "sonner";
import { useCamera } from "@/hooks/use-camera";
import { useBrowserDetection } from "@/hooks/use-browser-detection";
import { usePythonLocalEngine } from "@/hooks/use-python-local-engine";
import { useDriveGuardAudio } from "@/hooks/use-driveguard-audio";
import { useMonitorSafetyState } from "@/hooks/use-monitor-safety-state";
import { isBrowserMonitoringLost } from "@/lib/monitor/monitor-safety";
import { resolveAlertSoundInput } from "@/lib/audio/telemetry-alert";
import { useMonitorSessionLifecycle } from "@/hooks/use-monitor-session-lifecycle";
import {
  executeTwoPhaseCameraHandoff,
  stopAndVerifyBrowserMediaStream,
} from "@/lib/monitor/engine-adapter";
import {
  AlertTransition,
  convertBrowserTelemetryToFrameTelemetry,
  DecisionResult,
  DetectionTelemetry,
  DriverBehaviourProfileData,
  DrowsinessState,
  PoseZone,
} from "@/lib/ai";
import { CapturedFrame } from "@/types/camera";
import { EXPECTED_USER_HEADER } from "@/lib/sessions/expected-user";
import { AlertState, FrameTelemetry, SafetyEvent } from "@/types/telemetry";
import { CameraView } from "@/components/camera/camera-view";
import { CameraControls } from "@/components/camera/camera-controls";
import { CameraStatus } from "@/components/camera/camera-status";
import { CameraErrorDisplay } from "@/components/camera/camera-error";
import { CameraSnapshotPreview } from "@/components/camera/camera-snapshot-preview";
import {
  DetailedSessionPanels,
  DetailedSignalPanels,
  DetailedStatusPanels,
  EarTracePanel,
  type FrameQuality,
} from "./detailed-view";
import { DriverGauges, DriverStatusBar, FullscreenDriverOverlay } from "./driver-view";
import { MonitorHeaderBar } from "./monitor-header-bar";
import { InspectorTabs, InspectorWorkspace, InspectorTab } from "./inspector-workspace";
import { MonitorInlineCalibrationBar } from "./monitor-inline-calibration-bar";
import { MonitorOverlayStateBadge } from "./monitor-overlay-badge";
import { CameraLostScreen, PausedScreen, ReadyScreen } from "./standby-screens";
import type { Shortcut } from "./shortcuts-dialog";
import { useMonitorShortcuts } from "@/hooks/use-monitor-shortcuts";
import {
  cameraAlertState,
  resolveCalibrationStep,
  resolveMonitorPhase,
  resolveMonitorStatus,
} from "@/lib/monitor/monitor-view-model";
import { cn } from "@/lib/utils";
import { runPreFlightHandshake } from "@/lib/monitor/preflight-handshake";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useSidebar } from "@/components/ui/sidebar";
import { AlertTriangle, Crop, Minimize2, RefreshCw, Volume2, VolumeX } from "lucide-react";
import type {
  InitialDriverProfileData,
  InitialUserPreferencesData,
  RuntimeMode,
  UnifiedLiveMonitorProps,
} from "./monitor-types";

export type {
  InitialDriverProfileData,
  InitialUserPreferencesData,
  RuntimeMode,
  UnifiedLiveMonitorProps,
};

const MONITOR_PANEL_ID = "monitor-panel";

const SHORTCUTS: readonly Shortcut[] = [
  [["Space"], "Start, pause or resume"],
  [["C"], "Calibrate, or cancel it"],
  [["A", "M"], "Mute or unmute"],
  [["T"], "Test the alert sounds"],
  [["L", "D"], "Switch Driver / Detailed"],
  [["1", "2", "3", "4"], "Detailed view tabs"],
  [["F"], "Fullscreen"],
  [["H"], "Show this list"],
];

export function UnifiedLiveMonitor({
  driverId = "driver_default",
  initialDriverProfile = null,
  initialPythonProfile = null,
  initialPreferences,
  initialConsoleMode,
  initialInspectorTab,
  initialRuntimeMode,
  initialOrientation,
}: UnifiedLiveMonitorProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const { setOpen: setSidebarOpen } = useSidebar();
  const hasAutoCollapsedRef = useRef(false);

  // Auto-collapse left navigation sidebar once on mount for maximum cockpit breathing room
  useEffect(() => {
    if (hasAutoCollapsedRef.current) return;
    hasAutoCollapsedRef.current = true;
    setSidebarOpen(false);
  }, [setSidebarOpen]);

  // Layout & UI States (Default to On-Device Browser AI + calm Driver Cockpit)
  const [runtimeMode, setRuntimeMode] = useState<RuntimeMode>(initialRuntimeMode ?? "browser");
  const [isSwitchingEngine, setIsSwitchingEngine] = useState(false);
  const [viewOrientation, setViewOrientation] = useState<"portrait" | "landscape">(
    initialOrientation ?? "landscape",
  );
  const [consoleMode, setConsoleMode] = useState<"cockpit" | "diagnostics">(
    initialConsoleMode ?? "cockpit",
  );
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>(initialInspectorTab ?? "overview");
  const [framingMode, setFramingMode] = useState<"cover" | "fit">("cover");
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isMobileDevice, setIsMobileDevice] = useState(false);
  const [showInlineCalibration, setShowInlineCalibration] = useState(false);

  const initialPythonResolved =
    initialPythonProfile ??
    (initialDriverProfile?.engineType === "PYTHON" ? initialDriverProfile : null);
  const [pythonIsCalibrated, setPythonIsCalibrated] = useState<boolean>(
    Boolean(initialPythonResolved?.isCalibrated),
  );
  const [pythonCenterEarBaseline, setPythonCenterEarBaseline] = useState<number>(
    initialPythonResolved?.centerEarMedian ?? 0.285,
  );

  // Restore saved preferences asynchronously after hydration when URL params didn't specify them
  useEffect(() => {
    let cancelled = false;
    Promise.resolve().then(() => {
      if (cancelled) return;
      try {
        if (!initialRuntimeMode) {
          const savedMode = localStorage.getItem("driveguard_runtime_mode");
          if (savedMode === "browser" || savedMode === "python-local") {
            setRuntimeMode(savedMode);
          }
        }
        if (!initialConsoleMode) {
          const saved = localStorage.getItem("driveguard_console_mode");
          if (saved === "cockpit" || saved === "diagnostics") {
            setConsoleMode(saved);
          }
        }
      } catch {
        // Safe fallback if localStorage is disabled
      }
    });
    return () => {
      cancelled = true;
    };
  }, [initialRuntimeMode, initialConsoleMode]);

  // Sync workspace state to URL search params
  useEffect(() => {
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    url.searchParams.set("mode", consoleMode === "cockpit" ? "driver" : "inspector");
    if (consoleMode === "diagnostics") {
      url.searchParams.set("tab", inspectorTab);
    } else {
      url.searchParams.delete("tab");
    }
    url.searchParams.set("runtime", runtimeMode);
    url.searchParams.set("view", viewOrientation);
    window.history.replaceState(null, "", url.pathname + url.search);
  }, [consoleMode, inspectorTab, runtimeMode, viewOrientation]);

  const handleConsoleModeChange = useCallback((mode: "cockpit" | "diagnostics") => {
    setConsoleMode(mode);
    try {
      localStorage.setItem("driveguard_console_mode", mode);
    } catch {
      // Ignore
    }
  }, []);

  // Screen-reader live announcement
  const [srAnnouncement, setSrAnnouncement] = useState<string>("");
  const lastAnnouncedStateRef = useRef<AlertState>("NORMAL");

  // Web Audio Alert & Sound Synthesizer Subsystem
  const {
    isAudioUnlocked,
    isMuted: audioMuted,
    volume: audioVolume,
    audioStatus,
    toggleMute,
    setVolume: setAudioVolume,
    unlockAudio,
    testAlert,
    testAllAlerts,
    engine: audioEngine,
  } = useDriveGuardAudio({
    masterVolume: 0.8,
    initialMuted: initialPreferences?.audioAlertsEnabled === false,
  });

  // Snapshot modal state
  const [capturedSnapshot, setCapturedSnapshot] = useState<CapturedFrame | null>(null);
  const [isSnapshotOpen, setIsSnapshotOpen] = useState(false);
  const [isCapturing, setIsCapturing] = useState(false);

  // Session lifecycle, accumulators, and 60s chart ring buffer
  const {
    activeSessionCodeRef,
    hasActiveSession,
    setHasActiveSession,
    sessionStartWallMsRef,
    sessionStatsRef,
    chartHistory,
    sessionView,
    pauseSessionClock,
    resetSessionStats,
    clearChartHistory,
    recordTelemetryFrame,
    buildSessionEndPayload,
  } = useMonitorSessionLifecycle();

  const isMonitoringAudioAllowedRef = useRef<boolean>(false);
  const handledEventIdsRef = useRef<Set<string>>(new Set());
  // Set when monitoring was paused because the tab went into the background (C2).
  const [backgroundSuspended, setBackgroundSuspended] = useState<boolean>(false);

  // 1. Browser Camera Hook (strictly for Browser AI — never invoked in python-local mode)
  const {
    videoRef,
    cameraState,
    error: cameraError,
    devices,
    selectedDeviceId,
    facingMode,
    resolution,
    isMirrored,
    setIsMirrored,
    streamDurationSec,
    opticalQuality,
    isFeedStalled,
    startCamera,
    stopCamera,
    pauseCamera,
    resumeCamera,
    switchFacingMode,
    selectDevice,
    captureSnapshot,
    refreshDevices,
  } = useCamera({
    idealWidth: 640,
    idealHeight: 480,
    idealFps: 25,
    defaultFacingMode: "user",
    mirrored: true,
  });

  // Reliable Safety Event Callback (Local Python AI transitions & fast-path Web Audio)
  const handleSafetyEvent = useCallback(
    (event: SafetyEvent) => {
      if (handledEventIdsRef.current.has(event.event_id)) {
        return;
      }
      handledEventIdsRef.current.add(event.event_id);
      if (handledEventIdsRef.current.size > 200) {
        const [first] = handledEventIdsRef.current;
        handledEventIdsRef.current.delete(first);
      }

      const eventTsMs =
        typeof event.timestamp === "number" && !isNaN(event.timestamp)
          ? Math.round(event.timestamp * 1000)
          : Date.now();

      if (isMonitoringAudioAllowedRef.current) {
        audioEngine?.setRiskState(event.new_state, event.event_id, eventTsMs);
      }

      if (event.new_state !== lastAnnouncedStateRef.current) {
        lastAnnouncedStateRef.current = event.new_state;
        if (event.new_state === "CRITICAL") {
          setSrAnnouncement(
            "Critical drowsiness alert! Prolonged eye closure or high fatigue detected. Pull over safely.",
          );
        } else if (event.new_state === "WARNING") {
          setSrAnnouncement("Drowsiness warning: elevated eyelid closure detected.");
        } else if (event.new_state === "MONITORING_UNAVAILABLE") {
          setSrAnnouncement("Monitoring unavailable: driver face not visible in camera frame.");
        } else if (event.new_state === "NORMAL") {
          setSrAnnouncement("Driver monitoring state returned to normal.");
        }
      }

      if (event.new_state === "CRITICAL" || event.new_state === "WARNING") {
        if (event.new_state === "CRITICAL") {
          sessionStatsRef.current.criticalCount++;
        } else {
          sessionStatsRef.current.warningCount++;
        }

        const sessionCode = activeSessionCodeRef.current;
        if (!sessionCode) return;

        const earNum =
          typeof event.metrics?.ear === "number" && !isNaN(event.metrics.ear)
            ? event.metrics.ear
            : 0.18;
        const perclosNum =
          typeof event.metrics?.perclos === "number" && !isNaN(event.metrics.perclos)
            ? event.metrics.perclos
            : event.new_state === "CRITICAL"
              ? 24.0
              : 14.0;

        fetch("/api/alerts/log", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            eventId: event.event_id,
            sessionCode,
            severity: event.new_state,
            riskScore:
              typeof event.metrics?.risk_score === "number"
                ? event.metrics.risk_score
                : event.new_state === "CRITICAL"
                  ? 0.85
                  : 0.58,
            earValue: earNum,
            perclosPct: perclosNum,
            poseZone: String(event.metrics?.pose_zone ?? "CENTER"),
            reasons: Array.isArray(event.metrics?.reasons)
              ? event.metrics.reasons
              : [`${event.new_state}_TRANSITION`],
            cascadeDecision: "GEOMETRIC_AUTHORITATIVE",
            timestampMs: eventTsMs,
          }),
        }).catch(() => {});
      }
    },
    [audioEngine, activeSessionCodeRef, sessionStatsRef],
  );

  // Browser AI Safety Alert Callback (AlertStateManager transitions only; persistence owned by OfflineEventQueue)
  const handleBrowserSafetyAlert = useCallback(
    (decision: DecisionResult, t: DetectionTelemetry, transition?: AlertTransition) => {
      const isCritical = decision.state === DrowsinessState.CRITICAL_WARNING;
      const isWarning = decision.state === DrowsinessState.DROWSINESS_WARNING;
      if (!isCritical && !isWarning) return;

      const alertState = isCritical ? "CRITICAL" : "WARNING";
      const eventId =
        transition?.eventId ??
        `evt_browser_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      const eventTsMs = t.timestampMs || Date.now();

      if (isMonitoringAudioAllowedRef.current) {
        audioEngine?.setRiskState(transition?.newState ?? alertState, eventId, eventTsMs, {
          criticalLive: isCritical,
          isRecovering: decision.isAlertRecovering,
          reasonCode: transition?.reasonCode,
        });
      }

      if (alertState !== lastAnnouncedStateRef.current) {
        lastAnnouncedStateRef.current = alertState;
        if (isCritical) {
          setSrAnnouncement(
            "Critical drowsiness alert! Prolonged eye closure or high fatigue detected. Pull over safely.",
          );
        } else {
          setSrAnnouncement("Drowsiness warning: elevated eyelid closure detected.");
        }
      }

      if (isCritical) {
        sessionStatsRef.current.criticalCount++;
      } else {
        sessionStatsRef.current.warningCount++;
      }
    },
    [audioEngine, sessionStatsRef],
  );

  // 2A. Browser-Side AI Detection Hook (On-Device MediaPipe WASM — offline-ready)
  const initialBrowserProfile =
    initialDriverProfile && initialDriverProfile.engineType !== "PYTHON"
      ? initialDriverProfile
      : null;

  const {
    engineStatus: browserEngineStatus,
    processingHealth: browserProcessingHealth,
    telemetry: browserTelemetry,
    calibrationPhase: browserCalibrationPhase,
    isCalibrated: browserIsCalibrated,
    activeProfile: browserActiveProfile,
    sessionCode: browserSessionCode,
    setSessionCode: setBrowserSessionCode,
    syncStatus: browserSyncStatus,
    startMonitoring: startBrowserMonitoring,
    pauseMonitoring: pauseBrowserMonitoring,
    resumeMonitoring: resumeBrowserMonitoring,
    stopMonitoring: stopBrowserMonitoring,
    recordedFrameCount: browserRecordedFrames,
    exportTelemetryJsonl: exportBrowserTelemetryJsonl,
    startCalibration: startBrowserCalibration,
    skipCalibrationStep: skipBrowserCalibrationStep,
    recalibrateZone: recalibrateBrowserZone,
    cancelCalibration: cancelBrowserCalibration,
    setOpticalQuality: setBrowserOpticalQuality,
    startOfflineSession,
    queueSessionEnd: queueBrowserSessionEnd,
  } = useBrowserDetection({
    driverId,
    initialProfile: initialBrowserProfile as unknown as DriverBehaviourProfileData | null,
    isMirrored: false,
    sensitivityLevel: initialPreferences?.sensitivityLevel ?? "STANDARD",
    mirrorSuppression: initialPreferences?.mirrorSuppression ?? true,
    targetInferenceFps: 12,
    autoStartSession: false,
    onSafetyAlert: handleBrowserSafetyAlert,
    onError: (err) => {
      // Raised once per persistent processing failure; the fixed id stops repeats stacking.
      toast.error(`Browser AI detection stopped working: ${err.message}`, {
        id: "browser-ai-processing-error",
      });
    },
    onCalibrationCompleted: (profile) => {
      toast.success(
        `Browser AI 4-Zone Calibration complete (Center EAR: ${profile.centerEarMedian.toFixed(3)}) — saved locally & syncing.`,
        { id: "browser-calibration-completed-toast" },
      );
    },
    onCalibrationProgress: (progress) => {
      if (progress.isCompleted && progress.rejectedReason) {
        toast.error(`Calibration rejected: ${progress.rejectedReason}`, {
          id: "browser-calibration-rejected-toast",
        });
      }
    },
  });

  // 2B. Local Python AI Hook (Direct Loopback OpenCV Camera + SQLite — zero getUserMedia)
  const pythonLocal = usePythonLocalEngine({
    driverId,
    enabled: runtimeMode === "python-local",
    onSafetyEvent: handleSafetyEvent,
    onCalibration: (cal) => {
      if (cal.is_completed && !cal.rejection_reason && cal.profile) {
        setPythonIsCalibrated(true);
        if (typeof cal.profile.center_ear_median === "number") {
          setPythonCenterEarBaseline(cal.profile.center_ear_median);
        }
        toast.success("Local Python AI 4-Zone Calibration saved to local ProfileStore.", {
          id: "python-local-calibration-completed-toast",
        });
      } else if (cal.is_completed && cal.rejection_reason) {
        toast.error(`Calibration rejected: ${cal.rejection_reason}`, {
          id: "python-local-calibration-rejected-toast",
        });
      }
    },
  });

  // Forward live optical quality assessments to BrowserDetectionEngine SignalConfidenceEvaluator
  useEffect(() => {
    setBrowserOpticalQuality(opticalQuality ?? null);
  }, [opticalQuality, setBrowserOpticalQuality]);

  // Engine-scoped calibration truth: Browser and Python calibrations never bleed into each other
  const isCalibrated =
    runtimeMode === "browser"
      ? browserIsCalibrated
      : pythonLocal.isCalibrated || pythonIsCalibrated;
  const centerEarBaseline =
    runtimeMode === "browser"
      ? (browserActiveProfile?.centerEarMedian ?? initialBrowserProfile?.centerEarMedian ?? 0.285)
      : typeof pythonLocal.activeProfile?.center_ear_median === "number"
        ? pythonLocal.activeProfile.center_ear_median
        : pythonCenterEarBaseline;

  const convertedBrowserTelemetry = useMemo(() => {
    if (!browserTelemetry) return null;
    return convertBrowserTelemetryToFrameTelemetry(browserTelemetry);
  }, [browserTelemetry]);

  const effectiveCameraState =
    runtimeMode === "python-local"
      ? pythonLocal.isStarting
        ? "permission-granted"
        : pythonLocal.isRunning
          ? "active"
          : "stopped"
      : cameraState;

  const isSessionLive =
    runtimeMode === "python-local"
      ? pythonLocal.isRunning
      : cameraState === "active" || cameraState === "paused";
  const effectiveTelemetry = isSessionLive
    ? runtimeMode === "browser"
      ? convertedBrowserTelemetry
      : pythonLocal.telemetry
    : null;
  // The camera feed is gone mid-session, or frames keep failing to process: nothing can be
  // detected, so say so loudly (the last reading is shown as stale, never as current).
  // Browser AI uses the rule shared with LocalMonitorShell (D2).
  const isMonitoringLost =
    runtimeMode === "python-local"
      ? hasActiveSession && pythonLocal.isTelemetryLost
      : isBrowserMonitoringLost({
          sessionActive: hasActiveSession,
          cameraState,
          isFeedStalled,
          engineRunning: browserEngineStatus === "running",
          processingHealth: browserProcessingHealth,
        });
  const effectiveProcessingStatus = !isSessionLive
    ? "idle"
    : isMonitoringLost
      ? "stale"
      : runtimeMode === "browser"
        ? browserEngineStatus === "running"
          ? "processing"
          : browserEngineStatus === "initializing"
            ? "connecting"
            : "idle"
        : pythonLocal.backendProcessingStatus;

  // Sync browser session code
  useEffect(() => {
    if (runtimeMode === "browser" && browserSessionCode) {
      activeSessionCodeRef.current = browserSessionCode;
    }
  }, [runtimeMode, browserSessionCode, activeSessionCodeRef]);

  // Reactive Browser AI Stream Trigger (strictly inactive in python-local mode)
  useEffect(() => {
    if (runtimeMode === "python-local") {
      return;
    }
    if (cameraState === "active" && videoRef.current) {
      startBrowserMonitoring(videoRef.current);
    } else if (cameraState === "stopped" || cameraState === "connection-error") {
      stopBrowserMonitoring();
    }
  }, [cameraState, runtimeMode, startBrowserMonitoring, stopBrowserMonitoring, videoRef]);

  // Handle telemetry updates: session accumulators, rolling 60s chart buffer, and audio sync
  const lastRecordedFrameRef = useRef<FrameTelemetry | null>(null);
  useEffect(() => {
    // Each frame counts once: resuming must not replay the last frame from before the pause.
    if (!effectiveTelemetry || lastRecordedFrameRef.current === effectiveTelemetry) return;
    lastRecordedFrameRef.current = effectiveTelemetry;

    recordTelemetryFrame(effectiveTelemetry);

    if (
      effectiveTelemetry.state &&
      isMonitoringAudioAllowedRef.current &&
      effectiveCameraState === "active"
    ) {
      const { state, context } = resolveAlertSoundInput(effectiveTelemetry);
      audioEngine?.setRiskState(state, undefined, effectiveTelemetry.timestamp_ms, context);
    }
  }, [effectiveTelemetry, effectiveCameraState, audioEngine, recordTelemetryFrame]);

  // Refs so unmount/pagehide cleanup NEVER re-runs when streamDurationSec ticks every 1s
  const runtimeModeRef = useRef(runtimeMode);
  const streamDurationSecRef = useRef(streamDurationSec);
  const buildSessionEndPayloadRef = useRef(buildSessionEndPayload);
  const queueBrowserSessionEndRef = useRef(queueBrowserSessionEnd);
  const audioEngineRef = useRef(audioEngine);

  useEffect(() => {
    runtimeModeRef.current = runtimeMode;
  }, [runtimeMode]);
  useEffect(() => {
    streamDurationSecRef.current = streamDurationSec;
  }, [streamDurationSec]);
  useEffect(() => {
    buildSessionEndPayloadRef.current = buildSessionEndPayload;
  }, [buildSessionEndPayload]);
  useEffect(() => {
    queueBrowserSessionEndRef.current = queueBrowserSessionEnd;
  }, [queueBrowserSessionEnd]);
  useEffect(() => {
    audioEngineRef.current = audioEngine;
  }, [audioEngine]);

  // Flush active session ONLY on true pagehide / tab close / component unmount.
  // Deps stay empty: re-running this effect would flush (end) the live session. The refs it reads
  // are stable useRef objects from useMonitorSessionLifecycle, which the lint rule cannot see.
  useEffect(() => {
    const flushActiveSession = () => {
      const code = activeSessionCodeRef.current;
      if (!code) return;
      activeSessionCodeRef.current = null;
      const elapsedSec =
        sessionStartWallMsRef.current > 0
          ? Math.max(1, Math.round((Date.now() - sessionStartWallMsRef.current) / 1000))
          : Math.max(1, streamDurationSecRef.current);
      if (runtimeModeRef.current === "browser") {
        queueBrowserSessionEndRef.current(elapsedSec);
        return;
      }
      const payload = buildSessionEndPayloadRef.current(code, elapsedSec);
      try {
        fetch("/api/sessions/end", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          keepalive: true,
        }).catch(() => {});
      } catch (_) {}
    };

    window.addEventListener("pagehide", flushActiveSession);
    return () => {
      window.removeEventListener("pagehide", flushActiveSession);
      isMonitoringAudioAllowedRef.current = false;
      audioEngineRef.current?.resetSilent();
      flushActiveSession();
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps -- must run once (see comment above)

  // Auto-detect mobile device on mount
  useEffect(() => {
    if (typeof window === "undefined") return;
    const detectMobile = (applyOrientation: boolean) => {
      const isSmallScreen = window.innerWidth <= 768;
      const isMobileUA = /Android|iPhone|iPad|iPod|webOS|BlackBerry|IEMobile|Opera Mini/i.test(
        navigator.userAgent,
      );
      const mobile = isSmallScreen || isMobileUA;
      setIsMobileDevice(mobile);

      if (applyOrientation && !initialOrientation) {
        setViewOrientation(mobile ? "portrait" : "landscape");
        setFramingMode("cover");
      }
    };

    detectMobile(true);
    const onResize = () => detectMobile(false);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [initialOrientation]);

  // Listen to browser fullscreen changes
  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    return () => document.removeEventListener("fullscreenchange", handleFullscreenChange);
  }, []);

  const toggleFullscreen = useCallback(async () => {
    try {
      if (!document.fullscreenElement) {
        if (containerRef.current) {
          await containerRef.current.requestFullscreen();
        }
      } else {
        await document.exitFullscreen();
      }
    } catch {
      toast.info("Fullscreen mode is not supported by your browser window policy.");
    }
  }, []);

  // Switch between Browser AI and Local Python AI with strict Two-Phase Exclusive Camera Handoff
  const handleSwitchRuntimeMode = useCallback(
    async (targetMode: RuntimeMode) => {
      if (isSwitchingEngine || targetMode === runtimeMode) return;
      setIsSwitchingEngine(true);

      const toAdapterId = (m: RuntimeMode) => (m === "browser" ? "BROWSER" : "PYTHON_LOCAL");

      try {
        isMonitoringAudioAllowedRef.current = false;
        audioEngine?.resetSilent();

        const handoff = await executeTwoPhaseCameraHandoff(
          {
            engineId: toAdapterId(runtimeMode),
            stop: async () => {
              const code = activeSessionCodeRef.current;
              activeSessionCodeRef.current = null;
              setHasActiveSession(false);

              if (runtimeMode === "browser") {
                if (code) queueBrowserSessionEnd(streamDurationSec);
                stopBrowserMonitoring();
              } else {
                await pythonLocal.stop();
              }
              return true;
            },
            releaseCamera: async () => {
              if (runtimeMode === "python-local") {
                return await pythonLocal.stop();
              }
              const currentStream = (videoRef.current?.srcObject as MediaStream | null) ?? null;
              stopCamera();
              return stopAndVerifyBrowserMediaStream(currentStream);
            },
          },
          {
            engineId: toAdapterId(targetMode),
            start: async () => true,
          },
          { settleDelayMs: 200, autoStartTarget: false },
        );

        if (!handoff.previousReleased) {
          toast.error(handoff.error || "Could not release current camera handle cleanly.");
          return;
        }

        // Re-silence after async engine handoff completes
        isMonitoringAudioAllowedRef.current = false;
        audioEngine?.resetSilent();

        resetSessionStats();
        clearChartHistory();
        setRuntimeMode(targetMode);
        try {
          localStorage.setItem("driveguard_runtime_mode", targetMode);
        } catch {}

        toast.info(
          targetMode === "browser"
            ? "Switched to Browser AI (On-device MediaPipe WASM — works offline)."
            : "Switched to Local Python AI (Direct OpenCV camera via 127.0.0.1:8000).",
        );
      } finally {
        setIsSwitchingEngine(false);
      }
    },
    [
      isSwitchingEngine,
      runtimeMode,
      audioEngine,
      activeSessionCodeRef,
      setHasActiveSession,
      queueBrowserSessionEnd,
      streamDurationSec,
      stopBrowserMonitoring,
      pythonLocal,
      videoRef,
      stopCamera,
      resetSessionStats,
      clearChartHistory,
    ],
  );

  // Start live monitoring (Browser AI or Local Python AI)
  const handleStartMonitoring = useCallback(async () => {
    if (isSwitchingEngine) return;
    unlockAudio();
    // Ensure clean silent audio baseline before starting a new session
    isMonitoringAudioAllowedRef.current = false;
    audioEngine?.resetSilent();

    // Retrying after a lost camera: close the interrupted session before opening a new one
    if (runtimeMode === "browser" && activeSessionCodeRef.current) {
      activeSessionCodeRef.current = null;
      setHasActiveSession(false);
      queueBrowserSessionEnd(
        Math.max(1, Math.round((Date.now() - sessionStartWallMsRef.current) / 1000)),
      );
    }

    resetSessionStats();
    clearChartHistory();

    // Local Python AI acquires OpenCV/Phone camera directly on 127.0.0.1:8000 — NEVER invokes getUserMedia!
    if (runtimeMode === "python-local") {
      const started = await pythonLocal.start({
        isMirrored: true,
        enableAudio: false,
      });
      if (started) {
        isMonitoringAudioAllowedRef.current = true;
        setHasActiveSession(true);
        toast.success("Local Python AI started (direct OpenCV camera + SQLite persistence).");
      } else {
        toast.error(
          pythonLocal.error ||
            "Could not start Local Python AI. Ensure FastAPI is running on 127.0.0.1:8000 with LOCAL_CAMERA_API_ENABLED=true.",
        );
      }
      return;
    }

    // 1. Ensure browser camera stream is initiated (Browser AI)
    if (cameraState !== "active") {
      await startCamera();
    }

    // 2. Perform Pre-Flight Readiness Handshake
    const isAiReady =
      browserEngineStatus === "running" ||
      browserEngineStatus === "idle" ||
      browserEngineStatus === "initializing";

    const handshake = await runPreFlightHandshake({
      runtimeMode: "browser",
      videoElement: videoRef.current,
      opticalQuality,
      isMediaPipeReady: isAiReady,
      isCascadeReady: true,
      isAudioUnlocked,
    });

    if (!handshake.canStart) {
      const reasons = handshake.failedSubsystems.join(", ");
      toast.error(
        `Pre-Flight Safety Interlock: ${reasons} failed readiness check. Please resolve before starting.`,
      );
      return;
    }

    // 3. Initialize driving session (with automatic offline fallback in Browser AI mode)
    const deviceLabel = isMobileDevice ? "MOBILE_PORTRAIT" : "DESKTOP_HUD";

    if (handshake.persistenceMode === "OFFLINE_QUEUED") {
      const provisional = startOfflineSession();
      if (provisional) {
        isMonitoringAudioAllowedRef.current = true;
        activeSessionCodeRef.current = provisional.sessionCode;
        setHasActiveSession(true);
        toast.info(
          `Offline mode active: local monitoring session #${provisional.sessionCode} started (queued for sync).`,
        );
      }
      return;
    }

    try {
      const startRes = await fetch("/api/sessions/start", {
        method: "POST",
        headers: { "Content-Type": "application/json", [EXPECTED_USER_HEADER]: driverId },
        body: JSON.stringify({
          engineType: "BROWSER",
          mode: "HYBRID",
          device: deviceLabel,
        }),
      });

      if (!startRes.ok) {
        throw new Error(`Session start returned HTTP ${startRes.status}`);
      }

      const data = await startRes.json();
      if (data?.sessionCode) {
        isMonitoringAudioAllowedRef.current = true;
        activeSessionCodeRef.current = data.sessionCode;
        setHasActiveSession(true);
        setBrowserSessionCode(data.sessionCode);
        toast.success(`Monitoring Session Initialized: #${data.sessionCode}`);
      }
    } catch {
      const provisional = startOfflineSession();
      if (provisional) {
        isMonitoringAudioAllowedRef.current = true;
        activeSessionCodeRef.current = provisional.sessionCode;
        setHasActiveSession(true);
        toast.info(
          `Offline mode active: local monitoring session #${provisional.sessionCode} started (queued for sync).`,
        );
      }
    }
  }, [
    isSwitchingEngine,
    unlockAudio,
    audioEngine,
    resetSessionStats,
    clearChartHistory,
    runtimeMode,
    pythonLocal,
    setHasActiveSession,
    cameraState,
    startCamera,
    browserEngineStatus,
    videoRef,
    opticalQuality,
    isAudioUnlocked,
    isMobileDevice,
    startOfflineSession,
    activeSessionCodeRef,
    setBrowserSessionCode,
    queueBrowserSessionEnd,
    sessionStartWallMsRef,
    driverId,
  ]);

  // Stop live monitoring, persist full session summary ONCE & clear cockpit
  const handleStopMonitoring = useCallback(async () => {
    // Disarm audio gate synchronously FIRST so no late frame/event can re-trigger alarms
    isMonitoringAudioAllowedRef.current = false;
    audioEngine?.resetSilent();

    const code = activeSessionCodeRef.current;
    if (code) {
      activeSessionCodeRef.current = null;
      setHasActiveSession(false);
    }

    if (runtimeMode === "python-local") {
      await pythonLocal.stop();
      setHasActiveSession(false);
      toast.success("Local Python AI stopped & hardware camera released.");
    } else {
      if (code) {
        const elapsedSec =
          sessionStartWallMsRef.current > 0
            ? Math.max(1, Math.round((Date.now() - sessionStartWallMsRef.current) / 1000))
            : Math.max(1, streamDurationSec);
        const resolvedDurationSec = Math.max(streamDurationSec, elapsedSec);
        queueBrowserSessionEnd(resolvedDurationSec);
        toast.success(`Session ${code} ended & queued for persistence (${resolvedDurationSec}s).`);
      }
      stopBrowserMonitoring();
      stopCamera();
    }

    // Re-silence after async teardown completes
    isMonitoringAudioAllowedRef.current = false;
    audioEngine?.resetSilent();

    resetSessionStats();
    clearChartHistory();
    setCapturedSnapshot(null);
    setIsSnapshotOpen(false);
    setShowInlineCalibration(false);
    setSrAnnouncement("");
    lastAnnouncedStateRef.current = "NORMAL";
    handledEventIdsRef.current.clear();
  }, [
    audioEngine,
    activeSessionCodeRef,
    setHasActiveSession,
    runtimeMode,
    pythonLocal,
    sessionStartWallMsRef,
    streamDurationSec,
    queueBrowserSessionEnd,
    stopBrowserMonitoring,
    stopCamera,
    resetSessionStats,
    clearChartHistory,
  ]);

  const handleExportBrowserTelemetry = useCallback(() => {
    const jsonl = exportBrowserTelemetryJsonl();
    if (!jsonl.trim()) {
      toast.info("No Browser AI telemetry frames recorded yet. Start monitoring first.");
      return;
    }
    const now = new Date();
    const pad = (n: number) => String(n).padStart(2, "0");
    const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
    const filename = `browser_session_${stamp}.jsonl`;
    const blob = new Blob([jsonl], { type: "application/x-ndjson;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success(`Exported ${browserRecordedFrames.toLocaleString()} frames to ${filename}`);
  }, [exportBrowserTelemetryJsonl, browserRecordedFrames]);

  const handleCaptureSnapshot = useCallback(async () => {
    if (cameraState !== "active") {
      toast.error("Camera must be active to capture a frame snapshot.");
      return;
    }

    setIsCapturing(true);
    try {
      const frame = await captureSnapshot({
        format: "image/jpeg",
        quality: 0.92,
        cropToAspectRatio: viewOrientation === "portrait" ? 9 / 16 : undefined,
      });

      if (frame) {
        setCapturedSnapshot(frame);
        setIsSnapshotOpen(true);
        toast.success(
          `Captured ${frame.width}×${frame.height} frame (${(frame.sizeBytes / 1024).toFixed(0)} KB)`,
        );
      }
    } catch {
      toast.error("Error occurred while capturing frame.");
    } finally {
      setIsCapturing(false);
    }
  }, [cameraState, captureSnapshot, viewOrientation]);

  const handleToggleCalibration = useCallback(() => {
    setShowInlineCalibration((prev) => !prev);
  }, []);

  const handlePauseCamera = useCallback(() => {
    setBackgroundSuspended(false);
    isMonitoringAudioAllowedRef.current = false;
    audioEngine?.resetSilent();
    pauseBrowserMonitoring();
    pauseSessionClock();
    pauseCamera();
  }, [audioEngine, pauseBrowserMonitoring, pauseSessionClock, pauseCamera]);

  const handleResumeCamera = useCallback(() => {
    setBackgroundSuspended(false);
    isMonitoringAudioAllowedRef.current = true;
    resumeBrowserMonitoring();
    resumeCamera();
  }, [resumeBrowserMonitoring, resumeCamera]);

  // Browsers stop animation frames in hidden tabs, so Browser AI cannot watch the driver while
  // the tab is in the background. Pause explicitly (same path as the Pause button: audio
  // silenced, engine and session clock paused) and say why, rather than freezing on the last
  // reading. Resuming is the driver's choice (Resume button / Space), as in LocalMonitorShell;
  // it reuses the paused camera and engine, so no second camera or processing loop starts.
  // Local Python AI keeps running in the backend and is not paused.
  // Shared with LocalMonitorShell (D2), which also repeats the monitoring-lost tone.
  useMonitorSafetyState({
    isMonitoringLost,
    audioEngine,
    isMonitoringAudioAllowedRef,
    pauseWhenHidden: runtimeMode === "browser",
    isActive: cameraState === "active",
    onBackgroundPause: () => {
      handlePauseCamera();
      setBackgroundSuspended(true);
    },
  });

  const handleToggleFraming = useCallback(() => {
    setFramingMode((prev) => (prev === "cover" ? "fit" : "cover"));
  }, []);

  const handleToggleMirror = useCallback(() => {
    setIsMirrored((prev) => !prev);
  }, [setIsMirrored]);

  const handleCloseSnapshot = useCallback(() => {
    setIsSnapshotOpen(false);
  }, []);

  // Inline Calibration Action Handlers
  const handleInlineStartAllZones = useCallback(() => {
    const run = () => {
      if (runtimeMode === "browser") {
        startBrowserCalibration();
      } else {
        void pythonLocal.startCalibration(true, 4.0);
      }
    };
    if (effectiveCameraState !== "active") {
      handleStartMonitoring().then(run);
    } else {
      run();
    }
  }, [
    runtimeMode,
    effectiveCameraState,
    handleStartMonitoring,
    startBrowserCalibration,
    pythonLocal,
  ]);

  const handleInlineSkipZone = useCallback(() => {
    if (runtimeMode === "browser") {
      skipBrowserCalibrationStep();
    } else {
      void pythonLocal.skipCalibrationStep();
    }
  }, [runtimeMode, skipBrowserCalibrationStep, pythonLocal]);

  const handleInlineCancelCalibration = useCallback(() => {
    if (runtimeMode === "browser") {
      cancelBrowserCalibration();
    } else {
      void pythonLocal.cancelCalibration();
    }
  }, [runtimeMode, cancelBrowserCalibration, pythonLocal]);

  const handleInlineSingleZone = useCallback(
    (z: "CENTER" | "LEFT_MIRROR" | "RIGHT_MIRROR" | "DASHBOARD") => {
      const run = () => {
        if (runtimeMode === "browser") {
          recalibrateBrowserZone(z as PoseZone);
        } else {
          void pythonLocal.recalibrateZone(z, 4.0);
        }
      };
      if (effectiveCameraState !== "active") {
        handleStartMonitoring().then(run);
      } else {
        run();
      }
    },
    [runtimeMode, effectiveCameraState, handleStartMonitoring, recalibrateBrowserZone, pythonLocal],
  );

  const isPortrait = viewOrientation === "portrait";

  // What the driver and detailed views show
  const isDriverView = consoleMode === "cockpit";
  const phase = resolveMonitorPhase(
    effectiveCameraState,
    effectiveTelemetry !== null,
    isMonitoringLost,
  );
  const calibrationStep =
    phase !== "live"
      ? null
      : runtimeMode === "browser"
        ? resolveCalibrationStep(browserCalibrationPhase)
        : resolveCalibrationStep(null, pythonLocal.calibration);
  const status = resolveMonitorStatus(phase, effectiveTelemetry, calibrationStep);
  const liveTelemetry = phase === "live" ? effectiveTelemetry : null;
  // Calibration steps need a clear picture, and there is nothing to gauge yet.
  const showGauges = phase === "live" && status.tone !== "info";
  const showOverview = !isDriverView && inspectorTab === "overview" && !isFullscreen;
  const canPause = runtimeMode === "browser";
  const isRunning = effectiveCameraState === "active" || effectiveCameraState === "paused";

  const pythonQuality = liveTelemetry?.optical_quality;
  const frameQuality: FrameQuality | null =
    phase !== "live"
      ? null
      : runtimeMode === "browser"
        ? opticalQuality && {
            label: opticalQuality.overallQuality,
            isGood: ["EXCELLENT", "ACCEPTABLE"].includes(opticalQuality.overallQuality),
            luminance: opticalQuality.meanLuminance,
            blurVariance: opticalQuality.blurVarianceScore,
          }
        : pythonQuality
          ? {
              label: pythonQuality.status,
              isGood: ["EXCELLENT", "ACCEPTABLE", "OPTIMAL"].includes(pythonQuality.status),
              luminance: pythonQuality.mean_luminance,
              blurVariance: pythonQuality.blur_variance,
            }
          : null;

  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  const toggleView = () => handleConsoleModeChange(isDriverView ? "diagnostics" : "cockpit");
  const openTab = (tab: InspectorTab) => {
    if (!isDriverView) setInspectorTab(tab);
  };
  useMonitorShortcuts({
    space: () => {
      if (phase === "paused") handleResumeCamera();
      else if (phase === "ready" || phase === "lost") void handleStartMonitoring();
      else if (phase === "live" && canPause) handlePauseCamera();
      else if (phase === "live") {
        toast.info("Local Python AI can't be paused here. Use Stop to end the session.");
      }
    },
    c: () => {
      if (calibrationStep) handleInlineCancelCalibration();
      else if (phase === "live" || phase === "ready") {
        setShowInlineCalibration(true);
        handleInlineStartAllZones();
      }
    },
    t: () =>
      void testAllAlerts().then((played) => {
        if (!played) toast.info("Sounds can't be tested while muted or while a sound is playing.");
      }),
    a: toggleMute,
    m: toggleMute,
    l: toggleView,
    d: toggleView,
    f: () => void toggleFullscreen(),
    h: () => setShortcutsOpen(true),
    "1": () => openTab("overview"),
    "2": () => openTab("signals"),
    "3": () => openTab("testbench"),
    "4": () => openTab("setup"),
  });

  const standbyScreen =
    phase === "lost" ? (
      <CameraLostScreen
        onRestart={handleStartMonitoring}
        cause={
          runtimeMode === "browser" &&
          browserProcessingHealth === "PERSISTENT_FAILURE" &&
          cameraState === "active" &&
          !isFeedStalled
            ? "detection"
            : "camera"
        }
      />
    ) : phase === "paused" ? (
      <PausedScreen
        clockS={sessionView.history.clockS}
        onResume={handleResumeCamera}
        reason={backgroundSuspended && cameraState === "paused" ? "background" : "manual"}
      />
    ) : phase === "ready" ? (
      <ReadyScreen
        onStart={handleStartMonitoring}
        isCalibrated={isCalibrated}
        isMuted={audioMuted}
      />
    ) : null;

  return (
    <div
      ref={containerRef}
      className={cn("flex w-full flex-col gap-3.5", !isFullscreen && "@container")}
    >
      {/* Centralized Screen-Reader Assertive Announcer for Safety State Changes */}
      <div role="alert" aria-live="assertive" aria-atomic="true" className="sr-only">
        {srAnnouncement}
      </div>

      {/* 1. Compact Command Bar & Expandable Readiness Checklist (Hidden in Fullscreen) */}
      {!isFullscreen && (
        <MonitorHeaderBar
          consoleMode={consoleMode}
          onConsoleModeChange={handleConsoleModeChange}
          runtimeMode={runtimeMode}
          cameraActive={effectiveCameraState === "active"}
          cameraResolutionLabel={
            resolution ? `${resolution.width}×${resolution.height}` : "640×480"
          }
          faceDetected={Boolean(effectiveTelemetry?.face_detected)}
          isCalibrated={isCalibrated}
          centerEarBaseline={centerEarBaseline}
          connectionStatus={runtimeMode === "browser" ? "connected" : pythonLocal.connectionStatus}
          backendProcessingStatus={effectiveProcessingStatus}
          isStale={isMonitoringLost}
          rttMs={0}
          audioStatus={audioStatus}
          audioMuted={audioMuted}
          browserSyncStatus={browserSyncStatus}
          showInlineCalibration={showInlineCalibration}
          onToggleCalibration={handleToggleCalibration}
          onUnlockAudio={unlockAudio}
          shortcuts={SHORTCUTS}
          shortcutsOpen={shortcutsOpen}
          onShortcutsOpenChange={setShortcutsOpen}
        />
      )}

      {/* Local Python AI Connection Warning Banner */}
      {!isFullscreen && runtimeMode === "python-local" && pythonLocal.error && (
        <div
          role="region"
          aria-label="Local Python Telemetry Notice"
          className="p-3.5 rounded-2xl border border-amber-500/40 bg-amber-500/10 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs"
        >
          <div className="space-y-0.5">
            <div className="font-bold text-foreground flex items-center gap-1.5">
              <AlertTriangle className="size-4 text-amber-500 shrink-0" aria-hidden="true" />
              <span>Local Python Telemetry Stream Issue</span>
            </div>
            <p className="text-muted-foreground">{pythonLocal.error}</p>
          </div>
          {pythonLocal.isRunning && (
            <Button
              size="sm"
              variant="outline"
              onClick={() => pythonLocal.reconnectWebSocket()}
              className="min-h-11 sm:h-8 sm:min-h-0 text-xs gap-1.5 shrink-0"
            >
              <RefreshCw className="size-3.5" aria-hidden="true" /> Retry Telemetry WS
            </Button>
          )}
        </div>
      )}

      {/* Error Display Card if hardware camera error occurs */}
      {cameraError && <CameraErrorDisplay error={cameraError} onRetry={handleStartMonitoring} />}

      {!isFullscreen &&
        (isDriverView ? (
          <DriverStatusBar
            status={status}
            clockS={sessionView.history.clockS}
            isMuted={audioMuted}
            audioStatus={audioStatus}
            isCalibrated={isCalibrated}
            onCalibrate={handleToggleCalibration}
          />
        ) : (
          <InspectorTabs
            activeTab={inspectorTab}
            onTabChange={setInspectorTab}
            panelId={MONITOR_PANEL_ID}
          />
        ))}

      {/* The camera stays mounted in one place while the panels around it change with the view */}
      <div
        id={MONITOR_PANEL_ID}
        role={isDriverView ? undefined : "tabpanel"}
        aria-label={isDriverView ? undefined : "Detailed view"}
        className="flex flex-col gap-3"
      >
        <div
          className={cn(
            "grid grid-cols-1 items-start gap-3",
            showOverview && "@2xl:grid-cols-2 @5xl:grid-cols-[15rem_minmax(0,1fr)_16rem]",
            !isFullscreen &&
              !isDriverView &&
              !showOverview &&
              (isPortrait ? "@3xl:grid-cols-2" : "@4xl:grid-cols-[7fr_5fr]"),
          )}
        >
          {/* Camera column */}
          <div
            className={cn(
              "flex min-w-0 flex-col gap-3",
              showOverview && "@2xl:col-span-2 @5xl:col-span-1",
            )}
          >
            {/* Compact Inline 4-Zone Calibration Bar */}
            {!isFullscreen && showInlineCalibration && (
              <MonitorInlineCalibrationBar
                runtimeMode={runtimeMode}
                browserCalibrationPhase={browserCalibrationPhase}
                pythonCalibration={pythonLocal.calibration}
                onStartAllZones={handleInlineStartAllZones}
                onSkipZone={handleInlineSkipZone}
                onCancelCalibration={handleInlineCancelCalibration}
                onRecalibrateSingleZone={handleInlineSingleZone}
              />
            )}

            {/* Camera Viewport */}
            <div className="relative">
              <CameraView
                videoRef={videoRef}
                cameraState={effectiveCameraState}
                previewMode={runtimeMode === "python-local" ? "mjpeg" : "video"}
                mjpegUrl={runtimeMode === "python-local" ? pythonLocal.mjpegPreviewUrl : null}
                alertState={cameraAlertState(status)}
                large={isDriverView}
                standby={standbyScreen}
                isStale={isMonitoringLost}
                isMirrored={isMirrored}
                framingMode={framingMode}
                viewOrientation={viewOrientation}
                isFullscreen={isFullscreen}
                opticalQuality={opticalQuality}
                onStartClick={handleStartMonitoring}
              >
                {phase === "live" && !isFullscreen && !isDriverView && (
                  <div className="pointer-events-none absolute inset-x-3 top-3 z-10 flex flex-wrap items-center gap-1.5">
                    <MonitorOverlayStateBadge
                      runtimeMode={runtimeMode}
                      browserEngineStatus={browserEngineStatus}
                      pythonConnectionStatus={pythonLocal.connectionStatus}
                      effectiveTelemetry={effectiveTelemetry}
                      effectiveProcessingStatus={effectiveProcessingStatus}
                    />
                    {effectiveTelemetry && (
                      <Badge
                        variant="outline"
                        className="bg-black/75 backdrop-blur-md border-white/20 text-white text-[10px] font-mono px-2 py-0.5"
                      >
                        {effectiveTelemetry.pose_zone}
                      </Badge>
                    )}
                  </div>
                )}

                {isFullscreen && (
                  <FullscreenDriverOverlay
                    telemetry={effectiveTelemetry}
                    status={status}
                    showGauges={showGauges}
                  >
                    {isRunning ? (
                      <Button
                        variant="secondary"
                        onClick={handleStopMonitoring}
                        className="min-h-11 px-4"
                      >
                        Stop
                      </Button>
                    ) : (
                      <span />
                    )}
                    <div className="flex items-center gap-2">
                      {audioStatus === "blocked" ? (
                        <Button
                          size="icon"
                          variant="secondary"
                          onClick={() => unlockAudio()}
                          className="size-11"
                          title="Enable alert sound"
                          aria-label="Enable alert sound"
                        >
                          <VolumeX aria-hidden="true" />
                        </Button>
                      ) : (
                        <Button
                          size="icon"
                          variant="secondary"
                          onClick={toggleMute}
                          className="size-11"
                          title={
                            audioMuted
                              ? "Unmute alert audio"
                              : "Mute alert audio (the critical alarm still sounds)"
                          }
                          aria-label={
                            audioMuted
                              ? "Unmute alert audio"
                              : "Mute alert audio (the critical alarm still sounds)"
                          }
                        >
                          {audioMuted ? (
                            <VolumeX aria-hidden="true" />
                          ) : (
                            <Volume2 aria-hidden="true" />
                          )}
                        </Button>
                      )}
                      <Button
                        size="icon"
                        variant="secondary"
                        onClick={handleToggleFraming}
                        className="size-11"
                        title={
                          framingMode === "cover" ? "Show the whole picture" : "Fill the screen"
                        }
                        aria-label={
                          framingMode === "cover" ? "Show the whole picture" : "Fill the screen"
                        }
                      >
                        <Crop aria-hidden="true" />
                      </Button>
                      <Button
                        size="icon"
                        variant="secondary"
                        onClick={toggleFullscreen}
                        className="size-11"
                        title="Exit fullscreen"
                        aria-label="Exit fullscreen"
                      >
                        <Minimize2 aria-hidden="true" />
                      </Button>
                    </div>
                  </FullscreenDriverOverlay>
                )}
              </CameraView>

              {/* Under the camera on phones and in portrait, over its bottom edge otherwise */}
              {isDriverView && !isFullscreen && showGauges && (
                <DriverGauges
                  telemetry={liveTelemetry}
                  status={status}
                  className={cn(
                    "mt-3",
                    isPortrait
                      ? "@2xl:grid-cols-4"
                      : "@3xl:pointer-events-none @3xl:absolute @3xl:inset-x-4 @3xl:bottom-4 @3xl:z-10 @3xl:mt-0 @3xl:grid-cols-4",
                  )}
                />
              )}
            </div>

            {/* Controls come right after the camera on narrow screens */}
            {!isFullscreen && (
              <div className={cn("flex flex-col gap-3", showOverview && "@5xl:order-last")}>
                <CameraControls
                  cameraState={effectiveCameraState}
                  isMirrored={isMirrored}
                  framingMode={framingMode}
                  isFullscreen={isFullscreen}
                  onStart={handleStartMonitoring}
                  onStop={handleStopMonitoring}
                  onPause={canPause ? handlePauseCamera : undefined}
                  onResume={canPause ? handleResumeCamera : undefined}
                  onSwitchFacing={switchFacingMode}
                  onCaptureSnapshot={handleCaptureSnapshot}
                  onToggleFraming={handleToggleFraming}
                  onToggleFullscreen={toggleFullscreen}
                  onToggleMirror={handleToggleMirror}
                  isCapturing={isCapturing}
                  audioStatus={audioStatus}
                  isMuted={audioMuted}
                  onToggleMute={toggleMute}
                  onUnlockAudio={unlockAudio}
                  volume={audioVolume}
                  onSetVolume={setAudioVolume}
                />

                <CameraStatus
                  cameraState={effectiveCameraState}
                  resolution={resolution}
                  facingMode={facingMode}
                  durationSec={Math.floor(sessionView.history.clockS)}
                  runtimeLabel={
                    runtimeMode === "browser" ? "On-Device Privacy AI" : "Local Python OpenCV AI"
                  }
                />
              </div>
            )}

            {showOverview && (
              <EarTracePanel telemetry={liveTelemetry} history={sessionView.history} />
            )}
          </div>

          {showOverview && (
            <>
              <div className="grid gap-3 @5xl:order-first">
                <DetailedStatusPanels
                  telemetry={liveTelemetry}
                  status={status}
                  quality={frameQuality}
                />
              </div>
              <div className="grid gap-3">
                <DetailedSignalPanels telemetry={liveTelemetry} />
              </div>
            </>
          )}

          {/* Signals, Testbench and Setup tabs */}
          {!isDriverView && !showOverview && !isFullscreen && (
            <InspectorWorkspace
              activeTab={inspectorTab}
              telemetry={effectiveTelemetry}
              cameraState={effectiveCameraState}
              runtimeMode={runtimeMode}
              onSwitchRuntimeMode={handleSwitchRuntimeMode}
              isSwitchingEngine={isSwitchingEngine}
              latencyDiagnostics={null}
              isStale={isMonitoringLost}
              volume={audioVolume}
              onSetVolume={setAudioVolume}
              onTestAudioTier={testAlert}
              chartHistory={chartHistory}
              devices={devices}
              selectedDeviceId={selectedDeviceId}
              onSelectDevice={selectDevice}
              onRefreshDevices={refreshDevices}
              viewOrientation={viewOrientation}
              onOrientationChange={setViewOrientation}
              hasActiveSession={hasActiveSession}
              browserRecordedFrames={browserRecordedFrames}
              onExportBrowserTelemetry={handleExportBrowserTelemetry}
            />
          )}
        </div>

        {showOverview && (
          <DetailedSessionPanels
            history={sessionView.history}
            aggregates={sessionView.aggregates}
          />
        )}
      </div>

      {/* Snapshot Preview Dialog */}
      <CameraSnapshotPreview
        frame={capturedSnapshot}
        isOpen={isSnapshotOpen}
        onClose={handleCloseSnapshot}
      />
    </div>
  );
}
