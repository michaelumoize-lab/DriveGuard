"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { CameraControls } from "@/components/camera/camera-controls";
import { CameraErrorDisplay } from "@/components/camera/camera-error";
import { CameraSnapshotPreview } from "@/components/camera/camera-snapshot-preview";
import { CameraStatus } from "@/components/camera/camera-status";
import { CameraView } from "@/components/camera/camera-view";
import { Badge } from "@/components/ui/badge";
import { useBrowserDetection } from "@/hooks/use-browser-detection";
import { useCalibrationFitNotice } from "@/hooks/use-calibration-fit-notice";
import { useCamera } from "@/hooks/use-camera";
import { useCameraSnapshot } from "@/hooks/use-camera-snapshot";
import { useDriveGuardAudio } from "@/hooks/use-driveguard-audio";
import { useFullscreen } from "@/hooks/use-fullscreen";
import { useInlineCalibration } from "@/hooks/use-inline-calibration";
import { useMonitorAlerts } from "@/hooks/use-monitor-alerts";
import { useMonitorLayout } from "@/hooks/use-monitor-layout";
import { useMonitorSafetyState } from "@/hooks/use-monitor-safety-state";
import { useMonitorSessionActions } from "@/hooks/use-monitor-session-actions";
import { useMonitorSessionLifecycle } from "@/hooks/use-monitor-session-lifecycle";
import { useMonitorShortcuts } from "@/hooks/use-monitor-shortcuts";
import { usePythonLocalEngine } from "@/hooks/use-python-local-engine";
import { useSessionFlush } from "@/hooks/use-session-flush";
import { convertBrowserTelemetryToFrameTelemetry, type DriverBehaviourProfileData } from "@/lib/ai";
import { resolveAlertSoundInput } from "@/lib/audio/telemetry-alert";
import { downloadTextFile } from "@/lib/monitor/download-text-file";
import { isBrowserMonitoringLost } from "@/lib/monitor/monitor-safety";
import {
  cameraAlertState,
  resolveCalibrationStep,
  resolveMonitorPhase,
  resolveMonitorStatus,
} from "@/lib/monitor/monitor-view-model";
import { cn } from "@/lib/utils";
import type { FrameTelemetry } from "@/types/telemetry";
import { CalibrationFitNotice } from "./calibration-fit-notice";
import {
  DetailedSessionPanels,
  DetailedSignalPanels,
  DetailedStatusPanels,
  EarTracePanel,
} from "./detailed-view";
import { DriverGauges, DriverStatusBar, FullscreenDriverOverlay } from "./driver-view";
import { browserFrameQuality, pythonFrameQuality } from "./frame-quality";
import { FullscreenControls } from "./fullscreen-controls";
import { InspectorTabs, InspectorWorkspace, type InspectorTab } from "./inspector-workspace";
import { MonitorHeaderBar } from "./monitor-header-bar";
import { MonitorInlineCalibrationBar } from "./monitor-inline-calibration-bar";
import { MonitorOverlayStateBadge } from "./monitor-overlay-badge";
import type { UnifiedLiveMonitorProps } from "./monitor-types";
import { PythonTelemetryNotice } from "./python-telemetry-notice";
import type { Shortcut } from "./shortcuts-dialog";
import { CameraLostScreen, PausedScreen, ReadyScreen } from "./standby-screens";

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

/** Local time as `20261219_143005`, safe in a file name. */
function formatFileTimestamp(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  const day = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}`;
  return `${day}_${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}

const notifyNoFullscreen = () =>
  void toast.info("Fullscreen mode is not supported by your browser window policy.");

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
  const {
    runtimeMode,
    setRuntimeMode,
    viewOrientation,
    setViewOrientation,
    consoleMode,
    handleConsoleModeChange,
    inspectorTab,
    setInspectorTab,
    framingMode,
    setFramingMode,
    isMobileDevice,
  } = useMonitorLayout({
    initialConsoleMode,
    initialInspectorTab,
    initialRuntimeMode,
    initialOrientation,
  });
  const [showInlineCalibration, setShowInlineCalibration] = useState(false);

  const initialPythonResolved =
    initialPythonProfile ??
    (initialDriverProfile?.engineType === "PYTHON" ? initialDriverProfile : null);
  const [pythonIsCalibrated, setPythonIsCalibrated] = useState<boolean>(
    Boolean(initialPythonResolved?.isCalibrated)
  );
  const [pythonCenterEarBaseline, setPythonCenterEarBaseline] = useState<number>(
    initialPythonResolved?.centerEarMedian ?? 0.285
  );

  // Web Audio Alert & Sound Synthesizer Subsystem
  const audio = useDriveGuardAudio({
    masterVolume: 0.8,
    initialMuted: initialPreferences?.audioAlertsEnabled === false,
  });
  const { isMuted: audioMuted, audioStatus, toggleMute, unlockAudio, engine: audioEngine } = audio;

  // Session lifecycle, accumulators, and 60s chart ring buffer
  const session = useMonitorSessionLifecycle();
  const { activeSessionCodeRef, hasActiveSession, sessionView, pauseSessionClock } = session;
  const { recordTelemetryFrame } = session;

  const isMonitoringAudioAllowedRef = useRef<boolean>(false);
  // Set when monitoring was paused because the tab went into the background (C2).
  const [backgroundSuspended, setBackgroundSuspended] = useState<boolean>(false);

  // 1. Browser Camera Hook (strictly for Browser AI — never invoked in python-local mode)
  const camera = useCamera({
    idealWidth: 640,
    idealHeight: 480,
    idealFps: 25,
    defaultFacingMode: "user",
    mirrored: true,
  });
  const { videoRef, cameraState, opticalQuality, isFeedStalled, pauseCamera, resumeCamera } =
    camera;

  const { srAnnouncement, handleSafetyEvent, handleBrowserSafetyAlert, resetAlerts } =
    useMonitorAlerts({ audioEngine, isMonitoringAudioAllowedRef, session });

  // 2A. Browser-Side AI Detection Hook (On-Device MediaPipe WASM — offline-ready)
  const initialBrowserProfile =
    initialDriverProfile && initialDriverProfile.engineType !== "PYTHON"
      ? initialDriverProfile
      : null;

  const browser = useBrowserDetection({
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
        { id: "browser-calibration-completed-toast" }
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

  const {
    engineStatus: browserEngineStatus,
    processingHealth: browserProcessingHealth,
    telemetry: browserTelemetry,
    calibrationPhase: browserCalibrationPhase,
    sessionCode: browserSessionCode,
    startMonitoring: startBrowserMonitoring,
    pauseMonitoring: pauseBrowserMonitoring,
    resumeMonitoring: resumeBrowserMonitoring,
    stopMonitoring: stopBrowserMonitoring,
    setOpticalQuality: setBrowserOpticalQuality,
  } = browser;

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
      ? browser.isCalibrated
      : pythonLocal.isCalibrated || pythonIsCalibrated;
  const centerEarBaseline =
    runtimeMode === "browser"
      ? (browser.activeProfile?.centerEarMedian ?? initialBrowserProfile?.centerEarMedian ?? 0.285)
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

  useSessionFlush({
    runtimeMode,
    streamDurationSec: camera.streamDurationSec,
    queueBrowserSessionEnd: browser.queueSessionEnd,
    audioEngine,
    isMonitoringAudioAllowedRef,
    session,
  });

  const { isFullscreen, toggleFullscreen } = useFullscreen(containerRef, notifyNoFullscreen);

  const isPortrait = viewOrientation === "portrait";
  const {
    snapshot,
    isSnapshotOpen,
    isCapturing,
    handleCaptureSnapshot,
    closeSnapshot,
    clearSnapshot,
  } = useCameraSnapshot(camera, isPortrait);

  const handleStopped = useCallback(() => {
    clearSnapshot();
    setShowInlineCalibration(false);
    resetAlerts();
  }, [clearSnapshot, resetAlerts]);

  const {
    isSwitchingEngine,
    handleStartMonitoring,
    handleStopMonitoring,
    handleSwitchRuntimeMode,
  } = useMonitorSessionActions({
    driverId,
    runtimeMode,
    setRuntimeMode,
    isMobileDevice,
    camera,
    browser,
    pythonLocal,
    audio,
    session,
    isMonitoringAudioAllowedRef,
    onStopped: handleStopped,
  });

  const handleExportBrowserTelemetry = () => {
    const jsonl = browser.exportTelemetryJsonl();
    if (!jsonl.trim()) {
      toast.info("No Browser AI telemetry frames recorded yet. Start monitoring first.");
      return;
    }
    const filename = `browser_session_${formatFileTimestamp(new Date())}.jsonl`;
    downloadTextFile(filename, jsonl, "application/x-ndjson;charset=utf-8");
    const frames = browser.recordedFrameCount.toLocaleString();
    toast.success(`Exported ${frames} frames to ${filename}`);
  };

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
  }, [setFramingMode]);

  const { setIsMirrored } = camera;
  const handleToggleMirror = useCallback(() => {
    setIsMirrored((prev) => !prev);
  }, [setIsMirrored]);

  const calibration = useInlineCalibration({
    runtimeMode,
    isCameraActive: effectiveCameraState === "active",
    browser,
    pythonLocal,
    startMonitoring: handleStartMonitoring,
  });

  // What the driver and detailed views show
  const isDriverView = consoleMode === "cockpit";
  const phase = resolveMonitorPhase(
    effectiveCameraState,
    effectiveTelemetry !== null,
    isMonitoringLost
  );
  const calibrationStep =
    phase !== "live"
      ? null
      : runtimeMode === "browser"
        ? resolveCalibrationStep(browserCalibrationPhase)
        : resolveCalibrationStep(null, pythonLocal.calibration);
  const status = resolveMonitorStatus(phase, effectiveTelemetry, calibrationStep);
  const liveTelemetry = phase === "live" ? effectiveTelemetry : null;
  const fitNotice = useCalibrationFitNotice({
    fit: liveTelemetry?.calibration_fit,
    phase,
    status,
    profileKey: runtimeMode,
  });
  // Calibration steps need a clear picture, and there is nothing to gauge yet.
  const showGauges = phase === "live" && status.tone !== "info";
  const showOverview = !isDriverView && inspectorTab === "overview" && !isFullscreen;
  const canPause = runtimeMode === "browser";
  const isRunning = effectiveCameraState === "active" || effectiveCameraState === "paused";

  const frameQuality =
    phase !== "live"
      ? null
      : runtimeMode === "browser"
        ? browserFrameQuality(opticalQuality)
        : pythonFrameQuality(liveTelemetry);

  const handleRecalibrate = () => {
    setShowInlineCalibration(true);
    calibration.startAllZones();
  };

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
      if (calibrationStep) calibration.cancel();
      else if (phase === "live" || phase === "ready") handleRecalibrate();
    },
    t: () =>
      void audio.testAllAlerts().then((played) => {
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
            camera.resolution ? `${camera.resolution.width}×${camera.resolution.height}` : "640×480"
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
          browserSyncStatus={browser.syncStatus}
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
        <PythonTelemetryNotice
          message={pythonLocal.error}
          onRetry={pythonLocal.isRunning ? () => pythonLocal.reconnectWebSocket() : undefined}
        />
      )}

      {/* Error Display Card if hardware camera error occurs */}
      {camera.error && <CameraErrorDisplay error={camera.error} onRetry={handleStartMonitoring} />}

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

      {!isFullscreen && (
        <CalibrationFitNotice
          kind={fitNotice.kind}
          onRecalibrate={handleRecalibrate}
          onDismiss={fitNotice.dismiss}
        />
      )}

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
              (isPortrait ? "@3xl:grid-cols-2" : "@4xl:grid-cols-[7fr_5fr]")
          )}
        >
          {/* Camera column */}
          <div
            className={cn(
              "flex min-w-0 flex-col gap-3",
              showOverview && "@2xl:col-span-2 @5xl:col-span-1"
            )}
          >
            {/* Compact Inline 4-Zone Calibration Bar */}
            {!isFullscreen && showInlineCalibration && (
              <MonitorInlineCalibrationBar
                runtimeMode={runtimeMode}
                browserCalibrationPhase={browserCalibrationPhase}
                pythonCalibration={pythonLocal.calibration}
                onStartAllZones={calibration.startAllZones}
                onSkipZone={calibration.skipZone}
                onCancelCalibration={calibration.cancel}
                onRecalibrateSingleZone={calibration.recalibrateZone}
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
                isMirrored={camera.isMirrored}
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
                    notice={
                      <CalibrationFitNotice
                        overCamera
                        kind={fitNotice.kind}
                        onRecalibrate={handleRecalibrate}
                        onDismiss={fitNotice.dismiss}
                      />
                    }
                  >
                    <FullscreenControls
                      isRunning={isRunning}
                      audioStatus={audioStatus}
                      isMuted={audioMuted}
                      framingMode={framingMode}
                      onStop={handleStopMonitoring}
                      onUnlockAudio={() => unlockAudio()}
                      onToggleMute={toggleMute}
                      onToggleFraming={handleToggleFraming}
                      onExitFullscreen={toggleFullscreen}
                    />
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
                      : "@3xl:pointer-events-none @3xl:absolute @3xl:inset-x-4 @3xl:bottom-4 @3xl:z-10 @3xl:mt-0 @3xl:grid-cols-4"
                  )}
                />
              )}
            </div>

            {/* Controls come right after the camera on narrow screens */}
            {!isFullscreen && (
              <div className={cn("flex flex-col gap-3", showOverview && "@5xl:order-last")}>
                <CameraControls
                  cameraState={effectiveCameraState}
                  isMirrored={camera.isMirrored}
                  framingMode={framingMode}
                  isFullscreen={isFullscreen}
                  onStart={handleStartMonitoring}
                  onStop={handleStopMonitoring}
                  onPause={canPause ? handlePauseCamera : undefined}
                  onResume={canPause ? handleResumeCamera : undefined}
                  onSwitchFacing={camera.switchFacingMode}
                  onCaptureSnapshot={handleCaptureSnapshot}
                  onToggleFraming={handleToggleFraming}
                  onToggleFullscreen={toggleFullscreen}
                  onToggleMirror={handleToggleMirror}
                  isCapturing={isCapturing}
                  audioStatus={audioStatus}
                  isMuted={audioMuted}
                  onToggleMute={toggleMute}
                  onUnlockAudio={unlockAudio}
                  volume={audio.volume}
                  onSetVolume={audio.setVolume}
                />

                <CameraStatus
                  cameraState={effectiveCameraState}
                  resolution={camera.resolution}
                  facingMode={camera.facingMode}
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
              volume={audio.volume}
              onSetVolume={audio.setVolume}
              onTestAudioTier={audio.testAlert}
              chartHistory={session.chartHistory}
              devices={camera.devices}
              selectedDeviceId={camera.selectedDeviceId}
              onSelectDevice={camera.selectDevice}
              onRefreshDevices={camera.refreshDevices}
              viewOrientation={viewOrientation}
              onOrientationChange={setViewOrientation}
              hasActiveSession={hasActiveSession}
              browserRecordedFrames={browser.recordedFrameCount}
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
      <CameraSnapshotPreview frame={snapshot} isOpen={isSnapshotOpen} onClose={closeSnapshot} />
    </div>
  );
}
