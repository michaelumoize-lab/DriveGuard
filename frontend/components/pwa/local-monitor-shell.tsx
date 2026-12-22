"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Minimize2 } from "lucide-react";
import { toast } from "sonner";
import { CameraControls } from "@/components/camera/camera-controls";
import { CameraErrorDisplay } from "@/components/camera/camera-error";
import { CameraSnapshotPreview } from "@/components/camera/camera-snapshot-preview";
import { CameraStatus } from "@/components/camera/camera-status";
import { CameraView } from "@/components/camera/camera-view";
import { CalibrationFitNotice } from "@/components/monitor/calibration-fit-notice";
import {
  DriverGauges,
  DriverStatusBar,
  FullscreenDriverOverlay,
} from "@/components/monitor/driver-view";
import { ShortcutsDialog, type Shortcut } from "@/components/monitor/shortcuts-dialog";
import { CameraLostScreen, PausedScreen, ReadyScreen } from "@/components/monitor/standby-screens";
import { Button } from "@/components/ui/button";
import { useBrowserDetection } from "@/hooks/use-browser-detection";
import { useCalibrationFitNotice } from "@/hooks/use-calibration-fit-notice";
import { useCamera } from "@/hooks/use-camera";
import { useDriveGuardAudio } from "@/hooks/use-driveguard-audio";
import { useFullscreen } from "@/hooks/use-fullscreen";
import { useLocalDriverSlots } from "@/hooks/use-local-driver-slots";
import { useMonitorSafetyState } from "@/hooks/use-monitor-safety-state";
import { useMonitorShortcuts } from "@/hooks/use-monitor-shortcuts";
import { useOnlineStatus } from "@/hooks/use-online-status";
import {
  convertBrowserTelemetryToFrameTelemetry,
  DrowsinessState,
  type AlertTransition,
  type DecisionResult,
  type DetectionTelemetry,
} from "@/lib/ai";
import { resolveAlertSoundInput } from "@/lib/audio/telemetry-alert";
import { downloadTextFile } from "@/lib/monitor/download-text-file";
import { isBrowserMonitoringLost } from "@/lib/monitor/monitor-safety";
import {
  cameraAlertState,
  resolveCalibrationStep,
  resolveMonitorPhase,
  resolveMonitorStatus,
} from "@/lib/monitor/monitor-view-model";
import { localOnlyProfileStore } from "@/lib/pwa/local-profile-slots";
import type { SensitivityLevel } from "@/lib/sensitivity-level";
import { cn } from "@/lib/utils";
import type { CapturedFrame } from "@/types/camera";
import { LocalCalibrationBanner } from "./local-calibration-banner";
import { LocalExportCard } from "./local-export-card";
import { LocalForegroundNotice } from "./local-foreground-notice";
import { LocalMonitorHeader } from "./local-monitor-header";

/** Tailwind `lg`: from this width on, the screen is treated as a desktop. */
const DESKTOP_MIN_WIDTH_PX = 1024;

const SHORTCUTS: readonly Shortcut[] = [
  [["Space"], "Start, pause or resume"],
  [["C"], "Calibrate, or cancel it"],
  [["A", "M"], "Mute or unmute"],
  [["T"], "Test the alert sounds"],
  [["F"], "Fullscreen"],
  [["H"], "Show this list"],
];

export function LocalMonitorShell() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { slots, activeSlotId, activeSlotLabel, selectSlot, createSlot, clearActiveSlot } =
    useLocalDriverSlots();

  const [sensitivityLevel, setSensitivityLevel] = useState<SensitivityLevel>("STANDARD");
  const [mirrorSuppression, setMirrorSuppression] = useState<boolean>(true);
  const isOnline = useOnlineStatus();
  const [backgroundSuspended, setBackgroundSuspended] = useState<boolean>(false);

  const [viewOrientation, setViewOrientation] = useState<"portrait" | "landscape">("portrait");
  const [framingMode, setFramingMode] = useState<"cover" | "fit">("cover");
  const { isFullscreen, toggleFullscreen } = useFullscreen(containerRef);
  const [showCalibrationBar, setShowCalibrationBar] = useState<boolean>(false);
  const [srAnnouncement, setSrAnnouncement] = useState<string>("");
  const [capturedSnapshot, setCapturedSnapshot] = useState<CapturedFrame | null>(null);
  const [isSnapshotOpen, setIsSnapshotOpen] = useState<boolean>(false);
  const [isCapturing, setIsCapturing] = useState<boolean>(false);

  const isMonitoringAudioAllowedRef = useRef<boolean>(false);
  const lastAnnouncedStateRef = useRef<string>("NORMAL");

  // Wide screens start in landscape. Set after mounting, because the server cannot know the width.
  useEffect(() => {
    queueMicrotask(() => {
      if (window.innerWidth >= DESKTOP_MIN_WIDTH_PX) setViewOrientation("landscape");
    });
  }, []);

  const {
    videoRef,
    cameraState,
    error: cameraError,
    devices,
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
    captureSnapshot,
  } = useCamera({
    autoStart: false,
    defaultFacingMode: "user",
    mirrored: true,
    idealWidth: 640,
    idealHeight: 480,
    idealFps: 25,
  });

  const {
    isMuted: audioMuted,
    volume: audioVolume,
    audioStatus,
    toggleMute,
    setVolume: setAudioVolume,
    unlockAudio,
    testAllAlerts,
    engine: audioEngine,
  } = useDriveGuardAudio({
    autoUnlockOnGesture: true,
    initialMuted: false,
  });

  const audioEngineRef = useRef(audioEngine);
  useEffect(() => {
    audioEngineRef.current = audioEngine;
  }, [audioEngine]);

  const handleBrowserSafetyAlert = useCallback(
    (decision: DecisionResult, t: DetectionTelemetry, transition?: AlertTransition) => {
      const isCritical = decision.state === DrowsinessState.CRITICAL_WARNING;
      const isWarning = decision.state === DrowsinessState.DROWSINESS_WARNING;
      if (!isCritical && !isWarning) return;

      const alertState = isCritical ? "CRITICAL" : "WARNING";
      const eventId =
        transition?.eventId ?? `evt_local_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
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
        setSrAnnouncement(
          isCritical
            ? "Critical drowsiness alert! Pull over safely when possible."
            : "Drowsiness warning: elevated eyelid closure detected."
        );
      }
    },
    [audioEngine]
  );

  const {
    engineStatus: browserEngineStatus,
    processingHealth: browserProcessingHealth,
    telemetry: browserTelemetry,
    calibration: browserCalibrationPhase,
    isCalibrated,
    activeProfile,
    storageMode,
    startMonitoring: startBrowserMonitoring,
    pauseMonitoring: pauseBrowserMonitoring,
    resumeMonitoring: resumeBrowserMonitoring,
    stopMonitoring: stopBrowserMonitoring,
    startCalibration: startBrowserCalibration,
    skipCalibrationStep: skipBrowserCalibrationStep,
    cancelCalibration: cancelBrowserCalibration,
    setOpticalQuality: pushBrowserOpticalQuality,
    recordedFrameCount: browserRecordedFrames,
    exportTelemetryJsonl,
  } = useBrowserDetection({
    driverId: activeSlotId,
    profileStore: localOnlyProfileStore,
    offlineOnly: true,
    autoStartSession: false,
    isMirrored: false,
    sensitivityLevel,
    mirrorSuppression,
    targetInferenceFps: 12,
    onSafetyAlert: handleBrowserSafetyAlert,
    onCalibrationCompleted: (profile) => {
      toast.success(
        `Saved 4-zone local calibration (EAR ${profile.centerEarMedian.toFixed(3)}) for ${activeSlotLabel}.`
      );
      setShowCalibrationBar(false);
    },
    onError: (err) => {
      // Fixed id: a repeated failure replaces the toast instead of stacking new ones.
      toast.error(err.message || "Local Browser AI error.", { id: "local-browser-ai-error" });
    },
  });

  // Sync optical quality diagnostics into Browser AI confidence gate
  useEffect(() => {
    if (cameraState === "active") {
      pushBrowserOpticalQuality(opticalQuality);
    }
  }, [cameraState, opticalQuality, pushBrowserOpticalQuality]);

  // Convert telemetry for the driver view
  const convertedTelemetry = useMemo(() => {
    if (!browserTelemetry || (cameraState !== "active" && cameraState !== "paused")) {
      return null;
    }
    return convertBrowserTelemetryToFrameTelemetry(
      browserTelemetry,
      "local_offline_session",
      activeSlotId
    );
  }, [browserTelemetry, cameraState, activeSlotId]);

  // Keep continuous audio state synchronized ONLY while monitoring is active
  useEffect(() => {
    if (
      convertedTelemetry?.state &&
      isMonitoringAudioAllowedRef.current &&
      cameraState === "active"
    ) {
      const { state, context } = resolveAlertSoundInput(convertedTelemetry);
      audioEngine?.setRiskState(state, undefined, convertedTelemetry.timestamp_ms, context);
    }
  }, [convertedTelemetry, cameraState, audioEngine]);

  // The camera feed is gone while monitoring: nothing can be detected, so say so loudly.
  // Shared rule with UnifiedLiveMonitor (D2); here a session is the running Browser AI engine.
  const isMonitoringLost = isBrowserMonitoringLost({
    sessionActive: browserEngineStatus === "running",
    cameraState,
    isFeedStalled,
    engineRunning: browserEngineStatus === "running",
    processingHealth: browserProcessingHealth,
  });

  // Silent audio & engine teardown on unmount
  useEffect(() => {
    return () => {
      isMonitoringAudioAllowedRef.current = false;
      audioEngineRef.current?.resetSilent();
    };
  }, []);

  const handleStartMonitoring = useCallback(async () => {
    setBackgroundSuspended(false);
    void unlockAudio();

    if (cameraState !== "active") {
      await startCamera();
    }

    if (!videoRef.current || !videoRef.current.srcObject) {
      isMonitoringAudioAllowedRef.current = false;
      audioEngineRef.current?.resetSilent();
      return;
    }

    isMonitoringAudioAllowedRef.current = true;
    await startBrowserMonitoring(videoRef.current);
  }, [cameraState, startCamera, startBrowserMonitoring, unlockAudio, videoRef]);

  const handleStopMonitoring = useCallback(() => {
    isMonitoringAudioAllowedRef.current = false;
    audioEngineRef.current?.resetSilent();
    stopBrowserMonitoring();
    stopCamera();
    setBackgroundSuspended(false);
  }, [stopBrowserMonitoring, stopCamera]);

  const handlePauseCamera = useCallback(() => {
    isMonitoringAudioAllowedRef.current = false;
    audioEngineRef.current?.resetSilent();
    pauseBrowserMonitoring();
    pauseCamera();
  }, [pauseBrowserMonitoring, pauseCamera]);

  // Monitoring-lost tone, and pause (same path as the Pause button) if the app is backgrounded
  // or the screen locks. Shared with UnifiedLiveMonitor (D2).
  useMonitorSafetyState({
    isMonitoringLost,
    audioEngine,
    isMonitoringAudioAllowedRef,
    pauseWhenHidden: true,
    isActive: cameraState === "active",
    onBackgroundPause: () => {
      handlePauseCamera();
      setBackgroundSuspended(true);
    },
  });

  const handleResumeCamera = useCallback(() => {
    setBackgroundSuspended(false);
    isMonitoringAudioAllowedRef.current = true;
    resumeBrowserMonitoring();
    resumeCamera();
  }, [resumeBrowserMonitoring, resumeCamera]);

  /** Stops monitoring first: a new slot means a different driver's calibration. */
  const changeSlot = (change: () => void) => {
    if (cameraState === "active" || cameraState === "paused") handleStopMonitoring();
    change();
  };

  const handleExportTelemetry = useCallback(() => {
    const jsonl = exportTelemetryJsonl();
    if (!jsonl) {
      toast.error("No local telemetry frames recorded yet.");
      return;
    }
    downloadTextFile(
      `driveguard_local_telemetry_${Date.now()}.jsonl`,
      jsonl,
      "application/x-ndjson"
    );
    toast.success(`Exported ${browserRecordedFrames} local frames (.jsonl).`);
  }, [browserRecordedFrames, exportTelemetryJsonl]);

  const handleCaptureSnapshot = useCallback(async () => {
    if (cameraState !== "active") return;
    setIsCapturing(true);
    try {
      const frame = await captureSnapshot({
        format: "image/jpeg",
        quality: 0.92,
      });
      if (frame) {
        setCapturedSnapshot(frame);
        setIsSnapshotOpen(true);
      }
    } finally {
      setIsCapturing(false);
    }
  }, [cameraState, captureSnapshot]);

  const handleStartCalibration = useCallback(() => {
    const begin = () => {
      setShowCalibrationBar(true);
      startBrowserCalibration();
    };
    if (cameraState !== "active") {
      void handleStartMonitoring().then(begin);
    } else {
      begin();
    }
  }, [cameraState, handleStartMonitoring, startBrowserCalibration]);

  // What the driver view shows
  const phase = resolveMonitorPhase(cameraState, convertedTelemetry !== null, isMonitoringLost);
  const calibrationStep = phase === "live" ? resolveCalibrationStep(browserCalibrationPhase) : null;
  const status = resolveMonitorStatus(phase, convertedTelemetry, calibrationStep);
  const showGauges = phase === "live" && status.tone !== "info";
  const fitNotice = useCalibrationFitNotice({
    fit: convertedTelemetry?.calibration_fit,
    phase,
    status,
    profileKey: activeSlotId,
  });
  const isPortrait = viewOrientation === "portrait";
  const isRunning = cameraState === "active" || cameraState === "paused";

  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const handleCancelCalibration = () => {
    cancelBrowserCalibration();
    setShowCalibrationBar(false);
  };
  useMonitorShortcuts({
    space: () => {
      if (phase === "paused") handleResumeCamera();
      else if (phase === "ready" || phase === "lost") void handleStartMonitoring();
      else if (phase === "live") handlePauseCamera();
    },
    c: () => {
      if (calibrationStep) handleCancelCalibration();
      else if (phase === "live" || phase === "ready") handleStartCalibration();
    },
    t: () =>
      void testAllAlerts().then((played) => {
        if (!played) toast.info("Sounds can't be tested while muted or while a sound is playing.");
      }),
    a: toggleMute,
    m: toggleMute,
    f: () => void toggleFullscreen(),
    h: () => setShortcutsOpen(true),
  });

  const standbyScreen =
    phase === "lost" ? (
      <CameraLostScreen onRestart={handleStartMonitoring} />
    ) : phase === "paused" ? (
      <PausedScreen clockS={streamDurationSec} onResume={handleResumeCamera} />
    ) : phase === "ready" ? (
      <ReadyScreen
        onStart={handleStartMonitoring}
        isCalibrated={isCalibrated}
        isMuted={audioMuted}
      />
    ) : null;

  return (
    <div ref={containerRef} className="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4">
      <div role="alert" aria-live="assertive" aria-atomic="true" className="sr-only">
        {srAnnouncement}
      </div>

      {/* Header */}
      {!isFullscreen && (
        <LocalMonitorHeader
          storageMode={storageMode}
          isOnline={isOnline}
          slots={slots}
          activeSlotId={activeSlotId}
          onSelectSlot={(slotId) => changeSlot(() => selectSlot(slotId))}
          onCreateSlot={(name) => changeSlot(() => createSlot(name))}
          onClearSlot={() => changeSlot(() => void clearActiveSlot())}
          sensitivityLevel={sensitivityLevel}
          onSensitivityChange={setSensitivityLevel}
          mirrorSuppression={mirrorSuppression}
          onMirrorSuppressionChange={setMirrorSuppression}
          isCalibrated={isCalibrated}
          onCalibrate={handleStartCalibration}
        >
          <ShortcutsDialog
            open={shortcutsOpen}
            onOpenChange={setShortcutsOpen}
            shortcuts={SHORTCUTS}
          />
        </LocalMonitorHeader>
      )}

      {/* Truthful Foreground / Background OS Camera Notice */}
      {!isFullscreen && (
        <LocalForegroundNotice
          isSuspended={backgroundSuspended}
          activeSlotLabel={activeSlotLabel}
        />
      )}

      {cameraError && <CameraErrorDisplay error={cameraError} onRetry={handleStartMonitoring} />}

      {/* Driver view */}
      <div className={cn("flex flex-col gap-3", !isFullscreen && "@container")}>
        {!isFullscreen && (
          <DriverStatusBar
            status={status}
            clockS={streamDurationSec}
            isMuted={audioMuted}
            audioStatus={audioStatus}
            isCalibrated={isCalibrated}
            onCalibrate={handleStartCalibration}
          />
        )}

        {!isFullscreen && (
          <CalibrationFitNotice
            kind={fitNotice.kind}
            onRecalibrate={handleStartCalibration}
            onDismiss={fitNotice.dismiss}
          />
        )}

        {/* Inline 4-Zone Calibration Banner */}
        {!isFullscreen &&
          (showCalibrationBar ||
            (browserCalibrationPhase && !browserCalibrationPhase.isCompleted)) && (
            <LocalCalibrationBanner
              calibration={browserCalibrationPhase}
              onStart={handleStartCalibration}
              onSkip={skipBrowserCalibrationStep}
              onCancel={handleCancelCalibration}
            />
          )}

        <div className="relative">
          <CameraView
            videoRef={videoRef}
            cameraState={cameraState}
            previewMode="video"
            isMirrored={isMirrored}
            framingMode={framingMode}
            viewOrientation={viewOrientation}
            isFullscreen={isFullscreen}
            alertState={cameraAlertState(status)}
            large
            standby={standbyScreen}
            onStartClick={handleStartMonitoring}
          >
            {isFullscreen && (
              <FullscreenDriverOverlay
                telemetry={convertedTelemetry}
                status={status}
                showGauges={showGauges}
                notice={
                  <CalibrationFitNotice
                    overCamera
                    kind={fitNotice.kind}
                    onRecalibrate={handleStartCalibration}
                    onDismiss={fitNotice.dismiss}
                  />
                }
              >
                {isRunning ? (
                  <Button
                    type="button"
                    variant="secondary"
                    onClick={handleStopMonitoring}
                    className="min-h-11 px-4"
                  >
                    Stop
                  </Button>
                ) : (
                  <span />
                )}
                <Button
                  type="button"
                  size="icon"
                  variant="secondary"
                  onClick={toggleFullscreen}
                  aria-label="Exit fullscreen"
                  className="size-11"
                >
                  <Minimize2 aria-hidden="true" />
                </Button>
              </FullscreenDriverOverlay>
            )}
          </CameraView>

          {!isFullscreen && showGauges && (
            <DriverGauges
              telemetry={convertedTelemetry}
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

        {!isFullscreen && (
          <>
            <CameraControls
              cameraState={cameraState}
              isMirrored={isMirrored}
              framingMode={framingMode}
              isFullscreen={isFullscreen}
              onStart={handleStartMonitoring}
              onStop={handleStopMonitoring}
              onPause={handlePauseCamera}
              onResume={handleResumeCamera}
              onSwitchFacing={switchFacingMode}
              onCaptureSnapshot={handleCaptureSnapshot}
              onToggleFraming={() => setFramingMode((prev) => (prev === "cover" ? "fit" : "cover"))}
              onToggleFullscreen={toggleFullscreen}
              onToggleMirror={() => setIsMirrored((prev) => !prev)}
              isCapturing={isCapturing}
              audioStatus={audioStatus}
              isMuted={audioMuted}
              onToggleMute={toggleMute}
              onUnlockAudio={unlockAudio}
              volume={audioVolume}
              onSetVolume={setAudioVolume}
            />

            <CameraStatus
              cameraState={cameraState}
              resolution={resolution}
              facingMode={facingMode}
              durationSec={streamDurationSec}
              runtimeLabel={`Local-Only Browser AI · ${activeSlotLabel}`}
            />
          </>
        )}

        {!isFullscreen && (
          <LocalExportCard
            isCalibrated={isCalibrated}
            activeProfile={activeProfile}
            activeSlotLabel={activeSlotLabel}
            cameraCount={devices.length}
            recordedFrameCount={browserRecordedFrames}
            onExport={handleExportTelemetry}
          />
        )}
      </div>

      <CameraSnapshotPreview
        frame={capturedSnapshot}
        isOpen={isSnapshotOpen}
        onClose={() => setIsSnapshotOpen(false)}
      />
    </div>
  );
}
