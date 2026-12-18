"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  Compass,
  Download,
  FastForward,
  Minimize2,
  Plus,
  ShieldAlert,
  Square,
  Trash2,
  UserCheck,
  Wifi,
  WifiOff,
} from "lucide-react";
import { toast } from "sonner";
import { useCamera } from "@/hooks/use-camera";
import { useBrowserDetection } from "@/hooks/use-browser-detection";
import { resolveAlertSoundInput } from "@/lib/audio/telemetry-alert";
import { useDriveGuardAudio } from "@/hooks/use-driveguard-audio";
import {
  AlertTransition,
  convertBrowserTelemetryToFrameTelemetry,
  DecisionResult,
  DetectionTelemetry,
  DrowsinessState,
} from "@/lib/ai";
import { CapturedFrame } from "@/types/camera";
import {
  clearAndRemoveLocalSlot,
  createLocalDriverSlot,
  DEFAULT_LOCAL_SLOT_ID,
  getActiveLocalSlotId,
  listLocalDriverSlots,
  LocalDriverSlot,
  localOnlyProfileStore,
  setActiveLocalSlotId,
} from "@/lib/pwa/local-profile-slots";
import { CameraView } from "@/components/camera/camera-view";
import { CameraControls } from "@/components/camera/camera-controls";
import { CameraStatus } from "@/components/camera/camera-status";
import { CameraErrorDisplay } from "@/components/camera/camera-error";
import { CameraSnapshotPreview } from "@/components/camera/camera-snapshot-preview";
import {
  DriverGauges,
  DriverStatusBar,
  FullscreenDriverOverlay,
} from "@/components/monitor/driver-view";
import { ShortcutsDialog, type Shortcut } from "@/components/monitor/shortcuts-dialog";
import { CameraLostScreen, PausedScreen, ReadyScreen } from "@/components/monitor/standby-screens";
import { useMonitorShortcuts } from "@/hooks/use-monitor-shortcuts";
import {
  cameraAlertState,
  resolveCalibrationStep,
  resolveMonitorPhase,
  resolveMonitorStatus,
} from "@/lib/monitor/monitor-view-model";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";

const SENSITIVITY_OPTIONS = ["RELAXED", "STANDARD", "HIGH"] as const;
type LocalSensitivity = (typeof SENSITIVITY_OPTIONS)[number];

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
  const [slots, setSlots] = useState<LocalDriverSlot[]>([
    {
      id: DEFAULT_LOCAL_SLOT_ID,
      label: "Local Driver 1",
      createdAt: "2026-01-01T00:00:00.000Z",
    },
  ]);
  const [activeSlotId, setActiveSlotIdState] = useState<string>(DEFAULT_LOCAL_SLOT_ID);
  const [newSlotName, setNewSlotName] = useState<string>("");
  const [showNewSlotInput, setShowNewSlotInput] = useState<boolean>(false);

  const [sensitivityLevel, setSensitivityLevel] = useState<LocalSensitivity>("STANDARD");
  const [mirrorSuppression, setMirrorSuppression] = useState<boolean>(true);
  const [isOnline, setIsOnline] = useState<boolean>(true);
  const [backgroundSuspended, setBackgroundSuspended] = useState<boolean>(false);

  const [viewOrientation, setViewOrientation] = useState<"portrait" | "landscape">("portrait");
  const [framingMode, setFramingMode] = useState<"cover" | "fit">("cover");
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [showCalibrationBar, setShowCalibrationBar] = useState<boolean>(false);
  const [srAnnouncement, setSrAnnouncement] = useState<string>("");
  const [capturedSnapshot, setCapturedSnapshot] = useState<CapturedFrame | null>(null);
  const [isSnapshotOpen, setIsSnapshotOpen] = useState<boolean>(false);
  const [isCapturing, setIsCapturing] = useState<boolean>(false);

  const isMonitoringAudioAllowedRef = useRef<boolean>(false);
  const lastAnnouncedStateRef = useRef<string>("NORMAL");

  // Hydrate client-only state safely post-mount
  useEffect(() => {
    const syncOnline = () => setIsOnline(navigator.onLine);
    queueMicrotask(() => {
      const loadedSlots = listLocalDriverSlots();
      setSlots(loadedSlots);
      setActiveSlotIdState(getActiveLocalSlotId(loadedSlots));
      syncOnline();
      if (typeof window !== "undefined" && window.innerWidth >= 1024) {
        setViewOrientation("landscape");
      }
    });

    window.addEventListener("online", syncOnline);
    window.addEventListener("offline", syncOnline);
    return () => {
      window.removeEventListener("online", syncOnline);
      window.removeEventListener("offline", syncOnline);
    };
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
    isAudioUnlocked,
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
            : "Drowsiness warning: elevated eyelid closure detected.",
        );
      }
    },
    [audioEngine],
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
        `Saved 4-zone local calibration (EAR ${profile.centerEarMedian.toFixed(3)}) for ${
          slots.find((s) => s.id === activeSlotId)?.label ?? "local driver"
        }.`,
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
      activeSlotId,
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

  // The camera feed is gone while monitoring: nothing can be detected, so say so loudly
  const isMonitoringLost =
    browserEngineStatus === "running" &&
    (cameraState === "connection-error" ||
      isFeedStalled ||
      browserProcessingHealth === "PERSISTENT_FAILURE");
  useEffect(() => {
    audioEngine?.setMonitoringLost(isMonitoringLost && isMonitoringAudioAllowedRef.current);
  }, [isMonitoringLost, audioEngine]);

  // Pause camera & silence repeating audio cleanly if app is backgrounded or screen locked
  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.hidden && cameraState === "active") {
        isMonitoringAudioAllowedRef.current = false;
        audioEngineRef.current?.resetSilent();
        pauseBrowserMonitoring();
        pauseCamera();
        setBackgroundSuspended(true);
      }
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [cameraState, pauseBrowserMonitoring, pauseCamera]);

  // Fullscreen listener
  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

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

  const handleResumeCamera = useCallback(() => {
    setBackgroundSuspended(false);
    isMonitoringAudioAllowedRef.current = true;
    resumeBrowserMonitoring();
    resumeCamera();
  }, [resumeBrowserMonitoring, resumeCamera]);

  const handleSelectSlot = useCallback(
    (nextSlotId: string) => {
      if (cameraState === "active" || cameraState === "paused") {
        handleStopMonitoring();
      }
      setActiveLocalSlotId(nextSlotId);
      setActiveSlotIdState(nextSlotId);
      toast.info(
        `Switched local profile slot to ${
          slots.find((s) => s.id === nextSlotId)?.label ?? "driver"
        }.`,
      );
    },
    [cameraState, handleStopMonitoring, slots],
  );

  const handleCreateSlot = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      if (cameraState === "active" || cameraState === "paused") {
        handleStopMonitoring();
      }
      const { slots: updated, created } = createLocalDriverSlot(newSlotName);
      setSlots(updated);
      setActiveSlotIdState(created.id);
      setNewSlotName("");
      setShowNewSlotInput(false);
      toast.success(`Created isolated local profile "${created.label}".`);
    },
    [cameraState, handleStopMonitoring, newSlotName],
  );

  const handleClearActiveSlot = useCallback(async () => {
    if (cameraState === "active" || cameraState === "paused") {
      handleStopMonitoring();
    }
    const label = slots.find((s) => s.id === activeSlotId)?.label ?? "current slot";
    const { slots: nextSlots, activeId } = await clearAndRemoveLocalSlot(activeSlotId);
    setSlots(nextSlots);
    setActiveSlotIdState(activeId);
    toast.success(`Cleared calibration data for "${label}".`);
  }, [activeSlotId, cameraState, handleStopMonitoring, slots]);

  const handleExportTelemetry = useCallback(() => {
    const jsonl = exportTelemetryJsonl();
    if (!jsonl) {
      toast.error("No local telemetry frames recorded yet.");
      return;
    }
    const blob = new Blob([jsonl], { type: "application/x-ndjson" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `driveguard_local_telemetry_${Date.now()}.jsonl`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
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

  const toggleFullscreen = useCallback(async () => {
    try {
      if (!document.fullscreenElement) {
        if (containerRef.current?.requestFullscreen) {
          await containerRef.current.requestFullscreen();
        } else {
          setIsFullscreen(true);
        }
      } else {
        await document.exitFullscreen();
      }
    } catch {
      setIsFullscreen((prev) => !prev);
    }
  }, []);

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

  const activeSlotLabel = slots.find((s) => s.id === activeSlotId)?.label ?? "Local Driver 1";

  return (
    <div ref={containerRef} className="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4">
      <div role="alert" aria-live="assertive" aria-atomic="true" className="sr-only">
        {srAnnouncement}
      </div>

      {/* Header */}
      {!isFullscreen && (
        <header className="rounded-2xl border border-border/80 bg-card/80 backdrop-blur-xs p-3.5 sm:p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex items-center gap-2.5 min-w-0">
              <Button
                asChild
                variant="outline"
                size="sm"
                className="min-h-11 sm:h-9 sm:min-h-0 px-3 shrink-0"
              >
                <Link href="/">
                  <ArrowLeft className="size-4 mr-1.5" aria-hidden="true" />
                  Home
                </Link>
              </Button>
              <div className="min-w-0">
                <h1 className="text-base sm:text-lg font-bold tracking-tight text-foreground truncate">
                  Offline Local Monitor
                </h1>
                <p className="text-xs text-muted-foreground text-pretty">
                  On-device MediaPipe WASM · Device-isolated IndexedDB storage ({storageMode})
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <Badge
                variant="outline"
                className={`text-[11px] font-mono gap-1 ${
                  isOnline
                    ? "border-emerald-500/40 text-emerald-600 dark:text-emerald-400 bg-emerald-500/10"
                    : "border-amber-500/40 text-amber-600 dark:text-amber-400 bg-amber-500/10"
                }`}
              >
                {isOnline ? (
                  <>
                    <Wifi className="size-3" aria-hidden="true" />
                    ONLINE (LOCAL-ONLY MODE)
                  </>
                ) : (
                  <>
                    <WifiOff className="size-3" aria-hidden="true" />
                    OFFLINE MODE ACTIVE
                  </>
                )}
              </Badge>

              {isOnline && (
                <Button
                  asChild
                  variant="secondary"
                  size="sm"
                  className="min-h-11 sm:h-8 sm:min-h-0 text-xs"
                >
                  <Link href="/dashboard/live-monitor">Cloud Cockpit</Link>
                </Button>
              )}
            </div>
          </div>

          {/* Local Driver Slot Selector & Privacy Isolation Controls */}
          <div className="pt-2.5 border-t border-border/60 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                <UserCheck className="size-4 text-primary shrink-0" aria-hidden="true" />
                <label htmlFor="local-slot-select">Driver Slot:</label>
              </div>
              <select
                id="local-slot-select"
                value={activeSlotId}
                onChange={(e) => handleSelectSlot(e.target.value)}
                className="min-h-11 sm:h-9 sm:min-h-0 rounded-lg border border-input bg-background px-2.5 text-xs font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {slots.map((slot) => (
                  <option key={slot.id} value={slot.id}>
                    {slot.label}
                  </option>
                ))}
              </select>

              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => setShowNewSlotInput((prev) => !prev)}
                className="min-h-11 sm:h-9 sm:min-h-0 text-xs gap-1"
              >
                <Plus className="size-3.5" aria-hidden="true" />
                New Slot
              </Button>

              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={handleClearActiveSlot}
                className="min-h-11 sm:h-9 sm:min-h-0 text-xs gap-1 text-destructive hover:text-destructive"
              >
                <Trash2 className="size-3.5" aria-hidden="true" />
                Clear Slot
              </Button>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <div
                role="group"
                aria-label="Sensitivity preset"
                className="inline-flex items-center rounded-lg border border-border bg-muted/50 p-0.5 text-[11px]"
              >
                {SENSITIVITY_OPTIONS.map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    aria-pressed={sensitivityLevel === preset}
                    onClick={() => setSensitivityLevel(preset)}
                    className={`min-h-10 sm:min-h-7 px-2.5 rounded-md font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                      sensitivityLevel === preset
                        ? "bg-primary text-primary-foreground shadow-xs"
                        : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {preset}
                  </button>
                ))}
              </div>

              <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer min-h-11 sm:min-h-0">
                <Switch
                  checked={mirrorSuppression}
                  onCheckedChange={setMirrorSuppression}
                  aria-label="Mirror glance dwell suppression"
                />
                <span>Mirror Suppression</span>
              </label>

              <Button
                type="button"
                variant={isCalibrated ? "outline" : "default"}
                size="sm"
                onClick={handleStartCalibration}
                className="min-h-11 sm:h-9 sm:min-h-0 text-xs gap-1.5"
              >
                <Compass className="size-3.5" aria-hidden="true" />
                {isCalibrated ? "Recalibrate 4-Zone" : "Calibrate 4-Zone"}
              </Button>

              <ShortcutsDialog
                open={shortcutsOpen}
                onOpenChange={setShortcutsOpen}
                shortcuts={SHORTCUTS}
              />
            </div>
          </div>

          {showNewSlotInput && (
            <form onSubmit={handleCreateSlot} className="flex flex-col sm:flex-row gap-2 pt-1">
              <Input
                type="text"
                value={newSlotName}
                onChange={(e) => setNewSlotName(e.target.value)}
                placeholder="Enter driver slot name (e.g. Commuter)"
                aria-label="New local driver slot name"
                className="min-h-11 sm:h-9 sm:min-h-0 text-xs sm:max-w-xs"
              />
              <Button type="submit" size="sm" className="min-h-11 sm:h-9 sm:min-h-0 text-xs">
                Create Local Slot
              </Button>
            </form>
          )}
        </header>
      )}

      {/* Truthful Foreground / Background OS Camera Notice */}
      {!isFullscreen && (
        <div
          role={backgroundSuspended ? "alert" : "note"}
          className={`rounded-xl border px-3.5 py-2.5 text-xs flex items-start gap-2.5 ${
            backgroundSuspended
              ? "border-amber-500/50 bg-amber-500/15 text-amber-800 dark:text-amber-200"
              : "border-border/80 bg-muted/35 text-muted-foreground"
          }`}
        >
          <ShieldAlert className="size-4 text-amber-500 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-0.5">
            {backgroundSuspended ? (
              <p className="font-semibold text-foreground">
                Monitoring paused when DriveGuard left the foreground. Mobile browsers suspend
                camera feeds when backgrounded or locked—tap Resume to continue.
              </p>
            ) : (
              <p>
                <strong className="text-foreground">Privacy &amp; Foreground Policy:</strong> Video
                stays on your device, and profiles are isolated under &ldquo;{activeSlotLabel}
                &rdquo;. Mobile browsers suspend camera processing if you lock the screen or switch
                apps.
              </p>
            )}
          </div>
        </div>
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

        {/* Inline 4-Zone Calibration Banner */}
        {!isFullscreen &&
          (showCalibrationBar ||
            (browserCalibrationPhase && !browserCalibrationPhase.isCompleted)) && (
            <div className="rounded-xl border border-primary/40 bg-primary/10 p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 text-xs">
              <div className="space-y-0.5 min-w-0">
                <p className="font-semibold text-foreground flex items-center gap-1.5">
                  <Compass className="size-3.5 text-primary shrink-0" aria-hidden="true" />
                  <span>
                    {browserCalibrationPhase && !browserCalibrationPhase.isCompleted
                      ? `Zone ${browserCalibrationPhase.stepIndex}/${browserCalibrationPhase.totalSteps}: ${browserCalibrationPhase.currentZone}`
                      : "4-Zone Local Calibration Ready"}
                  </span>
                </p>
                <p className="text-muted-foreground text-pretty">
                  {browserCalibrationPhase?.guidanceText ??
                    "Start monitoring, keep your eyes open naturally, and follow each gaze prompt."}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {browserCalibrationPhase && !browserCalibrationPhase.isCompleted ? (
                  <>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      onClick={skipBrowserCalibrationStep}
                      className="min-h-11 sm:h-8 sm:min-h-0 text-xs gap-1"
                    >
                      <FastForward className="size-3.5" aria-hidden="true" />
                      Skip Step
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="destructive"
                      onClick={handleCancelCalibration}
                      className="min-h-11 sm:h-8 sm:min-h-0 text-xs gap-1"
                    >
                      <Square className="size-3.5" aria-hidden="true" />
                      Cancel
                    </Button>
                  </>
                ) : (
                  <Button
                    type="button"
                    size="sm"
                    onClick={handleStartCalibration}
                    className="min-h-11 sm:h-8 sm:min-h-0 text-xs"
                  >
                    Start Calibration
                  </Button>
                )}
              </div>
            </div>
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
                  : "@3xl:pointer-events-none @3xl:absolute @3xl:inset-x-4 @3xl:bottom-4 @3xl:z-10 @3xl:mt-0 @3xl:grid-cols-4",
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
          <div>
            {/* Local Profile Status & On-Device Telemetry Export */}
            <div className="rounded-2xl border border-border/80 bg-card/80 p-4 space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-semibold text-foreground text-sm">
                    Device-Local Calibration &amp; Export
                  </h2>
                  <p className="text-muted-foreground">
                    {isCalibrated && activeProfile
                      ? `Calibrated baseline EAR ${activeProfile.centerEarMedian.toFixed(
                          3,
                        )} stored locally for ${activeSlotLabel}.`
                      : `No 4-zone calibration saved yet for ${activeSlotLabel}.`}
                  </p>
                </div>
                <Badge variant="outline" className="font-mono text-[10px]">
                  {isCalibrated ? "LOCAL PROFILE READY" : "CALIBRATION REQUIRED"}
                </Badge>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-border/60">
                <span className="font-mono text-muted-foreground tabular-nums">
                  {devices.length} camera(s) · {browserRecordedFrames} local frames buffered
                </span>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={handleExportTelemetry}
                  disabled={browserRecordedFrames === 0}
                  className="min-h-11 sm:h-8 sm:min-h-0 gap-1.5 text-xs"
                >
                  <Download className="size-3.5" aria-hidden="true" />
                  Export .jsonl
                </Button>
              </div>
            </div>
          </div>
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
