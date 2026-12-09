"use client";

import React, { useState, useRef, useEffect, useMemo } from "react";
import { toast } from "sonner";
import { useCamera } from "@/hooks/use-camera";
import { useBrowserDetection } from "@/hooks/use-browser-detection";
import { usePythonLocalEngine } from "@/hooks/use-python-local-engine";
import {
  executeTwoPhaseCameraHandoff,
  stopAndVerifyBrowserMediaStream,
} from "@/lib/monitor/engine-adapter";
import { DriverBehaviourProfileData, PoseZone } from "@/lib/ai";
import { BackendProcessingStatus, CalibrationPhase } from "@/types/telemetry";
import type { InitialDriverProfileData } from "@/components/monitor/monitor-types";
import {
  CalibrationJourneyStage,
  CalibrationStepper,
} from "./calibration-stepper";
import { CalibrationViewport } from "./calibration-viewport";
import { CalibrationGuidancePanel } from "./calibration-guidance-panel";
import { CalibrationProfileInspector } from "./calibration-profile-inspector";
import { formatZoneLabel } from "./calibration-zones";
import {
  browserPhaseToUiCalibrationPhase,
  browserProfileToInitialData,
  pythonProfilePayloadToInitialData,
} from "./calibration-profile-utils";

export interface GuidedCalibrationWizardProps {
  driverId?: string;
  initialDriverProfile?: InitialDriverProfileData | null;
  initialPythonProfile?: InitialDriverProfileData | null;
  defaultEngine?: "browser" | "python";
  embeddedInOnboarding?: boolean;
  onCalibrationSaved?: (profile: InitialDriverProfileData) => void;
}

export function GuidedCalibrationWizard({
  driverId = "driver_default",
  initialDriverProfile = null,
  initialPythonProfile = null,
  defaultEngine = "browser",
  embeddedInOnboarding = false,
  onCalibrationSaved,
}: GuidedCalibrationWizardProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Default to Browser AI (local MediaPipe WASM — works offline, zero backend required)
  const [calibrationEngine, setCalibrationEngine] = useState<"browser" | "python">(
    defaultEngine
  );
  const [isSwitchingEngine, setIsSwitchingEngine] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isSuccess, setIsSuccess] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [liveAnnouncement, setLiveAnnouncement] = useState("");

  const [browserSavedProfile, setBrowserSavedProfile] =
    useState<InitialDriverProfileData | null>(
      initialDriverProfile && initialDriverProfile.engineType !== "PYTHON"
        ? initialDriverProfile
        : null
    );
  const [pythonSavedProfile, setPythonSavedProfile] =
    useState<InitialDriverProfileData | null>(
      initialPythonProfile ??
        (initialDriverProfile?.engineType === "PYTHON" ? initialDriverProfile : null)
    );

  const lastAnnouncedZoneRef = useRef<string | null>(null);
  const pendingBrowserActionRef = useRef<
    { type: "full" } | { type: "zone"; zone: PoseZone } | null
  >(null);

  const isPythonLocalMode = calibrationEngine === "python";

  // 1. Browser Camera Hook (strictly for Browser AI; Local Python opens OpenCV directly)
  const {
    videoRef,
    cameraState,
    error: cameraError,
    devices,
    selectedDeviceId,
    resolution,
    isMirrored,
    setIsMirrored,
    opticalQuality,
    startCamera,
    stopCamera,
    switchFacingMode,
    selectDevice,
    refreshDevices,
  } = useCamera({
    idealWidth: 640,
    idealHeight: 480,
    idealFps: 25,
    defaultFacingMode: "user",
    mirrored: true,
  });

  // 2A. On-Device Browser AI Detection & Calibration Hook
  const {
    engineStatus: browserEngineStatus,
    telemetry: browserTelemetry,
    calibrationPhase: browserCalibrationPhase,
    isCalibrated: browserIsCalibrated,
    activeProfile: browserActiveProfile,
    profileSyncStatus,
    startMonitoring: startBrowserMonitoring,
    stopMonitoring: stopBrowserMonitoring,
    startCalibration: startBrowserCalibration,
    skipCalibrationStep: skipBrowserCalibrationStep,
    recalibrateZone: recalibrateBrowserZone,
    cancelCalibration: cancelBrowserCalibration,
    setOpticalQuality: setBrowserOpticalQuality,
  } = useBrowserDetection({
    driverId,
    initialProfile: (browserSavedProfile as unknown) as DriverBehaviourProfileData | null,
    isMirrored: false,
    targetInferenceFps: 15,
    autoStartSession: false,
    onCalibrationCompleted: (profile) => {
      const next = browserProfileToInitialData(profile);
      setBrowserSavedProfile(next);
      setIsSuccess(true);
      setSaveError(null);
      setLiveAnnouncement("Browser AI 4-zone calibration completed and saved locally.");
      toast.success("Browser AI 4-zone calibration saved locally & syncing.", {
        id: "browser-calibration-completed-toast",
      });
      if (onCalibrationSaved) {
        onCalibrationSaved(next);
      }
    },
    onCalibrationProgress: (progress) => {
      if (progress.isCompleted && progress.rejectedReason) {
        setIsSuccess(false);
        setLiveAnnouncement(
          "Calibration could not be completed. Check your lighting and retry."
        );
        toast.error(`Calibration rejected: ${progress.rejectedReason}`, {
          id: "browser-calibration-rejected-toast",
        });
      }
    },
  });

  // Hydrate browserSavedProfile if IndexedDB had a local profile when SSR did not
  useEffect(() => {
    if (browserIsCalibrated && browserActiveProfile && !browserSavedProfile?.isCalibrated) {
      let active = true;
      queueMicrotask(() => {
        if (active) {
          setBrowserSavedProfile(browserProfileToInitialData(browserActiveProfile));
        }
      });
      return () => {
        active = false;
      };
    }
  }, [browserIsCalibrated, browserActiveProfile, browserSavedProfile]);

  // Forward optical quality into BrowserDetectionEngine SignalConfidenceEvaluator
  useEffect(() => {
    setBrowserOpticalQuality(opticalQuality ?? null);
  }, [opticalQuality, setBrowserOpticalQuality]);

  // 2B. Direct Local Python Camera & Calibration Hook (127.0.0.1:8000 — zero getUserMedia)
  const pythonLocal = usePythonLocalEngine({
    driverId,
    enabled: isPythonLocalMode,
    onCalibration: (cal) => {
      if (cal.is_completed && !cal.rejection_reason && cal.profile) {
        const next = pythonProfilePayloadToInitialData(cal.profile);
        setPythonSavedProfile(next);
        setIsSuccess(true);
        setSaveError(null);
        setLiveAnnouncement("Local Python AI 4-zone calibration completed and saved.");
        toast.success("Python Local AI 4-zone calibration saved to local ProfileStore.", {
          id: "python-local-calibration-completed-toast",
        });
        if (onCalibrationSaved) {
          onCalibrationSaved(next);
        }
      } else if (cal.is_completed && cal.rejection_reason) {
        setIsSuccess(false);
        setLiveAnnouncement(
          "Calibration could not be completed. Check your lighting and retry."
        );
        toast.error(`Calibration rejected: ${cal.rejection_reason}`, {
          id: "calibration-rejected-toast",
        });
      }
    },
  });

  // Reactive Engine Activation: bind browser webcam stream strictly to Browser AI.
  // Local Python mode acquires OpenCV camera handles directly — never uses getUserMedia.
  useEffect(() => {
    if (isPythonLocalMode) {
      stopBrowserMonitoring();
      return;
    }
    if (cameraState === "active" && videoRef.current) {
      void startBrowserMonitoring(videoRef.current).then(() => {
        const pending = pendingBrowserActionRef.current;
        if (!pending) return;
        pendingBrowserActionRef.current = null;
        if (pending.type === "full") {
          startBrowserCalibration();
        } else {
          recalibrateBrowserZone(pending.zone);
        }
      });
    } else if (cameraState === "stopped") {
      stopBrowserMonitoring();
    }
  }, [
    cameraState,
    isPythonLocalMode,
    startBrowserMonitoring,
    stopBrowserMonitoring,
    startBrowserCalibration,
    recalibrateBrowserZone,
    videoRef,
  ]);

  const effectiveCameraState = isPythonLocalMode
    ? pythonLocal.isStarting
      ? "permission-granted"
      : pythonLocal.isRunning
        ? "active"
        : "stopped"
    : cameraState;

  const effectiveCalState: CalibrationPhase | null = useMemo(() => {
    if (calibrationEngine === "browser") {
      return browserPhaseToUiCalibrationPhase(browserCalibrationPhase);
    }
    return pythonLocal.calibration;
  }, [calibrationEngine, browserCalibrationPhase, pythonLocal.calibration]);

  const savedProfile =
    calibrationEngine === "browser" ? browserSavedProfile : pythonSavedProfile;

  const isCalibrating =
    effectiveCameraState === "active" &&
    (calibrationEngine === "browser"
      ? Boolean(browserCalibrationPhase && !browserCalibrationPhase.isCompleted)
      : Boolean(pythonLocal.calibration && !pythonLocal.calibration.is_completed));

  const effectiveConnectionStatus =
    calibrationEngine === "browser"
      ? browserEngineStatus === "running"
        ? "connected"
        : browserEngineStatus === "initializing"
          ? "connecting"
          : browserEngineStatus === "error"
            ? "error"
            : "disconnected"
      : pythonLocal.connectionStatus;

  const effectiveProcessingStatus: BackendProcessingStatus =
    calibrationEngine === "browser"
      ? browserEngineStatus === "running"
        ? "processing"
        : browserEngineStatus === "initializing"
          ? "connecting"
          : "idle"
      : pythonLocal.backendProcessingStatus;

  const effectiveWorkerError =
    calibrationEngine === "browser"
      ? browserEngineStatus === "error"
        ? "MediaPipe WASM failed to initialize in this browser."
        : null
      : pythonLocal.error;

  const isFaceVisible =
    calibrationEngine === "browser"
      ? browserTelemetry
        ? browserTelemetry.hasFace
        : null
      : pythonLocal.telemetry
        ? pythonLocal.telemetry.face_detected
        : null;

  // Announce active zone transitions politely for screen readers
  useEffect(() => {
    if (!isCalibrating || !effectiveCalState?.current_zone) {
      lastAnnouncedZoneRef.current = null;
      return;
    }
    if (lastAnnouncedZoneRef.current !== effectiveCalState.current_zone) {
      lastAnnouncedZoneRef.current = effectiveCalState.current_zone;
      setLiveAnnouncement(
        `Zone ${effectiveCalState.phase_index} of ${effectiveCalState.total_phases}: ${formatZoneLabel(
          effectiveCalState.current_zone
        )}`
      );
    }
  }, [
    isCalibrating,
    effectiveCalState?.current_zone,
    effectiveCalState?.phase_index,
    effectiveCalState?.total_phases,
  ]);

  // Warn before accidentally leaving or closing tab mid-calibration
  useEffect(() => {
    if (!isCalibrating) return;
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [isCalibrating]);

  // Fullscreen Handler
  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    return () => document.removeEventListener("fullscreenchange", handleFullscreenChange);
  }, []);

  const toggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement) {
        if (containerRef.current) await containerRef.current.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      toast.error("Could not toggle fullscreen.");
    }
  };

  // Step 1: Turn on camera for positioning & framing pre-check
  const handleStartCameraCheck = async () => {
    if (isSwitchingEngine) return;
    pendingBrowserActionRef.current = null;
    setIsSuccess(false);
    setSaveError(null);
    if (isPythonLocalMode) {
      const ok = await pythonLocal.start({ isMirrored: true, enableAudio: false });
      if (!ok) {
        toast.error(
          pythonLocal.error ||
            "Could not start Local Python camera on 127.0.0.1:8000."
        );
      }
      return;
    }
    await startCamera();
  };

  // Step 2: Start 4-Zone spatial calibration on the selected engine
  const handleBeginCalibration = async () => {
    if (isSwitchingEngine) return;
    setIsSuccess(false);
    setSaveError(null);

    if (calibrationEngine === "browser") {
      if (cameraState !== "active") {
        pendingBrowserActionRef.current = { type: "full" };
        await startCamera();
      } else {
        startBrowserCalibration();
      }
      toast.info("Starting Browser AI 4-Zone Calibration (~35s)…");
      return;
    }

    if (!pythonLocal.isRunning) {
      const ok = await pythonLocal.start({
        isMirrored: true,
        enableAudio: false,
        startCalibrating: true,
      });
      if (!ok) {
        toast.error(
          pythonLocal.error ||
            "Could not start Local Python calibration on 127.0.0.1:8000."
        );
        return;
      }
    } else {
      await pythonLocal.startCalibration(true, 4.0);
    }
    toast.info("Starting Python Local AI 4-Zone Calibration (~35s)…");
  };

  // Cancel active calibration while keeping camera preview active for easy retry
  const handleCancelCalibration = () => {
    pendingBrowserActionRef.current = null;
    if (calibrationEngine === "browser") {
      cancelBrowserCalibration();
    } else {
      void pythonLocal.cancelCalibration();
    }
    setSaveError(null);
    setLiveAnnouncement("Calibration cancelled.");
  };

  // Explicit camera shutdown
  const handleTurnOffCamera = () => {
    pendingBrowserActionRef.current = null;
    if (isPythonLocalMode) {
      void pythonLocal.stop();
      setSaveError(null);
      return;
    }
    if (isCalibrating) {
      cancelBrowserCalibration();
    }
    stopCamera();
    stopBrowserMonitoring();
    setSaveError(null);
  };

  const handleSkipZone = () => {
    if (calibrationEngine === "browser") {
      skipBrowserCalibrationStep();
    } else {
      void pythonLocal.skipCalibrationStep();
    }
    toast.info("Advancing past current calibration zone…");
  };

  const handleRecalibrateZone = async (zone: string) => {
    if (isSwitchingEngine) return;
    setIsSuccess(false);
    setSaveError(null);

    if (calibrationEngine === "browser") {
      const target = zone as PoseZone;
      if (cameraState !== "active") {
        pendingBrowserActionRef.current = { type: "zone", zone: target };
        await startCamera();
      } else {
        recalibrateBrowserZone(target);
      }
      toast.info(`Recalibrating ${formatZoneLabel(zone)} in Browser AI…`);
      return;
    }

    if (!pythonLocal.isRunning) {
      const ok = await pythonLocal.start({ isMirrored: true, enableAudio: false });
      if (!ok) {
        toast.error(pythonLocal.error || "Could not reach Local Python camera.");
        return;
      }
    }
    await pythonLocal.recalibrateZone(zone, 4.0);
    toast.info(`Recalibrating ${formatZoneLabel(zone)} in Python Local AI…`);
  };

  const handleSelectEngine = async (engine: "browser" | "python") => {
    if (isSwitchingEngine || engine === calibrationEngine) return;

    setIsSwitchingEngine(true);
    pendingBrowserActionRef.current = null;

    const currentId = calibrationEngine === "browser" ? "BROWSER" : "PYTHON_LOCAL";
    const targetId = engine === "browser" ? "BROWSER" : "PYTHON_LOCAL";

    try {
      await executeTwoPhaseCameraHandoff(
        {
          engineId: currentId,
          stop: async () => {
            if (isCalibrating) {
              if (calibrationEngine === "browser") cancelBrowserCalibration();
              else await pythonLocal.cancelCalibration();
            }
            if (calibrationEngine === "browser") stopBrowserMonitoring();
            else await pythonLocal.stop();
            return true;
          },
          releaseCamera: async () => {
            if (isPythonLocalMode) {
              return await pythonLocal.stop();
            }
            const currentStream = (videoRef.current?.srcObject as MediaStream | null) ?? null;
            stopCamera();
            return stopAndVerifyBrowserMediaStream(currentStream);
          },
        },
        {
          engineId: targetId,
          start: async () => true,
        },
        { settleDelayMs: 200, autoStartTarget: false }
      );

      setSaveError(null);
      setIsSuccess(false);
      setCalibrationEngine(engine);

      toast.info(
        engine === "browser"
          ? "Switched to Browser AI (On-Device MediaPipe — zero server required)."
          : "Switched to Python Local AI (127.0.0.1:8000 direct OpenCV camera)."
      );
    } finally {
      setIsSwitchingEngine(false);
    }
  };

  const journeyStage: CalibrationJourneyStage = isSuccess
    ? "complete"
    : isCalibrating
      ? "calibrating"
      : effectiveCameraState === "active"
        ? "positioning"
        : "overview";

  return (
    <div
      ref={containerRef}
      className={`space-y-5 transition-colors ${
        isFullscreen
          ? "fixed inset-0 z-50 bg-black pt-[max(1rem,env(safe-area-inset-top,0px))] pb-[max(1rem,env(safe-area-inset-bottom,0px))] pl-[max(1rem,env(safe-area-inset-left,0px))] pr-[max(1rem,env(safe-area-inset-right,0px))] flex flex-col justify-between overflow-hidden"
          : ""
      }`}
    >
      {/* Centralized polite screen-reader announcement region */}
      <div aria-live="polite" aria-atomic="true" className="sr-only">
        {liveAnnouncement}
      </div>

      {/* 3-Step Workflow + 4-Zone Progress Strip */}
      {!isFullscreen && (
        <CalibrationStepper
          journeyStage={journeyStage}
          currentZone={effectiveCalState?.current_zone}
          isCalibrating={isCalibrating}
          isSuccess={isSuccess}
        />
      )}

      {/* Primary Interactive Workspace */}
      <div
        className={`grid gap-5 ${
          isFullscreen ? "h-full grid-cols-1" : "grid-cols-1 lg:grid-cols-12"
        }`}
      >
        <CalibrationViewport
          videoRef={videoRef}
          cameraState={effectiveCameraState}
          previewMode={isPythonLocalMode ? "mjpeg" : "video"}
          mjpegUrl={isPythonLocalMode ? pythonLocal.mjpegPreviewUrl : null}
          cameraError={cameraError}
          devices={devices}
          selectedDeviceId={selectedDeviceId}
          isMirrored={isMirrored}
          resolution={resolution}
          opticalQuality={opticalQuality}
          calibrationEngine={calibrationEngine}
          onSelectEngine={(eng) => void handleSelectEngine(eng)}
          connectionStatus={effectiveConnectionStatus}
          backendProcessingStatus={effectiveProcessingStatus}
          workerError={effectiveWorkerError}
          isStale={false}
          calState={effectiveCalState}
          isCalibrating={isCalibrating}
          isSuccess={isSuccess}
          isSavingProfile={false}
          isFullscreen={isFullscreen}
          embeddedInOnboarding={embeddedInOnboarding}
          isFaceVisible={isFaceVisible}
          onStartCameraCheck={() => void handleStartCameraCheck()}
          onRetryCamera={() => void handleStartCameraCheck()}
          onStopCamera={handleTurnOffCamera}
          onSelectDevice={selectDevice}
          onRefreshDevices={() => void refreshDevices()}
          onSwitchFacing={switchFacingMode}
          onToggleMirror={() => setIsMirrored((prev) => !prev)}
          onToggleFullscreen={() => void toggleFullscreen()}
          onSkipZone={handleSkipZone}
          onStopCalibration={handleCancelCalibration}
        />

        {!isFullscreen && (
          <CalibrationGuidancePanel
            cameraState={effectiveCameraState}
            resolution={resolution}
            opticalQuality={opticalQuality}
            calibrationEngine={calibrationEngine}
            profileSyncStatus={isPythonLocalMode ? pythonLocal.profileSyncStatus : profileSyncStatus}
            isEngineConnected={
              calibrationEngine === "browser"
                ? browserEngineStatus === "running"
                : pythonLocal.connectionStatus === "connected"
            }
            connectionStatus={effectiveConnectionStatus}
            backendProcessingStatus={effectiveProcessingStatus}
            workerError={effectiveWorkerError}
            saveError={saveError}
            hasPendingProfileRetry={false}
            isCalibrating={isCalibrating}
            isSavingProfile={false}
            isSuccess={isSuccess}
            calState={effectiveCalState}
            savedProfile={savedProfile}
            isFaceVisible={isFaceVisible}
            embeddedInOnboarding={embeddedInOnboarding}
            onStartCameraCheck={() => void handleStartCameraCheck()}
            onBeginCalibration={() => void handleBeginCalibration()}
            onCancelCalibration={handleCancelCalibration}
            onSkipZone={handleSkipZone}
            onRetrySave={() => void pythonLocal.reconcileProfile()}
            onSwitchToBrowser={() => void handleSelectEngine("browser")}
          />
        )}
      </div>

      {/* Saved 4-Zone Baseline Overview + Collapsible Technical Details */}
      {!isFullscreen && (
        <CalibrationProfileInspector
          savedProfile={savedProfile}
          isCalibrating={isCalibrating}
          isSavingProfile={false}
          onRecalibrateZone={(zone) => void handleRecalibrateZone(zone)}
        />
      )}
    </div>
  );
}
