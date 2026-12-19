"use client";

import { useCallback, useState, type RefObject } from "react";
import { toast } from "sonner";
import type { RuntimeMode } from "@/components/monitor/monitor-types";
import type { useBrowserDetection } from "@/hooks/use-browser-detection";
import type { useCamera } from "@/hooks/use-camera";
import type { useDriveGuardAudio } from "@/hooks/use-driveguard-audio";
import type { useMonitorSessionLifecycle } from "@/hooks/use-monitor-session-lifecycle";
import type { usePythonLocalEngine } from "@/hooks/use-python-local-engine";
import {
  executeTwoPhaseCameraHandoff,
  stopAndVerifyBrowserMediaStream,
} from "@/lib/monitor/engine-adapter";
import { runPreFlightHandshake } from "@/lib/monitor/preflight-handshake";
import { requestBrowserSession } from "@/lib/sessions/start-browser-session";

/** Time the operating system needs to free the camera before the other engine opens it. */
const CAMERA_SETTLE_DELAY_MS = 200;

const toAdapterId = (mode: RuntimeMode) => (mode === "browser" ? "BROWSER" : "PYTHON_LOCAL");

interface MonitorSessionActionOptions {
  driverId: string;
  runtimeMode: RuntimeMode;
  setRuntimeMode: (mode: RuntimeMode) => void;
  isMobileDevice: boolean;
  camera: ReturnType<typeof useCamera>;
  browser: ReturnType<typeof useBrowserDetection>;
  pythonLocal: ReturnType<typeof usePythonLocalEngine>;
  audio: ReturnType<typeof useDriveGuardAudio>;
  session: ReturnType<typeof useMonitorSessionLifecycle>;
  /** Turned on only once a session is running, and off before anything is torn down. */
  isMonitoringAudioAllowedRef: RefObject<boolean>;
  /** Clears what the screen still shows about the finished session. */
  onStopped: () => void;
}

/** Start, stop and engine switching for the Live Monitor. */
export function useMonitorSessionActions({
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
  onStopped,
}: MonitorSessionActionOptions) {
  const [isSwitchingEngine, setIsSwitchingEngine] = useState(false);
  const { videoRef, cameraState, opticalQuality, streamDurationSec, startCamera, stopCamera } =
    camera;
  const { engineStatus, setSessionCode, startOfflineSession, queueSessionEnd, stopMonitoring } =
    browser;
  const { isAudioUnlocked, unlockAudio, engine: audioEngine } = audio;
  const { activeSessionCodeRef, sessionStartWallMsRef, setHasActiveSession } = session;
  const { resetSessionStats, clearChartHistory } = session;

  const silenceAudio = useCallback(() => {
    isMonitoringAudioAllowedRef.current = false;
    audioEngine?.resetSilent();
  }, [audioEngine, isMonitoringAudioAllowedRef]);

  const clearSessionData = useCallback(() => {
    resetSessionStats();
    clearChartHistory();
  }, [resetSessionStats, clearChartHistory]);

  const activateSession = useCallback(
    (sessionCode: string) => {
      isMonitoringAudioAllowedRef.current = true;
      activeSessionCodeRef.current = sessionCode;
      setHasActiveSession(true);
    },
    [isMonitoringAudioAllowedRef, activeSessionCodeRef, setHasActiveSession]
  );

  const activateOfflineSession = useCallback(() => {
    const provisional = startOfflineSession();
    if (!provisional) return;
    activateSession(provisional.sessionCode);
    toast.info(
      `Offline mode active: local monitoring session #${provisional.sessionCode} started (queued for sync).`
    );
  }, [startOfflineSession, activateSession]);

  /** Python opens the camera itself on 127.0.0.1:8000; `getUserMedia` is never called. */
  const startPythonSession = useCallback(async () => {
    const started = await pythonLocal.start({ isMirrored: true, enableAudio: false });
    if (!started) {
      toast.error(
        pythonLocal.error ||
          "Could not start Local Python AI. Ensure FastAPI is running on 127.0.0.1:8000 with LOCAL_CAMERA_API_ENABLED=true."
      );
      return;
    }
    isMonitoringAudioAllowedRef.current = true;
    setHasActiveSession(true);
    toast.success("Local Python AI started (direct OpenCV camera + SQLite persistence).");
  }, [pythonLocal, isMonitoringAudioAllowedRef, setHasActiveSession]);

  const startBrowserSession = useCallback(async () => {
    if (cameraState !== "active") {
      await startCamera();
    }

    const handshake = await runPreFlightHandshake({
      runtimeMode: "browser",
      videoElement: videoRef.current,
      opticalQuality,
      isMediaPipeReady: ["running", "idle", "initializing"].includes(engineStatus),
      isCascadeReady: true,
      isAudioUnlocked,
    });
    if (!handshake.canStart) {
      toast.error(
        `Pre-Flight Safety Interlock: ${handshake.failedSubsystems.join(", ")} failed readiness check. Please resolve before starting.`
      );
      return;
    }
    if (handshake.persistenceMode === "OFFLINE_QUEUED") {
      activateOfflineSession();
      return;
    }

    try {
      const device = isMobileDevice ? "MOBILE_PORTRAIT" : "DESKTOP_HUD";
      const sessionCode = await requestBrowserSession(driverId, device);
      if (!sessionCode) return;
      activateSession(sessionCode);
      setSessionCode(sessionCode);
      toast.success(`Monitoring Session Initialized: #${sessionCode}`);
    } catch {
      activateOfflineSession();
    }
  }, [
    cameraState,
    startCamera,
    videoRef,
    opticalQuality,
    engineStatus,
    isAudioUnlocked,
    isMobileDevice,
    driverId,
    activateSession,
    activateOfflineSession,
    setSessionCode,
  ]);

  const handleStartMonitoring = useCallback(async () => {
    if (isSwitchingEngine) return;
    unlockAudio();
    silenceAudio();

    // Retrying after a lost camera: close the interrupted session before opening a new one.
    if (runtimeMode === "browser" && activeSessionCodeRef.current) {
      activeSessionCodeRef.current = null;
      setHasActiveSession(false);
      queueSessionEnd(
        Math.max(1, Math.round((Date.now() - sessionStartWallMsRef.current) / 1000))
      );
    }

    clearSessionData();
    await (runtimeMode === "python-local" ? startPythonSession() : startBrowserSession());
  }, [
    isSwitchingEngine,
    unlockAudio,
    silenceAudio,
    runtimeMode,
    activeSessionCodeRef,
    setHasActiveSession,
    queueSessionEnd,
    sessionStartWallMsRef,
    clearSessionData,
    startPythonSession,
    startBrowserSession,
  ]);

  const handleStopMonitoring = useCallback(async () => {
    // Silence first, so no late frame or event can sound the alarm during teardown.
    silenceAudio();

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
        const startedAtMs = sessionStartWallMsRef.current;
        const elapsedSec = startedAtMs > 0 ? Math.round((Date.now() - startedAtMs) / 1000) : 0;
        const durationSec = Math.max(1, streamDurationSec, elapsedSec);
        queueSessionEnd(durationSec);
        toast.success(`Session ${code} ended & queued for persistence (${durationSec}s).`);
      }
      stopMonitoring();
      stopCamera();
    }

    // Again after the asynchronous teardown.
    silenceAudio();
    clearSessionData();
    onStopped();
  }, [
    silenceAudio,
    activeSessionCodeRef,
    setHasActiveSession,
    runtimeMode,
    pythonLocal,
    sessionStartWallMsRef,
    streamDurationSec,
    queueSessionEnd,
    stopMonitoring,
    stopCamera,
    clearSessionData,
    onStopped,
  ]);

  /** Ends the running session before its camera is released for the other engine. */
  const stopCurrentEngine = useCallback(async () => {
    const code = activeSessionCodeRef.current;
    activeSessionCodeRef.current = null;
    setHasActiveSession(false);
    if (runtimeMode === "browser") {
      if (code) queueSessionEnd(streamDurationSec);
      stopMonitoring();
    } else {
      await pythonLocal.stop();
    }
    return true;
  }, [
    activeSessionCodeRef,
    setHasActiveSession,
    runtimeMode,
    queueSessionEnd,
    streamDurationSec,
    stopMonitoring,
    pythonLocal,
  ]);

  const releaseCurrentCamera = useCallback(async () => {
    if (runtimeMode === "python-local") {
      return await pythonLocal.stop();
    }
    const currentStream = (videoRef.current?.srcObject as MediaStream | null) ?? null;
    stopCamera();
    return stopAndVerifyBrowserMediaStream(currentStream);
  }, [runtimeMode, pythonLocal, videoRef, stopCamera]);

  /** Two engines must never hold the camera together, so the old one is confirmed released first. */
  const handleSwitchRuntimeMode = useCallback(
    async (targetMode: RuntimeMode) => {
      if (isSwitchingEngine || targetMode === runtimeMode) return;
      setIsSwitchingEngine(true);
      try {
        silenceAudio();
        const handoff = await executeTwoPhaseCameraHandoff(
          {
            engineId: toAdapterId(runtimeMode),
            stop: stopCurrentEngine,
            releaseCamera: releaseCurrentCamera,
          },
          { engineId: toAdapterId(targetMode), start: async () => true },
          { settleDelayMs: CAMERA_SETTLE_DELAY_MS, autoStartTarget: false }
        );
        if (!handoff.previousReleased) {
          toast.error(handoff.error || "Could not release current camera handle cleanly.");
          return;
        }

        // Again after the asynchronous handoff.
        silenceAudio();
        clearSessionData();
        setRuntimeMode(targetMode);
        try {
          localStorage.setItem("driveguard_runtime_mode", targetMode);
        } catch {
          // Storage can be disabled; the choice then lasts until the page is closed.
        }
        toast.info(
          targetMode === "browser"
            ? "Switched to Browser AI (On-device MediaPipe WASM — works offline)."
            : "Switched to Local Python AI (Direct OpenCV camera via 127.0.0.1:8000)."
        );
      } finally {
        setIsSwitchingEngine(false);
      }
    },
    [
      isSwitchingEngine,
      runtimeMode,
      silenceAudio,
      stopCurrentEngine,
      releaseCurrentCamera,
      clearSessionData,
      setRuntimeMode,
    ]
  );

  return {
    isSwitchingEngine,
    handleStartMonitoring,
    handleStopMonitoring,
    handleSwitchRuntimeMode,
  };
}
