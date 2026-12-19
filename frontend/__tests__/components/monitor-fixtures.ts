/** Fake camera, engine and audio hooks, so the monitor screens can be tested without hardware. */

import { vi } from "vitest";
import {
  DrowsinessState,
  OperationalState,
  PoseZone,
  type DetectionTelemetry,
} from "@/lib/ai/types";
import type { FrameTelemetry } from "@/types/telemetry";

/** A normal, attentive driver as reported by Browser AI. */
export function makeDetection(overrides: Partial<DetectionTelemetry> = {}): DetectionTelemetry {
  return {
    frameId: 1,
    timestampMs: 1_700_000_000_000,
    hasFace: true,
    operationalState: OperationalState.MONITORING_ACTIVE,
    engineType: "BROWSER",
    alertState: DrowsinessState.NORMAL,
    severity: 0,
    primaryReason: "Driver alert",
    reasons: [],
    ear: 0.29,
    rawEar: 0.29,
    leftEar: 0.29,
    rightEar: 0.29,
    earClosureThreshold: 0.21,
    perclosPct: 3,
    effectivePerclosPct: 3,
    perclosCoveragePct: 100,
    perclosReliable: true,
    isClosed: false,
    closureDurationMs: 0,
    blinkCount: 4,
    recentBlinkDurationMs: 180,
    recentBlinkRcr: null,
    mar: 0.1,
    isYawning: false,
    yawnCount: 0,
    pitchDeg: -1,
    yawDeg: 1,
    rollDeg: 0,
    poseZone: PoseZone.CENTER,
    isLookingAway: false,
    inferenceFps: 12,
    inferenceLatencyMs: 20,
    qualityScore: 0.9,
    runtimeMode: "browser",
    persistenceSyncStatus: "synced",
    ...overrides,
  };
}

export function makeCamera() {
  const videoRef: { current: HTMLVideoElement | null } = { current: null };
  return {
    videoRef,
    cameraState: "not-initialized" as string,
    error: null,
    devices: [],
    selectedDeviceId: null,
    facingMode: "user",
    resolution: { width: 640, height: 480 },
    isMirrored: true,
    setIsMirrored: vi.fn(),
    streamDurationSec: 65,
    opticalQuality: null,
    isFeedStalled: false,
    startCamera: vi.fn(async () => {
      if (!videoRef.current) return;
      // jsdom has no media streams; the screens only check that one is attached.
      Object.defineProperty(videoRef.current, "srcObject", {
        value: { getTracks: () => [] },
        configurable: true,
        writable: true,
      });
    }),
    stopCamera: vi.fn(),
    pauseCamera: vi.fn(),
    resumeCamera: vi.fn(),
    switchFacingMode: vi.fn(),
    selectDevice: vi.fn(),
    captureSnapshot: vi.fn(async () => null),
    refreshDevices: vi.fn(),
  };
}

export function makeBrowserEngine() {
  return {
    engineStatus: "idle",
    processingHealth: "HEALTHY",
    telemetry: null as DetectionTelemetry | null,
    calibration: null,
    calibrationPhase: null,
    isCalibrated: true,
    activeProfile: null,
    sessionCode: null,
    setSessionCode: vi.fn(),
    syncStatus: "synced",
    storageMode: "indexeddb",
    startMonitoring: vi.fn(async () => {}),
    pauseMonitoring: vi.fn(),
    resumeMonitoring: vi.fn(),
    stopMonitoring: vi.fn(),
    recordedFrameCount: 0,
    exportTelemetryJsonl: vi.fn(() => ""),
    startCalibration: vi.fn(),
    skipCalibrationStep: vi.fn(),
    recalibrateZone: vi.fn(),
    cancelCalibration: vi.fn(),
    setOpticalQuality: vi.fn(),
    startOfflineSession: vi.fn(() => ({ sessionCode: "OFF-1" })),
    queueSessionEnd: vi.fn(),
  };
}

export function makePythonEngine() {
  return {
    isRunning: false,
    isStarting: false,
    connectionStatus: "disconnected",
    backendProcessingStatus: "idle",
    telemetry: null as FrameTelemetry | null,
    calibration: null,
    isCalibrated: true,
    activeProfile: null,
    mjpegPreviewUrl: null,
    error: null as string | null,
    isTelemetryLost: false,
    start: vi.fn(async () => true),
    stop: vi.fn(async () => true),
    reconnectWebSocket: vi.fn(),
    startCalibration: vi.fn(),
    skipCalibrationStep: vi.fn(),
    cancelCalibration: vi.fn(),
    recalibrateZone: vi.fn(),
  };
}

export function makeAudio() {
  return {
    isAudioUnlocked: true,
    isMuted: false,
    volume: 0.8,
    audioStatus: "ready",
    toggleMute: vi.fn(),
    setVolume: vi.fn(),
    unlockAudio: vi.fn(async () => true),
    testAlert: vi.fn(),
    testAllAlerts: vi.fn(async () => true),
    engine: { setRiskState: vi.fn(), resetSilent: vi.fn(), setMonitoringLost: vi.fn() },
  };
}
