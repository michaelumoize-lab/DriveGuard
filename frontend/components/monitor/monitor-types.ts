import type { BlinkBaseline } from "@/lib/calibration/blink-baseline";
import type { InspectorTab } from "./inspector-workspace";

export type RuntimeMode = "browser" | "python-local";

export interface InitialDriverProfileData {
  engineType?: "BROWSER" | "PYTHON" | string;
  isCalibrated: boolean;
  calibrationMode: string;
  centerEarMedian: number;
  centerEarMadScaled: number;
  /** Blink summary; a `null` value was not measured. */
  blinkBaseline: BlinkBaseline;
  neutralPitchDeg: number;
  neutralYawDeg: number;
  neutralRotMat?: number[][] | null;
  calibrationIsMirrored?: boolean | null;
  calibrationReliability: number;
  profileVersion?: number;
  profileHash?: string | null;
  zoneBaselines: Record<string, unknown> | null;
}

export interface InitialUserPreferencesData {
  audioAlertsEnabled: boolean;
  sensitivityLevel: string;
  mirrorSuppression: boolean;
  wearsGlasses: boolean;
}

export interface UnifiedLiveMonitorProps {
  driverId?: string;
  initialDriverProfile?: InitialDriverProfileData | null;
  initialPythonProfile?: InitialDriverProfileData | null;
  initialPreferences?: InitialUserPreferencesData;
  initialConsoleMode?: "cockpit" | "diagnostics";
  initialInspectorTab?: InspectorTab;
  initialRuntimeMode?: RuntimeMode;
  initialOrientation?: "portrait" | "landscape";
}
