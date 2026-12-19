"use client";

import type { RuntimeMode } from "@/components/monitor/monitor-types";
import type { useBrowserDetection } from "@/hooks/use-browser-detection";
import type { usePythonLocalEngine } from "@/hooks/use-python-local-engine";
import type { PoseZone } from "@/lib/ai";

/** Time the driver looks at each zone when Local Python AI calibrates. */
const PYTHON_ZONE_SECONDS = 4.0;

type CalibrationZone =
  `${PoseZone.CENTER | PoseZone.LEFT_MIRROR | PoseZone.RIGHT_MIRROR | PoseZone.DASHBOARD}`;

interface InlineCalibrationOptions {
  runtimeMode: RuntimeMode;
  isCameraActive: boolean;
  browser: ReturnType<typeof useBrowserDetection>;
  pythonLocal: ReturnType<typeof usePythonLocalEngine>;
  startMonitoring: () => Promise<void>;
}

/** Calibration actions of the Live Monitor, sent to whichever engine is selected. */
export function useInlineCalibration({
  runtimeMode,
  isCameraActive,
  browser,
  pythonLocal,
  startMonitoring,
}: InlineCalibrationOptions) {
  const isBrowser = runtimeMode === "browser";

  /** Calibration needs a picture, so monitoring is started first when the camera is off. */
  const runWithCamera = (action: () => void) => {
    if (isCameraActive) action();
    else void startMonitoring().then(action);
  };

  return {
    startAllZones: () =>
      runWithCamera(() => {
        if (isBrowser) browser.startCalibration();
        else void pythonLocal.startCalibration(true, PYTHON_ZONE_SECONDS);
      }),
    recalibrateZone: (zone: CalibrationZone) =>
      runWithCamera(() => {
        if (isBrowser) browser.recalibrateZone(zone as PoseZone);
        else void pythonLocal.recalibrateZone(zone, PYTHON_ZONE_SECONDS);
      }),
    skipZone: () => {
      if (isBrowser) browser.skipCalibrationStep();
      else void pythonLocal.skipCalibrationStep();
    },
    cancel: () => {
      if (isBrowser) browser.cancelCalibration();
      else void pythonLocal.cancelCalibration();
    },
  };
}
