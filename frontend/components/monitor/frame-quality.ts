import type { useCamera } from "@/hooks/use-camera";
import type { FrameTelemetry } from "@/types/telemetry";
import type { FrameQuality } from "./detailed-view";

const GOOD_BROWSER_LEVELS = ["EXCELLENT", "ACCEPTABLE"];
const GOOD_PYTHON_LEVELS = ["EXCELLENT", "ACCEPTABLE", "OPTIMAL"];

export function browserFrameQuality(
  quality: ReturnType<typeof useCamera>["opticalQuality"]
): FrameQuality | null {
  if (!quality) return null;
  return {
    label: quality.overallQuality,
    isGood: GOOD_BROWSER_LEVELS.includes(quality.overallQuality),
    luminance: quality.meanLuminance,
    blurVariance: quality.blurVarianceScore,
  };
}

export function pythonFrameQuality(telemetry: FrameTelemetry | null): FrameQuality | null {
  const quality = telemetry?.optical_quality;
  if (!quality) return null;
  return {
    label: quality.status,
    isGood: GOOD_PYTHON_LEVELS.includes(quality.status),
    luminance: quality.mean_luminance,
    blurVariance: quality.blur_variance,
  };
}
