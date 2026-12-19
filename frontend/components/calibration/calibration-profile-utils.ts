import {
  CalibrationProgress,
  computeZoneThresholds,
  DriverBehaviourProfileData,
} from "@/lib/ai";
import { keepMeasuredBlinkBaseline } from "@/lib/calibration/blink-baseline";
import type { CalibratedProfilePayload, CalibrationPhase } from "@/types/telemetry";
import type { InitialDriverProfileData } from "@/components/monitor/monitor-types";

/**
 * Converts an on-device Browser AI `DriverBehaviourProfileData` into the UI
 * profile shape consumed by the calibration inspector and monitor components.
 */
export function browserProfileToInitialData(
  profile: DriverBehaviourProfileData
): InitialDriverProfileData {
  const mappedZones: Record<string, unknown> = {};
  for (const [zoneKey, zb] of Object.entries(profile.zoneBaselines || {})) {
    if (!zb || typeof zb !== "object") continue;
    const th = computeZoneThresholds(zb.earMedian, zb.earMadScaled);
    mappedZones[zoneKey] = {
      zone: zb.zone,
      ear_median: zb.earMedian,
      ear_mad_scaled: zb.earMadScaled,
      dynamic_closure_threshold: th.closureThreshold,
      dynamic_warning_threshold: th.reopenThreshold,
      sample_count: zb.sampleCount,
      pose_yaw_median: zb.yawMedianDeg,
      pose_pitch_median: zb.pitchMedianDeg,
    };
  }

  return {
    engineType: "BROWSER",
    isCalibrated: true,
    calibrationMode: profile.calibrationMode || "FOUR_ZONE",
    centerEarMedian: profile.centerEarMedian,
    centerEarMadScaled: profile.centerEarMadScaled,
    blinkBaseline: keepMeasuredBlinkBaseline(profile),
    neutralPitchDeg: profile.neutralPitchDeg,
    neutralYawDeg: profile.neutralYawDeg,
    neutralRotMat: profile.neutralRotMat ?? null,
    calibrationIsMirrored: profile.calibrationIsMirrored ?? false,
    calibrationReliability: profile.calibrationReliability,
    profileVersion: profile.profileVersion,
    profileHash: profile.contentHash ?? null,
    zoneBaselines: mappedZones,
  };
}

/**
 * Adapts Browser AI `CalibrationProgress` snapshots into the canonical
 * `CalibrationPhase` contract shared with the Python Local AI engine.
 */
export function browserPhaseToUiCalibrationPhase(
  phase: CalibrationProgress | null
): CalibrationPhase | null {
  if (!phase) return null;
  return {
    current_zone: phase.currentZone,
    phase_index: phase.stepIndex,
    total_phases: phase.totalSteps,
    zone_progress_pct: phase.zoneProgressPct,
    total_progress_pct: phase.overallProgressPct,
    instruction: phase.guidanceText,
    is_completed: phase.isCompleted,
    rejection_reason: phase.rejectedReason ?? null,
    stable_samples_count: Math.round(phase.zoneProgressPct),
    target_samples_count: 100,
    is_head_in_target_zone: phase.inZone,
    stability_feedback: phase.guidanceText,
    quality_warnings: [],
  };
}

/**
 * Converts a Local Python AI `CalibratedProfilePayload` into the canonical
 * `InitialDriverProfileData` UI shape tagged explicitly as `engineType: "PYTHON"`.
 */
export function pythonProfilePayloadToInitialData(
  payload: CalibratedProfilePayload
): InitialDriverProfileData {
  return {
    engineType: "PYTHON",
    isCalibrated: true,
    calibrationMode: payload.calibration_mode || "FOUR_ZONE",
    centerEarMedian: payload.center_ear_median,
    centerEarMadScaled:
      payload.center_ear_mad_scaled ??
      payload.zone_baselines?.CENTER?.ear_mad_scaled ??
      0.018,
    blinkBaseline: keepMeasuredBlinkBaseline({
      blinkDurationMedianMs: payload.blink_duration_median_ms,
      blinkDurationMadMs: payload.blink_duration_mad_ms,
      blinkRcrMedian: payload.blink_rcr_median,
      blinkRcrMad: payload.blink_rcr_mad,
      blinkFreqMedianPerMin: payload.blink_freq_median_per_min,
      blinkFreqMadPerMin: payload.blink_freq_mad_per_min,
      baselinePerclosPct: payload.baseline_perclos_pct,
      blinkAmplitudeMedian: payload.blink_amplitude_median,
      temporalBlinksSampled: payload.temporal_blinks_sampled,
    }),
    neutralPitchDeg: payload.neutral_pitch_deg,
    neutralYawDeg: payload.neutral_yaw_deg,
    neutralRotMat: payload.neutral_rot_mat ?? null,
    calibrationIsMirrored: payload.calibration_is_mirrored ?? null,
    calibrationReliability: payload.calibration_reliability,
    zoneBaselines: (payload.zone_baselines as Record<string, unknown>) ?? {},
  };
}
