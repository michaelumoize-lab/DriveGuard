"""
Personalised Driver Behaviour Profile (PDBP) and Staged 4-Zone Guided Calibration Engine.

Implements:
- Staged Calibration:
  - Stage 1 (Quick Center-Only): Calibrates CENTER zone primary baseline and derives heuristic zone offsets
  - Stage 2 (Full 4-Zone Guided): Calibrates separate behavioural baselines for:
      1. CENTER (Looking straight ahead - Primary Reference)
      2. LEFT_MIRROR (Looking toward left mirror)
      3. RIGHT_MIRROR (Looking toward right mirror)
      4. DASHBOARD (Looking down toward instrument cluster)
- Robust Median & Scaled MAD (1.4826 * MAD + eps) statistics with minimum floors
- Dual-Anchor Drift-Safe Baseline Adaptation (frozen during suspected drowsiness or low reliability)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from backend.app.ai.pdbp_models import (
    BlinkEventLike,
    DriverBehaviourProfile,
    ZoneBaseline,
    compute_median_and_scaled_mad,
)
from backend.app.ai.pdbp_models import (
    ImmutableProfileSnapshot as ImmutableProfileSnapshot,
)
from backend.app.ai.pdbp_models import (
    ImmutableZoneBaseline as ImmutableZoneBaseline,
)
from backend.app.ai.pdbp_models import (
    _pack_bool as _pack_bool,
)
from backend.app.ai.pdbp_models import (
    _pack_float as _pack_float,
)
from backend.app.ai.pdbp_models import (
    _pack_int as _pack_int,
)
from backend.app.ai.pdbp_models import (
    _pack_matrix as _pack_matrix,
)
from backend.app.ai.pdbp_models import (
    _pack_str as _pack_str,
)
from backend.app.ai.pdbp_models import (
    compute_canonical_profile_fingerprint as compute_canonical_profile_fingerprint,
)
from backend.app.ai.pdbp_models import (
    compute_robust_z as compute_robust_z,
)
from backend.app.ai.pdbp_models import (
    create_immutable_profile_snapshot as create_immutable_profile_snapshot,
)
from backend.app.ai.so3_calibration import (
    NeutralRotationResult as NeutralRotationResult,
)
from backend.app.ai.so3_calibration import (
    aggregate_neutral_rotation_matrix,
)
from backend.app.ai.so3_calibration import (
    project_onto_so3 as project_onto_so3,
)
from backend.app.features.head_pose import PoseZone, is_valid_rotation_matrix
from backend.app.features.profile_validation import (
    compute_perclos_p80_threshold,
    estimate_closed_fraction,
)


@dataclass
class CalibrationStepConfig:
    """Configuration for a single step in the guided calibration sequence."""

    zone: PoseZone
    duration_sec: float
    instruction: str
    step_type: str = "SPATIAL_ZONE"  # "SPATIAL_ZONE" or "BLINK_CADENCE"


FOUR_ZONE_CALIBRATION_PLAN: Tuple[CalibrationStepConfig, ...] = (
    CalibrationStepConfig(
        zone=PoseZone.CENTER,
        duration_sec=18.0,
        instruction="STEP 1/4 [CENTER]: Sit naturally, look straight ahead at the road, and blink normally.",
    ),
    CalibrationStepConfig(
        zone=PoseZone.LEFT_MIRROR,
        duration_sec=6.0,
        instruction="STEP 2/4 [LEFT MIRROR]: Glance toward your left side mirror naturally.",
    ),
    CalibrationStepConfig(
        zone=PoseZone.RIGHT_MIRROR,
        duration_sec=6.0,
        instruction="STEP 3/4 [RIGHT MIRROR]: Glance toward your right side mirror naturally.",
    ),
    CalibrationStepConfig(
        zone=PoseZone.DASHBOARD,
        duration_sec=6.0,
        instruction="STEP 4/4 [DASHBOARD]: Glance slightly down toward the instrument cluster.",
    ),
)

THREE_ZONE_CALIBRATION_PLAN: Tuple[CalibrationStepConfig, ...] = (
    CalibrationStepConfig(
        zone=PoseZone.CENTER,
        duration_sec=18.0,
        instruction="STEP 1/3 [CENTER]: Sit naturally, look straight ahead at the road, and blink normally.",
    ),
    CalibrationStepConfig(
        zone=PoseZone.LEFT_MIRROR,
        duration_sec=6.0,
        instruction="STEP 2/3 [LEFT MIRROR]: Glance toward your left side mirror naturally.",
    ),
    CalibrationStepConfig(
        zone=PoseZone.RIGHT_MIRROR,
        duration_sec=6.0,
        instruction="STEP 3/3 [RIGHT MIRROR]: Glance toward your right side mirror naturally.",
    ),
)

CENTER_ONLY_CALIBRATION_PLAN: Tuple[CalibrationStepConfig, ...] = (
    CalibrationStepConfig(
        zone=PoseZone.CENTER,
        duration_sec=20.0,
        instruction="STEP 1/1 [CENTER]: Sit naturally, look straight ahead, and blink normally.",
    ),
)


# Fix 11: recommended minimum ALIGNED collection time per zone (seconds of steady,
# in-zone, good-quality frames). Pass as `min_collection_sec_by_zone` to make each
# step time-based instead of ending after a fixed number of samples (~1.5 s).
RECOMMENDED_MIN_COLLECTION_SEC: Dict[str, float] = {
    PoseZone.CENTER.value: 20.0,
    PoseZone.LEFT_MIRROR.value: 5.0,
    PoseZone.RIGHT_MIRROR.value: 5.0,
    PoseZone.DASHBOARD.value: 5.0,
}

# Fix 11: open-eye baseline sample filter. Frames below this fraction of the zone's
# provisional median are partial/complete blinks; frames far above are landmark noise
# or wide-eyed staring. Both are excluded before median/MAD are computed.
OPEN_EYE_SAMPLE_MIN_RATIO: float = 0.80
OPEN_EYE_SAMPLE_MAX_RATIO: float = 1.25

# Fix 12: in-session blink detection on the CENTER step (the frame-level blink detector
# cannot run before thresholds exist, so initial calibration previously recorded no blinks).
SESSION_BLINK_CLOSE_RATIO: float = 0.75
SESSION_BLINK_REOPEN_RATIO: float = 0.88
SESSION_BLINK_MIN_MS: float = 60.0
SESSION_BLINK_MAX_MS: float = 700.0
SESSION_BLINK_MIN_OPEN_SAMPLES: int = 20


@dataclass(frozen=True)
class SessionBlink:
    """Blink measured from raw EAR during calibration (no velocity profile, so no RCR)."""

    start_ts_ms: float
    duration_ms: float
    amplitude: float


def filter_open_eye_samples(values: List[float]) -> List[int]:
    """
    Return indices of samples that represent a steady OPEN eye: within
    [OPEN_EYE_SAMPLE_MIN_RATIO, OPEN_EYE_SAMPLE_MAX_RATIO] x provisional median.
    Falls back to all indices when filtering would leave too few samples.
    """
    if len(values) < 5:
        return list(range(len(values)))
    med = float(np.median(values))
    if med <= 0.0:
        return list(range(len(values)))
    lo, hi = OPEN_EYE_SAMPLE_MIN_RATIO * med, OPEN_EYE_SAMPLE_MAX_RATIO * med
    kept = [i for i, v in enumerate(values) if lo <= v <= hi]
    if len(kept) < max(3, len(values) // 2):
        return list(range(len(values)))
    return kept


# Initial CENTER Alignment Policy (Mount-Agnostic: Centered Webcams & Oblique Car Mounts):
# Allows both centered PC/laptop webcams (yaw ~ 0°, upward screen tilt up to +22° pitch)
# and off-center vehicle mounts (A-pillar, center console, dashboard) within +/- 32.0 degrees
# yaw and -18.0 to +22.0 degrees pitch relative to the camera frame.
# Beyond 35 degrees yaw, perspective foreshortening and facial landmark degradation
# degrade SO(3) PnP stability.
DEFAULT_INITIAL_CENTER_MAX_YAW_DEG: float = 32.0
DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG: float = -18.0
DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG: float = 22.0

DEFAULT_RECALIBRATION_CENTER_MAX_YAW_DEG: float = 13.0
DEFAULT_RECALIBRATION_CENTER_MAX_PITCH_DEG: float = 11.0
# Mirror calibration minimum relative yaw aligned with live head_pose.py (+/-14.0 deg)
# so slight head shifts (7-13 deg) never prematurely count as LEFT_MIRROR or RIGHT_MIRROR.
DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG: float = 14.0


class GuidedCalibrationSession:
    """
    Manages interactive 4-zone (CENTER, LEFT_MIRROR, RIGHT_MIRROR, DASHBOARD) guided calibration,
    individual zone recalibration, quality gating, and construction of a DriverBehaviourProfile.
    """

    def __init__(
        self,
        driver_id: str = "driver_001",
        four_zone_mode: bool = True,
        three_zone_mode: bool = False,
        step_duration_sec: Optional[float] = None,
        target_zone: Optional[PoseZone | str] = None,
        existing_profile: Optional[DriverBehaviourProfile] = None,
        include_blink_baseline: bool = False,
        blink_baseline_duration_sec: float = 120.0,
        initial_center_max_yaw_deg: float = DEFAULT_INITIAL_CENTER_MAX_YAW_DEG,
        initial_center_min_pitch_deg: float = DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG,
        initial_center_max_pitch_deg: float = DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG,
        recalibration_center_max_yaw_deg: float = DEFAULT_RECALIBRATION_CENTER_MAX_YAW_DEG,
        recalibration_center_max_pitch_deg: float = DEFAULT_RECALIBRATION_CENTER_MAX_PITCH_DEG,
        is_mirrored: Optional[bool] = None,
        max_neutral_inlier_rms_deg: float = 2.8,
        min_collection_sec_by_zone: Optional[Mapping[Union[PoseZone, str], float]] = None,
    ) -> None:
        self.driver_id = driver_id
        # Fix 11: time-based step completion (None = legacy sample-count completion).
        self.min_collection_sec_by_zone: Optional[Dict[str, float]] = (
            {(k.value if isinstance(k, PoseZone) else str(k)): float(v) for k, v in min_collection_sec_by_zone.items()}
            if min_collection_sec_by_zone is not None
            else None
        )
        self.four_zone_mode = four_zone_mode
        self.three_zone_mode = three_zone_mode
        self.step_duration_sec = step_duration_sec
        self.include_blink_baseline = include_blink_baseline
        self.blink_baseline_duration_sec = float(blink_baseline_duration_sec)
        self.blink_only_mode = str(target_zone) == "BLINK_CADENCE"
        self.target_zone = None if self.blink_only_mode else target_zone
        self.existing_profile = existing_profile
        self.initial_center_max_yaw_deg = float(initial_center_max_yaw_deg)
        self.initial_center_min_pitch_deg = float(initial_center_min_pitch_deg)
        self.initial_center_max_pitch_deg = float(initial_center_max_pitch_deg)
        self.recalibration_center_max_yaw_deg = float(recalibration_center_max_yaw_deg)
        self.recalibration_center_max_pitch_deg = float(recalibration_center_max_pitch_deg)
        self.is_mirrored: Optional[bool] = is_mirrored
        self.max_neutral_inlier_rms_deg: float = float(max_neutral_inlier_rms_deg)

        if self.blink_only_mode:
            base_steps: Tuple[CalibrationStepConfig, ...] = (
                CalibrationStepConfig(
                    zone=PoseZone.CENTER,
                    duration_sec=self.blink_baseline_duration_sec,
                    instruction="STEP 1/1 [2-MIN BLINK STREAM]: Sit comfortably, look straight ahead naturally, and blink normally for 2 minutes.",
                    step_type="BLINK_CADENCE",
                ),
            )
        elif self.target_zone is not None:
            zone_enum = PoseZone(self.target_zone) if isinstance(self.target_zone, str) else self.target_zone
            matching = [s for s in FOUR_ZONE_CALIBRATION_PLAN if s.zone == zone_enum]
            base_steps = (
                (matching[0],)
                if matching
                else (
                    CalibrationStepConfig(
                        zone=zone_enum,
                        duration_sec=6.0,
                        instruction=f"Calibrate [{zone_enum.value}]",
                    ),
                )
            )
        elif four_zone_mode:
            base_steps = FOUR_ZONE_CALIBRATION_PLAN
        elif three_zone_mode:
            base_steps = THREE_ZONE_CALIBRATION_PLAN
        else:
            base_steps = CENTER_ONLY_CALIBRATION_PLAN

        if step_duration_sec is not None and not self.blink_only_mode:
            spatial_steps = tuple(
                CalibrationStepConfig(
                    zone=s.zone,
                    duration_sec=float(step_duration_sec),
                    instruction=s.instruction,
                    step_type=s.step_type,
                )
                for s in base_steps
            )
        else:
            spatial_steps = base_steps

        if self.include_blink_baseline and not self.blink_only_mode and self.target_zone is None:
            total_n = len(spatial_steps) + 1
            blink_step = CalibrationStepConfig(
                zone=PoseZone.CENTER,
                duration_sec=self.blink_baseline_duration_sec,
                instruction=(
                    f"STEP {total_n}/{total_n} [2-MIN BLINK STREAM]: Sit comfortably, look ahead naturally, "
                    "and blink normally for 2 minutes so DriveGuard learns your personal blink rate & speed."
                ),
                step_type="BLINK_CADENCE",
            )
            self.steps = spatial_steps + (blink_step,)
        else:
            self.steps = spatial_steps

        self.is_running: bool = False
        self.is_completed: bool = False
        self.rejection_reason: Optional[str] = None
        self.quality_warnings: List[str] = []

        self._step_idx: int = 0
        self._step_start_ts_ms: Optional[float] = None
        self._total_frames_by_zone: Dict[str, int] = {s.zone.value: 0 for s in self.steps}
        self._valid_frames_by_zone: Dict[str, int] = {s.zone.value: 0 for s in self.steps}
        self._ear_samples_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._ear_left_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._ear_right_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._blendshape_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._pitch_samples_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._yaw_samples_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._confidence_by_zone: Dict[str, List[float]] = {s.zone.value: [] for s in self.steps}
        self._reliabilities: List[float] = []
        self._collected_blinks: List[BlinkEventLike] = []
        self._candidate_rot_mats: List[np.ndarray] = []
        self._candidate_rot_timestamps_ms: List[float] = []
        self._center_step_start_ts_ms: Optional[float] = None

        # Fix 11 / Fix 12 accumulators
        self._collection_sec_by_zone: Dict[str, float] = {s.zone.value: 0.0 for s in self.steps}
        self._session_blinks: List[SessionBlink] = []
        self._sb_start_ts_ms: Optional[float] = None
        self._sb_min_ear: float = 1.0
        self._sb_provisional_open: Optional[float] = None
        # (dt_s, ear) of every aligned CENTER frame, for a measured baseline PERCLOS
        self._center_frame_ears: List[Tuple[float, float]] = []

        # 2-Minute Natural Blink Cadence Phase Accumulators
        self._blink_phase_elapsed_sec: float = 0.0
        self._blink_phase_valid_ms: float = 0.0
        self._blink_phase_closed_ms: float = 0.0
        self._last_blink_duration_ms: Optional[float] = None

        # Target-Acquisition Spatial Gating
        if step_duration_sec is not None and step_duration_sec <= 1.0:
            self.target_samples_per_zone: int = max(4, int(step_duration_sec * 25))
        else:
            self.target_samples_per_zone = 45  # ~1.5 seconds of stable gaze per zone
        self._learned_neutral_pitch: float = 0.0
        self._learned_neutral_yaw: float = 0.0
        self._is_aligned: bool = False
        self._feedback_msg: str = "Aligning..."
        self._last_pose_ts: Optional[float] = None
        self._last_pitch: Optional[float] = None
        self._last_yaw: Optional[float] = None

        # Inter-Zone Transition Grace Period (2.0s buffer to comfortably reposition between zones)
        self._inter_zone_grace_sec: float = 2.0
        self._grace_until_ts_ms: Optional[float] = None
        self._grace_zone_name: Optional[str] = None

    def start(self, timestamp_ms: Optional[float] = None) -> None:
        """Start or restart the guided calibration workflow."""
        self.is_running = True
        self.is_completed = False
        self.rejection_reason = None
        self.quality_warnings = []
        self._candidate_rot_mats = []
        self._candidate_rot_timestamps_ms = []
        self._center_step_start_ts_ms: Optional[float] = None
        self._step_idx = 0
        self._step_start_ts_ms = timestamp_ms
        self._learned_neutral_pitch = 0.0
        self._learned_neutral_yaw = 0.0
        self._is_aligned = False
        self._feedback_msg = "Look straight ahead at center roadway"
        self._grace_until_ts_ms = None
        self._grace_zone_name = None
        for s in self.steps:
            z = s.zone.value
            self._total_frames_by_zone[z] = 0
            self._valid_frames_by_zone[z] = 0
            self._ear_samples_by_zone[z] = []
            self._ear_left_by_zone[z] = []
            self._ear_right_by_zone[z] = []
            self._blendshape_by_zone[z] = []
            self._pitch_samples_by_zone[z] = []
            self._yaw_samples_by_zone[z] = []
            self._confidence_by_zone[z] = []
        self._reliabilities.clear()
        self._collected_blinks.clear()
        self._blink_phase_elapsed_sec = 0.0
        self._blink_phase_valid_ms = 0.0
        self._blink_phase_closed_ms = 0.0
        self._last_blink_duration_ms = None
        self._last_pose_ts = None
        self._last_pitch = None
        self._last_yaw = None

    @property
    def current_step(self) -> CalibrationStepConfig:
        return self.steps[min(self._step_idx, len(self.steps) - 1)]

    def is_pose_aligned_with_target(
        self,
        target_zone: PoseZone,
        pitch_deg: float,
        yaw_deg: float,
    ) -> Tuple[bool, str]:
        """
        Verify whether the driver's head is oriented toward target_zone.
        Returns (is_aligned, feedback_instruction).
        """
        has_calibrated_reference = self.existing_profile is not None and (
            getattr(self.existing_profile, "is_calibrated", False)
            or getattr(self.existing_profile, "neutral_rot_mat", None) is not None
            or getattr(self.existing_profile, "neutral_yaw_deg", 0.0) != 0.0
            or getattr(self.existing_profile, "neutral_pitch_deg", 0.0) != 0.0
        )

        if target_zone == PoseZone.CENTER:
            is_full_calibration_center = self._step_idx == 0 and self.target_zone is None and not self.blink_only_mode
            if is_full_calibration_center or (self._step_idx == 0 and not has_calibrated_reference):
                # Mount-agnostic initial CENTER alignment policy for fresh or full recalibration:
                # Supports centered PC/laptop webcams (0° yaw, upward tilt up to +22° pitch) AND
                # off-center vehicle mounts (A-pillar, center console) up to ±32° yaw without
                # locking the driver into a previous camera's mounting angle.
                if abs(yaw_deg) > self.initial_center_max_yaw_deg:
                    return (
                        False,
                        f"Look straight ahead: turn face forward (yaw {yaw_deg:+.0f}° > ±{self.initial_center_max_yaw_deg:.0f}°)",
                    )
                if pitch_deg > self.initial_center_max_pitch_deg:
                    return (
                        False,
                        f"Look straight ahead: tilt chin down slightly (pitch {pitch_deg:+.0f}° > +{self.initial_center_max_pitch_deg:.0f}°)",
                    )
                if pitch_deg < self.initial_center_min_pitch_deg:
                    return (
                        False,
                        f"Look straight ahead: lift chin up slightly (pitch {pitch_deg:+.0f}° < {self.initial_center_min_pitch_deg:.0f}°)",
                    )
                return True, "Holding Steady (Center Roadway)"
            else:
                # Established reference (recalibration or subsequent step with established reference)
                if has_calibrated_reference:
                    ref_yaw = (
                        self.existing_profile.neutral_yaw_deg
                        if getattr(self.existing_profile, "neutral_yaw_deg", None) is not None
                        else 0.0
                    )
                    ref_pitch = (
                        self.existing_profile.neutral_pitch_deg
                        if getattr(self.existing_profile, "neutral_pitch_deg", None) is not None
                        else 0.0
                    )
                elif self._step_idx > 0:
                    ref_yaw = self._learned_neutral_yaw
                    ref_pitch = self._learned_neutral_pitch
                else:
                    ref_yaw = 0.0
                    ref_pitch = 0.0
                rel_yaw = yaw_deg - ref_yaw
                rel_pitch = pitch_deg - ref_pitch
                if abs(rel_yaw) > self.recalibration_center_max_yaw_deg:
                    return False, f"Look straight ahead: turn face to center (rel yaw {rel_yaw:+.0f}°)"
                if abs(rel_pitch) > self.recalibration_center_max_pitch_deg:
                    return False, f"Look straight ahead: level head to center (rel pitch {rel_pitch:+.0f}°)"
                return True, "Holding Steady (Center Roadway)"

        # Relative reference for peripheral zones
        if self.target_zone is not None and has_calibrated_reference:
            ref_yaw = (
                self.existing_profile.neutral_yaw_deg
                if getattr(self.existing_profile, "neutral_yaw_deg", None) is not None
                else 0.0
            )
            ref_pitch = (
                self.existing_profile.neutral_pitch_deg
                if getattr(self.existing_profile, "neutral_pitch_deg", None) is not None
                else 0.0
            )
        elif self._step_idx > 0:
            ref_yaw = self._learned_neutral_yaw
            ref_pitch = self._learned_neutral_pitch
        else:
            ref_yaw = 0.0
            ref_pitch = 0.0
        rel_yaw = yaw_deg - ref_yaw
        rel_pitch = pitch_deg - ref_pitch

        if target_zone == PoseZone.LEFT_MIRROR:
            # Driver turning left yields positive relative yaw in front-facing camera frame
            if rel_yaw < DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG:
                return (
                    False,
                    f"Turn head left toward Driver Mirror <- (need +{DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG:.0f}°, current {rel_yaw:+.0f}°)",
                )
            return True, "Holding Steady (Driver Mirror)"

        elif target_zone == PoseZone.RIGHT_MIRROR:
            # Driver turning right yields negative relative yaw in front-facing camera frame
            if rel_yaw > -DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG:
                return (
                    False,
                    f"Turn head right toward Passenger Mirror -> (need -{DEFAULT_MIRROR_CALIBRATION_MIN_YAW_DEG:.0f}°, current {rel_yaw:+.0f}°)",
                )
            return True, "Holding Steady (Passenger Mirror)"

        elif target_zone == PoseZone.DASHBOARD:
            # Require head yaw to be centered (|yaw| < 16.0 deg) and pitch to be intentionally down (<= -6.0 deg)
            # so returning from a side mirror cannot accidentally trigger it.
            if abs(rel_yaw) >= 16.0:
                return False, f"Center head before looking down (yaw {rel_yaw:+.0f}°)"
            if rel_pitch > -6.0:
                return False, f"Glance downward at Dashboard v (need -6° pitch, current {rel_pitch:+.0f}°)"
            return True, "Holding Steady (Dashboard)"

        return True, "Holding Steady"

    def get_progress(self, timestamp_ms: float) -> Tuple[int, int, float, str, bool, str]:
        """
        Return (current_step_num, total_steps, step_progress_ratio, instruction_text, is_aligned, feedback_text).
        """
        if not self.is_running:
            return 0, len(self.steps), 0.0, "Calibration idle", False, "Idle"

        # Display transition grace countdown if currently waiting between zones
        if self._grace_until_ts_ms is not None and timestamp_ms < self._grace_until_ts_ms:
            remaining_sec = max(0.1, (self._grace_until_ts_ms - timestamp_ms) / 1000.0)
            return (
                self._step_idx + 1,
                len(self.steps),
                0.0,
                f"Get ready to glance at {self._grace_zone_name}...",
                False,
                f"Get ready to glance at {self._grace_zone_name} ({remaining_sec:.1f}s)...",
            )

        step = self.current_step
        if step.step_type == "BLINK_CADENCE":
            ratio = float(np.clip(self._blink_phase_elapsed_sec / max(1.0, step.duration_sec), 0.0, 1.0))
            return (
                self._step_idx + 1,
                len(self.steps),
                ratio,
                step.instruction,
                self._is_aligned,
                self._feedback_msg,
            )

        z_key = step.zone.value
        need_sec = self._min_collection_sec_for(step)
        if need_sec is not None:
            ratio = float(np.clip(self._collection_sec_by_zone.get(z_key, 0.0) / max(0.1, need_sec), 0.0, 1.0))
        else:
            samples = len(self._ear_samples_by_zone.get(z_key, []))
            zone_target = (
                min(40, self.target_samples_per_zone)
                if step.zone in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR, PoseZone.DASHBOARD)
                else self.target_samples_per_zone
            )
            ratio = float(np.clip(samples / max(1, zone_target), 0.0, 1.0))
        return (
            self._step_idx + 1,
            len(self.steps),
            ratio,
            step.instruction,
            self._is_aligned,
            self._feedback_msg,
        )

    def _min_collection_sec_for(self, step: CalibrationStepConfig) -> Optional[float]:
        """Fix 11: required aligned collection time for this step, or None (legacy mode)."""
        if self.min_collection_sec_by_zone is None or step.step_type != "SPATIAL_ZONE":
            return None
        return self.min_collection_sec_by_zone.get(step.zone.value)

    def _update_session_blink(self, timestamp_ms: float, ear_value: float, usable: bool) -> None:
        """
        Fix 12: lightweight EAR blink detector for the CENTER step, using the provisional
        open-eye median collected so far. Records duration and amplitude (no RCR).
        """
        if not usable or self._sb_provisional_open is None:
            self._sb_start_ts_ms = None
            return
        m = self._sb_provisional_open
        if self._sb_start_ts_ms is None:
            if ear_value < SESSION_BLINK_CLOSE_RATIO * m:
                self._sb_start_ts_ms = timestamp_ms
                self._sb_min_ear = ear_value
            return
        self._sb_min_ear = min(self._sb_min_ear, ear_value)
        if ear_value >= SESSION_BLINK_REOPEN_RATIO * m:
            duration = timestamp_ms - self._sb_start_ts_ms
            if SESSION_BLINK_MIN_MS <= duration <= SESSION_BLINK_MAX_MS:
                self._session_blinks.append(
                    SessionBlink(
                        start_ts_ms=self._sb_start_ts_ms,
                        duration_ms=float(duration),
                        amplitude=float(max(0.0, m - self._sb_min_ear)),
                    )
                )
            self._sb_start_ts_ms = None

    def ingest_frame(
        self,
        timestamp_ms: float,
        face_detected: bool,
        geometric_reliability: float,
        ear_value: float,
        pitch_deg: float,
        yaw_deg: float,
        is_eye_currently_closed: Optional[bool] = None,
        completed_blink: Optional[BlinkEventLike] = None,
        left_ear: Optional[float] = None,
        right_ear: Optional[float] = None,
        blendshape_blink_mean: Optional[float] = None,
        landmark_confidence: Optional[float] = None,
        rot_mat: Optional[np.ndarray] = None,
        ear_geometric_valid: Optional[bool] = None,
    ) -> Optional[DriverBehaviourProfile]:
        """
        Feed one frame of measurements into the active calibration step.
        Progress ONLY fills when the head is actively oriented into the target zone and head is steady!
        Returns the finalized `DriverBehaviourProfile` when all steps complete.
        """
        if not self.is_running:
            return None

        # Inter-Zone Grace Period: Hold sampling for 2.0 seconds between zones to allow comfortable repositioning
        if self._in_inter_zone_grace(timestamp_ms):
            return None

        if self._step_start_ts_ms is None:
            self._step_start_ts_ms = timestamp_ms

        step = self.current_step
        z_key = step.zone.value
        self._total_frames_by_zone[z_key] = self._total_frames_by_zone.get(z_key, 0) + 1

        # Rapid head motion check (> 80 deg/s) to reject jerky frames
        is_moving_excessively, dt_s = self._track_head_motion(timestamp_ms, pitch_deg, yaw_deg)

        # --- Special handling for the 2-Minute Natural Blink & Cadence Phase ---
        if step.step_type == "BLINK_CADENCE":
            return self._ingest_blink_cadence_frame(
                step=step,
                z_key=z_key,
                timestamp_ms=timestamp_ms,
                dt_s=dt_s,
                is_moving_excessively=is_moving_excessively,
                face_detected=face_detected,
                geometric_reliability=geometric_reliability,
                ear_value=ear_value,
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                is_eye_currently_closed=is_eye_currently_closed,
                completed_blink=completed_blink,
            )

        # --- Standard Spatial Zone Alignment & Sampling ---
        is_aligned, feedback = self.is_pose_aligned_with_target(step.zone, pitch_deg, yaw_deg)
        self._is_aligned = is_aligned
        self._feedback_msg = "Hold head steady in target zone" if is_moving_excessively else feedback

        min_geom_rel, min_ear_val, zone_target = self._zone_sampling_gates(step)
        self._collect_spatial_zone_sample(
            step=step,
            z_key=z_key,
            timestamp_ms=timestamp_ms,
            dt_s=dt_s,
            is_aligned=is_aligned,
            is_moving_excessively=is_moving_excessively,
            min_geom_rel=min_geom_rel,
            min_ear_val=min_ear_val,
            face_detected=face_detected,
            geometric_reliability=geometric_reliability,
            ear_value=ear_value,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            is_eye_currently_closed=is_eye_currently_closed,
            left_ear=left_ear,
            right_ear=right_ear,
            blendshape_blink_mean=blendshape_blink_mean,
            landmark_confidence=landmark_confidence,
            rot_mat=rot_mat,
            ear_geometric_valid=ear_geometric_valid,
        )

        if completed_blink is not None and not is_moving_excessively:
            self._collected_blinks.append(completed_blink)
            self._last_blink_duration_ms = completed_blink.duration_ms

        should_advance, min_required = self._spatial_step_should_advance(
            step=step,
            z_key=z_key,
            timestamp_ms=timestamp_ms,
            is_aligned=is_aligned,
            zone_target=zone_target,
        )
        if should_advance:
            return self._advance_spatial_step(z_key=z_key, timestamp_ms=timestamp_ms, min_required=min_required)
        return None

    # -- ingest_frame() steps (D1: split out of one ~300-line method; logic unchanged) --

    def _in_inter_zone_grace(self, timestamp_ms: float) -> bool:
        """True while sampling is held between zones so the driver can reposition."""
        if self._grace_until_ts_ms is not None:
            if timestamp_ms < self._grace_until_ts_ms:
                remaining_sec = max(0.1, (self._grace_until_ts_ms - timestamp_ms) / 1000.0)
                self._is_aligned = False
                self._feedback_msg = f"Get ready to glance at {self._grace_zone_name} ({remaining_sec:.1f}s)..."
                self._step_start_ts_ms = timestamp_ms
                return True
            else:
                self._grace_until_ts_ms = None
                self._grace_zone_name = None
                self._step_start_ts_ms = timestamp_ms
        return False

    def _track_head_motion(self, timestamp_ms: float, pitch_deg: float, yaw_deg: float) -> Tuple[bool, float]:
        """Return (moving faster than 80 deg/s, seconds since the previous pose sample)."""
        is_moving_excessively = False
        dt_s = 0.04
        if self._last_pose_ts is not None and self._last_pitch is not None and self._last_yaw is not None:
            dt_s = max(1e-3, (timestamp_ms - self._last_pose_ts) / 1000.0)
            if dt_s < 0.5:
                ang_vel = float(np.hypot(pitch_deg - self._last_pitch, yaw_deg - self._last_yaw) / dt_s)
                if ang_vel > 80.0:
                    is_moving_excessively = True
        self._last_pose_ts = timestamp_ms
        self._last_pitch = pitch_deg
        self._last_yaw = yaw_deg
        return is_moving_excessively, dt_s

    def _ingest_blink_cadence_frame(
        self,
        *,
        step: CalibrationStepConfig,
        z_key: str,
        timestamp_ms: float,
        dt_s: float,
        is_moving_excessively: bool,
        face_detected: bool,
        geometric_reliability: float,
        ear_value: float,
        pitch_deg: float,
        yaw_deg: float,
        is_eye_currently_closed: Optional[bool],
        completed_blink: Optional[BlinkEventLike],
    ) -> Optional[DriverBehaviourProfile]:
        """One frame of the natural blink-cadence phase; returns the profile if it was the last step."""
        ref_yaw = self._learned_neutral_yaw
        ref_pitch = self._learned_neutral_pitch
        rel_yaw = yaw_deg - ref_yaw
        rel_pitch = pitch_deg - ref_pitch
        # Relaxed natural posture bounds during 2-minute blink stream
        is_relaxed_forward = face_detected and abs(rel_yaw) <= 20.0 and abs(rel_pitch) <= 16.0
        self._is_aligned = is_relaxed_forward

        if not face_detected:
            self._feedback_msg = "Keep face visible in camera frame"
        elif not is_relaxed_forward:
            self._feedback_msg = "Look naturally toward the road ahead"
        else:
            step_dt_s = min(dt_s, 0.25)
            self._blink_phase_elapsed_sec += step_dt_s
            self._blink_phase_valid_ms += step_dt_s * 1000.0
            if is_eye_currently_closed:
                self._blink_phase_closed_ms += step_dt_s * 1000.0
            self._valid_frames_by_zone[z_key] = self._valid_frames_by_zone.get(z_key, 0) + 1
            self._reliabilities.append(geometric_reliability)
            if not is_eye_currently_closed and ear_value > 0.12:
                self._ear_samples_by_zone.setdefault(z_key, []).append(ear_value)
            rem_sec = max(0, int(round(step.duration_sec - self._blink_phase_elapsed_sec)))
            self._feedback_msg = f"Natural Blink Stream ({len(self._collected_blinks)} blinks · {rem_sec}s left)"

        if completed_blink is not None and not is_moving_excessively and abs(rel_yaw) <= 18.0:
            self._collected_blinks.append(completed_blink)
            self._last_blink_duration_ms = completed_blink.duration_ms

        wall_elapsed_sec = (
            (timestamp_ms - self._step_start_ts_ms) / 1000.0 if self._step_start_ts_ms is not None else 0.0
        )
        if self._blink_phase_elapsed_sec >= step.duration_sec or wall_elapsed_sec >= (step.duration_sec * 1.15):
            self._step_idx += 1
            self._step_start_ts_ms = timestamp_ms
            self._is_aligned = False
            if self._step_idx >= len(self.steps):
                return self._finalize()
        return None

    def _zone_sampling_gates(self, step: CalibrationStepConfig) -> Tuple[float, float, int]:
        """Return (min geometric reliability, min open-eye EAR, sample target) for a spatial zone."""
        # ONLY accumulate valid open-eye samples when head is oriented toward target!
        # For lateral mirror zones and dashboard, perspective yaw foreshortens one eye
        # and reduces geometric landmark reliability naturally.
        if step.zone in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR):
            min_geom_rel = 0.28
            min_ear_val = 0.11
            zone_target = min(40, self.target_samples_per_zone)
        elif step.zone == PoseZone.DASHBOARD:
            min_geom_rel = 0.28
            min_ear_val = 0.10
            zone_target = min(40, self.target_samples_per_zone)
        else:
            min_geom_rel = 0.38
            min_ear_val = 0.12
            zone_target = self.target_samples_per_zone
        return min_geom_rel, min_ear_val, zone_target

    def _collect_spatial_zone_sample(
        self,
        *,
        step: CalibrationStepConfig,
        z_key: str,
        timestamp_ms: float,
        dt_s: float,
        is_aligned: bool,
        is_moving_excessively: bool,
        min_geom_rel: float,
        min_ear_val: float,
        face_detected: bool,
        geometric_reliability: float,
        ear_value: float,
        pitch_deg: float,
        yaw_deg: float,
        is_eye_currently_closed: Optional[bool],
        left_ear: Optional[float],
        right_ear: Optional[float],
        blendshape_blink_mean: Optional[float],
        landmark_confidence: Optional[float],
        rot_mat: Optional[np.ndarray],
        ear_geometric_valid: Optional[bool],
    ) -> None:
        """Gate one spatial-zone frame and, if it passes, record its pose, EAR and rotation samples."""
        if (
            face_detected
            and geometric_reliability >= min_geom_rel
            and (landmark_confidence is None or landmark_confidence >= 0.35)
            and is_aligned
            and not is_moving_excessively
        ):
            # Stage 2.1 rotation candidate collection for CENTER zone:
            # Independent of EAR acceptance, but verified-closed observations (is_eye_currently_closed is True)
            # must be excluded. A None eye state remains acceptable if head-pose quality gates pass.
            if step.zone == PoseZone.CENTER and rot_mat is not None and is_eye_currently_closed is not True:
                if self._center_step_start_ts_ms is None:
                    self._center_step_start_ts_ms = timestamp_ms
                mat = np.asarray(rot_mat, dtype=np.float64)
                if is_valid_rotation_matrix(mat):
                    self._candidate_rot_mats.append(mat)
                    self._candidate_rot_timestamps_ms.append(timestamp_ms)

            self._valid_frames_by_zone[z_key] += 1
            self._reliabilities.append(geometric_reliability)
            frame_dt_s = min(dt_s, 0.25)
            self._collection_sec_by_zone[z_key] = self._collection_sec_by_zone.get(z_key, 0.0) + frame_dt_s

            if step.zone == PoseZone.CENTER and ear_geometric_valid is not False and ear_value > 0.0:
                self._center_frame_ears.append((frame_dt_s, float(ear_value)))
                self._update_session_blink(timestamp_ms, float(ear_value), usable=True)

            # Scalar compatibility tracking associated with valid pose observations
            if is_eye_currently_closed is not True:
                self._pitch_samples_by_zone[z_key].append(pitch_deg)
                self._yaw_samples_by_zone[z_key].append(yaw_deg)

            # EAR Baseline Accumulation:
            # - For active-profile recalibration: ONLY is_eye_currently_closed is False may contribute.
            #   True and None must be rejected.
            # - Initial bootstrap calibration may use separately agreed guided-protocol rules (not verified closed).
            # - In lateral zones, avoid letting frontal blink classifier falsely classify foreshortened eyes as closed.
            is_recalibration = self.existing_profile is not None
            if step.zone == PoseZone.CENTER:
                eye_open_for_baseline = (
                    (is_eye_currently_closed is False) if is_recalibration else (is_eye_currently_closed is not True)
                )
            else:
                eye_open_for_baseline = ear_value >= min_ear_val

            # Tri-state geometric validity for open EAR accumulation:
            # - False: strictly rejected (never treated as open)
            # - True: explicitly verified
            # - None: backward compatible fallback
            is_geometric_ok = True if ear_geometric_valid is None else ear_geometric_valid

            if eye_open_for_baseline and is_geometric_ok and ear_value > min_ear_val:
                self._ear_samples_by_zone[z_key].append(ear_value)
                self._ear_left_by_zone[z_key].append(left_ear if left_ear is not None else ear_value)
                self._ear_right_by_zone[z_key].append(right_ear if right_ear is not None else ear_value)
                self._blendshape_by_zone[z_key].append(
                    blendshape_blink_mean if blendshape_blink_mean is not None else 0.05
                )
                self._confidence_by_zone[z_key].append(
                    landmark_confidence if landmark_confidence is not None else geometric_reliability
                )

            if step.zone == PoseZone.CENTER:
                center_samples = self._ear_samples_by_zone[z_key]
                if len(center_samples) >= SESSION_BLINK_MIN_OPEN_SAMPLES:
                    self._sb_provisional_open = float(np.median(center_samples[-300:]))
        elif step.zone == PoseZone.CENTER:
            # Frame failed the quality gate: an in-flight session blink cannot be timed reliably.
            self._update_session_blink(timestamp_ms, 0.0, usable=False)

    def _spatial_step_should_advance(
        self,
        *,
        step: CalibrationStepConfig,
        z_key: str,
        timestamp_ms: float,
        is_aligned: bool,
        zone_target: int,
    ) -> Tuple[bool, int]:
        """Return (step is finished, minimum valid samples for the zone), recording quality warnings."""
        # Minimum required valid observations per zone
        min_required = 18 if step.zone == PoseZone.CENTER else 16
        if self.step_duration_sec is not None and self.step_duration_sec <= 1.0:
            min_required = max(3, int(self.step_duration_sec * 20))

        current_samples = len(self._ear_samples_by_zone.get(z_key, []))
        need_sec = self._min_collection_sec_for(step)
        if need_sec is not None:
            # Fix 11: time-based completion - enough steady, aligned collection time.
            collected_sec = self._collection_sec_by_zone.get(z_key, 0.0)
            should_advance = collected_sec >= need_sec and current_samples >= min_required
            step_budget_sec = max(step.duration_sec, need_sec * 1.5 + 4.0)
        else:
            collected_sec = 0.0
            should_advance = current_samples >= zone_target
            # Timeout safety guard: elapsed-time budget based on step.duration_sec and timestamp_ms
            step_budget_sec = step.duration_sec
        elapsed_sec = (timestamp_ms - self._step_start_ts_ms) / 1000.0 if self._step_start_ts_ms is not None else 0.0
        time_expired = elapsed_sec >= step_budget_sec
        if time_expired and not should_advance:
            if current_samples >= min_required:
                should_advance = True
                if need_sec is not None and collected_sec < need_sec:
                    self.quality_warnings.append(
                        f"SHORT_COLLECTION: Only {collected_sec:.1f}s of steady data in zone "
                        f"'{step.zone.value}' (target {need_sec:.0f}s). Baseline may be less precise."
                    )
            elif is_aligned and current_samples >= (min_required // 2) and elapsed_sec < (step_budget_sec + 3.0):
                # Active alignment grace extension: allow up to 3 extra seconds if driver is actively collecting samples
                pass
            else:
                self.quality_warnings.append(
                    f"POOR_VISIBILITY: Insufficient valid observations ({current_samples}/{min_required}) in "
                    f"zone '{step.zone.value}'. Zone baseline will use default/fallback thresholds."
                )
                should_advance = True
        return should_advance, min_required

    def _advance_spatial_step(
        self, *, z_key: str, timestamp_ms: float, min_required: int
    ) -> Optional[DriverBehaviourProfile]:
        """
        Close the current spatial step. After CENTER, lock the neutral posture (failing fast on an
        unstable head pose). Returns the profile if this was the last step, otherwise None.
        """
        # If Step 1 (CENTER) finishes, lock in driver's neutral posture and fail-fast
        # on SO(3) head-pose instability before advancing to Steps 2-4!
        if self._step_idx == 0:
            if self._candidate_rot_mats and len(self.steps) > 1:
                min_rot_inliers = (
                    max(3, int(self.step_duration_sec * 20))
                    if (self.step_duration_sec is not None and self.step_duration_sec <= 1.0)
                    else 18
                )
                try:
                    rot_candidates = self._get_settled_rotation_candidates(min_rot_inliers)
                    rot_check = aggregate_neutral_rotation_matrix(
                        rot_candidates,
                        max_inlier_rms_deg=self.max_neutral_inlier_rms_deg,
                        min_absolute_inliers=min_rot_inliers,
                    )
                except Exception as e:
                    self.is_running = False
                    self.is_completed = True
                    self.rejection_reason = f"REJECTED_HEAD_POSE_INSTABILITY: {e}"
                    return None
                if not rot_check.is_accepted or rot_check.neutral_rot_mat is None:
                    self.is_running = False
                    self.is_completed = True
                    self.quality_warnings.append(
                        f"ROTATION_REJECTED: Neutral head pose rotation aggregation rejected: {rot_check.rejection_reason}"
                    )
                    self.rejection_reason = (
                        f"REJECTED_HEAD_POSE_INSTABILITY: Center head pose was unstable "
                        f"({rot_check.rejection_reason}; inliers={rot_check.inlier_count}/{rot_check.total_candidates}, "
                        f"rms={rot_check.inlier_rms_deg:.2f} deg). Please hold head steady looking straight ahead."
                    )
                    return None

            p_list = self._pitch_samples_by_zone.get(z_key, [])
            y_list = self._yaw_samples_by_zone.get(z_key, [])
            if len(y_list) >= min_required:
                self._learned_neutral_pitch = float(np.median(p_list))
                self._learned_neutral_yaw = float(np.median(y_list))
            elif p_list and y_list:
                self._learned_neutral_pitch = float(np.median(p_list))
                self._learned_neutral_yaw = float(np.median(y_list))
            else:
                self._learned_neutral_pitch = 0.0
                self._learned_neutral_yaw = 0.0

        self._step_idx += 1
        self._step_start_ts_ms = timestamp_ms
        self._is_aligned = False
        if self._step_idx >= len(self.steps):
            return self._finalize()
        else:
            next_step = self.steps[self._step_idx]
            next_zone_name = (
                "Dashboard"
                if next_step.zone == PoseZone.DASHBOARD
                else (
                    "2-Min Blink Stream"
                    if next_step.step_type == "BLINK_CADENCE"
                    else next_step.zone.value.replace("_", " ").title()
                )
            )
            self._grace_until_ts_ms = timestamp_ms + (self._inter_zone_grace_sec * 1000.0)
            self._grace_zone_name = next_zone_name

        return None

    def _get_settled_rotation_candidates(self, min_rot_inliers: int) -> List[np.ndarray]:
        """
        Trim the initial 0.75 s settle window after CENTER starts (hand/head motion
        right after pressing 'c') whenever enough steady post-settle candidates remain.
        """
        if self._center_step_start_ts_ms is not None and len(self._candidate_rot_timestamps_ms) == len(
            self._candidate_rot_mats
        ):
            cutoff_ms = self._center_step_start_ts_ms + 750.0
            trimmed = [
                m for ts, m in zip(self._candidate_rot_timestamps_ms, self._candidate_rot_mats) if ts >= cutoff_ms
            ]
            if len(trimmed) >= min_rot_inliers:
                return trimmed
        return self._candidate_rot_mats

    def skip_current_step(self, timestamp_ms: Optional[float] = None) -> Optional[DriverBehaviourProfile]:
        """Manually skip current zone (advances to next or finalizes with synthetic fill)."""
        if not self.is_running:
            return None
        self._step_idx += 1
        self._step_start_ts_ms = timestamp_ms
        self._is_aligned = False
        self._grace_until_ts_ms = None
        self._grace_zone_name = None
        if self._step_idx >= len(self.steps):
            return self._finalize()
        return None

    def get_live_blink_telemetry(self) -> Dict[str, Optional[float | int | str]]:
        """Return real-time temporal blink cadence metrics during calibration."""
        step = self.current_step if self.steps else None
        phase_type = step.step_type if step else "SPATIAL_ZONE"
        target_dur = step.duration_sec if step else 5.0
        elapsed = self._blink_phase_elapsed_sec if phase_type == "BLINK_CADENCE" else 0.0
        n_blinks = len(self._collected_blinks)
        active_min = max(0.15, elapsed / 60.0) if elapsed > 0 else 0.25
        live_rate = float(np.clip(n_blinks / active_min, 0.0, 60.0)) if n_blinks > 0 else 0.0
        med_dur = float(np.median([b.duration_ms for b in self._collected_blinks])) if n_blinks > 0 else None
        med_rcr = float(np.median([b.rcr for b in self._collected_blinks])) if n_blinks > 0 else None
        return {
            "phase_type": phase_type,
            "elapsed_sec": round(elapsed, 1),
            "target_duration_sec": round(target_dur, 1),
            "collected_blinks_count": n_blinks,
            "live_blink_rate_per_min": round(live_rate, 1),
            "last_blink_duration_ms": round(self._last_blink_duration_ms, 1)
            if self._last_blink_duration_ms is not None
            else None,
            "live_median_blink_duration_ms": round(med_dur, 1) if med_dur is not None else None,
            "live_median_blink_rcr": round(med_rcr, 2) if med_rcr is not None else None,
        }

    def _compute_temporal_blink_baselines(self) -> Tuple[float, float, float, float, float, float, float, float]:
        """
        Compute (dur_med, dur_mad, rcr_med, rcr_mad, freq_med, freq_mad, amp_med, base_perclos_pct)
        from collected blink events and active observation window.
        """
        if len(self._collected_blinks) >= 2:
            durs = [float(np.clip(b.duration_ms, 70.0, 520.0)) for b in self._collected_blinks]
            rcrs = [float(np.clip(b.rcr, 0.25, 3.20)) for b in self._collected_blinks]
            amps = [float(np.clip(b.amplitude, 0.04, 0.38)) for b in self._collected_blinks]
            dur_med, dur_mad = compute_median_and_scaled_mad(durs, min_floor=35.0)
            rcr_med, rcr_mad = compute_median_and_scaled_mad(rcrs, min_floor=0.14)
            amp_med = float(np.median(amps))

            # Derive blink rate from both total window count and inter-blink intervals (IBIs)
            observed_sec = (
                self._blink_phase_elapsed_sec
                if self._blink_phase_elapsed_sec >= 10.0
                else max(15.0, sum(s.duration_sec for s in self.steps))
            )
            overall_rate = len(self._collected_blinks) / max(0.20, observed_sec / 60.0)

            ibi_rates: List[float] = []
            for idx in range(1, len(self._collected_blinks)):
                ibi_ms = self._collected_blinks[idx].start_ts_ms - self._collected_blinks[idx - 1].start_ts_ms
                if 1200.0 <= ibi_ms <= 25000.0:
                    ibi_rates.append(60000.0 / ibi_ms)

            if len(ibi_rates) >= 2:
                ibi_med, ibi_mad = compute_median_and_scaled_mad(ibi_rates, min_floor=3.5)
                freq_med = float(np.clip(0.65 * overall_rate + 0.35 * ibi_med, 5.0, 38.0))
                freq_mad = float(np.clip(ibi_mad, 3.5, 10.0))
            else:
                freq_med = float(np.clip(overall_rate, 6.0, 34.0))
                freq_mad = 4.5
        elif len(self._session_blinks) >= 2:
            # Fix 12: measured from raw EAR during the CENTER step (initial calibration).
            # Duration, rate and amplitude are measured; RCR needs a velocity profile the
            # session detector does not have, so it stays at the population default.
            durs = [float(np.clip(b.duration_ms, 70.0, 520.0)) for b in self._session_blinks]
            dur_med, dur_mad = compute_median_and_scaled_mad(durs, min_floor=35.0)
            rcr_med, rcr_mad = 0.95, 0.18
            # Upper-quartile amplitude: blink minima at 15-30 fps under-read full closure.
            amp_med = float(np.clip(np.percentile([b.amplitude for b in self._session_blinks], 75), 0.04, 0.38))
            observed_sec = max(10.0, self._collection_sec_by_zone.get(PoseZone.CENTER.value, 0.0))
            freq_med = float(np.clip(len(self._session_blinks) / (observed_sec / 60.0), 5.0, 38.0))
            freq_mad = 4.5
        elif len(self._collected_blinks) == 1:
            b0 = self._collected_blinks[0]
            dur_med = float(np.clip(0.6 * b0.duration_ms + 0.4 * 235.0, 160.0, 310.0))
            dur_mad = 40.0
            rcr_med = float(np.clip(0.6 * b0.rcr + 0.4 * 0.95, 0.55, 1.80))
            rcr_mad = 0.18
            amp_med = float(np.clip(b0.amplitude, 0.08, 0.28))
            freq_med, freq_mad = 16.0, 4.5
        else:
            dur_med, dur_mad = 235.0, 40.0
            rcr_med, rcr_mad = 0.95, 0.18
            amp_med = 0.14
            freq_med, freq_mad = 16.0, 4.5

        measured_p80 = self._measured_center_p80_perclos(amp_med)
        if self._blink_phase_valid_ms >= 5000.0:
            raw_perclos = (self._blink_phase_closed_ms / self._blink_phase_valid_ms) * 100.0
            base_perclos_pct = float(np.clip(raw_perclos, 1.0, 9.5))
        elif measured_p80 is not None:
            # Fix 12: measured P80 PERCLOS over the steady CENTER step.
            base_perclos_pct = measured_p80
        else:
            # Estimate resting closed-eye percentage from personal blink rate * personal blink duration
            est_closed_ms_per_min = freq_med * dur_med
            base_perclos_pct = float(np.clip((est_closed_ms_per_min / 60000.0) * 100.0, 1.5, 8.5))

        return dur_med, dur_mad, rcr_med, rcr_mad, freq_med, freq_mad, amp_med, base_perclos_pct

    @property
    def blinks_sampled(self) -> int:
        """Blinks that informed the blink baseline (0 = population defaults were used)."""
        if len(self._collected_blinks) >= 1:
            return len(self._collected_blinks)
        return len(self._session_blinks) if len(self._session_blinks) >= 2 else 0

    def _measured_center_p80_perclos(self, amplitude: float) -> Optional[float]:
        """
        Fix 12: percentage of steady CENTER time with EAR below the P80 line, measured
        directly during calibration. None if there is too little data (< 10 s).
        """
        total_s = sum(dt for dt, _ in self._center_frame_ears)
        if total_s < 10.0:
            return None
        center_open = self._ear_samples_by_zone.get(PoseZone.CENTER.value, [])
        if len(center_open) < 5:
            return None
        keep = filter_open_eye_samples(center_open)
        open_med = float(np.median([center_open[i] for i in keep]))
        fraction = estimate_closed_fraction(amplitude, self.blinks_sampled, open_med)
        p80 = compute_perclos_p80_threshold(open_med, closure_threshold=open_med, closed_fraction=fraction)
        closed_s = sum(dt for dt, e in self._center_frame_ears if e < p80)
        return float(np.clip(100.0 * closed_s / total_s, 0.0, 15.0))

    def _finalize(self) -> Optional[DriverBehaviourProfile]:
        """Validate calibration quality, calculate robust baselines, and return DriverBehaviourProfile."""
        self.is_running = False
        center_key = PoseZone.CENTER.value

        dur_med, dur_mad, rcr_med, rcr_mad, freq_med, freq_mad, amp_med, base_perclos_pct = (
            self._compute_temporal_blink_baselines()
        )
        if self.blinks_sampled == 0 and not self.blink_only_mode and self.target_zone is None:
            # Fix 12: say so instead of presenting population defaults as personal values.
            self.quality_warnings.append(
                "BLINK_BASELINE_DEFAULTS: No blinks were measured; blink duration/rate/RCR use "
                "population defaults (profile.temporal_blinks_sampled = 0)."
            )

        # Blink-only recalibration merge into existing profile
        if self.blink_only_mode and self.existing_profile is not None:
            self.existing_profile.blink_duration_median_ms = dur_med
            self.existing_profile.blink_duration_mad_ms = dur_mad
            self.existing_profile.blink_rcr_median = rcr_med
            self.existing_profile.blink_rcr_mad = rcr_mad
            self.existing_profile.blink_freq_median_per_min = freq_med
            self.existing_profile.blink_freq_mad_per_min = freq_mad
            self.existing_profile.blink_amplitude_median = amp_med
            self.existing_profile.baseline_perclos_pct = base_perclos_pct
            self.existing_profile.temporal_blinks_sampled = self.blinks_sampled
            self.existing_profile.temporal_window_sec = round(
                max(self._blink_phase_elapsed_sec, self.blink_baseline_duration_sec), 1
            )
            self.is_completed = True
            return self.existing_profile

        # If full calibration (including CENTER), verify center quality
        if any(s.zone == PoseZone.CENTER and s.step_type == "SPATIAL_ZONE" for s in self.steps):
            if not self._center_quality_ok(center_key):
                return None

        # Natural Blink & Gaze Filter: Bilateral trimming
        # Discard bottom 10% (transient blinks) AND top 10% (wide-eyed staring bias)
        zone_baselines = self._measured_zone_baselines()

        # Single zone recalibration merge
        if self.target_zone is not None and self.existing_profile is not None:
            return self._merge_single_zone_recalibration(zone_baselines)

        center_zb, estimated_zones = self._backfill_unmeasured_zones(zone_baselines, center_key)

        mean_rel = float(np.mean(self._reliabilities)) if self._reliabilities else 0.75
        cal_mode = self._calibration_mode_label(zone_baselines, estimated_zones)

        # Stage 2.1 SO(3) Neutral Head Pose Rotation Matrix Aggregation
        rotation_ok, neutral_rot_mat = self._aggregate_neutral_rotation()
        if not rotation_ok:
            return None

        profile = DriverBehaviourProfile(
            driver_id=self.driver_id,
            calibration_mode=cal_mode,
            center_ear_median=center_zb.ear_median,
            center_ear_mad_scaled=center_zb.ear_mad_scaled,
            blink_duration_median_ms=dur_med,
            blink_duration_mad_ms=dur_mad,
            blink_rcr_median=rcr_med,
            blink_rcr_mad=rcr_mad,
            blink_freq_median_per_min=freq_med,
            blink_freq_mad_per_min=freq_mad,
            neutral_pitch_deg=center_zb.pitch_median_deg,
            neutral_yaw_deg=center_zb.yaw_median_deg,
            calibration_reliability=mean_rel,
            zone_baselines=zone_baselines,
            baseline_perclos_pct=base_perclos_pct,
            blink_amplitude_median=amp_med,
            temporal_blinks_sampled=self.blinks_sampled,
            temporal_window_sec=round(
                self._blink_phase_elapsed_sec
                if self.include_blink_baseline
                else sum(s.duration_sec for s in self.steps),
                1,
            ),
            version=1,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
            neutral_rot_mat=neutral_rot_mat,
            calibration_is_mirrored=self.is_mirrored,
        )
        self.is_completed = True
        return profile

    # -- _finalize() steps (D1: split out of one ~300-line method; logic unchanged) --

    def _center_quality_ok(self, center_key: str) -> bool:
        """False (with rejection_reason set) when CENTER was tracked too poorly to calibrate."""
        total_center = max(1, self._total_frames_by_zone.get(center_key, 0))
        valid_center = self._valid_frames_by_zone.get(center_key, 0)
        valid_ratio = valid_center / total_center

        center_ears = self._ear_samples_by_zone.get(center_key, [])
        min_samples = 3 if (self.step_duration_sec is not None and self.step_duration_sec < 2.0) else 10
        if valid_ratio < 0.60 or len(center_ears) < min_samples:
            self.rejection_reason = (
                f"REJECTED_POOR_VISIBILITY: Center tracking ratio was {valid_ratio:.0%} "
                f"({len(center_ears)} open-eye samples). Please ensure good lighting and camera framing."
            )
            return False
        return True

    def _measured_zone_baselines(self) -> Dict[str, ZoneBaseline]:
        """Robust per-zone baselines (median + scaled MAD) from the samples actually collected."""
        zone_baselines: Dict[str, ZoneBaseline] = {}
        for step in self.steps:
            if step.step_type != "SPATIAL_ZONE":
                continue
            zk = step.zone.value
            raw_ears = self._ear_samples_by_zone.get(zk, [])
            if len(raw_ears) >= 3:
                # Fix 11: drop partial-blink / noisy frames relative to the provisional median,
                # then keep the original bilateral 10 % trim for residual outliers.
                keep_idx = filter_open_eye_samples(raw_ears)
                ears = sorted(raw_ears[i] for i in keep_idx)
                low_idx = int(len(ears) * 0.10) if len(ears) >= 10 else 0
                high_idx = len(ears) - (int(len(ears) * 0.10) if len(ears) >= 10 else 0)
                trimmed_ears = ears[low_idx:high_idx] if high_idx > low_idx else ears
                ear_med, ear_mad = compute_median_and_scaled_mad(trimmed_ears, min_floor=0.015)

                all_left = self._ear_left_by_zone.get(zk, [])
                all_right = self._ear_right_by_zone.get(zk, [])
                left_ears = [all_left[i] for i in keep_idx if i < len(all_left)]
                right_ears = [all_right[i] for i in keep_idx if i < len(all_right)]
                ear_l_med = float(np.median(left_ears)) if left_ears else ear_med
                ear_r_med = float(np.median(right_ears)) if right_ears else ear_med

                blends = self._blendshape_by_zone.get(zk, [])
                blend_med = float(np.median(blends)) if blends else 0.05

                confs = self._confidence_by_zone.get(zk, [])
                conf_med = float(np.median(confs)) if confs else 0.85

                pitch_med, _ = compute_median_and_scaled_mad(self._pitch_samples_by_zone.get(zk, [0.0]), min_floor=1.5)
                yaw_med, _ = compute_median_and_scaled_mad(self._yaw_samples_by_zone.get(zk, [0.0]), min_floor=1.5)
                zone_baselines[zk] = ZoneBaseline(
                    zone=zk,
                    ear_median=ear_med,
                    ear_mad_scaled=ear_mad,
                    pitch_median_deg=pitch_med,
                    yaw_median_deg=yaw_med,
                    sample_count=len(trimmed_ears),
                    ear_left_median=ear_l_med,
                    ear_right_median=ear_r_med,
                    blendshape_open_median=blend_med,
                    confidence_median=conf_med,
                )
        return zone_baselines

    def _merge_single_zone_recalibration(
        self, zone_baselines: Dict[str, ZoneBaseline]
    ) -> Optional[DriverBehaviourProfile]:
        """Merge a single recalibrated zone into the existing profile (None, with a reason, on failure)."""
        tz_str = self.target_zone.value if isinstance(self.target_zone, PoseZone) else str(self.target_zone)
        if tz_str in zone_baselines:
            new_zb = zone_baselines[tz_str]
            self.existing_profile.zone_baselines[tz_str] = new_zb
            if tz_str == PoseZone.CENTER.value:
                self.existing_profile.center_ear_median = new_zb.ear_median
                self.existing_profile.center_ear_mad_scaled = new_zb.ear_mad_scaled
                self.existing_profile.active_center_ear_median = new_zb.ear_median
                self.existing_profile.neutral_pitch_deg = new_zb.pitch_median_deg
                self.existing_profile.neutral_yaw_deg = new_zb.yaw_median_deg
                if self._candidate_rot_mats:
                    min_rot_inliers = (
                        max(3, int(self.step_duration_sec * 20))
                        if (self.step_duration_sec is not None and self.step_duration_sec <= 1.0)
                        else 18
                    )
                    try:
                        rot_res = aggregate_neutral_rotation_matrix(
                            self._get_settled_rotation_candidates(min_rot_inliers),
                            max_inlier_rms_deg=self.max_neutral_inlier_rms_deg,
                            min_absolute_inliers=min_rot_inliers,
                        )
                        if rot_res.is_accepted and rot_res.neutral_rot_mat is not None:
                            self.existing_profile.neutral_rot_mat = rot_res.neutral_rot_mat
                            if self.is_mirrored is not None:
                                self.existing_profile.calibration_is_mirrored = self.is_mirrored
                        else:
                            self.quality_warnings.append(
                                f"ROTATION_REJECTED: Neutral head pose rotation aggregation rejected: {rot_res.rejection_reason}"
                            )
                            self.rejection_reason = (
                                f"REJECTED_HEAD_POSE_INSTABILITY: Neutral head pose rotation aggregation failed "
                                f"({rot_res.rejection_reason}; inliers={rot_res.inlier_count}/{rot_res.total_candidates}, "
                                f"rms={rot_res.inlier_rms_deg:.2f} deg)."
                            )
                            return None
                    except Exception as e:
                        self.quality_warnings.append(
                            f"ROTATION_ERROR: Neutral head pose rotation aggregation error: {e}"
                        )
                        self.rejection_reason = f"REJECTED_HEAD_POSE_INSTABILITY: {e}"
                        return None
            self.is_completed = True
            return self.existing_profile
        else:
            self.rejection_reason = f"REJECTED_CALIBRATION_FAILED: No valid baseline generated for zone '{tz_str}'."
            return None

    def _backfill_unmeasured_zones(
        self, zone_baselines: Dict[str, ZoneBaseline], center_key: str
    ) -> Tuple[ZoneBaseline, List[str]]:
        """
        Fill CENTER (if missing) and any unmeasured zone from the CENTER anchor, in place.
        Returns (CENTER baseline, names of the estimated zones).
        """
        if center_key not in zone_baselines:
            center_ears = self._ear_samples_by_zone.get(center_key, [])
            ear_med = float(np.median(center_ears)) if center_ears else 0.28
            ear_mad = (
                float(np.median(np.abs(np.array(center_ears) - ear_med))) * 1.4826 if len(center_ears) > 1 else 0.015
            )
            zone_baselines[center_key] = ZoneBaseline(
                zone=center_key,
                ear_median=ear_med,
                ear_mad_scaled=max(ear_mad, 0.015),
                pitch_median_deg=0.0,
                yaw_median_deg=0.0,
                sample_count=len(center_ears),
                ear_left_median=ear_med,
                ear_right_median=ear_med,
                blendshape_open_median=0.05,
                confidence_median=0.85,
            )

        center_zb = zone_baselines[center_key]

        # Backfill any missing zones relative to the primary CENTER anchor.
        # G6: back-filled zones keep sample_count=0 (ZoneBaseline.is_estimated) and are reported
        # below, so the profile is never presented as a fully measured 4-zone calibration.
        estimated_zones: List[str] = [
            z.value
            for z in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR, PoseZone.DASHBOARD)
            if z.value not in zone_baselines
        ]
        if PoseZone.LEFT_MIRROR.value not in zone_baselines:
            zone_baselines[PoseZone.LEFT_MIRROR.value] = ZoneBaseline(
                zone=PoseZone.LEFT_MIRROR.value,
                ear_median=round(center_zb.ear_median * 0.92, 4),
                ear_mad_scaled=max(center_zb.ear_mad_scaled, 0.015),
                pitch_median_deg=center_zb.pitch_median_deg,
                yaw_median_deg=center_zb.yaw_median_deg + 20.0,
                sample_count=0,
                ear_left_median=round(center_zb.ear_median * 0.95, 4),
                ear_right_median=round(center_zb.ear_median * 0.89, 4),
                blendshape_open_median=0.06,
                confidence_median=0.75,
            )
        if PoseZone.RIGHT_MIRROR.value not in zone_baselines:
            zone_baselines[PoseZone.RIGHT_MIRROR.value] = ZoneBaseline(
                zone=PoseZone.RIGHT_MIRROR.value,
                ear_median=round(center_zb.ear_median * 0.92, 4),
                ear_mad_scaled=max(center_zb.ear_mad_scaled, 0.015),
                pitch_median_deg=center_zb.pitch_median_deg,
                yaw_median_deg=center_zb.yaw_median_deg - 20.0,
                sample_count=0,
                ear_left_median=round(center_zb.ear_median * 0.89, 4),
                ear_right_median=round(center_zb.ear_median * 0.95, 4),
                blendshape_open_median=0.06,
                confidence_median=0.75,
            )
        if PoseZone.DASHBOARD.value not in zone_baselines:
            zone_baselines[PoseZone.DASHBOARD.value] = ZoneBaseline(
                zone=PoseZone.DASHBOARD.value,
                ear_median=round(center_zb.ear_median * 0.88, 4),
                ear_mad_scaled=max(center_zb.ear_mad_scaled, 0.015),
                pitch_median_deg=center_zb.pitch_median_deg - 10.0,
                yaw_median_deg=center_zb.yaw_median_deg,
                sample_count=0,
                ear_left_median=round(center_zb.ear_median * 0.88, 4),
                ear_right_median=round(center_zb.ear_median * 0.88, 4),
                blendshape_open_median=0.08,
                confidence_median=0.78,
            )
        return center_zb, estimated_zones

    def _calibration_mode_label(self, zone_baselines: Dict[str, ZoneBaseline], estimated_zones: List[str]) -> str:
        """Name the calibration mode after the zones actually measured (G6)."""
        cal_mode = (
            "FOUR_ZONE_PLUS_BLINK"
            if (self.four_zone_mode and self.include_blink_baseline)
            else ("FOUR_ZONE" if self.four_zone_mode else ("THREE_ZONE" if self.three_zone_mode else "CENTER_ONLY"))
        )
        if estimated_zones:
            # G6: name the mode after the zones actually measured, not the plan that was started.
            measured_count = sum(1 for zb in zone_baselines.values() if not zb.is_estimated)
            cal_mode = "THREE_ZONE" if measured_count >= 3 else "CENTER_ONLY"
            if self.include_blink_baseline:
                cal_mode += "_PLUS_BLINK"
            self.quality_warnings.append(
                "ESTIMATED_ZONES: "
                + ", ".join(estimated_zones)
                + " were not measured and were estimated from the CENTER baseline. "
                "Recalibrate these zones for personalised thresholds."
            )
        return cal_mode

    def _aggregate_neutral_rotation(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        SO(3) neutral head-pose aggregation over the settled CENTER candidates.
        Returns (ok, neutral rotation or None); ok is False, with a rejection reason, if unstable.
        """
        neutral_rot_mat: Optional[np.ndarray] = None
        if self._candidate_rot_mats:
            min_rot_inliers = (
                max(3, int(self.step_duration_sec * 20))
                if (self.step_duration_sec is not None and self.step_duration_sec <= 1.0)
                else 18
            )
            try:
                rot_res = aggregate_neutral_rotation_matrix(
                    self._get_settled_rotation_candidates(min_rot_inliers),
                    max_inlier_rms_deg=self.max_neutral_inlier_rms_deg,
                    min_absolute_inliers=min_rot_inliers,
                )
                if rot_res.is_accepted and rot_res.neutral_rot_mat is not None:
                    neutral_rot_mat = rot_res.neutral_rot_mat
                else:
                    self.quality_warnings.append(
                        f"ROTATION_REJECTED: Neutral head pose rotation aggregation rejected: {rot_res.rejection_reason}"
                    )
                    self.rejection_reason = (
                        f"REJECTED_HEAD_POSE_INSTABILITY: Neutral head pose rotation aggregation failed "
                        f"({rot_res.rejection_reason}; inliers={rot_res.inlier_count}/{rot_res.total_candidates}, "
                        f"rms={rot_res.inlier_rms_deg:.2f} deg). Please hold head steady looking straight ahead."
                    )
                    return False, None
            except Exception as e:
                self.quality_warnings.append(f"ROTATION_ERROR: Neutral head pose rotation aggregation error: {e}")
                self.rejection_reason = f"REJECTED_HEAD_POSE_INSTABILITY: {e}"
                return False, None
        return True, neutral_rot_mat
