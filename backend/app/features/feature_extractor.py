"""
DriveGuard — Unified Driver Feature Extractor with PDBP Personalization (Phase 7).

1. What it does:
   Fuses the individual feature modules (`ear`, `head_pose`, `mar`, `blink_detector`, `perclos`)
   into a single, coordinated, per-frame pipeline pass.
   In Phase 7 Task 2, integrates Personalized Driver Behaviour Profiles (PDBP):
   - Computes dynamic per-zone closure and bounded reopening thresholds using authoritative PDBP formulas.
   - Enforces mathematical feasibility (span >= 0.040, gap >= 0.025, margin >= 0.015).
   - Enforces blink-onset threshold latching across zone transitions and mid-blink profile swaps.
   - Disables ocular classification when uncalibrated, missing, or infeasible, while cleanly
     preserving raw geometric EAR measurements and non-ocular telemetry (head pose, MAR, yawns).

2. Why it exists:
   Provides a clean, unified interface between raw facial landmark localization (Phase 4)
   and the multi-indicator decision engine (Phase 6). Ensures all physiological
   features share consistent timestamps and synchronized temporal history.

3. Failure behavior:
   - Gracefully handles face loss by marking features invalid or uncertain without
     triggering false closure alerts or crashing.
   - When no usable profile exists, deactivates ocular channels without falsely fabricating
     face loss.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from backend.app.ai.pdbp_calibration import (
        DriverBehaviourProfile,
        ImmutableProfileSnapshot,
    )

from backend.app.features.blink_detector import (
    BlinkKinematicsDetector,
    BlinkSnapshot,
    BlinkState,
)
from backend.app.features.ear import (
    EyeAspectRatioResult,
    extract_eye_aspect_ratio,
)
from backend.app.features.head_pose import (
    DEFAULT_DASHBOARD_PITCH_DEG,
    HeadPoseResult,
    PoseZone,
    estimate_head_pose,
    is_valid_rotation_matrix,
    personal_dashboard_pitch_boundary,
)
from backend.app.features.mar import (
    MouthAspectRatioResult,
    YawnDetector,
)
from backend.app.features.perclos import (
    PerclosCalculator,
    PerclosResult,
)
from backend.app.features.profile_validation import (
    ActivationStatus,
    RuntimeSnapshot,
    compute_original_closure_threshold,
    compute_perclos_p80_threshold,
    estimate_closed_fraction,
    evaluate_profile_feasibility,
    validate_profile_structure,
)
from backend.app.features.profile_validation import (
    compute_zone_thresholds as compute_zone_thresholds,
)
from backend.app.vision.face_landmarker import (
    FaceLandmarkResult,
    FaceLandmarkStatus,
)

logger = logging.getLogger("driveguard.features.extractor")


@dataclass(frozen=True)
class DriverFeatures:
    """
    Unified immutable record of all physiological driver measurements for one frame.
    """

    timestamp_ms: float
    has_face: bool
    face_status: FaceLandmarkStatus
    ear: EyeAspectRatioResult
    head_pose: HeadPoseResult
    mar: MouthAspectRatioResult
    blink: BlinkSnapshot
    perclos: PerclosResult

    @property
    def summary_text(self) -> str:
        """Brief human-readable diagnostic tag for HUD overlay."""
        if not self.has_face:
            return f"FACE: {self.face_status.value}"
        return (
            f"EAR: {self.ear.weighted_ear:.2f} | "
            f"PERCLOS: {self.perclos.perclos_pct:.1f}% | "
            f"Blinks: {self.blink.total_blink_count} | "
            f"Pose: {self.head_pose.zone.value} | "
            f"MAR: {self.mar.mar:.2f}"
        )


class DriverFeatureExtractor:
    """
    Coordinated multi-feature pipeline transforming 478 3D landmarks into DriverFeatures.
    Enhanced in Phase 7 to support Personalized Driver Behaviour Profiles (PDBP).
    """

    def __init__(
        self,
        ear_closure_threshold: float = 0.20,
        perclos_window_sec: float = 60.0,
        min_yawn_duration_ms: float = 1500.0,
        neutral_pitch_deg: float = 0.0,
        neutral_yaw_deg: float = 0.0,
        neutral_rot_mat: Optional[np.ndarray] = None,
        is_mirrored: bool = False,
        open_ear_baseline: Optional[float] = None,
        profile: Optional[DriverBehaviourProfile] = None,
    ) -> None:
        """
        Initialize the feature extraction pipeline.
        """
        self.ear_closure_threshold = ear_closure_threshold
        self.neutral_pitch_deg = neutral_pitch_deg
        self.neutral_yaw_deg = neutral_yaw_deg
        if neutral_rot_mat is not None:
            if (
                not isinstance(neutral_rot_mat, np.ndarray)
                or neutral_rot_mat.dtype == bool
                or not np.issubdtype(neutral_rot_mat.dtype, np.number)
                or not is_valid_rotation_matrix(neutral_rot_mat)
            ):
                raise ValueError("neutral_rot_mat must be a valid 3x3 SO(3) rotation matrix")
            self.neutral_rot_mat: Optional[np.ndarray] = neutral_rot_mat.astype(np.float64)
        else:
            self.neutral_rot_mat = None
        self.neutral_is_mirrored: Optional[bool] = None
        self.is_mirrored = is_mirrored
        # Fix 10: cache of raw P80 EAR thresholds keyed by (profile fingerprint, zone)
        self._p80_cache: Dict[Tuple[str, PoseZone], float] = {}
        self._dashboard_boundary_cache: Tuple[str, float] = ("", DEFAULT_DASHBOARD_PITCH_DEG)
        self.current_perclos_threshold: Optional[float] = None

        # Only seeds the initial (pre-profile) blink thresholds below; calibrated
        # per-zone thresholds come from the DriverBehaviourProfile.
        self.open_ear_baseline = open_ear_baseline

        # Phase 7 PDBP Integration state
        self._profile: Optional[DriverBehaviourProfile] = None
        self._active_snapshot: Optional[ImmutableProfileSnapshot] = None
        self._is_profile_feasible: bool = False
        self._zone_thresholds: Dict[PoseZone, Tuple[float, float]] = {}
        self._latched_thresholds: Optional[Tuple[float, float]] = None
        self._pending_thresholds: Optional[Tuple[float, float]] = None
        self._current_active_thresholds: Optional[Tuple[float, float]] = None

        # Profile swap during blink protection
        self._pending_profile_switch: bool = False
        self._pending_profile_disable: bool = False
        self._next_profile: Optional[DriverBehaviourProfile] = None
        self._next_snapshot: Optional[ImmutableProfileSnapshot] = None
        self._next_zone_thresholds: Dict[PoseZone, Tuple[float, float]] = {}
        self._last_activation_status: ActivationStatus = ActivationStatus.NONE
        self._activation_uncertain: bool = False
        self._pending_rollback_cb: Optional[Callable[[], Any]] = None
        self._pending_rollback_fingerprint: Optional[str] = None
        self._pending_rollback_executed: bool = False
        self._persistence_rollback_failed: bool = False
        self._rollback_error: Optional[str] = None

        initial_closure = ear_closure_threshold
        initial_reopen = max(ear_closure_threshold + 0.03, ear_closure_threshold * 1.15)
        if open_ear_baseline is not None and open_ear_baseline > 0.10:
            initial_closure = min(0.26, max(0.16, open_ear_baseline * 0.70))
            initial_reopen = min(0.30, max(0.20, open_ear_baseline * 0.82))

        self._yawn_detector = YawnDetector(min_yawn_duration_ms=min_yawn_duration_ms)
        self._blink_detector = BlinkKinematicsDetector(
            closure_threshold=initial_closure,
            reopen_threshold=initial_reopen,
        )
        self._perclos_calculator = PerclosCalculator(window_sec=perclos_window_sec)
        self._last_zone: Optional[PoseZone] = None

        if profile is not None:
            self.set_profile(profile)

    @property
    def profile(self) -> Optional[DriverBehaviourProfile]:
        """Currently active DriverBehaviourProfile, or None if uncalibrated."""
        return self._profile

    @property
    def is_profile_feasible(self) -> bool:
        """True only when a valid profile with a feasible CENTER baseline is active."""
        return self._is_profile_feasible

    @property
    def center_open_eye_reference(self) -> Optional[Tuple[float, float]]:
        """
        CENTER (closure limit, calibrated open-eye EAR) of the active profile, else None.

        The limit is the original closure line, before CLOSURE_LINE_SCALE: whether a calibration
        still fits the driver does not depend on where the alert line is set.
        """
        profile = self._active_snapshot or self._profile
        if not self._is_profile_feasible or profile is None:
            return None
        for zone, baseline in profile.zone_baselines.items():
            if (zone.value if isinstance(zone, PoseZone) else str(zone)) == PoseZone.CENTER.value:
                limit = compute_original_closure_threshold(baseline.ear_median, baseline.ear_mad_scaled)
                return limit, float(profile.center_ear_median)
        return None

    @property
    def is_ocular_active(self) -> bool:
        """True if ocular classification is currently operational and active."""
        return self._is_profile_feasible

    def disable_profile(self) -> None:
        """Deactivate ocular classification with blink-latch protection."""
        self.set_profile(None)

    @property
    def has_calibrated_profile(self) -> bool:
        """True if any profile object is loaded, regardless of feasibility."""
        return self._profile is not None

    @property
    def active_thresholds(self) -> Optional[Tuple[float, float]]:
        """Current active (closure, reopen) thresholds applied to EAR and blink detector."""
        return self._current_active_thresholds

    @property
    def active_closure_threshold(self) -> float:
        """Currently active closure threshold (or 0.0 if ocular is inactive)."""
        if not self._is_profile_feasible or self._current_active_thresholds is None:
            return 0.0
        return self._current_active_thresholds[0]

    @property
    def active_reopening_threshold(self) -> float:
        """Currently active reopening threshold (or 0.0 if ocular is inactive)."""
        if not self._is_profile_feasible or self._current_active_thresholds is None:
            return 0.0
        return self._current_active_thresholds[1]

    @property
    def latched_thresholds(self) -> Optional[Tuple[float, float]]:
        """Threshold pair latched for an in-flight blink, or None if detector is OPEN."""
        return self._latched_thresholds

    @property
    def pending_thresholds(self) -> Optional[Tuple[float, float]]:
        """Queued target thresholds waiting for in-flight blink completion."""
        return self._pending_thresholds

    @property
    def active_profile_snapshot(self) -> Optional[Any]:
        """Currently active immutable profile snapshot."""
        return self._active_snapshot

    @property
    def pending_profile_snapshot(self) -> Optional[Any]:
        """Queued profile snapshot pending safe-latch activation."""
        return self._next_snapshot

    @property
    def activation_status(self) -> ActivationStatus:
        """Current profile activation status."""
        return self._last_activation_status

    @property
    def is_activation_uncertain(self) -> bool:
        """True if rollback failed and runtime state is uncertain."""
        return self._activation_uncertain

    @property
    def is_persistence_rollback_failed(self) -> bool:
        """True if disk persistence rollback failed and disk state may be inconsistent."""
        return self._persistence_rollback_failed

    @property
    def rollback_error(self) -> Optional[str]:
        """Diagnostic error string if persistence rollback failed, or None."""
        return self._rollback_error

    @property
    def pending_rollback_fingerprint(self) -> Optional[str]:
        """The canonical fingerprint associated with the registered rollback callback, or None."""
        return self._pending_rollback_fingerprint

    @property
    def has_pending_profile(self) -> bool:
        """True if a profile replacement or disable is queued pending safe-latch activation."""
        return self.is_profile_pending()

    @property
    def pending_profile(self) -> Optional[DriverBehaviourProfile]:
        """Queued DriverBehaviourProfile pending safe-latch activation, or None."""
        return self._next_profile

    def set_pending_rollback_callback(
        self,
        cb: Optional[Callable[[], Any]],
        fingerprint: Optional[str] = None,
    ) -> None:
        """
        Register or clear callback to invoke if deferred profile activation fails during safe latch.
        Requires an exact, non-empty profile fingerprint to bind ownership.
        """
        if cb is not None:
            if not fingerprint or not isinstance(fingerprint, str):
                raise ValueError(
                    "A valid non-empty profile fingerprint is required to bind pending rollback callback ownership."
                )
            self._pending_rollback_cb = cb
            self._pending_rollback_fingerprint = fingerprint
            self._pending_rollback_executed = False
        else:
            self._pending_rollback_cb = None
            self._pending_rollback_fingerprint = None
            self._pending_rollback_executed = False

    def register_pending_rollback_callback(
        self,
        cb: Optional[Callable[[], Any]],
        fingerprint: Optional[str] = None,
    ) -> None:
        """Alias for set_pending_rollback_callback."""
        self.set_pending_rollback_callback(cb, fingerprint=fingerprint)

    def _trigger_pending_rollback(self, expected_fingerprint: Optional[str] = None) -> bool:
        """
        Execute the registered rollback callback exactly once if activation failed or was cancelled.
        Requires an exact fingerprint match against the registered callback ownership.
        Returns True if rollback executed, False if skipped or no-op.
        """
        if self._pending_rollback_cb is None or self._pending_rollback_executed:
            return False

        if (
            not expected_fingerprint
            or not self._pending_rollback_fingerprint
            or self._pending_rollback_fingerprint != expected_fingerprint
        ):
            self._persistence_rollback_failed = True
            self._activation_uncertain = True
            self._rollback_error = (
                f"Rollback callback execution rejected: fingerprint mismatch or missing. "
                f"Expected '{expected_fingerprint}', registered '{self._pending_rollback_fingerprint}'."
            )
            logger.warning(
                f"[FeatureExtractor] Rollback callback execution rejected: fingerprint mismatch or missing. "
                f"Expected '{expected_fingerprint}', registered '{self._pending_rollback_fingerprint}'."
            )
            return False

        self._pending_rollback_executed = True
        cb = self._pending_rollback_cb
        self._pending_rollback_cb = None
        self._pending_rollback_fingerprint = None
        try:
            cb()
            return True
        except Exception as cb_err:
            self._persistence_rollback_failed = True
            self._rollback_error = str(cb_err)
            self._activation_uncertain = True
            self._last_activation_status = ActivationStatus.FAILED
            logger.critical(
                f"[FeatureExtractor] Critical failure executing registered persistence rollback callback: {cb_err}",
                exc_info=True,
            )
            raise

    @property
    def blink_detector(self) -> BlinkKinematicsDetector:
        """The underlying BlinkKinematicsDetector instance."""
        return self._blink_detector

    def _take_snapshot(self) -> RuntimeSnapshot:
        bd = self._blink_detector
        return RuntimeSnapshot(
            profile=self._profile,
            active_snapshot=self._active_snapshot,
            is_profile_feasible=self._is_profile_feasible,
            zone_thresholds=dict(self._zone_thresholds),
            current_active_thresholds=self._current_active_thresholds,
            latched_thresholds=self._latched_thresholds,
            pending_thresholds=self._pending_thresholds,
            pending_profile_switch=self._pending_profile_switch,
            pending_profile_disable=self._pending_profile_disable,
            next_profile=self._next_profile,
            next_snapshot=self._next_snapshot,
            next_zone_thresholds=dict(self._next_zone_thresholds),
            neutral_pitch_deg=self.neutral_pitch_deg,
            neutral_yaw_deg=self.neutral_yaw_deg,
            neutral_rot_mat=(self.neutral_rot_mat.copy() if self.neutral_rot_mat is not None else None),
            neutral_is_mirrored=self.neutral_is_mirrored,
            closure_threshold=bd.closure_threshold,
            reopen_threshold=bd.reopen_threshold,
            state=bd._state,
            prev_ts=bd._prev_ts,
            prev_ear=bd._prev_ear,
            blink_start_ts=bd._blink_start_ts,
            closing_entry_ts=bd._closing_entry_ts,
            closure_start_ts=bd._closure_start_ts,
            reopening_entry_ts=bd._reopening_entry_ts,
            closing_onset_ear=bd._closing_onset_ear,
            closing_min_ear=bd._closing_min_ear,
            closing_last_progress_ts=bd._closing_last_progress_ts,
            closing_reanchored=bd._closing_reanchored,
            min_ear=bd._min_ear,
            min_ear_ts=bd._min_ear_ts,
            open_ear_before=bd._open_ear_before,
            last_open_ear=bd._last_open_ear,
            was_left_closed=bd._was_left_closed,
            was_right_closed=bd._was_right_closed,
            is_left_censored=bd._is_left_censored,
            total_blinks=bd._total_blinks,
            prolonged_blinks=bd._prolonged_blinks,
            recent_duration_ms=bd._recent_duration_ms,
            recent_rcr=bd._recent_rcr,
        )

    def _restore_snapshot(self, snap: RuntimeSnapshot) -> None:
        try:
            self._profile = snap.profile
            self._active_snapshot = snap.active_snapshot
            self._is_profile_feasible = snap.is_profile_feasible
            self._zone_thresholds = dict(snap.zone_thresholds)
            self._current_active_thresholds = snap.current_active_thresholds
            self._latched_thresholds = snap.latched_thresholds
            self._pending_thresholds = snap.pending_thresholds
            self._pending_profile_switch = snap.pending_profile_switch
            self._pending_profile_disable = snap.pending_profile_disable
            self._next_profile = snap.next_profile
            self._next_snapshot = snap.next_snapshot
            self._next_zone_thresholds = dict(snap.next_zone_thresholds)
            self.neutral_pitch_deg = snap.neutral_pitch_deg
            self.neutral_yaw_deg = snap.neutral_yaw_deg
            self.neutral_rot_mat = snap.neutral_rot_mat.copy() if snap.neutral_rot_mat is not None else None
            self.neutral_is_mirrored = snap.neutral_is_mirrored

            bd = self._blink_detector
            bd.closure_threshold = snap.closure_threshold
            bd.reopen_threshold = snap.reopen_threshold
            bd._state = snap.state
            bd._prev_ts = snap.prev_ts
            bd._prev_ear = snap.prev_ear
            bd._blink_start_ts = snap.blink_start_ts
            bd._closing_entry_ts = snap.closing_entry_ts
            bd._closure_start_ts = snap.closure_start_ts
            bd._reopening_entry_ts = snap.reopening_entry_ts
            bd._closing_onset_ear = snap.closing_onset_ear
            bd._closing_min_ear = snap.closing_min_ear
            bd._closing_last_progress_ts = snap.closing_last_progress_ts
            bd._closing_reanchored = snap.closing_reanchored
            bd._min_ear = snap.min_ear
            bd._min_ear_ts = snap.min_ear_ts
            bd._open_ear_before = snap.open_ear_before
            bd._last_open_ear = snap.last_open_ear
            bd._was_left_closed = snap.was_left_closed
            bd._was_right_closed = snap.was_right_closed
            bd._is_left_censored = snap.is_left_censored
            bd._total_blinks = snap.total_blinks
            bd._prolonged_blinks = snap.prolonged_blinks
            bd._recent_duration_ms = snap.recent_duration_ms
            bd._recent_rcr = snap.recent_rcr
        except Exception as e:
            self._activation_uncertain = True
            logger.critical("Fatal failure during runtime profile rollback: %s", e)
            try:
                self._trigger_pending_rollback(expected_fingerprint=self._pending_rollback_fingerprint)
            except Exception as rb_err:
                self._persistence_rollback_failed = True
                self._rollback_error = str(rb_err)
            raise RuntimeError(f"Critical failure during profile rollback: {e}") from e

    def _apply_pending_switch(self, current_zone: PoseZone) -> None:
        """Atomically promote queued profile switch during safe latch window."""
        snap = self._take_snapshot()
        target_fp = (
            self._next_snapshot.fingerprint if self._next_snapshot is not None else self._pending_rollback_fingerprint
        )
        try:
            self._profile = self._next_profile
            self._active_snapshot = self._next_snapshot
            self._zone_thresholds = self._next_zone_thresholds
            self._is_profile_feasible = True
            self._pending_profile_switch = False
            self._pending_profile_disable = False
            self._next_profile = None
            self._next_snapshot = None
            self._next_zone_thresholds = {}

            if self._active_snapshot is not None:
                self.neutral_pitch_deg = self._active_snapshot.neutral_pitch_deg
                self.neutral_yaw_deg = self._active_snapshot.neutral_yaw_deg
                self.neutral_rot_mat = (
                    self._active_snapshot.neutral_rot_mat.copy()
                    if self._active_snapshot.neutral_rot_mat is not None
                    else None
                )
                self.neutral_is_mirrored = getattr(self._active_snapshot, "calibration_is_mirrored", None)
            elif self._profile is not None:
                self.neutral_pitch_deg = self._profile.neutral_pitch_deg
                self.neutral_yaw_deg = self._profile.neutral_yaw_deg
                self.neutral_rot_mat = (
                    self._profile.neutral_rot_mat.astype(np.float64)
                    if self._profile.neutral_rot_mat is not None
                    else None
                )
                self.neutral_is_mirrored = getattr(self._profile, "calibration_is_mirrored", None)

            target_c, target_r = self._zone_thresholds.get(current_zone, self._zone_thresholds[PoseZone.CENTER])
            self._current_active_thresholds = (target_c, target_r)
            self._latched_thresholds = None
            self._pending_thresholds = None
            self._blink_detector.update_thresholds(target_c, target_r)
            self._last_activation_status = ActivationStatus.ACTIVE
            self._pending_rollback_cb = None
            self._pending_rollback_fingerprint = None
            self._pending_rollback_executed = False
        except Exception as e:
            self._restore_snapshot(snap)
            self._pending_profile_switch = False
            self._pending_profile_disable = False
            self._next_profile = None
            self._next_snapshot = None
            self._next_zone_thresholds = {}
            self._last_activation_status = ActivationStatus.FAILED
            logger.error("Failed to promote pending profile switch: %s", e)
            try:
                self._trigger_pending_rollback(expected_fingerprint=target_fp)
            except Exception as rb_err:
                self._persistence_rollback_failed = True
                self._rollback_error = str(rb_err)
                self._activation_uncertain = True
                logger.critical(
                    f"Persistence rollback failed during safe-latch switch promotion: {rb_err}",
                    exc_info=True,
                )

    def _apply_pending_disable(self) -> None:
        """Atomically apply queued profile disable during safe latch window."""
        snap = self._take_snapshot()
        try:
            self._profile = None
            self._active_snapshot = None
            self._is_profile_feasible = False
            self._zone_thresholds.clear()
            self._current_active_thresholds = None
            self._pending_profile_disable = False
            self._pending_profile_switch = False
            self._next_profile = None
            self._next_snapshot = None
            self._next_zone_thresholds = {}
            self._latched_thresholds = None
            self._pending_thresholds = None
            self.neutral_pitch_deg = 0.0
            self.neutral_yaw_deg = 0.0
            self.neutral_rot_mat = None
            self.neutral_is_mirrored = None
            self._blink_detector.update_thresholds(
                self.ear_closure_threshold,
                max(self.ear_closure_threshold + 0.03, self.ear_closure_threshold * 1.15),
            )
            self._last_activation_status = ActivationStatus.NONE
        except Exception as e:
            self._restore_snapshot(snap)
            self._pending_profile_disable = False
            self._pending_profile_switch = False
            self._next_profile = None
            self._next_snapshot = None
            self._next_zone_thresholds = {}
            self._last_activation_status = ActivationStatus.FAILED
            logger.error("Failed to apply pending profile disable: %s", e)

    @staticmethod
    def validate_profile(profile: Any) -> Tuple[bool, str]:
        """
        Validate structure, types, and values of a DriverBehaviourProfile or ImmutableProfileSnapshot.
        Rejects booleans/floats for sample counts, non-finite values, and invalid zones.
        """
        return validate_profile_structure(profile)

    def validate_profile_feasibility(self, profile: Any) -> Tuple[bool, str]:
        """
        Public 2-tuple method validating both profile structure and zone threshold feasibility.
        Returns (is_feasible: bool, reason: str).
        """
        is_valid, reason = self.validate_profile(profile)
        if not is_valid:
            return False, reason
        feasible, f_reason, _ = self._evaluate_profile_feasibility(profile)
        return feasible, f_reason

    def _evaluate_profile_feasibility(self, profile: Any) -> Tuple[bool, str, Dict[PoseZone, Tuple[float, float]]]:
        """
        Evaluate mathematical feasibility of CENTER and peripheral zones.
        Implements zone selection and fallback hierarchy.
        """
        return evaluate_profile_feasibility(profile)

    @property
    def current_dashboard_pitch_boundary_deg(self) -> float:
        """
        Relative-pitch DASHBOARD boundary for the active profile: halfway between the driver's
        calibrated CENTER and DASHBOARD head pitch (clamped -14..-6°); -6° without a profile.
        """
        snap = self._active_snapshot
        if snap is None:
            return DEFAULT_DASHBOARD_PITCH_DEG
        key = str(getattr(snap, "fingerprint", "") or id(snap))
        if self._dashboard_boundary_cache[0] == key:
            return self._dashboard_boundary_cache[1]
        baselines = getattr(snap, "zone_baselines", None) or {}
        zc = baselines.get(PoseZone.CENTER.value)
        zd = baselines.get(PoseZone.DASHBOARD.value)
        center_pitch = float(zc.pitch_median_deg) if zc is not None else float(snap.neutral_pitch_deg)
        boundary = personal_dashboard_pitch_boundary(
            center_pitch,
            float(zd.pitch_median_deg) if zd is not None else None,
            int(getattr(zd, "sample_count", 0)) if zd is not None else 0,
        )
        self._dashboard_boundary_cache = (key, boundary)
        return boundary

    def _perclos_p80_threshold(self, zone: PoseZone, closure_threshold: float) -> float:
        """
        Fix 10: EAR below which the eye counts as >= 80 % closed for PERCLOS (P80) in `zone`.
        The blink/microsleep closure threshold is unchanged; PERCLOS alone uses this stricter
        line so its 8/15/30 % decision thresholds mean what the P80 literature means.
        """
        snap = self._active_snapshot
        if snap is None:
            return closure_threshold
        key = (str(getattr(snap, "fingerprint", "") or id(snap)), zone)
        raw = self._p80_cache.get(key)
        if raw is None:
            baselines = snap.zone_baselines
            zb = baselines.get(zone.value) or baselines.get(PoseZone.CENTER.value)
            open_ear = float(zb.ear_median) if zb is not None else float(snap.center_ear_median)
            fraction = estimate_closed_fraction(
                float(snap.blink_amplitude_median),
                int(snap.temporal_blinks_sampled),
                float(snap.center_ear_median),
            )
            raw = compute_perclos_p80_threshold(open_ear, closure_threshold=float("inf"), closed_fraction=fraction)
            if len(self._p80_cache) > 32:
                self._p80_cache.clear()
            self._p80_cache[key] = raw
        return float(min(closure_threshold, raw))

    def _is_in_active_blink(self) -> bool:
        """Check if blink detector is currently in an in-flight blink waveform."""
        return self._blink_detector._state in (
            BlinkState.CLOSING,
            BlinkState.CLOSED,
            BlinkState.REOPENING,
            BlinkState.PROLONGED_CLOSURE,
        )

    def is_active_profile_consistent(self) -> bool:
        """
        Verify that currently active profile/snapshot, zone thresholds, feasibility,
        and detector thresholds are all mutually consistent.
        """
        if self._activation_uncertain or self._persistence_rollback_failed:
            return False

        if not self._is_profile_feasible:
            return (
                self._profile is None
                and self._active_snapshot is None
                and not self._zone_thresholds
                and self._current_active_thresholds is None
            )

        if self._active_snapshot is None and self._profile is None:
            return False

        if PoseZone.CENTER not in self._zone_thresholds:
            return False

        c_active = self.active_closure_threshold
        r_active = self.active_reopening_threshold
        if c_active <= 0.0 or r_active <= c_active:
            return False

        if not self._is_in_active_blink():
            bd = self._blink_detector
            if (bd.closure_threshold, bd.reopen_threshold) != (c_active, r_active):
                return False

        return True

    def is_profile_active(self, target: Any) -> bool:
        """
        Determine whether the specified target profile, snapshot, or fingerprint is currently active.
        """
        if not self._is_profile_feasible:
            return target is None

        if target is None:
            return False

        from backend.app.ai.pdbp_calibration import (
            DriverBehaviourProfile,
            ImmutableProfileSnapshot,
            compute_canonical_profile_fingerprint,
        )

        if isinstance(target, str):
            if self._active_snapshot and self._active_snapshot.fingerprint == target:
                return True
            if self._profile and self._profile.driver_id == target:
                return True
            return False

        if isinstance(target, ImmutableProfileSnapshot):
            if self._active_snapshot is not None:
                return self._active_snapshot.fingerprint == target.fingerprint
            return False

        if isinstance(target, DriverBehaviourProfile):
            if self._active_snapshot is not None:
                target_fp = compute_canonical_profile_fingerprint(target)
                return self._active_snapshot.fingerprint == target_fp
            if self._profile is not None:
                return self._profile.driver_id == target.driver_id
            return False

        return False

    def is_profile_pending(self, target: Optional[Any] = None) -> bool:
        """
        Determine whether a profile switch is pending, or whether a specific target profile is pending.
        """
        if not self._pending_profile_switch and not self._pending_profile_disable:
            return False

        if target is None:
            return True

        if self._pending_profile_disable:
            return target is None

        from backend.app.ai.pdbp_calibration import (
            DriverBehaviourProfile,
            ImmutableProfileSnapshot,
            compute_canonical_profile_fingerprint,
        )

        if isinstance(target, str):
            if self._next_snapshot and self._next_snapshot.fingerprint == target:
                return True
            if self._next_profile and self._next_profile.driver_id == target:
                return True
            return False

        if isinstance(target, ImmutableProfileSnapshot):
            if self._next_snapshot is not None:
                return self._next_snapshot.fingerprint == target.fingerprint
            return False

        if isinstance(target, DriverBehaviourProfile):
            if self._next_snapshot is not None:
                target_fp = compute_canonical_profile_fingerprint(target)
                return self._next_snapshot.fingerprint == target_fp
            if self._next_profile is not None:
                return self._next_profile.driver_id == target.driver_id
            return False

        return False

    def set_profile(
        self,
        profile: Optional[Union[DriverBehaviourProfile, ImmutableProfileSnapshot]],
        immediate: bool = False,
    ) -> bool:
        """
        Activate or replace driver profile with atomicity, validation, and blink latch protection.
        Returns True if a valid and feasible profile was activated or queued, False otherwise.
        """
        from backend.app.ai.pdbp_calibration import (
            ImmutableProfileSnapshot,
            create_immutable_profile_snapshot,
        )

        if profile is None:
            # If a pending profile switch exists, cancel and roll it back from disk first
            if self._pending_profile_switch and self._next_snapshot is not None:
                target_fp = self._next_snapshot.fingerprint
                try:
                    self._trigger_pending_rollback(expected_fingerprint=target_fp)
                except Exception as rb_err:
                    self._persistence_rollback_failed = True
                    self._rollback_error = str(rb_err)
                    self._activation_uncertain = True
                    logger.critical(
                        f"Failed to rollback pending profile persistence on profile cancellation: {rb_err}",
                        exc_info=True,
                    )
            elif self._pending_rollback_cb is not None:
                self._pending_rollback_cb = None
                self._pending_rollback_fingerprint = None

            if not immediate and self._is_in_active_blink():
                snap = self._take_snapshot()
                try:
                    self._pending_profile_disable = True
                    self._pending_profile_switch = False
                    self._next_profile = None
                    self._next_snapshot = None
                    self._next_zone_thresholds = {}
                    self._last_activation_status = ActivationStatus.PENDING
                except Exception as e:
                    self._restore_snapshot(snap)
                    self._last_activation_status = ActivationStatus.FAILED
                    logger.error("Failed to queue profile disable: %s", e)
            else:
                self._apply_pending_disable()
            return False

        # Reject conflicting recalibration transactions while one is pending
        if self._pending_profile_switch and self._next_snapshot is not None:
            logger.warning("Rejected set_profile(): another profile switch is already pending safe-latch activation.")
            return False

        # 1. Validation and preparation phase (no state changes)
        valid, err_msg = self.validate_profile(profile)
        if not valid:
            logger.warning("Rejected profile validation: %s", err_msg)
            return False

        if isinstance(profile, ImmutableProfileSnapshot):
            snapshot = profile
            domain_profile = profile.to_domain()
        else:
            domain_profile = profile
            snapshot = create_immutable_profile_snapshot(domain_profile)

        feasible, reason, zone_thresh = self._evaluate_profile_feasibility(snapshot)
        if not feasible:
            logger.warning("Profile rejected due to feasibility failure: %s", reason)
            return False

        # 2. Activation / Queuing with Snapshot Atomicity
        snap = self._take_snapshot()
        try:
            if immediate or not self._is_in_active_blink():
                # Immediate activation
                self._profile = domain_profile
                self._active_snapshot = snapshot
                self._zone_thresholds = zone_thresh
                self._is_profile_feasible = True
                self._pending_profile_switch = False
                self._pending_profile_disable = False
                self._next_profile = None
                self._next_snapshot = None
                self._next_zone_thresholds = {}
                self.neutral_pitch_deg = snapshot.neutral_pitch_deg
                self.neutral_yaw_deg = snapshot.neutral_yaw_deg
                self.neutral_rot_mat = snapshot.neutral_rot_mat.copy() if snapshot.neutral_rot_mat is not None else None
                self.neutral_is_mirrored = getattr(snapshot, "calibration_is_mirrored", None)
                c_center, r_center = zone_thresh[PoseZone.CENTER]
                self._current_active_thresholds = (c_center, r_center)
                self._latched_thresholds = None
                self._pending_thresholds = None
                self._blink_detector.update_thresholds(c_center, r_center)
                self._last_activation_status = ActivationStatus.ACTIVE
                self._pending_rollback_cb = None
                self._pending_rollback_fingerprint = None
                self._pending_rollback_executed = False
            else:
                # Deferred switch during in-flight blink
                self._next_profile = domain_profile
                self._next_snapshot = snapshot
                self._next_zone_thresholds = zone_thresh
                self._pending_profile_switch = True
                self._pending_profile_disable = False
                self._last_activation_status = ActivationStatus.PENDING
            return True
        except Exception as e:
            self._restore_snapshot(snap)
            self._last_activation_status = ActivationStatus.FAILED
            logger.error("Failed to set profile: %s", e)
            return False

    def get_effective_thresholds(self) -> Tuple[float, float]:
        """
        Return the currently active threshold pair (closure, reopen).
        """
        if self._is_profile_feasible:
            if self._latched_thresholds is not None:
                return self._latched_thresholds
            if self._current_active_thresholds is not None:
                return self._current_active_thresholds
            return self._zone_thresholds.get(
                PoseZone.CENTER,
                (self.ear_closure_threshold, max(self.ear_closure_threshold + 0.03, self.ear_closure_threshold * 1.15)),
            )

        return (
            self.ear_closure_threshold,
            max(self.ear_closure_threshold + 0.03, self.ear_closure_threshold * 1.15),
        )

    def extract(
        self,
        landmark_result: FaceLandmarkResult,
        frame_width: int = 1280,
        frame_height: int = 720,
        is_mirrored: Optional[bool] = None,
    ) -> DriverFeatures:
        """
        Extract all geometric, kinematic, and temporal features from a FaceLandmarkResult.
        """
        ts_ms = float(landmark_result.timestamp_ms)
        has_face = landmark_result.has_face and len(landmark_result.landmarks) >= 468
        aspect_ratio = frame_width / max(1.0, float(frame_height))
        mirrored = self.is_mirrored if is_mirrored is None else is_mirrored

        if has_face:
            # 1. 6-DoF Head Pose Estimation & Cockpit Zone
            pose_res = estimate_head_pose(
                landmarks=landmark_result.landmarks,
                frame_width=frame_width,
                frame_height=frame_height,
                neutral_pitch_deg=self.neutral_pitch_deg,
                neutral_yaw_deg=self.neutral_yaw_deg,
                neutral_rot_mat=self.neutral_rot_mat,
                is_mirrored=mirrored,
                current_zone=self._last_zone,
                neutral_is_mirrored=self.neutral_is_mirrored,
                dashboard_pitch_deg=self.current_dashboard_pitch_boundary_deg,
                facial_transform_matrix=getattr(landmark_result, "facial_transform_matrix", None),
            )
            self._last_zone = pose_res.zone if pose_res.is_valid else None
            current_zone = pose_res.zone if pose_res.is_valid else PoseZone.CENTER

            # 2. Mouth Aspect Ratio & Yawn Tracking (always operational with face present)
            mar_res = self._yawn_detector.update(
                landmarks=landmark_result.landmarks,
                timestamp_ms=ts_ms,
                aspect_ratio=aspect_ratio,
                has_face=has_face,
                is_normalized=True,
                is_looking_away=pose_res.is_looking_away,
            )

            # 3. Check Ocular Monitoring Status & Threshold Selection
            prev_state = self._blink_detector._state
            is_in_blink = prev_state in (
                BlinkState.CLOSING,
                BlinkState.CLOSED,
                BlinkState.REOPENING,
                BlinkState.PROLONGED_CLOSURE,
            )

            if not is_in_blink:
                # Safe latch promotion: apply pending profile or threshold updates
                if self._pending_profile_disable:
                    self._apply_pending_disable()
                elif self._pending_profile_switch:
                    self._apply_pending_switch(current_zone)
                elif self._pending_thresholds is not None:
                    self._current_active_thresholds = self._pending_thresholds
                    self._pending_thresholds = None
                    self._latched_thresholds = None

            if self._is_profile_feasible:
                target_c, target_r = self._zone_thresholds.get(current_zone, self._zone_thresholds[PoseZone.CENTER])

                if is_in_blink:
                    # Latch thresholds during active blink
                    if self._latched_thresholds is None:
                        self._latched_thresholds = self._current_active_thresholds or (target_c, target_r)
                    active_c, active_r = self._latched_thresholds
                    if (target_c, target_r) != (active_c, active_r):
                        self._pending_thresholds = (target_c, target_r)
                else:
                    active_c, active_r = target_c, target_r
                    self._latched_thresholds = None

            if not self._is_profile_feasible:
                # Ocular Monitoring is DISABLED (Uncalibrated, Missing, or Infeasible Profile)
                # Compute raw EAR measurements from landmarks
                raw_c = self.ear_closure_threshold
                ear_res_raw = extract_eye_aspect_ratio(
                    landmarks=landmark_result.landmarks,
                    yaw_deg=pose_res.yaw_deg,
                    pitch_deg=pose_res.rel_pitch_deg,
                    aspect_ratio=aspect_ratio,
                    closure_threshold=raw_c,
                    is_mirrored=mirrored,
                    is_normalized=True,
                )

                # Explicitly invalidate classification while preserving raw measurements
                ear_res = dataclasses.replace(
                    ear_res_raw,
                    closure_threshold=0.0,
                    is_closed=False,
                    is_left_closed=False,
                    is_right_closed=False,
                    is_valid=False,
                    is_left_valid=False,
                    is_right_valid=False,
                )

                # Pass actual face presence with both eye validity flags as False
                # to trigger UNCERTAIN_GAP without falsely fabricating face loss
                blink_res = self._blink_detector.update(
                    left_ear=ear_res_raw.left_ear,
                    right_ear=ear_res_raw.right_ear,
                    ear=ear_res_raw.weighted_ear,
                    timestamp_ms=ts_ms,
                    has_face=has_face,
                    left_valid=False,
                    right_valid=False,
                )

                # PERCLOS receives invalid observation rather than fabricated open sample
                perclos_res = self._perclos_calculator.update(
                    timestamp_ms=ts_ms,
                    is_closed=None,
                    has_face=has_face,
                    is_valid=False,
                )

            else:
                # Ocular Monitoring is ACTIVE with verified personalized thresholds
                self._current_active_thresholds = (active_c, active_r)

                # 1. EAR extraction using identical active closure threshold
                ear_res = extract_eye_aspect_ratio(
                    landmarks=landmark_result.landmarks,
                    yaw_deg=pose_res.yaw_deg,
                    pitch_deg=pose_res.rel_pitch_deg,
                    aspect_ratio=aspect_ratio,
                    closure_threshold=active_c,
                    is_mirrored=mirrored,
                    is_normalized=True,
                    reopen_threshold=active_r,
                )

                # 2. Update blink detector using identical threshold pair
                self._blink_detector.update_thresholds(active_c, active_r)

                valid_eye_tracking = has_face and ear_res.is_valid
                blink_res = self._blink_detector.update(
                    left_ear=ear_res.left_ear,
                    right_ear=ear_res.right_ear,
                    ear=ear_res.weighted_ear,
                    timestamp_ms=ts_ms,
                    has_face=valid_eye_tracking,
                    left_valid=ear_res.is_left_valid,
                    right_valid=ear_res.is_right_valid,
                )

                # 3. Post-blink latch management
                new_state = blink_res.state
                if new_state in (BlinkState.OPEN, BlinkState.UNCERTAIN_GAP):
                    self._latched_thresholds = None
                elif new_state in (
                    BlinkState.CLOSING,
                    BlinkState.CLOSED,
                    BlinkState.REOPENING,
                    BlinkState.PROLONGED_CLOSURE,
                ):
                    self._latched_thresholds = (active_c, active_r)

                # 4. PERCLOS (P80): eye counts as closed only when >= 80 % closed (Fix 10).
                p80_threshold = self._perclos_p80_threshold(current_zone, active_c)
                self.current_perclos_threshold = p80_threshold
                perclos_is_closed: Optional[bool] = (
                    bool(ear_res.weighted_ear < p80_threshold) if ear_res.is_valid else None
                )
                perclos_res = self._perclos_calculator.update(
                    timestamp_ms=ts_ms,
                    is_closed=perclos_is_closed,
                    has_face=has_face,
                    is_valid=ear_res.is_valid,
                )

        else:
            # Face Loss Branch — gracefully freeze/invalidate without false alarms
            self._last_zone = None
            self._latched_thresholds = None
            self._pending_thresholds = None
            pose_res = HeadPoseResult(
                pitch_deg=0.0,
                yaw_deg=0.0,
                roll_deg=0.0,
                zone=PoseZone.UNKNOWN,
                is_looking_away=False,
                is_valid=False,
                rel_pitch_deg=0.0,
                rel_yaw_deg=0.0,
                rel_roll_deg=0.0,
                rot_mat=None,
            )
            ear_res = EyeAspectRatioResult(
                left_ear=0.0,
                right_ear=0.0,
                weighted_ear=0.0,
                compensated_ear=0.0,
                closure_threshold=self.active_closure_threshold,
                is_left_closed=False,
                is_right_closed=False,
                is_closed=False,
                is_valid=False,
                is_left_valid=False,
                is_right_valid=False,
                is_geometric_valid=False,
            )
            mar_res = self._yawn_detector.update(
                landmarks=(),
                timestamp_ms=ts_ms,
                aspect_ratio=aspect_ratio,
                has_face=False,
            )
            blink_res = self._blink_detector.update(
                left_ear=0.0,
                right_ear=0.0,
                compensated_ear=0.0,
                timestamp_ms=ts_ms,
                has_face=False,
                left_valid=False,
                right_valid=False,
            )
            perclos_res = self._perclos_calculator.update(
                timestamp_ms=ts_ms,
                is_closed=None,
                has_face=False,
                is_valid=False,
            )

        return DriverFeatures(
            timestamp_ms=ts_ms,
            has_face=has_face,
            face_status=landmark_result.status,
            ear=ear_res,
            head_pose=pose_res,
            mar=mar_res,
            blink=blink_res,
            perclos=perclos_res,
        )

    def reset(self) -> None:
        """Reset internal temporal states for a new monitoring session."""
        if self._pending_profile_switch and self._next_snapshot is not None:
            target_fp = self._next_snapshot.fingerprint
            try:
                self._trigger_pending_rollback(expected_fingerprint=target_fp)
            except Exception as rb_err:
                self._persistence_rollback_failed = True
                self._rollback_error = str(rb_err)
                self._activation_uncertain = True
                logger.critical(
                    f"Failed to rollback pending profile persistence on extractor reset: {rb_err}",
                    exc_info=True,
                )

        self._yawn_detector.reset()
        self._blink_detector.reset()
        self._perclos_calculator.reset()
        self._latched_thresholds = None
        self._pending_thresholds = None
        self._last_zone = None
        self._pending_profile_switch = False
        self._pending_profile_disable = False
        self._next_profile = None
        self._next_snapshot = None
        self._next_zone_thresholds.clear()
        self._pending_rollback_cb = None
        self._pending_rollback_fingerprint = None
        self._pending_rollback_executed = False


validate_profile = DriverFeatureExtractor.validate_profile
