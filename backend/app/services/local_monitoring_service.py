"""
DriveGuard — Authoritative Local Monitoring Service (ARCH-1).

Encapsulates the complete local real-time driver drowsiness intelligence pipeline:
  FrameQualityAnalyzer
    -> DriveGuardFaceLandmarker (optional injection for testing/headless use)
    -> DriverFeatureExtractor (EAR, Head Pose, MAR/Yawn, Blink Kinematics, PERCLOS, PDBP)
    -> DrowsinessEngine (SignalConfidenceEvaluator -> TemporalAnalyzer -> DecisionEngine)
    -> AlertStateManager
    -> AlertDispatcher (AudioWarningEngine + AlertEventLogger)
    -> GuidedCalibrationSession + atomic profile commit/activation
    -> Optional non-authoritative passive EyeCNNShadowWorker

Design Contract:
  - All AI inference runs locally; this service exposes structured, processed telemetry
    (`ProcessedTelemetrySnapshot`) rather than transmitting raw video frames.
  - `scripts/run_camera_test.py` (diagnostic desktop HUD) and future local API/UI consumers
    delegate core monitoring, calibration, and alerting lifecycle here rather than duplicating
    pipeline wiring.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

from backend.app.ai.pdbp_calibration import (
    RECOMMENDED_MIN_COLLECTION_SEC,
    DriverBehaviourProfile,
    GuidedCalibrationSession,
    create_immutable_profile_snapshot,
)
from backend.app.ai.profile_adapter import dto_to_profile, profile_to_dto
from backend.app.features.head_pose import PoseZone

if TYPE_CHECKING:
    from backend.app.ai.eye_shadow_observer import (
        BinocularShadowTelemetry,
        EyeCNNInvocationPolicy,
        EyeCNNShadowWorker,
    )
from backend.app.alerts import (
    AlertDispatcher,
    AlertState,
    AlertStateManager,
    AlertTransition,
    AudioSettingsStore,
    AudioWarningEngine,
    audio_settings_store,
)
from backend.app.alerts.esp32_controller import Esp32Controller, UnitState, choose_unit_state
from backend.app.alerts.event_logger import AlertEventLogger
from backend.app.camera.base import FramePacket
from backend.app.camera.frame_quality import (
    FrameQualityAnalyzer,
    FrameQualityResult,
    QualityStatus,
)
from backend.app.camera.positioning_guide import (
    CAMERA_MOUNT_ANGLED,
    CAMERA_MOUNT_WEBCAM,
    WEBCAM_CENTER_MAX_YAW_DEG,
    get_camera_mount_limits,
    normalize_camera_mount,
    resolve_mount_driver_id,
)
from backend.app.features import DriverFeatureExtractor, DriverFeatures
from backend.app.features.calibration_fit import FIT_MAX_MAR, CalibrationFitChecker, CalibrationFitResult
from backend.app.intelligence import DrowsinessAssessment, DrowsinessEngine
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState
from backend.app.schemas.profile import DriverProfileDTO
from backend.app.services.frame_adapters import AdaptedFrame
from backend.app.services.profile_store import ProfileStore, profile_store
from backend.app.vision.face_landmarker import (
    DriveGuardFaceLandmarker,
    FaceLandmarkerConfig,
    FaceLandmarkResult,
)

logger = logging.getLogger("driveguard.services.local_monitoring")


# ---------------------------------------------------------------------------
# Authoritative Profile & Calibration Helpers
# ---------------------------------------------------------------------------


def commit_and_activate_profile(
    profile: DriverBehaviourProfile,
    feature_extractor: DriverFeatureExtractor,
    store: Optional[ProfileStore] = None,
) -> Tuple[bool, str]:
    """
    Coordinated transaction: validates feasibility, persists atomically to disk,
    and activates on the runtime feature extractor with automatic disk rollback on failure.
    If a valid profile already existed, rolls back to exact previous content; otherwise unlinks new file.
    Rejects any new commit while another profile transaction is pending safe-latch activation.
    """
    target_store = store or profile_store

    if getattr(feature_extractor, "has_pending_profile", False):
        return False, (
            f"Cannot commit profile for driver '{profile.driver_id}': "
            "another profile transaction is currently pending safe-latch activation."
        )

    is_feasible, reason = feature_extractor.validate_profile_feasibility(profile)
    if not is_feasible:
        return False, f"Infeasible profile: {reason}"

    try:
        snapshot = create_immutable_profile_snapshot(profile)
        dto = profile_to_dto(profile)
    except Exception as prep_err:
        return False, f"Profile preparation error: {prep_err}"

    previous_content: Optional[str] = None
    try:
        target_path = target_store._file_path(profile.driver_id)
        if target_path.is_file():
            previous_content = target_path.read_text(encoding="utf-8")
    except Exception as read_err:
        logger.warning("Could not read previous profile for '%s': %s", profile.driver_id, read_err)

    try:
        target_store.save_profile(dto)
    except Exception as save_err:
        return False, f"Persistence error: {save_err}"

    rollback_executed = False

    def do_rollback() -> None:
        nonlocal rollback_executed
        if not rollback_executed:
            rollback_executed = True
            target_store.rollback_new_profile(profile.driver_id, previous_content=previous_content)

    try:
        feature_extractor.set_pending_rollback_callback(
            do_rollback,
            fingerprint=snapshot.fingerprint,
        )
        activated = feature_extractor.set_profile(snapshot)
        if not activated:
            do_rollback()
            feature_extractor.set_pending_rollback_callback(None)
            return False, "Runtime activation rejected profile; disk persistence rolled back."
    except Exception as act_err:
        try:
            do_rollback()
        except Exception as rb_err:
            logger.critical("Critical failure during persistence rollback: %s", rb_err)
            feature_extractor.set_pending_rollback_callback(None)
            return False, f"Activation error: {act_err}; Rollback failed: {rb_err}"
        feature_extractor.set_pending_rollback_callback(None)
        return False, f"Runtime activation error: {act_err}; disk persistence rolled back."

    if getattr(feature_extractor, "has_pending_profile", False):
        return True, "Profile persisted and queued for deferred activation at next safe latch."

    return True, "Profile successfully persisted and activated."


def compute_calibration_geometric_reliability(
    landmark_result: Optional[FaceLandmarkResult],
    features: Optional[DriverFeatures],
    quality: Optional[FrameQualityResult],
) -> float:
    """
    Compute genuine per-frame geometric reliability in [0.0, 1.0] for GuidedCalibrationSession
    from optical frame quality, landmark confidence, 3D head-pose validity, and eye geometry.
    """
    if landmark_result is None or not landmark_result.has_face or features is None:
        return 0.0
    if quality is not None and not quality.is_viable_for_inference:
        return 0.0

    score = float(np.clip(landmark_result.presence_confidence, 0.0, 1.0))
    if quality is not None and quality.status not in (QualityStatus.EXCELLENT, QualityStatus.ACCEPTABLE):
        score *= 0.75
    if not features.head_pose.is_valid:
        score *= 0.25
    elif features.head_pose.rot_mat is None:
        score *= 0.60
    if not features.ear.is_geometric_valid:
        score *= 0.30
    return float(np.clip(score, 0.0, 1.0))


def load_profile_from_file(p_path: Path) -> DriverBehaviourProfile:
    """
    Load a DriverBehaviourProfile from either a DriverProfileDTO JSON file or a legacy
    DriverBehaviourProfile JSON file using Pydantic v2 `model_validate`.
    """
    with open(p_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "zone_baselines" in data and ("is_calibrated" in data or "schema_version" in data):
        dto = DriverProfileDTO.model_validate(data)
        return dto_to_profile(dto)
    return DriverBehaviourProfile.load_json(p_path)


# ---------------------------------------------------------------------------
# Processed Telemetry & Service Output Contracts (No Raw Video Transmitted)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalMonitoringConfig:
    """Configuration for the local authoritative drowsiness monitoring service."""

    driver_id: str = "driver_default"
    profile_arg: Optional[str] = None
    is_mirrored: bool = True
    start_calibrating: bool = False
    calibration_step_duration_sec: float = 6.0
    cnn_shadow_enabled: bool = False
    cnn_shadow_hz: float = 15.0
    sensitivity_level: str = "STANDARD"
    mirror_suppression_enabled: bool = True
    camera_mount: str = CAMERA_MOUNT_ANGLED
    separate_mount_profiles: bool = False
    # Fix 11: required steady collection time per calibration zone (None = legacy sample count).
    calibration_min_collection_sec_by_zone: Optional[Dict[str, float]] = field(
        default_factory=lambda: dict(RECOMMENDED_MIN_COLLECTION_SEC)
    )


@dataclass(frozen=True)
class ProcessedTelemetrySnapshot:
    """
    Processed, privacy-preserving per-frame telemetry snapshot containing zero raw image data.
    Suitable for local UI display, JSONL recording, or future local telemetry endpoints.
    """

    timestamp_ms: float
    face_detected: bool
    face_status: str
    presence_confidence: float
    pose_zone: str
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    rel_pitch_deg: float
    rel_yaw_deg: float
    rel_roll_deg: float
    ear_left: float
    ear_right: float
    ear_weighted: float
    ear_compensated: float
    ear_closure_threshold: float
    is_eye_closed: bool
    is_geometric_valid: bool
    mar: float
    is_yawning: bool
    total_blinks: int
    total_yawns: int
    perclos_pct: float
    perclos_is_reliable: bool
    perclos_coverage_pct: float
    drowsiness_state: str
    drowsiness_severity: int
    primary_reason: str
    alert_state: str
    alert_severity: int
    is_recovering: bool
    audio_warnings_enabled: bool
    luminance: float
    blur_variance: float
    optical_status: str
    inference_latency_ms: float
    calibrated_profile_id: Optional[str] = None
    operational_state: str = OperationalState.MONITORING_ACTIVE.value
    shadow_status: str = "DISABLED"
    # Fix 6: True only if alarms can actually be heard (real backend + device working).
    audio_available: bool = False
    shadow_is_authoritative: bool = False
    shadow_left_cnn: Optional[str] = None
    shadow_right_cnn: Optional[str] = None
    shadow_binoc_agreement: Optional[bool] = None
    shadow_latency_ms: float = 0.0
    # Recorded so sessions can be replayed exactly by the evaluation tooling.
    ear_reopen_threshold: Optional[float] = None
    perclos_threshold: Optional[float] = None
    # Normalized frame quality/confidence score in [0.0, 1.0] for session summaries.
    quality_score: float = 0.0
    # Advisory calibration fit check (None while there is nothing to check); never affects alerts.
    calibration_fit_status: Optional[str] = None
    calibration_fit_reason: Optional[str] = None
    calibration_fit_open_ear: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


MAX_AGGREGATE_DT_SEC: float = 2.0


class SessionAggregateAccumulator:
    """
    Per-frame session aggregate accumulator mirrored 1:1 with
    `frontend/lib/ai/session-aggregates.ts` (`SessionAggregateAccumulator`).

    Accumulates state durations (`attention_seconds`, `warning_seconds`,
    `critical_seconds`, `degraded_seconds`), `yawn_count`, `off_road_seconds`,
    and `avg_quality_score` strictly from already-emitted telemetry signals
    without altering any detection math, thresholds, or DecisionEngine rules.
    """

    def __init__(self) -> None:
        self._last_timestamp_ms: Optional[float] = None
        self._attention_seconds: float = 0.0
        self._warning_seconds: float = 0.0
        self._critical_seconds: float = 0.0
        self._degraded_seconds: float = 0.0
        self._yawn_count: int = 0
        self._off_road_seconds: float = 0.0
        self._quality_score_sum: float = 0.0
        self._quality_frame_count: int = 0

    def reset(self) -> None:
        self._last_timestamp_ms = None
        self._attention_seconds = 0.0
        self._warning_seconds = 0.0
        self._critical_seconds = 0.0
        self._degraded_seconds = 0.0
        self._yawn_count = 0
        self._off_road_seconds = 0.0
        self._quality_score_sum = 0.0
        self._quality_frame_count = 0

    def reset_clock(self) -> None:
        self._last_timestamp_ms = None

    def update(
        self,
        *,
        timestamp_ms: float,
        operational_state: str,
        drowsiness_state: str,
        alert_state: str,
        pose_zone: str,
        head_pose_valid: bool,
        has_face: bool,
        total_yawn_count: int,
        quality_score: float,
    ) -> None:
        dt_sec = 0.0
        if isinstance(timestamp_ms, (int, float)) and math.isfinite(timestamp_ms):
            if self._last_timestamp_ms is not None and timestamp_ms > self._last_timestamp_ms:
                raw_dt_sec = (timestamp_ms - self._last_timestamp_ms) / 1000.0
                dt_sec = min(raw_dt_sec, MAX_AGGREGATE_DT_SEC)
            if self._last_timestamp_ms is None or timestamp_ms >= self._last_timestamp_ms:
                self._last_timestamp_ms = float(timestamp_ms)

        op_state = str(operational_state or "").upper()
        drowsy_state = str(drowsiness_state or "").upper()
        emitted_alert = str(alert_state or "").upper()
        zone = str(pose_zone or "").upper()

        is_monitoring_active = op_state == "MONITORING_ACTIVE" and drowsy_state != "INSUFFICIENT_DATA"

        # A live alert on a visible driver counts as alert time even when the camera is degraded
        # (for example too slow). Time without a face stays degraded time.
        is_alert_live = (
            has_face
            and op_state in ("MONITORING_ACTIVE", "DEGRADED")
            and drowsy_state not in ("NORMAL", "INSUFFICIENT_DATA")
        )

        if not is_monitoring_active and not is_alert_live:
            self._degraded_seconds += dt_sec
        elif emitted_alert == "CRITICAL":
            self._critical_seconds += dt_sec
        elif emitted_alert == "WARNING":
            self._warning_seconds += dt_sec
        elif emitted_alert == "ATTENTION":
            self._attention_seconds += dt_sec
        # Otherwise emitted state is NORMAL (computed as duration minus the rest).

        if is_monitoring_active and has_face and head_pose_valid and zone not in ("CENTER", "UNKNOWN", ""):
            self._off_road_seconds += dt_sec

        if isinstance(total_yawn_count, (int, float)) and math.isfinite(total_yawn_count) and total_yawn_count >= 0:
            self._yawn_count = max(self._yawn_count, int(round(total_yawn_count)))

        clamped_quality = (
            max(0.0, min(1.0, float(quality_score)))
            if isinstance(quality_score, (int, float)) and math.isfinite(quality_score)
            else 0.0
        )
        self._quality_score_sum += clamped_quality
        self._quality_frame_count += 1

    def snapshot(self) -> Dict[str, Any]:
        avg_quality = (
            max(0.0, min(1.0, self._quality_score_sum / self._quality_frame_count))
            if self._quality_frame_count > 0
            else 0.0
        )
        return {
            "attention_seconds": round(max(0.0, self._attention_seconds), 3),
            "warning_seconds": round(max(0.0, self._warning_seconds), 3),
            "critical_seconds": round(max(0.0, self._critical_seconds), 3),
            "degraded_seconds": round(max(0.0, self._degraded_seconds), 3),
            "yawn_count": max(0, int(self._yawn_count)),
            "off_road_seconds": round(max(0.0, self._off_road_seconds), 3),
            "avg_quality_score": round(avg_quality, 3),
        }


@dataclass(frozen=True)
class LocalMonitoringFrameResult:
    """Complete result produced by processing one local camera frame."""

    quality: FrameQualityResult
    landmark: FaceLandmarkResult
    features: DriverFeatures
    assessment: DrowsinessAssessment
    alert_transition: Optional[AlertTransition]
    alert_state: AlertState
    is_recovering: bool
    active_reason_text: Optional[str]
    calibrated_profile_id: Optional[str]
    calibration_progress: Optional[Tuple[int, int, float, str, bool, str]]
    calibration_status_message: Optional[str]
    shadow_observation: Optional[BinocularShadowTelemetry]
    telemetry: ProcessedTelemetrySnapshot
    completed_calibration_profile: Optional[DriverBehaviourProfile] = None
    calibration_rejection_reason: Optional[str] = None
    operational_state: OperationalState = OperationalState.MONITORING_ACTIVE


class LocalMonitoringService:
    """
    Reusable authoritative orchestrator for the DriveGuard drowsiness monitoring pipeline.

    Coordinates frame quality analysis, facial landmark localization, feature extraction,
    personalized calibration, drowsiness intelligence, alerting, and processed telemetry
    for local desktop/webcam operation (`scripts/run_camera_test.py`), the loopback-only
    local API (`LocalCameraController`), and offline video evaluation (`scripts/run_video_eval.py`).
    """

    def __init__(
        self,
        config: Optional[LocalMonitoringConfig] = None,
        store: Optional[ProfileStore] = None,
        landmarker: Optional[DriveGuardFaceLandmarker] = None,
        audio_engine: Optional[AudioWarningEngine] = None,
        settings_store: Optional[AudioSettingsStore] = None,
        event_logger: Optional[AlertEventLogger] = None,
        enable_landmarker: bool = True,
        enable_shadow_worker: bool = True,
        enable_audio: bool = True,
        enable_event_logging: bool = True,
        auto_load_profile: bool = True,
        persist_calibration_to_store: bool = True,
        initial_profile: Optional[DriverBehaviourProfile] = None,
        face_loss_grace_ms: float = 1000.0,
        landmarker_grace_timeout_sec: Optional[float] = None,
        alert_unit: Optional[Esp32Controller] = None,
    ) -> None:
        self.config = config or LocalMonitoringConfig()
        self.store = store or profile_store
        self._persist_calibration_to_store = bool(persist_calibration_to_store)
        self._auto_load_profile = bool(auto_load_profile)
        self._camera_mount: str = normalize_camera_mount(self.config.camera_mount)
        self._base_driver_id: str = self.config.driver_id
        self._active_driver_id: str = (
            resolve_mount_driver_id(self._base_driver_id, self._camera_mount)
            if self.config.separate_mount_profiles
            else self._base_driver_id
        )

        # 1. Resolve driver profile (explicit profile takes priority, else optional disk auto-load)
        if initial_profile is not None:
            profile_loaded: Optional[DriverBehaviourProfile] = initial_profile
        elif auto_load_profile:
            profile_loaded = self._load_initial_profile(self.config.profile_arg, self._active_driver_id)
        else:
            profile_loaded = None

        # 2. Core authoritative pipeline stages
        self.quality_analyzer = FrameQualityAnalyzer()
        if landmarker is not None:
            self.landmarker: Optional[DriveGuardFaceLandmarker] = landmarker
        elif enable_landmarker:
            lm_cfg = (
                FaceLandmarkerConfig(face_loss_grace_timeout_sec=float(landmarker_grace_timeout_sec))
                if landmarker_grace_timeout_sec is not None
                else None
            )
            self.landmarker = DriveGuardFaceLandmarker(config=lm_cfg)
        else:
            self.landmarker = None
        self._owns_landmarker = landmarker is None and self.landmarker is not None

        self.feature_extractor = DriverFeatureExtractor(
            is_mirrored=self.config.is_mirrored,
            profile=profile_loaded,
        )
        resolved_sensitivity = (
            getattr(profile_loaded, "sensitivity_level", None) if profile_loaded is not None else None
        ) or self.config.sensitivity_level
        self.drowsiness_engine = DrowsinessEngine(
            face_loss_grace_ms=float(face_loss_grace_ms),
            sensitivity_level=resolved_sensitivity,
            mirror_suppression_enabled=self.config.mirror_suppression_enabled,
        )
        self.alert_manager = AlertStateManager()
        self._calibration_fit = CalibrationFitChecker()

        if enable_audio or enable_event_logging or audio_engine is not None or event_logger is not None:
            self._audio_engine: Optional[AudioWarningEngine] = (
                audio_engine
                if audio_engine is not None
                # Beeps only: a spoken phrase often outlasted the event it described.
                else (AudioWarningEngine(voice_enabled=False) if enable_audio else None)
            )
            self.alert_dispatcher: Optional[AlertDispatcher] = AlertDispatcher(
                audio_engine=self._audio_engine,
                settings_store=settings_store or audio_settings_store,
                event_logger=event_logger if enable_event_logging else None,
            )
        else:
            self._audio_engine = None
            self.alert_dispatcher = None

        # 3. Optional non-authoritative passive Eye CNN shadow observer (lazy-imported only if enabled)
        self.shadow_policy: Optional[EyeCNNInvocationPolicy] = None
        self.shadow_worker: Optional[EyeCNNShadowWorker] = None
        if enable_shadow_worker:
            from backend.app.ai.eye_shadow_observer import EyeCNNInvocationPolicy

            self.shadow_policy = EyeCNNInvocationPolicy(
                enabled=self.config.cnn_shadow_enabled,
                max_frequency_hz=self.config.cnn_shadow_hz,
                max_staleness_ms=200.0,
            )
            if self.shadow_policy.enabled:
                self._start_shadow_worker()

        # 4. Guided calibration state
        self.calibration_session: Optional[GuidedCalibrationSession] = None
        self.last_calibration_rejection_reason: Optional[str] = None
        # E4: outcome of a calibration finished outside process_frame() (skipping the last step),
        # reported on the next frame through the same channel as a normal completion:
        # (activated profile or None, status message, rejection reason or None).
        self._pending_calibration_outcome: Optional[Tuple[Optional[DriverBehaviourProfile], str, Optional[str]]] = None
        if self.config.start_calibrating:
            self.start_calibration(is_mirrored=self.config.is_mirrored)

        self._latest_telemetry: Optional[ProcessedTelemetrySnapshot] = None
        self._frames_processed: int = 0
        self._session_aggregates = SessionAggregateAccumulator()

        # Optional ESP32 alert unit. Started last, so a failed start-up leaves no thread behind.
        self._alert_unit = alert_unit
        if self._alert_unit is not None:
            self._alert_unit.start()

    def _load_initial_profile(
        self,
        profile_arg: Optional[str],
        driver_id: str,
    ) -> Optional[DriverBehaviourProfile]:
        profile_loaded: Optional[DriverBehaviourProfile] = None
        if profile_arg:
            p_path = Path(profile_arg)
            if p_path.is_file():
                try:
                    profile_loaded = load_profile_from_file(p_path)
                    logger.info(
                        "Loaded driver profile from file: %s (driver_id: %s)",
                        p_path,
                        profile_loaded.driver_id,
                    )
                except Exception as exc:
                    logger.warning("Could not parse profile file %s: %s", p_path, exc)
            if profile_loaded is None:
                profile_dto = self.store.get_profile(profile_arg)
                if profile_dto is not None:
                    try:
                        profile_loaded = dto_to_profile(profile_dto)
                        logger.info("Loaded driver profile '%s' from profile store.", profile_arg)
                    except Exception as exc:
                        logger.warning("Failed to convert profile DTO '%s': %s", profile_arg, exc)

        if profile_loaded is None and driver_id:
            profile_dto = self.store.get_profile(driver_id)
            if profile_dto is not None:
                try:
                    profile_loaded = dto_to_profile(profile_dto)
                    logger.info("Auto-loaded saved driver profile for '%s'.", driver_id)
                except Exception as exc:
                    logger.warning("Failed to auto-convert profile DTO for '%s': %s", driver_id, exc)

        return profile_loaded

    @property
    def calibrated_profile_id(self) -> Optional[str]:
        if self.feature_extractor.is_profile_feasible and self.feature_extractor.profile is not None:
            return self.feature_extractor.profile.driver_id
        return None

    @property
    def camera_mount(self) -> str:
        """Active camera mount mode: 'webcam' (centered ±8°) or 'angled' (oblique ±32°)."""
        return self._camera_mount

    @property
    def active_driver_id(self) -> str:
        """Active profile driver_id for the current camera mount mode."""
        return self._active_driver_id

    def get_mount_neutral_warning(self) -> Optional[str]:
        """
        Return a short warning if the active profile's calibrated neutral yaw exceeds
        the centered WEBCAM mount limit (±8°), indicating the profile was calibrated off-center.
        """
        if self._camera_mount != CAMERA_MOUNT_WEBCAM:
            return None
        prof = self.feature_extractor.profile
        if prof is None or not self.feature_extractor.is_profile_feasible:
            return None
        neutral_yaw = float(getattr(prof, "neutral_yaw_deg", 0.0) or 0.0)
        if abs(neutral_yaw) > WEBCAM_CENTER_MAX_YAW_DEG:
            return (
                f"Saved neutral is {neutral_yaw:+.0f} deg (> +/-{WEBCAM_CENTER_MAX_YAW_DEG:.0f} deg); "
                "press [c] to recalibrate facing webcam"
            )
        return None

    def set_camera_mount(self, camera_mount: str) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Switch between 'webcam' (centered ±8°) and 'angled' (oblique ±32°) mount modes.
        When `separate_mount_profiles` is enabled, swaps to that mount's dedicated saved profile
        (or enters CALIBRATION_REQUIRED if that mount has not been calibrated yet).

        Returns (active_mount, calibrated_profile_id, warning_or_status_note).
        """
        if self.is_calibrating:
            return (
                self._camera_mount,
                self.calibrated_profile_id,
                "Finish or cancel calibration [c] before switching camera mount.",
            )

        new_mount = normalize_camera_mount(camera_mount)
        self._camera_mount = new_mount
        self._calibration_fit.reset()

        if self.config.separate_mount_profiles:
            target_driver_id = resolve_mount_driver_id(self._base_driver_id, new_mount)
            self._active_driver_id = target_driver_id
            loaded = self._load_initial_profile(None, target_driver_id) if self._auto_load_profile else None
            self.set_profile(loaded)
            logger.info(
                "Switched camera mount to '%s' (profile slot='%s', loaded=%s).",
                new_mount,
                target_driver_id,
                self.calibrated_profile_id,
            )
        else:
            logger.info("Switched camera mount to '%s' (shared profile='%s').", new_mount, self._active_driver_id)

        return (self._camera_mount, self.calibrated_profile_id, self.get_mount_neutral_warning())

    @property
    def is_calibrating(self) -> bool:
        return self.calibration_session is not None and self.calibration_session.is_running

    def set_profile(self, profile: Optional[DriverBehaviourProfile]) -> bool:
        """
        Activate a DriverBehaviourProfile on the authoritative feature extractor.
        Uncalibrated default profiles safely deactivate ocular classification (HIGH-4).
        """
        if profile is None:
            return self.feature_extractor.set_profile(None)
        is_feasible, _ = self.feature_extractor.validate_profile_feasibility(profile)
        if not is_feasible:
            self.feature_extractor.set_profile(None)
            return False
        snapshot = create_immutable_profile_snapshot(profile)
        ok = self.feature_extractor.set_profile(snapshot)
        if ok:
            prof_sens = getattr(snapshot, "sensitivity_level", None)
            if prof_sens:
                self.drowsiness_engine.apply_sensitivity_preset(prof_sens)
        return ok

    def start_calibration(
        self,
        timestamp_ms: Optional[float] = None,
        is_mirrored: Optional[bool] = None,
        four_zone_mode: bool = True,
        three_zone_mode: bool = False,
        step_duration_sec: Optional[float] = None,
        target_zone: Optional[str] = None,
        include_blink_baseline: bool = False,
        blink_baseline_duration_sec: float = 120.0,
    ) -> GuidedCalibrationSession:
        """Start or restart interactive guided calibration using current profile as reference if feasible."""
        mir = self.config.is_mirrored if is_mirrored is None else is_mirrored
        t_zone: Optional[PoseZone | str] = None
        is_4z = bool(four_zone_mode)
        is_3z = not is_4z and bool(three_zone_mode)
        if target_zone:
            is_4z, is_3z = False, False
            if str(target_zone) == "BLINK_CADENCE":
                t_zone = "BLINK_CADENCE"
            else:
                t_zone = PoseZone(target_zone) if isinstance(target_zone, str) else target_zone

        # Full calibration (target_zone is None) establishes a fresh baseline for whichever camera/mount
        # is currently active (centered PC webcam or oblique car mount), so do not anchor it to a stale
        # profile's mounting angle or EAR thresholds. Preserve existing_profile only for single-zone or
        # blink-cadence partial recalibration.
        existing_ref = (
            self.feature_extractor.profile
            if (t_zone is not None and self.feature_extractor.is_profile_feasible)
            else None
        )

        max_yaw_deg, min_pitch_deg, max_pitch_deg = get_camera_mount_limits(self._camera_mount)

        self.calibration_session = GuidedCalibrationSession(
            driver_id=self._active_driver_id,
            four_zone_mode=is_4z,
            three_zone_mode=is_3z,
            step_duration_sec=step_duration_sec or self.config.calibration_step_duration_sec,
            target_zone=t_zone,
            existing_profile=existing_ref,
            initial_center_max_yaw_deg=max_yaw_deg,
            initial_center_min_pitch_deg=min_pitch_deg,
            initial_center_max_pitch_deg=max_pitch_deg,
            is_mirrored=mir,
            include_blink_baseline=include_blink_baseline,
            blink_baseline_duration_sec=blink_baseline_duration_sec,
            # Fix 11: time-based steps (20 s straight ahead, 5 s per mirror/dashboard zone)
            min_collection_sec_by_zone=self.config.calibration_min_collection_sec_by_zone,
        )
        self.calibration_session.start(timestamp_ms=timestamp_ms)
        logger.info(
            "Started guided calibration for driver '%s' (mount=%s, yaw_limit=+/-%.0f deg, mirrored=%s).",
            self._active_driver_id,
            self._camera_mount,
            max_yaw_deg,
            mir,
        )
        return self.calibration_session

    def _activate_calibrated_profile(self, profile: DriverBehaviourProfile) -> Tuple[bool, str]:
        """
        Persist (when configured) and activate a freshly calibrated profile.

        Returns (ok, status message). Shared by normal completion in process_frame() and by
        skip_calibration_step(), so both report success and rejection the same way.
        """
        if self._persist_calibration_to_store:
            ok, status_msg = commit_and_activate_profile(
                profile=profile,
                feature_extractor=self.feature_extractor,
                store=self.store,
            )
        else:
            ok = self.set_profile(profile)
            status_msg = "Profile activated in memory." if ok else "Runtime activation rejected profile."
        if not ok:
            return False, status_msg
        # Calibration blinks/yawns must not carry into monitoring (recorded case:
        # PROLONGED_BLINK WARNING at t=0 from blinks made during calibration).
        self.drowsiness_engine.temporal_analyzer.clear_event_history()
        if self.feature_extractor.has_pending_profile:
            return True, (f"CALIBRATION SAVED: '{profile.driver_id}' pending safe activation (after current blink)")
        c_ctr = self.feature_extractor.active_closure_threshold
        r_ctr = self.feature_extractor.active_reopening_threshold
        return True, (
            f"CALIBRATION COMPLETE: '{profile.driver_id}' active! Thresholds: Center c={c_ctr:.3f}/r={r_ctr:.3f}"
        )

    def skip_calibration_step(self, timestamp_ms: Optional[float] = None) -> Optional[DriverBehaviourProfile]:
        """
        Advance past the current calibration zone.

        Returns the completed profile only when skipping finished calibration AND the profile was
        accepted and activated. A rejected profile returns None, is kept in
        `last_calibration_rejection_reason`, and is reported on the next frame like any other
        calibration failure (E4: it used to be discarded silently). Either outcome is reported on
        the next frame, so the driver sees "complete" or "failed" instead of nothing.
        """
        self.last_calibration_rejection_reason = None
        if self.calibration_session is None or not self.calibration_session.is_running:
            return None
        completed = self.calibration_session.skip_current_step(timestamp_ms=timestamp_ms)
        if completed is None:
            return None
        self.calibration_session = None
        ok, status_msg = self._activate_calibrated_profile(completed)
        if ok:
            self._pending_calibration_outcome = (completed, status_msg, None)
            return completed
        logger.warning("Calibration rejected after skipping the last step: %s", status_msg)
        self.last_calibration_rejection_reason = status_msg
        self._pending_calibration_outcome = (None, f"CALIBRATION FAILED: {status_msg}", status_msg)
        return None

    def cancel_calibration(self) -> None:
        """Cancel any active guided calibration session."""
        self.calibration_session = None

    @property
    def audio_available(self) -> bool:
        """Fix 6: whether alarms can actually be heard on this machine."""
        if self.alert_dispatcher is None:
            return False
        return self.alert_dispatcher.is_audio_available

    @property
    def audio_unavailable_reason(self) -> Optional[str]:
        engine = getattr(self, "_audio_engine", None)
        if engine is None:
            return "Audio engine disabled"
        return getattr(engine, "audio_unavailable_reason", None)

    def toggle_audio(self, timestamp_ms: float = 0.0) -> bool:
        """Toggle runtime audio warnings on/off."""
        if self.alert_dispatcher is None:
            return False
        return self.alert_dispatcher.toggle_audio(
            active_state=self.alert_manager.current_state,
            timestamp_ms=timestamp_ms,
        )

    def pause_monitoring(self) -> None:
        """
        Silence alert audio when the live view is paused (frames then stop reaching the engine).
        The continuous CRITICAL siren would otherwise keep looping with nothing to stop it.
        """
        if self._alert_unit is not None:
            self._alert_unit.standby()
        engine = getattr(self, "_audio_engine", None)
        if engine is None:
            return
        stop_siren = getattr(engine, "stop_critical_siren", None)
        if stop_siren is not None:
            stop_siren()
        silence = getattr(engine, "silence_above", None)
        if silence is not None:
            silence(0)

    def signal_camera_lost(self) -> bool:
        """Sound one camera-problem tone (no frames are arriving, so nothing is being watched)."""
        play = getattr(getattr(self, "_audio_engine", None), "play_camera_lost_tone", None)
        return bool(play()) if play is not None else False

    def resume_monitoring(self) -> None:
        """
        Start the short-term alert logic fresh after a pause, using the existing reset methods (no
        detection math changes). Without this, an eye closure or head turn seen on both sides of
        a long pause could be measured across it and raise an alert at once. Calibration, the
        session totals and the feature history are kept; unobserved paused time is not counted
        (the aggregates restart their clock from the next frame).
        """
        self.drowsiness_engine.reset()
        self.alert_manager.reset()
        self._calibration_fit.reset()
        self._session_aggregates.reset_clock()

    def preview_audio(self, timestamp_ms: float = 0.0) -> bool:
        """Play every alert sound once (volume check while parked). False if muted, busy or no audio."""
        if self.alert_dispatcher is None:
            return False
        preview = getattr(self.alert_dispatcher.audio_engine, "preview_sounds", None)
        return bool(preview(timestamp_ms=timestamp_ms)) if preview is not None else False

    def toggle_shadow(self) -> bool:
        """Toggle passive non-authoritative Eye CNN shadow observer."""
        if self.shadow_policy is None:
            return False
        self.shadow_policy.enabled = not self.shadow_policy.enabled
        if self.shadow_policy.enabled:
            self._start_shadow_worker()
        return self.shadow_policy.enabled

    def _start_shadow_worker(self) -> None:
        """Load the research eye model and start its thread on first use, not at start-up."""
        if self.shadow_worker is None:
            from backend.app.ai.eye_shadow_observer import EyeCNNShadowWorker

            self.shadow_worker = EyeCNNShadowWorker(policy=self.shadow_policy)
        self.shadow_worker.start()

    def get_latest_telemetry(self) -> Optional[ProcessedTelemetrySnapshot]:
        """Return the most recent processed telemetry snapshot (never contains raw video)."""
        return self._latest_telemetry

    def get_session_aggregates(self) -> Dict[str, Any]:
        """Return accumulated Phase 1 session summary metrics for the current monitoring run."""
        return self._session_aggregates.snapshot()

    def reset_session_aggregates(self) -> None:
        """Reset per-session aggregate counters."""
        self._session_aggregates.reset()

    def _update_alert_unit(
        self, timestamp_ms: float, assessment: DrowsinessAssessment, features: DriverFeatures, is_mirrored: bool
    ) -> None:
        """Send the newest result to the ESP32 and apply any button presses it reported."""
        if self._alert_unit is None:
            return
        alert_state = self.alert_manager.current_state
        unit_state = choose_unit_state(assessment.operational_state, assessment.state, alert_state)
        zone = features.head_pose.zone
        if self.is_calibrating:
            unit_state, zone = UnitState.STANDBY, self.calibration_session.current_step.zone  # where to look
        elif unit_state == UnitState.STANDBY:
            zone = PoseZone.UNKNOWN
        self._alert_unit.publish(
            unit_state,
            perclos_pct=features.perclos.effective_perclos_pct,
            pose_zone=zone.value,
        )
        for reaction_ms in self._alert_unit.take_reaction_times():
            # Quiets the sound only. The detected danger is never reset by a button press.
            logger.info("Driver pressed the alarm button after %d ms.", reaction_ms)
            if self.alert_dispatcher is not None:
                self.alert_dispatcher.acknowledge(timestamp_ms)
                self.alert_dispatcher.event_logger.log_event(
                    timestamp_ms=timestamp_ms,
                    previous_state=alert_state.value,
                    new_state=alert_state.value,
                    severity=alert_state.severity,
                    reason_code="DRIVER_ACKNOWLEDGED",
                    reason_message=f"Driver pressed the alarm button after {reaction_ms} ms.",
                    audio_enabled=self.alert_dispatcher.is_audio_enabled,
                    details={"reaction_ms": reaction_ms},
                )

        for _ in range(self._alert_unit.take_false_alarm_presses()):
            self._log_false_alarm(timestamp_ms)
        if self._alert_unit.take_calibration_request():
            self._toggle_calibration(timestamp_ms, unit_state, is_mirrored)

    def _toggle_calibration(self, timestamp_ms: float, unit_state: UnitState, is_mirrored: bool) -> None:
        """Start or cancel calibration from the ESP32 button. Refused during an alarm."""
        if self.is_calibrating:
            self.cancel_calibration()
            reason = "Cancelled by driver"
            self._pending_calibration_outcome = (None, f"CALIBRATION FAILED: {reason}", reason)
            logger.info("Calibration cancelled from the alert unit.")
        elif unit_state in (UnitState.WARNING, UnitState.CRITICAL):
            logger.warning("Calibration button ignored: an alarm is active.")
        else:
            self.start_calibration(timestamp_ms=timestamp_ms, is_mirrored=is_mirrored)

    def _log_false_alarm(self, timestamp_ms: float) -> None:
        """Record that the driver marked the newest alert as wrong. Detection is not changed."""
        alerts = (t for t in reversed(self.alert_manager.history) if t.new_state != AlertState.NORMAL)
        alert = next((t for t in alerts if not t.is_recovery), None)  # skip steps down from an alert
        if alert is None:
            return
        logger.info("Driver marked %s (%s) as a false alarm.", alert.new_state.value, alert.reason_code)
        if self.alert_dispatcher is not None:
            current = self.alert_manager.current_state
            self.alert_dispatcher.event_logger.log_event(
                timestamp_ms=timestamp_ms,
                previous_state=current.value,
                new_state=current.value,
                severity=current.severity,
                reason_code="DRIVER_MARKED_FALSE_ALARM",
                reason_message="Driver marked the alert as a false alarm.",
                audio_enabled=self.alert_dispatcher.is_audio_enabled,
                details={
                    "alert_state": alert.new_state.value,
                    "alert_reason_code": alert.reason_code,
                    "alert_timestamp_ms": alert.timestamp_ms,
                },
            )

    def _check_calibration_fit(
        self,
        timestamp_ms: float,
        features: DriverFeatures,
        is_frame_viable: bool,
    ) -> Optional[CalibrationFitResult]:
        """Advisory check that the saved calibration still fits; its result never reaches the alert logic."""
        is_usable = (
            is_frame_viable
            and features.ear.is_geometric_valid
            and features.head_pose.is_valid
            and features.head_pose.zone == PoseZone.CENTER
            and not features.mar.is_yawn_in_progress
            and features.mar.mar < FIT_MAX_MAR
        )
        reference = None if self.is_calibrating else self.feature_extractor.center_open_eye_reference
        return self._calibration_fit.update(timestamp_ms, features.ear.weighted_ear, is_usable, reference)

    def process_adapted_frame(
        self,
        adapted: AdaptedFrame,
        landmark_result_override: Optional[FaceLandmarkResult] = None,
    ) -> LocalMonitoringFrameResult:
        """Process a canonical `AdaptedFrame` produced by any input adapter."""
        return self.process_frame(
            frame_bgr=adapted.frame,
            timestamp_ms=adapted.timestamp_ms,
            frame_index=adapted.frame_index,
            is_mirrored=adapted.is_mirrored,
            frame_width=adapted.frame_width,
            frame_height=adapted.frame_height,
            packet=adapted.packet,
            landmark_result_override=landmark_result_override,
            color_format=adapted.color_format,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        frame_index: int = 0,
        is_mirrored: Optional[bool] = None,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        packet: Optional[FramePacket] = None,
        landmark_result_override: Optional[FaceLandmarkResult] = None,
        color_format: str = "BGR",
    ) -> LocalMonitoringFrameResult:
        """
        Execute one full authoritative local pipeline step on a single camera frame.
        """
        self._frames_processed += 1
        mir = self.config.is_mirrored if is_mirrored is None else is_mirrored
        f_h = frame_height if (frame_height and frame_height > 0) else int(frame_bgr.shape[0])
        f_w = frame_width if (frame_width and frame_width > 0) else int(frame_bgr.shape[1])
        fmt = color_format.upper()

        # 1. Optical frame quality analysis (supports native BGR or RGB directly)
        quality = self.quality_analyzer.analyze(frame_bgr, color_format=fmt)

        # 2. Facial landmark localization (bypasses BGR->RGB conversion when fmt == 'RGB')
        if landmark_result_override is not None:
            landmark = landmark_result_override
        elif self.landmarker is not None:
            detect_input = packet if packet is not None else frame_bgr
            # Called exactly once per frame: MediaPipe VIDEO mode rejects a repeated timestamp,
            # so retrying here would hide the original error behind a second one (E3).
            landmark = self.landmarker.detect(
                detect_input,
                timestamp_ms=int(timestamp_ms),
                color_format=fmt,
            )
        else:
            raise RuntimeError("No FaceLandmarker configured and no landmark_result_override supplied.")

        # 3. Physiological feature extraction (EAR, Pose, MAR, Blink, PERCLOS)
        features = self.feature_extractor.extract(
            landmark,
            frame_width=f_w,
            frame_height=f_h,
            is_mirrored=mir,
        )

        # 4. Passive non-authoritative Eye CNN shadow observer
        shadow_obs: Optional[BinocularShadowTelemetry] = None
        if self.shadow_worker is not None:
            try:
                should_shadow, _ = self.shadow_policy.should_invoke(
                    timestamp_ms=timestamp_ms,
                    has_face=landmark.has_face,
                    ear_valid=features.ear.is_geometric_valid,
                )
                if should_shadow and landmark.has_face:
                    import cv2

                    shadow_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_RGB2BGR) if fmt == "RGB" else frame_bgr
                    lms_xyz = np.array(
                        [[lm.x * f_w, lm.y * f_h, lm.z * f_w] for lm in landmark.landmarks],
                        dtype=np.float64,
                    )
                    self.shadow_worker.submit_frame(
                        frame_bgr=shadow_bgr,
                        landmarks_pixel_xyz=lms_xyz,
                        timestamp_ms=timestamp_ms,
                        frame_id=frame_index or self._frames_processed,
                        geom_left_closed=features.ear.is_left_closed,
                        geom_right_closed=features.ear.is_right_closed,
                        raw_left_ear=features.ear.left_ear,
                        raw_right_ear=features.ear.right_ear,
                        ear_threshold=features.ear.closure_threshold,
                    )
                shadow_obs = self.shadow_worker.get_latest_observation(timestamp_ms)
            except Exception as shadow_exc:
                logger.warning("Error during eye shadow observer ingestion: %s", shadow_exc)

        # 5. Active guided calibration ingestion (uses raw uncompensated weighted_ear)
        calib_progress: Optional[Tuple[int, int, float, str, bool, str]] = None
        calib_status_msg: Optional[str] = None
        completed_calib_profile: Optional[DriverBehaviourProfile] = None
        calib_rejection_reason: Optional[str] = None
        if self._pending_calibration_outcome is not None:
            # A calibration finished by skip_calibration_step(); report it on this frame.
            completed_calib_profile, calib_status_msg, calib_rejection_reason = self._pending_calibration_outcome
            self._pending_calibration_outcome = None
        if self.calibration_session is not None and self.calibration_session.is_running:
            calib_progress = self.calibration_session.get_progress(timestamp_ms)
            # Only use the active profile's eye-closure state when recalibrating against that
            # existing profile (partial/single-zone recalibration). During a full recalibration
            # (existing_profile is None), the camera/mount/distance may have changed so stale
            # thresholds must not falsely block open-eye sample collection.
            is_closed_for_calib = (
                features.ear.is_closed
                if (
                    self.calibration_session.existing_profile is not None and self.feature_extractor.is_profile_feasible
                )
                else None
            )
            geom_rel = compute_calibration_geometric_reliability(landmark, features, quality)
            completed_profile = self.calibration_session.ingest_frame(
                timestamp_ms=timestamp_ms,
                face_detected=bool(landmark.has_face and quality.is_viable_for_inference),
                geometric_reliability=geom_rel,
                ear_value=features.ear.weighted_ear,
                pitch_deg=features.head_pose.pitch_deg,
                yaw_deg=features.head_pose.yaw_deg,
                is_eye_currently_closed=is_closed_for_calib,
                completed_blink=features.blink.completed_blink,
                left_ear=features.ear.left_ear,
                right_ear=features.ear.right_ear,
                landmark_confidence=landmark.presence_confidence,
                rot_mat=features.head_pose.rot_mat,
                ear_geometric_valid=features.ear.is_geometric_valid,
            )
            if completed_profile is not None:
                completed_calib_profile = completed_profile
                ok, status_msg = self._activate_calibrated_profile(completed_profile)
                if ok:
                    calib_status_msg = status_msg
                else:
                    calib_status_msg = f"CALIBRATION FAILED: {status_msg}"
                    calib_rejection_reason = status_msg
                self.calibration_session = None
            elif not self.calibration_session.is_running:
                reason = getattr(self.calibration_session, "rejection_reason", "Session terminated")
                calib_rejection_reason = reason
                calib_status_msg = f"CALIBRATION FAILED: {reason}"
                self.calibration_session = None

        # 6. Drowsiness intelligence evaluation with strict OperationalState calibration gate
        assessment = self.drowsiness_engine.evaluate(
            features=features,
            quality=quality,
            is_profile_calibrated=self.feature_extractor.is_profile_feasible,
            is_calibrating=self.is_calibrating,
        )

        # 7. Alert state manager & optional local dispatcher
        transition = self.alert_manager.update(assessment)
        self._update_alert_unit(timestamp_ms, assessment, features, is_mirrored=mir)
        if self.alert_dispatcher is not None:
            self.alert_dispatcher.dispatch(
                transition=transition,
                current_state=self.alert_manager.current_state,
                timestamp_ms=timestamp_ms,
                is_recovering=self.alert_manager.is_recovering,
                # Siren only while the hazard is live, not while CRITICAL is merely latched.
                critical_condition_active=assessment.state == DrowsinessState.CRITICAL_WARNING,
            )

        active_profile_id = self.calibrated_profile_id
        active_reason_text = (
            str(self.alert_manager.active_reason) if self.alert_manager.active_reason is not None else None
        )
        quality_score = float(np.clip(assessment.confidence.overall_confidence, 0.0, 1.0))

        # 7b. Accumulate Phase 1 report aggregates (mirrors BrowserDetectionEngine 1:1)
        self._session_aggregates.update(
            timestamp_ms=timestamp_ms,
            operational_state=assessment.operational_state.value,
            drowsiness_state=assessment.state.value,
            alert_state=self.alert_manager.current_state.value,
            pose_zone=features.head_pose.zone.value,
            head_pose_valid=bool(features.head_pose.is_valid),
            has_face=bool(landmark.has_face),
            total_yawn_count=int(features.mar.total_yawn_count),
            quality_score=quality_score,
        )

        # 7c. Advisory calibration fit check
        fit = self._check_calibration_fit(
            timestamp_ms,
            features,
            is_frame_viable=bool(landmark.has_face and quality.is_viable_for_inference),
        )

        # 8. Build processed telemetry snapshot (no raw video)
        telemetry = ProcessedTelemetrySnapshot(
            timestamp_ms=timestamp_ms,
            face_detected=landmark.has_face,
            face_status=landmark.status.value,
            presence_confidence=landmark.presence_confidence,
            pose_zone=features.head_pose.zone.value,
            pitch_deg=features.head_pose.pitch_deg,
            yaw_deg=features.head_pose.yaw_deg,
            roll_deg=features.head_pose.roll_deg,
            rel_pitch_deg=features.head_pose.rel_pitch_deg,
            rel_yaw_deg=features.head_pose.rel_yaw_deg,
            rel_roll_deg=features.head_pose.rel_roll_deg,
            ear_left=features.ear.left_ear,
            ear_right=features.ear.right_ear,
            ear_weighted=features.ear.weighted_ear,
            ear_compensated=features.ear.compensated_ear,
            ear_closure_threshold=features.ear.closure_threshold,
            ear_reopen_threshold=(self.feature_extractor.active_reopening_threshold or None),
            perclos_threshold=self.feature_extractor.current_perclos_threshold,
            is_eye_closed=features.ear.is_closed,
            is_geometric_valid=features.ear.is_geometric_valid,
            mar=features.mar.mar,
            is_yawning=bool(getattr(features.mar, "is_yawn_in_progress", False)),
            total_blinks=features.blink.total_blink_count,
            total_yawns=features.mar.total_yawn_count,
            perclos_pct=features.perclos.perclos_pct,
            perclos_is_reliable=features.perclos.is_reliable,
            perclos_coverage_pct=features.perclos.coverage_pct,
            drowsiness_state=assessment.state.value,
            drowsiness_severity=assessment.severity,
            primary_reason=active_reason_text or assessment.primary_reason_text,
            alert_state=self.alert_manager.current_state.value,
            alert_severity=self.alert_manager.severity,
            is_recovering=self.alert_manager.is_recovering,
            audio_warnings_enabled=(
                self.alert_dispatcher.is_audio_enabled if self.alert_dispatcher is not None else False
            ),
            audio_available=self.audio_available,
            luminance=quality.mean_luminance,
            blur_variance=quality.blur_variance,
            optical_status=quality.status.value,
            inference_latency_ms=landmark.inference_latency_ms,
            calibrated_profile_id=active_profile_id,
            operational_state=assessment.operational_state.value,
            shadow_status=shadow_obs.status_label if shadow_obs else "DISABLED",
            shadow_is_authoritative=False,
            shadow_left_cnn=shadow_obs.left_eye.cnn_predicted_class if shadow_obs else None,
            shadow_right_cnn=shadow_obs.right_eye.cnn_predicted_class if shadow_obs else None,
            shadow_binoc_agreement=shadow_obs.binocular_agreement if shadow_obs else None,
            shadow_latency_ms=shadow_obs.inference_latency_ms if shadow_obs else 0.0,
            quality_score=round(quality_score, 3),
            calibration_fit_status=fit.status.value if fit is not None else None,
            calibration_fit_reason=fit.reason.value if fit is not None and fit.reason is not None else None,
            calibration_fit_open_ear=fit.open_ear if fit is not None else None,
        )
        self._latest_telemetry = telemetry

        return LocalMonitoringFrameResult(
            quality=quality,
            landmark=landmark,
            features=features,
            assessment=assessment,
            alert_transition=transition,
            alert_state=self.alert_manager.current_state,
            is_recovering=self.alert_manager.is_recovering,
            active_reason_text=active_reason_text,
            calibrated_profile_id=active_profile_id,
            calibration_progress=calib_progress,
            calibration_status_message=calib_status_msg,
            shadow_observation=shadow_obs,
            telemetry=telemetry,
            completed_calibration_profile=completed_calib_profile,
            calibration_rejection_reason=calib_rejection_reason,
            operational_state=assessment.operational_state,
        )

    def close(self) -> None:
        """Cleanly stop background workers and release native resources."""
        if self._alert_unit is not None:
            self._alert_unit.stop()
        if self.shadow_worker is not None:
            self.shadow_worker.stop()
        if self.alert_dispatcher is not None:
            self.alert_dispatcher.shutdown()
        if self._owns_landmarker and self.landmarker is not None:
            self.landmarker.close()
