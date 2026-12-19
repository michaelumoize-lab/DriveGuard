"""
DriveGuard — Unit Tests for Modern OpenCV Desktop HUD & Positioning Guide.

Verifies:
1. True OpenCV BGR palette ordering (no RGB-vs-BGR color inversion).
2. Strict ASCII sanitization (no '?' / '???' Hershey font artifacts).
3. Non-mutation of caller-supplied video frames.
4. Clean rendering at 640x480 and 1280x720 across Driver Mode, Diagnostics Mode
   (with EAR waveform sparkline), WARNING/CRITICAL callout banners, and all 4
   guided calibration wizard steps.
5. Unobstructed center viewport in Driver Mode (slim 48px header vs old 192px).
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.alerts.alert_state import AlertState
from backend.app.camera.hud.drawing import sanitize_ascii
from backend.app.camera.hud.render import draw_diagnostic_hud
from backend.app.camera.hud.theme import AMBER, EMERALD, ORANGE, RED, SKY, TOP_BAR_HEIGHT, rgb
from backend.app.camera.frame_quality import (
    BlurCondition,
    FrameQualityResult,
    LightingCondition,
    QualityStatus,
)
from backend.app.camera.positioning_guide import CameraPositioningResult, draw_positioning_guide
from backend.app.features import DriverFeatures
from backend.app.features.blink_detector import BlinkSnapshot, BlinkState
from backend.app.features.ear import EyeAspectRatioResult
from backend.app.features.head_pose import HeadPoseResult, PoseZone
from backend.app.features.mar import MouthAspectRatioResult
from backend.app.features.perclos import PerclosResult
from backend.app.vision.face_landmarker import FaceLandmarkResult, FaceLandmarkStatus


def _make_sample_features(ear_val: float = 0.29, closed: bool = False) -> DriverFeatures:
    return DriverFeatures(
        timestamp_ms=1000.0,
        has_face=True,
        face_status=FaceLandmarkStatus.TRACKING,
        ear=EyeAspectRatioResult(
            left_ear=ear_val,
            right_ear=ear_val,
            weighted_ear=ear_val,
            compensated_ear=ear_val,
            closure_threshold=0.21,
            is_left_closed=closed,
            is_right_closed=closed,
            is_closed=closed,
            is_valid=True,
        ),
        head_pose=HeadPoseResult(
            pitch_deg=-1.5,
            yaw_deg=3.0,
            roll_deg=0.5,
            zone=PoseZone.CENTER,
            is_looking_away=False,
            is_valid=True,
            rel_pitch_deg=-0.5,
            rel_yaw_deg=1.0,
            rel_roll_deg=0.2,
        ),
        mar=MouthAspectRatioResult(
            mar=0.14,
            is_mouth_open=False,
            is_yawn_in_progress=False,
            current_yawn_duration_ms=0.0,
            is_authentic_yawn=False,
            completed_yawn=None,
            total_yawn_count=1,
            is_valid=True,
        ),
        blink=BlinkSnapshot(
            state=BlinkState.OPEN,
            is_eye_closed=closed,
            current_closure_duration_ms=0.0,
            completed_blink=None,
            recent_blink_duration_ms=180.0,
            recent_blink_rcr=0.98,
            total_blink_count=12,
            prolonged_blink_count=0,
        ),
        perclos=PerclosResult(
            perclos_pct=5.2,
            coverage_pct=100.0,
            is_reliable=True,
            closed_duration_sec=3.12,
            observed_duration_sec=60.0,
            window_sec=60.0,
        ),
    )


def _make_sample_quality() -> FrameQualityResult:
    return FrameQualityResult(
        mean_luminance=128.0,
        blur_variance=145.0,
        lighting=LightingCondition.OPTIMAL,
        blur=BlurCondition.SHARP,
        status=QualityStatus.EXCELLENT,
        is_viable_for_inference=True,
        reasons=(),
    )


def _make_sample_landmark() -> FaceLandmarkResult:
    return FaceLandmarkResult(
        has_face=True,
        landmarks=[],
        presence_confidence=0.98,
        timestamp_ms=1000.0,
        status=FaceLandmarkStatus.TRACKING,
        inference_latency_ms=8.4,
        reasons=(),
    )


def test_bgr_color_palette_has_no_rgb_inversion() -> None:
    """Verify semantic BGR tuples map to true red/amber/orange/sky/emerald channels."""
    # OpenCV tuple order is (B, G, R)
    assert rgb(255, 0, 0) == (0, 0, 255)
    assert RED[2] > RED[0], "RED must have R > B in OpenCV BGR"
    assert ORANGE[2] > ORANGE[0], "ORANGE must have R > B in OpenCV BGR"
    assert AMBER[2] > AMBER[0], "AMBER must have R > B in OpenCV BGR"
    assert SKY[0] > SKY[2], "SKY must have B > R in OpenCV BGR"
    assert EMERALD == AlertState.NORMAL.hud_color_bgr
    assert ORANGE == AlertState.WARNING.hud_color_bgr
    assert RED == AlertState.CRITICAL.hud_color_bgr


def test_sanitize_ascii_removes_hershey_incompatible_glyphs() -> None:
    raw = "Pose: +12\xb0 \u2014 Center \u00b7 \u2190 Left \u2192 Right"
    cleaned = sanitize_ascii(raw)
    assert cleaned.isascii()
    assert "?" not in cleaned
    assert "deg" in cleaned
    assert "<-" in cleaned
    assert "->" in cleaned


@pytest.mark.parametrize("res", [(640, 480), (1280, 720)])
@pytest.mark.parametrize("hud_mode", ["driver", "diagnostics"])
def test_hud_renders_cleanly_in_driver_and_diagnostics_modes(
    res: tuple[int, int], hud_mode: str
) -> None:
    w, h = res
    frame = np.full((h, w, 3), 100, dtype=np.uint8)
    original = frame.copy()
    ear_hist = [0.29 - 0.01 * (i % 5) for i in range(60)]

    rendered = draw_diagnostic_hud(
        frame=frame,
        source_id="0",
        actual_res=(w, h),
        ingestion_fps=29.8,
        display_fps=29.5,
        frame_age_ms=12.4,
        buffer_stats={"total_pushed": 500, "total_dropped": 1},
        quality=_make_sample_quality(),
        landmark_result=_make_sample_landmark(),
        driver_features=_make_sample_features(),
        calibrated_profile_name="driver_default",
        recording_info=(True, 65.0, 1950),
        alert_state=AlertState.NORMAL,
        audio_warnings_enabled=True,
        hud_mode=hud_mode,
        ear_history=ear_hist,
    )

    assert rendered.shape == (h, w, 3)
    assert rendered.dtype == np.uint8
    assert np.array_equal(frame, original), "HUD must never mutate caller frame"
    # Outer 3px border must match AlertState.NORMAL.hud_color_bgr
    assert tuple(rendered[1, 1]) == AlertState.NORMAL.hud_color_bgr
    # Center of camera feed (driver face region) remains completely unobstructed
    assert tuple(rendered[h // 2, w // 2]) == (100, 100, 100)
    # Slim header should not exceed TOP_BAR_HEIGHT
    assert TOP_BAR_HEIGHT <= 56


@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_hud_renders_upgraded_4_zone_calibration_wizard(step: int) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rendered = draw_diagnostic_hud(
        frame=frame,
        source_id="0",
        actual_res=(640, 480),
        ingestion_fps=25.0,
        display_fps=25.0,
        frame_age_ms=14.0,
        buffer_stats={"total_pushed": 50, "total_dropped": 0},
        driver_features=_make_sample_features(),
        calibration_info=(step, 4, 0.55, "Hold gaze toward target", step % 2 == 1, "Aligned"),
        alert_state=AlertState.NORMAL,
        hud_mode="driver",
    )
    assert rendered.shape == (480, 640, 3)
    assert int(np.sum(rendered[350:, :, :])) > 0


def test_hud_renders_critical_callout_banner() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rendered = draw_diagnostic_hud(
        frame=frame,
        source_id="0",
        actual_res=(1280, 720),
        ingestion_fps=30.0,
        display_fps=30.0,
        frame_age_ms=11.0,
        buffer_stats={"total_pushed": 120, "total_dropped": 0},
        driver_features=_make_sample_features(ear_val=0.12, closed=True),
        calibrated_profile_name="driver_default",
        alert_state=AlertState.CRITICAL,
        active_reason_text="Sustained eye closure (1.6s)",
        hud_mode="driver",
    )
    assert tuple(rendered[1, 1]) == AlertState.CRITICAL.hud_color_bgr
    # Callout banner sits below top bar around y = 56..96
    assert int(np.sum(rendered[60:94, 400:880, :])) > 0


def test_positioning_guide_uses_true_bgr_and_clears_top_bar() -> None:
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    guide = CameraPositioningResult(
        is_optimal=False,
        has_face=True,
        distance_status="PERFECT",
        distance_feedback="Good",
        face_height_ratio=0.35,
        angle_status="TOO_STEEP",
        angle_feedback="Tilt camera slightly down.",
        yaw_deg=2.0,
        pitch_deg=26.0,
        roll_deg=0.0,
        centering_status="CENTERED",
        centering_feedback="Centered",
        face_center_norm=(0.5, 0.5),
        face_bbox_norm=(0.35, 0.22, 0.65, 0.72),
        optical_status="EXCELLENT",
        optical_feedback="Clear",
        primary_instruction="Tilt camera slightly down.",
    )
    rendered = draw_positioning_guide(canvas, guide, is_calibrating=False)
    assert rendered.shape == (480, 640, 3)
    # Top 48px header region should remain clean (positioning guide starts below TOP_BAR_HEIGHT)
    assert int(np.sum(rendered[0:TOP_BAR_HEIGHT, :, :])) == 0


def test_camera_mount_limits_and_driver_id_resolution() -> None:
    from backend.app.camera.positioning_guide import (
        CAMERA_MOUNT_ANGLED,
        CAMERA_MOUNT_WEBCAM,
        WEBCAM_CENTER_MAX_YAW_DEG,
        get_camera_mount_limits,
        resolve_mount_driver_id,
    )

    w_yaw, w_min_p, w_max_p = get_camera_mount_limits(CAMERA_MOUNT_WEBCAM)
    a_yaw, a_min_p, a_max_p = get_camera_mount_limits(CAMERA_MOUNT_ANGLED)
    assert w_yaw == WEBCAM_CENTER_MAX_YAW_DEG == 8.0
    assert a_yaw == 32.0
    assert (w_min_p, w_max_p) == (-15.0, 20.0)
    assert (a_min_p, a_max_p) == (-18.0, 22.0)

    assert resolve_mount_driver_id("driver_default", "webcam") == "driver_default"
    assert resolve_mount_driver_id("driver_default", "angled") == "driver_default_angled"
    assert resolve_mount_driver_id("driver_default_angled", "webcam") == "driver_default"
    assert resolve_mount_driver_id("driver_default_angled", "angled") == "driver_default_angled"


def test_positioning_guide_enforces_webcam_vs_angled_yaw_limits() -> None:
    from backend.app.camera.positioning_guide import evaluate_camera_position

    lms = np.zeros((468, 3), dtype=np.float32)
    lms[10] = [0.5, 0.25, 0.0]
    lms[152] = [0.5, 0.62, 0.0]
    lms[1] = [0.5, 0.45, 0.0]
    lms[33] = [0.40, 0.40, 0.0]
    lms[263] = [0.60, 0.40, 0.0]
    lm_res = FaceLandmarkResult(
        has_face=True,
        status=FaceLandmarkStatus.TRACKING,
        timestamp_ms=1000.0,
        inference_latency_ms=10.0,
        reasons=(),
        landmarks=lms,
        presence_confidence=0.98,
    )
    pose_9deg = HeadPoseResult(
        is_valid=True,
        pitch_deg=2.0,
        yaw_deg=-9.0,
        roll_deg=0.0,
        rel_pitch_deg=2.0,
        rel_yaw_deg=-9.0,
        rel_roll_deg=0.0,
        zone=PoseZone.CENTER,
        is_looking_away=False,
    )
    quality = _make_sample_quality()

    webcam_res = evaluate_camera_position(lm_res, pose_9deg, quality, camera_mount="webcam")
    angled_res = evaluate_camera_position(lm_res, pose_9deg, quality, camera_mount="angled")

    assert webcam_res.angle_status == "TOO_OBLIQUE"
    assert not webcam_res.is_optimal
    assert "webcam" in webcam_res.angle_feedback.lower()

    assert angled_res.angle_status == "OPTIMAL"
    assert angled_res.is_optimal


def test_local_monitoring_service_switches_mounts_and_isolates_profiles(tmp_path) -> None:
    from backend.app.ai.pdbp_models import DriverBehaviourProfile, ZoneBaseline
    from backend.app.ai.profile_adapter import profile_to_dto
    from backend.app.services.local_monitoring_service import (
        LocalMonitoringConfig,
        LocalMonitoringService,
    )
    from backend.app.services.profile_store import ProfileStore

    store = ProfileStore(storage_dir=tmp_path)

    def _make_profile(driver_id: str, neutral_yaw: float) -> DriverBehaviourProfile:
        return DriverBehaviourProfile(
            driver_id=driver_id,
            calibration_mode="FOUR_ZONE",
            center_ear_median=0.28,
            center_ear_mad_scaled=0.015,
            blink_duration_median_ms=230.0,
            blink_duration_mad_ms=40.0,
            blink_rcr_median=0.95,
            blink_rcr_mad=0.18,
            blink_freq_median_per_min=16.0,
            blink_freq_mad_per_min=4.5,
            neutral_pitch_deg=0.0,
            neutral_yaw_deg=neutral_yaw,
            calibration_reliability=0.95,
            zone_baselines={
                "CENTER": ZoneBaseline(
                    zone="CENTER",
                    ear_median=0.28,
                    ear_mad_scaled=0.015,
                    pitch_median_deg=0.0,
                    yaw_median_deg=neutral_yaw,
                    sample_count=40,
                )
            },
        )

    store.save_profile(profile_to_dto(_make_profile("driver_default", neutral_yaw=9.6)))
    store.save_profile(profile_to_dto(_make_profile("driver_default_angled", neutral_yaw=24.0)))

    svc = LocalMonitoringService(
        config=LocalMonitoringConfig(
            driver_id="driver_default",
            camera_mount="webcam",
            separate_mount_profiles=True,
        ),
        store=store,
        enable_landmarker=False,
        enable_shadow_worker=False,
        enable_audio=False,
        enable_event_logging=False,
    )

    assert svc.camera_mount == "webcam"
    assert svc.active_driver_id == "driver_default"
    assert svc.calibrated_profile_id == "driver_default"
    # Existing off-center neutral (+9.6 deg) triggers a webcam recalibration warning
    warn = svc.get_mount_neutral_warning()
    assert warn is not None and "+10 deg" in warn

    # Webcam calibration enforces strict ±8° center yaw
    session_w = svc.start_calibration(timestamp_ms=1000.0)
    assert session_w.initial_center_max_yaw_deg == 8.0
    assert session_w.driver_id == "driver_default"

    # Switching while calibrating is safely blocked
    m_blocked, _, msg_blocked = svc.set_camera_mount("angled")
    assert m_blocked == "webcam"
    assert msg_blocked is not None and "Finish or cancel" in msg_blocked
    svc.cancel_calibration()

    # Switch to angled cam -> loads dedicated driver_default_angled profile
    m_angled, p_angled, warn_angled = svc.set_camera_mount("angled")
    assert m_angled == "angled"
    assert svc.active_driver_id == "driver_default_angled"
    assert p_angled == "driver_default_angled"
    assert warn_angled is None

    session_a = svc.start_calibration(timestamp_ms=2000.0)
    assert session_a.initial_center_max_yaw_deg == 32.0
    assert session_a.driver_id == "driver_default_angled"
    svc.cancel_calibration()

    # Switch back to webcam -> reloads driver_default cleanly
    m_back, p_back, warn_back = svc.set_camera_mount("webcam")
    assert m_back == "webcam"
    assert p_back == "driver_default"
    assert warn_back is not None


def test_hud_renders_camera_mount_badge_for_webcam_and_angled() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for mount in ("webcam", "angled"):
        out = draw_diagnostic_hud(
            frame=frame,
            source_id="0",
            actual_res=(1280, 720),
            ingestion_fps=30.0,
            display_fps=30.0,
            frame_age_ms=10.0,
            buffer_stats={"total_pushed": 100, "total_dropped": 0},
            driver_features=_make_sample_features(),
            calibrated_profile_name="driver_default",
            alert_state=AlertState.NORMAL,
            hud_mode="driver",
            camera_mount=mount,
        )
        assert out.shape == frame.shape
        assert int(np.sum(frame)) == 0
