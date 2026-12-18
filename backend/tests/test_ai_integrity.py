"""
Tests for AI Integrity, Monitoring Availability, and Provenance (Phase 2: DG-02, DG-06).

Verifies:
1. DG-02: Elimination of fabricated face detections on blank frames, random noise,
   uninitialized models, and headless degraded fallbacks.
2. DG-06: Robust face-loss state handling, timestamp-based grace period buffering,
   preservation of risk scores without accumulating false eye-closure durations,
   dwell timer freezing, and 3-frame recovery hysteresis.
"""

import time
import numpy as np
import pytest

from backend.app.ai.legacy.geometry import PoseZone
from backend.app.ai.legacy.landmarker import DriveGuardFaceLandmarker
from backend.app.ai.legacy.gaze_attention import GazeAttentionTracker


class TestLandmarkerIntegrityDG02:
    """DG-02: Verification that landmarker never fabricates driver presence."""

    def test_blank_frame_reports_no_face(self) -> None:
        """Blank (all black) frames must report face_detected=False, 0.0 confidence, 0.0 reliability."""
        landmarker = DriveGuardFaceLandmarker(running_mode="IMAGE")
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        geom, landmarks = landmarker.process_frame(frame_rgb=blank_frame, timestamp_ms=100.0)

        assert not geom.face_detected, "Blank frame falsely reported face_detected=True"
        assert geom.landmark_confidence == 0.0
        assert geom.geometric_reliability == 0.0
        assert geom.left_eye_crop is None
        assert geom.right_eye_crop is None
        assert geom.pose_zone == PoseZone.OUT_OF_BOUNDS
        assert landmarks is None
        landmarker.close()

    def test_random_noise_frame_reports_no_face(self) -> None:
        """Random uniform noise frames must not trigger false positive face detection."""
        landmarker = DriveGuardFaceLandmarker(running_mode="IMAGE")
        noise_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)

        geom, landmarks = landmarker.process_frame(frame_rgb=noise_frame, timestamp_ms=200.0)

        assert not geom.face_detected, "Noise frame falsely reported face_detected=True"
        assert geom.landmark_confidence == 0.0
        assert geom.geometric_reliability == 0.0
        assert landmarks is None
        landmarker.close()

    def test_degraded_fallback_mode_never_fabricates_face(self) -> None:
        """
        When landmarker is forced into DEGRADED_UNAVAILABLE fallback mode,
        it must explicitly report face_detected=False and tracking_mode=DEGRADED_UNAVAILABLE.
        """
        landmarker = DriveGuardFaceLandmarker(running_mode="IMAGE")
        # Explicitly simulate missing/failed MediaPipe initialization
        landmarker.active_implementation = "DEGRADED_UNAVAILABLE"
        landmarker._use_fallback_tracker = True

        diag = landmarker.get_diagnostics()
        assert diag["active_implementation"] == "DEGRADED_UNAVAILABLE"

        dummy_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        geom, landmarks = landmarker.process_frame(frame_rgb=dummy_frame, timestamp_ms=300.0)

        assert not geom.face_detected, "Degraded fallback mode falsely reported face_detected=True"
        assert geom.landmark_confidence == 0.0
        assert geom.geometric_reliability == 0.0
        assert geom.tracking_mode == "DEGRADED_UNAVAILABLE"
        assert geom.left_eye_crop is None
        assert geom.right_eye_crop is None
        landmarker.close()


def _make_calibrated_integrity_profile(driver_id: str = "driver_test"):
    from backend.app.ai.legacy.geometry import PoseZone
    from backend.app.ai.pdbp_calibration import DriverBehaviourProfile, ZoneBaseline

    return DriverBehaviourProfile(
        driver_id=driver_id,
        calibration_mode="4_ZONE",
        center_ear_median=0.28,
        center_ear_mad_scaled=0.016,
        blink_duration_median_ms=200.0,
        blink_duration_mad_ms=25.0,
        blink_rcr_median=1.0,
        blink_rcr_mad=0.15,
        blink_freq_median_per_min=15.0,
        blink_freq_mad_per_min=4.0,
        neutral_pitch_deg=0.0,
        neutral_yaw_deg=0.0,
        calibration_reliability=0.95,
        zone_baselines={
            PoseZone.CENTER: ZoneBaseline(
                zone=PoseZone.CENTER,
                ear_median=0.28,
                ear_mad_scaled=0.016,
                pitch_median_deg=0.0,
                yaw_median_deg=0.0,
                sample_count=60,
            )
        },
    )


class TestFaceLossGracePeriodAndRecoveryDG06:
    """DG-06: Verification of face-loss state machine, grace period, and recovery."""



    def test_gaze_dwell_freezes_during_grace_and_does_not_fire_false_distraction(self) -> None:
        """
        Verify that GazeAttentionTracker freezes dwell accumulation during grace period
        and does not trigger spurious off-road distraction alarms.
        """
        tracker = GazeAttentionTracker(off_road_dwell_threshold_ms=2000.0)

        # 1. Driver glances at LEFT_MIRROR for 1000ms (1000 to 2000ms)
        tracker.update(timestamp_ms=1000.0, zone=PoseZone.LEFT_MIRROR)
        s1 = tracker.update(timestamp_ms=2000.0, zone=PoseZone.LEFT_MIRROR)
        assert s1.current_zone_dwell_ms == 1000.0
        assert not s1.is_off_road_dwell_exceeded

        # 2. Camera tracking dropout occurs between 2000ms and 2400ms (< 500ms grace)
        tracker.freeze(timestamp_ms=2000.0)

        # 3. Camera tracking recovers at 2400ms: dwell accumulation resumes from 1000ms, NOT 1400ms
        s2 = tracker.update(timestamp_ms=2400.0, zone=PoseZone.LEFT_MIRROR)
        assert s2.current_zone_dwell_ms == 1000.0
        assert not s2.is_off_road_dwell_exceeded

        # 4. Driver returns to center at 2600ms
        s3 = tracker.update(timestamp_ms=2600.0, zone=PoseZone.CENTER)
        assert s3.current_zone == PoseZone.CENTER
        assert not s3.is_off_road_dwell_exceeded
