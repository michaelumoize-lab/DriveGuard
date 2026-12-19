"""
Regression tests for review fixes, step 3 (calibration):
  #11 time-based calibration steps + open-eye sample filtering (blink frames excluded)
  #12 blinks measured during initial calibration; defaults flagged when none measured
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import pytest

from backend.app.ai.pdbp_calibration import (
    RECOMMENDED_MIN_COLLECTION_SEC,
    GuidedCalibrationSession,
    filter_open_eye_samples,
)
from backend.app.features.head_pose import PoseZone

FPS_DT_MS = 33.3
OPEN = 0.30


def _blinking_ear(period_ms: float = 3000.0, blink_ms: float = 165.0, closed: float = 0.07) -> Callable[[float], float]:
    """Open EAR with a triangular blink every `period_ms`."""

    def fn(t: float) -> float:
        phase = t % period_ms
        if phase >= blink_ms:
            return OPEN
        half = blink_ms / 2.0
        depth = 1.0 - abs(phase - half) / half  # 0 -> 1 -> 0
        return OPEN - depth * (OPEN - closed)

    return fn


def _run_session(
    session: GuidedCalibrationSession,
    ear_fn: Callable[[float], float],
    max_sec: float = 120.0,
) -> Tuple[Optional[object], List[Tuple[float, str]]]:
    """Drive a 4-zone session with poses matching the current step. Returns (profile, step log)."""
    session.start(timestamp_ms=0.0)
    t = 0.0
    log: List[Tuple[float, str]] = []
    last_zone = None
    while t < max_sec * 1000.0 and session.is_running:
        zone = session.current_step.zone
        if zone != last_zone:
            log.append((t, zone.value))
            last_zone = zone
        yaw, pitch = {
            PoseZone.CENTER: (0.0, 0.0),
            PoseZone.LEFT_MIRROR: (24.0, 0.0),
            PoseZone.RIGHT_MIRROR: (-24.0, 0.0),
            PoseZone.DASHBOARD: (0.0, -14.0),
        }[zone]
        ear = ear_fn(t) if zone == PoseZone.CENTER else OPEN * 0.95
        prof = session.ingest_frame(
            timestamp_ms=t,
            face_detected=True,
            geometric_reliability=0.9,
            ear_value=ear,
            pitch_deg=pitch,
            yaw_deg=yaw,
            is_eye_currently_closed=None,  # uncalibrated: eye state unknown
            left_ear=ear,
            right_ear=ear,
            landmark_confidence=0.9,
        )
        if prof is not None:
            return prof, log
        t += FPS_DT_MS
    return None, log


# ---------------- #11 ----------------


def test_fix11_time_based_steps_collect_twenty_seconds_center() -> None:
    session = GuidedCalibrationSession(
        driver_id="t",
        four_zone_mode=True,
        step_duration_sec=6.0,
        min_collection_sec_by_zone=RECOMMENDED_MIN_COLLECTION_SEC,
    )
    profile, log = _run_session(session, lambda t: OPEN)
    assert profile is not None, session.rejection_reason
    zones = [z for _, z in log]
    assert zones == ["CENTER", "LEFT_MIRROR", "RIGHT_MIRROR", "DASHBOARD"]
    center_end_ms = log[1][0]
    assert 19_500.0 <= center_end_ms <= 23_000.0  # ~20 s of steady data, not ~1.5 s
    center = profile.zone_baselines["CENTER"]
    assert center.sample_count >= 450
    mirror_ms = log[2][0] - log[1][0]
    assert 6_500.0 <= mirror_ms <= 8_500.0  # 2 s grace + ~5 s collection


def test_fix11_legacy_sample_count_mode_unchanged() -> None:
    session = GuidedCalibrationSession(driver_id="t", four_zone_mode=True, step_duration_sec=6.0)
    profile, log = _run_session(session, lambda t: OPEN)
    assert profile is not None
    assert log[1][0] < 2_500.0  # legacy: ~45 samples


def test_fix11_blink_frames_do_not_skew_open_baseline() -> None:
    session = GuidedCalibrationSession(
        driver_id="t",
        four_zone_mode=True,
        step_duration_sec=6.0,
        min_collection_sec_by_zone=RECOMMENDED_MIN_COLLECTION_SEC,
    )
    profile, _ = _run_session(session, _blinking_ear(period_ms=2000.0, blink_ms=200.0))
    assert profile is not None
    center = profile.zone_baselines["CENTER"]
    assert center.ear_median == pytest.approx(OPEN, abs=0.003)
    assert center.ear_mad_scaled == pytest.approx(0.015, abs=0.002)  # floor: blink frames excluded


def test_fix11_filter_open_eye_samples_drops_blinks_and_outliers() -> None:
    vals = [0.30] * 40 + [0.10, 0.15, 0.22, 0.45]
    kept = [vals[i] for i in filter_open_eye_samples(vals)]
    assert kept == [0.30] * 40


# ---------------- #12 ----------------


def test_fix12_blinks_measured_during_initial_calibration() -> None:
    session = GuidedCalibrationSession(
        driver_id="t",
        four_zone_mode=True,
        step_duration_sec=6.0,
        min_collection_sec_by_zone=RECOMMENDED_MIN_COLLECTION_SEC,
    )
    profile, _ = _run_session(session, _blinking_ear(period_ms=3000.0, blink_ms=165.0))
    assert profile is not None
    assert profile.temporal_blinks_sampled >= 5
    assert profile.blink_freq_median_per_min == pytest.approx(20.0, abs=3.0)
    assert 80.0 <= profile.blink_duration_median_ms <= 200.0
    assert profile.blink_amplitude_median > 0.15
    assert profile.blink_rcr_median == pytest.approx(0.95)  # not measurable here -> default
    assert 0.0 <= profile.baseline_perclos_pct < 4.0  # measured P80 time, not 16 x 235 ms
    assert not any(w.startswith("BLINK_BASELINE_DEFAULTS") for w in session.quality_warnings)


def test_fix12_no_blinks_flags_defaults() -> None:
    session = GuidedCalibrationSession(
        driver_id="t",
        four_zone_mode=True,
        step_duration_sec=6.0,
        min_collection_sec_by_zone=RECOMMENDED_MIN_COLLECTION_SEC,
    )
    profile, _ = _run_session(session, lambda t: OPEN)
    assert profile is not None
    assert profile.temporal_blinks_sampled == 0
    assert any(w.startswith("BLINK_BASELINE_DEFAULTS") for w in session.quality_warnings)
