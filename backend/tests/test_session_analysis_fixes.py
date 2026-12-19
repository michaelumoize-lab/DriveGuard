"""
Regression tests from recording session_20261205_190635 (alert driver, desk webcam ~16 fps):
  - PROLONGED_BLINK fired on 3 long blinks out of ~14 (absolute count, microsleeps double-counted).
  - CENTER/DASHBOARD flicker: fixed -6 deg boundary while the driver's calibrated dashboard
    glance was ~-23 deg relative.
"""

from __future__ import annotations

from backend.app.features.head_pose import (
    DEFAULT_DASHBOARD_PITCH_DEG,
    PoseZone,
    classify_pose_zone,
    personal_dashboard_pitch_boundary,
)
from backend.app.intelligence.decision_engine import DecisionEngine
from backend.app.intelligence.reason_codes import DrowsinessState
from backend.tests.test_alert_continuity_phase6 import make_conf, make_metrics


def _blinks(total: int, prolonged_only: int, prolonged_incl_microsleep: int, mean_ms: float = 430.0):
    eng = DecisionEngine()
    m = make_metrics(timestamp_ms=1000.0, is_eye_closed=False)
    m = m.__class__(
        **{
            **m.__dict__,
            "blink_count_60s": total,
            "prolonged_only_count_60s": prolonged_only,
            "prolonged_blink_count_60s": prolonged_incl_microsleep,
            "mean_blink_duration_ms_60s": mean_ms,
        }
    )
    return eng.evaluate(m, make_conf(True)).state


def test_prolonged_rule_needs_meaningful_fraction() -> None:
    # Recorded case: 3 prolonged of 14 blinks (21 %), mean 434 ms -> no WARNING
    assert _blinks(14, 3, 3) != DrowsinessState.DROWSINESS_WARNING
    # Sluggish pattern: 4 of 10 (40 %) -> WARNING
    assert _blinks(10, 4, 4) == DrowsinessState.DROWSINESS_WARNING
    # Fraction alone is not enough: 2 of 4
    assert _blinks(4, 2, 2) != DrowsinessState.DROWSINESS_WARNING


def test_microsleep_candidates_not_double_counted() -> None:
    # 2 prolonged + 1 microsleep candidate (already handled by closure rules) of 8 blinks
    assert _blinks(8, 2, 3) != DrowsinessState.DROWSINESS_WARNING


def test_mean_duration_path_still_fires() -> None:
    assert _blinks(6, 0, 0, mean_ms=560.0) == DrowsinessState.DROWSINESS_WARNING


def test_personal_dashboard_boundary() -> None:
    # Recorded profile: CENTER 12.1 deg, DASHBOARD -10.68 deg (79 samples) -> midpoint -11.4
    assert abs(personal_dashboard_pitch_boundary(12.1, -10.68, 79) - (-11.39)) < 0.01
    # Clamped to -14 for very deep glances
    assert personal_dashboard_pitch_boundary(0.0, -40.0, 50) == -14.0
    # Fallbacks: no samples (fabricated baseline), shallow glance, missing data
    assert personal_dashboard_pitch_boundary(12.1, 2.1, 0) == DEFAULT_DASHBOARD_PITCH_DEG
    assert personal_dashboard_pitch_boundary(0.0, -7.0, 50) == DEFAULT_DASHBOARD_PITCH_DEG
    assert personal_dashboard_pitch_boundary(None, -20.0, 50) == DEFAULT_DASHBOARD_PITCH_DEG


def test_dashboard_classification_uses_boundary_and_hysteresis() -> None:
    b = -11.4
    # Desk posture drifts ~-5..-9 deg: stays CENTER with the personal boundary
    assert classify_pose_zone(-8.0, 0.0, dashboard_pitch_deg=b) == PoseZone.CENTER
    assert classify_pose_zone(-8.0, 0.0) == PoseZone.DASHBOARD  # old fixed -6 boundary
    assert classify_pose_zone(-12.0, 0.0, dashboard_pitch_deg=b) == PoseZone.DASHBOARD
    # Hysteresis: once in DASHBOARD, stays until pitch rises above b + 2.5
    assert (
        classify_pose_zone(
            -9.5, 0.0, current_zone=PoseZone.DASHBOARD, dashboard_pitch_deg=b, dashboard_hysteresis_deg=2.5
        )
        == PoseZone.DASHBOARD
    )
    assert (
        classify_pose_zone(
            -8.5, 0.0, current_zone=PoseZone.DASHBOARD, dashboard_pitch_deg=b, dashboard_hysteresis_deg=2.5
        )
        == PoseZone.CENTER
    )


def _mean(total: int, mean_all: float, short_n, short_mean):
    eng = DecisionEngine()
    m = make_metrics(timestamp_ms=1000.0, is_eye_closed=False)
    m = m.__class__(
        **{
            **m.__dict__,
            "blink_count_60s": total,
            "mean_blink_duration_ms_60s": mean_all,
            "prolonged_only_count_60s": 0,
            "prolonged_blink_count_60s": 1,
            "blink_count_excl_microsleep_60s": short_n,
            "mean_blink_duration_excl_microsleep_ms_60s": short_mean,
        }
    )
    return eng.evaluate(m, make_conf(True)).state


def test_single_microsleep_does_not_hold_warning_via_mean() -> None:
    # session_20261205_201751: 9 blinks incl. one 3.7 s closure -> all-blink mean 601 ms,
    # the other 8 average ~215 ms. Driver awake, PERCLOS 1 % -> must not stay at WARNING.
    assert _mean(9, 601.0, 8, 215.0) != DrowsinessState.DROWSINESS_WARNING
    # Genuinely slow ordinary blinks still trigger the mean path
    assert _mean(6, 560.0, 6, 560.0) == DrowsinessState.DROWSINESS_WARNING
