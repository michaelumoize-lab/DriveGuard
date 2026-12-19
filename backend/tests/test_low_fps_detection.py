"""
Detection at low frame rates: look-away, head-down, PERCLOS and yawn rules must fire below ~4 FPS.

Frames 250-1500 ms apart are a slow camera: if the driver is in the same posture on both sides of
the gap, the time between counts. A longer gap is a camera freeze and restarts the timers.
"""

from __future__ import annotations

import dataclasses

import pytest

from backend.app.features.head_pose import PoseZone
from backend.app.features.perclos import PerclosCalculator
from backend.app.intelligence.decision_engine import DecisionEngine
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState, ReasonCode
from backend.app.intelligence.temporal_analyzer import TemporalAnalyzer
from backend.tests.test_recovery_cooldown_alignment import make_test_confidence, make_test_metrics
from backend.tests.test_temporal_sampling_gap import make_features

SLOW_RATES = [3.0, 2.0, 1.0]


def _look_away_alert_ms(fps: float) -> float:
    """Milliseconds of looking away before the engine leaves NORMAL."""
    analyzer, engine = TemporalAnalyzer(), DecisionEngine()
    confidence = make_test_confidence()
    ts = 0.0
    while ts <= 10_000.0:
        metrics = analyzer.update(make_features(ts, zone=PoseZone.OUT_OF_BOUNDS))
        if engine.evaluate(metrics, confidence).state != DrowsinessState.NORMAL:
            return ts
        ts += 1000.0 / fps
    pytest.fail(f"look-away alert never fired at {fps} FPS")


@pytest.mark.parametrize("fps", SLOW_RATES)
def test_look_away_alert_is_at_most_one_frame_late(fps: float) -> None:
    full_rate_ms = _look_away_alert_ms(30.0)
    slow_ms = _look_away_alert_ms(fps)
    assert full_rate_ms - 1e-6 <= slow_ms <= full_rate_ms + 1000.0 / fps


def test_glance_back_to_the_road_restarts_dwell() -> None:
    analyzer = TemporalAnalyzer()
    analyzer.update(make_features(0.0, zone=PoseZone.OUT_OF_BOUNDS))
    assert analyzer.update(make_features(500.0, zone=PoseZone.OUT_OF_BOUNDS)).active_off_road_dwell_ms == 500.0
    assert analyzer.update(make_features(1000.0)).active_off_road_dwell_ms == 0.0
    assert analyzer.update(make_features(1500.0, zone=PoseZone.OUT_OF_BOUNDS)).active_off_road_dwell_ms == 0.0


def test_freeze_restarts_dwell() -> None:
    analyzer = TemporalAnalyzer()
    analyzer.update(make_features(0.0, zone=PoseZone.OUT_OF_BOUNDS))
    analyzer.update(make_features(1000.0, zone=PoseZone.OUT_OF_BOUNDS))
    assert analyzer.update(make_features(2501.0, zone=PoseZone.OUT_OF_BOUNDS)).active_off_road_dwell_ms == 0.0


@pytest.mark.parametrize("fps", SLOW_RATES)
def test_perclos_is_reliable_and_accurate_at_low_fps(fps: float) -> None:
    """Eyes closed 2 s in every 10 s is a 20 % PERCLOS at any frame rate."""
    perclos = PerclosCalculator()
    ts = 0.0
    while ts <= 60_000.0:
        result = perclos.update(ts, is_closed=(ts % 10_000.0) < 2000.0)
        ts += 1000.0 / fps
    assert result.is_reliable
    assert result.perclos_pct == pytest.approx(20.0, abs=3.0)


def test_low_frame_rate_is_reported_and_one_hiccup_is_not() -> None:
    analyzer = TemporalAnalyzer()
    ts = 0.0
    for step in [100.0] * 5 + [800.0] + [100.0] * 5:
        ts += step
        assert not analyzer.update(make_features(ts)).is_low_frame_rate
    for _ in range(3):
        ts += 500.0
        metrics = analyzer.update(make_features(ts))
    assert metrics.is_low_frame_rate and metrics.frame_interval_ms == 500.0


def test_low_frame_rate_is_degraded_not_normal() -> None:
    metrics = dataclasses.replace(
        make_test_metrics(1000.0), is_eye_closed=False, is_low_frame_rate=True, frame_interval_ms=500.0
    )
    result = DecisionEngine().evaluate(metrics, make_test_confidence())
    assert result.operational_state == OperationalState.DEGRADED
    assert result.primary_reason is not None
    assert result.primary_reason.code == ReasonCode.LOW_FRAME_RATE


def test_head_down_with_open_eyes_is_not_called_a_slump_when_blink_timing_fails() -> None:
    confidence = dataclasses.replace(
        make_test_confidence(), is_ocular_available=False, is_head_pose_available=True
    )
    looking_down = dataclasses.replace(make_test_metrics(3000.0), downward_dwell_ms=2500.0)
    open_eyes = dataclasses.replace(looking_down, is_eye_closed=False)
    unseen_eyes = dataclasses.replace(looking_down, is_eye_closed=None)
    assert DecisionEngine().evaluate(open_eyes, confidence).state == DrowsinessState.NORMAL
    assert DecisionEngine().evaluate(unseen_eyes, confidence).state == DrowsinessState.ATTENTION
