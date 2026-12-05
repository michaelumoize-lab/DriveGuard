"""
Regression tests for review fix #10: PERCLOS uses a true P80 line (eye >= 80 % closed),
while blink / microsleep closure keeps the existing (earlier) closure threshold.
"""

from __future__ import annotations

import dataclasses

import pytest

from backend.app.features.feature_extractor import DriverFeatureExtractor
from backend.app.features.profile_validation import (
    POPULATION_CLOSED_FRACTION,
    compute_perclos_p80_threshold,
    estimate_closed_fraction,
)

from backend.tests.test_pdbp_pipeline_integration_phase7 import (
    build_synthetic_landmarks,
    make_landmark_result,
    make_mock_profile,
)

CENTER_OPEN = 0.30


def test_p80_formula_population_default() -> None:
    # 0.30 * (1 - 0.8 * 0.75) = 0.12
    assert compute_perclos_p80_threshold(0.30, closure_threshold=0.23) == pytest.approx(0.12)
    assert POPULATION_CLOSED_FRACTION == 0.75


def test_p80_never_above_closure_threshold() -> None:
    assert compute_perclos_p80_threshold(0.30, closure_threshold=0.10) == pytest.approx(0.10)


def test_closed_fraction_uses_measured_amplitude_only_with_enough_blinks() -> None:
    assert estimate_closed_fraction(0.24, 6, 0.30) == pytest.approx(0.80)
    assert estimate_closed_fraction(0.24, 2, 0.30) == POPULATION_CLOSED_FRACTION
    assert estimate_closed_fraction(0.05, 6, 0.30) == pytest.approx(0.55)   # clamped low
    assert estimate_closed_fraction(0.40, 6, 0.30) == pytest.approx(0.90)   # clamped high


def _run(ear_val: float, frames: int = 40, **profile_overrides):
    profile = make_mock_profile(center_ear=CENTER_OPEN)
    if profile_overrides:
        profile = dataclasses.replace(profile, **profile_overrides)
    ext = DriverFeatureExtractor(profile=profile)
    feats = None
    t = 1000.0
    for i in range(frames):
        ear = CENTER_OPEN if i < 5 else ear_val
        lm = make_landmark_result(build_synthetic_landmarks(ear_val=ear), timestamp_ms=t)
        feats = ext.extract(lm, frame_width=1280, frame_height=720, is_mirrored=False)
        t += 33.3
    return ext, feats


def test_half_closed_eye_counts_as_closure_but_not_perclos() -> None:
    ext, feats = _run(0.17)
    assert ext.current_perclos_threshold == pytest.approx(0.12, abs=0.005)
    assert feats.ear.is_closed is True            # blink / microsleep path still sees closure
    assert feats.perclos.perclos_pct == pytest.approx(0.0, abs=0.01)


def test_fully_closed_eye_counts_for_perclos() -> None:
    _, feats = _run(0.08)
    assert feats.ear.is_closed is True
    assert feats.perclos.perclos_pct > 50.0


def test_measured_blink_amplitude_moves_p80_line() -> None:
    ext, _ = _run(0.30, blink_amplitude_median=0.24, temporal_blinks_sampled=8)
    # f = 0.24 / 0.30 = 0.80 -> 0.30 * (1 - 0.64) = 0.108
    assert ext.current_perclos_threshold == pytest.approx(0.108, abs=0.005)
