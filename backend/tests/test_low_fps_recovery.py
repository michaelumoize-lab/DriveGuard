"""
E6: alerts must be able to clear when the camera delivers fewer than ~4 frames per second.

Before the fix, any frame gap above max_sampling_gap_ms (250 ms) cancelled the recovery timers,
so below 4 FPS recovery restarted on every frame and a warning never cleared. Now:
- a gap above max_recovery_interruption_ms (1500 ms) is a camera freeze and still restarts recovery;
- a shorter gap is a slow camera: recovery continues but credits at most 250 ms per frame, so it is
  never faster (in wall-clock time) than at full frame rate.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

from backend.app.intelligence.decision_engine import DecisionEngine
from backend.app.intelligence.reason_codes import DrowsinessState
from backend.tests.test_recovery_cooldown_alignment import make_test_confidence, make_test_metrics

RECOVERY_CRITICAL_MS = 2000.0
RECOVERY_START_MS = 1000.0


def _open_eyes(ts_ms: float):
    return dataclasses.replace(make_test_metrics(ts_ms), is_eye_closed=False)


def _recover_at(frame_interval_ms: float, **engine_kwargs) -> Tuple[Optional[float], Optional[float]]:
    """
    Trigger CRITICAL_WARNING, then feed alert open-eye frames every `frame_interval_ms` from
    RECOVERY_START_MS. Returns (time the state reached NORMAL, time alert_active cleared),
    each measured from RECOVERY_START_MS, or None if it never happened within 30 s.
    """
    conf = make_test_confidence()
    engine = DecisionEngine(recovery_critical_ms=RECOVERY_CRITICAL_MS, **engine_kwargs)
    engine.evaluate(make_test_metrics(100.0, active_closure_ms=1600.0), conf)
    assert engine.current_state == DrowsinessState.CRITICAL_WARNING
    assert engine.alert_active

    normal_at: Optional[float] = None
    cleared_at: Optional[float] = None
    ts = RECOVERY_START_MS
    while ts <= RECOVERY_START_MS + 30_000.0:
        res = engine.evaluate(_open_eyes(ts), conf)
        if normal_at is None and res.state == DrowsinessState.NORMAL:
            normal_at = ts - RECOVERY_START_MS
        if cleared_at is None and not res.alert_active:
            cleared_at = ts - RECOVERY_START_MS
        if normal_at is not None and cleared_at is not None:
            break
        ts += frame_interval_ms
    return normal_at, cleared_at


def test_e6_old_rule_never_clears_below_4_fps() -> None:
    """Documents the bug: with the freeze limit at 250 ms (the old rule), 3 FPS never recovers."""
    normal_at, cleared_at = _recover_at(1000.0 / 3.0, max_recovery_interruption_ms=250.0)
    assert normal_at is None
    assert cleared_at is None


def test_e6_alert_clears_at_3_fps_and_2_fps() -> None:
    for fps in (3.0, 2.0):
        normal_at, cleared_at = _recover_at(1000.0 / fps)
        assert normal_at is not None, f"state never returned to NORMAL at {fps} FPS"
        assert cleared_at is not None, f"alert never cleared at {fps} FPS"


def test_e6_low_fps_recovery_is_never_faster_than_full_rate() -> None:
    full_normal, full_cleared = _recover_at(1000.0 / 30.0)
    assert full_normal is not None and full_cleared is not None
    assert full_normal >= RECOVERY_CRITICAL_MS - 1e-6

    for fps in (10.0, 5.0, 3.0, 2.0, 1.0):
        normal_at, cleared_at = _recover_at(1000.0 / fps)
        assert normal_at is not None and cleared_at is not None, f"no recovery at {fps} FPS"
        assert normal_at >= full_normal - 1e-6, f"{fps} FPS recovered faster than 30 FPS"
        assert cleared_at >= full_cleared - 1e-6, f"{fps} FPS cleared the alert faster than 30 FPS"


def test_e6_slow_frame_credits_only_the_sampling_gap() -> None:
    conf = make_test_confidence()
    engine = DecisionEngine(recovery_critical_ms=RECOVERY_CRITICAL_MS)
    engine.evaluate(make_test_metrics(100.0, active_closure_ms=1600.0), conf)
    engine.evaluate(_open_eyes(1000.0), conf)
    assert engine._recovery_start_ts_ms == 1000.0

    # 600 ms gap (slow camera, below the 1500 ms freeze limit): timer kept, 350 ms not credited.
    engine.evaluate(_open_eyes(1600.0), conf)
    assert engine._recovery_start_ts_ms == 1350.0
    assert engine.current_state == DrowsinessState.CRITICAL_WARNING


def test_e6_camera_freeze_still_restarts_recovery() -> None:
    conf = make_test_confidence()
    engine = DecisionEngine(recovery_critical_ms=RECOVERY_CRITICAL_MS)
    engine.evaluate(make_test_metrics(100.0, active_closure_ms=1600.0), conf)
    engine.evaluate(_open_eyes(1000.0), conf)
    engine.evaluate(_open_eyes(1900.0), conf)  # 900 ms: slow but not frozen

    # 2000 ms without frames: a freeze. Recovery restarts from the next frame.
    res = engine.evaluate(_open_eyes(3900.0), conf)
    assert res.state == DrowsinessState.CRITICAL_WARNING
    assert engine._recovery_start_ts_ms == 3900.0


def test_e6_freeze_limit_never_below_sampling_gap() -> None:
    engine = DecisionEngine(max_sampling_gap_ms=400.0, max_recovery_interruption_ms=100.0)
    assert engine.max_recovery_interruption_ms == 400.0


def _blink_gap_confidence():
    """Reliable face and head pose, but blink timing has a sampling gap (eyes flagged unavailable)."""
    return dataclasses.replace(make_test_confidence(), is_ocular_available=False, is_head_pose_available=True)


def test_e6_verified_open_eyes_count_as_observed_during_blink_gap() -> None:
    """An eye-closure alert de-escalates when eyes are verified open, even with a blink-timing gap."""
    conf = make_test_confidence()
    engine = DecisionEngine(recovery_critical_ms=RECOVERY_CRITICAL_MS)
    engine.evaluate(dataclasses.replace(make_test_metrics(100.0, active_closure_ms=1600.0), is_eye_closed=True), conf)
    assert engine.current_state == DrowsinessState.CRITICAL_WARNING and engine._ocular_elevated_active

    gap_conf = _blink_gap_confidence()
    ts = 1000.0
    while ts < 1000.0 + RECOVERY_CRITICAL_MS:
        assert engine.evaluate(_open_eyes(ts), gap_conf).state == DrowsinessState.CRITICAL_WARNING
        ts += 100.0
    assert engine.evaluate(_open_eyes(ts), gap_conf).state == DrowsinessState.NORMAL


def test_e6_unobservable_eyes_still_block_de_escalation() -> None:
    """Eyes that cannot be measured (is_eye_closed=None) still hold an eye-closure alert."""
    conf = make_test_confidence()
    engine = DecisionEngine(recovery_critical_ms=RECOVERY_CRITICAL_MS)
    engine.evaluate(dataclasses.replace(make_test_metrics(100.0, active_closure_ms=1600.0), is_eye_closed=True), conf)

    gap_conf = _blink_gap_confidence()
    for ts in range(1000, 8000, 100):
        res = engine.evaluate(dataclasses.replace(make_test_metrics(float(ts)), is_eye_closed=None), gap_conf)
        assert res.state == DrowsinessState.CRITICAL_WARNING
