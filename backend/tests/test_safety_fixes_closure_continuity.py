"""
Regression tests for the safety review fixes:

  Fix 1 - Sampling gaps / low FPS must not reset an eye-closure (microsleep) timer.
  Fix 2 - Face loss is a hazard, not "no data":
          * face lost while eyes closed  -> closure keeps escalating (CRITICAL)
          * head drop right before loss  -> WARNING (SUSPECTED_HEAD_SLUMP)
          * generic prolonged face loss  -> ATTENTION, then WARNING
  Fix 3 - One eye shut + other eye drooping (below reopen) counts as closed;
          a genuine wink does not.

These drive the REAL BlinkKinematicsDetector + PerclosCalculator + DrowsinessEngine
with synthetic per-frame EAR streams.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Tuple

from backend.app.features.blink_detector import BlinkKinematicsDetector
from backend.app.features.ear import is_binocular_closed
from backend.app.features.head_pose import PoseZone
from backend.app.features.perclos import PerclosCalculator
from backend.app.intelligence.drowsiness_engine import DrowsinessEngine
from backend.app.intelligence.reason_codes import DrowsinessState, ReasonCode
from backend.tests.test_drowsiness_engine import make_driver_features

C, R = 0.1677, 0.1927  # real CENTER thresholds from a calibrated profile
OPEN, SHUT = 0.24, 0.08

# frame: (ts_ms, left_ear | None (face lost), right_ear, rel_pitch_deg)
Frame = Tuple[float, Optional[float], float, float]


def _run(frames: List[Frame]) -> Dict[str, object]:
    bd = BlinkKinematicsDetector(closure_threshold=C, reopen_threshold=R)
    pc = PerclosCalculator()
    eng = DrowsinessEngine()
    first: Dict[DrowsinessState, float] = {}
    states: List[Tuple[float, DrowsinessState, Optional[ReasonCode]]] = []
    for ts, le, re_, pitch in frames:
        face = le is not None
        left_ear_v = le if face else 0.0
        r = re_ if face else 0.0
        mean = (left_ear_v + r) / 2.0
        closed = face and is_binocular_closed(left_ear_v, r, mean, C, R)
        b = bd.update(
            left_ear=left_ear_v,
            right_ear=r,
            compensated_ear=mean,
            timestamp_ms=ts,
            has_face=face,
            left_valid=face,
            right_valid=face,
        )
        p = pc.update(ts, is_closed=(closed or b.is_eye_closed) if face else None, has_face=face, is_valid=face)
        zone = (PoseZone.DASHBOARD if pitch <= -6.0 else PoseZone.CENTER) if face else PoseZone.UNKNOWN
        f = make_driver_features(
            ts,
            has_face=face,
            is_closed=closed,
            ear_val=mean,
            pitch_deg=pitch,
            ear_is_valid=face,
            pose_is_valid=face,
            zone=zone,
        )
        f = dataclasses.replace(f, blink=b, perclos=p)
        a = eng.evaluate(f)
        first.setdefault(a.state, ts)
        states.append((ts, a.state, a.primary_reason.code if a.primary_reason else None))
    return {"first": first, "states": states}


def _stream(
    t0: float, t1: float, dt: float, fn: Callable[[float], Tuple[Optional[float], float, float]]
) -> List[Frame]:
    out: List[Frame] = []
    t = t0
    while t < t1:
        le, re_, pitch = fn(t)
        out.append((t, le, re_, pitch))
        t += dt
    return out


def _both(v: float, pitch: float = 0.0) -> Tuple[float, float, float]:
    return (v, v, pitch)


# ---------------------------------------------------------------------------
# Fix 1
# ---------------------------------------------------------------------------


def test_fix1_closure_with_camera_stalls_still_reaches_critical() -> None:
    frames = [
        f
        for f in _stream(0, 7000, 33.3, lambda t: _both(SHUT if 2000 <= t < 5000 else OPEN))
        if not any(s <= f[0] < s + 300 for s in (2900, 4100))
    ]
    res = _run(frames)
    assert DrowsinessState.CRITICAL_WARNING in res["first"]
    assert res["first"][DrowsinessState.CRITICAL_WARNING] < 3700.0


def test_fix1_low_fps_closure_reaches_critical() -> None:
    res = _run(_stream(0, 10000, 285.0, lambda t: _both(SHUT if 2000 <= t < 8000 else OPEN)))
    assert DrowsinessState.CRITICAL_WARNING in res["first"]
    assert res["first"][DrowsinessState.CRITICAL_WARNING] < 4300.0


def test_fix1_normal_blinks_with_stalls_do_not_alert() -> None:
    def fn(t: float):
        blink = (t % 3000) < 150
        return _both(SHUT if blink else OPEN)

    frames = [f for f in _stream(0, 20000, 33.3, fn) if not (5100 <= f[0] < 5400 or 11100 <= f[0] < 11400)]
    res = _run(frames)
    assert set(res["first"]) == {DrowsinessState.NORMAL}


# ---------------------------------------------------------------------------
# Fix 2
# ---------------------------------------------------------------------------


def test_fix2_fast_slump_out_of_frame_with_closed_eyes_is_critical() -> None:
    def fn(t: float):
        if 2400 <= t < 9000:
            return (None, 0.0, 0.0)
        return _both(SHUT if t >= 2000 else OPEN)

    res = _run(_stream(0, 10000, 33.3, fn))
    crit = res["first"].get(DrowsinessState.CRITICAL_WARNING)
    assert crit is not None and crit < 3700.0
    # Never grey (INSUFFICIENT_DATA) while the suspected microsleep is in progress
    assert all(s != DrowsinessState.INSUFFICIENT_DATA for ts, s, _ in res["states"] if 3600 <= ts < 9000)


def test_fix2_head_drop_then_face_loss_is_warning() -> None:
    def fn(t: float):
        if t >= 3000:
            return (None, 0.0, 0.0)
        pitch = -20.0 if t >= 2200 else 0.0  # eyes open, head drops, then face leaves view
        return _both(OPEN, pitch)

    res = _run(_stream(0, 6000, 33.3, fn))
    warn = res["first"].get(DrowsinessState.DROWSINESS_WARNING)
    assert warn is not None and warn < 4200.0
    codes = {code for ts, s, code in res["states"] if s == DrowsinessState.DROWSINESS_WARNING}
    assert ReasonCode.SUSPECTED_HEAD_SLUMP in codes


def test_fix2_generic_prolonged_face_loss_escalates() -> None:
    res = _run(_stream(0, 16000, 33.3, lambda t: (None, 0.0, 0.0) if 3000 <= t < 15000 else _both(OPEN)))
    att = res["first"].get(DrowsinessState.ATTENTION)
    warn = res["first"].get(DrowsinessState.DROWSINESS_WARNING)
    assert att is not None and 5900 <= att <= 6200
    assert warn is not None and 12900 <= warn <= 13200


def test_fix2_blink_then_short_shoulder_check_does_not_alert() -> None:
    def fn(t: float):
        if 5000 <= t < 6200:
            return (None, 0.0, 0.0)  # 1.2 s face loss (shoulder check)
        return _both(SHUT if 4800 <= t < 4950 else OPEN)  # normal blink just before

    res = _run(_stream(0, 9000, 33.3, fn))
    assert DrowsinessState.ATTENTION not in res["first"]
    assert DrowsinessState.DROWSINESS_WARNING not in res["first"]
    assert DrowsinessState.CRITICAL_WARNING not in res["first"]


# ---------------------------------------------------------------------------
# Fix 3
# ---------------------------------------------------------------------------


def test_fix3_binocular_rule() -> None:
    assert is_binocular_closed(0.10, 0.12, 0.11, C, R) is True  # both shut
    assert is_binocular_closed(0.12, 0.18, 0.15, C, R) is True  # one shut, one drooping
    assert is_binocular_closed(0.10, 0.23, 0.165, C, R) is False  # wink (other eye open)
    assert is_binocular_closed(0.12, 0.18, 0.15, C, None) is False  # legacy strict rule


def test_fix3_blink_detector_reports_asymmetric_closure() -> None:
    bd = BlinkKinematicsDetector(closure_threshold=C, reopen_threshold=R)
    snap = None
    for i in range(150):
        t = i * 33.3
        left_ear_v, r = (0.22, 0.22) if t < 1000 else (0.12, 0.18)
        snap = bd.update(left_ear=left_ear_v, right_ear=r, compensated_ear=(left_ear_v + r) / 2.0, timestamp_ms=t)
    assert snap is not None
    assert snap.is_eye_closed is True
    assert snap.current_closure_duration_ms > 3500.0


def test_fix3_asymmetric_closure_reaches_critical() -> None:
    def fn(t: float):
        if 2000 <= t < 5000:
            return (0.12, 0.18, 0.0)
        return _both(OPEN)

    res = _run(_stream(0, 7000, 33.3, fn))
    crit = res["first"].get(DrowsinessState.CRITICAL_WARNING)
    assert crit is not None and crit < 3700.0


def test_fix3_sustained_wink_is_not_a_closure() -> None:
    res = _run(_stream(0, 7000, 33.3, lambda t: (0.10, 0.23, 0.0) if 2000 <= t < 5000 else _both(OPEN)))
    assert DrowsinessState.CRITICAL_WARNING not in res["first"]
