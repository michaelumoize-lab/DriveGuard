"""
Regression: session_20261205_203254, t = 30-36 s. Eyes narrowed but open (video confirms):
EAR 0.14-0.16 hovering between the closure line c = 0.1455 and the reopen line r = 0.1705.
The blink detector's hysteresis held "closed" for ~2 s and produced a false
SUSTAINED_EYE_CLOSURE CRITICAL. Real closures must still reach CRITICAL.
"""

from __future__ import annotations

import dataclasses
from typing import List, Tuple

from backend.app.features.blink_detector import BlinkKinematicsDetector
from backend.app.features.ear import is_binocular_closed
from backend.app.features.head_pose import PoseZone
from backend.app.features.perclos import PerclosCalculator
from backend.app.intelligence.drowsiness_engine import DrowsinessEngine
from backend.app.intelligence.reason_codes import DrowsinessState
from backend.tests.test_drowsiness_engine import make_driver_features

C, R = 0.1455, 0.1705  # this driver's calibrated CENTER thresholds

# (ms from t=30 s, left EAR, right EAR) — copied from telemetry.jsonl
RECORDED: List[Tuple[int, float, float]] = [
    (0, 0.177, 0.186),
    (31, 0.175, 0.184),
    (110, 0.177, 0.183),
    (172, 0.155, 0.173),
    (250, 0.158, 0.185),
    (281, 0.158, 0.181),
    (344, 0.153, 0.164),
    (406, 0.155, 0.176),
    (438, 0.158, 0.177),
    (516, 0.155, 0.172),
    (547, 0.162, 0.175),
    (610, 0.185, 0.181),
    (672, 0.176, 0.182),
    (735, 0.185, 0.185),
    (766, 0.17, 0.177),
    (828, 0.159, 0.175),
    (875, 0.148, 0.17),
    (953, 0.142, 0.16),
    (1016, 0.142, 0.157),
    (1047, 0.136, 0.157),
    (1110, 0.135, 0.17),
    (1172, 0.13, 0.159),
    (1203, 0.132, 0.159),
    (1266, 0.138, 0.162),
    (1297, 0.141, 0.168),
    (1375, 0.146, 0.167),
    (1438, 0.147, 0.158),
    (1485, 0.144, 0.16),
    (1547, 0.144, 0.16),
    (1610, 0.154, 0.162),
    (1672, 0.16, 0.163),
    (1703, 0.159, 0.163),
    (1750, 0.152, 0.163),
    (1813, 0.154, 0.164),
    (1875, 0.152, 0.163),
    (1938, 0.152, 0.16),
    (1969, 0.149, 0.138),
    (2031, 0.142, 0.137),
    (2094, 0.142, 0.141),
    (2125, 0.157, 0.147),
    (2219, 0.13, 0.142),
    (2281, 0.13, 0.161),
    (2313, 0.147, 0.168),
    (2375, 0.149, 0.165),
    (2438, 0.143, 0.163),
    (2469, 0.138, 0.163),
    (2531, 0.148, 0.161),
    (2563, 0.146, 0.154),
    (2641, 0.154, 0.162),
    (2703, 0.161, 0.162),
    (2766, 0.165, 0.164),
    (2828, 0.158, 0.165),
    (2875, 0.155, 0.171),
    (2938, 0.156, 0.17),
    (3016, 0.164, 0.172),
    (3078, 0.164, 0.172),
    (3141, 0.16, 0.168),
    (3172, 0.158, 0.168),
    (3235, 0.135, 0.17),
    (3297, 0.158, 0.187),
    (3360, 0.178, 0.198),
    (3391, 0.189, 0.209),
    (3469, 0.192, 0.21),
    (3531, 0.201, 0.213),
    (3610, 0.197, 0.212),
    (3672, 0.197, 0.212),
    (3703, 0.196, 0.207),
    (3766, 0.194, 0.206),
    (3828, 0.189, 0.204),
    (3875, 0.185, 0.198),
    (3938, 0.182, 0.193),
    (4000, 0.182, 0.177),
    (4063, 0.197, 0.187),
    (4125, 0.183, 0.182),
    (4203, 0.183, 0.179),
    (4235, 0.182, 0.179),
    (4313, 0.179, 0.178),
    (4344, 0.18, 0.18),
    (4406, 0.184, 0.171),
    (4469, 0.185, 0.182),
    (4531, 0.184, 0.172),
    (4563, 0.184, 0.17),
    (4625, 0.176, 0.172),
    (4703, 0.176, 0.171),
    (4735, 0.181, 0.174),
    (4797, 0.185, 0.175),
    (4860, 0.185, 0.176),
    (4938, 0.179, 0.178),
    (5000, 0.182, 0.177),
    (5031, 0.181, 0.172),
    (5094, 0.175, 0.169),
    (5141, 0.173, 0.169),
    (5203, 0.181, 0.167),
    (5266, 0.181, 0.174),
    (5328, 0.182, 0.171),
    (5391, 0.177, 0.173),
    (5422, 0.177, 0.168),
    (5485, 0.18, 0.173),
    (5531, 0.179, 0.174),
    (5610, 0.178, 0.175),
    (5672, 0.175, 0.173),
    (5735, 0.173, 0.167),
    (5766, 0.177, 0.17),
    (5828, 0.178, 0.171),
    (5891, 0.175, 0.169),
    (5922, 0.177, 0.173),
    (6000, 0.173, 0.168),
]


def _run(frames: List[Tuple[float, float, float]]) -> List[DrowsinessState]:
    bd = BlinkKinematicsDetector(closure_threshold=C, reopen_threshold=R)
    pc = PerclosCalculator()
    eng = DrowsinessEngine()
    out: List[DrowsinessState] = []
    for ts, left_ear_v, r in frames:
        mean = (left_ear_v + r) / 2.0
        closed = is_binocular_closed(left_ear_v, r, mean, C, R)
        b = bd.update(
            left_ear=left_ear_v,
            right_ear=r,
            compensated_ear=mean,
            timestamp_ms=ts,
            has_face=True,
            left_valid=True,
            right_valid=True,
        )
        p = pc.update(ts, is_closed=closed or b.is_eye_closed, has_face=True, is_valid=True)
        f = make_driver_features(
            ts,
            has_face=True,
            is_closed=closed,
            ear_val=mean,
            pitch_deg=-7.0,
            ear_is_valid=True,
            pose_is_valid=True,
            zone=PoseZone.CENTER,
        )
        out.append(eng.evaluate(dataclasses.replace(f, blink=b, perclos=p)).state)
    return out


def _with_lead_in(seq: List[Tuple[int, float, float]]) -> List[Tuple[float, float, float]]:
    lead = [(float(t), 0.19, 0.19) for t in range(0, 20000, 60)]  # 20 s alert, open eyes
    return lead + [(20000.0 + t, left_ear_v, r) for t, left_ear_v, r in seq]


def test_narrowed_eyes_do_not_trigger_sustained_closure() -> None:
    states = _run(_with_lead_in(RECORDED))
    assert DrowsinessState.CRITICAL_WARNING not in states


def test_real_closure_with_noisy_band_flicker_still_critical() -> None:
    # 2.5 s shut at EAR ~0.08 with brief (<= 120 ms) flickers into the band
    seq = []
    for t in range(0, 4000, 60):
        if 500 <= t < 3000:
            v = 0.155 if t % 600 < 60 else 0.08
        else:
            v = 0.19
        seq.append((t, v, v))
    states = _run(_with_lead_in(seq))
    assert DrowsinessState.CRITICAL_WARNING in states
