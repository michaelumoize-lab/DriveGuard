"""
Regression tests for review fixes, step 1:
  #13 mirror-zone distraction limit, #16 camera-relative blur threshold,
  #17 yawn rule uses preset PERCLOS + recovery voice cooldown, #15 telemetry column.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from backend.app.alerts.alert_dispatcher import AlertDispatcher
from backend.app.alerts.alert_state import AlertState, AlertTransition
from backend.app.alerts.audio_settings import AudioSettingsStore
from backend.app.alerts.audio_warning_engine import AudioWarningEngine, MockAudioBackend
from backend.app.camera.frame_quality import BlurCondition, FrameQualityAnalyzer
from backend.app.camera.session_recorder import CSV_COLUMNS
from backend.app.intelligence.decision_engine import DecisionEngine
from backend.app.intelligence.reason_codes import DrowsinessState, ExplainableReason, ReasonCode
from backend.tests.test_alert_continuity_phase6 import make_conf, make_metrics

# ---------------- #13 ----------------


def _dwell(engine: DecisionEngine, dwell_ms: float, in_mirror: bool) -> DrowsinessState:
    state = DrowsinessState.NORMAL
    t = 0.0
    while t <= dwell_ms:
        m = make_metrics(timestamp_ms=1000.0 + t, is_eye_closed=False)
        m = m.__class__(
            **{
                **m.__dict__,
                "active_off_road_dwell_ms": t,
                "is_in_mirror_zone": in_mirror,
                "is_mirror_check_context": in_mirror and t <= 3000.0,
            }
        )
        state = engine.evaluate(m, make_conf(True)).state
        t += 50.0
    return state


def test_fix13_mirror_zone_gets_longer_limit_on_standard() -> None:
    assert _dwell(DecisionEngine(), 4200.0, in_mirror=True) == DrowsinessState.NORMAL
    assert _dwell(DecisionEngine(), 5200.0, in_mirror=True) == DrowsinessState.DROWSINESS_WARNING
    assert _dwell(DecisionEngine(), 3700.0, in_mirror=False) == DrowsinessState.DROWSINESS_WARNING


def test_fix13_toggle_off_uses_normal_limit_in_mirror_zone() -> None:
    eng = DecisionEngine(mirror_suppression_enabled=False)
    assert _dwell(eng, 3700.0, in_mirror=True) == DrowsinessState.DROWSINESS_WARNING


# ---------------- #16 ----------------


def _frame_with_sharpness(seed: int, amplitude: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((240, 320), 128.0)
    noise = rng.normal(0.0, amplitude, size=base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_fix16_low_sharpness_camera_is_not_permanently_blurry() -> None:
    probe = FrameQualityAnalyzer(adaptive_blur=False)
    # Find an amplitude whose Laplacian variance sits at ~70-78, just under the absolute 80 (like the phone stream)
    amp = 0.5
    while probe.analyze(_frame_with_sharpness(0, amp)).blur_variance < 70.0:
        amp += 0.02
    qa = FrameQualityAnalyzer()
    results = [qa.analyze(_frame_with_sharpness(i, amp)) for i in range(120)]
    assert results[0].blur_variance < 80.0
    assert results[0].blur == BlurCondition.BLURRY  # absolute threshold before baseline exists
    assert results[-1].blur == BlurCondition.SHARP  # learned camera baseline afterwards
    assert qa.effective_blur_threshold < 80.0
    # A genuinely degraded frame (much softer than this camera's normal) is still BLURRY
    soft = qa.analyze(_frame_with_sharpness(999, amp * 0.4))
    assert soft.blur == BlurCondition.BLURRY


def test_fix16_sharp_camera_keeps_absolute_threshold() -> None:
    qa = FrameQualityAnalyzer()
    for i in range(100):
        qa.analyze(_frame_with_sharpness(i, 40.0))
    assert qa.effective_blur_threshold == 80.0


def test_fix16_adaptive_can_be_disabled() -> None:
    qa = FrameQualityAnalyzer(adaptive_blur=False)
    for i in range(100):
        qa.analyze(_frame_with_sharpness(i, 3.0))
    assert qa.effective_blur_threshold == 80.0


# ---------------- #17 ----------------


def test_fix17_yawn_rule_uses_preset_perclos() -> None:
    def run(level: str, perclos: float) -> DrowsinessState:
        eng = DecisionEngine(sensitivity_level=level)
        m = make_metrics(timestamp_ms=1000.0, is_eye_closed=False)
        m = m.__class__(
            **{
                **m.__dict__,
                "yawn_count_60s": 2,
                "perclos_pct": perclos,
                "perclos_is_reliable": True,
                "prolonged_blink_count_60s": 0,
            }
        )
        return eng.evaluate(m, make_conf(True)).state

    # HIGH preset attention PERCLOS = 6 %: 7 % + 2 yawns -> WARNING; STANDARD (8 %) -> not WARNING
    assert run("HIGH", 7.0) == DrowsinessState.DROWSINESS_WARNING
    assert run("STANDARD", 7.0) != DrowsinessState.DROWSINESS_WARNING


def _tr(prev: AlertState, new: AlertState, ts: float, recovery: bool = False) -> AlertTransition:
    return AlertTransition(
        timestamp_ms=ts,
        previous_state=prev,
        new_state=new,
        severity=new.severity,
        reason=ExplainableReason(code=ReasonCode.ALERT_NORMAL, message="t"),
        reason_code=ReasonCode.ALERT_NORMAL.value,
        alert_active=new != AlertState.NORMAL,
        is_recovery=recovery,
    )


def test_fix17_recovery_voice_skipped_after_attention_and_rate_limited(tmp_path: Path) -> None:
    store = AudioSettingsStore(settings_file=tmp_path / "a.json")
    mock = MockAudioBackend()
    disp = AlertDispatcher(
        audio_engine=AudioWarningEngine(backend=mock, assets_dir=tmp_path),
        settings_store=store,
        continuous_critical_alarm=False,
    )
    try:

        def rec() -> int:
            return sum(1 for p in mock.played_files if p.name == "recovery_voice.wav")

        disp.dispatch(_tr(AlertState.ATTENTION, AlertState.NORMAL, 1000.0, True), AlertState.NORMAL, 1000.0)
        time.sleep(0.1)
        assert rec() == 0  # minor event: no "back to normal" clip
        disp.dispatch(_tr(AlertState.WARNING, AlertState.NORMAL, 2000.0, True), AlertState.NORMAL, 2000.0)
        time.sleep(0.1)
        assert rec() == 1
        disp.dispatch(_tr(AlertState.WARNING, AlertState.NORMAL, 12000.0, True), AlertState.NORMAL, 12000.0)
        time.sleep(0.1)
        assert rec() == 1  # within 30 s cooldown
        disp.dispatch(_tr(AlertState.CRITICAL, AlertState.NORMAL, 40000.0, True), AlertState.NORMAL, 40000.0)
        time.sleep(0.1)
        assert rec() == 2
    finally:
        disp.shutdown()


# ---------------- #15 ----------------


def test_fix15_recorder_logs_closure_basis_ear() -> None:
    assert "ear_weighted" in CSV_COLUMNS
    assert CSV_COLUMNS.index("ear_weighted") < CSV_COLUMNS.index("ear_compensated")


def test_calibration_blinks_do_not_carry_into_monitoring() -> None:
    """clear_event_history() drops completed blinks/yawns but keeps the de-dup markers,
    so calibration blinks cannot trigger PROLONGED_BLINK at the start of monitoring."""
    from backend.app.intelligence.temporal_analyzer import TemporalAnalyzer

    ta = TemporalAnalyzer()
    ta._blinks.append(object())
    ta._yawns.append(object())
    ta._last_processed_blink_end_ts = 12345.0
    ta.clear_event_history()
    assert len(ta._blinks) == 0 and len(ta._yawns) == 0
    assert ta._last_processed_blink_end_ts == 12345.0
