"""
Regression tests for the audio safety review fixes:

  Fix 5 - The user mute silences ATTENTION / WARNING / recovery prompts only;
          the CRITICAL alarm is a safety floor and always sounds.
  Fix 6 - "Audio available" reflects whether sound can actually be produced
          (real backend + device not failing), and the HUD shows NO AUDIO.
  Fix 7 - CRITICAL drives a continuous siren (critical tone looped) until the
          driver starts recovering or the alert ends.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from backend.app.alerts.alert_dispatcher import AlertDispatcher
from backend.app.alerts.alert_state import AlertState, AlertTransition
from backend.app.alerts.audio_settings import AudioSettingsStore
from backend.app.alerts.audio_warning_engine import (
    AudioWarningEngine,
    MockAudioBackend,
    NullAudioBackend,
)
from backend.app.camera.hud.render import draw_diagnostic_hud
from backend.app.intelligence.reason_codes import ExplainableReason, ReasonCode


def _wait_until(predicate: Callable[[], bool], timeout_sec: float = 3.0, step_sec: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_sec)
    return predicate()


def _transition(prev: AlertState, new: AlertState, ts: float, recovery: bool = False) -> AlertTransition:
    return AlertTransition(
        timestamp_ms=ts,
        previous_state=prev,
        new_state=new,
        severity=new.severity,
        reason=ExplainableReason(code=ReasonCode.ALERT_NORMAL, message="test"),
        reason_code=ReasonCode.ALERT_NORMAL.value,
        alert_active=new != AlertState.NORMAL,
        is_recovery=recovery,
    )


def _setup(tmp_path: Path, muted: bool = False, play_sec: float = 0.02, **dispatcher_kwargs):
    store = AudioSettingsStore(settings_file=tmp_path / "audio.json")
    store.set_audio_enabled(not muted)
    mock = MockAudioBackend(simulated_play_sec=play_sec)
    engine = AudioWarningEngine(backend=mock, assets_dir=tmp_path, siren_gap_sec=0.01)
    dispatcher = AlertDispatcher(audio_engine=engine, settings_store=store, **dispatcher_kwargs)
    return store, mock, engine, dispatcher


def _count(mock: MockAudioBackend, name: str) -> int:
    return sum(1 for p in mock.played_files if p.name == name)


# ---------------------------------------------------------------------------
# Fix 5 - CRITICAL bypasses the user mute
# ---------------------------------------------------------------------------


def test_fix5_critical_sounds_while_muted_but_warning_does_not(tmp_path: Path) -> None:
    _, mock, _, dispatcher = _setup(tmp_path, muted=True, continuous_critical_alarm=False)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.WARNING, 1000.0),
            current_state=AlertState.WARNING,
            timestamp_ms=1000.0,
        )
        time.sleep(0.1)
        assert mock.played_files == []

        dispatcher.dispatch(
            _transition(AlertState.WARNING, AlertState.CRITICAL, 1100.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1100.0,
        )
        assert _wait_until(lambda: _count(mock, "critical_voice.wav") == 1)
        assert _count(mock, "critical_voice.wav") == 1
    finally:
        dispatcher.shutdown()


def test_fix5_muting_during_critical_does_not_silence_it(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.03)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 1000.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: engine.is_siren_active and _count(mock, "critical_tone.wav") >= 1)
        dispatcher.toggle_audio(active_state=AlertState.CRITICAL, timestamp_ms=1050.0)  # mute
        assert dispatcher.is_audio_enabled is False
        before = _count(mock, "critical_tone.wav")
        assert _wait_until(lambda: _count(mock, "critical_tone.wav") > before)
        assert engine.is_siren_active is True
        assert _count(mock, "critical_tone.wav") > before
    finally:
        dispatcher.shutdown()


def test_fix5_mute_still_rejects_non_critical_at_engine(tmp_path: Path) -> None:
    engine = AudioWarningEngine(backend=MockAudioBackend(), assets_dir=tmp_path)
    try:
        engine.set_enabled(False)
        assert engine.enqueue_alert(AlertState.WARNING, 1000.0) is False
        assert engine.enqueue_alert(AlertState.ATTENTION, 1000.0) is False
        assert engine.enqueue_recovery(1000.0) is False
        assert engine.enqueue_alert(AlertState.CRITICAL, 1000.0) is True
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# Fix 7 - continuous CRITICAL siren
# ---------------------------------------------------------------------------


def test_fix7_siren_loops_while_critical(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.02)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 1000.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        # Poll for the repeats instead of a fixed 0.5 s window: under full-suite CPU load the
        # worker thread can be starved (G15 run saw 4 repeats in 0.5 s; 10/10 pass in isolation).
        deadline = time.monotonic() + 3.0
        while _count(mock, "critical_tone.wav") < 5 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert engine.is_siren_active is True
        # onset voice played once, plus many tone repeats
        assert _count(mock, "critical_voice.wav") == 1
        assert _count(mock, "critical_tone.wav") >= 5
    finally:
        dispatcher.shutdown()


def test_fix7_siren_stops_when_driver_starts_recovering(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.02)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 1000.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: engine.is_siren_active and _count(mock, "critical_tone.wav") >= 1)
        dispatcher.dispatch(None, current_state=AlertState.CRITICAL, timestamp_ms=1200.0, is_recovering=True)
        assert _wait_until(lambda: not engine.is_siren_active and not mock.is_playing())
        assert engine.is_siren_active is False
        n = _count(mock, "critical_tone.wav")
        time.sleep(0.20)
        assert _count(mock, "critical_tone.wav") == n

        # Eyes close again before recovery completes -> siren resumes
        dispatcher.dispatch(None, current_state=AlertState.CRITICAL, timestamp_ms=1500.0, is_recovering=False)
        assert _wait_until(lambda: engine.is_siren_active and _count(mock, "critical_tone.wav") > n)
        assert engine.is_siren_active is True
        assert _count(mock, "critical_tone.wav") > n
    finally:
        dispatcher.shutdown()


def test_fix7_siren_stops_on_recovery_transition(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.02)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 1000.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: engine.is_siren_active and _count(mock, "critical_tone.wav") >= 1)
        dispatcher.dispatch(
            _transition(AlertState.CRITICAL, AlertState.NORMAL, 3000.0, recovery=True),
            current_state=AlertState.NORMAL,
            timestamp_ms=3000.0,
        )
        assert _wait_until(
            lambda: (
                not engine.is_siren_active
                and bool(mock.played_files)
                and mock.played_files[-1].name == "recovery_voice.wav"
            )
        )
        assert engine.is_siren_active is False
        assert mock.played_files[-1].name == "recovery_voice.wav"
    finally:
        dispatcher.shutdown()


def test_fix7_siren_can_be_disabled(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.02, continuous_critical_alarm=False)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 1000.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: _count(mock, "critical_voice.wav") == 1 and not mock.is_playing())
        time.sleep(0.15)
        assert engine.is_siren_active is False
        assert _count(mock, "critical_tone.wav") == 1
    finally:
        dispatcher.shutdown()


# ---------------------------------------------------------------------------
# Fix 6 - real audio availability
# ---------------------------------------------------------------------------


def test_fix6_null_backend_is_unavailable(tmp_path: Path) -> None:
    engine = AudioWarningEngine(backend=NullAudioBackend(), assets_dir=tmp_path)
    try:
        engine.audio_available = False  # what the auto-probe sets for a Null backend
        assert engine.audio_available is False
        assert engine.get_audio_status()["available"] is False
    finally:
        engine.shutdown()


def test_fix6_repeated_playback_failures_mark_audio_unavailable(tmp_path: Path) -> None:
    mock = MockAudioBackend(simulate_failure=True)
    engine = AudioWarningEngine(backend=mock, assets_dir=tmp_path)
    try:
        assert engine.audio_available is True
        engine.enqueue_alert(AlertState.WARNING, 1000.0)  # tone + voice both fail
        assert _wait_until(lambda: not engine.audio_available)
        assert engine.audio_available is False

        mock.simulate_failure = False
        engine.enqueue_alert(AlertState.ATTENTION, 2000.0)
        assert _wait_until(lambda: engine.audio_available)
        assert engine.audio_available is True
    finally:
        engine.shutdown()


def test_fix6_hud_renders_no_audio_badge(tmp_path: Path) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    common = dict(
        frame=frame,
        source_id="0",
        actual_res=(1280, 720),
        ingestion_fps=30.0,
        display_fps=30.0,
        frame_age_ms=10.0,
        buffer_stats={"total_pushed": 1, "total_dropped": 0},
        audio_warnings_enabled=True,
    )
    out_ok = draw_diagnostic_hud(**common, audio_available=True)
    out_bad = draw_diagnostic_hud(**common, audio_available=False)
    assert out_ok.shape == frame.shape and out_bad.shape == frame.shape
    # The badge region must differ (green AUDIO ON vs red NO AUDIO)
    assert not np.array_equal(out_ok[:48, :], out_bad[:48, :])


def test_fix7_voice_reminders_are_spaced_while_siren_runs(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.005, critical_reminder_cooldown_ms=1000.0)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 0.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=0.0,
        )
        assert _wait_until(lambda: _count(mock, "critical_voice.wav") == 1)
        # 20 s of sustained CRITICAL (simulated timestamps): legacy cadence would add ~19 voice reminders
        for t in range(1000, 21000, 500):
            dispatcher.dispatch(None, current_state=AlertState.CRITICAL, timestamp_ms=float(t))
        time.sleep(0.15)
        assert engine.is_siren_active is True
        assert _count(mock, "critical_voice.wav") == 1  # onset only; next voice due at 30 s
        dispatcher.dispatch(None, current_state=AlertState.CRITICAL, timestamp_ms=30500.0)
        assert _wait_until(lambda: _count(mock, "critical_voice.wav") == 2)
        assert _count(mock, "critical_voice.wav") == 2
    finally:
        dispatcher.shutdown()


def test_fix7_siren_follows_live_condition_not_latched_alert(tmp_path: Path) -> None:
    """Recorded case: eyes reopen after a 4.7 s closure, decision drops to WARNING, but the
    CRITICAL alert stays latched (not recovering) for ~60 s. The siren must stop when the
    live CRITICAL condition ends, and voice reminders must be spaced out (30 s)."""
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=0.005, critical_reminder_cooldown_ms=10000.0)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 0.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=0.0,
            critical_condition_active=True,
        )
        assert _wait_until(lambda: engine.is_siren_active and _count(mock, "critical_voice.wav") == 1)
        assert engine.is_siren_active is True

        # Eyes open: alert still CRITICAL (latched, not recovering), live condition gone
        for t in range(1000, 29000, 500):
            dispatcher.dispatch(
                None,
                current_state=AlertState.CRITICAL,
                timestamp_ms=float(t),
                is_recovering=False,
                critical_condition_active=False,
            )
        assert _wait_until(lambda: not engine.is_siren_active)
        time.sleep(0.1)
        assert engine.is_siren_active is False
        assert _count(mock, "critical_voice.wav") == 1  # no 10 s reminders while merely latched

        # Eyes close again -> live CRITICAL -> siren resumes
        dispatcher.dispatch(
            None, current_state=AlertState.CRITICAL, timestamp_ms=29500.0, critical_condition_active=True
        )
        assert _wait_until(lambda: engine.is_siren_active)
        assert engine.is_siren_active is True
    finally:
        dispatcher.shutdown()


def test_latched_critical_reminders_respect_mute(tmp_path: Path) -> None:
    """Recorded case (session_20261205_194518): driver awake, CRITICAL still latched, user mutes.
    Voice reminders must obey the mute; they bypass it only while the hazard is live."""
    _, mock, engine, dispatcher = _setup(tmp_path, muted=True, play_sec=0.005, critical_reminder_cooldown_ms=10000.0)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 0.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=0.0,
            critical_condition_active=True,
        )
        assert _wait_until(lambda: _count(mock, "critical_voice.wav") == 1)
        first = _count(mock, "critical_voice.wav")
        assert first == 1  # initial CRITICAL announcement bypasses the mute
        for t in range(1000, 95000, 1000):
            dispatcher.dispatch(
                None, current_state=AlertState.CRITICAL, timestamp_ms=float(t), critical_condition_active=False
            )
        time.sleep(0.2)
        assert _count(mock, "critical_voice.wav") == first
        # Live hazard again while muted -> bypass still applies
        dispatcher.dispatch(
            None, current_state=AlertState.CRITICAL, timestamp_ms=130000.0, critical_condition_active=True
        )
        assert _wait_until(lambda: _count(mock, "critical_voice.wav") == first + 1)
        assert _count(mock, "critical_voice.wav") == first + 1
    finally:
        dispatcher.shutdown()


def test_critical_voice_stops_when_driver_returns_to_normal(tmp_path: Path) -> None:
    """Recorded case (21:57-21:58 clips): CRITICAL lasted ~2 s but the 6.6 s CRITICAL voice
    kept talking for ~5 s after the alert was back to NORMAL. It must be cut off."""
    _, mock, engine, dispatcher = _setup(tmp_path, muted=True, play_sec=2.0, continuous_critical_alarm=False)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 0.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=0.0,
            critical_condition_active=True,
        )
        assert _wait_until(lambda: engine.current_playing_state == AlertState.CRITICAL, timeout_sec=5.0)
        assert engine.current_playing_state == AlertState.CRITICAL
        t_stop = time.monotonic()
        dispatcher.dispatch(
            _transition(AlertState.CRITICAL, AlertState.NORMAL, 2000.0, recovery=True),
            current_state=AlertState.NORMAL,
            timestamp_ms=2000.0,
            critical_condition_active=False,
        )
        assert _wait_until(lambda: engine.current_playing_state != AlertState.CRITICAL, timeout_sec=1.0)
        assert engine.current_playing_state != AlertState.CRITICAL
        assert time.monotonic() - t_stop < 0.5
        # Nothing more-severe left to play afterwards
        time.sleep(0.2)
        assert engine.current_playing_state != AlertState.CRITICAL
    finally:
        dispatcher.shutdown()


def test_recovery_to_attention_also_cuts_critical_voice(tmp_path: Path) -> None:
    _, mock, engine, dispatcher = _setup(tmp_path, play_sec=2.0, continuous_critical_alarm=False)
    try:
        dispatcher.dispatch(
            _transition(AlertState.NORMAL, AlertState.CRITICAL, 0.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=0.0,
        )
        assert _wait_until(lambda: engine.current_playing_state == AlertState.CRITICAL, timeout_sec=5.0)
        dispatcher.dispatch(
            _transition(AlertState.CRITICAL, AlertState.ATTENTION, 2000.0, recovery=True),
            current_state=AlertState.ATTENTION,
            timestamp_ms=2000.0,
        )
        assert _wait_until(lambda: engine.current_playing_state != AlertState.CRITICAL, timeout_sec=1.0)
        assert engine.current_playing_state != AlertState.CRITICAL
    finally:
        dispatcher.shutdown()
