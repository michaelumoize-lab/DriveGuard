"""
DriveGuard — alert sound design tests.

Validates the reason-specific voice phrases and tone selection:
1. Every reason that can raise an alert has its own short Zira phrase on disk.
2. Camera reasons (face lost, degraded input) use the low system tone, never a drowsiness tone.
3. Unknown / unsafe reason codes fall back to the alert level's own phrase.
4. The dispatcher passes the alert reason through, and CRITICAL reminders repeat that phrase.
5. The sound test plays every level once, in order, and refuses while muted.
"""

from __future__ import annotations

import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from backend.app.alerts.alert_dispatcher import AlertDispatcher
from backend.app.alerts.alert_state import AlertState, AlertTransition
from backend.app.alerts.audio_settings import AudioSettingsStore
from backend.app.alerts.audio_warning_engine import (
    ASSETS_DIR,
    AudioWarningEngine,
    MockAudioBackend,
    reason_voice_filename,
)
from backend.app.intelligence.reason_codes import ExplainableReason, ReasonCode

# Reasons the decision engine can raise an alert for (context / normal / calibration codes never alert).
ALERTING_REASONS = (
    ReasonCode.SUSTAINED_EYE_CLOSURE,
    ReasonCode.NODDING_MICROSLEEP,
    ReasonCode.SEVERE_PERCLOS_CRISIS,
    ReasonCode.PERCLOS_ELEVATED,
    ReasonCode.PROLONGED_BLINK,
    ReasonCode.FREQUENT_YAWNING,
    ReasonCode.PERSISTENT_DISTRACTION,
    ReasonCode.SUSPECTED_HEAD_SLUMP,
    ReasonCode.EXTENDED_CLOSURE,
    ReasonCode.AUTHENTIC_YAWN,
    ReasonCode.MILD_PERCLOS,
    ReasonCode.FACE_LOST,
    ReasonCode.SENSOR_DEGRADED,
)


def _wait_until(predicate: Callable[[], bool], timeout_sec: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _transition(new_state: AlertState, code: ReasonCode, ts: float) -> AlertTransition:
    return AlertTransition(
        timestamp_ms=ts,
        previous_state=AlertState.NORMAL,
        new_state=new_state,
        severity=new_state.severity,
        reason=ExplainableReason(code=code, message="test"),
        reason_code=code.value,
        is_recovery=False,
        alert_active=True,
    )


def test_every_alerting_reason_has_a_short_phrase() -> None:
    for code in ALERTING_REASONS:
        path = ASSETS_DIR / reason_voice_filename(code.value)
        assert path.is_file(), f"missing phrase for {code.value}"
        # Short enough that the voice never drowns the alarm.
        assert _duration_s(path) <= 3.5, f"{path.name} is too long"
    for name in (
        "attention_tone",
        "warning_tone",
        "critical_tone",
        "system_tone",
        "attention_voice",
        "warning_voice",
        "critical_voice",
        "recovery_voice",
    ):
        assert (ASSETS_DIR / f"{name}.wav").is_file()


def test_clips_share_one_loudness_peak() -> None:
    peaks = []
    for code in ALERTING_REASONS:
        with wave.open(str(ASSETS_DIR / reason_voice_filename(code.value)), "rb") as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        peaks.append(int(np.max(np.abs(data))))
    assert max(peaks) - min(peaks) <= 400


def test_reason_selects_phrase_and_tone() -> None:
    engine = AudioWarningEngine(backend=MockAudioBackend())
    try:
        assert (
            engine._resolve_voice_path(AlertState.WARNING, "PERSISTENT_DISTRACTION").name
            == "voice_persistent_distraction.wav"
        )
        assert engine._resolve_tone_path(AlertState.WARNING, "PERSISTENT_DISTRACTION").name == "warning_tone.wav"
        # Camera problems: low system tone + its own phrase, at any alert level.
        for state in (AlertState.ATTENTION, AlertState.WARNING):
            assert engine._resolve_tone_path(state, "FACE_LOST").name == "system_tone.wav"
            assert engine._resolve_voice_path(state, "FACE_LOST").name == "voice_face_lost.wav"
        # Enum values work as well as strings.
        assert (
            engine._resolve_voice_path(AlertState.CRITICAL, ReasonCode.NODDING_MICROSLEEP).name
            == "voice_nodding_microsleep.wav"
        )
        # Unknown, unsafe or missing reason: the level's own phrase.
        assert engine._resolve_voice_path(AlertState.CRITICAL, "SOMETHING_NEW").name == "critical_voice.wav"
        assert engine._resolve_voice_path(AlertState.WARNING, "../../secrets").name == "warning_voice.wav"
        assert engine._resolve_voice_path(AlertState.ATTENTION, None).name == "attention_voice.wav"
        # Recovery keeps its phrase whatever the last reason was.
        assert engine._resolve_voice_path(AlertState.NORMAL, "FACE_LOST").name == "recovery_voice.wav"
    finally:
        engine.shutdown()


def test_dispatcher_plays_the_reason_phrase_and_repeats_it_in_reminders(tmp_path: Path) -> None:
    backend = MockAudioBackend()
    engine = AudioWarningEngine(backend=backend)
    dispatcher = AlertDispatcher(
        audio_engine=engine,
        settings_store=AudioSettingsStore(settings_file=tmp_path / "settings.json"),
        siren_voice_reminder_ms=None,
    )
    try:
        dispatcher.dispatch(
            _transition(AlertState.CRITICAL, ReasonCode.SUSTAINED_EYE_CLOSURE, 1000.0),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: any(p.name == "voice_sustained_eye_closure.wav" for p in backend.played_files))
        first = [p.name for p in backend.played_files]
        assert first[:2] == ["critical_tone.wav", "voice_sustained_eye_closure.wav"]

        # Sustained CRITICAL past the reminder interval: same phrase again.
        dispatcher.dispatch(None, current_state=AlertState.CRITICAL, timestamp_ms=1000.0 + 11000.0)
        assert _wait_until(lambda: sum(p.name == "voice_sustained_eye_closure.wav" for p in backend.played_files) >= 2)
    finally:
        dispatcher.shutdown()


def test_face_lost_warning_uses_system_tone(tmp_path: Path) -> None:
    backend = MockAudioBackend()
    engine = AudioWarningEngine(backend=backend)
    dispatcher = AlertDispatcher(
        audio_engine=engine,
        settings_store=AudioSettingsStore(settings_file=tmp_path / "settings.json"),
    )
    try:
        dispatcher.dispatch(
            _transition(AlertState.WARNING, ReasonCode.FACE_LOST, 1000.0),
            current_state=AlertState.WARNING,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: len(backend.played_files) >= 2 and not backend.is_playing())
        assert [p.name for p in backend.played_files][:2] == ["system_tone.wav", "voice_face_lost.wav"]
    finally:
        dispatcher.shutdown()


def test_sound_test_plays_every_level_in_order_and_respects_mute() -> None:
    backend = MockAudioBackend()
    engine = AudioWarningEngine(backend=backend)
    try:
        assert engine.preview_sounds(timestamp_ms=0.0)
        assert _wait_until(lambda: len(backend.played_files) >= 8 and not backend.is_playing())
        assert [p.name for p in backend.played_files] == [
            "attention_tone.wav",
            "voice_mild_perclos.wav",
            "warning_tone.wav",
            "voice_persistent_distraction.wav",
            "critical_tone.wav",
            "voice_sustained_eye_closure.wav",
            "system_tone.wav",
            "voice_face_lost.wav",
        ]
        engine.set_enabled(False)
        assert not engine.preview_sounds(timestamp_ms=1.0)
    finally:
        engine.shutdown()


def test_tones_only_mode_plays_no_speech(tmp_path: Path) -> None:
    """The live monitor runs beeps only: a phrase could outlast the event it described."""
    backend = MockAudioBackend()
    engine = AudioWarningEngine(backend=backend, voice_enabled=False)
    dispatcher = AlertDispatcher(
        audio_engine=engine,
        settings_store=AudioSettingsStore(settings_file=tmp_path / "settings.json"),
    )
    try:
        dispatcher.dispatch(
            _transition(AlertState.WARNING, ReasonCode.PERSISTENT_DISTRACTION, 1000.0),
            current_state=AlertState.WARNING,
            timestamp_ms=1000.0,
        )
        assert _wait_until(lambda: len(backend.played_files) >= 1 and not backend.is_playing())
        recovery = AlertTransition(
            timestamp_ms=3000.0,
            previous_state=AlertState.WARNING,
            new_state=AlertState.NORMAL,
            severity=0,
            reason=ExplainableReason(code=ReasonCode.ALERT_NORMAL, message="ok"),
            reason_code=ReasonCode.ALERT_NORMAL.value,
            is_recovery=True,
            alert_active=False,
        )
        dispatcher.dispatch(recovery, current_state=AlertState.NORMAL, timestamp_ms=3000.0)
        time.sleep(0.2)
        assert [p.name for p in backend.played_files] == ["warning_tone.wav"]

        assert engine.preview_sounds(timestamp_ms=5000.0)
        assert _wait_until(lambda: len(backend.played_files) >= 5 and not backend.is_playing(), timeout_sec=5.0)
        assert [p.name for p in backend.played_files][1:] == [
            "attention_tone.wav",
            "warning_tone.wav",
            "critical_tone.wav",
            "system_tone.wav",
        ]
    finally:
        dispatcher.shutdown()


def test_live_monitor_uses_beeps_only(tmp_path: Path, monkeypatch) -> None:
    # Imported through the service test module, which loads the services package in a working order.
    import backend.app.services.local_monitoring_service as service_module
    from backend.tests.test_local_monitoring_service import (
        LocalMonitoringConfig,
        LocalMonitoringService,
        ProfileStore,
    )

    created = []

    def fake_engine(**kwargs):
        created.append(kwargs)
        return AudioWarningEngine(backend=MockAudioBackend(), **kwargs)

    monkeypatch.setattr(service_module, "AudioWarningEngine", fake_engine)
    svc = LocalMonitoringService(
        config=LocalMonitoringConfig(driver_id="beeps", cnn_shadow_enabled=False),
        store=ProfileStore(storage_dir=tmp_path / "profiles"),
        settings_store=AudioSettingsStore(settings_file=tmp_path / "audio.json"),
    )
    try:
        assert created == [{"voice_enabled": False}]
    finally:
        svc.close()
