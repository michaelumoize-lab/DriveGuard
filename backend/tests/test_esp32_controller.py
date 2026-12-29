"""
Tests for the ESP32 alert unit link, using a simulated board instead of real hardware.

The byte-level examples are the same as in firmware/tests/test_alert_unit.cpp, so the Python and
ESP32 sides are checked against one format.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np
import pytest

from backend.app.alerts import esp32_controller
from backend.app.alerts.alert_dispatcher import ACKNOWLEDGE_SILENCE_MS, AlertDispatcher
from backend.app.alerts.alert_state import AlertState, AlertTransition
from backend.app.alerts.audio_settings import AudioSettingsStore
from backend.app.alerts.esp32_controller import (
    Esp32Controller,
    ReplyParser,
    UnitReply,
    UnitState,
    UnitStatus,
    choose_unit_state,
    encode_status,
)
from backend.app.alerts.event_logger import AlertEventLogger
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState
from backend.app.services.local_monitoring_service import LocalMonitoringConfig, LocalMonitoringService
from backend.app.services.profile_store import ProfileStore
from backend.app.vision.face_landmarker import FaceLandmarkResult, FaceLandmarkStatus

ACK_REPLY = bytes([0xBB, 0x09, 0x01, 0xE2, 0x02, 0x09, 0x09 ^ 0x01 ^ 0xE2 ^ 0x02 ^ 0x09, 0x55])
FALSE_ALARM_REPLY = bytes([0xBB, 0x40, 0x00, 0x00, 0x01, 0x02, 0x40 ^ 0x01 ^ 0x02, 0x55])
CALIBRATE_REPLY = bytes([0xBB, 0x80, 0x00, 0x00, 0x04, 0x03, 0x80 ^ 0x04 ^ 0x03, 0x55])
HEARTBEAT_REPLY = bytes([0xBB, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x55])


class FakeBoard:
    """Stands in for a serial port with the alert unit on the other end."""

    def __init__(self) -> None:
        self.sent: List[bytes] = []
        self.outgoing = bytearray()
        self.unplugged = False
        self.closed = False
        self._lock = threading.Lock()

    @property
    def in_waiting(self) -> int:
        if self.unplugged:
            raise OSError("device disconnected")
        with self._lock:
            return len(self.outgoing)

    def write(self, data: bytes) -> int:
        if self.unplugged:
            raise OSError("device disconnected")
        with self._lock:
            self.sent.append(data)
            self.outgoing.extend(HEARTBEAT_REPLY)
        return len(data)

    def read(self, size: int) -> bytes:
        with self._lock:
            data = bytes(self.outgoing[:size])
            del self.outgoing[:size]
        return data

    def press_button(self) -> None:
        with self._lock:
            self.outgoing.extend(ACK_REPLY)

    def hold_calibrate(self) -> None:
        with self._lock:
            self.outgoing.extend(CALIBRATE_REPLY)

    def press_false_alarm(self) -> None:
        with self._lock:
            self.outgoing.extend(FALSE_ALARM_REPLY)

    def close(self) -> None:
        self.closed = True


def _transition(
    previous: AlertState, new: AlertState, timestamp_ms: float, is_recovery: bool = False
) -> AlertTransition:
    return AlertTransition(
        timestamp_ms=timestamp_ms,
        previous_state=previous,
        new_state=new,
        severity=new.severity,
        reason=None,
        reason_code=f"TEST_{new.value}",
        is_recovery=is_recovery,
        alert_active=not is_recovery,
        unresolved_alert_state=None,
    )


def _wait_for(condition: Callable[[], bool], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


@pytest.fixture
def board_link(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(esp32_controller, "RECONNECT_INTERVAL_SEC", 0.02)
    boards: List[FakeBoard] = []

    def open_port(_: str) -> FakeBoard:
        boards.append(FakeBoard())
        return boards[-1]

    controller = Esp32Controller("COM9", open_port=open_port)
    yield controller, boards
    controller.stop()


def test_status_message_bytes() -> None:
    status = UnitStatus(UnitState.WARNING, perclos=18, zone=1, fps=28)
    assert encode_status(status, 7) == bytes([0xAA, 0x02, 0x12, 0x01, 0x1C, 0x07, 0x0A, 0x55])
    assert encode_status(status, 256)[5] == 0


def test_reply_parser_handles_split_noisy_and_damaged_data() -> None:
    expected = UnitReply(flags=0x09, reaction_ms=482, state=2, sequence=9)
    parser = ReplyParser()
    assert parser.feed(b"DriveGuard alert unit ready.\r\n" + ACK_REPLY[:3]) == []
    assert parser.feed(ACK_REPLY[3:]) == [expected]

    damaged = bytearray(ACK_REPLY)
    damaged[3] ^= 0x01
    assert parser.feed(bytes(damaged)) == []
    # A message cut short does not swallow the one after it.
    assert parser.feed(ACK_REPLY[:4] + ACK_REPLY + ACK_REPLY) == [expected, expected]


@pytest.mark.parametrize(
    ("operational", "live", "alert", "expected"),
    [
        (OperationalState.CALIBRATION_REQUIRED, DrowsinessState.INSUFFICIENT_DATA, AlertState.NORMAL, "STANDBY"),
        (OperationalState.CALIBRATING, DrowsinessState.INSUFFICIENT_DATA, AlertState.NORMAL, "STANDBY"),
        (OperationalState.MONITORING_ACTIVE, DrowsinessState.NORMAL, AlertState.NORMAL, "NORMAL"),
        (OperationalState.MONITORING_ACTIVE, DrowsinessState.ATTENTION, AlertState.ATTENTION, "ATTENTION"),
        (OperationalState.MONITORING_ACTIVE, DrowsinessState.CRITICAL_WARNING, AlertState.CRITICAL, "CRITICAL"),
        # The alert is still on, but the danger has dropped or ended.
        (OperationalState.MONITORING_ACTIVE, DrowsinessState.DROWSINESS_WARNING, AlertState.CRITICAL, "WARNING"),
        (OperationalState.MONITORING_ACTIVE, DrowsinessState.NORMAL, AlertState.CRITICAL, "ATTENTION"),
        # Losing the face does not cancel an alarm.
        (OperationalState.DEGRADED, DrowsinessState.INSUFFICIENT_DATA, AlertState.CRITICAL, "CRITICAL"),
        (OperationalState.DEGRADED, DrowsinessState.INSUFFICIENT_DATA, AlertState.NORMAL, "DEGRADED"),
    ],
)
def test_choose_unit_state(
    operational: OperationalState, live: DrowsinessState, alert: AlertState, expected: str
) -> None:
    assert choose_unit_state(operational, live, alert).name == expected


def test_publishes_state_and_receives_button_press(board_link: Any) -> None:
    controller, boards = board_link
    controller.start()
    controller.publish(UnitState.CRITICAL, perclos_pct=41.6, pose_zone="DASHBOARD")
    assert _wait_for(lambda: controller.is_online)
    assert boards[0].sent[0][1:4] == bytes([3, 42, 3])

    boards[0].press_button()
    reactions: List[int] = []
    assert _wait_for(lambda: bool(reactions.extend(controller.take_reaction_times()) or reactions))
    assert reactions == [482]
    assert controller.take_reaction_times() == []


def test_unknown_values_are_marked_unknown(board_link: Any) -> None:
    controller, boards = board_link
    controller.publish(UnitState.DEGRADED, perclos_pct=None, pose_zone="UNKNOWN")
    controller.start()
    assert _wait_for(lambda: bool(boards and boards[0].sent))
    assert boards[0].sent[0][1:4] == bytes([5, 255, 4])


def test_stops_sending_when_detection_freezes_but_not_when_paused(
    board_link: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(esp32_controller, "RESULT_MAX_AGE_SEC", 0.2)
    controller, boards = board_link
    controller.start()
    controller.publish(UnitState.NORMAL, 5.0, "CENTER")
    assert _wait_for(lambda: bool(boards and boards[0].sent))

    time.sleep(0.4)
    count = len(boards[0].sent)
    time.sleep(0.3)
    assert len(boards[0].sent) == count

    controller.standby()
    time.sleep(0.5)
    assert len(boards[0].sent) >= count + 3
    assert boards[0].sent[-1][1] == UnitState.STANDBY


def test_reconnects_after_unplugging(board_link: Any) -> None:
    controller, boards = board_link
    controller.start()
    controller.publish(UnitState.NORMAL, 5.0, "CENTER")
    assert _wait_for(lambda: controller.is_online)
    boards[0].unplugged = True
    assert _wait_for(lambda: len(boards) == 2)
    assert boards[0].closed
    controller.publish(UnitState.WARNING, 5.0, "CENTER")
    assert _wait_for(lambda: controller.is_online)


def test_missing_board_is_reported_once(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(esp32_controller, "RECONNECT_INTERVAL_SEC", 0.01)
    searches: List[int] = []

    def find_port() -> Optional[str]:
        searches.append(1)
        return None

    controller = Esp32Controller("auto", find_port=find_port)
    with caplog.at_level(logging.WARNING):
        controller.start()
        controller.publish(UnitState.NORMAL, 0.0, "CENTER")
        assert _wait_for(lambda: len(searches) >= 5)
        controller.stop()
    assert not controller.is_online
    assert sum("offline" in record.message for record in caplog.records) == 1


class _SirenRecorder:
    voice_enabled = False
    critical_bypasses_mute = True

    def __init__(self) -> None:
        self.siren = False

    def set_enabled(self, enabled: bool) -> None: ...

    def cancel_obsolete(self, target_state: AlertState) -> None: ...

    def silence_above(self, severity: int) -> None: ...

    def enqueue_alert(self, **_: Any) -> bool:
        return True

    def start_critical_siren(self) -> bool:
        self.siren = True
        return True

    def stop_critical_siren(self) -> None:
        self.siren = False


def test_acknowledge_quiets_the_laptop_siren_only_briefly(tmp_path: Path) -> None:
    audio = _SirenRecorder()
    dispatcher = AlertDispatcher(
        audio_engine=audio,  # type: ignore[arg-type]
        settings_store=AudioSettingsStore(tmp_path / "audio.json"),
        event_logger=AlertEventLogger(tmp_path / "alerts.jsonl"),
    )

    def critical_frame(timestamp_ms: float, transition: Optional[AlertTransition] = None) -> bool:
        dispatcher.dispatch(transition, AlertState.CRITICAL, timestamp_ms, critical_condition_active=True)
        return audio.siren

    assert critical_frame(1000.0)
    dispatcher.acknowledge(1500.0)
    assert not audio.siren
    assert not critical_frame(1500.0 + ACKNOWLEDGE_SILENCE_MS - 1)
    assert critical_frame(1500.0 + ACKNOWLEDGE_SILENCE_MS)

    dispatcher.acknowledge(5000.0)
    assert critical_frame(5100.0, _transition(AlertState.WARNING, AlertState.CRITICAL, 5100.0))


def test_service_logs_both_buttons_without_resetting_the_alert(tmp_path: Path, board_link: Any) -> None:
    controller, boards = board_link
    event_logger = AlertEventLogger(tmp_path / "alerts.jsonl")
    logged: List[dict] = []
    original = event_logger.log_event

    def record(**kwargs: Any) -> Any:
        logged.append(kwargs)
        return original(**kwargs)

    event_logger.log_event = record  # type: ignore[method-assign]
    service = LocalMonitoringService(
        config=LocalMonitoringConfig(driver_id="esp32_driver"),
        store=ProfileStore(tmp_path / "profiles"),
        enable_landmarker=False,
        enable_shadow_worker=False,
        enable_audio=False,
        event_logger=event_logger,
        settings_store=AudioSettingsStore(tmp_path / "audio.json"),
        auto_load_profile=False,
        alert_unit=controller,
    )
    service.alert_manager._current_state = AlertState.CRITICAL
    no_face = FaceLandmarkResult(
        has_face=False,
        landmarks=(),
        presence_confidence=0.0,
        timestamp_ms=1000,
        status=FaceLandmarkStatus.INSUFFICIENT_DATA,
        inference_latency_ms=0.0,
        reasons=(),
    )
    image = np.full((48, 64, 3), 120, dtype=np.uint8)
    try:
        service.process_frame(image, timestamp_ms=1000.0, landmark_result_override=no_face)
        assert _wait_for(lambda: controller.is_online)
        assert boards[0].sent[0][1] == UnitState.STANDBY  # not calibrated yet

        boards[0].press_button()
        assert _wait_for(lambda: len(controller._reactions) == 1)
        service.process_frame(image, timestamp_ms=1100.0, landmark_result_override=no_face)

        presses = [entry for entry in logged if entry["reason_code"] == "DRIVER_ACKNOWLEDGED"]
        assert len(presses) == 1 and presses[0]["details"] == {"reaction_ms": 482}
        assert service.alert_manager.current_state == AlertState.CRITICAL

        # The mark belongs to the WARNING, not to the later step down to ATTENTION.
        manager = service.alert_manager
        manager._record_transition(_transition(AlertState.NORMAL, AlertState.WARNING, 900.0))
        manager._record_transition(_transition(AlertState.WARNING, AlertState.ATTENTION, 1050.0, is_recovery=True))
        boards[0].press_false_alarm()
        assert _wait_for(lambda: controller._false_alarm_presses == 1)
        service.process_frame(image, timestamp_ms=1200.0, landmark_result_override=no_face)
        service.process_frame(image, timestamp_ms=1300.0, landmark_result_override=no_face)

        marks = [entry for entry in logged if entry["reason_code"] == "DRIVER_MARKED_FALSE_ALARM"]
        assert [mark["details"] for mark in marks] == [
            {"alert_state": "WARNING", "alert_reason_code": "TEST_WARNING", "alert_timestamp_ms": 900.0}
        ]
        assert manager.current_state == AlertState.CRITICAL
    finally:
        service.close()
    assert boards[-1].closed


def test_calibration_request_expires(board_link: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    controller, boards = board_link
    controller.start()
    controller.publish(UnitState.NORMAL, 5.0, "CENTER")
    assert _wait_for(lambda: controller.is_online)
    boards[0].hold_calibrate()
    assert _wait_for(controller.take_calibration_request)
    assert not controller.take_calibration_request()

    monkeypatch.setattr(esp32_controller, "CALIBRATE_REQUEST_MAX_AGE_SEC", 0.01)
    boards[0].hold_calibrate()
    assert _wait_for(lambda: controller._calibrate_requested_at is not None)
    time.sleep(0.05)
    assert not controller.take_calibration_request()


def test_calibrate_button_starts_cancels_and_is_refused_during_an_alarm(tmp_path: Path, board_link: Any) -> None:
    controller, boards = board_link
    service = LocalMonitoringService(
        config=LocalMonitoringConfig(driver_id="esp32_driver"),
        store=ProfileStore(tmp_path / "profiles"),
        enable_landmarker=False,
        enable_shadow_worker=False,
        enable_audio=False,
        enable_event_logging=False,
        auto_load_profile=False,
        alert_unit=controller,
    )
    no_face = FaceLandmarkResult(
        has_face=False,
        landmarks=(),
        presence_confidence=0.0,
        timestamp_ms=1000,
        status=FaceLandmarkStatus.INSUFFICIENT_DATA,
        inference_latency_ms=0.0,
        reasons=(),
    )
    image = np.full((48, 64, 3), 120, dtype=np.uint8)
    clock = [1000.0]

    def next_frame() -> Any:
        clock[0] += 50.0
        return service.process_frame(image, timestamp_ms=clock[0], landmark_result_override=no_face)

    def hold_button() -> None:
        boards[0].hold_calibrate()
        assert _wait_for(lambda: controller._calibrate_requested_at is not None)
        next_frame()

    try:
        next_frame()
        assert _wait_for(lambda: controller.is_online)
        assert boards[0].sent[-1][1:4:2] == bytes([UnitState.STANDBY, 4])  # not calibrating

        hold_button()
        assert service.is_calibrating
        next_frame()
        assert _wait_for(lambda: boards[0].sent[-1][1:4:2] == bytes([UnitState.STANDBY, 0]))  # look ahead

        hold_button()
        assert not service.is_calibrating
        assert next_frame().calibration_rejection_reason == "Cancelled by driver"

        service._toggle_calibration(clock[0], UnitState.CRITICAL, is_mirrored=True)
        assert not service.is_calibrating
    finally:
        service.close()
