"""
DriveGuard: USB link to the ESP32 alert unit (light, screen, buzzer and button).

Sends the current alert state to the ESP32 and receives button presses. The message format is in
docs/05_embedded_hardware_subsystem.md section 4; the firmware is in firmware/driveguard_alert_unit/.

All serial work happens on a background thread, so a slow or unplugged ESP32 never delays the
camera loop. The ESP32 is an extra output: laptop alerts keep working without it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Deque, List, Optional

from backend.app.alerts.alert_state import AlertState
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState

logger = logging.getLogger("driveguard.esp32_controller")

FRAME_SIZE = 8
HOST_MAGIC = 0xAA
MCU_MAGIC = 0xBB
FRAME_FOOTER = 0x55
PERCLOS_UNKNOWN = 255
ZONE_UNKNOWN = 4
ZONE_CODES = {"CENTER": 0, "LEFT_MIRROR": 1, "RIGHT_MIRROR": 2, "DASHBOARD": 3}

FLAG_ACK_PRESSED = 0x01
FLAG_ESCALATED = 0x02
FLAG_FALSE_ALARM = 0x40
FLAG_CALIBRATE = 0x80

BAUD_RATE = 115200
SEND_INTERVAL_SEC = 0.1
POLL_INTERVAL_SEC = 0.01
RECONNECT_INTERVAL_SEC = 2.0
ONLINE_TIMEOUT_SEC = 1.0
NO_REPLY_WARNING_SEC = 5.0
# The engine accepts camera frames up to 1500 ms apart. With no result for longer than that we stop
# sending, so the ESP32 reports a lost link instead of showing an old state.
RESULT_MAX_AGE_SEC = 1.5

# A calibration request made while paused must not start calibration later, on resume.
CALIBRATE_REQUEST_MAX_AGE_SEC = 1.0

# USB chips used on ESP32 boards: CP210x, CH340, CH9102, FTDI.
ESP32_USB_IDS = {(0x10C4, 0xEA60), (0x1A86, 0x7523), (0x1A86, 0x55D4), (0x0403, 0x6001)}


class UnitState(IntEnum):
    """Alert states understood by the ESP32."""

    NORMAL = 0
    ATTENTION = 1
    WARNING = 2
    CRITICAL = 3
    STANDBY = 4
    DEGRADED = 5


@dataclass(frozen=True)
class UnitStatus:
    """What the ESP32 should show."""

    state: UnitState
    perclos: int = PERCLOS_UNKNOWN
    zone: int = ZONE_UNKNOWN
    fps: int = 0


@dataclass(frozen=True)
class UnitReply:
    """One message received from the ESP32."""

    flags: int
    reaction_ms: int
    state: int
    sequence: int


def choose_unit_state(
    operational_state: OperationalState, live_state: DrowsinessState, alert_state: AlertState
) -> UnitState:
    """
    Pick the state to show. `alert_state` stays on for up to a minute after the driver recovers,
    so an alarm sounds only while `live_state` still reports the danger.
    """
    if operational_state in (OperationalState.CALIBRATION_REQUIRED, OperationalState.CALIBRATING):
        return UnitState.STANDBY
    if live_state == DrowsinessState.INSUFFICIENT_DATA:
        # Losing sight of the driver during an alarm is not evidence of recovery.
        return UnitState(alert_state.severity) if alert_state.severity >= 2 else UnitState.DEGRADED
    if live_state == DrowsinessState.CRITICAL_WARNING:
        return UnitState.CRITICAL
    if live_state == DrowsinessState.DROWSINESS_WARNING:
        return UnitState.WARNING
    if live_state == DrowsinessState.ATTENTION or alert_state != AlertState.NORMAL:
        return UnitState.ATTENTION
    return UnitState.NORMAL


def _checksum(frame: bytes) -> int:
    result = 0
    for value in frame[1:6]:
        result ^= value
    return result


def encode_status(status: UnitStatus, sequence: int) -> bytes:
    """Build the 8-byte laptop-to-ESP32 message."""
    body = bytes([HOST_MAGIC, status.state, status.perclos, status.zone, status.fps, sequence & 0xFF])
    return body + bytes([_checksum(body), FRAME_FOOTER])


class ReplyParser:
    """Finds valid ESP32 messages in a stream that may contain damaged or unrelated bytes."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> List[UnitReply]:
        """Add received bytes and return the messages they complete."""
        self._buffer.extend(data)
        replies: List[UnitReply] = []
        while True:
            start = self._buffer.find(MCU_MAGIC)
            if start < 0:
                self._buffer.clear()
                return replies
            del self._buffer[:start]
            if len(self._buffer) < FRAME_SIZE:
                return replies
            frame = bytes(self._buffer[:FRAME_SIZE])
            if frame[7] != FRAME_FOOTER or frame[6] != _checksum(frame):
                del self._buffer[0]
                continue
            del self._buffer[:FRAME_SIZE]
            replies.append(
                UnitReply(
                    flags=frame[1],
                    reaction_ms=int.from_bytes(frame[2:4], "big"),
                    state=frame[4],
                    sequence=frame[5],
                )
            )


def find_esp32_port() -> Optional[str]:
    """Return the first port with a USB chip used on ESP32 boards."""
    from serial.tools import list_ports

    for port in list_ports.comports():
        if (port.vid, port.pid) in ESP32_USB_IDS:
            return port.device
    return None


def open_serial_port(port: str) -> Any:
    """Open the port without holding the ESP32 in reset."""
    import serial

    link = serial.Serial(baudrate=BAUD_RATE, timeout=0, write_timeout=0.5)
    link.port = port
    link.dtr = False
    link.rts = False
    link.open()
    return link


class Esp32Controller:
    """Keeps the ESP32 up to date from a background thread. Use port "auto" to find it by USB chip."""

    def __init__(
        self,
        port: str = "auto",
        open_port: Callable[[str], Any] = open_serial_port,
        find_port: Callable[[], Optional[str]] = find_esp32_port,
    ) -> None:
        self._port = port
        self._open_port = open_port
        self._find_port = find_port
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._status: Optional[UnitStatus] = None
        self._status_at = 0.0
        self._never_expires = False
        self._fps = 0.0
        self._last_reply_at: Optional[float] = None
        self._reactions: Deque[int] = deque(maxlen=16)
        self._false_alarm_presses = 0
        self._calibrate_requested_at: Optional[float] = None
        self._sequence = 0

    @property
    def is_online(self) -> bool:
        """True while the ESP32 is answering."""
        with self._lock:
            return self._last_reply_at is not None and time.monotonic() - self._last_reply_at < ONLINE_TIMEOUT_SEC

    def start(self) -> None:
        """Start the background thread. Does nothing if it is running."""
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="driveguard-esp32", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the background thread and release the port."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def publish(self, state: UnitState, perclos_pct: Optional[float], pose_zone: str) -> None:
        """Record the newest detection result. Returns at once."""
        now = time.monotonic()
        with self._lock:
            elapsed = now - self._status_at
            if self._status is not None and 0.0 < elapsed < RESULT_MAX_AGE_SEC:
                rate = 1.0 / elapsed
                self._fps = rate if self._fps == 0.0 else 0.9 * self._fps + 0.1 * rate
            changed = self._status is None or self._status.state != state
            self._status = UnitStatus(
                state=state,
                perclos=PERCLOS_UNKNOWN if perclos_pct is None else min(100, max(0, round(perclos_pct))),
                zone=ZONE_CODES.get(pose_zone, ZONE_UNKNOWN),
                fps=min(60, round(self._fps)),
            )
            self._status_at = now
            self._never_expires = False
        if changed:
            self._wake.set()

    def standby(self) -> None:
        """Show standby until the next result, for a deliberate pause."""
        with self._lock:
            self._status = UnitStatus(UnitState.STANDBY)
            self._status_at = time.monotonic()
            self._never_expires = True
        self._wake.set()

    def take_reaction_times(self) -> List[int]:
        """Return the reaction time (ms) of each new button acknowledgement."""
        with self._lock:
            reactions = list(self._reactions)
            self._reactions.clear()
        return reactions

    def take_false_alarm_presses(self) -> int:
        """Return how many alerts the driver marked as wrong since the last call."""
        with self._lock:
            presses = self._false_alarm_presses
            self._false_alarm_presses = 0
        return presses

    def take_calibration_request(self) -> bool:
        """Return True once after the driver holds the calibrate button."""
        with self._lock:
            requested_at = self._calibrate_requested_at
            self._calibrate_requested_at = None
        return requested_at is not None and time.monotonic() - requested_at <= CALIBRATE_REQUEST_MAX_AGE_SEC

    def _current_status(self) -> Optional[UnitStatus]:
        with self._lock:
            is_fresh = self._never_expires or time.monotonic() - self._status_at <= RESULT_MAX_AGE_SEC
            return self._status if is_fresh else None

    def _run(self) -> None:
        problem: Optional[str] = None
        while not self._stop.is_set():
            link = None
            try:
                port = self._find_port() if self._port == "auto" else self._port
                if port is None:
                    raise OSError("no ESP32 USB port found")
                link = self._open_port(port)
                logger.info("ESP32 alert unit: opened %s.", port)
                problem = None
                self._exchange(link)
            except (OSError, ImportError) as exc:  # serial.SerialException is an OSError
                if str(exc) != problem:
                    problem = str(exc)
                    logger.warning("ESP32 alert unit offline (%s). Laptop alerts still work; retrying.", exc)
            finally:
                if link is not None:
                    try:
                        link.close()
                    except OSError:
                        pass
                with self._lock:
                    self._last_reply_at = None
            self._stop.wait(RECONNECT_INTERVAL_SEC)

    def _exchange(self, link: Any) -> None:
        """Send and receive until stopped or the port fails."""
        parser = ReplyParser()
        next_send = 0.0
        first_send: Optional[float] = None
        warned = False

        while not self._stop.is_set():
            woken = self._wake.wait(POLL_INTERVAL_SEC)
            self._wake.clear()
            now = time.monotonic()

            if woken or now >= next_send:
                status = self._current_status()
                if status is not None:
                    link.write(encode_status(status, self._sequence))
                    self._sequence = (self._sequence + 1) & 0xFF
                    first_send = now if first_send is None else first_send
                next_send = now + SEND_INTERVAL_SEC

            waiting = link.in_waiting
            if waiting:
                self._handle_replies(parser.feed(link.read(waiting)))

            if not warned and first_send is not None and now - first_send > NO_REPLY_WARNING_SEC and not self.is_online:
                warned = True
                logger.warning("The ESP32 is not answering. Is driveguard_alert_unit uploaded to it?")

    def _handle_replies(self, replies: List[UnitReply]) -> None:
        if not replies:
            return
        with self._lock:
            if self._last_reply_at is None:
                logger.info("ESP32 alert unit online.")
            self._last_reply_at = time.monotonic()
            self._reactions.extend(reply.reaction_ms for reply in replies if reply.flags & FLAG_ACK_PRESSED)
            if any(reply.flags & FLAG_CALIBRATE for reply in replies):
                self._calibrate_requested_at = self._last_reply_at
            self._false_alarm_presses += sum(bool(reply.flags & FLAG_FALSE_ALARM) for reply in replies)
