"""C4 regression: the local Python controller reports a lost camera stream, once, and its recovery."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from backend.app.intelligence.reason_codes import OperationalState
from backend.app.services.local_camera_controller import LocalCameraController
from backend.app.services.local_db import LocalDB


class _FlakyCamera:
    """Delivers frames while `delivering` is set; otherwise every read fails."""

    is_flip_horizontal = True

    def __init__(self) -> None:
        self.opened = False
        self.delivering = threading.Event()
        self.delivering.set()

    def open(self) -> bool:
        self.opened = True
        return True

    def close(self) -> None:
        self.opened = False

    def is_opened(self) -> bool:
        return self.opened

    def read(self):
        if not self.delivering.is_set():
            return False, None
        return True, SimpleNamespace(
            frame=np.zeros((4, 4, 3), np.uint8), timestamp_ms=time.time() * 1000.0, frame_index=1
        )


class _Service:
    is_calibrating = False
    calibrated_profile_id = "profile-1"

    def process_frame(self, **_kwargs):
        raise RuntimeError("stub: frame results are not needed for camera-state tests")

    def get_session_aggregates(self) -> dict:
        return {}

    def close(self) -> None:
        pass


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _controller(tmp_path, camera: _FlakyCamera):
    controller = LocalCameraController(
        db=LocalDB(tmp_path / "t.db"),
        store=SimpleNamespace(get_profile=lambda _driver: None),
        camera_factory=lambda **_kwargs: camera,
        service_factory=lambda _cfg, _store: _Service(),
    )
    controller.CAMERA_STREAM_LOST_AFTER_FAILURES = 5  # keep the test fast
    sent: List[Dict[str, Any]] = []
    controller._broadcast_ws = lambda payload, critical=False: sent.append(dict(payload, _critical=critical))
    return controller, sent


def _stream_events(sent):
    return [p for p in sent if p.get("type") == "STATUS" and "camera_stream_lost" in p]


def test_lost_stream_is_degraded_stale_and_broadcast_once(tmp_path):
    camera = _FlakyCamera()
    controller, sent = _controller(tmp_path, camera)
    try:
        controller.start()
        assert _wait_for(lambda: controller.get_status()["telemetry_age_ms"] is not None)
        assert controller.get_status()["camera_stream_lost"] is False

        camera.delivering.clear()
        assert _wait_for(lambda: controller.get_status()["camera_stream_lost"])
        time.sleep(0.3)  # many more failed reads: still exactly one notification

        status = controller.get_status()
        assert status["operational_state"] == OperationalState.DEGRADED.value
        assert status["latest_telemetry_stale"] is True
        assert status["last_error"] == LocalCameraController.CAMERA_STREAM_LOST_MESSAGE
        assert status["telemetry_age_ms"] >= 100.0

        events = _stream_events(sent)
        assert len(events) == 1
        assert events[0]["camera_stream_lost"] is True
        assert events[0]["operational_state"] == OperationalState.DEGRADED.value
        assert events[0]["_critical"] is True
    finally:
        controller.stop()


def test_first_frame_after_loss_clears_the_error_and_reports_recovery(tmp_path):
    camera = _FlakyCamera()
    controller, sent = _controller(tmp_path, camera)
    try:
        controller.start()
        camera.delivering.clear()
        assert _wait_for(lambda: controller.get_status()["camera_stream_lost"])

        camera.delivering.set()
        assert _wait_for(lambda: not controller.get_status()["camera_stream_lost"])
        status = controller.get_status()
        # The stub service raises on every frame and may record its own error; the camera-loss
        # error itself must be gone.
        assert status["last_error"] != LocalCameraController.CAMERA_STREAM_LOST_MESSAGE
        assert status["latest_telemetry_stale"] is False

        events = _stream_events(sent)
        assert [e["camera_stream_lost"] for e in events] == [True, False]
    finally:
        controller.stop()


def test_a_new_run_starts_without_a_stale_loss(tmp_path):
    camera = _FlakyCamera()
    controller, _sent = _controller(tmp_path, camera)
    try:
        controller.start()
        camera.delivering.clear()
        assert _wait_for(lambda: controller.get_status()["camera_stream_lost"])
        controller.stop()
        assert controller.get_status()["camera_stream_lost"] is False

        camera.delivering.set()
        controller.start()
        status = controller.get_status()
        assert status["camera_stream_lost"] is False
        assert status["last_error"] != LocalCameraController.CAMERA_STREAM_LOST_MESSAGE
    finally:
        controller.stop()
