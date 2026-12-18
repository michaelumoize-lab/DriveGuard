"""
G1 regression: status reads must not wait behind frame inference.

The controller used to run `LocalMonitoringService.process_frame()` while holding its main lock,
so `get_status()`, the MJPEG preview and the WebSocket waited for every MediaPipe call.
Inference now runs under a separate service lock; calibration commands still wait for the
current frame, so they can never change the service mid-frame.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from backend.app.services.local_camera_controller import LocalCameraController
from backend.app.services.local_db import LocalDB
from backend.tests.test_camera_stream_lost_state import _FlakyCamera, _wait_for


class _BlockingService:
    """process_frame() blocks until released, simulating a slow MediaPipe call."""

    is_calibrating = False
    calibrated_profile_id = "profile-1"

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.cancel_calls = 0

    def process_frame(self, **_kwargs):
        self.entered.set()
        self.release.wait(timeout=5.0)
        raise RuntimeError("stub: frame results are not needed for lock tests")

    def cancel_calibration(self) -> None:
        self.cancel_calls += 1

    def get_session_aggregates(self) -> dict:
        return {}

    def close(self) -> None:
        pass


def test_status_is_not_blocked_by_inference_but_calibration_commands_wait(tmp_path) -> None:
    service = _BlockingService()
    controller = LocalCameraController(
        db=LocalDB(tmp_path / "t.db"),
        store=SimpleNamespace(get_profile=lambda _driver: None),
        camera_factory=lambda **_kwargs: _FlakyCamera(),
        service_factory=lambda _cfg, _store: service,
    )
    controller._broadcast_ws = lambda payload, critical=False: None
    try:
        controller.start()
        assert service.entered.wait(timeout=3.0), "capture loop never reached process_frame"

        # Inference is in progress: status must still answer immediately.
        t0 = time.monotonic()
        status = controller.get_status()
        assert time.monotonic() - t0 < 0.5
        assert status["running"] is True

        # A calibration command must wait for the current frame to finish.
        done = threading.Event()
        threading.Thread(target=lambda: (controller.cancel_calibration(), done.set()), daemon=True).start()
        assert not done.wait(timeout=0.3), "calibration command ran while a frame was being processed"
        service.release.set()
        assert done.wait(timeout=3.0)
        assert service.cancel_calls == 1
    finally:
        service.release.set()
        controller.stop()
        assert _wait_for(lambda: controller.get_status()["running"] is False)
