"""Regression tests: restarting a running camera session, and the desktop camera-lost warning."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import List

import numpy as np

from backend.app.alerts.audio_warning_engine import AudioWarningEngine
from backend.app.camera.standby_view import render_camera_lost_frame
from backend.app.services.local_camera_controller import LocalCameraController
from backend.app.services.local_db import LocalDB


class _Camera:
    is_flip_horizontal = True

    def __init__(self) -> None:
        self.opened = False
        self.readers: set[int] = set()

    def open(self) -> bool:
        self.opened = True
        return True

    def close(self) -> None:
        self.opened = False

    def is_opened(self) -> bool:
        return self.opened

    def read(self):
        self.readers.add(threading.get_ident())
        return True, SimpleNamespace(
            frame=np.zeros((4, 4, 3), np.uint8), timestamp_ms=time.time() * 1000.0, frame_index=1
        )


class _Service:
    """Holds the controller lock inside process_frame, like the real (slow) engine."""

    is_calibrating = False
    calibrated_profile_id = None

    def __init__(self, entered: threading.Event) -> None:
        self._entered = entered

    def process_frame(self, **_kwargs):
        self._entered.set()
        time.sleep(0.05)
        raise RuntimeError("stub: no result needed")

    def get_session_aggregates(self) -> dict:
        return {}

    def close(self) -> None:
        pass


def test_restart_while_running_is_fast_and_leaves_one_capture_thread(tmp_path):
    cameras: List[_Camera] = []
    entered = threading.Event()

    def camera_factory(**_kwargs):
        cameras.append(_Camera())
        return cameras[-1]

    controller = LocalCameraController(
        db=LocalDB(tmp_path / "t.db"),
        store=SimpleNamespace(get_profile=lambda _driver: None),
        camera_factory=camera_factory,
        service_factory=lambda _cfg, _store: _Service(entered),
    )
    try:
        controller.start()
        for _ in range(5):
            # Restart exactly while the capture thread is busy with a frame (the old deadlock).
            entered.clear()
            assert entered.wait(2.0)
            old_thread = controller._capture_thread
            began = time.monotonic()
            controller.start()
            assert time.monotonic() - began < 2.0
            assert not old_thread.is_alive()
            assert not cameras[-2].opened
        time.sleep(0.2)
        assert len(cameras[-1].readers) == 1
    finally:
        controller.stop()
    assert not cameras[-1].opened


def test_camera_lost_tone_is_the_system_tone_and_yields_to_the_siren():
    played = []

    class _Backend:
        def play_wav(self, path, interrupt_check=None):
            played.append(path.name)
            return True

        def stop(self):
            pass

        def is_playing(self):
            return False

    engine = AudioWarningEngine(backend=_Backend(), voice_enabled=False)
    try:
        assert engine.play_camera_lost_tone()
        deadline = time.monotonic() + 2.0
        while not played and time.monotonic() < deadline:
            time.sleep(0.01)
        assert played == ["system_tone.wav"]

        assert engine.start_critical_siren()
        assert not engine.play_camera_lost_tone()
        assert engine.is_siren_active
    finally:
        engine.shutdown()


def test_camera_lost_frame_replaces_the_frozen_picture():
    for shape in ((900, 1600, 3), (480, 640, 3), (640, 360, 3)):
        live = np.full(shape, 200, np.uint8)
        lost = render_camera_lost_frame(live, 3.0)
        assert lost.shape == live.shape
        assert live.min() == 200  # the caller's image is not modified
        assert lost[2, 2].max() < 80
