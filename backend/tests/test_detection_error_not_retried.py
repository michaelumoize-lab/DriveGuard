"""
E3 regression: an internal TypeError inside face detection must surface, not trigger a retry.

`LocalMonitoringService.process_frame()` used to catch TypeError from `landmarker.detect()` and
call it again with the same timestamp. MediaPipe VIDEO mode rejects a repeated timestamp, so the
original error was replaced by a second, misleading one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.tests.test_end_to_end_authoritative_pipeline import _make_sharp_frame
from backend.tests.test_local_monitoring_service import _build_service


class _FailingLandmarker:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame, timestamp_ms: int = 0, color_format: str = "BGR"):
        self.calls += 1
        raise TypeError("internal failure inside detect")

    def close(self) -> None:
        pass


def test_type_error_in_detect_is_raised_once_not_retried(tmp_path: Path) -> None:
    svc = _build_service(tmp_path, driver_id="e3_driver")
    stub = _FailingLandmarker()
    svc.landmarker = stub
    try:
        with pytest.raises(TypeError, match="internal failure inside detect"):
            svc.process_frame(
                frame_bgr=_make_sharp_frame(),
                timestamp_ms=1000.0,
                frame_width=1280,
                frame_height=720,
            )
        assert stub.calls == 1, "detect() must be called exactly once per frame"
    finally:
        svc.landmarker = None
        svc.close()
