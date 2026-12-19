"""
Unit tests for DriveGuard Session Recorder Subsystem.
"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.app.camera.session_recorder import CSV_COLUMNS, SessionRecorder


class TestSessionRecorder(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_recorder_lifecycle_creates_expected_files_and_schema(self) -> None:
        recorder = SessionRecorder(
            base_dir=self.base_path,
            session_id="test_session_01",
            driver_id="driver_test",
            frame_width=320,
            frame_height=240,
            fps=30.0,
            profile_metadata={"active_profile": "driver_alpha"},
        )
        self.assertFalse(recorder.is_recording)
        self.assertTrue(recorder.start())
        self.assertTrue(recorder.is_recording)

        # Record 10 dummy frames
        for i in range(10):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            # Draw a simple white square
            frame[50:100, 50:100] = 255
            telemetry = {
                "face_detected": True,
                "face_status": "TRACKING",
                "presence_confidence": 0.98,
                "pose_zone": "CENTER" if i < 5 else "LEFT_MIRROR",
                "pitch_deg": -1.5,
                "yaw_deg": 18.0 if i >= 5 else 2.0,
                "roll_deg": 0.5,
                "rel_pitch_deg": 0.0,
                "rel_yaw_deg": 16.0 if i >= 5 else 0.0,
                "rel_roll_deg": 0.5,
                "ear_left": 0.28,
                "ear_right": 0.29,
                "ear_compensated": 0.285,
                "ear_closure_threshold": 0.21,
                "is_eye_closed": False,
                "is_geometric_valid": True,
                "mar": 0.08,
                "is_yawning": False,
                "total_blinks": 2,
                "total_yawns": 0,
                "perclos_pct": 5.2,
                "drowsiness_state": "NORMAL",
                "drowsiness_severity": 0,
                "primary_reason": "ALL_METRICS_NOMINAL",
                "luminance": 120.5,
                "blur_variance": 450.0,
                "optical_status": "EXCELLENT",
                "inference_latency_ms": 12.4,
            }
            recorder.record_frame(frame, timestamp_ms=1000.0 + i * 33.3, telemetry=telemetry)

        self.assertEqual(recorder.frame_count, 10)
        summary = recorder.stop()
        self.assertFalse(recorder.is_recording)
        self.assertEqual(summary["total_frames"], 10)
        self.assertEqual(summary["status"], "COMPLETED")

        # Verify files exist on disk
        session_dir = self.base_path / "test_session_01"
        self.assertTrue(session_dir.is_dir())
        self.assertTrue((session_dir / "stream.mp4").is_file() or (session_dir / "stream.avi").is_file())
        self.assertTrue((session_dir / "telemetry.csv").is_file())
        self.assertTrue((session_dir / "telemetry.jsonl").is_file())
        self.assertTrue((session_dir / "session_metadata.json").is_file())

        # Verify CSV content
        with open(session_dir / "telemetry.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, CSV_COLUMNS)
            rows = list(reader)
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[0]["frame_id"], "1")
            self.assertEqual(rows[0]["pose_zone"], "CENTER")
            self.assertEqual(rows[5]["frame_id"], "6")
            self.assertEqual(rows[5]["pose_zone"], "LEFT_MIRROR")

        # Verify JSONL lines count
        with open(session_dir / "telemetry.jsonl", "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(lines), 10)
            self.assertEqual(lines[9]["frame_id"], 10)

    def test_video_keeps_real_time_when_processing_is_slower_than_video_fps(self) -> None:
        """Frames arriving at ~14 FPS into a 30 FPS video are repeated, so playback is real time."""
        import cv2

        from backend.app.camera.session_recorder import VIDEO_TIMING_TIMESTAMP_PACED, video_frame_index

        recorder = SessionRecorder(
            base_dir=self.base_path, session_id="paced", frame_width=160, frame_height=120, fps=30.0, video_fps=30.0
        )
        self.assertTrue(recorder.start())
        t0 = 5000.0
        n = 42  # 3 s at 14 FPS
        timestamps = [t0 + i * (1000.0 / 14.0) for i in range(n)]
        for i, ts in enumerate(timestamps):
            frame = np.full((120, 160, 3), (i * 6) % 256, dtype=np.uint8)  # brightness encodes the row
            recorder.record_frame(frame, timestamp_ms=ts, telemetry={})
        summary = recorder.stop()

        expected_frames = video_frame_index(timestamps[-1], t0, 30.0) + 1
        self.assertEqual(summary["video_frames"], expected_frames)
        self.assertEqual(summary["video_timing"], VIDEO_TIMING_TIMESTAMP_PACED)
        self.assertEqual(summary["first_timestamp_ms"], t0)

        cap = cv2.VideoCapture(str(recorder.video_path))
        video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = video_frames / cap.get(cv2.CAP_PROP_FPS)
        self.assertEqual(video_frames, expected_frames)
        # Video duration matches the recorded time span (within one video frame).
        self.assertAlmostEqual(duration_s, (timestamps[-1] - t0) / 1000.0 + 1 / 30.0, delta=1 / 30.0)

        # Each telemetry row maps to a video frame that shows that row's image.
        for i in (0, 1, 7, 20, n - 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_index(timestamps[i], t0, 30.0))
            ok, img = cap.read()
            self.assertTrue(ok)
            self.assertAlmostEqual(float(img.mean()), (i * 6) % 256, delta=4)
        cap.release()

    def test_default_video_is_small_and_15_fps(self) -> None:
        import cv2

        from backend.app.camera.session_recorder import video_frame_index

        recorder = SessionRecorder(
            base_dir=self.base_path, session_id="small", frame_width=1280, frame_height=720, fps=30.0
        )
        self.assertEqual((recorder.video_width, recorder.video_height, recorder.video_fps), (640, 360, 15.0))
        self.assertTrue(recorder.start())
        t0 = 0.0
        timestamps = [t0 + i * 100.0 for i in range(31)]  # 3 s at 10 FPS
        for i, ts in enumerate(timestamps):
            recorder.record_frame(np.full((720, 1280, 3), (i * 8) % 256, dtype=np.uint8), timestamp_ms=ts, telemetry={})
        summary = recorder.stop()
        self.assertEqual(summary["video_resolution"], [640, 360])
        self.assertEqual(summary["video_frames"], video_frame_index(timestamps[-1], t0, 15.0) + 1)
        cap = cv2.VideoCapture(str(recorder.video_path))
        self.assertEqual((int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))), (640, 360))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), summary["video_frames"])
        for i in (0, 10, 30):
            cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_index(timestamps[i], t0, 15.0))
            ok, img = cap.read()
            self.assertTrue(ok)
            self.assertAlmostEqual(float(img.mean()), (i * 8) % 256, delta=4)
        cap.release()

    def test_slow_writer_never_blocks_and_keeps_frame_count(self) -> None:
        """A writer that falls behind drops frames (previous frame repeated) instead of stalling detection."""
        import threading
        import time
        from unittest import mock

        import cv2

        from backend.app.camera import session_recorder as sr

        gate = threading.Event()
        real_worker = sr.SessionRecorder._video_worker

        def slow_worker(writer, q):
            gate.wait(5.0)  # writer stuck until the frames have been recorded
            real_worker(writer, q)

        with (
            mock.patch.object(sr, "VIDEO_QUEUE_MAX", 3),
            mock.patch.object(sr.SessionRecorder, "_video_worker", staticmethod(slow_worker)),
        ):
            recorder = sr.SessionRecorder(
                base_dir=self.base_path, session_id="slow", frame_width=160, frame_height=120, fps=30.0
            )
            self.assertTrue(recorder.start())
            start = time.perf_counter()
            timestamps = [i * 100.0 for i in range(20)]
            for i, ts in enumerate(timestamps):
                recorder.record_frame(np.full((120, 160, 3), i * 10, dtype=np.uint8), timestamp_ms=ts, telemetry={})
            elapsed = time.perf_counter() - start
            gate.set()
            summary = recorder.stop()

        self.assertLess(elapsed, 1.0)  # recording 20 frames did not wait for the stuck writer
        self.assertGreater(summary["video_frames_dropped"], 0)
        expected = sr.video_frame_index(timestamps[-1], 0.0, recorder.video_fps) + 1
        self.assertEqual(summary["video_frames"], expected)
        cap = cv2.VideoCapture(str(recorder.video_path))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), expected)
        cap.release()


if __name__ == "__main__":
    unittest.main()
