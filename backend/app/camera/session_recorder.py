"""
DriveGuard — Session Recorder Subsystem.

Provides synchronized dual-stream session recording:
1. .mp4 review video (downscaled, constant rate, real-time pacing; encoded on a background thread
   so recording never slows the detection loop).
2. Millisecond-accurate per-frame physiological telemetry (.csv and .jsonl).
3. Session metadata JSON capturing configuration, driver profile, and performance metrics.
"""

from __future__ import annotations

import csv
import json
import logging
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger("driveguard.recorder")

# stream.mp4 is written at a constant frame rate but frames arrive at the (lower, variable)
# processing rate. Each frame is repeated until the next one arrives, so the video plays in real
# time; telemetry row -> video frame is video_frame_index(timestamp_ms, first_timestamp_ms, fps).
VIDEO_TIMING_TIMESTAMP_PACED = "timestamp_paced"

# The video is for checking labels, not for analysis: a small, low-rate video keeps encoding cheap.
# Encoding 1280x720 at 30 FPS on the detection loop cost ~12 ms per written frame and dragged the
# engine from ~14 to 4-10 FPS (pilot recording, 9 Dec 2026).
DEFAULT_VIDEO_FPS = 15.0
DEFAULT_VIDEO_MAX_WIDTH = 640
# Frames waiting for the writer thread (640x360 BGR is ~0.7 MB each).
VIDEO_QUEUE_MAX = 90


def video_frame_index(timestamp_ms: float, first_timestamp_ms: float, fps: float) -> int:
    """0-based stream.mp4 frame showing the telemetry row captured at ``timestamp_ms``."""
    return max(0, int((float(timestamp_ms) - float(first_timestamp_ms)) / 1000.0 * float(fps)))


CSV_COLUMNS = [
    "frame_id",
    "timestamp_ms",
    "face_detected",
    "face_status",
    "presence_confidence",
    "pose_zone",
    "pitch_deg",
    "yaw_deg",
    "roll_deg",
    "rel_pitch_deg",
    "rel_yaw_deg",
    "rel_roll_deg",
    "ear_left",
    "ear_right",
    "ear_weighted",  # yaw-weighted EAR: the value the closure decision is based on
    "ear_compensated",  # pitch-compensated, display/baseline only (does not decide closure)
    "ear_closure_threshold",
    "ear_reopen_threshold",  # recorded for exact evaluation replay
    "perclos_threshold",  # P80 PERCLOS line (None when uncalibrated)
    "is_eye_closed",
    "is_geometric_valid",
    "mar",
    "is_yawning",
    "total_blinks",
    "total_yawns",
    "perclos_pct",
    "drowsiness_state",
    "drowsiness_severity",
    "primary_reason",
    "luminance",
    "blur_variance",
    "optical_status",
    "inference_latency_ms",
    "calibration_fit_status",  # advisory: whether the saved calibration fits today
    "calibration_fit_reason",
    "calibration_fit_open_ear",
]


class SessionRecorder:
    """
    Manages synchronized video and telemetry recording for live driving or benchmarking sessions.
    """

    def __init__(
        self,
        base_dir: str | Path = "data/recordings",
        session_id: Optional[str] = None,
        driver_id: str = "driver_default",
        frame_width: int = 1280,
        frame_height: int = 720,
        fps: float = 30.0,
        profile_metadata: Optional[Dict[str, Any]] = None,
        source_identifier: str = "default",
        video_fps: float = DEFAULT_VIDEO_FPS,
        video_max_width: int = DEFAULT_VIDEO_MAX_WIDTH,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.session_id = session_id or datetime.now(timezone.utc).strftime("session_%Y%m%d_%H%M%S")
        self.driver_id = driver_id
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.fps = max(1.0, float(fps))
        # Video rate never exceeds the camera rate; frame size keeps the aspect ratio (even dims).
        self.video_fps = max(1.0, min(float(video_fps), self.fps))
        scale = min(1.0, float(video_max_width) / max(1, self.frame_width)) if video_max_width > 0 else 1.0
        self.video_width = max(2, int(round(self.frame_width * scale / 2.0)) * 2)
        self.video_height = max(2, int(round(self.frame_height * scale / 2.0)) * 2)
        self.profile_metadata = profile_metadata or {}
        self.source_identifier = str(source_identifier)

        self.session_dir: Path = self.base_dir / self.session_id
        self.video_path: Path = self.session_dir / "stream.mp4"
        self.csv_path: Path = self.session_dir / "telemetry.csv"
        self.jsonl_path: Path = self.session_dir / "telemetry.jsonl"
        self.meta_path: Path = self.session_dir / "session_metadata.json"

        self._is_recording: bool = False
        self._frame_count: int = 0
        self._start_time: float = 0.0
        self._start_iso: str = ""

        self._video_writer: Optional[cv2.VideoWriter] = None
        self._first_timestamp_ms: Optional[float] = None
        # Pacing state (detection thread): the newest frame is held until the next one arrives,
        # because only then is it known how many video frames it must fill.
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_start_index: int = 0
        self._carry_repeats: int = 0  # slots of a frame dropped on a full queue (show previous)
        self._video_frames_written: int = 0  # frames committed to the video (queued)
        self._video_frames_dropped: int = 0
        self._video_queue: Optional["queue.Queue"] = None
        self._video_thread: Optional[threading.Thread] = None
        self._csv_file = None
        self._csv_writer = None
        self._jsonl_file = None

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def elapsed_sec(self) -> float:
        if not self._is_recording:
            return 0.0
        return time.monotonic() - self._start_time

    def start(self) -> bool:
        """Initializes output directory, video writer, and telemetry files."""
        if self._is_recording:
            logger.warning("SessionRecorder already running.")
            return True

        try:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._start_iso = datetime.now(timezone.utc).isoformat()
            self._start_time = time.monotonic()
            self._frame_count = 0
            self._video_frames_written = 0
            self._video_frames_dropped = 0
            self._first_timestamp_ms = None
            self._pending_frame = None
            self._pending_start_index = 0
            self._carry_repeats = 0

            # 1. Initialize Video Writer
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(
                str(self.video_path),
                fourcc,
                self.video_fps,
                (self.video_width, self.video_height),
            )
            if not self._video_writer.isOpened():
                # Fallback to AVI with XVID if mp4v fails
                logger.warning("Failed to open MP4 video writer. Falling back to XVID AVI.")
                self.video_path = self.session_dir / "stream.avi"
                fourcc_avi = cv2.VideoWriter_fourcc(*"XVID")
                self._video_writer = cv2.VideoWriter(
                    str(self.video_path),
                    fourcc_avi,
                    self.video_fps,
                    (self.video_width, self.video_height),
                )
                if not self._video_writer.isOpened():
                    logger.error("Could not initialize VideoWriter for session %s", self.session_id)
                    return False

            # 2. Initialize Telemetry CSV
            self._csv_file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_COLUMNS)
            self._csv_writer.writeheader()
            self._csv_file.flush()

            # 3. Initialize Telemetry JSONL
            self._jsonl_file = open(self.jsonl_path, mode="w", encoding="utf-8")

            # 4. Write Initial Metadata JSON
            meta = {
                "session_id": self.session_id,
                "driver_id": self.driver_id,
                "source_identifier": self.source_identifier,
                "created_at": self._start_iso,
                "target_resolution": [self.frame_width, self.frame_height],
                "target_fps": self.fps,
                "video_fps": self.video_fps,
                "video_resolution": [self.video_width, self.video_height],
                "video_timing": VIDEO_TIMING_TIMESTAMP_PACED,
                "status": "RECORDING",
                "profile_metadata": self.profile_metadata,
            }
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            self._video_queue = queue.Queue(maxsize=VIDEO_QUEUE_MAX)
            self._video_thread = threading.Thread(
                target=self._video_worker,
                args=(self._video_writer, self._video_queue),
                name="dg-video-writer",
                daemon=True,
            )
            self._video_thread.start()

            self._is_recording = True
            logger.info("Started session recording in: %s", self.session_dir)
            return True

        except Exception as e:
            logger.error("Failed to start session recording: %s", e)
            self.stop()
            return False

    def record_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        telemetry: Dict[str, Any],
    ) -> None:
        """Records a video frame and its matching telemetry row."""
        if not self._is_recording:
            return

        self._frame_count += 1
        frame_id = self._frame_count

        # 1. Queue the video frame (encoded on the writer thread), paced to its timestamp
        if self._first_timestamp_ms is None:
            self._first_timestamp_ms = float(timestamp_ms)
        if self._video_queue is not None:
            target_index = video_frame_index(timestamp_ms, self._first_timestamp_ms, self.video_fps)
            if self._pending_frame is not None:
                # The held frame fills every slot up to this frame's slot (at least one, so every
                # telemetry row has a video frame even when frames arrive faster than the video rate).
                self._commit_pending(max(1, target_index - self._pending_start_index))
            # resize() returns a new array, so the held frame is never the caller's reused buffer.
            if (frame.shape[1], frame.shape[0]) != (self.video_width, self.video_height):
                small = cv2.resize(frame, (self.video_width, self.video_height), interpolation=cv2.INTER_AREA)
            else:
                small = frame.copy()
            self._pending_frame = small
            self._pending_start_index = self._video_frames_written

        # 2. Write CSV row
        if self._csv_writer is not None and self._csv_file is not None:
            row: Dict[str, Any] = {"frame_id": frame_id, "timestamp_ms": round(float(timestamp_ms), 2)}
            for col in CSV_COLUMNS:
                if col in ("frame_id", "timestamp_ms"):
                    continue
                val = telemetry.get(col, "")
                if isinstance(val, float):
                    row[col] = round(val, 4)
                else:
                    row[col] = val
            self._csv_writer.writerow(row)
            if frame_id % 30 == 0:
                self._csv_file.flush()

        # 3. Write JSONL line
        if self._jsonl_file is not None:
            json_data = dict(telemetry)
            json_data["frame_id"] = frame_id
            json_data["timestamp_ms"] = round(float(timestamp_ms), 2)
            self._jsonl_file.write(json.dumps(json_data) + "\n")
            if frame_id % 30 == 0:
                self._jsonl_file.flush()

    def _commit_pending(self, count: int) -> None:
        """Hand the held frame to the writer thread, to be written ``count`` times."""
        lead = self._carry_repeats
        try:
            self._video_queue.put_nowait((self._pending_frame, lead, count))
            self._carry_repeats = 0
        except queue.Full:
            # Writer behind: show the previous frame in these slots instead of blocking detection.
            self._carry_repeats += count
            self._video_frames_dropped += 1
            if self._video_frames_dropped == 1:
                logger.warning("Video writer is behind; repeating the previous frame instead of blocking.")
        self._video_frames_written += count
        self._pending_frame = None

    @staticmethod
    def _video_worker(writer: cv2.VideoWriter, q: "queue.Queue") -> None:
        last: Optional[np.ndarray] = None
        while True:
            item = q.get()
            if item is None:
                break
            frame, lead, count = item  # frame None: only repeat the last frame `lead` times
            try:
                if lead and last is not None:
                    for _ in range(lead):
                        writer.write(last)
                for _ in range(count):
                    writer.write(frame)
            except Exception as e:  # never let the writer thread die silently mid-session
                logger.warning("Video write failed: %s", e)
            if frame is not None:
                last = frame

    def _finish_video(self) -> None:
        if self._video_queue is not None:
            if self._pending_frame is not None:
                self._commit_pending(1)
            if self._carry_repeats:
                # Trailing dropped slots: repeat the last written frame so the frame count holds.
                self._video_queue.put((None, self._carry_repeats, 0))
                self._carry_repeats = 0
            self._video_queue.put(None)
            if self._video_thread is not None:
                self._video_thread.join(timeout=30.0)
                if self._video_thread.is_alive():
                    logger.warning("Video writer did not finish within 30 s; video may be truncated.")
        self._video_queue = None
        self._video_thread = None

    def stop(self) -> Dict[str, Any]:
        """Finalizes and closes all file handles, updating session metadata."""
        if not self._is_recording and self._video_writer is None:
            return {}

        self._is_recording = False
        elapsed = time.monotonic() - self._start_time if self._start_time > 0 else 0.0
        actual_fps = (self._frame_count / elapsed) if elapsed > 0 else 0.0
        end_iso = datetime.now(timezone.utc).isoformat()

        # Drain the writer thread, then close the video
        self._finish_video()
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception as e:
                logger.warning("Error releasing VideoWriter: %s", e)
            self._video_writer = None
        self._pending_frame = None

        # Close CSV File
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except Exception as e:
                logger.warning("Error closing CSV file: %s", e)
            self._csv_file = None
            self._csv_writer = None

        # Close JSONL File
        if self._jsonl_file is not None:
            try:
                self._jsonl_file.flush()
                self._jsonl_file.close()
            except Exception as e:
                logger.warning("Error closing JSONL file: %s", e)
            self._jsonl_file = None

        # Update metadata JSON
        summary = {
            "session_id": self.session_id,
            "driver_id": self.driver_id,
            "source_identifier": self.source_identifier,
            "created_at": self._start_iso,
            "completed_at": end_iso,
            "duration_sec": round(elapsed, 2),
            "total_frames": self._frame_count,
            "average_fps": round(actual_fps, 2),
            "video_file": self.video_path.name,
            "video_fps": self.video_fps,
            "video_resolution": [self.video_width, self.video_height],
            "video_frames": self._video_frames_written,
            "video_frames_dropped": self._video_frames_dropped,
            "video_timing": VIDEO_TIMING_TIMESTAMP_PACED,
            "first_timestamp_ms": self._first_timestamp_ms,
            "csv_file": self.csv_path.name,
            "jsonl_file": self.jsonl_path.name,
            "status": "COMPLETED",
            "profile_metadata": self.profile_metadata,
        }
        try:
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        except Exception as e:
            logger.warning("Failed to write final session metadata: %s", e)

        logger.info(
            "Session recording completed: %d frames (%.1fs, %.1f FPS) saved in %s",
            self._frame_count,
            elapsed,
            actual_fps,
            self.session_dir,
        )
        return summary
