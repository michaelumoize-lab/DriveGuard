"""
DriveGuard — Offline video runner for the authoritative Python engine.

Feeds a video file frame by frame through ``LocalMonitoringService`` (the same object the live
desktop launchers use: frame quality -> MediaPipe Face Landmarker -> DriverFeatureExtractor ->
DrowsinessEngine -> AlertStateManager) and writes the per-frame telemetry in exactly the format
``SessionRecorder`` writes, so ``frontend/scripts/evaluate-study.ts`` can score it unchanged.

Design rules:
  * Time comes from the video, never the wall clock. Each frame gets its presentation time
    (CAP_PROP_POS_MSEC, falling back to index / fps), shifted so the first frame is 0 ms and forced
    strictly increasing (MediaPipe VIDEO mode requires it; phone .mov files are often
    variable-frame-rate). Pausing, real-time pacing or the preview window therefore cannot change
    the telemetry.
  * Isolated: no audio, no alert-event SQLite log, no CNN shadow worker, and profiles only go to a
    folder inside the output directory, never the user's profile store.
  * Privacy: only processed telemetry is written. No frames, crops or landmarks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("driveguard.video_eval")

MANIFEST_NAME = "run_manifest.json"
TELEMETRY_NAME = "telemetry.jsonl"
MANIFEST_SCHEMA = "driveguard.video_eval.v1"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv")

# Center-only calibration needs 20 s of steady straight-ahead collection (RECOMMENDED_MIN_COLLECTION_SEC).
# Give it up to this long of video before giving up and running uncalibrated.
DEFAULT_CALIBRATION_WINDOW_S = 60.0
# How long a calibration status message stays on the preview (video seconds).
_BANNER_HOLD_S = 5.0
# Height of the video-position strip drawn under the HUD in the preview window.
_PREVIEW_STRIP_PX = 30
# Keys of the preview window, for the full-window views' footer and [H] panel: (key, label, in footer).
_PREVIEW_HOTKEYS = (
    ("SPACE", "pause", True),
    ("L", "view", True),
    ("P", "guide", True),
    ("Q", "quit", True),
    ("D", "diagnostics", False),
    ("W", "face mesh", False),
    ("E", "eye landmarks", False),
    ("H", "all keys", True),
)


@dataclass
class VideoRunConfig:
    """Everything that changes what the pipeline computes (part of the cache key)."""

    driver_id: str = "video_eval_driver"
    sample_fps: Optional[float] = 15.0
    max_width: int = 960
    is_mirrored: bool = False
    camera_mount: str = "webcam"
    sensitivity: str = "STANDARD"
    # Calibration: "none", "center_from_start" (center-only calibration from t = 0), or "profile".
    calibration_mode: str = "none"
    calibration_window_s: float = DEFAULT_CALIBRATION_WINDOW_S
    profile_path: Optional[str] = None
    max_seconds: Optional[float] = None

    def cache_key(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class PreviewOptions:
    """Display-only options (not part of the cache key; never change telemetry)."""

    enabled: bool = False
    realtime: bool = False
    hud_mode: str = "driver"
    draw_mesh: bool = False
    draw_eyes: bool = True
    show_position_guide: bool = False
    layout: str = "overlay"  # "overlay" or "dashboard" (toggle with l)


@dataclass
class VideoRunResult:
    out_dir: Path
    manifest: Dict[str, Any]
    skipped_cached: bool = False

    @property
    def completed(self) -> bool:
        return bool(self.manifest.get("completed"))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=5, check=False
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty(repo_root: Path) -> Optional[bool]:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def format_mmss(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


class VideoTimestamper:
    """
    Turns decoder positions into strictly increasing millisecond timestamps starting at 0.

    ``pos_msec`` is what the decoder reports for the frame just read (may be 0/invalid on some
    backends, or repeat on variable-frame-rate files); ``index`` / ``fps`` is the fallback.
    """

    def __init__(self, fps: float) -> None:
        self.fps = fps if fps and fps > 0 else 30.0
        self._origin_ms: Optional[float] = None
        self._last_ms: Optional[float] = None
        self.forced_forward = 0

    def next(self, index: int, pos_msec: Optional[float]) -> float:
        fallback = index * 1000.0 / self.fps
        raw = (
            pos_msec if (pos_msec is not None and np.isfinite(pos_msec) and (pos_msec > 0 or index == 0)) else fallback
        )
        if self._origin_ms is None:
            self._origin_ms = raw
        ts = raw - self._origin_ms
        if self._last_ms is not None and ts <= self._last_ms:
            ts = self._last_ms + 1.0
            self.forced_forward += 1
        self._last_ms = ts
        return ts


class FrameSampler:
    """Keeps frames on a fixed time grid (works for variable-frame-rate video)."""

    def __init__(self, sample_fps: Optional[float]) -> None:
        self.period_ms = (1000.0 / sample_fps) if sample_fps and sample_fps > 0 else 0.0
        self._next_ms = 0.0

    def keep(self, ts_ms: float) -> bool:
        if self.period_ms <= 0.0:
            return True
        # Small tolerance so 30 fps -> 15 fps keeps every second frame despite rounding.
        if ts_ms + 0.5 >= self._next_ms:
            while self._next_ms <= ts_ms + 0.5:
                self._next_ms += self.period_ms
            return True
        return False


def resize_to_max_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame
    scale = max_width / float(width)
    return cv2.resize(frame, (max_width, int(round(height * scale))), interpolation=cv2.INTER_AREA)


def telemetry_row(telemetry: Dict[str, Any], frame_id: int, timestamp_ms: float) -> Dict[str, Any]:
    """Same JSONL row shape as ``SessionRecorder.record_frame``."""
    row = dict(telemetry)
    row["frame_id"] = frame_id
    row["timestamp_ms"] = round(float(timestamp_ms), 2)
    return row


def load_cached_manifest(out_dir: Path) -> Optional[Dict[str, Any]]:
    path = out_dir / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _source_fingerprint(video: Path) -> Dict[str, Any]:
    stat = video.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def is_cache_valid(out_dir: Path, video: Path, config: VideoRunConfig) -> Optional[Dict[str, Any]]:
    manifest = load_cached_manifest(out_dir)
    if manifest is None or not manifest.get("completed") or not (out_dir / TELEMETRY_NAME).exists():
        return None
    src = manifest.get("source", {})
    fp = _source_fingerprint(video)
    if src.get("size_bytes") != fp["size_bytes"] or src.get("mtime_ns") != fp["mtime_ns"]:
        return None
    if manifest.get("config_key") != config.cache_key():
        return None
    return manifest


# ---------------------------------------------------------------------------
# Service construction
# ---------------------------------------------------------------------------


def build_service(config: VideoRunConfig, store_dir: Path, landmarker: Any = None):
    """Create an isolated LocalMonitoringService for offline processing."""
    # Import the AI package first: importing local_monitoring_service on its own hits an existing
    # circular import (backend.app.ai -> pipeline -> local_monitoring_service). The desktop launcher
    # avoids it the same way, by import order.
    import backend.app.ai  # noqa: F401
    from backend.app.services.local_monitoring_service import (
        LocalMonitoringConfig,
        LocalMonitoringService,
        load_profile_from_file,
    )
    from backend.app.services.profile_store import ProfileStore

    initial_profile = None
    if config.calibration_mode == "profile":
        if not config.profile_path:
            raise ValueError("calibration_mode='profile' needs profile_path")
        initial_profile = load_profile_from_file(Path(config.profile_path))

    service = LocalMonitoringService(
        config=LocalMonitoringConfig(
            driver_id=config.driver_id,
            is_mirrored=config.is_mirrored,
            start_calibrating=False,
            sensitivity_level=config.sensitivity,
            camera_mount=config.camera_mount,
            cnn_shadow_enabled=False,
        ),
        store=ProfileStore(storage_dir=store_dir),
        landmarker=landmarker,
        enable_shadow_worker=False,
        enable_audio=False,
        enable_event_logging=False,
        auto_load_profile=False,
        persist_calibration_to_store=False,
        initial_profile=initial_profile,
    )
    if initial_profile is not None and not service.feature_extractor.is_profile_feasible:
        logger.warning("Profile %s was rejected as infeasible; running uncalibrated.", config.profile_path)
    return service


def _model_fingerprint(service: Any) -> Optional[Dict[str, str]]:
    path = getattr(getattr(service, "landmarker", None), "_resolved_model_path", None)
    if path is None or not Path(path).exists():
        return None
    return {"file": Path(path).name, "sha256": sha256_file(Path(path))}


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


class _Preview:
    """OpenCV window showing the same HUD as the webcam launcher, plus a video-position strip."""

    def __init__(self, options: PreviewOptions, title: str, total_s: Optional[float], source_fps: float) -> None:
        self.options = options
        self.window = f"DriveGuard Video Eval [{title}]"
        self.total_s = total_s
        self.source_fps = source_fps
        self.ear_history: Deque[float] = deque(maxlen=60)
        self.banner: Optional[str] = None
        self.banner_until_s = 0.0
        self.paused = False
        self.quit = False
        self._wall_origin: Optional[float] = None
        self._video_origin_s = 0.0
        self._fps_t = time.monotonic()
        self._fps_n = 0
        self.display_fps = 0.0
        self._dashboard_state: Any = None
        self._show_help = False
        from backend.app.camera.monitor_view import enable_high_dpi_windows

        enable_high_dpi_windows()
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        self._size_window()

    def _size_window(self) -> None:
        if self.options.layout in ("dashboard", "driver"):
            from backend.app.camera.dashboard.theme import DASHBOARD_WINDOW_SIZE
            from backend.app.camera.monitor_view import scaled_window_size

            width, height = DASHBOARD_WINDOW_SIZE
            cv2.resizeWindow(self.window, *scaled_window_size(width, height + _PREVIEW_STRIP_PX))

    def _strip(self, width: int, video_s: float, frame_index: int) -> np.ndarray:
        strip = np.full((_PREVIEW_STRIP_PX, width, 3), 24, dtype=np.uint8)
        if self.total_s and self.total_s > 0:
            filled = int(width * min(1.0, video_s / self.total_s))
            strip[-4:, :filled] = (0, 170, 255)
        total = format_mmss(self.total_s) if self.total_s else "--:--"
        mode = "REAL-TIME" if self.options.realtime else "FAST"
        state = "PAUSED  " if self.paused else ""
        text = f"{state}VIDEO {format_mmss(video_s)} / {total}  frame {frame_index}  [{mode}]  space=pause q=quit d/w/e/p=view l=layout h=keys"
        cv2.putText(strip, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        return strip

    def show(
        self, frame: np.ndarray, frame_res: Any, service: Any, video_s: float, frame_index: int, title: str
    ) -> None:
        from backend.app.camera.dashboard.state import DashboardState
        from backend.app.camera.monitor_view import (
            MonitorViewOptions,
            MonitorViewSourceInfo,
            render_monitor_frame,
            window_canvas_size,
        )

        if self._dashboard_state is None:
            self._dashboard_state = DashboardState()

        if frame_res.calibration_status_message:
            self.banner = frame_res.calibration_status_message
            self.banner_until_s = video_s + _BANNER_HOLD_S
        if self.banner and video_s >= self.banner_until_s:
            self.banner = None
        if frame_res.features is not None and frame_res.features.has_face:
            self.ear_history.append(float(frame_res.features.ear.weighted_ear))

        self._fps_n += 1
        now = time.monotonic()
        if now - self._fps_t >= 0.5:
            self.display_fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0

        hud = render_monitor_frame(
            frame=frame,
            frame_res=frame_res,
            service=service,
            source=MonitorViewSourceInfo(
                source_id=title,
                actual_res=(frame.shape[1], frame.shape[0]),
                ingestion_fps=self.source_fps,
                display_fps=self.display_fps,
            ),
            options=MonitorViewOptions(
                draw_mesh=self.options.draw_mesh,
                draw_eyes=self.options.draw_eyes,
                show_position_guide=self.options.show_position_guide,
                hud_mode=self.options.hud_mode,
                calibration_banner=self.banner,
                ear_history=self.ear_history,
                layout=self.options.layout,
                dashboard_state=self._dashboard_state,
                show_help=self._show_help,
                hotkeys=_PREVIEW_HOTKEYS,
                canvas_size=(
                    window_canvas_size(self.window, _PREVIEW_STRIP_PX)
                    if self.options.layout in ("dashboard", "driver")
                    else None
                ),
            ),
        )
        canvas = np.vstack([hud, self._strip(hud.shape[1], video_s, frame_index)])
        cv2.imshow(self.window, canvas)
        self._pace_and_handle_keys(
            video_s, lambda: cv2.imshow(self.window, np.vstack([hud, self._strip(hud.shape[1], video_s, frame_index)]))
        )

    def _handle_key(self, key: int) -> None:
        if key in (27, ord("q"), ord("Q")):
            self.quit = True
        elif key == ord(" "):
            self.paused = not self.paused
        elif key in (ord("d"), ord("D")):
            self.options.hud_mode = "diagnostics" if self.options.hud_mode == "driver" else "driver"
        elif key in (ord("w"), ord("W")):
            self.options.draw_mesh = not self.options.draw_mesh
        elif key in (ord("e"), ord("E")):
            self.options.draw_eyes = not self.options.draw_eyes
        elif key in (ord("p"), ord("P")):
            self.options.show_position_guide = not self.options.show_position_guide
        elif key in (ord("l"), ord("L")):
            from backend.app.camera.monitor_view import next_layout

            self.options.layout = next_layout(self.options.layout)
            self._size_window()
        elif key in (ord("h"), ord("H")):
            self._show_help = not self._show_help

    def _pace_and_handle_keys(self, video_s: float, redraw: Callable[[], None]) -> None:
        self._handle_key(cv2.waitKey(1) & 0xFF)
        while self.paused and not self.quit:
            redraw()
            self._handle_key(cv2.waitKey(50) & 0xFF)
            self._wall_origin = None  # re-anchor real-time pacing after a pause
        if self.quit or not self.options.realtime:
            return
        now = time.monotonic()
        if self._wall_origin is None:
            self._wall_origin, self._video_origin_s = now, video_s
            return
        wait_s = (video_s - self._video_origin_s) - (now - self._wall_origin)
        while wait_s > 0.002 and not self.quit:
            self._handle_key(cv2.waitKey(max(1, int(min(wait_s, 0.05) * 1000))) & 0xFF)
            if self.paused:
                self._pace_and_handle_keys(video_s, redraw)
                return
            wait_s = (video_s - self._video_origin_s) - (time.monotonic() - self._wall_origin)

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.window)
            cv2.waitKey(1)
        except cv2.error:
            pass


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_video(
    video: Path,
    out_dir: Path,
    config: VideoRunConfig,
    *,
    preview: Optional[PreviewOptions] = None,
    dataset_meta: Optional[Dict[str, Any]] = None,
    profile_out: Optional[Path] = None,
    force: bool = False,
    landmarker: Any = None,
    repo_root: Optional[Path] = None,
) -> VideoRunResult:
    """
    Process one video file and write ``telemetry.jsonl`` + ``run_manifest.json`` into ``out_dir``.

    Args:
        video: Input video file.
        out_dir: Session folder (created). Existing telemetry is replaced.
        config: Pipeline configuration.
        preview: Optional live preview (display only).
        dataset_meta: Free-form dataset description stored in the manifest (name, class, ...).
        profile_out: Where to save the profile produced by center-only calibration.
        force: Re-run even if a matching completed run is cached.
        landmarker: Injected landmarker (tests). Default: the real MediaPipe Face Landmarker.
        repo_root: Used for the git commit in the manifest.
    """
    video = Path(video)
    out_dir = Path(out_dir)
    repo_root = repo_root or Path(__file__).resolve().parents[2]
    preview = preview or PreviewOptions()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")

    if not force:
        cached = is_cache_valid(out_dir, video, config)
        if cached is not None:
            logger.info("Cached run is up to date, skipping: %s", out_dir)
            return VideoRunResult(out_dir=out_dir, manifest=cached, skipped_cached=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_s = (reported_frames / source_fps) if (source_fps > 0 and reported_frames > 0) else None
    if config.max_seconds is not None and total_s is not None:
        total_s = min(total_s, config.max_seconds)

    out_dir.mkdir(parents=True, exist_ok=True)
    # The service never writes to its store here (persist_calibration_to_store=False); a throwaway
    # folder still guarantees the user's real profile store cannot be touched.
    store_dir = tempfile.TemporaryDirectory(prefix="driveguard_video_eval_")
    service = build_service(config, Path(store_dir.name), landmarker=landmarker)
    calibration: Dict[str, Any] = {
        "mode": config.calibration_mode,
        "center_only": config.calibration_mode == "center_from_start",
        "completed": False,
        "completed_at_s": None,
        "failure_reason": None,
        "profile_file": None,
        "center_open_ear_median": None,
        "closure_threshold": None,
        # End of the (failed) calibration attempt; that span is labelled EXCLUDE.
        "window_end_s": None,
    }
    if config.calibration_mode == "profile":
        calibration["profile_file"] = config.profile_path
        calibration["completed"] = bool(service.feature_extractor.is_profile_feasible)
        if not calibration["completed"]:
            calibration["failure_reason"] = "supplied profile rejected as infeasible"
    elif config.calibration_mode == "center_from_start":
        # Center-only plan (CENTER_ONLY_CALIBRATION_PLAN): the only zone a public video reliably shows.
        service.start_calibration(timestamp_ms=0.0, four_zone_mode=False, three_zone_mode=False)
    elif config.calibration_mode != "none":
        raise ValueError(f"Unknown calibration_mode: {config.calibration_mode}")

    from backend.app.services.frame_adapters import ArrayFrameAdapter

    stamper = VideoTimestamper(source_fps)
    sampler = FrameSampler(config.sample_fps)
    title = video.name
    viewer = _Preview(preview, title, total_s, source_fps) if preview.enabled else None

    telemetry_path = out_dir / TELEMETRY_NAME
    tmp_path = out_dir / (TELEMETRY_NAME + ".partial")
    decoded = processed = face_frames = 0
    last_ts_ms = 0.0
    interrupted = False
    wall_start = time.perf_counter()
    try:
        with open(tmp_path, "w", encoding="utf-8") as sink:
            index = -1
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                index += 1
                decoded += 1
                ts_ms = stamper.next(index, cap.get(cv2.CAP_PROP_POS_MSEC))
                if config.max_seconds is not None and ts_ms > config.max_seconds * 1000.0:
                    break
                if not sampler.keep(ts_ms):
                    continue

                frame = resize_to_max_width(frame, config.max_width)
                adapted = ArrayFrameAdapter.adapt_bgr(
                    frame,
                    timestamp_ms=ts_ms,
                    frame_index=index,
                    source_id=title,
                    is_mirrored=config.is_mirrored,
                )
                frame_res = service.process_adapted_frame(adapted)
                processed += 1
                last_ts_ms = ts_ms
                if frame_res.telemetry.face_detected:
                    face_frames += 1
                sink.write(json.dumps(telemetry_row(frame_res.telemetry.to_dict(), processed, ts_ms)) + "\n")

                calibration_state_update(calibration, frame_res, ts_ms, profile_out)
                if (
                    config.calibration_mode == "center_from_start"
                    and service.is_calibrating
                    and ts_ms >= config.calibration_window_s * 1000.0
                ):
                    service.cancel_calibration()
                    calibration["window_end_s"] = round(ts_ms / 1000.0, 3)
                    calibration["failure_reason"] = (
                        f"calibration did not finish within {config.calibration_window_s:.0f} s of video"
                    )
                    logger.warning("%s: %s; continuing uncalibrated.", title, calibration["failure_reason"])

                if viewer is not None:
                    viewer.show(frame, frame_res, service, ts_ms / 1000.0, index, title)
                    if viewer.quit:
                        interrupted = True
                        break
        if config.calibration_mode == "center_from_start" and service.is_calibrating:
            service.cancel_calibration()
            calibration["window_end_s"] = round(last_ts_ms / 1000.0, 3)
            calibration["failure_reason"] = calibration["failure_reason"] or "video ended during calibration"
        tmp_path.replace(telemetry_path)
    finally:
        cap.release()
        if viewer is not None:
            viewer.close()
        model = _model_fingerprint(service) if landmarker is None else None
        service.close()
        store_dir.cleanup()

    wall_s = time.perf_counter() - wall_start
    duration_s = last_ts_ms / 1000.0
    manifest: Dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "engine": "PYTHON",
        "runner": "scripts/run_video_eval.py",
        "completed": not interrupted and processed > 0,
        "interrupted_by_user": interrupted,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "name": video.name,
            "path": str(video),
            "sha256": sha256_file(video),
            **_source_fingerprint(video),
            "fps_reported": source_fps,
            "frame_count_reported": reported_frames,
            "width": src_w,
            "height": src_h,
        },
        "dataset": dataset_meta or {},
        "config": asdict(config),
        "config_key": config.cache_key(),
        "frames": {
            "decoded": decoded,
            "processed": processed,
            "face_detected": face_frames,
            "timestamps_forced_forward": stamper.forced_forward,
        },
        "duration_s": round(duration_s, 3),
        "calibration": calibration,
        "wall_time_s": round(wall_s, 2),
        "speed_x_realtime": round(duration_s / wall_s, 2) if wall_s > 0 else None,
        "landmark_model": model,
        "git_commit": _git_commit(repo_root),
        "git_dirty": _git_dirty(repo_root),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "%s: %d/%d frames processed (%.1f s of video, %.1fx real time), face in %d, calibration %s",
        title,
        processed,
        decoded,
        duration_s,
        manifest["speed_x_realtime"] or 0.0,
        face_frames,
        "ok" if calibration["completed"] else (calibration["failure_reason"] or config.calibration_mode),
    )
    return VideoRunResult(out_dir=out_dir, manifest=manifest)


def calibration_state_update(
    calibration: Dict[str, Any], frame_res: Any, ts_ms: float, profile_out: Optional[Path]
) -> None:
    """Record calibration completion/failure from one frame result (and save the profile)."""
    profile = getattr(frame_res, "completed_calibration_profile", None)
    rejection = getattr(frame_res, "calibration_rejection_reason", None)
    if profile is not None and not rejection:
        calibration["completed"] = True
        calibration["completed_at_s"] = round(ts_ms / 1000.0, 3)
        center = profile.get_zone_baseline("CENTER")
        calibration["center_open_ear_median"] = round(float(center.ear_median), 4)
        calibration["closure_threshold"] = round(float(center.dynamic_closure_threshold), 4)
        if profile_out is not None:
            Path(profile_out).parent.mkdir(parents=True, exist_ok=True)
            profile.save_json(profile_out)
            calibration["profile_file"] = str(profile_out)
    elif rejection:
        calibration["failure_reason"] = str(rejection)
        calibration["window_end_s"] = round(ts_ms / 1000.0, 3)


def list_videos(folder: Path) -> List[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def summarize_manifests(manifests: List[Dict[str, Any]]) -> Tuple[int, float, int]:
    """(videos, hours of video, calibrated runs)."""
    hours = sum(float(m.get("duration_s") or 0.0) for m in manifests) / 3600.0
    calibrated = sum(1 for m in manifests if m.get("calibration", {}).get("completed"))
    return len(manifests), hours, calibrated
