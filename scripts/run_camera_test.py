"""
DriveGuard — Camera Acquisition Benchmark & Verification Runner (Phase 1 & Phase 2).

What it does:
  Initializes a video source (laptop webcam, external USB UVC camera, or phone stream URL),
  captures frames at the requested resolution and FPS, measures true hardware ingestion FPS
  versus consumer display loop FPS, and renders a diagnostic HUD overlay.

Usage:
  # Test built-in HP EliteBook webcam (Phase 1)
  python scripts/run_camera_test.py --device 0

  # Test phone camera stream (Phase 2)
  python scripts/run_camera_test.py --url http://192.168.1.50:8080/video

Controls:
  SPACE      : Start monitoring (the window opens on a READY screen), then pause / resume
  'q' or ESC : Exit gracefully and display performance summary
  's'        : Save diagnostic snapshot PNG to disk
  'l'        : Switch view (detailed -> driver -> overlay; opens in detailed, pick another with --layout)
  'h'        : Show / hide the list of every key (detailed and driver views)
  't'        : Test alert sounds (plays the attention, warning, critical and camera tones once)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Optional, Tuple

# Add project root to sys.path to allow running directly from anywhere
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np

from backend.app.alerts import AlertState
from backend.app.alerts.esp32_controller import Esp32Controller
from backend.app.camera.camera_config import make_filename_safe, sanitize_source_identifier
from backend.app.camera.camera_manager import create_camera, discover_local_devices
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.theme import DASHBOARD_WINDOW_SIZE
from backend.app.camera.frame_quality import FrameQualityResult
from backend.app.camera.hud.render import draw_diagnostic_hud  # noqa: F401 - re-exported for backend/tests
from backend.app.camera.monitor_view import (
    CANVAS_LAYOUTS,
    LAYOUT_DASHBOARD,
    LAYOUTS,
    MonitorViewOptions,
    MonitorViewSourceInfo,
    enable_high_dpi_windows,
    next_layout,
    render_monitor_frame,
    scaled_window_size,
    window_canvas_size,
)
from backend.app.camera.positioning_guide import (
    CAMERA_MOUNT_ANGLED,
    CAMERA_MOUNT_WEBCAM,
    get_camera_mount_limits,
)
from backend.app.camera.session_recorder import SessionRecorder
from backend.app.camera.standby_view import render_camera_lost_frame, render_standby_frame
from backend.app.core.config import settings
from backend.app.features import (
    DriverFeatureExtractor,  # noqa: F401 - checked by backend/tests
    DriverFeatures,
)
from backend.app.features.calibration_fit import CalibrationFitStatus
from backend.app.services.frame_adapters import CameraFrameAdapter
from backend.app.services.local_monitoring_service import (
    LocalMonitoringConfig,
    LocalMonitoringFrameResult,
    LocalMonitoringService,
    commit_and_activate_profile,  # noqa: F401 - re-exported for backend/tests
    compute_calibration_geometric_reliability,  # noqa: F401 - re-exported for backend/tests
    load_profile_from_file,  # noqa: F401 - re-exported for backend/tests
)
from backend.app.services.profile_store import profile_store
from backend.app.vision.face_landmarker import FaceLandmarkResult

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("driveguard.benchmark")

CAMERA_LOST_AFTER_SEC = 1.5  # no frame for this long = camera lost
CAMERA_LOST_TONE_EVERY_SEC = 4.0


# Same advice as the web monitor (calibration-fit-notice.tsx).
CALIBRATION_FIT_NOTICE = "Your calibration may not fit today. When parked and alert, press C to recalibrate."
CALIBRATION_FIT_NOTICE_SEC = 10.0


@dataclass
class _LiveViewState:
    """Operator-controlled view state of the live monitor window (toggled by the keyboard)."""

    draw_mesh: bool
    draw_eyes: bool
    show_position_guide: bool
    show_help: bool
    hud_mode: str
    layout: str
    calibrated_label: Optional[str]
    audio_banner: Optional[str] = None
    audio_banner_until: float = 0.0
    calibration_banner: Optional[str] = None
    calibration_banner_until: float = 0.0
    fit_notice_shown: bool = False
    standby: bool = False
    was_calibrating: bool = False
    session_recorder: Optional[SessionRecorder] = None


@dataclass
class _BenchmarkStats:
    """Bounded performance tracking metrics (MEDIUM-10)."""

    total_frames_displayed: int = 0
    total_face_hits: int = 0
    latencies_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=10_000))
    inference_latencies_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=10_000))


def _update_fit_notice(view: _LiveViewState, frame_res: LocalMonitoringFrameResult, loop_now: float) -> None:
    """Say once per check that the calibration may not fit; wait for, and give way to, a real alert."""
    if frame_res.telemetry.calibration_fit_status != CalibrationFitStatus.MISMATCH.value:
        view.fit_notice_shown = False
    elif frame_res.alert_state != AlertState.NORMAL:
        if view.audio_banner == CALIBRATION_FIT_NOTICE:
            view.audio_banner = None
    elif not view.fit_notice_shown:
        view.audio_banner = CALIBRATION_FIT_NOTICE
        view.audio_banner_until = loop_now + CALIBRATION_FIT_NOTICE_SEC
        view.fit_notice_shown = True


def _handle_live_key(
    key: int,
    *,
    view: _LiveViewState,
    service: LocalMonitoringService,
    dashboard_state: DashboardState,
    camera,
    packet,
    is_mirrored: bool,
    hud_frame: np.ndarray,
    loop_now: float,
    safe_identifier: str,
    size_window_for_layout: Callable[[str], None],
    make_session_recorder: Callable[[], SessionRecorder],
) -> None:
    """Apply one keypress from the live (monitoring) screen. Quit keys are handled by the caller."""
    if key == 32:  # SPACE: pause (back to the standby screen)
        if service.calibration_session is not None:
            view.audio_banner = "FINISH OR CANCEL CALIBRATION [C] BEFORE PAUSING"
            view.audio_banner_until = loop_now + 3.0
        else:
            service.pause_monitoring()
            dashboard_state.pause()
            view.standby = True
            logger.info("Monitoring paused.")
    elif key in (ord("d"), ord("D")):
        view.hud_mode = "diagnostics" if view.hud_mode == "driver" else "driver"
        view.audio_banner = "HUD MODE: DIAGNOSTICS VIEW" if view.hud_mode == "diagnostics" else "HUD MODE: DRIVER VIEW"
        view.audio_banner_until = loop_now + 2.0
        logger.info("HUD view mode toggled to: %s", view.hud_mode)
    elif key in (ord("l"), ord("L")):
        view.layout = next_layout(view.layout)
        size_window_for_layout(view.layout)
        view.audio_banner = f"LAYOUT: {view.layout.upper()}"
        view.audio_banner_until = loop_now + 2.0
        logger.info("Monitor layout toggled to: %s", view.layout)
    elif key in (ord("v"), ord("V")):
        target_mount = CAMERA_MOUNT_ANGLED if service.camera_mount == CAMERA_MOUNT_WEBCAM else CAMERA_MOUNT_WEBCAM
        active_mount, new_prof_id, mount_note = service.set_camera_mount(target_mount)
        view.calibrated_label = new_prof_id
        mount_yaw, _, _ = get_camera_mount_limits(active_mount)
        mount_label = "WEBCAM" if active_mount == CAMERA_MOUNT_WEBCAM else "ANGLED CAM"
        if service.is_calibrating and mount_note:
            view.audio_banner = mount_note
            view.audio_banner_until = loop_now + 3.0
        elif mount_note:
            view.audio_banner = f"CAM MODE: {mount_label} (+/-{mount_yaw:.0f} deg) | {mount_note}"
            view.audio_banner_until = loop_now + 5.0
        elif new_prof_id:
            view.audio_banner = f"CAM MODE: {mount_label} (+/-{mount_yaw:.0f} deg) | Profile '{new_prof_id}' active"
            view.audio_banner_until = loop_now + 3.5
        else:
            view.show_position_guide = True
            view.audio_banner = (
                f"CAM MODE: {mount_label} (+/-{mount_yaw:.0f} deg) | "
                f"Profile '{service.active_driver_id}' needs calibration - press [c]"
            )
            view.audio_banner_until = loop_now + 4.5
    elif key in (ord("x"), ord("X")):
        new_shadow = service.toggle_shadow()
        view.audio_banner = "CNN SHADOW: ENABLED" if new_shadow else "CNN SHADOW: MUTED"
        view.audio_banner_until = loop_now + 2.5
        logger.info(
            "Eye CNN Shadow Observer toggled to: %s",
            "ENABLED" if new_shadow else "MUTED",
        )
    elif key in (ord("t"), ord("T")):
        if service.preview_audio(timestamp_ms=packet.timestamp_ms):
            view.audio_banner = "TESTING ALERT SOUNDS: attention, warning, critical, camera"
        elif not service.audio_available:
            view.audio_banner = "NO AUDIO DEVICE - CANNOT TEST SOUNDS"
        elif service.alert_dispatcher is not None and not service.alert_dispatcher.is_audio_enabled:
            view.audio_banner = "AUDIO MUTED - PRESS [A] TO UNMUTE, THEN [T]"
        else:
            view.audio_banner = "SOUND TEST SKIPPED - AN ALERT IS PLAYING"
        view.audio_banner_until = loop_now + 4.0
    elif key in (ord("a"), ord("A")):
        new_audio_state = service.toggle_audio(timestamp_ms=packet.timestamp_ms)
        view.audio_banner = "AUDIO WARNINGS: ENABLED" if new_audio_state else "WARNINGS MUTED - CRITICAL ALARM STILL ON"
        if not service.audio_available:
            view.audio_banner += " (NO AUDIO DEVICE)"
        view.audio_banner_until = loop_now + 2.5
        logger.info(
            "Audio warnings toggled to: %s",
            "ENABLED" if new_audio_state else "MUTED",
        )
    elif key in (ord("c"), ord("C")):
        view.show_position_guide = False
        if not service.is_calibrating:
            service.start_calibration(
                timestamp_ms=packet.timestamp_ms,
                is_mirrored=is_mirrored,
            )
        else:
            service.cancel_calibration()
            view.calibration_banner = "CALIBRATION FAILED: Cancelled by user"
            view.calibration_banner_until = loop_now + 5.0
            logger.info("Cancelled ongoing calibration.")
    elif key in (ord("h"), ord("H")):
        view.show_help = not view.show_help
    elif key in (ord("p"), ord("P")):
        view.show_position_guide = not view.show_position_guide
        logger.info("Camera positioning guide toggled: %s", view.show_position_guide)
    elif key in (ord("m"), ord("M")):
        if hasattr(camera, "toggle_flip_horizontal"):
            camera.toggle_flip_horizontal()
    elif key in (ord("w"), ord("W")):
        view.draw_mesh = not view.draw_mesh
        logger.info("Face mesh wireframe toggled to: %s", view.draw_mesh)
    elif key in (ord("e"), ord("E")):
        view.draw_eyes = not view.draw_eyes
        logger.info("Eye contour overlay toggled to: %s", view.draw_eyes)
    elif key in (ord("s"), ord("S")):
        short_safe_tag = make_filename_safe(safe_identifier)
        snapshot_filename = f"snapshot_{short_safe_tag}_{int(time.time() * 1000)}.png"
        save_ok = cv2.imwrite(snapshot_filename, hud_frame)
        if save_ok:
            logger.info("Diagnostic HUD snapshot saved to %s", snapshot_filename)
        else:
            logger.error(
                "Failed to save snapshot to %s (cv2.imwrite returned False).",
                snapshot_filename,
            )
    elif key in (ord("r"), ord("R")):
        if view.session_recorder is None or not view.session_recorder.is_recording:
            view.session_recorder = make_session_recorder()
            if view.session_recorder.start():
                logger.info("Started session recording in: %s", view.session_recorder.session_dir)
        else:
            summary = view.session_recorder.stop()
            logger.info(
                "Stopped session recording: %d frames saved in %s",
                summary.get("total_frames", 0),
                view.session_recorder.session_dir,
            )


def _print_benchmark_summary(
    *,
    stats: _BenchmarkStats,
    total_time: float,
    safe_identifier: str,
    actual_res: Tuple[int, int],
    buffer_stats: dict,
    hardware_fps: float,
    latest_quality: Optional[FrameQualityResult],
    latest_landmark: Optional[FaceLandmarkResult],
    latest_features: Optional[DriverFeatures],
    monitoring_service: Optional[LocalMonitoringService],
) -> None:
    """Print the end-of-run camera and AI benchmark summary to the console."""
    avg_display_fps = stats.total_frames_displayed / max(0.001, total_time)
    avg_latency = float(np.mean(stats.latencies_ms)) if stats.latencies_ms else 0.0
    p95_latency = float(np.percentile(stats.latencies_ms, 95)) if stats.latencies_ms else 0.0
    avg_ai_ms = float(np.mean(stats.inference_latencies_ms)) if stats.inference_latencies_ms else 0.0
    p95_ai_ms = float(np.percentile(stats.inference_latencies_ms, 95)) if stats.inference_latencies_ms else 0.0
    face_hit_rate = (stats.total_face_hits / max(1, stats.total_frames_displayed)) * 100.0

    print("\n" + "=" * 60)
    print("      DRIVEGUARD CAMERA & AI BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Camera Source         : {safe_identifier}")
    print(f"Negotiated Resolution : {actual_res[0]}x{actual_res[1]}")
    print(f"Run Duration          : {total_time:.2f} seconds")
    print(f"Total Captured Frames : {buffer_stats['total_pushed']}")
    print(f"Total Rendered Frames : {stats.total_frames_displayed}")
    print(f"Dropped Backlog Frames: {buffer_stats['total_dropped']}")
    print(f"Average Display FPS   : {avg_display_fps:.2f} FPS")
    print(f"Hardware Ingestion FPS: {hardware_fps:.2f} FPS")
    print(f"Mean Frame Latency    : {avg_latency:.2f} ms")
    print(f"95th Percentile Age   : {p95_latency:.2f} ms")
    if latest_quality is not None:
        print(f"Optical Quality Status: {latest_quality.status.value}")
        print(f"Mean Luminance        : {latest_quality.mean_luminance:.1f} ({latest_quality.lighting.value})")
        print(f"Sharpness Score       : {latest_quality.blur_variance:.1f} ({latest_quality.blur.value})")
        print(
            f"Inference Viability   : {'VIABLE' if latest_quality.is_viable_for_inference else 'UNRELIABLE / DEGRADED'}"
        )
    if latest_landmark is not None:
        print(f"Face Tracking Status  : {latest_landmark.status.value}")
        print(
            f"Face Detection Rate   : {face_hit_rate:.1f}% ({stats.total_face_hits}/{stats.total_frames_displayed} frames)"
        )
        print(f"Mean AI Inference Lat : {avg_ai_ms:.2f} ms")
        print(f"95th Percentile AI Lat: {p95_ai_ms:.2f} ms")
    if latest_features is not None:
        print("-" * 60)
        print("      PHYSIOLOGICAL FEATURES (PHASE 5)")
        print("-" * 60)
        print(
            f"Compensated EAR       : {latest_features.ear.compensated_ear:.3f} (Left: {latest_features.ear.left_ear:.3f}, Right: {latest_features.ear.right_ear:.3f})"
        )
        print(f"Eye Closure State     : {'CLOSED' if latest_features.ear.is_closed else 'OPEN'}")
        print(
            f"Rolling PERCLOS (60s) : {latest_features.perclos.perclos_pct:.1f}% ({'RELIABLE' if latest_features.perclos.is_reliable else 'UNRELIABLE - INSUFFICIENT COVERAGE'})"
        )
        print(f"Mouth Aspect Ratio    : {latest_features.mar.mar:.3f} (Open: {latest_features.mar.is_mouth_open})")
        print(f"Total Authentic Yawns : {latest_features.mar.total_yawn_count}")
        print(
            f"Blink Tracking        : {latest_features.blink.total_blink_count} blinks ({latest_features.blink.prolonged_blink_count} prolonged)"
        )
        if latest_features.blink.recent_blink_rcr is not None:
            print(
                f"Recent Blink Kinematics: Duration={latest_features.blink.recent_blink_duration_ms:.1f}ms, RCR={latest_features.blink.recent_blink_rcr:.2f}"
            )
        print(
            f"Head Pose Orientation : Zone={latest_features.head_pose.zone.value} (Pitch={latest_features.head_pose.pitch_deg:+.1f}\xb0, Yaw={latest_features.head_pose.yaw_deg:+.1f}\xb0, Roll={latest_features.head_pose.roll_deg:+.1f}\xb0)"
        )
    sw = getattr(monitoring_service, "shadow_worker", None)
    if sw is not None and sw._total_inferences_count > 0:
        print("-" * 60)
        print("      EYE CNN SHADOW OBSERVER (PHASE B1)")
        print("-" * 60)
        print(f"Shadow Worker Status  : {'AVAILABLE' if sw.is_available else 'UNAVAILABLE'}")
        print(f"Total Inferences Run  : {sw._total_inferences_count}")
        print(f"Dropped Frames        : {sw._dropped_jobs_count}")
        print(f"Inference Errors      : {sw._error_count}")
    print("=" * 60 + "\n")


def run_benchmark(
    source_identifier: str | int = 0,
    target_width: int = 1280,
    target_height: int = 720,
    target_fps: int = 30,
    backend_str: str = "DSHOW",
    duration_sec: float = 0.0,
    headless: bool = False,
    flip_h: bool = True,
    flip_v: bool = False,
    profile_arg: Optional[str] = None,
    start_calibrating: bool = False,
    driver_id: str = "driver_default",
    record_session: bool = False,
    cnn_shadow: bool = False,
    cnn_shadow_hz: float = 15.0,
    hud_mode: str = "driver",
    camera_mount: str = "auto",
    layout: str = LAYOUT_DASHBOARD,
    autostart: bool = False,
    alert_unit_port: str = "",
) -> int:
    """
    Executes the camera capture verification loop for webcams or phone streams.
    """
    safe_identifier = sanitize_source_identifier(source_identifier)
    if str(camera_mount).strip().lower() in (CAMERA_MOUNT_WEBCAM, CAMERA_MOUNT_ANGLED):
        resolved_mount = str(camera_mount).strip().lower()
    else:
        resolved_mount = CAMERA_MOUNT_ANGLED if isinstance(source_identifier, str) else CAMERA_MOUNT_WEBCAM
    logger.info(
        "Initializing camera adapter for source '%s' (mount=%s)...",
        safe_identifier,
        resolved_mount,
    )

    camera = create_camera(
        source=source_identifier,
        target_width=target_width,
        target_height=target_height,
        target_fps=target_fps,
        backend=backend_str,
        flip_horizontal=flip_h,
        flip_vertical=flip_v,
    )

    if not camera.open():
        logger.error("Failed to open camera source '%s'.", safe_identifier)
        return 1

    start_time = time.monotonic()
    try:
        actual_res = camera.get_actual_resolution()
        window_name = f"DriveGuard Live Monitor [{safe_identifier}]"

        dashboard_state = DashboardState()

        def size_window_for_layout(current_layout: str) -> None:
            if current_layout in CANVAS_LAYOUTS:
                cv2.resizeWindow(window_name, *scaled_window_size(*DASHBOARD_WINDOW_SIZE))
            else:
                # Avoid zero or invalid dimensions
                w = actual_res[0] if actual_res[0] > 0 else target_width
                h = actual_res[1] if actual_res[1] > 0 else target_height
                cv2.resizeWindow(window_name, *scaled_window_size(w, h))

        if not headless:
            enable_high_dpi_windows()
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            size_window_for_layout(layout if layout in LAYOUTS else LAYOUT_DASHBOARD)

        # Initialize authoritative LocalMonitoringService (encapsulates quality, landmarker,
        # feature extractor, calibration, drowsiness engine, alert manager/dispatcher, shadow worker)
        monitoring_service = LocalMonitoringService(
            config=LocalMonitoringConfig(
                driver_id=driver_id,
                profile_arg=profile_arg,
                is_mirrored=flip_h,
                start_calibrating=start_calibrating,
                calibration_step_duration_sec=6.0,
                cnn_shadow_enabled=cnn_shadow,
                cnn_shadow_hz=cnn_shadow_hz,
                camera_mount=resolved_mount,
                separate_mount_profiles=True,
            ),
            store=profile_store,
            alert_unit=Esp32Controller(alert_unit_port) if alert_unit_port else None,
        )
        view = _LiveViewState(
            draw_mesh=False,
            draw_eyes=True,
            show_position_guide=not start_calibrating,
            show_help=False,
            hud_mode="diagnostics" if hud_mode == "diagnostics" else "driver",
            layout=layout if layout in LAYOUTS else LAYOUT_DASHBOARD,
            calibrated_label=monitoring_service.calibrated_profile_id,
        )
        startup_mount_warn = monitoring_service.get_mount_neutral_warning()
        if startup_mount_warn and not start_calibrating:
            view.audio_banner = f"WEBCAM MODE: {startup_mount_warn}"
            view.audio_banner_until = time.monotonic() + 6.0
        # Fix 5 / Fix 6: make silent-alarm conditions impossible to miss at startup.
        if not monitoring_service.audio_available:
            reason = monitoring_service.audio_unavailable_reason or "no audio backend"
            logger.error("=" * 72)
            logger.error("NO AUDIO OUTPUT - DROWSINESS ALARMS WILL BE SILENT")
            logger.error("Reason: %s", reason)
            logger.error("Fix: pip install -r requirements-desktop-audio.txt and connect a speaker.")
            logger.error("=" * 72)
            view.audio_banner = "NO AUDIO OUTPUT - ALARMS ARE SILENT (see console)"
            view.audio_banner_until = time.monotonic() + 10.0
        elif (
            monitoring_service.alert_dispatcher is not None and not monitoring_service.alert_dispatcher.is_audio_enabled
        ):
            logger.warning(
                "Audio warnings are MUTED from the saved setting. CRITICAL alarm still sounds; "
                "press [a] to unmute ATTENTION/WARNING prompts."
            )
            view.audio_banner = "WARNINGS MUTED (saved) - CRITICAL ALARM STILL ON - [a] to unmute"
            view.audio_banner_until = time.monotonic() + 6.0
        ear_history: Deque[float] = deque(maxlen=60)
        latest_quality: Optional[FrameQualityResult] = None
        latest_landmark: Optional[FaceLandmarkResult] = None
        latest_features: Optional[DriverFeatures] = None

        start_time = time.monotonic()
        stats = _BenchmarkStats()
        display_fps = 0.0
        fps_timer = time.monotonic()
        fps_frame_count = 0

        logger.info("Starting live capture loop. Press 'q' or ESC to terminate, 'c' to calibrate.")

        # Synchronized Session Recorder (Video + Telemetry)
        def make_session_recorder() -> SessionRecorder:
            f_w = actual_res[0] if actual_res[0] > 0 else target_width
            f_h = actual_res[1] if actual_res[1] > 0 else target_height
            return SessionRecorder(
                driver_id=driver_id,
                frame_width=f_w,
                frame_height=f_h,
                fps=camera.get_actual_fps() or float(target_fps),
                source_identifier=safe_identifier,
                profile_metadata={"profile_label": view.calibrated_label},
            )

        if record_session:
            view.session_recorder = make_session_recorder()
            if view.session_recorder.start():
                logger.info("Auto-started session recording on launch in: %s", view.session_recorder.session_dir)
            else:
                logger.warning("Failed to auto-start session recorder.")

        # Standby: the window opens on a READY screen with the live camera; frames reach the engine
        # only after SPACE, so session time and alerts start when the driver is ready (e.g. once a
        # screen recorder is running). SPACE pauses and resumes. Headless runs start at once.
        view.standby = not (autostart or headless)
        session_started = False
        standby_cache: dict = {}
        # Camera loss: the window would otherwise just freeze on the last (possibly "safe") picture.
        last_frame_time = time.monotonic()
        last_window_image: Optional[np.ndarray] = None
        camera_lost = False
        next_lost_tone_time = 0.0

        while True:
            loop_now = time.monotonic()

            # Auto-exit if duration is set (used for automated testing)
            if duration_sec > 0 and (loop_now - start_time) >= duration_sec:
                logger.info("Target duration of %.1fs reached.", duration_sec)
                break

            success, packet = camera.read(timeout_sec=0.1)
            if not success or packet is None:
                lost_sec = loop_now - last_frame_time
                if lost_sec >= CAMERA_LOST_AFTER_SEC:
                    if not camera_lost:
                        camera_lost = True
                        logger.error("CAMERA LOST: no frames are arriving, monitoring has stopped.")
                    if not view.standby and loop_now >= next_lost_tone_time:
                        monitoring_service.signal_camera_lost()
                        next_lost_tone_time = loop_now + CAMERA_LOST_TONE_EVERY_SEC
                    if not headless and last_window_image is not None:
                        cv2.imshow(
                            window_name,
                            render_camera_lost_frame(last_window_image, lost_sec, warn=not view.standby),
                        )
                if not headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        logger.info("User requested termination.")
                        break
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        logger.info("Preview window closed by user.")
                        break
                time.sleep(0.005)
                continue

            last_frame_time = loop_now
            if camera_lost:
                camera_lost = False
                next_lost_tone_time = 0.0
                logger.info("Camera is back.")

            if view.standby:
                last_window_image = render_standby_frame(
                    frame=packet.frame,
                    service=monitoring_service,
                    paused=session_started,
                    clock_s=dashboard_state.session_clock_s(),
                    canvas_size=window_canvas_size(window_name),
                    cache=standby_cache,
                )
                cv2.imshow(window_name, last_window_image)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    logger.info("User requested termination.")
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Preview window closed by user.")
                    break
                if key == 32:  # SPACE
                    if session_started:
                        monitoring_service.resume_monitoring()
                        logger.info("Monitoring resumed.")
                    else:
                        logger.info("Monitoring started.")
                    view.standby = False
                    session_started = True
                elif key in (ord("a"), ord("A")):
                    monitoring_service.toggle_audio(timestamp_ms=packet.timestamp_ms)
                elif key in (ord("t"), ord("T")):
                    monitoring_service.preview_audio(timestamp_ms=packet.timestamp_ms)
                continue

            stats.total_frames_displayed += 1
            fps_frame_count += 1
            frame_age = packet.age_ms
            stats.latencies_ms.append(frame_age)

            # Check mirror status from camera adapter
            if hasattr(camera, "is_flip_horizontal"):
                is_mirrored = (
                    camera.is_flip_horizontal()
                    if callable(camera.is_flip_horizontal)
                    else bool(camera.is_flip_horizontal)
                )
            else:
                is_mirrored = False

            # Execute complete authoritative local pipeline pass via canonical CameraFrameAdapter
            adapted_frame = CameraFrameAdapter.adapt(packet, is_mirrored=is_mirrored)
            frame_res = monitoring_service.process_adapted_frame(adapted_frame)

            latest_quality = frame_res.quality
            latest_landmark = frame_res.landmark
            latest_features = frame_res.features
            latest_assessment = frame_res.assessment
            latest_shadow_obs = frame_res.shadow_observation
            calib_info = frame_res.calibration_progress
            if calib_info is not None and not view.was_calibrating:
                view.show_position_guide = False  # calibration may also start from the ESP32 button
            view.was_calibrating = calib_info is not None
            view.calibrated_label = frame_res.calibrated_profile_id

            stats.inference_latencies_ms.append(latest_landmark.inference_latency_ms)
            if latest_landmark.has_face:
                stats.total_face_hits += 1
            if latest_features is not None and latest_features.has_face:
                ear_history.append(float(latest_features.ear.weighted_ear))

            if frame_res.calibration_status_message is not None:
                view.calibration_banner = frame_res.calibration_status_message
                view.calibration_banner_until = loop_now + 5.0

            # Record synchronized video frame and processed telemetry row
            if view.session_recorder is not None and view.session_recorder.is_recording:
                view.session_recorder.record_frame(
                    frame=packet.frame,
                    timestamp_ms=packet.timestamp_ms,
                    telemetry=frame_res.telemetry.to_dict(),
                )

            # Measure consumer display FPS every 0.5s
            elapsed = loop_now - fps_timer
            if elapsed >= 0.5:
                display_fps = fps_frame_count / elapsed
                fps_timer = loop_now
                fps_frame_count = 0

            # Render overlay if running in GUI mode
            if loop_now >= view.calibration_banner_until:
                view.calibration_banner = None
            if loop_now >= view.audio_banner_until:
                view.audio_banner = None
            _update_fit_notice(view, frame_res, loop_now)

            if not headless:
                # Landmarks, positioning guide and diagnostic HUD via the shared monitor view
                # (the same renderer run_video_eval.py uses for its live preview).
                hud_frame = render_monitor_frame(
                    frame=packet.frame,
                    frame_res=frame_res,
                    service=monitoring_service,
                    source=MonitorViewSourceInfo(
                        source_id=packet.source_id,
                        actual_res=camera.get_actual_resolution(),
                        ingestion_fps=camera.get_actual_fps(),
                        display_fps=display_fps,
                        frame_age_ms=frame_age,
                        buffer_stats=camera.get_buffer_stats(),
                    ),
                    options=MonitorViewOptions(
                        draw_mesh=view.draw_mesh,
                        draw_eyes=view.draw_eyes,
                        show_position_guide=view.show_position_guide,
                        hud_mode=view.hud_mode,
                        calibration_banner=view.calibration_banner,
                        audio_feedback_banner=view.audio_banner,
                        recording_info=(
                            view.session_recorder.is_recording,
                            view.session_recorder.elapsed_sec,
                            view.session_recorder.frame_count,
                        )
                        if view.session_recorder is not None
                        else None,
                        ear_history=ear_history,
                        layout=view.layout,
                        dashboard_state=dashboard_state,
                        show_help=view.show_help,
                        canvas_size=(window_canvas_size(window_name) if view.layout in CANVAS_LAYOUTS else None),
                    ),
                )
                last_window_image = hud_frame
                cv2.imshow(window_name, hud_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    logger.info("User requested termination.")
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Preview window closed by user.")
                    break
                _handle_live_key(
                    key,
                    view=view,
                    service=monitoring_service,
                    dashboard_state=dashboard_state,
                    camera=camera,
                    packet=packet,
                    is_mirrored=is_mirrored,
                    hud_frame=hud_frame,
                    loop_now=loop_now,
                    safe_identifier=safe_identifier,
                    size_window_for_layout=size_window_for_layout,
                    make_session_recorder=make_session_recorder,
                )

    finally:
        if "monitoring_service" in locals() and monitoring_service is not None:
            monitoring_service.close()
        if "view" in locals() and view.session_recorder is not None and view.session_recorder.is_recording:
            view.session_recorder.stop()
        total_time = time.monotonic() - start_time
        buffer_stats = camera.get_buffer_stats()
        hardware_fps = camera.get_actual_fps()
        camera.close()
        if not headless:
            cv2.destroyAllWindows()

    _print_benchmark_summary(
        stats=stats,
        total_time=total_time,
        safe_identifier=safe_identifier,
        actual_res=actual_res,
        buffer_stats=buffer_stats,
        hardware_fps=hardware_fps,
        latest_quality=latest_quality,
        latest_landmark=latest_landmark,
        latest_features=latest_features,
        monitoring_service=monitoring_service,
    )

    if stats.total_frames_displayed == 0:
        logger.error("No frames were captured or displayed from source '%s'.", safe_identifier)
        return 1

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="DriveGuard Camera Benchmark (Webcam & Phone Stream)")
    parser.add_argument("--device", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Phone stream URL (e.g. http://192.168.1.50:8080/video or rtsp://...)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Requested height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Requested FPS (default: 30)")
    parser.add_argument(
        "--backend",
        type=str,
        default="DSHOW",
        choices=["DSHOW", "MSMF", "ANY"],
        help="Windows capture backend for webcams (default: DSHOW)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Run duration in seconds (0 for indefinite until 'q' pressed)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying GUI window (for automated benchmarking)",
    )
    parser.add_argument(
        "--flip-h",
        dest="flip_h",
        action="store_true",
        default=True,
        help="Horizontally flip / mirror video (default: True, mirrored)",
    )
    parser.add_argument(
        "--no-flip-h",
        dest="flip_h",
        action="store_false",
        help="Disable horizontal flip / mirror video (use raw camera orientation)",
    )
    parser.add_argument(
        "--flip-v",
        action="store_true",
        help="Vertically flip video (corrects upside down phone mounts)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Probe and list all available local video capture devices on Windows",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Path to driver profile JSON or driver ID in profile store",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Start 4-zone guided driver calibration immediately on launch",
    )
    parser.add_argument(
        "--driver-id",
        type=str,
        default="driver_default",
        help="Driver identifier for calibration profile saving (default: driver_default)",
    )
    parser.add_argument(
        "--record",
        dest="record_session",
        action="store_true",
        help="Record synchronized video (.mp4) and per-frame telemetry (.csv/.jsonl)",
    )
    parser.add_argument(
        "--cnn-shadow",
        dest="cnn_shadow",
        action="store_true",
        default=False,
        help="Enable MobileNetV3 eye-state CNN passive shadow observer (Phase B1 diagnostic)",
    )
    parser.add_argument(
        "--cnn-shadow-hz",
        type=float,
        default=15.0,
        help="Maximum inference frequency for CNN shadow observer in Hz (default: 15.0)",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        default=False,
        help="Launch desktop HUD directly in Diagnostics View (toggle anytime with 'd')",
    )
    parser.add_argument(
        "--mount",
        type=str,
        default="auto",
        choices=["auto", "webcam", "angled"],
        help="Camera mount mode: 'webcam' (centered ±8°), 'angled' (oblique ±32°), or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default=LAYOUT_DASHBOARD,
        choices=list(LAYOUTS),
        help="Window view: 'dashboard' (detailed view, camera in the centre; default), 'driver' (large "
        "camera with the state and alert gauges) or 'overlay' (panels on the camera frame). Cycle with 'l'.",
    )
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Start monitoring at once instead of opening on the READY screen (SPACE starts and pauses). "
        "Headless runs always start at once.",
    )
    parser.add_argument(
        "--alert-unit",
        nargs="?",
        const="auto",
        default=settings.ALERT_UNIT_PORT,
        metavar="PORT",
        help="Use the ESP32 alert unit. Finds the board by itself, or name its port, e.g. --alert-unit COM5",
    )

    args = parser.parse_args()

    if args.probe:
        devices = discover_local_devices(max_devices_to_probe=4)
        print(f"Available local capture device indices: {devices}")
        return

    source = args.url if args.url else args.device

    sys.exit(
        run_benchmark(
            source_identifier=source,
            target_width=args.width,
            target_height=args.height,
            target_fps=args.fps,
            backend_str=args.backend,
            duration_sec=args.duration,
            headless=args.headless,
            flip_h=args.flip_h,
            flip_v=args.flip_v,
            profile_arg=args.profile,
            start_calibrating=args.calibrate,
            driver_id=args.driver_id,
            record_session=args.record_session,
            cnn_shadow=args.cnn_shadow,
            cnn_shadow_hz=args.cnn_shadow_hz,
            hud_mode="diagnostics" if args.diagnostics else "driver",
            camera_mount=args.mount,
            layout=args.layout,
            autostart=args.autostart,
            alert_unit_port=args.alert_unit,
        )
    )


if __name__ == "__main__":
    main()
