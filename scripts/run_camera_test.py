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
from collections import deque
import logging
import os
import sys
import time
from pathlib import Path
from typing import Deque, Optional, Tuple

# Add project root to sys.path to allow running directly from anywhere
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np

from backend.app.ai.eye_shadow_observer import BinocularShadowTelemetry
from backend.app.alerts import (
    AlertState,
    map_drowsiness_state_to_alert_state,
)
from backend.app.camera.camera_config import make_filename_safe, sanitize_source_identifier
from backend.app.camera.camera_manager import create_camera, discover_local_devices
from backend.app.camera.desktop_hud import (
    _blend_rect,
    draw_diagnostic_hud,
    draw_pill,
    put_fitted_text,
    truncate_middle,
)
from backend.app.camera.frame_quality import FrameQualityResult, QualityStatus
from backend.app.camera.dashboard_view import DASHBOARD_WINDOW_SIZE, DashboardState
from backend.app.camera.monitor_view import (
    CANVAS_LAYOUTS,
    LAYOUT_DASHBOARD,
    LAYOUTS,
    MonitorViewOptions,
    MonitorViewSourceInfo,
    next_layout,
    enable_high_dpi_windows,
    render_monitor_frame,
    scaled_window_size,
    window_canvas_size,
)
from backend.app.camera.positioning_guide import (
    CAMERA_MOUNT_ANGLED,
    CAMERA_MOUNT_WEBCAM,
    draw_positioning_guide,
    evaluate_camera_position,
    get_camera_mount_limits,
)
from backend.app.camera.session_recorder import SessionRecorder
from backend.app.camera.standby_view import render_camera_lost_frame, render_standby_frame
from backend.app.features import DriverFeatureExtractor, DriverFeatures
from backend.app.intelligence import DrowsinessAssessment
from backend.app.services.frame_adapters import CameraFrameAdapter
from backend.app.services.local_monitoring_service import (
    LocalMonitoringConfig,
    LocalMonitoringService,
    commit_and_activate_profile,
    compute_calibration_geometric_reliability,
    load_profile_from_file,
)
from backend.app.services.profile_store import profile_store
from backend.app.vision.face_landmarker import FaceLandmarkResult, FaceLandmarkStatus

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("driveguard.benchmark")

CAMERA_LOST_AFTER_SEC = 1.5  # no frame for this long = camera lost
CAMERA_LOST_TONE_EVERY_SEC = 4.0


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

        current_layout: str = layout if layout in LAYOUTS else LAYOUT_DASHBOARD
        dashboard_state = DashboardState()

        def size_window_for_layout() -> None:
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
            size_window_for_layout()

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
        )
        calibrated_label: Optional[str] = monitoring_service.calibrated_profile_id
        audio_feedback_banner_text: Optional[str] = None
        audio_feedback_banner_until: float = 0.0
        startup_mount_warn = monitoring_service.get_mount_neutral_warning()
        if startup_mount_warn and not start_calibrating:
            audio_feedback_banner_text = f"WEBCAM MODE: {startup_mount_warn}"
            audio_feedback_banner_until = time.monotonic() + 6.0
        # Fix 5 / Fix 6: make silent-alarm conditions impossible to miss at startup.
        if not monitoring_service.audio_available:
            reason = monitoring_service.audio_unavailable_reason or "no audio backend"
            logger.error("=" * 72)
            logger.error("NO AUDIO OUTPUT - DROWSINESS ALARMS WILL BE SILENT")
            logger.error("Reason: %s", reason)
            logger.error("Fix: pip install -r requirements-desktop-audio.txt and connect a speaker.")
            logger.error("=" * 72)
            audio_feedback_banner_text = "NO AUDIO OUTPUT - ALARMS ARE SILENT (see console)"
            audio_feedback_banner_until = time.monotonic() + 10.0
        elif (
            monitoring_service.alert_dispatcher is not None
            and not monitoring_service.alert_dispatcher.is_audio_enabled
        ):
            logger.warning(
                "Audio warnings are MUTED from the saved setting. CRITICAL alarm still sounds; "
                "press [a] to unmute ATTENTION/WARNING prompts."
            )
            audio_feedback_banner_text = "WARNINGS MUTED (saved) - CRITICAL ALARM STILL ON - [a] to unmute"
            audio_feedback_banner_until = time.monotonic() + 6.0
        calibration_banner_text: Optional[str] = None
        calibration_banner_until: float = 0.0

        # Visualization toggles
        draw_mesh: bool = False
        draw_eyes: bool = True
        show_position_guide: bool = not start_calibrating
        show_help: bool = False
        current_hud_mode: str = "diagnostics" if hud_mode == "diagnostics" else "driver"
        ear_history: Deque[float] = deque(maxlen=60)
        latest_quality: Optional[FrameQualityResult] = None
        latest_landmark: Optional[FaceLandmarkResult] = None
        latest_features: Optional[DriverFeatures] = None

        # Bounded performance tracking metrics (MEDIUM-10)
        start_time = time.monotonic()
        total_frames_displayed = 0
        display_fps = 0.0
        fps_timer = time.monotonic()
        fps_frame_count = 0
        latencies_ms: Deque[float] = deque(maxlen=10_000)
        inference_latencies_ms: Deque[float] = deque(maxlen=10_000)
        total_face_hits = 0

        logger.info("Starting live capture loop. Press 'q' or ESC to terminate, 'c' to calibrate.")

        # Synchronized Session Recorder (Video + Telemetry)
        f_w = actual_res[0] if actual_res[0] > 0 else target_width
        f_h = actual_res[1] if actual_res[1] > 0 else target_height
        session_recorder: Optional[SessionRecorder] = None
        if record_session:
            session_recorder = SessionRecorder(
                driver_id=driver_id,
                frame_width=f_w,
                frame_height=f_h,
                fps=camera.get_actual_fps() or float(target_fps),
                source_identifier=safe_identifier,
                profile_metadata={"profile_label": calibrated_label},
            )
            if session_recorder.start():
                logger.info("Auto-started session recording on launch in: %s", session_recorder.session_dir)
            else:
                logger.warning("Failed to auto-start session recorder.")

        # Standby: the window opens on a READY screen with the live camera; frames reach the engine
        # only after SPACE, so session time and alerts start when the driver is ready (e.g. once a
        # screen recorder is running). SPACE pauses and resumes. Headless runs start at once.
        standby = not (autostart or headless)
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
                    if not standby and loop_now >= next_lost_tone_time:
                        monitoring_service.signal_camera_lost()
                        next_lost_tone_time = loop_now + CAMERA_LOST_TONE_EVERY_SEC
                    if not headless and last_window_image is not None:
                        cv2.imshow(
                            window_name,
                            render_camera_lost_frame(last_window_image, lost_sec, warn=not standby),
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

            if standby:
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
                    standby = False
                    session_started = True
                elif key in (ord("a"), ord("A")):
                    monitoring_service.toggle_audio(timestamp_ms=packet.timestamp_ms)
                elif key in (ord("t"), ord("T")):
                    monitoring_service.preview_audio(timestamp_ms=packet.timestamp_ms)
                continue

            total_frames_displayed += 1
            fps_frame_count += 1
            frame_age = packet.age_ms
            latencies_ms.append(frame_age)

            # Check mirror status from camera adapter
            if hasattr(camera, "is_flip_horizontal"):
                is_mirrored = camera.is_flip_horizontal() if callable(camera.is_flip_horizontal) else bool(camera.is_flip_horizontal)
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
            calibrated_label = frame_res.calibrated_profile_id

            inference_latencies_ms.append(latest_landmark.inference_latency_ms)
            if latest_landmark.has_face:
                total_face_hits += 1
            if latest_features is not None and latest_features.has_face:
                ear_history.append(float(latest_features.ear.weighted_ear))

            if frame_res.calibration_status_message is not None:
                calibration_banner_text = frame_res.calibration_status_message
                calibration_banner_until = loop_now + 5.0

            # Record synchronized video frame and processed telemetry row
            if session_recorder is not None and session_recorder.is_recording:
                session_recorder.record_frame(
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
            if loop_now >= calibration_banner_until:
                calibration_banner_text = None
            if loop_now >= audio_feedback_banner_until:
                audio_feedback_banner_text = None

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
                        draw_mesh=draw_mesh,
                        draw_eyes=draw_eyes,
                        show_position_guide=show_position_guide,
                        hud_mode=current_hud_mode,
                        calibration_banner=calibration_banner_text,
                        audio_feedback_banner=audio_feedback_banner_text,
                        recording_info=(
                            session_recorder.is_recording,
                            session_recorder.elapsed_sec,
                            session_recorder.frame_count,
                        ) if session_recorder is not None else None,
                        ear_history=ear_history,
                        layout=current_layout,
                        dashboard_state=dashboard_state,
                        show_help=show_help,
                        canvas_size=(
                            window_canvas_size(window_name) if current_layout in CANVAS_LAYOUTS else None
                        ),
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
                elif key == 32:  # SPACE: pause (back to the standby screen)
                    if monitoring_service.calibration_session is not None:
                        audio_feedback_banner_text = "FINISH OR CANCEL CALIBRATION [C] BEFORE PAUSING"
                        audio_feedback_banner_until = loop_now + 3.0
                    else:
                        monitoring_service.pause_monitoring()
                        dashboard_state.pause()
                        standby = True
                        logger.info("Monitoring paused.")
                elif key in (ord("d"), ord("D")):
                    current_hud_mode = "diagnostics" if current_hud_mode == "driver" else "driver"
                    audio_feedback_banner_text = (
                        "HUD MODE: DIAGNOSTICS VIEW" if current_hud_mode == "diagnostics" else "HUD MODE: DRIVER VIEW"
                    )
                    audio_feedback_banner_until = loop_now + 2.0
                    logger.info("HUD view mode toggled to: %s", current_hud_mode)
                elif key in (ord("l"), ord("L")):
                    current_layout = next_layout(current_layout)
                    size_window_for_layout()
                    audio_feedback_banner_text = f"LAYOUT: {current_layout.upper()}"
                    audio_feedback_banner_until = loop_now + 2.0
                    logger.info("Monitor layout toggled to: %s", current_layout)
                elif key in (ord("v"), ord("V")):
                    target_mount = (
                        CAMERA_MOUNT_ANGLED
                        if monitoring_service.camera_mount == CAMERA_MOUNT_WEBCAM
                        else CAMERA_MOUNT_WEBCAM
                    )
                    active_mount, new_prof_id, mount_note = monitoring_service.set_camera_mount(target_mount)
                    calibrated_label = new_prof_id
                    mount_yaw, _, _ = get_camera_mount_limits(active_mount)
                    mount_label = "WEBCAM" if active_mount == CAMERA_MOUNT_WEBCAM else "ANGLED CAM"
                    if monitoring_service.is_calibrating and mount_note:
                        audio_feedback_banner_text = mount_note
                        audio_feedback_banner_until = loop_now + 3.0
                    elif mount_note:
                        audio_feedback_banner_text = f"CAM MODE: {mount_label} (+/-{mount_yaw:.0f} deg) | {mount_note}"
                        audio_feedback_banner_until = loop_now + 5.0
                    elif new_prof_id:
                        audio_feedback_banner_text = (
                            f"CAM MODE: {mount_label} (+/-{mount_yaw:.0f} deg) | Profile '{new_prof_id}' active"
                        )
                        audio_feedback_banner_until = loop_now + 3.5
                    else:
                        show_position_guide = True
                        audio_feedback_banner_text = (
                            f"CAM MODE: {mount_label} (+/-{mount_yaw:.0f} deg) | "
                            f"Profile '{monitoring_service.active_driver_id}' needs calibration - press [c]"
                        )
                        audio_feedback_banner_until = loop_now + 4.5
                elif key in (ord("x"), ord("X")):
                    new_shadow = monitoring_service.toggle_shadow()
                    audio_feedback_banner_text = (
                        "CNN SHADOW: ENABLED" if new_shadow else "CNN SHADOW: MUTED"
                    )
                    audio_feedback_banner_until = loop_now + 2.5
                    logger.info(
                        "Eye CNN Shadow Observer toggled to: %s",
                        "ENABLED" if new_shadow else "MUTED",
                    )
                elif key in (ord("t"), ord("T")):
                    if monitoring_service.preview_audio(timestamp_ms=packet.timestamp_ms):
                        audio_feedback_banner_text = "TESTING ALERT SOUNDS: attention, warning, critical, camera"
                    elif not monitoring_service.audio_available:
                        audio_feedback_banner_text = "NO AUDIO DEVICE - CANNOT TEST SOUNDS"
                    elif monitoring_service.alert_dispatcher is not None and not monitoring_service.alert_dispatcher.is_audio_enabled:
                        audio_feedback_banner_text = "AUDIO MUTED - PRESS [A] TO UNMUTE, THEN [T]"
                    else:
                        audio_feedback_banner_text = "SOUND TEST SKIPPED - AN ALERT IS PLAYING"
                    audio_feedback_banner_until = loop_now + 4.0
                elif key in (ord("a"), ord("A")):
                    new_audio_state = monitoring_service.toggle_audio(timestamp_ms=packet.timestamp_ms)
                    audio_feedback_banner_text = (
                        "AUDIO WARNINGS: ENABLED"
                        if new_audio_state
                        else "WARNINGS MUTED - CRITICAL ALARM STILL ON"
                    )
                    if not monitoring_service.audio_available:
                        audio_feedback_banner_text += " (NO AUDIO DEVICE)"
                    audio_feedback_banner_until = loop_now + 2.5
                    logger.info(
                        "Audio warnings toggled to: %s",
                        "ENABLED" if new_audio_state else "MUTED",
                    )
                elif key in (ord("c"), ord("C")):
                    show_position_guide = False
                    if not monitoring_service.is_calibrating:
                        monitoring_service.start_calibration(
                            timestamp_ms=packet.timestamp_ms,
                            is_mirrored=is_mirrored,
                        )
                    else:
                        monitoring_service.cancel_calibration()
                        calibration_banner_text = "CALIBRATION FAILED: Cancelled by user"
                        calibration_banner_until = loop_now + 5.0
                        logger.info("Cancelled ongoing calibration.")
                elif key in (ord("h"), ord("H")):
                    show_help = not show_help
                elif key in (ord("p"), ord("P")):
                    show_position_guide = not show_position_guide
                    logger.info("Camera positioning guide toggled: %s", show_position_guide)
                elif key in (ord("m"), ord("M")):
                    if hasattr(camera, "toggle_flip_horizontal"):
                        camera.toggle_flip_horizontal()
                elif key in (ord("w"), ord("W")):
                    draw_mesh = not draw_mesh
                    logger.info("Face mesh wireframe toggled to: %s", draw_mesh)
                elif key in (ord("e"), ord("E")):
                    draw_eyes = not draw_eyes
                    logger.info("Eye contour overlay toggled to: %s", draw_eyes)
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
                    if session_recorder is None or not session_recorder.is_recording:
                        f_w = actual_res[0] if actual_res[0] > 0 else target_width
                        f_h = actual_res[1] if actual_res[1] > 0 else target_height
                        session_recorder = SessionRecorder(
                            driver_id=driver_id,
                            frame_width=f_w,
                            frame_height=f_h,
                            fps=camera.get_actual_fps() or float(target_fps),
                            source_identifier=safe_identifier,
                            profile_metadata={"profile_label": calibrated_label},
                        )
                        if session_recorder.start():
                            logger.info("Started session recording in: %s", session_recorder.session_dir)
                    else:
                        summary = session_recorder.stop()
                        logger.info(
                            "Stopped session recording: %d frames saved in %s",
                            summary.get("total_frames", 0),
                            session_recorder.session_dir,
                        )

    finally:
        if "monitoring_service" in locals() and monitoring_service is not None:
            monitoring_service.close()
        if "session_recorder" in locals() and session_recorder is not None and session_recorder.is_recording:
            session_recorder.stop()
        total_time = time.monotonic() - start_time
        buffer_stats = camera.get_buffer_stats()
        hardware_fps = camera.get_actual_fps()
        camera.close()
        if not headless:
            cv2.destroyAllWindows()

    # Benchmark Summary
    avg_display_fps = total_frames_displayed / max(0.001, total_time)
    avg_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_latency = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_ai_ms = float(np.mean(inference_latencies_ms)) if inference_latencies_ms else 0.0
    p95_ai_ms = float(np.percentile(inference_latencies_ms, 95)) if inference_latencies_ms else 0.0
    face_hit_rate = (total_face_hits / max(1, total_frames_displayed)) * 100.0

    print("\n" + "=" * 60)
    print("      DRIVEGUARD CAMERA & AI BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Camera Source         : {safe_identifier}")
    print(f"Negotiated Resolution : {actual_res[0]}x{actual_res[1]}")
    print(f"Run Duration          : {total_time:.2f} seconds")
    print(f"Total Captured Frames : {buffer_stats['total_pushed']}")
    print(f"Total Rendered Frames : {total_frames_displayed}")
    print(f"Dropped Backlog Frames: {buffer_stats['total_dropped']}")
    print(f"Average Display FPS   : {avg_display_fps:.2f} FPS")
    print(f"Hardware Ingestion FPS: {hardware_fps:.2f} FPS")
    print(f"Mean Frame Latency    : {avg_latency:.2f} ms")
    print(f"95th Percentile Age   : {p95_latency:.2f} ms")
    if latest_quality is not None:
        print(f"Optical Quality Status: {latest_quality.status.value}")
        print(f"Mean Luminance        : {latest_quality.mean_luminance:.1f} ({latest_quality.lighting.value})")
        print(f"Sharpness Score       : {latest_quality.blur_variance:.1f} ({latest_quality.blur.value})")
        print(f"Inference Viability   : {'VIABLE' if latest_quality.is_viable_for_inference else 'UNRELIABLE / DEGRADED'}")
    if latest_landmark is not None:
        print(f"Face Tracking Status  : {latest_landmark.status.value}")
        print(f"Face Detection Rate   : {face_hit_rate:.1f}% ({total_face_hits}/{total_frames_displayed} frames)")
        print(f"Mean AI Inference Lat : {avg_ai_ms:.2f} ms")
        print(f"95th Percentile AI Lat: {p95_ai_ms:.2f} ms")
    if latest_features is not None:
        print("-" * 60)
        print("      PHYSIOLOGICAL FEATURES (PHASE 5)")
        print("-" * 60)
        print(f"Compensated EAR       : {latest_features.ear.compensated_ear:.3f} (Left: {latest_features.ear.left_ear:.3f}, Right: {latest_features.ear.right_ear:.3f})")
        print(f"Eye Closure State     : {'CLOSED' if latest_features.ear.is_closed else 'OPEN'}")
        print(f"Rolling PERCLOS (60s) : {latest_features.perclos.perclos_pct:.1f}% ({'RELIABLE' if latest_features.perclos.is_reliable else 'UNRELIABLE - INSUFFICIENT COVERAGE'})")
        print(f"Mouth Aspect Ratio    : {latest_features.mar.mar:.3f} (Open: {latest_features.mar.is_mouth_open})")
        print(f"Total Authentic Yawns : {latest_features.mar.total_yawn_count}")
        print(f"Blink Tracking        : {latest_features.blink.total_blink_count} blinks ({latest_features.blink.prolonged_blink_count} prolonged)")
        if latest_features.blink.recent_blink_rcr is not None:
            print(f"Recent Blink Kinematics: Duration={latest_features.blink.recent_blink_duration_ms:.1f}ms, RCR={latest_features.blink.recent_blink_rcr:.2f}")
        print(f"Head Pose Orientation : Zone={latest_features.head_pose.zone.value} (Pitch={latest_features.head_pose.pitch_deg:+.1f}\xb0, Yaw={latest_features.head_pose.yaw_deg:+.1f}\xb0, Roll={latest_features.head_pose.roll_deg:+.1f}\xb0)")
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

    if total_frames_displayed == 0:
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
        )
    )


if __name__ == "__main__":
    main()
