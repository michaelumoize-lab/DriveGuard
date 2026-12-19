"""
DriveGuard — Shared live monitor view (landmark overlay + diagnostic HUD).

One render function used by both desktop entry points so they always show the same values:

  * ``scripts/run_camera_test.py``  (live webcam / phone camera)
  * ``scripts/run_video_eval.py``   (offline video file, optional live preview)

It only draws. It never changes pipeline state, so the preview cannot affect recorded telemetry.

Two layouts:
  * ``overlay``   (default) panels drawn on top of the camera frame, frame-sized window
  * ``dashboard`` detailed full-window view, camera in the centre (``dashboard/render.py``)
  * ``driver``    large camera with the state and four alert gauges (``driver_view.py``)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.app.camera.dashboard.render import render_dashboard_frame
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.hud.render import draw_diagnostic_hud
from backend.app.camera.driver_view import render_driver_frame
from backend.app.camera.positioning_guide import draw_positioning_guide, evaluate_camera_position

LAYOUT_OVERLAY = "overlay"
LAYOUT_DASHBOARD = "dashboard"   # detailed view
LAYOUT_DRIVER = "driver"
LAYOUTS = (LAYOUT_OVERLAY, LAYOUT_DASHBOARD, LAYOUT_DRIVER)
# Layouts drawn on a full-window canvas (sized to the window, not to the camera frame).
CANVAS_LAYOUTS = (LAYOUT_DASHBOARD, LAYOUT_DRIVER)


def next_layout(layout: str) -> str:
    """Cycle overlay -> detailed -> driver -> overlay (the [L] hotkey)."""
    if layout not in LAYOUTS:
        return LAYOUTS[0]
    return LAYOUTS[(LAYOUTS.index(layout) + 1) % len(LAYOUTS)]


@dataclass
class MonitorViewSourceInfo:
    """What the HUD shows about the frame source (camera stats, or video position)."""

    source_id: str
    actual_res: Tuple[int, int]
    ingestion_fps: float
    display_fps: float
    frame_age_ms: float = 0.0
    buffer_stats: dict = field(default_factory=dict)


@dataclass
class MonitorViewOptions:
    """Display toggles. None of these change what the pipeline computes."""

    draw_mesh: bool = False
    draw_eyes: bool = True
    show_position_guide: bool = False
    hud_mode: str = "driver"
    calibration_banner: Optional[str] = None
    audio_feedback_banner: Optional[str] = None
    recording_info: Optional[Tuple[bool, float, int]] = None
    ear_history: Optional[Sequence[float]] = None
    layout: str = LAYOUT_OVERLAY
    # History for the dashboard timeline / recent alerts. Keep one per window and pass it every frame.
    dashboard_state: Optional[DashboardState] = None
    # Window pixel size (width, height) for the dashboard, so it is drawn 1:1 instead of stretched.
    canvas_size: Optional[Tuple[int, int]] = None
    # [H] panel listing every key (full-window views), and the keys to list: (key, label, in footer).
    show_help: bool = False
    hotkeys: Optional[Sequence[Tuple[str, str, bool]]] = None


_display_scale: Optional[float] = None


def enable_high_dpi_windows() -> float:
    """
    Tell Windows this process draws at full display resolution, and return the display scale.

    Without this, on a display set to 125 % / 150 % scaling Windows reports a smaller screen, OpenCV
    draws the window at that size and Windows enlarges the finished image, which blurs all text.
    Call it once, before the first ``cv2.namedWindow``. Returns 1.0 off Windows or if unsupported.
    """
    global _display_scale
    if _display_scale is not None:
        return _display_scale
    _display_scale = 1.0
    if sys.platform == "win32":
        try:
            import ctypes

            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
            except (AttributeError, OSError):
                ctypes.windll.user32.SetProcessDPIAware()
            _display_scale = max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96.0)
        except (AttributeError, OSError):
            _display_scale = 1.0
    return _display_scale


def scaled_window_size(width: int, height: int, max_screen_fraction: float = 0.92) -> Tuple[int, int]:
    """Window size in physical pixels for a size meant at 100 % scaling, kept within the screen."""
    scale = _display_scale or 1.0
    width, height = int(width * scale), int(height * scale)
    if sys.platform == "win32":
        try:
            import ctypes

            screen_w = ctypes.windll.user32.GetSystemMetrics(0)
            screen_h = ctypes.windll.user32.GetSystemMetrics(1)
            fit = min(1.0, screen_w * max_screen_fraction / width, screen_h * max_screen_fraction / height)
            width, height = int(width * fit), int(height * fit)
        except (AttributeError, OSError, ZeroDivisionError):
            pass
    return width, height


def window_canvas_size(window_name: str, reserve_height: int = 0) -> Optional[Tuple[int, int]]:
    """
    Pixel size of a window's image area, minus ``reserve_height`` rows (e.g. a status strip).

    The dashboard is drawn at this size so OpenCV shows it 1:1 instead of stretching a fixed-size
    image, which blurs text. Returns None when the size is unknown (window not shown yet, headless).
    """
    try:
        _, _, width, height = cv2.getWindowImageRect(window_name)
    except cv2.error:
        return None
    height -= reserve_height
    if width < 320 or height < 180:
        return None
    return int(width), int(height)


def render_monitor_frame(
    frame: np.ndarray,
    frame_res: Any,
    service: Any,
    source: MonitorViewSourceInfo,
    options: Optional[MonitorViewOptions] = None,
) -> np.ndarray:
    """
    Draw landmarks, the optional positioning guide and the diagnostic HUD for one processed frame.

    Args:
        frame: The BGR frame that was fed to the pipeline (not modified).
        frame_res: ``LocalMonitoringFrameResult`` for that frame.
        service: The ``LocalMonitoringService`` that produced it (read-only use).
        source: Source statistics shown in the HUD footer.
        options: Display toggles.
    """
    opts = options or MonitorViewOptions()

    if service.landmarker is not None:
        rendered = service.landmarker.draw_landmarks(
            frame=frame,
            result=frame_res.landmark,
            draw_mesh=opts.draw_mesh,
            draw_eyes=opts.draw_eyes,
            draw_irises=True,
        )
    else:
        rendered = frame.copy()

    features = frame_res.features
    guide = None
    wants_reticle = opts.layout in CANVAS_LAYOUTS and features is not None and features.has_face
    if (opts.show_position_guide or wants_reticle) and not service.is_calibrating:
        height, width = frame.shape[:2]
        guide = evaluate_camera_position(
            landmark_result=frame_res.landmark,
            head_pose=features.head_pose if features else None,
            quality=frame_res.quality,
            frame_width=width,
            frame_height=height,
            camera_mount=service.camera_mount,
            is_calibrated=bool(frame_res.calibrated_profile_id),
        )
        # The dashboard draws its own face brackets and shows the guide hint in the camera tile,
        # so the overlay guide graphics would only double up there.
        if opts.show_position_guide and opts.layout not in CANVAS_LAYOUTS:
            rendered = draw_positioning_guide(canvas=rendered, guide_res=guide, is_calibrating=False)

    if opts.layout in CANVAS_LAYOUTS:
        render = render_driver_frame if opts.layout == LAYOUT_DRIVER else render_dashboard_frame
        return render(
            video_layer=rendered,
            frame_res=frame_res,
            service=service,
            source=source,
            options=opts,
            state=opts.dashboard_state,
            guide=guide,
        )

    # Keep the full-window views' history (session clock, timeline, EAR trace, recent alerts) running
    # while the overlay is on screen, so switching with 'l' shows the whole session, matching the
    # engine's session totals.
    if opts.dashboard_state is not None:
        opts.dashboard_state.update(frame_res)

    dispatcher = getattr(service, "alert_dispatcher", None)
    shadow_policy = getattr(service, "shadow_policy", None)
    return draw_diagnostic_hud(
        frame=rendered,
        source_id=source.source_id,
        actual_res=source.actual_res,
        ingestion_fps=source.ingestion_fps,
        display_fps=source.display_fps,
        frame_age_ms=source.frame_age_ms,
        buffer_stats=source.buffer_stats,
        quality=frame_res.quality,
        landmark_result=frame_res.landmark,
        driver_features=features,
        assessment=frame_res.assessment,
        draw_mesh=opts.draw_mesh,
        draw_eyes=opts.draw_eyes,
        calibration_info=frame_res.calibration_progress,
        calibration_banner=opts.calibration_banner,
        calibrated_profile_name=frame_res.calibrated_profile_id,
        recording_info=opts.recording_info,
        show_position_guide=opts.show_position_guide,
        alert_state=frame_res.alert_state,
        is_recovering=frame_res.is_recovering,
        audio_warnings_enabled=dispatcher.is_audio_enabled if dispatcher is not None else False,
        audio_available=service.audio_available if dispatcher is not None else False,
        audio_feedback_banner=opts.audio_feedback_banner,
        shadow_telemetry=frame_res.shadow_observation,
        shadow_enabled=bool(shadow_policy.enabled) if shadow_policy is not None else False,
        active_reason_text=frame_res.active_reason_text,
        hud_mode=opts.hud_mode,
        ear_history=opts.ear_history,
        camera_mount=service.camera_mount,
    )
