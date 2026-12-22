"""
DriveGuard - Full-window views for the Local Python AI desktop monitor.

The default monitor view draws its panels on top of the camera frame. This package draws a full
window instead, in one of two views:

  * detailed  (``render_dashboard_frame``) - the camera in the centre with the engine's outputs
    around it: driver status, PERCLOS gauge, live EAR trace, alert timers, head pose, blink / yawn
    statistics, session timeline, time in each state and recent alerts.
  * driver    (``driver_view.render_driver_frame``) - a large camera with only the state and the
    four alert gauges, for glancing at while driving or for recording a demo.

Rendering:
  * Text uses real TrueType fonts (``hud_text``), not OpenCV's Hershey strokes.
  * The canvas is drawn at the window's own pixel size (``MonitorViewOptions.canvas_size``) so text
    stays sharp; layouts are designed at 1600x900 and scaled to fit.
  * Static frames and labels are drawn once per window size; data panels are redrawn at 5 Hz and
    immediately when the alert / readiness state changes; the camera tile and the EAR trace every
    frame.

Display only. Every value shown here is read from the ``LocalMonitoringFrameResult``, the running
``DecisionEngine`` (preset limits) or ``LocalMonitoringService`` getters. Nothing is written back,
so the views cannot change telemetry, alerts or recordings.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from backend.app.camera.dashboard.drawing import CanvasGeometry
from backend.app.camera.dashboard.panels import draw_detailed_panels, draw_ear_trace
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.status import StatusCard, read_preset_limits, status_card_for_frame
from backend.app.camera.dashboard.theme import LIVE_HOTKEYS, R_VIDEO
from backend.app.camera.dashboard.video_tile import draw_help, draw_video_tile


def prepare_frame_state(
    frame_res: Any, options: Any, state: Optional[DashboardState], layout: str
) -> Tuple[DashboardState, CanvasGeometry]:
    """Shared per-frame setup: history update, and cache reset when the window size or view changes."""
    state = state if state is not None else DashboardState()
    state.update(frame_res)
    geo = CanvasGeometry.for_size(getattr(options, "canvas_size", None))
    if state._geo != geo or state._layout != layout:
        state._geo = geo
        state._layout = layout
        state._base_canvas = None
        state._panels_canvas = None
        state._overlay_cache.clear()
        state._gauges = []
    return state, geo


def panel_redraw_key(card: StatusCard, frame_res: Any, options: Any) -> tuple:
    features = frame_res.features
    calibration = frame_res.calibration_progress
    return (
        card.title,
        card.tone,
        bool(features is not None and features.has_face),
        calibration[0] if calibration is not None else None,
        frame_res.calibrated_profile_id,
        getattr(frame_res.telemetry, "calibration_fit_status", None),
        options.hud_mode,
        options.show_position_guide,
        bool(options.recording_info and options.recording_info[0]),
    )


def render_dashboard_frame(
    video_layer: np.ndarray,
    frame_res: Any,
    service: Any,
    source: Any,
    options: Any,
    state: Optional[DashboardState] = None,
    guide: Any = None,
) -> np.ndarray:
    """
    Compose the detailed view for one processed frame.

    Args:
        video_layer: The camera frame with landmarks already drawn.
        frame_res: ``LocalMonitoringFrameResult`` for that frame.
        service: The ``LocalMonitoringService`` that produced it (read-only use).
        source: ``MonitorViewSourceInfo``.
        options: ``MonitorViewOptions`` (``canvas_size`` = window pixel size, if known).
        state: History and caches kept between frames. A throwaway one is used if omitted.
        guide: Optional ``CameraPositioningResult`` (face box for the reticle, guide hint).

    Returns:
        The image. It is reused by the next call with the same ``state``: show or save it now, or
        ``.copy()`` it to keep it.
    """
    state, geo = prepare_frame_state(frame_res, options, state, "detailed")
    limits = read_preset_limits(service)
    card = status_card_for_frame(frame_res, service, limits)
    redraw_key = panel_redraw_key(card, frame_res, options)
    if state.panels_need_redraw(redraw_key):
        state._panels_canvas = draw_detailed_panels(geo, frame_res, service, source, options, state, card, limits)
        state._panels_key = redraw_key
        state._panels_ts_ms = state.last_ts_ms or 0.0

    # The camera tile and EAR card overwrite their whole areas every frame, so the cached panel
    # canvas is reused in place instead of copying the full canvas per frame.
    canvas = state._panels_canvas
    draw_video_tile(canvas, geo, R_VIDEO, video_layer, frame_res, service, source, options, state, card, guide)
    draw_ear_trace(canvas, geo, frame_res, state)
    if getattr(options, "show_help", False):
        canvas = canvas.copy()  # keep the help panel out of the reused panel canvas
        draw_help(canvas, geo, state, getattr(options, "hotkeys", None) or LIVE_HOTKEYS)
    return canvas
