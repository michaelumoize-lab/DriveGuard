"""
DriveGuard — Shared live monitor view (landmark overlay + diagnostic HUD).

One render function used by both desktop entry points so they always show the same values:

  * ``scripts/run_camera_test.py``  (live webcam / phone camera)
  * ``scripts/run_video_eval.py``   (offline video file, optional live preview)

It only draws. It never changes pipeline state, so the preview cannot affect recorded telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from backend.app.camera.desktop_hud import draw_diagnostic_hud
from backend.app.camera.positioning_guide import draw_positioning_guide, evaluate_camera_position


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
    if opts.show_position_guide and not service.is_calibrating:
        height, width = frame.shape[:2]
        guide = evaluate_camera_position(
            landmark_result=frame_res.landmark,
            head_pose=features.head_pose if features else None,
            quality=frame_res.quality,
            frame_width=width,
            frame_height=height,
            camera_mount=service.camera_mount,
        )
        rendered = draw_positioning_guide(canvas=rendered, guide_res=guide, is_calibrating=False)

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
