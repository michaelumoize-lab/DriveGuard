"""
DriveGuard — Modern OpenCV Desktop HUD Renderer.

Provides a clean, low-latency (<1 ms/frame) heads-up display for the standalone
PC camera runner (`scripts/run_camera_test.py`).

Design highlights:
- 100% true OpenCV BGR dark palette (eliminating inverted RGB color bugs)
- 100% ASCII-safe rendering (preventing OpenCV Hershey '?' glyph artifacts)
- Two switchable view modes (`[d]` key):
    - ``"driver"`` (default): Slim 48px header, floating EAR/PERCLOS/zone card,
      high-contrast alert callout when WARNING/CRITICAL, minimal bottom hotkey strip.
    - ``"diagnostics"``: Adds a translucent left-side telemetry drawer with live
      rolling EAR sparkline, 6-DoF pose, optical quality, latency, and shadow status.
- Upgraded 4-zone calibration wizard card with 4-step segmented stepper and
  directional gaze cues.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.app.ai.eye_shadow_observer import BinocularShadowTelemetry
from backend.app.alerts import AlertState, map_drowsiness_state_to_alert_state
from backend.app.camera.frame_quality import FrameQualityResult
from backend.app.camera.hud.drawing import (
    blend_rect,
    blend_rounded_rect,
    draw_pill,
    draw_progress_bar,
    put_fitted_text,
    sanitize_ascii,
    wrap_text_lines,
)
from backend.app.camera.hud.panels import (
    draw_alert_callout,
    draw_diagnostics_drawer,
    draw_metric_card,
    draw_top_bar,
)
from backend.app.camera.hud.theme import (
    AMBER,
    AMBER_BG,
    BG_SLATE_800,
    BG_SLATE_950,
    BORDER_SLATE,
    EMERALD,
    EMERALD_BG,
    FONT,
    RED,
    RED_BG,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_WHITE,
)
from backend.app.features import DriverFeatures
from backend.app.intelligence import DrowsinessAssessment
from backend.app.vision.face_landmarker import FaceLandmarkResult


def _draw_calibration_wizard_card(
    canvas: np.ndarray,
    width: int,
    height: int,
    calibration_info: tuple,
) -> None:
    """
    Render the upgraded 4-zone guided calibration wizard card at the bottom of the frame,
    with a 4-segment zone stepper, directional cue pill, smooth progress bar, and
    wrapped instruction/feedback text so nothing is cut off even at 640x480.
    """
    step_num, total_steps, progress_ratio, instruction, is_aligned, feedback = calibration_info

    # Strip redundant "STEP X/Y [ZONE]: " prefix because the stepper & directional pill already show it
    clean_inst = sanitize_ascii(instruction)
    if step_num == 1:
        clean_inst = "Look straight ahead comfortably, keep eyes open, and blink normally."
    elif "]: " in clean_inst:
        clean_inst = clean_inst.split("]: ", 1)[1].strip()

    x1, x2 = 14, width - 14
    inner_w = (x2 - x1) - 28

    direction_cues = {
        1: "o LOOK STRAIGHT",
        2: "<- LOOK LEFT",
        3: "LOOK RIGHT ->",
        4: "v LOOK DOWN",
    }
    cue_txt = direction_cues.get(step_num, f"STEP {step_num}/{total_steps}")
    (cue_tw, _), _ = cv2.getTextSize(cue_txt, FONT, 0.38, 1)
    cue_pill_w = cue_tw + 18

    inst_scale = 0.41 if width >= 720 else 0.38
    inst_max_w = max(120, inner_w - cue_pill_w - 12)
    inst_lines = wrap_text_lines(clean_inst, FONT, inst_scale, inst_max_w, 1, max_lines=2)

    status_tag = "HOLD STEADY - " if is_aligned else "ADJUST HEAD - "
    feed_scale = 0.38 if width >= 720 else 0.36
    feed_lines = wrap_text_lines(f"{status_tag}{feedback}", FONT, feed_scale, inner_w, 1, max_lines=2)

    extra_inst_h = (len(inst_lines) - 1) * 16 if len(inst_lines) > 1 else 0
    extra_feed_h = (len(feed_lines) - 1) * 16 if len(feed_lines) > 1 else 0
    box_h = 114 + extra_inst_h + extra_feed_h
    box_y = height - box_h - 12

    accent = EMERALD if is_aligned else AMBER
    accent_bg = EMERALD_BG if is_aligned else AMBER_BG

    blend_rounded_rect(
        canvas,
        x1,
        box_y,
        x2,
        box_y + box_h,
        BG_SLATE_950,
        alpha=0.92,
        radius=14,
        border_color=accent,
        border_thickness=2,
    )

    # Row 1: 4-Step Segmented Zone Stepper (left) + Cancel Hint + Progress % (right)
    stepper_y = box_y + 22
    zone_steps = ((1, "CENTER"), (2, "LEFT"), (3, "RIGHT"), (4, "DASH"))
    sx = x1 + 14

    pct_txt = f"{int(max(0.0, min(1.0, progress_ratio)) * 100)}%"
    (pct_w, _), _ = cv2.getTextSize(pct_txt, FONT, 0.46, 2)
    cv2.putText(canvas, pct_txt, (x2 - 14 - pct_w, stepper_y + 5), FONT, 0.46, accent, 2, cv2.LINE_AA)

    cancel_hint = "[c] Cancel"
    (cw, _), _ = cv2.getTextSize(cancel_hint, FONT, 0.35, 1)
    cancel_x = x2 - 14 - pct_w - 14 - cw
    cv2.putText(canvas, cancel_hint, (cancel_x, stepper_y + 4), FONT, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)

    stepper_max_x = cancel_x - 10
    for idx, label in zone_steps[: max(1, min(4, total_steps))]:
        if idx < step_num:
            z_fg, z_bg, z_bd = EMERALD, EMERALD_BG, EMERALD
        elif idx == step_num:
            z_fg, z_bg, z_bd = TEXT_WHITE, accent_bg, accent
        else:
            z_fg, z_bg, z_bd = TEXT_DIM, BG_SLATE_800, BORDER_SLATE
        pill_txt = f"{idx} {label}" if width >= 760 else f"{idx}"
        (pw, _), _ = cv2.getTextSize(pill_txt, FONT, 0.35, 1)
        if sx + pw + 18 <= stepper_max_x:
            _, _, nx2, _ = draw_pill(
                canvas,
                pill_txt,
                sx,
                stepper_y,
                z_fg,
                z_bg,
                border_color=z_bd,
                scale=0.35,
                pad_x=7,
                pad_y=4,
                align="left",
            )
            sx = nx2 + 6

    # Row 2: Directional Gaze Cue Pill + Wrapped Instruction (1-2 lines)
    cue_y = box_y + 52
    _, _, cx2, _ = draw_pill(
        canvas,
        cue_txt,
        x1 + 14,
        cue_y,
        TEXT_WHITE,
        accent_bg,
        border_color=accent,
        scale=0.38,
        thickness=1,
        pad_x=9,
        pad_y=5,
        align="left",
    )
    inst_y = cue_y + 4
    for line in inst_lines:
        put_fitted_text(canvas, line, cx2 + 12, inst_y, FONT, inst_scale, TEXT_WHITE, x2 - 14 - (cx2 + 12), 1)
        inst_y += 16

    # Row 3: Rounded Progress Bar
    bar_y1 = box_y + 72 + extra_inst_h
    bar_y2 = bar_y1 + 10
    draw_progress_bar(canvas, x1 + 14, bar_y1, x2 - 14, bar_y2, progress_ratio, accent)

    # Row 4: Full-Width Wrapped Live Alignment Feedback (never competes with Cancel hint)
    feed_y = bar_y2 + 20
    for line in feed_lines:
        put_fitted_text(canvas, line, x1 + 14, feed_y, FONT, feed_scale, accent, inner_w, 1)
        feed_y += 16


def _draw_toast_banner(
    canvas: np.ndarray,
    width: int,
    height: int,
    message: str,
    accent_color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int],
) -> None:
    """
    Render a centered multi-line notification toast near the bottom of the frame
    so long calibration failure or status messages wrap cleanly without cutting off.
    """
    box_w = min(width - 28, 760)
    inner_w = box_w - 28
    scale = 0.43 if width >= 720 else 0.39
    lines = wrap_text_lines(message, FONT, scale, inner_w, 1, max_lines=3)
    if not lines:
        return

    line_h = 20
    box_h = max(44, len(lines) * line_h + 22)
    x1 = (width - box_w) // 2
    x2 = x1 + box_w
    y1 = height - box_h - 14
    y2 = y1 + box_h

    blend_rounded_rect(
        canvas, x1, y1, x2, y2, bg_color, alpha=0.92, radius=12, border_color=accent_color, border_thickness=2
    )

    start_y = y1 + 24 if len(lines) > 1 else y1 + (box_h + 10) // 2
    for idx, line in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(line, FONT, scale, 1)
        if tw <= inner_w:
            tx = x1 + (box_w - tw) // 2
            cv2.putText(canvas, line, (tx, start_y + idx * line_h), FONT, scale, TEXT_WHITE, 1, cv2.LINE_AA)
        else:
            put_fitted_text(canvas, line, x1 + 14, start_y + idx * line_h, FONT, scale, TEXT_WHITE, inner_w, 1)


def _draw_bottom_hotkey_strip(
    canvas: np.ndarray,
    width: int,
    height: int,
    hud_mode: str,
    audio_enabled: bool,
    is_recording: bool,
    show_guide: bool,
    draw_mesh: bool,
    draw_eyes: bool,
    camera_mount: Optional[str] = None,
    audio_available: bool = True,
) -> None:
    """Render a slim, uncluttered 30px bottom hotkey footer bar."""
    strip_h = 30
    y1 = height - strip_h - 4
    y2 = height - 4
    blend_rect(canvas, 4, y1, width - 4, y2, BG_SLATE_950, 0.78)
    cv2.line(canvas, (4, y1), (width - 4, y1), BORDER_SLATE, 1)

    d_lbl = "Driver" if hud_mode == "diagnostics" else "Diag"
    v_lbl = "Angled" if (camera_mount and str(camera_mount).strip().lower() == "webcam") else "Webcam"
    parts = [
        "[c] Calibrate",
        f"[v] {v_lbl}",
        f"[d] {d_lbl}",
        f"[p] Guide:{'ON' if show_guide else 'OFF'}",
        f"[a] Audio:{('N/A' if not audio_available else 'ON' if audio_enabled else 'MUTED')}",
        f"[r] Rec:{'ON' if is_recording else 'OFF'}",
        "[m] Mirror",
        f"[w] Mesh:{'ON' if draw_mesh else 'OFF'}",
        f"[e] Eyes:{'ON' if draw_eyes else 'OFF'}",
        "[s] Snap",
        "[q] Quit",
    ]
    if width < 820:
        parts = [
            "[c] Cal",
            f"[v] {v_lbl}",
            f"[d] {d_lbl}",
            "[p] Guide",
            "[a] Audio",
            "[r] Rec",
            "[m] Mirror",
            "[q] Quit",
        ]
    line = "   ".join(parts)
    put_fitted_text(canvas, line, 16, y1 + 20, FONT, 0.36, TEXT_MUTED, width - 32, 1)


def draw_diagnostic_hud(
    frame: np.ndarray,
    source_id: str,
    actual_res: Tuple[int, int],
    ingestion_fps: float,
    display_fps: float,
    frame_age_ms: float,
    buffer_stats: dict,
    quality: Optional[FrameQualityResult] = None,
    landmark_result: Optional[FaceLandmarkResult] = None,
    driver_features: Optional[DriverFeatures] = None,
    assessment: Optional[DrowsinessAssessment] = None,
    draw_mesh: bool = False,
    draw_eyes: bool = True,
    calibration_info: Optional[tuple] = None,
    calibration_banner: Optional[str] = None,
    calibrated_profile_name: Optional[str] = None,
    recording_info: Optional[Tuple[bool, float, int]] = None,
    show_position_guide: bool = False,
    alert_state: Optional[AlertState] = None,
    is_recovering: bool = False,
    audio_warnings_enabled: bool = True,
    audio_available: bool = True,
    audio_feedback_banner: Optional[str] = None,
    shadow_telemetry: Optional[BinocularShadowTelemetry] = None,
    shadow_enabled: bool = False,
    active_reason_text: Optional[str] = None,
    hud_mode: str = "driver",
    ear_history: Optional[Sequence[float]] = None,
    camera_mount: Optional[str] = None,
) -> np.ndarray:
    """
    Render the DriveGuard Desktop HUD onto a non-mutating copy of ``frame``.

    Preserves full backwards compatibility with existing callers and tests:
    - Does not mutate ``frame`` in place.
    - Renders the 3px outer alert border using ``effective_alert.hud_color_bgr``.
    - Supports ``hud_mode="driver"`` (default, clean cockpit) and
      ``hud_mode="diagnostics"`` (expanded engineering telemetry + EAR sparkline).
    """
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    # Resolve effective alert state
    effective_alert = alert_state
    if effective_alert is None and assessment is not None:
        effective_alert = map_drowsiness_state_to_alert_state(assessment.state)
    if effective_alert is None:
        effective_alert = AlertState.NORMAL

    is_calibrating = calibration_info is not None

    # 1. Slim Top Header Bar (48px)
    top_bar_bottom = draw_top_bar(
        canvas=canvas,
        width=width,
        ingestion_fps=ingestion_fps,
        effective_alert=effective_alert,
        is_recovering=is_recovering,
        calibrated_profile_name=calibrated_profile_name,
        is_calibrating=is_calibrating,
        audio_warnings_enabled=audio_warnings_enabled,
        recording_info=recording_info,
        hud_mode=hud_mode,
        camera_mount=camera_mount,
        audio_available=audio_available,
    )

    # 2. High-Contrast Alert Callout (WARNING / CRITICAL only, outside calibration)
    content_top_y = top_bar_bottom + 10
    if not is_calibrating and effective_alert in (AlertState.WARNING, AlertState.CRITICAL):
        reason = active_reason_text or (
            assessment.primary_reason_text if assessment is not None else "Elevated fatigue detected"
        )
        callout_bottom = draw_alert_callout(
            canvas=canvas,
            width=width,
            top_y=top_bar_bottom,
            effective_alert=effective_alert,
            reason_text=reason,
            is_recovering=is_recovering,
        )
        content_top_y = callout_bottom + 10

    # Reserve bottom clearance so side cards never collide with calibration / guide / footer
    if is_calibrating:
        bottom_limit_y = height - 140
    elif show_position_guide:
        bottom_limit_y = height - 104
    elif calibration_banner or audio_feedback_banner:
        bottom_limit_y = height - 74
    else:
        bottom_limit_y = height - 42

    # 3. Right Floating Live Metrics Card (EAR meter, PERCLOS gauge, Zone, Blinks/Yawns)
    if not is_calibrating:
        draw_metric_card(
            canvas=canvas,
            width=width,
            height=height,
            top_y=content_top_y,
            driver_features=driver_features,
            calibrated_profile_name=calibrated_profile_name,
            bottom_limit_y=bottom_limit_y,
        )

    # 4. Left Floating Diagnostics Drawer (Diagnostics Mode only)
    if hud_mode == "diagnostics" and not is_calibrating:
        draw_diagnostics_drawer(
            canvas=canvas,
            width=width,
            top_y=content_top_y,
            bottom_limit_y=bottom_limit_y,
            source_id=source_id,
            actual_res=actual_res,
            ingestion_fps=ingestion_fps,
            display_fps=display_fps,
            frame_age_ms=frame_age_ms,
            buffer_stats=buffer_stats,
            quality=quality,
            landmark_result=landmark_result,
            driver_features=driver_features,
            assessment=assessment,
            calibrated_profile_name=calibrated_profile_name,
            shadow_telemetry=shadow_telemetry,
            shadow_enabled=shadow_enabled,
            active_reason_text=active_reason_text,
            ear_history=ear_history,
        )

    # 5. Bottom Region: Calibration Wizard Card > Toast Banner > Hotkey Strip
    if calibration_info is not None:
        _draw_calibration_wizard_card(canvas, width, height, calibration_info)
    elif calibration_banner:
        is_failure = "FAILED" in calibration_banner.upper()
        _draw_toast_banner(
            canvas,
            width,
            height,
            calibration_banner,
            accent_color=RED if is_failure else EMERALD,
            bg_color=RED_BG if is_failure else EMERALD_BG,
        )
    elif audio_feedback_banner:
        upper_banner = audio_feedback_banner.upper()
        is_warn = (
            "MUTED" in upper_banner
            or "NO AUDIO" in upper_banner
            or "OFF" in upper_banner
            or "RECALIBRATE" in upper_banner
            or "NEEDS CALIBRATION" in upper_banner
            or "FINISH OR CANCEL" in upper_banner
        )
        _draw_toast_banner(
            canvas,
            width,
            height,
            audio_feedback_banner,
            accent_color=AMBER if is_warn else EMERALD,
            bg_color=AMBER_BG if is_warn else EMERALD_BG,
        )
    elif not show_position_guide:
        _draw_bottom_hotkey_strip(
            canvas=canvas,
            width=width,
            height=height,
            hud_mode=hud_mode,
            audio_enabled=audio_warnings_enabled,
            audio_available=audio_available,
            is_recording=bool(recording_info and recording_info[0]),
            show_guide=show_position_guide,
            draw_mesh=draw_mesh,
            draw_eyes=draw_eyes,
            camera_mount=camera_mount,
        )

    # 6. Alert-Aware Outer Viewport Border (3px, guarantees pixel (1,1) == hud_color_bgr)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), effective_alert.hud_color_bgr, 3)

    return canvas
