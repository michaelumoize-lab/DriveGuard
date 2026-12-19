"""
DriveGuard - Overlay HUD panels: top bar, alert callout, metric card and diagnostics drawer.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.app.ai.eye_shadow_observer import BinocularShadowTelemetry
from backend.app.alerts import AlertState
from backend.app.camera.frame_quality import FrameQualityResult, QualityStatus
from backend.app.camera.hud.drawing import (
    alert_background,
    blend_rect,
    blend_rounded_rect,
    draw_pill,
    draw_progress_bar,
    put_fitted_text,
    truncate_middle,
    wrap_text_lines,
)
from backend.app.camera.hud.theme import (
    AMBER,
    AMBER_BG,
    BG_SLATE_800,
    BG_SLATE_900,
    BG_SLATE_950,
    BORDER_SLATE,
    EMERALD,
    EMERALD_BG,
    FONT,
    RED,
    RED_BG,
    SKY,
    SKY_BG,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_SECONDARY,
    TEXT_WHITE,
    TOP_BAR_HEIGHT,
)
from backend.app.features import DriverFeatures
from backend.app.intelligence import DrowsinessAssessment
from backend.app.vision.face_landmarker import FaceLandmarkResult


def draw_top_bar(
    canvas: np.ndarray,
    width: int,
    ingestion_fps: float,
    effective_alert: AlertState,
    is_recovering: bool,
    calibrated_profile_name: Optional[str],
    is_calibrating: bool,
    audio_warnings_enabled: bool,
    recording_info: Optional[Tuple[bool, float, int]],
    hud_mode: str,
    camera_mount: Optional[str] = None,
    audio_available: bool = True,
) -> int:
    """Render the slim 48px glassmorphic top header bar."""
    bar_h = TOP_BAR_HEIGHT
    blend_rect(canvas, 0, 0, width, bar_h, BG_SLATE_950, 0.86)
    cv2.line(canvas, (0, bar_h), (width, bar_h), BORDER_SLATE, 1)

    # Left accent stripe & brand title
    cv2.rectangle(canvas, (12, 12), (16, bar_h - 12), SKY, -1)
    title = "DriveGuard"
    cy = bar_h // 2
    (tw, th), _ = cv2.getTextSize(title, FONT, 0.56, 2)
    cv2.putText(canvas, title, (24, cy + th // 2), FONT, 0.56, TEXT_WHITE, 2, cv2.LINE_AA)
    left_cursor = 24 + tw + 12

    # Prominent primary operational/alert status pill
    if is_calibrating:
        status_label = "CALIBRATING"
        status_fg, status_bg = SKY, SKY_BG
    elif not calibrated_profile_name:
        status_label = "CALIBRATION REQUIRED" if width >= 780 else "CALIBRATE [c]"
        status_fg, status_bg = AMBER, AMBER_BG
    else:
        suffix = " | REC" if is_recovering else ""
        status_label = f"{effective_alert.value}{suffix}"
        status_fg = effective_alert.hud_color_bgr
        status_bg = alert_background(effective_alert)

    _, _, sx2, _ = draw_pill(
        canvas,
        status_label,
        left_cursor,
        cy,
        status_fg,
        status_bg,
        border_color=status_fg,
        scale=0.40,
        thickness=1,
        pad_x=9,
        pad_y=5,
        align="left",
        dot_color=status_fg,
    )
    left_reserved = sx2 + 12

    # Right-to-left compact status pills
    cur_x = width - 14

    # 1. Recording indicator (highest priority on right when active)
    if recording_info is not None and recording_info[0]:
        _, rec_elapsed, _ = recording_info
        rec_m = int(rec_elapsed // 60)
        rec_s = int(rec_elapsed % 60)
        rec_txt = f"REC {rec_m:02d}:{rec_s:02d}"
        bx1, _, _, _ = draw_pill(
            canvas,
            rec_txt,
            cur_x,
            cy,
            RED,
            RED_BG,
            border_color=RED,
            scale=0.38,
            pad_x=8,
            pad_y=4,
            align="right",
            dot_color=RED,
        )
        cur_x = bx1 - 8

    # 2. FPS badge
    if ingestion_fps >= 24.0:
        fps_fg, fps_bg = EMERALD, EMERALD_BG
    elif ingestion_fps >= 14.0:
        fps_fg, fps_bg = AMBER, AMBER_BG
    else:
        fps_fg, fps_bg = RED, RED_BG
    fps_txt = f"{ingestion_fps:.0f} FPS"
    (fw, _), _ = cv2.getTextSize(fps_txt, FONT, 0.38, 1)
    if cur_x - (fw + 22) > left_reserved:
        bx1, _, _, _ = draw_pill(
            canvas, fps_txt, cur_x, cy, fps_fg, fps_bg, border_color=fps_fg, scale=0.38, pad_x=8, pad_y=4, align="right"
        )
        cur_x = bx1 - 8

    # 3. Audio badge (Fix 6: reflects whether sound can actually play, not just the setting)
    if not audio_available:
        aud_txt, aud_fg, aud_bg, aud_border = "NO AUDIO", RED, RED_BG, RED
    elif audio_warnings_enabled:
        aud_txt, aud_fg, aud_bg, aud_border = "AUDIO ON", EMERALD, EMERALD_BG, EMERALD
    else:
        # Fix 5: mute silences ATTENTION/WARNING only; the CRITICAL alarm always sounds.
        aud_txt, aud_fg, aud_bg, aud_border = "WARN MUTED", AMBER, AMBER_BG, AMBER
    (aw, _), _ = cv2.getTextSize(aud_txt, FONT, 0.38, 1)
    # A missing audio device is safety-critical: always draw that badge.
    if (not audio_available) or cur_x - (aw + 26) > left_reserved:
        bx1, _, _, _ = draw_pill(
            canvas,
            aud_txt,
            cur_x,
            cy,
            aud_fg,
            aud_bg,
            border_color=aud_border,
            scale=0.38,
            pad_x=8,
            pad_y=4,
            align="right",
        )
        cur_x = bx1 - 8

    # 4. Mode badge (Driver vs Diagnostics)
    mode_txt = "DIAGNOSTICS" if hud_mode == "diagnostics" else "DRIVER VIEW"
    mode_fg = SKY if hud_mode == "diagnostics" else TEXT_SECONDARY
    mode_bg = SKY_BG if hud_mode == "diagnostics" else BG_SLATE_800
    mode_border = SKY if hud_mode == "diagnostics" else BORDER_SLATE
    (mw, _), _ = cv2.getTextSize(mode_txt, FONT, 0.38, 1)
    if cur_x - (mw + 24) > left_reserved + 12:
        bx1, _, _, _ = draw_pill(
            canvas,
            mode_txt,
            cur_x,
            cy,
            mode_fg,
            mode_bg,
            border_color=mode_border,
            scale=0.38,
            pad_x=8,
            pad_y=4,
            align="right",
        )
        cur_x = bx1 - 8

    # 5. Camera Mount badge (WEBCAM vs ANGLED CAM)
    if camera_mount is not None:
        is_webcam = str(camera_mount).strip().lower() == "webcam"
        mount_txt = "WEBCAM" if is_webcam else "ANGLED CAM"
        mount_fg = EMERALD if is_webcam else AMBER
        mount_bg = EMERALD_BG if is_webcam else AMBER_BG
        mount_border = EMERALD if is_webcam else AMBER
        (cw, _), _ = cv2.getTextSize(mount_txt, FONT, 0.38, 1)
        if cur_x - (cw + 24) > left_reserved + 12:
            draw_pill(
                canvas,
                mount_txt,
                cur_x,
                cy,
                mount_fg,
                mount_bg,
                border_color=mount_border,
                scale=0.38,
                pad_x=8,
                pad_y=4,
                align="right",
            )

    return bar_h


def draw_alert_callout(
    canvas: np.ndarray,
    width: int,
    top_y: int,
    effective_alert: AlertState,
    reason_text: str,
    is_recovering: bool,
) -> int:
    """
    Draw a high-contrast multi-line alert banner directly below the header when
    WARNING or CRITICAL so full drowsiness reasons never cut off.
    Returns bottom Y coordinate of the banner.
    """
    banner_w = min(width - 28, 880)
    inner_w = banner_w - 28
    scale = 0.44 if width >= 720 else 0.39

    prefix = "CRITICAL ALERT" if effective_alert == AlertState.CRITICAL else "DROWSINESS WARNING"
    if is_recovering:
        prefix += " (RECOVERING)"
    full_msg = f"{prefix}  |  {reason_text}"
    lines = wrap_text_lines(full_msg, FONT, scale, inner_w, 1, max_lines=2)
    if not lines:
        return top_y

    line_h = 20
    banner_h = max(38, len(lines) * line_h + 18)
    x1 = (width - banner_w) // 2
    x2 = x1 + banner_w
    y1 = top_y + 8
    y2 = y1 + banner_h

    fg = effective_alert.hud_color_bgr
    bg = alert_background(effective_alert)
    blend_rounded_rect(canvas, x1, y1, x2, y2, bg, alpha=0.92, radius=10, border_color=fg, border_thickness=2)

    start_y = y1 + 24 if len(lines) > 1 else y1 + (banner_h + 10) // 2
    for idx, line in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(line, FONT, scale, 1)
        if tw <= inner_w:
            tx = x1 + (banner_w - tw) // 2
            cv2.putText(canvas, line, (tx, start_y + idx * line_h), FONT, scale, TEXT_WHITE, 1, cv2.LINE_AA)
        else:
            put_fitted_text(canvas, line, x1 + 14, start_y + idx * line_h, FONT, scale, TEXT_WHITE, inner_w, 1)
    return y2


def draw_metric_card(
    canvas: np.ndarray,
    width: int,
    height: int,
    top_y: int,
    driver_features: Optional[DriverFeatures],
    calibrated_profile_name: Optional[str],
    bottom_limit_y: int,
) -> None:
    """
    Render a compact floating right-side telemetry card with visual EAR & PERCLOS
    meters, active gaze zone pill, and blink/yawn counters.
    """
    card_w = 212 if width >= 900 else 174
    card_h = 178
    if top_y + card_h > bottom_limit_y:
        card_h = max(124, bottom_limit_y - top_y)
    if card_h < 124 or width < 560:
        return

    x2 = width - 14
    x1 = x2 - card_w
    y1 = top_y
    y2 = y1 + card_h

    blend_rounded_rect(canvas, x1, y1, x2, y2, BG_SLATE_900, alpha=0.80, radius=12, border_color=BORDER_SLATE)

    pad = 12
    ix1 = x1 + pad
    ix2 = x2 - pad
    inner_w = ix2 - ix1

    has_face = driver_features is not None and driver_features.has_face
    if not has_face:
        put_fitted_text(canvas, "LIVE METRICS", ix1, y1 + 22, FONT, 0.40, TEXT_MUTED, inner_w, 1)
        status_msg = driver_features.face_status.value if driver_features is not None else "WAITING"
        put_fitted_text(canvas, "NO FACE DETECTED", ix1, y1 + 54, FONT, 0.44, AMBER, inner_w, 1)
        put_fitted_text(canvas, f"Status: {status_msg}", ix1, y1 + 78, FONT, 0.36, TEXT_MUTED, inner_w, 1)
        put_fitted_text(canvas, "Center face in view", ix1, y1 + 102, FONT, 0.36, TEXT_DIM, inner_w, 1)
        return

    ear = driver_features.ear
    perclos = driver_features.perclos
    blink = driver_features.blink
    mar = driver_features.mar
    pose = driver_features.head_pose

    # --- 1. EAR Meter ---
    cur_y = y1 + 20
    cv2.putText(canvas, "EYE OPENNESS (EAR)", (ix1, cur_y), FONT, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
    ear_val = float(ear.weighted_ear)
    thr_val = float(ear.closure_threshold)
    ear_txt = f"{ear_val:.2f}"
    ear_color = RED if (calibrated_profile_name and ear.is_closed) else (EMERALD if ear_val > thr_val + 0.03 else AMBER)
    (ew, _), _ = cv2.getTextSize(ear_txt, FONT, 0.44, 1)
    cv2.putText(canvas, ear_txt, (ix2 - ew, cur_y), FONT, 0.44, ear_color, 1, cv2.LINE_AA)

    bar_y1 = cur_y + 8
    bar_y2 = bar_y1 + 10
    ear_min, ear_max = 0.06, 0.40
    ear_ratio = (ear_val - ear_min) / (ear_max - ear_min)
    thr_ratio = (thr_val - ear_min) / (ear_max - ear_min) if thr_val > 0 else None
    draw_progress_bar(canvas, ix1, bar_y1, ix2, bar_y2, ear_ratio, ear_color, marker_ratio=thr_ratio)

    sub_y = bar_y2 + 14
    if calibrated_profile_name and thr_val > 0:
        sub_txt = f"L:{ear.left_ear:.2f} R:{ear.right_ear:.2f} Thr:{thr_val:.2f}"
    else:
        sub_txt = f"L:{ear.left_ear:.2f} R:{ear.right_ear:.2f} (Uncal)"
    put_fitted_text(canvas, sub_txt, ix1, sub_y, FONT, 0.34, TEXT_DIM, inner_w, 1)

    # --- 2. PERCLOS Gauge ---
    cur_y = sub_y + 20
    cv2.putText(canvas, "PERCLOS (60s)", (ix1, cur_y), FONT, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
    if perclos.is_reliable:
        p_val = float(perclos.perclos_pct)
        p_txt = f"{p_val:.1f}%"
        p_color = RED if p_val >= 20.0 else (AMBER if p_val >= 12.0 else EMERALD)
        p_ratio = min(1.0, p_val / 30.0)
    else:
        p_txt = f"{perclos.coverage_pct:.0f}% cov"
        p_color = TEXT_MUTED
        p_ratio = min(1.0, perclos.coverage_pct / 100.0)
    (pw, _), _ = cv2.getTextSize(p_txt, FONT, 0.40, 1)
    cv2.putText(canvas, p_txt, (ix2 - pw, cur_y), FONT, 0.40, p_color, 1, cv2.LINE_AA)

    pbar_y1 = cur_y + 7
    pbar_y2 = pbar_y1 + 8
    draw_progress_bar(canvas, ix1, pbar_y1, ix2, pbar_y2, p_ratio, p_color)

    # --- 3. Zone & Counters ---
    cur_y = pbar_y2 + 22
    zone_label = pose.zone.value.replace("_", " ")
    zone_fg = EMERALD if pose.zone.value == "CENTER" else SKY
    zone_bg = EMERALD_BG if pose.zone.value == "CENTER" else SKY_BG
    draw_pill(
        canvas,
        zone_label,
        ix1,
        cur_y,
        zone_fg,
        zone_bg,
        border_color=zone_fg,
        scale=0.35,
        pad_x=7,
        pad_y=3,
        align="left",
    )

    counts_y = cur_y + 24
    if counts_y + 18 <= y2:
        counts_txt = f"Blinks: {blink.total_blink_count}   Yawns: {mar.total_yawn_count}"
        put_fitted_text(canvas, counts_txt, ix1, counts_y, FONT, 0.37, TEXT_SECONDARY, inner_w, 1)

    prof_y = counts_y + 18
    if prof_y + 6 <= y2:
        if calibrated_profile_name:
            put_fitted_text(canvas, f"Profile: {calibrated_profile_name}", ix1, prof_y, FONT, 0.34, SKY, inner_w, 1)
        else:
            put_fitted_text(canvas, "Press [c] to calibrate", ix1, prof_y, FONT, 0.34, AMBER, inner_w, 1)


def draw_diagnostics_drawer(
    canvas: np.ndarray,
    width: int,
    top_y: int,
    bottom_limit_y: int,
    source_id: str,
    actual_res: Tuple[int, int],
    ingestion_fps: float,
    display_fps: float,
    frame_age_ms: float,
    buffer_stats: dict,
    quality: Optional[FrameQualityResult],
    landmark_result: Optional[FaceLandmarkResult],
    driver_features: Optional[DriverFeatures],
    assessment: Optional[DrowsinessAssessment],
    calibrated_profile_name: Optional[str],
    shadow_telemetry: Optional[BinocularShadowTelemetry],
    shadow_enabled: bool,
    active_reason_text: Optional[str],
    ear_history: Optional[Sequence[float]],
) -> None:
    """
    Render the left-side engineering diagnostics drawer (toggled via [d]).
    Includes a live EAR waveform sparkline, 6-DoF head pose, optical metrics,
    latency breakdown, and optional CNN shadow observer readout.
    """
    drawer_w = 310 if width >= 960 else 236
    inner_w_est = drawer_w - 24
    reason_lines_est = (
        len(
            wrap_text_lines(
                f"Reason: {active_reason_text or assessment.primary_reason_text}",
                FONT,
                0.36,
                inner_w_est,
                1,
                max_lines=3,
            )
        )
        if assessment is not None
        else 0
    )
    # Auto-fit drawer height tightly to the exact lines to be rendered
    expected_lines = 5 + (1 + reason_lines_est if assessment is not None else 0) + (1 if quality is not None else 0)
    spark_h = 48 if (bottom_limit_y - top_y) >= 220 else 34
    ideal_h = 36 + spark_h + 16 + expected_lines * 18 + 10
    drawer_h = min(ideal_h, max(150, bottom_limit_y - top_y))
    if drawer_h < 150 or width < 600:
        return

    x1 = 14
    x2 = x1 + drawer_w
    y1 = top_y
    y2 = y1 + drawer_h

    blend_rounded_rect(canvas, x1, y1, x2, y2, BG_SLATE_900, alpha=0.84, radius=12, border_color=SKY)

    pad = 12
    ix1 = x1 + pad
    ix2 = x2 - pad
    inner_w = ix2 - ix1

    # Header
    put_fitted_text(canvas, "DIAGNOSTICS TELEMETRY", ix1, y1 + 20, FONT, 0.38, SKY, inner_w, 1)
    cv2.line(canvas, (ix1, y1 + 27), (ix2, y1 + 27), BORDER_SLATE, 1)

    cur_y = y1 + 36

    # 1. Live EAR Sparkline (if enough space)
    spark_h = 48 if drawer_h >= 220 else 34
    sx1, sy1, sx2, sy2 = ix1, cur_y, ix2, cur_y + spark_h
    blend_rounded_rect(canvas, sx1, sy1, sx2, sy2, BG_SLATE_950, alpha=0.92, radius=6, border_color=BORDER_SLATE)

    # Threshold reference line on sparkline
    thr_ear = (
        float(driver_features.ear.closure_threshold)
        if (driver_features is not None and driver_features.ear.closure_threshold > 0)
        else 0.21
    )
    ear_min, ear_max = 0.05, 0.42
    thr_norm = max(0.0, min(1.0, (thr_ear - ear_min) / (ear_max - ear_min)))
    thr_py = int(sy2 - 4 - thr_norm * (spark_h - 8))
    cv2.line(canvas, (sx1 + 4, thr_py), (sx2 - 4, thr_py), AMBER, 1, cv2.LINE_AA)

    if ear_history and len(ear_history) >= 2:
        samples = list(ear_history)[-60:]
        n = len(samples)
        pts = []
        plot_w = max(1, (sx2 - sx1) - 8)
        plot_h = max(1, spark_h - 8)
        for idx, val in enumerate(samples):
            px = sx1 + 4 + int(round((idx / max(1, n - 1)) * plot_w))
            vn = max(0.0, min(1.0, (float(val) - ear_min) / (ear_max - ear_min)))
            py = sy2 - 4 - int(round(vn * plot_h))
            pts.append((px, py))
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, SKY, 1, cv2.LINE_AA)
    else:
        put_fitted_text(
            canvas, "EAR waveform (waiting...)", sx1 + 8, sy1 + spark_h // 2 + 4, FONT, 0.33, TEXT_DIM, inner_w - 12, 1
        )

    cur_y = sy2 + 16
    line_step = 18

    def emit(label: str, color: Tuple[int, int, int] = TEXT_SECONDARY) -> None:
        nonlocal cur_y
        if cur_y + 4 <= y2 - 6:
            put_fitted_text(canvas, label, ix1, cur_y, FONT, 0.36, color, inner_w, 1)
            cur_y += line_step

    # 2. Head Pose (6-DoF)
    if driver_features is not None and driver_features.has_face:
        p = driver_features.head_pose
        if calibrated_profile_name:
            emit(f"Pose Rel: Y:{p.rel_yaw_deg:+.0f} P:{p.rel_pitch_deg:+.0f} R:{p.rel_roll_deg:+.0f} deg", SKY)
            emit(f"Pose Raw: Y:{p.yaw_deg:+.0f} P:{p.pitch_deg:+.0f} | MAR:{driver_features.mar.mar:.2f}", TEXT_MUTED)
        else:
            emit(f"Pose Raw: Y:{p.yaw_deg:+.0f} P:{p.pitch_deg:+.0f} R:{p.roll_deg:+.0f} deg", SKY)
            emit(f"MAR: {driver_features.mar.mar:.2f} | Blinks: {driver_features.blink.total_blink_count}", TEXT_MUTED)
    else:
        emit("Pose: No face tracked", TEXT_MUTED)

    # 3. Assessment & Confidence
    if assessment is not None:
        reason = active_reason_text or assessment.primary_reason_text
        emit(
            f"Conf: {assessment.confidence.overall_confidence:.2f} [{assessment.confidence.tier.value}]",
            TEXT_SECONDARY,
        )
        for r_line in wrap_text_lines(f"Reason: {reason}", FONT, 0.36, inner_w, 1, max_lines=3):
            emit(r_line, TEXT_WHITE)

    # 4. Optical Quality
    if quality is not None:
        q_col = EMERALD if quality.status == QualityStatus.EXCELLENT else AMBER
        emit(
            f"Opt: {quality.status.value} (L:{quality.mean_luminance:.0f} B:{quality.blur_variance:.0f})",
            q_col,
        )

    # 5. Latency & Stream Stats
    ai_ms = f"{landmark_result.inference_latency_ms:.1f}ms" if landmark_result is not None else "N/A"
    dropped = buffer_stats.get("total_dropped", 0)
    emit(f"AI: {ai_ms} | Age: {frame_age_ms:.0f}ms | Drop: {dropped}", TEXT_MUTED)
    src_short = truncate_middle(str(source_id), 14)
    emit(f"{actual_res[0]}x{actual_res[1]} | In:{ingestion_fps:.0f} Disp:{display_fps:.0f} | {src_short}", TEXT_DIM)

    # 6. Optional CNN Shadow Observer
    if shadow_enabled:
        if shadow_telemetry is None:
            emit("CNN Shadow: Initializing...", AMBER)
        else:
            tag = (
                "CONSENSUS"
                if shadow_telemetry.binocular_agreement is True
                else ("DIVERGENT" if shadow_telemetry.binocular_agreement is False else shadow_telemetry.status_label)
            )
            emit(f"CNN Shadow: {tag} ({shadow_telemetry.inference_latency_ms:.1f}ms)", SKY)
    else:
        emit("CNN Shadow: OFF (press [x])", TEXT_DIM)
