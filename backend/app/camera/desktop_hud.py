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
from backend.app.camera.frame_quality import FrameQualityResult, QualityStatus
from backend.app.features import DriverFeatures
from backend.app.intelligence import DrowsinessAssessment
from backend.app.vision.face_landmarker import FaceLandmarkResult, FaceLandmarkStatus

FONT = cv2.FONT_HERSHEY_SIMPLEX


def rgb(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """Convert standard RGB (0-255) into an OpenCV BGR tuple."""
    return (int(b), int(g), int(r))


# ---------------------------------------------------------------------------
# DriveGuard Dark Theme Palette (True OpenCV BGR)
# ---------------------------------------------------------------------------
BG_SLATE_950 = rgb(10, 15, 28)
BG_SLATE_900 = rgb(15, 23, 42)
BG_SLATE_800 = rgb(30, 41, 59)
BORDER_SLATE = rgb(51, 65, 85)
BORDER_LIGHT = rgb(71, 85, 105)

TEXT_WHITE = rgb(248, 250, 252)
TEXT_SECONDARY = rgb(203, 213, 225)
TEXT_MUTED = rgb(148, 163, 184)
TEXT_DIM = rgb(100, 116, 139)

# Semantic status colors aligned with AlertState.hud_color_bgr
EMERALD = (34, 197, 94)      # Matches AlertState.NORMAL.hud_color_bgr
EMERALD_BG = rgb(8, 56, 42)
AMBER = (8, 179, 234)        # Matches AlertState.ATTENTION.hud_color_bgr
AMBER_BG = rgb(56, 38, 10)
ORANGE = (22, 115, 249)      # Matches AlertState.WARNING.hud_color_bgr
ORANGE_BG = rgb(66, 28, 10)
RED = (68, 68, 239)          # Matches AlertState.CRITICAL.hud_color_bgr
RED_BG = rgb(72, 14, 18)
SKY = rgb(56, 189, 248)
SKY_BG = rgb(12, 42, 64)

TOP_BAR_HEIGHT = 48


def sanitize_ascii(text: str) -> str:
    """
    Convert common Unicode punctuation to clean ASCII so OpenCV's Hershey
    bitmap font never renders '?' or '???'.
    """
    replacements = (
        ("\xb0", " deg"),
        ("\u2014", " - "),
        ("\u2013", "-"),
        ("\u00b7", "|"),
        ("\u2022", "|"),
        ("\u2190", "<-"),
        ("\u2192", "->"),
        ("\u2193", "v"),
        ("\u2026", "..."),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out.encode("ascii", errors="ignore").decode("ascii")


def truncate_middle(text: str, max_chars: int = 32) -> str:
    """Truncate long identifiers in the middle with '...'."""
    clean = sanitize_ascii(text)
    if len(clean) <= max_chars:
        return clean
    half = max(1, (max_chars - 3) // 2)
    return clean[:half] + "..." + clean[-half:]


def wrap_text_lines(
    text: str,
    font: int,
    scale: float,
    max_w: int,
    thickness: int = 1,
    max_lines: int = 3,
) -> list[str]:
    """
    Word-wrap ASCII-sanitized text to fit within ``max_w`` pixels across at most
    ``max_lines`` lines. Only truncates the final line with '...' if text still
    overflows ``max_lines``.
    """
    clean = sanitize_ascii(text).strip()
    if not clean or max_w <= 20:
        return []

    words = clean.split()
    lines: list[str] = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        (cw, _), _ = cv2.getTextSize(candidate, font, scale, thickness)
        if cw <= max_w:
            current = candidate
        else:
            if current:
                lines.append(current)
                current = word
            else:
                # Single word wider than max_w: keep it and let final fit clamp it
                lines.append(word)
                current = ""
            if len(lines) >= max_lines:
                break

    if current and len(lines) < max_lines:
        lines.append(current)
    elif current and len(lines) == max_lines:
        # Append remaining text indicator onto the last line so truncation shows '...'
        lines[-1] = f"{lines[-1]} {current}"

    return lines[:max_lines]


def put_fitted_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    font: int,
    scale: float,
    color: Tuple[int, int, int],
    max_w: int,
    thickness: int = 1,
) -> int:
    """
    Render ASCII-sanitized text guaranteed not to exceed ``max_w`` pixels.
    Returns rendered text width.
    """
    clean = sanitize_ascii(text)
    if max_w <= 12 or not clean:
        return 0
    (tw, _), _ = cv2.getTextSize(clean, font, scale, thickness)
    if tw <= max_w:
        cv2.putText(canvas, clean, (x, y), font, scale, color, thickness, cv2.LINE_AA)
        return tw

    ellipsis_w = cv2.getTextSize("...", font, scale, thickness)[0][0]
    avail_w = max_w - ellipsis_w
    if avail_w <= 8:
        return 0

    low, high = 1, len(clean)
    best_len = 1
    while low <= high:
        mid = (low + high) // 2
        sub_w = cv2.getTextSize(clean[:mid], font, scale, thickness)[0][0]
        if sub_w <= avail_w:
            best_len = mid
            low = mid + 1
        else:
            high = mid - 1

    truncated = clean[:best_len] + "..."
    cv2.putText(canvas, truncated, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return cv2.getTextSize(truncated, font, scale, thickness)[0][0]


def _blend_rect(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bgr_color: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a solid rectangle directly into a clipped ROI slice."""
    h, w = canvas.shape[:2]
    cx1 = max(0, min(w, int(x1)))
    cy1 = max(0, min(h, int(y1)))
    cx2 = max(0, min(w, int(x2)))
    cy2 = max(0, min(h, int(y2)))
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = canvas[cy1:cy2, cx1:cx2]
    fill = np.empty_like(roi)
    fill[:] = bgr_color
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0, roi)


def blend_rounded_rect(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bgr_color: Tuple[int, int, int],
    alpha: float = 0.84,
    radius: int = 10,
    border_color: Optional[Tuple[int, int, int]] = None,
    border_thickness: int = 1,
) -> None:
    """
    Fast ROI-clipped rounded rectangle with translucent fill and optional crisp border.
    """
    h, w = canvas.shape[:2]
    cx1 = max(0, min(w, int(x1)))
    cy1 = max(0, min(h, int(y1)))
    cx2 = max(0, min(w, int(x2)))
    cy2 = max(0, min(h, int(y2)))
    rw = cx2 - cx1
    rh = cy2 - cy1
    if rw <= 2 or rh <= 2:
        return

    r = max(0, min(int(radius), rw // 2, rh // 2))
    if r <= 1:
        _blend_rect(canvas, cx1, cy1, cx2, cy2, bgr_color, alpha)
        if border_color is not None and border_thickness > 0:
            cv2.rectangle(canvas, (cx1, cy1), (cx2 - 1, cy2 - 1), border_color, border_thickness, cv2.LINE_AA)
        return

    roi = canvas[cy1:cy2, cx1:cx2]
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (rw - r - 1, rh - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (rw - 1, rh - r - 1), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1)
    cv2.circle(mask, (rw - r - 1, r), r, 255, -1)
    cv2.circle(mask, (r, rh - r - 1), r, 255, -1)
    cv2.circle(mask, (rw - r - 1, rh - r - 1), r, 255, -1)

    fill = np.empty_like(roi)
    fill[:] = bgr_color
    blended = cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0)
    roi[mask == 255] = blended[mask == 255]

    if border_color is not None and border_thickness > 0:
        bx1, by1, bx2, by2 = cx1, cy1, cx2 - 1, cy2 - 1
        cv2.line(canvas, (bx1 + r, by1), (bx2 - r, by1), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(canvas, (bx1 + r, by2), (bx2 - r, by2), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(canvas, (bx1, by1 + r), (bx1, by2 - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(canvas, (bx2, by1 + r), (bx2, by2 - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (bx1 + r, by1 + r), (r, r), 180, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (bx2 - r, by1 + r), (r, r), 270, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (bx1 + r, by2 - r), (r, r), 90, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (bx2 - r, by2 - r), (r, r), 0, 0, 90, border_color, border_thickness, cv2.LINE_AA)


def draw_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y_center: int,
    fg_color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int],
    border_color: Optional[Tuple[int, int, int]] = None,
    scale: float = 0.40,
    thickness: int = 1,
    pad_x: int = 9,
    pad_y: int = 5,
    align: str = "right",
    dot_color: Optional[Tuple[int, int, int]] = None,
    alpha: float = 0.90,
) -> Tuple[int, int, int, int]:
    """
    Render a rounded pill badge vertically centered at ``y_center`` and return
    its ``(x1, y1, x2, y2)`` bounding box.
    """
    clean = sanitize_ascii(text)
    (tw, th), _ = cv2.getTextSize(clean, FONT, scale, thickness)
    dot_extra = 12 if dot_color is not None else 0
    pill_w = tw + pad_x * 2 + dot_extra
    pill_h = th + pad_y * 2

    if align == "right":
        x2 = int(x)
        x1 = x2 - pill_w
    elif align == "center":
        x1 = int(x - pill_w // 2)
        x2 = x1 + pill_w
    else:
        x1 = int(x)
        x2 = x1 + pill_w

    y1 = int(y_center - pill_h // 2)
    y2 = y1 + pill_h

    blend_rounded_rect(
        canvas,
        x1,
        y1,
        x2,
        y2,
        bg_color,
        alpha=alpha,
        radius=pill_h // 2,
        border_color=border_color,
        border_thickness=1,
    )

    text_x = x1 + pad_x
    if dot_color is not None:
        cv2.circle(canvas, (x1 + pad_x + 3, y_center), 3, dot_color, -1, cv2.LINE_AA)
        text_x += dot_extra

    text_y = y_center + (th // 2)
    cv2.putText(canvas, clean, (text_x, text_y), FONT, scale, fg_color, thickness, cv2.LINE_AA)
    return x1, y1, x2, y2


def _alert_bg_for(alert: AlertState) -> Tuple[int, int, int]:
    if alert == AlertState.NORMAL:
        return EMERALD_BG
    if alert == AlertState.ATTENTION:
        return AMBER_BG
    if alert == AlertState.WARNING:
        return ORANGE_BG
    return RED_BG


def _draw_progress_bar(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ratio: float,
    fill_color: Tuple[int, int, int],
    track_color: Tuple[int, int, int] = BG_SLATE_800,
    marker_ratio: Optional[float] = None,
    marker_color: Tuple[int, int, int] = TEXT_WHITE,
) -> None:
    """Draw a rounded horizontal meter bar with an optional threshold tick mark."""
    w = max(1, x2 - x1)
    h = max(4, y2 - y1)
    r = max(2, h // 2)
    blend_rounded_rect(canvas, x1, y1, x2, y2, track_color, alpha=0.92, radius=r, border_color=BORDER_SLATE)

    clamped = max(0.0, min(1.0, float(ratio)))
    fill_w = int(round(w * clamped))
    if fill_w >= 4:
        blend_rounded_rect(canvas, x1, y1, x1 + fill_w, y2, fill_color, alpha=0.96, radius=min(r, fill_w // 2))
    elif fill_w > 0:
        cv2.rectangle(canvas, (x1, y1), (x1 + fill_w, y2), fill_color, -1)

    if marker_ratio is not None:
        mr = max(0.0, min(1.0, float(marker_ratio)))
        mx = x1 + int(round(w * mr))
        cv2.line(canvas, (mx, y1 - 2), (mx, y2 + 2), marker_color, 2, cv2.LINE_AA)


def _draw_top_bar(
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
    _blend_rect(canvas, 0, 0, width, bar_h, BG_SLATE_950, 0.86)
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
        status_bg = _alert_bg_for(effective_alert)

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
            canvas, rec_txt, cur_x, cy, RED, RED_BG, border_color=RED, scale=0.38, pad_x=8, pad_y=4, align="right", dot_color=RED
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
            canvas, aud_txt, cur_x, cy, aud_fg, aud_bg, border_color=aud_border, scale=0.38, pad_x=8, pad_y=4, align="right"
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
            canvas, mode_txt, cur_x, cy, mode_fg, mode_bg, border_color=mode_border, scale=0.38, pad_x=8, pad_y=4, align="right"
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


def _draw_alert_callout(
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
    bg = _alert_bg_for(effective_alert)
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


def _draw_right_metric_card(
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
    _draw_progress_bar(canvas, ix1, bar_y1, ix2, bar_y2, ear_ratio, ear_color, marker_ratio=thr_ratio)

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
    _draw_progress_bar(canvas, ix1, pbar_y1, ix2, pbar_y2, p_ratio, p_color)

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


def _draw_diagnostics_drawer(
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
        len(wrap_text_lines(f"Reason: {active_reason_text or assessment.primary_reason_text}", FONT, 0.36, inner_w_est, 1, max_lines=3))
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
        put_fitted_text(canvas, "EAR waveform (waiting...)", sx1 + 8, sy1 + spark_h // 2 + 4, FONT, 0.33, TEXT_DIM, inner_w - 12, 1)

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
                canvas, pill_txt, sx, stepper_y, z_fg, z_bg, border_color=z_bd, scale=0.35, pad_x=7, pad_y=4, align="left"
            )
            sx = nx2 + 6

    # Row 2: Directional Gaze Cue Pill + Wrapped Instruction (1-2 lines)
    cue_y = box_y + 52
    _, _, cx2, _ = draw_pill(
        canvas, cue_txt, x1 + 14, cue_y, TEXT_WHITE, accent_bg, border_color=accent, scale=0.38, thickness=1, pad_x=9, pad_y=5, align="left"
    )
    inst_y = cue_y + 4
    for line in inst_lines:
        put_fitted_text(canvas, line, cx2 + 12, inst_y, FONT, inst_scale, TEXT_WHITE, x2 - 14 - (cx2 + 12), 1)
        inst_y += 16

    # Row 3: Rounded Progress Bar
    bar_y1 = box_y + 72 + extra_inst_h
    bar_y2 = bar_y1 + 10
    _draw_progress_bar(canvas, x1 + 14, bar_y1, x2 - 14, bar_y2, progress_ratio, accent)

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

    blend_rounded_rect(canvas, x1, y1, x2, y2, bg_color, alpha=0.92, radius=12, border_color=accent_color, border_thickness=2)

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
    _blend_rect(canvas, 4, y1, width - 4, y2, BG_SLATE_950, 0.78)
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
    top_bar_bottom = _draw_top_bar(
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
        callout_bottom = _draw_alert_callout(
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
        _draw_right_metric_card(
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
        _draw_diagnostics_drawer(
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
