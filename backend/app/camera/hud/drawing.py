"""
DriveGuard - Overlay HUD drawing helpers: ASCII-safe text, pills, translucent boxes and bars.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from backend.app.alerts import AlertState
from backend.app.camera.hud.theme import (
    AMBER_BG,
    BG_SLATE_800,
    BORDER_SLATE,
    EMERALD_BG,
    FONT,
    ORANGE_BG,
    RED_BG,
    TEXT_WHITE,
)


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


def blend_rect(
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
        blend_rect(canvas, cx1, cy1, cx2, cy2, bgr_color, alpha)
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


def alert_background(alert: AlertState) -> Tuple[int, int, int]:
    if alert == AlertState.NORMAL:
        return EMERALD_BG
    if alert == AlertState.ATTENTION:
        return AMBER_BG
    if alert == AlertState.WARNING:
        return ORANGE_BG
    return RED_BG


def draw_progress_bar(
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
