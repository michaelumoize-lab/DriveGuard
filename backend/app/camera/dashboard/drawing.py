"""
DriveGuard - Shared drawing helpers: grid scaling, cards, bars, chips, labels and glow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.status import StatusCard, format_mmss
from backend.app.camera.dashboard.theme import (
    AMBER,
    BG,
    CYAN,
    DESIGN_H,
    DESIGN_W,
    DIM,
    GREEN,
    LINE,
    MIN_SCALE,
    MUTED,
    PANEL,
    RED,
    TEXT,
    TONE_COLORS,
)
from backend.app.camera.hud.drawing import truncate_middle
from backend.app.camera.hud_text import cap_height, draw_text, text_width
from backend.app.features.calibration_fit import CalibrationFitStatus
from backend.app.intelligence.reason_codes import OperationalState


@dataclass(frozen=True)
class CanvasGeometry:
    """Maps the 1600x900 design grid onto the actual canvas (uniform scale, centered)."""

    width: int
    height: int
    scale: float
    ox: int
    oy: int

    @staticmethod
    def for_size(size: Optional[Tuple[int, int]]) -> "CanvasGeometry":
        width, height = size if size else (DESIGN_W, DESIGN_H)
        width, height = max(320, int(width)), max(180, int(height))
        scale = max(MIN_SCALE, min(width / DESIGN_W, height / DESIGN_H))
        ox = max(0, int((width - DESIGN_W * scale) / 2))
        oy = max(0, int((height - DESIGN_H * scale) / 2))
        return CanvasGeometry(width, height, round(scale, 4), ox, oy)

    def x(self, value: float) -> int:
        return self.ox + int(round(value * self.scale))

    def y(self, value: float) -> int:
        return self.oy + int(round(value * self.scale))

    def n(self, value: float) -> int:
        """A length (at least 1 px)."""
        return max(1, int(round(value * self.scale)))

    def font(self, value: float) -> int:
        # Small text gets a boost so captions stay legible when the window is scaled down.
        if value < 14:
            value += 1.5
        return max(11, int(round(value * self.scale)))

    def r(self, rect: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = rect
        return self.x(x1), self.y(y1), self.x(x2), self.y(y2)


def draw_rounded_rect(canvas, x1, y1, x2, y2, radius, fill=None, border=None, thickness=1) -> None:
    """Rounded rectangle from plain OpenCV shapes (fast; anti-aliased corners and border)."""
    x2 -= 1
    y2 -= 1
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    if fill is not None:
        if r <= 1:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
        else:
            cv2.rectangle(canvas, (x1 + r, y1), (x2 - r, y2), fill, -1)
            cv2.rectangle(canvas, (x1, y1 + r), (x2, y2 - r), fill, -1)
            for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
                cv2.circle(canvas, (cx, cy), r, fill, -1, cv2.LINE_AA)
    if border is not None:
        if r <= 1:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border, thickness, cv2.LINE_AA)
            return
        cv2.line(canvas, (x1 + r, y1), (x2 - r, y1), border, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1 + r, y2), (x2 - r, y2), border, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1 + r), (x1, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1 + r), (x2, y2 - r), border, thickness, cv2.LINE_AA)
        for (cx, cy), start in (
            ((x1 + r, y1 + r), 180),
            ((x2 - r, y1 + r), 270),
            ((x1 + r, y2 - r), 90),
            ((x2 - r, y2 - r), 0),
        ):
            cv2.ellipse(canvas, (cx, cy), (r, r), start, 0, 90, border, thickness, cv2.LINE_AA)


def add_glow(canvas, x1, y1, x2, y2, pad, draw: Callable[[np.ndarray, int, int], None], sigma, strength) -> None:
    """Draw shapes on a black layer, blur it and add it to the canvas (neon glow)."""
    height, width = canvas.shape[:2]
    gx1, gy1 = max(0, x1 - pad), max(0, y1 - pad)
    gx2, gy2 = min(width, x2 + pad), min(height, y2 + pad)
    if gx2 <= gx1 or gy2 <= gy1:
        return
    layer = np.zeros((gy2 - gy1, gx2 - gx1, 3), dtype=np.uint8)
    draw(layer, gx1, gy1)
    # Blur at quarter resolution: a glow has no fine detail, and this is ~10x cheaper.
    small = cv2.resize(layer, (max(1, layer.shape[1] // 4), max(1, layer.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(0.8, sigma / 4.0))
    layer = cv2.resize(small, (layer.shape[1], layer.shape[0]), interpolation=cv2.INTER_LINEAR)
    if strength != 1.0:
        layer = cv2.convertScaleAbs(layer, alpha=strength)
    roi = canvas[gy1:gy2, gx1:gx2]
    roi[:] = cv2.add(roi, layer)


def draw_glow_frame(canvas, g: CanvasGeometry, rect_px, color, radius, strength=0.85) -> None:
    x1, y1, x2, y2 = rect_px
    pad = g.n(22)
    add_glow(
        canvas,
        x1,
        y1,
        x2,
        y2,
        pad,
        lambda layer, ox, oy: draw_rounded_rect(
            layer, x1 - ox, y1 - oy, x2 - ox, y2 - oy, radius, border=color, thickness=g.n(5)
        ),
        sigma=g.n(8),
        strength=strength,
    )
    draw_rounded_rect(canvas, x1, y1, x2, y2, radius, border=color, thickness=max(1, g.n(1.5)))


def mix_colors(color_a, color_b, t: float) -> Tuple[int, int, int]:
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(color_a, color_b))


def draw_label(canvas, g: CanvasGeometry, text, x, y, size, color, role="regular", align="left", max_w=None) -> int:
    """Text at a design-grid baseline point."""
    return draw_text(
        canvas, text, g.x(x), g.y(y), g.font(size), color, role, align, None if max_w is None else g.n(max_w)
    )


def draw_label_px(
    canvas, g: CanvasGeometry, text, x_px, y_px, size, color, role="regular", align="left", max_w_px=None
) -> int:
    """Text at a pixel baseline point (design-grid font size)."""
    return draw_text(canvas, text, x_px, y_px, g.font(size), color, role, align, max_w_px)


def draw_bar(canvas, g: CanvasGeometry, x1, y1, x2, y2, ratio, color, track=LINE) -> None:
    px1, py1, px2, py2 = g.r((x1, y1, x2, y2))
    radius = (py2 - py1) // 2
    draw_rounded_rect(canvas, px1, py1, px2, py2, radius, fill=track)
    ratio = max(0.0, min(1.0, float(ratio)))
    if ratio > 0:
        fill_x2 = px1 + max(py2 - py1, int((px2 - px1) * ratio))
        draw_rounded_rect(canvas, px1, py1, fill_x2, py2, radius, fill=color)


def draw_centered_bar(canvas, g: CanvasGeometry, x1, y1, x2, y2, value_ratio, color) -> None:
    px1, py1, px2, py2 = g.r((x1, y1, x2, y2))
    radius = (py2 - py1) // 2
    draw_rounded_rect(canvas, px1, py1, px2, py2, radius, fill=LINE)
    mid = (px1 + px2) // 2
    span = int((px2 - px1) / 2 * max(-1.0, min(1.0, value_ratio)))
    if span:
        draw_rounded_rect(canvas, min(mid, mid + span), py1, max(mid, mid + span) + 1, py2, radius, fill=color)
    cv2.line(canvas, (mid, py1 - g.n(3)), (mid, py2 + g.n(3)), MUTED, 1, cv2.LINE_AA)


def draw_chip(canvas, g: CanvasGeometry, x_px, y_px, text, color, filled=False) -> int:
    """Pill with its top-left at a pixel point. Returns the right edge."""
    size = g.font(12)
    width = text_width(text, "semibold", size) + g.n(20)
    height = g.n(24)
    fill = mix_colors(PANEL, color, 0.16) if not filled else color
    draw_rounded_rect(canvas, x_px, y_px, x_px + width, y_px + height, height // 2, fill=fill, border=color)
    draw_text(
        canvas,
        text,
        x_px + g.n(10),
        y_px + (height + cap_height("semibold", size)) // 2,
        size,
        BG if filled else color,
        "semibold",
    )
    return x_px + width


def ratio_color(value: float, limit: float) -> Tuple[int, int, int]:
    if limit <= 0:
        return TEXT
    ratio = value / limit
    if ratio >= 1.0:
        return RED
    if ratio >= 0.6:
        return AMBER
    return TEXT


def fit_text_size(text: str, role: str, g: CanvasGeometry, sizes: Sequence[float], max_w_px: int) -> int:
    """Largest design font size from ``sizes`` whose text fits ``max_w_px`` (pixel size returned)."""
    for size in sizes:
        px = g.font(size)
        if text_width(text, role, px) <= max_w_px:
            return px
    return g.font(sizes[-1])


def wrap_text(text: str, role: str, size_px: int, max_w_px: int, max_rows: int) -> List[str]:
    """Greedy word wrap by pixel width; the last row keeps the remainder (cut later if too long)."""
    words, rows, current = text.split(), [], ""
    for i, word in enumerate(words):
        candidate = f"{current} {word}".strip()
        if current and text_width(candidate, role, size_px) > max_w_px:
            rows.append(current)
            if len(rows) == max_rows - 1:
                rows.append(" ".join(words[i:]))
                return rows
            current = word
        else:
            current = candidate
    if current:
        rows.append(current)
    return rows


def draw_card(canvas, g: CanvasGeometry, rect, label=None, label_color=MUTED) -> None:
    x1, y1, x2, y2 = g.r(rect)
    draw_rounded_rect(canvas, x1, y1, x2, y2, g.n(12), fill=PANEL, border=LINE)
    if label:
        draw_label(
            canvas, g, label, rect[0] + 16, rect[1] + 28, 13, label_color, "semibold", max_w=rect[2] - rect[0] - 32
        )


def draw_row(
    canvas, g: CanvasGeometry, rect, y, label, value, value_color=TEXT, value_role="semibold", size=15
) -> None:
    """Label left / value right inside a card, at a design-grid baseline."""
    draw_label(canvas, g, label, rect[0] + 16, y, size, MUTED)
    label_w = text_width(label, "regular", g.font(size))
    draw_label(
        canvas,
        g,
        value,
        rect[2] - 16,
        y,
        size,
        value_color,
        value_role,
        align="right",
        max_w=rect[2] - rect[0] - 40 - label_w / max(g.scale, 0.01),
    )


def draw_hotkey_footer(
    canvas, g: CanvasGeometry, hotkeys, x_design: float, y_design: float, align: str = "center"
) -> None:
    segments = []
    for key, label, primary in hotkeys:
        if primary:
            segments.append((key, CYAN, "semibold"))
            segments.append((f" {label}      ", DIM, "regular"))
    size = g.font(13)
    total = sum(text_width(text, role, size) for text, _, role in segments)
    x = g.x(x_design) - (total // 2 if align == "center" else total if align == "right" else 0)
    for text, color, role in segments:
        x += draw_text(canvas, text, x, g.y(y_design), size, color, role)


def build_status_chips(frame_res, service, options, limits) -> List[Tuple[str, Tuple[int, int, int], bool]]:
    """Header chips: (text, color, filled). Same facts as before, in one place."""
    op_state = getattr(frame_res.operational_state, "value", str(frame_res.operational_state))
    op_color = {
        OperationalState.MONITORING_ACTIVE.value: GREEN,
        OperationalState.CALIBRATING.value: CYAN,
        OperationalState.CALIBRATION_REQUIRED.value: CYAN,
        OperationalState.DEGRADED.value: AMBER,
        OperationalState.ERROR.value: RED,
    }.get(op_state, MUTED)
    chips = [(op_state.replace("_", " "), op_color, False)]
    if limits is not None:
        chips.append((limits.sensitivity, MUTED, False))
    profile_id = frame_res.calibrated_profile_id
    chips.append(
        (truncate_middle(str(profile_id), 18), TEXT, False) if profile_id else ("NOT CALIBRATED", AMBER, False)
    )
    fit_status = getattr(frame_res.telemetry, "calibration_fit_status", None)
    if fit_status == CalibrationFitStatus.MISMATCH.value:
        chips.append(("RECALIBRATE [C]", AMBER, False))
    elif fit_status == CalibrationFitStatus.UNVERIFIED.value:
        chips.append(("FIT NOT CHECKED", MUTED, False))
    dispatcher = getattr(service, "alert_dispatcher", None)
    audio_ok = bool(getattr(service, "audio_available", False)) if dispatcher is not None else False
    if not audio_ok:
        chips.append(("AUDIO N/A", RED, False))
    elif dispatcher.is_audio_enabled:
        chips.append(("AUDIO ON", MUTED, False))
    else:
        chips.append(("MUTED", AMBER, False))
    if options.show_position_guide:
        chips.append(("GUIDE", CYAN, False))
    recording = options.recording_info
    if recording is not None and recording[0]:
        chips.append((f"REC {format_mmss(recording[1])}", RED, True))
    return chips


def draw_chip_row(canvas, g: CanvasGeometry, chips, center_x_px: int, top_px: int, max_w_px: int) -> None:
    size = g.font(12.5)
    gap = g.n(8)
    widths = [text_width(text, "semibold", size) + g.n(22) for text, _, _ in chips]
    while chips and sum(widths) + gap * (len(widths) - 1) > max_w_px:
        chips, widths = chips[:-1], widths[:-1]  # never overflow: drop the least important chip
    total = sum(widths) + gap * (len(widths) - 1)
    x = center_x_px - total // 2
    height = g.n(28)
    for (text, color, filled), width in zip(chips, widths):
        fill = color if filled else mix_colors(PANEL, color, 0.12)
        draw_rounded_rect(canvas, x, top_px, x + width, top_px + height, height // 2, fill=fill, border=color)
        draw_text(
            canvas,
            text,
            x + g.n(11),
            top_px + (height + cap_height("semibold", size)) // 2,
            size,
            BG if filled else color,
            "semibold",
        )
        x += width + gap


def draw_logo(canvas, g: CanvasGeometry, x: float, y: float, size: float) -> None:
    drive_w = draw_label(canvas, g, "DRIVE", x, y, size, TEXT, "display")
    draw_text(canvas, "GUARD", g.x(x) + drive_w + g.n(1), g.y(y), g.font(size), CYAN, "display")


def draw_alert_edge(canvas, g: CanvasGeometry, card: StatusCard) -> None:
    """Thin alert-colored edge so the state is visible in peripheral vision."""
    cv2.rectangle(canvas, (0, 0), (g.width - 1, g.height - 1), TONE_COLORS.get(card.tone, MUTED), max(2, g.n(3)))


def draw_cached_patch(state: "DashboardState", canvas, key: tuple, rect_px, draw: Callable[[], None]) -> None:
    """Draw once, then reuse the pixels: for parts whose look only changes with ``key`` (glows)."""
    # Clamp to the canvas: a glow margin past the edge would give a negative slice start, an empty
    # cached patch, and a panel that vanishes after its first frame at smaller window sizes.
    height, width = canvas.shape[:2]
    x1, y1 = max(0, int(rect_px[0])), max(0, int(rect_px[1]))
    x2, y2 = min(width, int(rect_px[2])), min(height, int(rect_px[3]))
    if x2 <= x1 or y2 <= y1:
        draw()
        return
    patch = state._overlay_cache.get(key)
    if patch is None:
        draw()
        if len(state._overlay_cache) > 96:
            state._overlay_cache.clear()
        state._overlay_cache[key] = canvas[y1:y2, x1:x2].copy()
    else:
        canvas[y1:y2, x1:x2] = patch
