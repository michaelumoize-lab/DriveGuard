"""
DriveGuard - standby screen for the live camera launcher (display only).

Shown before monitoring starts and while it is paused: the live camera in the centre (to frame
the shot and set up a screen recorder), a large READY / PAUSED title and the keys. Nothing is
measured on this screen: frames are not sent to the engine, so no session time, alerts or
statistics accumulate until the driver presses SPACE.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from backend.app.camera.dashboard.drawing import (
    CanvasGeometry,
    draw_chip,
    draw_hotkey_footer,
    draw_logo,
    draw_rounded_rect,
)
from backend.app.camera.dashboard.status import format_mmss
from backend.app.camera.dashboard.theme import AMBER, BG, CYAN, DIM, LINE, MUTED, RED, TEXT
from backend.app.camera.dashboard.video_tile import place_frame
from backend.app.camera.hud_text import draw_text, text_width

# Design-grid (1600x900) layout.
S_VIDEO = (300, 96, 1300, 658)
STANDBY_HOTKEYS = (
    ("SPACE", "start / pause", True),
    ("A", "audio", True),
    ("T", "test sounds", True),
    ("Q", "quit", True),
)


def _standby_text(paused: bool, clock_s: float) -> Tuple[str, str, str]:
    """(title, action, note) for the standby screen."""
    if paused:
        return (
            f"PAUSED  {format_mmss(clock_s)}",
            "to resume monitoring",
            "Monitoring is paused: no alerts, and the session clock is stopped.",
        )
    return (
        "READY",
        "to start monitoring",
        "Set up your screen recorder now. Nothing is measured until you start.",
    )


def render_camera_lost_frame(last_frame: np.ndarray, lost_sec: float, warn: bool = True) -> np.ndarray:
    """
    The last window image, darkened, with a CAMERA LOST panel, so a frozen picture is never
    mistaken for live monitoring. ``warn`` False = monitoring was not running (standby).
    """
    canvas = (last_frame.astype(np.float32) * 0.25).astype(np.uint8)
    height, width = canvas.shape[:2]
    scale = min(width / 1600.0, height / 900.0)

    def size(px: float) -> int:
        return max(10, int(round(px * scale)))

    cx, cy = width // 2, height // 2
    half_w, half_h = min(width // 2 - 4, size(560)), min(height // 2 - 4, size(150))
    cv2.rectangle(canvas, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), BG, -1)
    cv2.rectangle(canvas, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), RED, max(2, size(4)))
    title = "CAMERA LOST"
    note = "Monitoring has stopped. Drowsiness cannot be detected." if warn else "Waiting for the camera to come back."
    draw_text(canvas, title, cx, cy - size(30), size(64), RED, "display", "center")
    draw_text(canvas, note, cx, cy + size(30), size(26), TEXT, "semibold", "center")
    draw_text(
        canvas,
        f"No picture for {int(lost_sec)} s. Check the camera or phone connection.",
        cx,
        cy + size(80),
        size(22),
        MUTED,
        "regular",
        "center",
    )
    return canvas


def _standby_chips(service: Any) -> Tuple[Tuple[str, Tuple[int, int, int], bool], ...]:
    dispatcher = getattr(service, "alert_dispatcher", None)
    chips = []
    if dispatcher is None or not getattr(service, "audio_available", False):
        chips.append(("AUDIO N/A", AMBER, False))
    elif dispatcher.is_audio_enabled:
        chips.append(("AUDIO ON", MUTED, False))
    else:
        chips.append(("MUTED", AMBER, False))
    profile = getattr(service, "calibrated_profile_id", None)
    chips.append((str(profile), TEXT, False) if profile else ("NOT CALIBRATED", AMBER, False))
    return tuple(chips)


def _build_base(g: CanvasGeometry, paused: bool, clock_s: float, chips) -> np.ndarray:
    canvas = np.empty((g.height, g.width, 3), dtype=np.uint8)
    canvas[:] = BG
    accent = AMBER if paused else CYAN
    draw_logo(canvas, g, 40, 58, 30)

    # Chips, right-aligned in the header.
    size = g.font(13)
    x = g.x(1560)
    for text, color, filled in reversed(chips):
        x -= text_width(text, "semibold", size) + g.n(22)
        draw_chip(canvas, g, x, g.y(30), text, color, filled)
        x -= g.n(8)

    # Video frame border (the video itself is drawn every frame).
    x1, y1, x2, y2 = g.r(S_VIDEO)
    pad = g.n(3)
    draw_rounded_rect(canvas, x1 - pad, y1 - pad, x2 + pad, y2 + pad, g.n(10), border=accent, thickness=max(1, g.n(2)))

    title, action, note = _standby_text(paused, clock_s)
    cx = g.x(800)
    draw_text(canvas, title, cx, g.y(728), g.font(52), accent, "display", "center")

    # "Press [SPACE] to start monitoring" with the key as a filled chip.
    size = g.font(20)
    press_w = text_width("Press", "semibold", size)
    key_w = text_width("SPACE", "semibold", size) + g.n(24)
    action_w = text_width(action, "semibold", size)
    gap = g.n(12)
    x = cx - (press_w + gap + key_w + gap + action_w) // 2
    base = g.y(778)
    x += draw_text(canvas, "Press", x, base, size, TEXT, "semibold") + gap
    draw_rounded_rect(canvas, x, base - g.n(22), x + key_w, base + g.n(8), g.n(6), fill=accent)
    draw_text(canvas, "SPACE", x + key_w // 2, base, size, BG, "semibold", "center")
    x += key_w + gap
    draw_text(canvas, action, x, base, size, TEXT, "semibold")

    draw_text(canvas, note, cx, g.y(814), g.font(14), MUTED, "regular", "center")
    cv2.line(canvas, (g.x(40), g.y(846)), (g.x(1560), g.y(846)), LINE, 1, cv2.LINE_AA)
    draw_hotkey_footer(canvas, g, STANDBY_HOTKEYS, 800, 878)
    cv2.rectangle(canvas, (0, 0), (g.width - 1, g.height - 1), accent, max(2, g.n(3)))
    return canvas


def render_standby_frame(
    frame: np.ndarray,
    service: Any,
    paused: bool = False,
    clock_s: float = 0.0,
    canvas_size: Optional[Tuple[int, int]] = None,
    cache: Optional[Dict[Any, np.ndarray]] = None,
) -> np.ndarray:
    """
    Draw the standby screen around the live camera frame.

    ``paused`` False = before the first start (READY), True = paused mid-session (PAUSED with the
    session time so far). ``cache`` (any dict kept by the caller) reuses the static parts.
    """
    if canvas_size is None:
        canvas_size = (frame.shape[1], frame.shape[0]) if frame is not None else None
    g = CanvasGeometry.for_size(canvas_size)
    chips = _standby_chips(service)
    key = (g, bool(paused), format_mmss(clock_s) if paused else "", chips)
    base = cache.get(key) if cache is not None else None
    if base is None:
        base = _build_base(g, paused, clock_s, chips)
        if cache is not None:
            cache.clear()
            cache[key] = base
    canvas = base.copy()
    x1, y1, x2, y2 = g.r(S_VIDEO)
    if frame is not None and frame.size:
        tile = canvas[y1:y2, x1:x2]
        place_frame(tile, frame, cover=False)
    else:
        draw_text(canvas, "Waiting for camera...", (x1 + x2) // 2, (y1 + y2) // 2, g.font(18), DIM, "regular", "center")
    return canvas


__all__ = ["render_standby_frame", "render_camera_lost_frame", "STANDBY_HOTKEYS"]
