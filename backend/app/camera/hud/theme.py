"""
DriveGuard - Overlay HUD colours (true OpenCV BGR) and font.
"""

from __future__ import annotations

from typing import Tuple

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def rgb(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """Convert standard RGB (0-255) into an OpenCV BGR tuple."""
    return (int(b), int(g), int(r))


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
