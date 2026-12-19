"""
DriveGuard - TrueType text for the OpenCV desktop windows.

OpenCV's built-in Hershey fonts are thin vector strokes without proper glyph shapes or kerning,
which is what made the desktop HUD look dated and hard to read. This module draws text with real
TrueType fonts through Pillow (FreeType), straight into BGR numpy images:

  * Fonts: Segoe UI (labels / body) and Bahnschrift (numbers / titles) on Windows, DejaVu on
    Linux, and Pillow's bundled font everywhere else, so text always renders.
  * Each rendered string is cached as an alpha mask (text, font, size), so labels that repeat on
    every redraw cost a numpy blend instead of a FreeType render.

Display only: nothing here touches pipeline state.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# role -> (candidate font files, variable-font instance name or None)
_FONT_ROLES = {
    "regular": (("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"), None),
    "semibold": (("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"), None),
    "bold": (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"), None),
    # Bahnschrift: a DIN-style variable font, close to the techy numerals in instrument clusters.
    "display": (("bahnschrift.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"), b"Bold"),
    "display_semi": (("bahnschrift.ttf", "DejaVuSans.ttf", "Arial.ttf"), b"SemiBold"),
    "display_cond": (("bahnschrift.ttf", "DejaVuSansCondensed-Bold.ttf", "Arial.ttf"), b"Bold Condensed"),
    "mono": (("consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"), None),
}


def _font_dirs() -> Tuple[Path, ...]:
    dirs = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        dirs.append(Path(windir) / "Fonts")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    dirs += [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/TTF"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
    ]
    return tuple(d for d in dirs if d.is_dir())


@lru_cache(maxsize=None)
def _font_path(role: str) -> Optional[str]:
    candidates, _ = _FONT_ROLES.get(role, _FONT_ROLES["regular"])
    for directory in _font_dirs():
        for name in candidates:
            path = directory / name
            if path.is_file():
                return str(path)
    return None


@lru_cache(maxsize=256)
def get_font(role: str, size: int) -> ImageFont.FreeTypeFont:
    """TrueType font for a role at a pixel size (cached)."""
    size = max(6, int(size))
    path = _font_path(role)
    if path is None:
        return ImageFont.load_default(size=size)
    font = ImageFont.truetype(path, size)
    _, instance = _FONT_ROLES.get(role, _FONT_ROLES["regular"])
    if instance is not None:
        try:
            font.set_variation_by_name(instance)
        except (OSError, ValueError, KeyError):
            pass  # not a variable font (fallback file): use it as is
    return font


def has_system_fonts() -> bool:
    """True when real TrueType files were found (False means Pillow's bundled fallback is used)."""
    return _font_path("regular") is not None


def text_width(text: str, role: str, size: int) -> int:
    return int(round(get_font(role, size).getlength(text)))


def fit_text(text: str, role: str, size: int, max_w: int) -> str:
    """Shorten with an ellipsis so the text fits in max_w pixels."""
    if max_w <= 0 or text_width(text, role, size) <= max_w:
        return text
    ellipsis = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if text_width(text[:mid].rstrip() + ellipsis, role, size) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ellipsis if lo > 0 else ""


@lru_cache(maxsize=4096)
def _glyph_mask(text: str, role: str, size: int) -> Tuple[np.ndarray, int, int]:
    """Alpha mask (float32, 0-1) of the text and its offset from the left-baseline origin."""
    font = get_font(role, size)
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    width, height = max(1, right - left), max(1, bottom - top)
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=255, anchor="ls")
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask.setflags(write=False)
    return mask, left, top


def draw_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    size: int,
    color: Tuple[int, int, int],
    role: str = "regular",
    align: str = "left",
    max_w: Optional[int] = None,
) -> int:
    """
    Draw anti-aliased TrueType text into a BGR image.

    ``(x, y)`` is the baseline point; ``align`` is left / center / right about x. Returns the drawn
    width in pixels.
    """
    if not text:
        return 0
    if max_w is not None:
        text = fit_text(text, role, size, max_w)
        if not text:
            return 0
    mask, off_x, off_y = _glyph_mask(text, role, int(size))
    width = text_width(text, role, size)
    if align == "right":
        x -= width
    elif align == "center":
        x -= width // 2
    x0, y0 = int(x + off_x), int(y + off_y)
    h, w = mask.shape
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
    if cx1 <= cx0 or cy1 <= cy0:
        return width
    alpha = mask[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0, None]
    roi = canvas[cy0:cy1, cx0:cx1]
    blended = roi * (1.0 - alpha) + np.asarray(color, dtype=np.float32) * alpha
    roi[:] = blended.astype(np.uint8)
    return width


def cap_height(role: str, size: int) -> int:
    """Height of capital letters above the baseline (for vertical centering)."""
    left, top, right, bottom = get_font(role, size).getbbox("H", anchor="ls")
    return -top
