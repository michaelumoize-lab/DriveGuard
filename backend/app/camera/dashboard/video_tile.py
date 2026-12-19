"""
DriveGuard - Camera tile with its cached overlays, and the hotkey help panel. Drawn every frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from backend.app.camera.dashboard.drawing import CanvasGeometry, draw_chip, draw_rounded_rect
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.theme import (
    AMBER,
    BG,
    CYAN,
    DIM,
    GREEN,
    LINE,
    MUTED,
    PANEL,
    PANEL_2,
    RED,
    TEXT,
    TONE_COLORS,
    ZONE_ORDER,
    rgb,
)
from backend.app.camera.hud.drawing import sanitize_ascii, truncate_middle
from backend.app.camera.hud_text import cap_height, draw_text, text_width

_CALIBRATION_CUES = {
    1: "LOOK STRAIGHT AHEAD",
    2: "LOOK AT LEFT MIRROR",
    3: "LOOK AT RIGHT MIRROR",
    4: "LOOK AT DASHBOARD",
}


@dataclass
class Overlay:
    image: np.ndarray
    alpha: np.ndarray  # HxWx1 float32; edit before the first composite (blend terms are cached then)
    _inv: Optional[np.ndarray] = None
    _pre: Optional[np.ndarray] = None

    def blend_terms(self) -> Tuple[np.ndarray, np.ndarray]:
        """(1 - alpha) and image * alpha as float32 HxWx3, computed once per overlay."""
        if self._inv is None:
            alpha3 = np.repeat(self.alpha, 3, axis=2)
            self._inv = 1.0 - alpha3
            self._pre = self.image.astype(np.float32) * alpha3
        return self._inv, self._pre


_OVERLAY_KEY = (1, 2, 3)  # sentinel background, never used as a drawing color

# Camera tile top band: darker than other overlays and lighter secondary text, so it reads over
# bright video. Secondary text colour sits between MUTED and TEXT.
TOP_BAND_ALPHA = 0.88
BAND_TEXT = rgb(188, 195, 210)


def source_label(source_id: object) -> str:
    """Short camera label: 'camera 0', or 'phone 127.0.0.1:8080' for a stream URL (no scheme/path)."""
    text = str(source_id or "").strip()
    prefix, _, rest = text.partition(":") if not text.lower().startswith(("http", "rtsp")) else ("", "", text)
    url = rest if "://" in rest else text
    if "://" in url:
        host = url.split("://", 1)[1].split("/", 1)[0].split("@")[-1]
        name = prefix if prefix and "/" not in prefix else "stream"
        return f"{name} {host}"
    return f"camera {truncate_middle(text, 24)}"


def make_overlay(height: int, width: int, draw: Callable[[np.ndarray], None], base_alpha: float = 0.62) -> Overlay:
    """Draw on a sentinel background; drawn pixels become opaque, the rest a translucent dark panel."""
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = _OVERLAY_KEY
    draw(image)
    untouched = (image == np.asarray(_OVERLAY_KEY, dtype=np.uint8)).all(axis=2, keepdims=True)
    image[untouched[..., 0]] = BG
    alpha = np.where(untouched, base_alpha, 1.0).astype(np.float32)
    return Overlay(image, alpha)


def composite_overlay(dst: np.ndarray, x: int, y: int, overlay: Overlay) -> None:
    height, width = overlay.image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + width), min(dst.shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        return
    inv, pre = overlay.blend_terms()
    roi = dst[y0:y1, x0:x1]
    # OpenCV arithmetic: about 5x faster than the equivalent numpy broadcast.
    blended = cv2.multiply(roi, inv[y0 - y : y1 - y, x0 - x : x1 - x], dtype=cv2.CV_32F)
    cv2.add(blended, pre[y0 - y : y1 - y, x0 - x : x1 - x], dst=blended)
    roi[:] = blended.astype(np.uint8)


def cached_overlay(state: "DashboardState", key: tuple, build: Callable[[], Overlay]) -> Overlay:
    overlay = state._overlay_cache.get(key)
    if overlay is None:
        if len(state._overlay_cache) > 96:
            state._overlay_cache.clear()
        overlay = build()
        state._overlay_cache[key] = overlay
    return overlay


def _clean_instruction(instruction: str) -> str:
    text = sanitize_ascii(str(instruction))
    return text.split("]: ", 1)[1].strip() if "]: " in text else text


def place_frame(tile: np.ndarray, frame: np.ndarray, cover: bool) -> Tuple[int, int, int, int]:
    """
    Scale the frame into the tile: ``cover`` fills it (cropping the edges), otherwise it fits
    inside it (bars around). Returns (offset x, offset y, scaled width, scaled height) of the whole
    scaled frame relative to the tile; offsets are negative when cropped.
    """
    tile_h, tile_w = tile.shape[:2]
    fh, fw = frame.shape[:2]
    pick = max if cover else min
    scale = pick(tile_w / max(1, fw), tile_h / max(1, fh))
    new_w, new_h = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    scaled = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    ox, oy = (tile_w - new_w) // 2, (tile_h - new_h) // 2
    if ox > 0 or oy > 0:
        tile[:] = BG
    sx, sy = max(0, -ox), max(0, -oy)
    dx, dy = max(0, ox), max(0, oy)
    w, h = min(new_w - sx, tile_w - dx), min(new_h - sy, tile_h - dy)
    tile[dy : dy + h, dx : dx + w] = scaled[sy : sy + h, sx : sx + w]
    return ox, oy, new_w, new_h


def draw_video_tile(
    canvas,
    g: CanvasGeometry,
    rect,
    video_layer,
    frame_res,
    service,
    source,
    options,
    state,
    card,
    guide,
    cover: bool = False,
    zone_band: bool = True,
) -> None:
    """
    Redrawn every frame. Overwrites the whole tile area, so it can draw into a reused canvas.

    ``zone_band`` draws the six-zone strip along the bottom (detailed view); without it the active
    zone is shown in the top band and messages sit under the top band (driver view, whose bottom
    edge is taken by the gauges).
    """
    x1, y1, x2, y2 = g.r(rect)
    tile_w, tile_h = x2 - x1, y2 - y1
    tile = canvas[y1:y2, x1:x2]
    ox, oy, scaled_w, scaled_h = place_frame(tile, video_layer, cover)
    band_h = g.n(36)
    tone_color = TONE_COLORS.get(card.tone, MUTED)
    features = frame_res.features
    active_zone = features.head_pose.zone.value if features is not None and features.has_face else "UNKNOWN"

    # Top band: live source, tracking dots, camera rate (and the active zone when there is no zone band)
    mount = str(getattr(service, "camera_mount", "") or "").lower()
    mount_label = {"webcam": "webcam mount", "angled": "angled mount"}.get(mount, mount)
    left = f"{source_label(source.source_id)}  ·  {mount_label}"
    confidence = frame_res.assessment.confidence
    tracking = (
        ("face", bool(features is not None and features.has_face)),
        ("eyes", bool(confidence.ocular_viable)),
        ("head", bool(confidence.head_pose_viable)),
        ("mouth", bool(confidence.yawn_viable)),
    )
    right = f"{source.ingestion_fps:.0f} FPS"
    if not zone_band:
        right = f"zone {active_zone.replace('_', ' ').lower()}   ·   {right}"

    def build_top() -> Overlay:
        def draw(img):
            cy = band_h // 2
            size = g.font(13)
            base = cy + cap_height("semibold", size) // 2
            cv2.circle(img, (g.n(16), cy), g.n(5), RED, -1, cv2.LINE_AA)
            x = g.n(28) + draw_text(img, "LIVE", g.n(28), base, size, TEXT, "semibold") + g.n(16)
            for label, ok in tracking:
                cv2.circle(img, (x + g.n(4), cy), g.n(4), GREEN if ok else AMBER, -1, cv2.LINE_AA)
                x += g.n(12) + draw_text(img, label, x + g.n(12), base, size, TEXT) + g.n(12)
            right_w = text_width(right, "semibold", size)
            draw_text(img, left, x + g.n(10), base, size, BAND_TEXT, max_w=tile_w - x - right_w - g.n(40))
            draw_text(img, right, tile_w - g.n(14), base, size, TEXT, "semibold", "right")

        # Near-opaque: small text must stay readable over a bright scene (white wall, window).
        return make_overlay(band_h, tile_w, draw, base_alpha=TOP_BAND_ALPHA)

    composite_overlay(tile, 0, 0, cached_overlay(state, ("top", g, tile_w, left, right, tracking), build_top))

    # Face brackets with the state tag, from the engine's face box
    if guide is not None and getattr(guide, "has_face", False) and features is not None and features.has_face:
        bx1, by1, bx2, by2 = guide.face_bbox_norm
        fx1, fy1 = ox + int(bx1 * scaled_w), oy + int(by1 * scaled_h)
        fx2, fy2 = ox + int(bx2 * scaled_w), oy + int(by2 * scaled_h)
        if fx2 - fx1 > 8 and fy2 - fy1 > 8:
            arm = int(0.22 * min(fx2 - fx1, fy2 - fy1))
            thick = max(2, g.n(3))
            for (cx, cy), (dx, dy) in (
                ((fx1, fy1), (1, 1)),
                ((fx2, fy1), (-1, 1)),
                ((fx1, fy2), (1, -1)),
                ((fx2, fy2), (-1, -1)),
            ):
                cv2.line(tile, (cx, cy), (cx + dx * arm, cy), tone_color, thick, cv2.LINE_AA)
                cv2.line(tile, (cx, cy), (cx, cy + dy * arm), tone_color, thick, cv2.LINE_AA)
            tag_text = card.title.split()[0] if card.title else ""
            if tag_text:

                def build_tag() -> Overlay:
                    size = g.font(12)
                    width = text_width(tag_text, "semibold", size) + g.n(16)
                    height = g.n(22)

                    def draw(img):
                        draw_rounded_rect(img, 0, 0, width, height, g.n(5), fill=tone_color)
                        draw_text(
                            img, tag_text, g.n(8), (height + cap_height("semibold", size)) // 2, size, BG, "semibold"
                        )

                    return make_overlay(height, width, draw, base_alpha=0.0)

                tag = cached_overlay(state, ("tag", g, tag_text, tone_color), build_tag)
                composite_overlay(tile, fx1, fy1 - tag.image.shape[0] - g.n(6), tag)

    # Bottom band: the six engine zones, active one highlighted
    if zone_band:

        def build_zones() -> Overlay:
            def draw(img):
                x = g.n(10)
                for zone in ZONE_ORDER:
                    is_active = zone == active_zone
                    color = (GREEN if zone == "CENTER" else CYAN) if is_active else DIM
                    x = draw_chip(
                        img, g, x, (band_h - g.n(24)) // 2, zone.replace("_", " "), color, filled=is_active
                    ) + g.n(6)

            return make_overlay(band_h, tile_w, draw)

        composite_overlay(
            tile, 0, tile_h - band_h, cached_overlay(state, ("zones", g, tile_w, active_zone), build_zones)
        )

    # Calibration step > status message > positioning guide hint
    calibration = frame_res.calibration_progress
    above_y = tile_h - (band_h if zone_band else g.n(14))
    if calibration is not None:
        step, total, ratio, instruction, aligned, feedback = calibration
        cue = _CALIBRATION_CUES.get(int(step), f"STEP {step}")
        text = _clean_instruction(instruction)
        feedback_text = sanitize_ascii(str(feedback or ""))
        accent = GREEN if aligned else AMBER
        height = g.n(72)

        def build_cal() -> Overlay:
            def draw(img):
                x = draw_chip(img, g, g.n(12), g.n(8), f"STEP {step} / {total}", CYAN, filled=True) + g.n(10)
                x = draw_chip(img, g, x, g.n(8), cue, accent) + g.n(12)
                size = g.font(14)
                draw_text(
                    img,
                    text,
                    x,
                    g.n(8) + (g.n(24) + cap_height("regular", size)) // 2,
                    size,
                    TEXT,
                    max_w=tile_w - x - g.n(12),
                )
                draw_text(img, feedback_text, g.n(12), g.n(54), g.font(13), accent, "semibold", max_w=tile_w - g.n(24))

            return make_overlay(height, tile_w, draw, base_alpha=0.72)

        composite_overlay(
            tile,
            0,
            above_y - height,
            cached_overlay(state, ("cal", g, tile_w, step, total, text, feedback_text, accent), build_cal),
        )
        bar_y = y1 + above_y - g.n(9)
        draw_rounded_rect(canvas, x1 + g.n(12), bar_y, x2 - g.n(12), bar_y + g.n(5), g.n(2), fill=LINE)
        fill_x = x1 + g.n(12) + int((tile_w - g.n(24)) * max(0.0, min(1.0, float(ratio))))
        if fill_x > x1 + g.n(14):
            draw_rounded_rect(canvas, x1 + g.n(12), bar_y, fill_x, bar_y + g.n(5), g.n(2), fill=accent)
    else:
        message, accent = None, CYAN
        if options.calibration_banner:
            message = sanitize_ascii(options.calibration_banner)
            accent = RED if "FAILED" in message.upper() else GREEN
        elif options.audio_feedback_banner:
            message = sanitize_ascii(options.audio_feedback_banner)
            upper = message.upper()
            accent = (
                AMBER
                if any(w in upper for w in ("MUTED", "NO AUDIO", "OFF", "RECALIBRATE", "NEEDS CALIBRATION"))
                else GREEN
            )
        elif options.show_position_guide and guide is not None and getattr(guide, "primary_instruction", ""):
            message = sanitize_ascii(guide.primary_instruction)
            accent = GREEN if guide.is_optimal else AMBER
        if message:
            height = g.n(38)

            def build_msg() -> Overlay:
                def draw(img):
                    cv2.rectangle(img, (0, 0), (g.n(4), height), accent, -1)
                    size = g.font(14)
                    draw_text(
                        img,
                        message,
                        g.n(16),
                        (height + cap_height("semibold", size)) // 2,
                        size,
                        TEXT,
                        "semibold",
                        max_w=tile_w - g.n(28),
                    )

                return make_overlay(height, tile_w, draw, base_alpha=0.72)

            message_y = above_y - height if zone_band else band_h + g.n(8)
            composite_overlay(tile, 0, message_y, cached_overlay(state, ("msg", g, tile_w, message, accent), build_msg))

    # No face: say so in the middle of the tile, so missing data never looks like zeros
    if features is not None and not features.has_face and calibration is None:
        lost_s = float(frame_res.assessment.temporal_metrics.face_lost_duration_ms) / 1000.0
        title = f"NO FACE  {lost_s:.1f} s"
        status = getattr(features.face_status, "value", str(features.face_status))

        def build_noface() -> Overlay:
            width, height = g.n(380), g.n(96)

            def draw(img):
                draw_rounded_rect(img, 0, 0, width, height, g.n(12), fill=PANEL, border=AMBER)
                draw_text(img, title, width // 2, g.n(48), g.font(30), AMBER, "display", "center")
                draw_text(img, f"tracking: {status}", width // 2, g.n(76), g.font(13), MUTED, "regular", "center")

            return make_overlay(height, width, draw, base_alpha=0.0)

        card_overlay = cached_overlay(state, ("noface", g, title, status), build_noface)
        ch, cw = card_overlay.image.shape[:2]
        composite_overlay(tile, (tile_w - cw) // 2, (tile_h - ch) // 2 - g.n(10), card_overlay)


def draw_help(canvas, g: CanvasGeometry, state: "DashboardState", hotkeys) -> None:
    """[H] panel listing every key, drawn over the whole view."""

    def build() -> Overlay:
        rows = len(hotkeys)
        width, height = g.n(460), g.n(84 + rows * 30)

        def draw(img):
            draw_rounded_rect(img, 0, 0, width, height, g.n(14), fill=PANEL, border=CYAN, thickness=max(1, g.n(1.5)))
            draw_text(img, "KEYBOARD", g.n(24), g.n(40), g.font(14), CYAN, "semibold")
            draw_text(img, "press H to close", width - g.n(24), g.n(40), g.font(12), DIM, "regular", "right")
            # Key caps sized to the widest key (e.g. SPACE), labels aligned after them.
            key_size = g.font(13)
            cap_w = max(g.n(34), max(text_width(key, "semibold", key_size) for key, _, _ in hotkeys) + g.n(16))
            label_x = g.n(24) + cap_w + g.n(16)
            for index, (key, label, _primary) in enumerate(hotkeys):
                y = g.n(78 + index * 30)
                draw_rounded_rect(
                    img, g.n(24), y - g.n(19), g.n(24) + cap_w, y + g.n(7), g.n(6), fill=PANEL_2, border=LINE
                )
                draw_text(img, key, g.n(24) + cap_w // 2, y, key_size, CYAN, "semibold", "center")
                draw_text(img, label, label_x, y, g.font(14), TEXT)

        return make_overlay(height, width, draw, base_alpha=0.0)

    overlay = cached_overlay(state, ("help", g, tuple(hotkeys)), build)
    oh, ow = overlay.image.shape[:2]
    composite_overlay(canvas, (g.width - ow) // 2, (g.height - oh) // 2, overlay)
