"""
DriveGuard - Driver view for the Local Python AI desktop monitor.

A large camera with only what a driver needs at a glance: the state, a plain-English cause, and the
four quantities that trigger alerts (PERCLOS, eyes closed, off-road, head down) as gauges filling
toward their limits. Everything else stays in the detailed view ([L] switches views).

Display only, like the ``dashboard`` view: the cause text is a fixed label per engine reason code, and
every number is read from the frame result or the running DecisionEngine's preset limits.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from backend.app.camera.dashboard.drawing import (
    CanvasGeometry,
    build_status_chips,
    draw_alert_edge,
    draw_cached_patch,
    draw_chip_row,
    draw_glow_frame,
    draw_hotkey_footer,
    draw_label,
    draw_logo,
    draw_rounded_rect,
    fit_text_size,
    mix_colors,
)
from backend.app.camera.dashboard.panels import timer_color, timer_values
from backend.app.camera.dashboard.render import panel_redraw_key, prepare_frame_state
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.status import (
    PresetLimits,
    StatusCard,
    format_mmss,
    read_preset_limits,
    status_card_for_frame,
)
from backend.app.camera.dashboard.theme import (
    AMBER,
    BG,
    GREEN,
    LINE,
    LIVE_HOTKEYS,
    MUTED,
    PANEL,
    RED,
    TEXT,
    TONE_COLORS,
)
from backend.app.camera.dashboard.video_tile import (
    composite_overlay,
    draw_help,
    draw_video_tile,
    make_overlay,
)
from backend.app.camera.hud_text import cap_height, draw_text, text_width
from backend.app.intelligence.reason_codes import OperationalState, ReasonCode

# Design-grid rectangles (1600x900)
D_PILL = (440, 12, 1160, 72)
D_VIDEO = (16, 84, 1584, 852)
D_GAUGE_Y1, D_GAUGE_Y2 = 700, 832  # gauges sit over the bottom of the camera
D_GAUGE_X1, D_GAUGE_W, D_GAUGE_GAP = 40, 368, 16
GAUGE_BODY_ALPHA = 0.78

# One fixed, plain label per engine reason code (the engine's full message stays in the footer).
DRIVER_CAUSE_LABELS = {
    ReasonCode.SUSTAINED_EYE_CLOSURE: "Eyes closed too long",
    ReasonCode.EXTENDED_CLOSURE: "Long eye closure",
    ReasonCode.NODDING_MICROSLEEP: "Head nodding",
    ReasonCode.SUSPECTED_HEAD_SLUMP: "Head dropping",
    ReasonCode.SEVERE_PERCLOS_CRISIS: "Eyes closing very often",
    ReasonCode.PERCLOS_ELEVATED: "Eyes closing often",
    ReasonCode.MILD_PERCLOS: "Eyes closing more often",
    ReasonCode.PROLONGED_BLINK: "Slow blinks",
    ReasonCode.FREQUENT_YAWNING: "Frequent yawning",
    ReasonCode.AUTHENTIC_YAWN: "Yawn detected",
    ReasonCode.PERSISTENT_DISTRACTION: "Eyes off the road",
    ReasonCode.FACE_LOST: "Face not visible",
    ReasonCode.SENSOR_DEGRADED: "Camera input unreliable",
}

# Which gauge lights up for which cause (index into: PERCLOS, eyes closed, off-road, head down).
_CAUSE_GAUGE = {
    ReasonCode.SEVERE_PERCLOS_CRISIS: 0,
    ReasonCode.PERCLOS_ELEVATED: 0,
    ReasonCode.MILD_PERCLOS: 0,
    ReasonCode.SUSTAINED_EYE_CLOSURE: 1,
    ReasonCode.EXTENDED_CLOSURE: 1,
    ReasonCode.PERSISTENT_DISTRACTION: 2,
    ReasonCode.SUSPECTED_HEAD_SLUMP: 3,
    ReasonCode.NODDING_MICROSLEEP: 3,
}


def _cause_code(frame_res: Any, service: Any) -> Optional[ReasonCode]:
    """The reason behind the shown state: the alert manager's latched reason, else this frame's first."""
    alert_manager = getattr(service, "alert_manager", None)
    active = getattr(alert_manager, "active_reason", None) if alert_manager is not None else None
    candidates = ([active] if active is not None else []) + list(frame_res.assessment.decision.reasons or [])
    for reason in candidates:
        code = getattr(reason, "code", None)
        if code is not None and code != ReasonCode.ALERT_NORMAL:
            return code
    return None


def driver_cause_text(card: StatusCard, operational_state: Any, cause_code: Optional[ReasonCode]) -> str:
    """Short plain-English cause for the status pill (pure; unit tested)."""
    op_value = getattr(operational_state, "value", operational_state)
    if card.title.startswith("CALIBRATING"):
        return card.lines[0] if card.lines else "Follow the steps on screen"
    if op_value == OperationalState.CALIBRATION_REQUIRED.value:
        return "Press C to calibrate"
    if op_value == OperationalState.ERROR.value:
        return card.lines[0] if card.lines else "Monitoring stopped"
    if card.tone in ("attention", "warning", "critical"):
        if cause_code in DRIVER_CAUSE_LABELS:
            return DRIVER_CAUSE_LABELS[cause_code]
        return card.lines[0] if card.lines else ""
    if card.title.startswith("NO FACE"):
        return "Face not visible"
    if cause_code == ReasonCode.OCULAR_UNAVAILABLE:
        # Face tracked but eyes unmeasurable: never shown as "No fatigue indicators" (C3).
        return "Eyes not measurable"
    if cause_code == ReasonCode.LOW_FRAME_RATE:
        return "Frame rate too low to measure blinks"
    if card.title == "DEGRADED":
        return "Camera input unreliable"
    if card.title == "INSUFFICIENT DATA":
        return "Not enough signal yet"
    return "No fatigue indicators"


def _gauge_rows(
    frame_res: Any, limits: Optional[PresetLimits]
) -> List[Tuple[str, str, str, float, Tuple[int, int, int]]]:
    """(label, value text, limit caption, fill ratio, color) for the four gauges."""
    metrics = frame_res.assessment.temporal_metrics
    rows = []
    if metrics.perclos_is_reliable:
        value = float(metrics.perclos_pct)
        warn = limits.perclos_warning_pct if limits is not None else 0.0
        if limits is not None and value >= limits.perclos_warning_pct:
            color = RED
        elif limits is not None and value >= limits.perclos_attention_pct:
            color = AMBER
        else:
            color = TEXT
        rows.append(
            (
                "PERCLOS  ·  60 s",
                f"{value:.1f}%",
                f"of {warn:.0f}%" if warn else "",
                value / warn if warn else 0.0,
                color,
            )
        )
    else:
        rows.append(("PERCLOS  ·  60 s", "--", f"warming up {metrics.perclos_coverage_pct:.0f}%", 0.0, MUTED))
    for label, value_ms, limit_ms, caption, forced in timer_values(frame_res, limits):
        ratio = 1.0 if forced else (value_ms / limit_ms if limit_ms else 0.0)
        rows.append((label, f"{value_ms / 1000.0:.1f} s", caption, ratio, timer_color(value_ms, limit_ms, forced)))
    return rows


def _build_gauges(
    g: CanvasGeometry,
    state: DashboardState,
    frame_res: Any,
    limits: Optional[PresetLimits],
    card: StatusCard,
    cause_code: Optional[ReasonCode],
) -> list:
    """Gauge overlays (rebuilt at the panel refresh rate, composited over the camera every frame)."""
    alerting = card.tone in ("attention", "warning", "critical")
    lit_index = _CAUSE_GAUGE.get(cause_code) if alerting else None
    tone = TONE_COLORS.get(card.tone, MUTED)
    width, height = g.n(D_GAUGE_W), g.n(D_GAUGE_Y2 - D_GAUGE_Y1)
    gauges = []
    for index, (label, value, caption, ratio, color) in enumerate(_gauge_rows(frame_res, limits)):
        lit = index == lit_index
        accent = tone if lit else (color if color not in (TEXT, MUTED) else None)
        value_color = accent or color
        key = ("gauge", g, index, label, value, caption, round(ratio, 2), value_color, lit)

        def build(
            label=label, value=value, caption=caption, ratio=ratio, lit=lit, accent=accent, value_color=value_color
        ):
            fill = mix_colors(BG, accent, 0.22) if lit else PANEL

            def draw(img):
                draw_rounded_rect(
                    img,
                    0,
                    0,
                    width,
                    height,
                    g.n(14),
                    fill=fill,
                    border=accent if lit else LINE,
                    thickness=g.n(2) if lit else 1,
                )
                draw_text(
                    img, label, g.n(20), g.n(34), g.font(14), accent if lit else MUTED, "semibold" if lit else "regular"
                )
                draw_text(img, value, g.n(20), g.n(86), g.font(40), value_color, "display")
                draw_text(
                    img, caption, width - g.n(20), g.n(86), g.font(14), accent if lit else MUTED, "regular", "right"
                )
                bx1, by1, bx2, by2 = g.n(20), g.n(102), width - g.n(20), g.n(110)
                draw_rounded_rect(img, bx1, by1, bx2, by2, (by2 - by1) // 2, fill=LINE)
                filled = max(0.0, min(1.0, ratio))
                if filled > 0:
                    bar_color = accent or GREEN
                    draw_rounded_rect(
                        img,
                        bx1,
                        by1,
                        bx1 + max(by2 - by1, int((bx2 - bx1) * filled)),
                        by2,
                        (by2 - by1) // 2,
                        fill=bar_color,
                    )

            overlay = make_overlay(height, width, draw, base_alpha=0.0)
            # The card body stays see-through so the camera shows behind the gauges.
            body = (overlay.image == np.asarray(fill, dtype=np.uint8)).all(axis=2)
            overlay.alpha[body] = GAUGE_BODY_ALPHA
            return overlay

        overlay = state._overlay_cache.get(key)
        if overlay is None:
            if len(state._overlay_cache) > 96:
                state._overlay_cache.clear()
            overlay = build()
            state._overlay_cache[key] = overlay
        x = g.x(D_GAUGE_X1 + index * (D_GAUGE_W + D_GAUGE_GAP))
        gauges.append((x, g.y(D_GAUGE_Y1), overlay))
    return gauges


def _draw_driver_panels(
    g: CanvasGeometry,
    frame_res: Any,
    service: Any,
    options: Any,
    state: DashboardState,
    card: StatusCard,
    limits: Optional[PresetLimits],
    cause: str,
) -> np.ndarray:
    hotkeys = getattr(options, "hotkeys", None) or LIVE_HOTKEYS
    base_key = (g, "driver", tuple(hotkeys))
    if state._base_canvas is None or state._base_key != base_key:
        base = np.empty((g.height, g.width, 3), dtype=np.uint8)
        base[:] = BG
        draw_logo(base, g, 28, 52, 28)
        draw_hotkey_footer(base, g, hotkeys, 1584, 884, align="right")
        state._base_canvas = base
        state._base_key = base_key
    canvas = state._base_canvas.copy()

    # Status pill: state title + plain cause, glowing in the state color (cached: changes with the card)
    color = TONE_COLORS.get(card.tone, MUTED)
    x1, y1, x2, y2 = g.r(D_PILL)
    pad = g.n(22)

    def draw_pill() -> None:
        radius = (y2 - y1) // 2
        draw_rounded_rect(canvas, x1, y1, x2, y2, radius, fill=mix_colors(BG, color, 0.16))
        draw_glow_frame(canvas, g, (x1, y1, x2, y2), color, radius, 0.8)
        cause_size = g.font(22)
        cause_w = min(text_width(cause, "semibold", cause_size), (x2 - x1) // 2)
        title_w = (x2 - x1) - cause_w - g.n(84)
        title_size = fit_text_size(card.title, "display", g, (36, 30, 24), title_w)
        baseline = y1 + (y2 - y1 + cap_height("display", title_size)) // 2
        draw_text(canvas, card.title, x1 + g.n(32), baseline, title_size, color, "display", max_w=title_w)
        draw_text(
            canvas,
            cause,
            x2 - g.n(32),
            y1 + (y2 - y1 + cap_height("semibold", cause_size)) // 2,
            cause_size,
            TEXT,
            "semibold",
            "right",
            max_w=cause_w,
        )

    draw_cached_patch(
        state, canvas, ("pill", g, card, cause), (x1 - pad, max(0, y1 - pad), x2 + pad, y2 + pad), draw_pill
    )

    # Right of the pill: clock and the status facts, kept short
    draw_label(canvas, g, format_mmss(state.session_clock_s()), 1584, 56, 32, TEXT, "display", align="right")
    chips = [
        chip
        for chip in build_status_chips(frame_res, service, options, limits)
        if chip[0] in ("MUTED", "AUDIO N/A", "NOT CALIBRATED", "RECALIBRATE [C]", "GUIDE") or chip[0].startswith("REC")
    ]
    if chips:
        clock_w = text_width(format_mmss(state.session_clock_s()), "display", g.font(32))
        right_edge = g.x(1584) - clock_w - g.n(24)
        left_edge = g.x(D_PILL[2] + 24)
        draw_chip_row(canvas, g, chips, (left_edge + right_edge) // 2, g.y(28), right_edge - left_edge)

    # Footer: severity / recovery and the engine's own message (the full technical reason)
    detail = "  ·  ".join(part for part in (card.tag, card.lines[0] if card.lines else "") if part)
    draw_label(canvas, g, detail, 28, 884, 14, MUTED, max_w=900)
    draw_alert_edge(canvas, g, card)
    return canvas


def render_driver_frame(
    video_layer: np.ndarray,
    frame_res: Any,
    service: Any,
    source: Any,
    options: Any,
    state: Optional[DashboardState] = None,
    guide: Any = None,
) -> np.ndarray:
    """
    Compose the driver view for one processed frame. Same arguments and reuse rule as
    ``dashboard.render.render_dashboard_frame``.
    """
    state, geo = prepare_frame_state(frame_res, options, state, "driver")
    limits = read_preset_limits(service)
    card = status_card_for_frame(frame_res, service, limits)
    cause_code = _cause_code(frame_res, service)
    cause = driver_cause_text(card, frame_res.operational_state, cause_code)
    redraw_key = panel_redraw_key(card, frame_res, options) + (cause,)
    if state.panels_need_redraw(redraw_key):
        state._panels_canvas = _draw_driver_panels(geo, frame_res, service, options, state, card, limits, cause)
        state._gauges = _build_gauges(geo, state, frame_res, limits, card, cause_code)
        state._panels_key = redraw_key
        state._panels_ts_ms = state.last_ts_ms or 0.0

    canvas = state._panels_canvas
    draw_video_tile(
        canvas,
        geo,
        D_VIDEO,
        video_layer,
        frame_res,
        service,
        source,
        options,
        state,
        card,
        guide,
        cover=True,
        zone_band=False,
    )
    # Gauges are hidden while calibrating (the calibration steps use the bottom of the camera).
    if frame_res.calibration_progress is None and frame_res.operational_state != OperationalState.CALIBRATING:
        for x, y, overlay in state._gauges:
            composite_overlay(canvas, x, y, overlay)
    if getattr(options, "show_help", False):
        canvas = canvas.copy()
        draw_help(canvas, geo, state, getattr(options, "hotkeys", None) or LIVE_HOTKEYS)
    return canvas
