"""
DriveGuard - Detailed view: the data panels around the camera.

Panels are redrawn at 5 Hz, and immediately when the alert or readiness state changes.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from backend.app.camera.dashboard.drawing import (
    CanvasGeometry,
    build_status_chips,
    draw_alert_edge,
    draw_bar,
    draw_cached_patch,
    draw_card,
    draw_centered_bar,
    draw_chip_row,
    draw_glow_frame,
    draw_hotkey_footer,
    draw_label,
    draw_logo,
    draw_rounded_rect,
    draw_row,
    fit_text_size,
    mix_colors,
    ratio_color,
    wrap_text,
)
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.status import (
    PresetLimits,
    StatusCard,
    active_off_road_limit_ms,
    format_mmss,
)
from backend.app.camera.dashboard.theme import (
    AMBER,
    BG,
    CYAN,
    DIM,
    EAR_PLOT_MAX,
    EAR_PLOT_MIN,
    EAR_TRACE_S,
    GREEN,
    HEAD_ANGLE_DISPLAY_RANGE_DEG,
    HEAD_SLUMP_DWELL_LIMIT_MS,
    LINE,
    LIVE_HOTKEYS,
    MUTED,
    ORANGE,
    PANEL,
    R_BLINKS,
    R_EAR,
    R_FRAMEINFO,
    R_PERCLOS,
    R_POSE,
    R_STATUS,
    R_SUMMARY,
    R_TIMELINE,
    R_TIMERS,
    R_VIDEO,
    RECENT_ALERTS_MAX,
    RECENT_X1,
    RED,
    SEVERITY_COLORS,
    SUMMARY_TILE_W,
    TEXT,
    TONE_COLORS,
)
from backend.app.camera.hud_text import draw_text, text_width


def timer_values(frame_res, limits) -> List[Tuple[str, float, float, str, bool]]:
    """(label, value ms, limit ms, limit caption, forced red) for eyes closed / off-road / head down."""
    metrics = frame_res.assessment.temporal_metrics
    rows = []
    closure_limit = limits.sustained_closure_ms if limits is not None else 0.0
    rows.append(
        (
            "Eyes closed",
            float(metrics.active_closure_duration_ms),
            closure_limit,
            f"of {closure_limit / 1000.0:.1f} s" if limits is not None else "",
            False,
        )
    )
    if limits is not None:
        in_mirror = bool(metrics.is_in_mirror_zone) and limits.mirror_suppression_enabled
        off_limit = active_off_road_limit_ms(limits, bool(metrics.is_in_mirror_zone))
        off_caption = f"of {off_limit / 1000.0:.1f} s" + (" mirror" if in_mirror else "")
    else:
        off_limit, off_caption = 0.0, ""
    rows.append(("Off-road", float(metrics.active_off_road_dwell_ms), off_limit, off_caption, False))
    nodding = bool(metrics.is_nodding_microsleep)
    rows.append(
        (
            "Head down",
            float(metrics.downward_dwell_ms),
            HEAD_SLUMP_DWELL_LIMIT_MS,
            "NODDING" if nodding else f"of {HEAD_SLUMP_DWELL_LIMIT_MS / 1000.0:.1f} s",
            nodding,
        )
    )
    return rows


def timer_color(value_ms: float, limit_ms: float, forced: bool) -> Tuple[int, int, int]:
    if forced:
        return RED
    return ratio_color(value_ms, limit_ms)


def _summary_rect(index: int) -> Tuple[int, int, int, int]:
    x1 = R_SUMMARY[0] + index * (SUMMARY_TILE_W + 10)
    return (x1, R_SUMMARY[1], x1 + SUMMARY_TILE_W, R_SUMMARY[3])


_SUMMARY_LABELS = ("Attention", "Warning", "Critical", "Degraded", "Off-road")


def _build_detailed_base(g: CanvasGeometry, hud_mode: str, hotkeys) -> np.ndarray:
    canvas = np.empty((g.height, g.width, 3), dtype=np.uint8)
    canvas[:] = BG
    draw_logo(canvas, g, 24, 46, 30)
    draw_label(canvas, g, "SESSION", 1584, 22, 11, DIM, "semibold", align="right")

    vx1, vy1, vx2, vy2 = g.r(R_VIDEO)
    pad = g.n(2)
    draw_rounded_rect(
        canvas,
        vx1 - pad,
        vy1 - pad,
        vx2 + pad,
        vy2 + pad,
        g.n(13),
        border=mix_colors(CYAN, BG, 0.25),
        thickness=max(1, g.n(1.5)),
    )

    draw_card(canvas, g, R_PERCLOS, "PERCLOS  ·  60 S")
    draw_card(canvas, g, R_FRAMEINFO)
    draw_card(canvas, g, R_EAR, "EAR  ·  LIVE 30 S", CYAN)
    draw_card(canvas, g, R_TIMERS, "ALERT TIMERS  ·  NOW")
    draw_card(canvas, g, R_POSE, "HEAD POSE  ·  VS NEUTRAL")
    draw_card(canvas, g, R_BLINKS)
    for index, label in enumerate(("Yaw", "Pitch", "Roll", "Mouth")):
        draw_label(canvas, g, label, R_POSE[0] + 16, R_POSE[1] + 62 + index * 26, 15, TEXT)

    draw_card(canvas, g, R_TIMELINE, None)
    draw_label(canvas, g, "SESSION TIMELINE", R_TIMELINE[0] + 16, R_TIMELINE[1] + 24, 12.5, MUTED, "semibold")

    if hud_mode == "diagnostics":
        draw_card(canvas, g, R_SUMMARY, "DIAGNOSTICS  ·  logged for analysis, not used by alert rules", CYAN)
    else:
        for index, label in enumerate(_SUMMARY_LABELS):
            draw_card(canvas, g, _summary_rect(index), label)
        draw_card(canvas, g, (RECENT_X1, R_SUMMARY[1], R_SUMMARY[2], R_SUMMARY[3]), "RECENT ALERTS")
    draw_hotkey_footer(canvas, g, hotkeys, 800, 891)
    return canvas


def _draw_header(canvas, g: CanvasGeometry, frame_res, service, options, limits, state: "DashboardState") -> None:
    draw_label(canvas, g, format_mmss(state.session_clock_s()), 1584, 56, 34, TEXT, "display", align="right")
    draw_chip_row(canvas, g, build_status_chips(frame_res, service, options, limits), g.x(800), g.y(20), g.n(820))


def _draw_status_card(canvas, g: CanvasGeometry, card: StatusCard, state: "DashboardState") -> None:
    color = TONE_COLORS.get(card.tone, MUTED)
    x1, y1, x2, y2 = g.r(R_STATUS)
    pad = g.n(22)

    def draw() -> None:
        radius = g.n(12)
        draw_rounded_rect(canvas, x1, y1, x2, y2, radius, fill=mix_colors(PANEL, color, 0.12))
        draw_glow_frame(canvas, g, (x1, y1, x2, y2), color, radius, 0.75)
        draw_label(canvas, g, "DRIVER STATUS", R_STATUS[0] + 16, R_STATUS[1] + 28, 13, MUTED, "semibold")
        width = (x2 - x1) - g.n(32)
        size = fit_text_size(card.title, "display", g, (44, 36, 30, 24), width)
        draw_text(canvas, card.title, x1 + g.n(16), g.y(R_STATUS[1] + 84), size, color, "display", max_w=width)
        if card.tag:
            draw_label(canvas, g, card.tag, R_STATUS[0] + 16, R_STATUS[1] + 110, 13, color, "semibold")
        rows: List[Tuple[str, float, Tuple[int, int, int], str]] = []
        max_rows = 2 if card.progress is not None else 3
        for index, line in enumerate(card.lines[:3]):
            if index == 0:
                for part in wrap_text(line, "semibold", g.font(15), width, max_rows=2):
                    rows.append((part, 15, TEXT, "semibold"))
            else:
                rows.append((line, 14, MUTED, "regular"))
        top = R_STATUS[1] + (138 if card.tag else 120)
        for index, (text, size_d, text_color, role) in enumerate(rows[:max_rows]):
            draw_label(
                canvas,
                g,
                text,
                R_STATUS[0] + 16,
                top + index * 22,
                size_d,
                text_color,
                role,
                max_w=R_STATUS[2] - R_STATUS[0] - 32,
            )
        if card.progress is not None:
            draw_bar(
                canvas, g, R_STATUS[0] + 16, R_STATUS[3] - 18, R_STATUS[2] - 16, R_STATUS[3] - 12, card.progress, color
            )

    draw_cached_patch(state, canvas, ("status", g, card), (x1 - pad, y1 - pad, x2 + pad, y2 + pad), draw)


def _draw_perclos_ring(canvas, g: CanvasGeometry, frame_res, limits) -> None:
    metrics = frame_res.assessment.temporal_metrics
    center = (g.x((R_PERCLOS[0] + R_PERCLOS[2]) / 2), g.y(R_PERCLOS[1] + 146))
    radius, thick = g.n(84), g.n(14)
    start, sweep = 135, 270
    cv2.ellipse(canvas, center, (radius, radius), 0, start, start + sweep, LINE, thick, cv2.LINE_AA)
    full_scale = limits.severe_perclos_pct if limits is not None else 30.0
    if metrics.perclos_is_reliable:
        value = float(metrics.perclos_pct)
        if limits is not None and value >= limits.perclos_warning_pct:
            color = RED
        elif limits is not None and value >= limits.perclos_attention_pct:
            color = AMBER
        else:
            color = GREEN
        ratio = max(0.0, min(1.0, value / full_scale))
        if ratio > 0.002:
            end = start + sweep * ratio
            cv2.ellipse(canvas, center, (radius, radius), 0, start, end, color, thick, cv2.LINE_AA)
        value_text, sub_text, value_color = f"{value:.1f}%", "eyes closed", TEXT
    else:
        value_text, sub_text, value_color = "--", f"warming up {metrics.perclos_coverage_pct:.0f}%", MUTED
    if limits is not None:
        for limit, tick_color in ((limits.perclos_attention_pct, AMBER), (limits.perclos_warning_pct, RED)):
            angle = math.radians(start + sweep * max(0.0, min(1.0, limit / full_scale)))
            inner, outer = radius - thick, radius + thick
            p1 = (int(center[0] + inner * math.cos(angle)), int(center[1] + inner * math.sin(angle)))
            p2 = (int(center[0] + outer * math.cos(angle)), int(center[1] + outer * math.sin(angle)))
            cv2.line(canvas, p1, p2, tick_color, g.n(2.5), cv2.LINE_AA)
        legend = f"attention {limits.perclos_attention_pct:.0f}%   ·   warning {limits.perclos_warning_pct:.0f}%"
        draw_text(canvas, legend, center[0], g.y(R_PERCLOS[3] - 18), g.font(12), DIM, "regular", "center")
    draw_text(canvas, value_text, center[0], center[1] + g.n(12), g.font(40), value_color, "display", "center")
    draw_text(canvas, sub_text, center[0], center[1] + g.n(40), g.font(12), MUTED, "regular", "center")


def _draw_frame_info(canvas, g: CanvasGeometry, frame_res) -> None:
    quality = frame_res.quality
    status = quality.status.value
    q_color = {"EXCELLENT": GREEN, "ACCEPTABLE": GREEN, "POOR_LIGHTING": AMBER, "BLURRY": AMBER}.get(status, RED)
    confidence = frame_res.assessment.confidence
    tier = confidence.tier.value
    c_color = {"HIGH": GREEN, "ACCEPTABLE": TEXT, "DEGRADED": AMBER}.get(tier, RED)
    r = R_FRAMEINFO
    draw_row(canvas, g, r, r[1] + 30, "Frame", status.replace("_", " ").title(), q_color)
    draw_row(canvas, g, r, r[1] + 58, "Confidence", f"{confidence.overall_confidence:.2f}  {tier.lower()}", c_color)
    draw_row(canvas, g, r, r[1] + 86, "Light  ·  blur", f"{quality.mean_luminance:.0f}  ·  {quality.blur_variance:.0f}")


def _draw_timers(canvas, g: CanvasGeometry, frame_res, limits) -> None:
    for index, (label, value_ms, limit_ms, caption, forced) in enumerate(timer_values(frame_res, limits)):
        top = R_TIMERS[1] + 44 + index * 96
        color = timer_color(value_ms, limit_ms, forced)
        draw_label(canvas, g, label, R_TIMERS[0] + 16, top + 18, 14, MUTED)
        draw_label(canvas, g, f"{value_ms / 1000.0:.1f} s", R_TIMERS[0] + 16, top + 56, 34, color, "display")
        draw_label(canvas, g, caption, R_TIMERS[2] - 16, top + 56, 13, RED if forced else DIM, align="right")
        ratio = 1.0 if forced else (value_ms / limit_ms if limit_ms else 0.0)
        draw_bar(
            canvas, g, R_TIMERS[0] + 16, top + 66, R_TIMERS[2] - 16, top + 71, ratio, GREEN if color == TEXT else color
        )


def _draw_pose(canvas, g: CanvasGeometry, frame_res) -> None:
    features = frame_res.features
    bar_x1, bar_x2 = R_POSE[0] + 92, R_POSE[2] - 76
    if features is None or not features.has_face:
        for index in range(4):
            draw_label(canvas, g, "no face", R_POSE[2] - 16, R_POSE[1] + 62 + index * 26, 14, DIM, align="right")
        return
    pose = features.head_pose
    zone_color = GREEN if pose.zone.value == "CENTER" else CYAN
    for index, angle in enumerate((pose.rel_yaw_deg, pose.rel_pitch_deg, pose.rel_roll_deg)):
        y = R_POSE[1] + 62 + index * 26
        draw_centered_bar(canvas, g, bar_x1, y - 7, bar_x2, y - 2, angle / HEAD_ANGLE_DISPLAY_RANGE_DEG, zone_color)
        draw_label(canvas, g, f"{int(round(angle)):+d}°", R_POSE[2] - 16, y, 15, TEXT, "semibold", align="right")
    mar = features.mar
    y = R_POSE[1] + 62 + 3 * 26
    draw_bar(
        canvas,
        g,
        bar_x1,
        y - 7,
        bar_x2,
        y - 2,
        min(1.0, float(mar.opening_ratio) / 3.0),
        AMBER if mar.is_yawn_in_progress else GREEN,
    )
    draw_label(canvas, g, f"{mar.mar:.2f}", R_POSE[2] - 16, y, 15, TEXT, "semibold", align="right")


def _draw_blinks(canvas, g: CanvasGeometry, frame_res, limits) -> None:
    features = frame_res.features
    metrics = frame_res.assessment.temporal_metrics
    r = R_BLINKS
    prolonged = metrics.prolonged_only_count_60s
    blink_text = f"{metrics.blink_count_60s}" + (f"  ·  {prolonged} long" if prolonged else "")
    draw_row(canvas, g, r, r[1] + 30, "Blinks  ·  60 s", blink_text, AMBER if prolonged else TEXT)
    mean_ms = metrics.mean_blink_duration_excl_microsleep_ms_60s
    if mean_ms is None:
        mean_ms = metrics.mean_blink_duration_ms_60s
    if metrics.blink_count_60s > 0:
        slow = limits is not None and mean_ms >= limits.prolonged_blink_ms
        avg_text = f"{mean_ms:.0f}" + (f" / {limits.prolonged_blink_ms:.0f} ms" if limits is not None else " ms")
        draw_row(canvas, g, r, r[1] + 58, "Avg blink", avg_text, AMBER if slow else TEXT)
    else:
        draw_row(canvas, g, r, r[1] + 58, "Avg blink", "--", DIM)
    yawning = features is not None and features.has_face and features.mar.is_yawn_in_progress
    total_yawns = features.mar.total_yawn_count if features is not None else 0
    if yawning:
        yawn_text, yawn_color = f"YAWNING {metrics.active_yawn_duration_ms / 1000.0:.1f} s", AMBER
    else:
        yawn_text, yawn_color = f"{metrics.yawn_count_60s}  ·  total {total_yawns}", TEXT
    draw_row(canvas, g, r, r[1] + 86, "Yawns  ·  60 s", yawn_text, yawn_color)


def _draw_session_timeline(canvas, g: CanvasGeometry, state: "DashboardState") -> None:
    x1, x2 = g.x(R_TIMELINE[0] + 16), g.x(R_TIMELINE[2] - 16)
    band_y1, band_y2 = g.y(R_TIMELINE[1] + 38), g.y(R_TIMELINE[1] + 48)
    clock = state.session_clock_s()
    title_w = text_width("SESSION TIMELINE", "semibold", g.font(12.5))
    draw_text(
        canvas,
        f"   {format_mmss(clock)}",
        g.x(R_TIMELINE[0] + 16) + title_w,
        g.y(R_TIMELINE[1] + 24),
        g.font(12.5),
        DIM,
    )
    legend = (("normal", GREEN), ("attention", AMBER), ("warning", ORANGE), ("critical", RED))
    x = x2
    for label, color in reversed(legend):
        width = text_width(label, "regular", g.font(12))
        x -= width
        draw_text(canvas, label, x, g.y(R_TIMELINE[1] + 24), g.font(12), MUTED)
        sq = g.n(8)
        cy = g.y(R_TIMELINE[1] + 20)
        cv2.rectangle(canvas, (x - g.n(13), cy - sq + g.n(2)), (x - g.n(13) + sq, cy + g.n(2)), color, -1)
        x -= g.n(30)
    draw_rounded_rect(canvas, x1, band_y1, x2, band_y2, (band_y2 - band_y1) // 2, fill=LINE)
    if clock > 0 and state.severity_runs:
        width = x2 - x1
        for start_s, end_s, severity in state.severity_runs:
            sx = x1 + int(width * start_s / clock)
            ex = max(sx + 1, x1 + int(width * end_s / clock))
            cv2.rectangle(
                canvas, (sx, band_y1), (min(ex, x2), band_y2 - 1), SEVERITY_COLORS.get(int(severity), GREEN), -1
            )
        for mark_s, severity in state.alert_marks:
            mx = x1 + int(width * mark_s / clock)
            tri = np.array(
                [(mx - g.n(5), band_y1 - g.n(9)), (mx + g.n(5), band_y1 - g.n(9)), (mx, band_y1 - g.n(2))],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [tri], SEVERITY_COLORS.get(severity, AMBER), cv2.LINE_AA)
    draw_text(canvas, "0:00", x1, g.y(R_TIMELINE[3] - 8), g.font(11), DIM)
    draw_text(canvas, "now", x2, g.y(R_TIMELINE[3] - 8), g.font(11), DIM, "regular", "right")


def _draw_summary_values(canvas, g: CanvasGeometry, service, state: "DashboardState") -> None:
    get_aggregates = getattr(service, "get_session_aggregates", None)
    aggregates = get_aggregates() if callable(get_aggregates) else {}
    keys = ("attention_seconds", "warning_seconds", "critical_seconds", "degraded_seconds", "off_road_seconds")
    colors = (AMBER, ORANGE, RED, MUTED, CYAN)
    for index, (key, color) in enumerate(zip(keys, colors)):
        x1, y1, _, _ = _summary_rect(index)
        draw_label(canvas, g, format_mmss(float(aggregates.get(key, 0.0))), x1 + 16, y1 + 72, 32, color, "display")
    draw_label(
        canvas,
        g,
        f"{state.alerts_raised} raised this session",
        R_SUMMARY[2] - 16,
        R_SUMMARY[1] + 28,
        12,
        DIM,
        align="right",
    )
    x = RECENT_X1 + 16
    if not state.recent_alerts:
        draw_label(canvas, g, "None yet", x, R_SUMMARY[1] + 60, 14, DIM)
        return
    for index, alert in enumerate(list(state.recent_alerts)[:RECENT_ALERTS_MAX]):
        y = R_SUMMARY[1] + 54 + index * 22
        time_w = draw_label(canvas, g, format_mmss(alert.clock_s), x, y, 13.5, CYAN, "mono")
        draw_text(
            canvas,
            alert.label,
            g.x(x) + time_w + g.n(12),
            g.y(y),
            g.font(13.5),
            TEXT,
            max_w=g.x(R_SUMMARY[2] - 16) - g.x(x) - time_w - g.n(12),
        )


def _draw_diagnostics_values(canvas, g: CanvasGeometry, frame_res, service, source) -> None:
    features = frame_res.features
    metrics = frame_res.assessment.temporal_metrics
    if features is not None and features.has_face:
        ear_txt = f"EAR raw {features.ear.raw_ear:.3f}   compensated {features.ear.compensated_ear:.3f}"
    else:
        ear_txt = "EAR --"
    kin_txt = f"severe blinks 60 s {metrics.severe_blink_count_60s}   mean RCR {metrics.mean_rcr_60s:.2f}"
    dropped = (source.buffer_stats or {}).get("total_dropped", 0)
    ai_ms = frame_res.landmark.inference_latency_ms if frame_res.landmark is not None else 0.0
    perf_txt = (
        f"AI {ai_ms:.1f} ms   age {source.frame_age_ms:.0f} ms   drops {dropped}   "
        f"in {source.ingestion_fps:.0f} / disp {source.display_fps:.0f} fps   {source.actual_res[0]}x{source.actual_res[1]}"
    )
    policy = getattr(service, "shadow_policy", None)
    shadow = frame_res.shadow_observation
    if policy is None or not policy.enabled:
        shadow_txt = "CNN shadow (research): OFF"
    elif shadow is None:
        shadow_txt = "CNN shadow (research): starting"
    else:
        shadow_txt = f"CNN shadow (research): {shadow.status_label} {shadow.inference_latency_ms:.1f} ms"
    width = R_SUMMARY[2] - R_SUMMARY[0] - 32
    draw_label(
        canvas,
        g,
        f"{ear_txt}    |    {kin_txt}    |    {shadow_txt}",
        R_SUMMARY[0] + 16,
        R_SUMMARY[1] + 54,
        13,
        TEXT,
        "mono",
        max_w=width,
    )
    draw_label(canvas, g, perf_txt, R_SUMMARY[0] + 16, R_SUMMARY[1] + 76, 13, MUTED, "mono", max_w=width)


def draw_detailed_panels(
    g: CanvasGeometry,
    frame_res,
    service,
    source,
    options,
    state: "DashboardState",
    card: StatusCard,
    limits: Optional[PresetLimits],
) -> np.ndarray:
    hotkeys = getattr(options, "hotkeys", None) or LIVE_HOTKEYS
    base_key = (g, "detailed", options.hud_mode, tuple(hotkeys))
    if state._base_canvas is None or state._base_key != base_key:
        state._base_canvas = _build_detailed_base(g, options.hud_mode, hotkeys)
        state._base_key = base_key
    canvas = state._base_canvas.copy()
    _draw_header(canvas, g, frame_res, service, options, limits, state)
    _draw_status_card(canvas, g, card, state)
    _draw_perclos_ring(canvas, g, frame_res, limits)
    _draw_frame_info(canvas, g, frame_res)
    _draw_timers(canvas, g, frame_res, limits)
    _draw_pose(canvas, g, frame_res)
    _draw_blinks(canvas, g, frame_res, limits)
    _draw_session_timeline(canvas, g, state)
    if options.hud_mode == "diagnostics":
        _draw_diagnostics_values(canvas, g, frame_res, service, source)
    else:
        _draw_summary_values(canvas, g, service, state)
    draw_alert_edge(canvas, g, card)
    return canvas


def draw_ear_trace(canvas, g: CanvasGeometry, frame_res, state: "DashboardState") -> None:
    """Every frame: restore the card from the base layer, then draw the latest EAR samples."""
    x1, y1, x2, y2 = g.r(R_EAR)
    canvas[y1:y2, x1:x2] = state._base_canvas[y1:y2, x1:x2]
    features = frame_res.features
    has_face = features is not None and features.has_face
    calibrated = bool(frame_res.calibrated_profile_id)
    if has_face:
        ear = features.ear
        draw_label(
            canvas,
            g,
            f"{ear.weighted_ear:.2f}",
            R_EAR[0] + 16,
            R_EAR[1] + 84,
            44,
            RED if ear.is_closed else TEXT,
            "display",
        )
        threshold = float(ear.closure_threshold)
        draw_label(
            canvas,
            g,
            f"thr {threshold:.2f}" if calibrated else "uncalibrated",
            R_EAR[2] - 16,
            R_EAR[1] + 28,
            13,
            RED if calibrated else AMBER,
            "semibold",
            align="right",
        )
        draw_label(canvas, g, f"L {ear.left_ear:.2f}", R_EAR[2] - 16, R_EAR[1] + 56, 13, MUTED, align="right")
        draw_label(canvas, g, f"R {ear.right_ear:.2f}", R_EAR[2] - 16, R_EAR[1] + 82, 13, MUTED, align="right")
    else:
        draw_label(canvas, g, "--", R_EAR[0] + 16, R_EAR[1] + 84, 44, DIM, "display")
        draw_label(canvas, g, "no face", R_EAR[2] - 16, R_EAR[1] + 56, 13, DIM, align="right")
        threshold = None

    px1, px2 = g.x(R_EAR[0] + 140), g.x(R_EAR[2] - 112)
    py1, py2 = g.y(R_EAR[1] + 14), g.y(R_EAR[3] - 12)

    def y_of(value: float) -> int:
        ratio = (value - EAR_PLOT_MIN) / (EAR_PLOT_MAX - EAR_PLOT_MIN)
        return py2 - int((py2 - py1) * max(0.0, min(1.0, ratio)))

    if threshold is not None and calibrated:
        ty = y_of(threshold)
        step = g.n(7)
        for dash_x in range(px1, px2, step * 2):
            cv2.line(canvas, (dash_x, ty), (min(dash_x + step, px2), ty), RED, 1, cv2.LINE_AA)
    clock = state.session_clock_s()
    width = px2 - px1
    segments: List[List[Tuple[int, int]]] = [[]]
    for t_s, value in state.ear_trace:
        if value is None:
            if segments[-1]:
                segments.append([])
            continue
        segments[-1].append((px1 + int(width * (1.0 - (clock - t_s) / EAR_TRACE_S)), y_of(value)))
    thickness = max(1, g.n(2))
    for points in segments:
        if len(points) > 1:
            cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, CYAN, thickness, cv2.LINE_AA)
    if segments[-1]:
        cv2.circle(canvas, segments[-1][-1], g.n(4), CYAN, -1, cv2.LINE_AA)
