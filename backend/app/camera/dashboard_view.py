"""
DriveGuard - Full-window views for the Local Python AI desktop monitor.

The default monitor view draws its panels on top of the camera frame. This module draws a full
window instead, in one of two views:

  * detailed  (``render_dashboard_frame``) - the camera in the centre with the engine's outputs
    around it: driver status, PERCLOS gauge, live EAR trace, alert timers, head pose, blink / yawn
    statistics, session timeline, time in each state and recent alerts.
  * driver    (``driver_view.render_driver_frame``) - a large camera with only the state and the
    four alert gauges, for glancing at while driving or for recording a demo.

Rendering:
  * Text uses real TrueType fonts (``hud_text``), not OpenCV's Hershey strokes.
  * The canvas is drawn at the window's own pixel size (``MonitorViewOptions.canvas_size``) so text
    stays sharp; layouts are designed at 1600x900 and scaled to fit.
  * Static frames and labels are drawn once per window size; data panels are redrawn at 5 Hz and
    immediately when the alert / readiness state changes; the camera tile and the EAR trace every
    frame.

Display only. Every value shown here is read from the ``LocalMonitoringFrameResult``, the running
``DecisionEngine`` (preset limits) or ``LocalMonitoringService`` getters. Nothing is written back,
so the views cannot change telemetry, alerts or recordings.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.app.alerts import AlertState
from backend.app.camera.desktop_hud import sanitize_ascii, truncate_middle
from backend.app.camera.hud_text import cap_height, draw_text, text_width
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState, ReasonCode

# ---------------------------------------------------------------------------
# Geometry: layouts are designed on a 1600x900 grid and scaled to the window.
# ---------------------------------------------------------------------------
DESIGN_W = 1600
DESIGN_H = 900
DASHBOARD_WIDTH = DESIGN_W   # default canvas when no window size is given (tests, snapshots)
DASHBOARD_HEIGHT = DESIGN_H
# Initial window size at 100 % display scaling (launchers scale it for high-DPI screens).
DASHBOARD_WINDOW_SIZE = (1440, 810)
MIN_SCALE = 0.55

# Detailed view, design-grid rectangles (x1, y1, x2, y2)
R_STATUS = (16, 76, 346, 276)
R_PERCLOS = (16, 288, 346, 571)
R_FRAMEINFO = (16, 583, 346, 683)
R_VIDEO = (360, 76, 1240, 571)      # 880 x 495 = 16:9
R_EAR = (360, 583, 1240, 683)
R_TIMERS = (1254, 76, 1584, 406)
R_POSE = (1254, 418, 1584, 571)
R_BLINKS = (1254, 583, 1584, 683)
R_TIMELINE = (16, 695, 1584, 765)
R_SUMMARY = (16, 777, 1584, 865)
SUMMARY_TILE_W = 170
RECENT_X1 = R_SUMMARY[0] + 5 * (SUMMARY_TILE_W + 10)

# ---------------------------------------------------------------------------
# Display constants
# ---------------------------------------------------------------------------
EAR_TRACE_S = 30.0          # live EAR trace window
EAR_PLOT_MIN = 0.05
EAR_PLOT_MAX = 0.45
RECENT_ALERTS_MAX = 2
SEVERITY_RUNS_MAX = 4000    # run-length encoded alert history for the session timeline
ALERT_MARKS_MAX = 500
HEAD_ANGLE_DISPLAY_RANGE_DEG = 45.0  # bar scale only (not a zone threshold)
# Data panels are redrawn every 200 ms (5 Hz), and immediately when the alert / readiness state
# changes; the camera tile and EAR trace every frame. Text rendering is the costly part of a
# redraw, so redrawing every label on every frame would take frame rate away from detection.
PANEL_REFRESH_MS = 200.0

# Mirrors the literal used by DecisionEngine's SUSPECTED_HEAD_SLUMP rule
# (backend/app/intelligence/decision_engine.py: ``metrics.downward_dwell_ms > 2000.0``).
HEAD_SLUMP_DWELL_LIMIT_MS = 2000.0

ZONE_ORDER = ("CENTER", "LEFT_MIRROR", "RIGHT_MIRROR", "DASHBOARD", "OUT_OF_BOUNDS", "UNKNOWN")

# Hotkeys of the live camera launcher: (key, label, shown in the footer)
LIVE_HOTKEYS: Tuple[Tuple[str, str, bool], ...] = (
    ("SPACE", "pause", True),
    ("C", "calibrate", True),
    ("A", "audio", True),
    ("R", "record", True),
    ("L", "view", True),
    ("P", "guide", True),
    ("Q", "quit", True),
    ("D", "diagnostics", False),
    ("V", "camera mount", False),
    ("W", "face mesh", False),
    ("E", "eye landmarks", False),
    ("X", "CNN shadow (research)", False),
    ("S", "snapshot", False),
    ("M", "mirror image", False),
    ("T", "test alert sounds", False),
    ("H", "all keys", True),
)


def rgb(r: int, g: int, b: int) -> Tuple[int, int, int]:
    return (b, g, r)


# Calm premium palette (BGR): charcoal panels, one cyan accent, state colors only for state.
BG = rgb(10, 13, 20)
PANEL = rgb(17, 22, 33)
PANEL_2 = rgb(22, 28, 41)
LINE = rgb(32, 39, 54)
TEXT = rgb(232, 236, 244)
MUTED = rgb(138, 147, 166)
DIM = rgb(90, 99, 117)
CYAN = rgb(61, 217, 245)
GREEN = rgb(62, 224, 143)
AMBER = rgb(240, 190, 60)
ORANGE = rgb(240, 133, 62)
RED = rgb(240, 80, 95)

TONE_COLORS = {
    "normal": GREEN,
    "attention": AMBER,
    "warning": ORANGE,
    "critical": RED,
    "info": CYAN,
    "neutral": MUTED,
    "error": RED,
}

ALERT_TONES = {
    AlertState.NORMAL: "normal",
    AlertState.ATTENTION: "attention",
    AlertState.WARNING: "warning",
    AlertState.CRITICAL: "critical",
}

SEVERITY_COLORS = {0: GREEN, 1: AMBER, 2: ORANGE, 3: RED}

# Reason codes that describe context rather than a fatigue finding.
_CONTEXT_REASON_CODES = frozenset({ReasonCode.ALERT_NORMAL})


# ---------------------------------------------------------------------------
# Pure helpers (unit tested)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatusCard:
    """What the alert card shows: a title, an optional right-hand tag and up to three lines."""

    title: str
    tone: str
    tag: str = ""
    lines: Tuple[str, ...] = ()
    progress: Optional[float] = None


@dataclass(frozen=True)
class PresetLimits:
    """Limits read from the running DecisionEngine (they follow the sensitivity preset)."""

    sensitivity: str
    sustained_closure_ms: float
    prolonged_blink_ms: float
    off_road_ms: float
    mirror_zone_off_road_ms: float
    perclos_attention_pct: float
    perclos_warning_pct: float
    severe_perclos_pct: float
    mirror_suppression_enabled: bool
    recovery_ms: dict


def read_preset_limits(service: Any) -> Optional[PresetLimits]:
    """Read the active preset limits from the service's DecisionEngine, or None if unavailable."""
    engine = getattr(getattr(service, "drowsiness_engine", None), "decision_engine", None)
    if engine is None:
        return None
    return PresetLimits(
        sensitivity=str(engine.sensitivity_level),
        sustained_closure_ms=float(engine.sustained_closure_threshold_ms),
        prolonged_blink_ms=float(engine.prolonged_blink_threshold_ms),
        off_road_ms=float(engine.off_road_distraction_limit_ms),
        mirror_zone_off_road_ms=float(engine.mirror_zone_distraction_limit_ms),
        perclos_attention_pct=float(engine.perclos_attention_threshold_pct),
        perclos_warning_pct=float(engine.perclos_warning_threshold_pct),
        severe_perclos_pct=float(engine.severe_perclos_threshold_pct),
        mirror_suppression_enabled=bool(engine.mirror_suppression_enabled),
        recovery_ms={
            AlertState.CRITICAL: float(engine.recovery_critical_ms),
            AlertState.WARNING: float(engine.recovery_warning_ms),
            AlertState.ATTENTION: float(engine.recovery_attention_ms),
        },
    )


def active_off_road_limit_ms(limits: PresetLimits, is_in_mirror_zone: bool) -> float:
    """Same selection DecisionEngine makes: the longer mirror limit applies inside a mirror zone."""
    if limits.mirror_suppression_enabled and is_in_mirror_zone:
        return max(limits.mirror_zone_off_road_ms, limits.off_road_ms)
    return limits.off_road_ms


def _reason_lines(
    active_reason: Any,
    decision_reasons: Sequence[Any],
    max_lines: int = 3,
) -> Tuple[str, ...]:
    """Main reason first, then other distinct non-context reasons from this frame."""
    lines: List[str] = []
    seen_codes = set()
    candidates = ([active_reason] if active_reason is not None else []) + list(decision_reasons or [])
    for reason in candidates:
        code = getattr(reason, "code", None)
        message = getattr(reason, "message", None)
        if code in _CONTEXT_REASON_CODES or not message or code in seen_codes:
            continue
        seen_codes.add(code)
        lines.append(("" if not lines else "also: ") + sanitize_ascii(str(message)))
        if len(lines) >= max_lines:
            break
    return tuple(lines)


def resolve_status_card(
    *,
    operational_state: Any,
    drowsiness_state: Any,
    alert_state: AlertState,
    is_recovering: bool,
    active_reason: Any = None,
    decision_reasons: Sequence[Any] = (),
    primary_reason_text: Optional[str] = None,
    calibration_progress: Optional[tuple] = None,
    has_face: bool = True,
    face_lost_ms: float = 0.0,
    face_lost_while_closed: bool = False,
    face_lost_after_head_drop: bool = False,
    recovery_ms: Optional[float] = None,
) -> StatusCard:
    """
    Map engine state to the alert card. Order matters:
      1. ERROR / calibrating / calibration required (no alerts are possible in these states)
      2. an active alert (ATTENTION or higher) - never hidden behind a sensor problem, because the
         engine can keep an alert latched while the face is lost (e.g. lost while eyes were closed)
      3. DEGRADED / insufficient data - so the card never reads NORMAL while the engine cannot judge
      4. NORMAL
    """
    op_value = getattr(operational_state, "value", operational_state)
    drowsy_value = getattr(drowsiness_state, "value", drowsiness_state)
    can_judge = op_value != OperationalState.DEGRADED.value and drowsy_value != DrowsinessState.INSUFFICIENT_DATA.value

    if op_value == OperationalState.ERROR.value:
        return StatusCard("ERROR", "error", lines=(sanitize_ascii(primary_reason_text or "Monitoring stopped"),))

    if calibration_progress is not None or op_value == OperationalState.CALIBRATING.value:
        if calibration_progress is not None:
            step, total, ratio, instruction, _aligned, feedback = calibration_progress
            instruction_text = sanitize_ascii(str(instruction))
            if "]: " in instruction_text:
                instruction_text = instruction_text.split("]: ", 1)[1].strip()
            lines = tuple(text for text in (instruction_text, sanitize_ascii(str(feedback or ""))) if text)
            return StatusCard(
                f"CALIBRATING {step} / {total}",
                "info",
                tag="[C] cancel",
                lines=lines,
                progress=max(0.0, min(1.0, float(ratio))),
            )
        return StatusCard("CALIBRATING", "info", tag="[C] cancel")

    if op_value == OperationalState.CALIBRATION_REQUIRED.value:
        return StatusCard(
            "CALIBRATION REQUIRED",
            "info",
            lines=("Alerts need your personal profile.", "Press [C] to start the 4-zone calibration."),
        )

    if alert_state != AlertState.NORMAL:
        severity = getattr(alert_state, "severity", 0)
        title = alert_state.value
        lines = list(_reason_lines(active_reason, decision_reasons))
        if is_recovering:
            title = f"{alert_state.value}  RECOVERING"
            needed = f" for {recovery_ms / 1000.0:.1f}s" if recovery_ms else ""
            lines.insert(0, f"Keep eyes open{needed} to clear the alert")
        if not can_judge:
            sensor_note = f"No face for {face_lost_ms / 1000.0:.1f}s" if not has_face else "Camera input degraded"
            lines.insert(0, sensor_note)
        return StatusCard(
            title,
            ALERT_TONES.get(alert_state, "attention"),
            tag=f"severity {severity} of 3",
            lines=tuple(lines[:3]),
        )

    if op_value == OperationalState.DEGRADED.value:
        return StatusCard(
            "DEGRADED",
            "attention",
            tag="sensor",
            lines=(sanitize_ascii(primary_reason_text or "Camera input is not reliable"),),
        )

    if drowsy_value == DrowsinessState.INSUFFICIENT_DATA.value:
        if not has_face:
            if face_lost_while_closed:
                context = "Lost while eyes were closed"
            elif face_lost_after_head_drop:
                context = "Lost after head drop"
            else:
                context = "Center your face in the camera"
            return StatusCard(f"NO FACE  {face_lost_ms / 1000.0:.1f}s", "neutral", lines=(context,))
        return StatusCard(
            "INSUFFICIENT DATA",
            "neutral",
            lines=(sanitize_ascii(primary_reason_text or "Not enough signal to judge"),),
        )

    lines = _reason_lines(active_reason, decision_reasons) or ("No fatigue indicators",)
    return StatusCard(AlertState.NORMAL.value, "normal", lines=lines[:3])


def format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    if total >= 3600:
        return f"{total // 3600:d}:{(total % 3600) // 60:02d}:{total % 60:02d}"
    return f"{total // 60:02d}:{total % 60:02d}"


# ---------------------------------------------------------------------------
# Per-window state
# ---------------------------------------------------------------------------


@dataclass
class RecentAlert:
    clock_s: float
    label: str


@dataclass
class DashboardState:
    """History the views keep between frames. Display only; never fed back to the engine."""

    start_ts_ms: Optional[float] = None
    last_ts_ms: Optional[float] = None
    # Live EAR trace: (session clock s, weighted EAR or None when no face), last EAR_TRACE_S seconds.
    ear_trace: Deque[Tuple[float, Optional[float]]] = field(default_factory=deque)
    # Session timeline: [start s, end s, alert severity] runs, and (clock s, severity) of raised alerts.
    severity_runs: Deque[List[float]] = field(default_factory=lambda: deque(maxlen=SEVERITY_RUNS_MAX))
    alert_marks: Deque[Tuple[float, int]] = field(default_factory=lambda: deque(maxlen=ALERT_MARKS_MAX))
    recent_alerts: Deque[RecentAlert] = field(default_factory=lambda: deque(maxlen=RECENT_ALERTS_MAX))
    alerts_raised: int = 0
    _base_canvas: Optional[np.ndarray] = None
    _panels_canvas: Optional[np.ndarray] = None
    _panels_key: Optional[tuple] = None
    _panels_ts_ms: float = 0.0
    _base_key: Optional[tuple] = None
    _geo: Any = None
    _layout: str = ""
    _overlay_cache: dict = field(default_factory=dict)
    _gauges: list = field(default_factory=list)
    _resume_pending: bool = False  # set by pause(): the next frame continues the stopped clock

    def panels_need_redraw(self, key: tuple) -> bool:
        if self._panels_canvas is None or key != self._panels_key or self.last_ts_ms is None:
            return True
        elapsed = self.last_ts_ms - self._panels_ts_ms
        return elapsed < 0 or elapsed >= PANEL_REFRESH_MS

    def session_clock_s(self) -> float:
        if self.start_ts_ms is None or self.last_ts_ms is None:
            return 0.0
        return max(0.0, (self.last_ts_ms - self.start_ts_ms) / 1000.0)

    def pause(self) -> None:
        """Stop the session clock: the next frame continues from the time shown when paused."""
        self._resume_pending = self.last_ts_ms is not None

    def update(self, frame_res: Any) -> None:
        """Fold one frame result into the EAR trace, session timeline and alert history."""
        ts_ms = float(getattr(frame_res.telemetry, "timestamp_ms", 0.0) or 0.0)
        if self._resume_pending:
            self._resume_pending = False
            if self.start_ts_ms is not None and self.last_ts_ms is not None and ts_ms >= self.last_ts_ms:
                # Shift the start by the paused span, so paused time is not session time.
                self.start_ts_ms += ts_ms - self.last_ts_ms
                self.last_ts_ms = ts_ms
        if self.start_ts_ms is None or (self.last_ts_ms is not None and ts_ms < self.last_ts_ms):
            # First frame, or the clock went backwards (new video / restarted source): start over.
            self.start_ts_ms = ts_ms
            self.ear_trace.clear()
            self.severity_runs.clear()
            self.alert_marks.clear()
        self.last_ts_ms = ts_ms
        clock_s = self.session_clock_s()

        features = frame_res.features
        has_face = bool(features is not None and features.has_face)
        self.ear_trace.append((clock_s, float(features.ear.weighted_ear) if has_face else None))
        while self.ear_trace and self.ear_trace[0][0] < clock_s - EAR_TRACE_S:
            self.ear_trace.popleft()

        severity = int(getattr(frame_res.alert_state, "severity", 0))
        last_run = self.severity_runs[-1] if self.severity_runs else None
        if last_run is not None and int(last_run[2]) == severity:
            last_run[1] = clock_s
        else:
            if last_run is not None:
                last_run[1] = clock_s
            self.severity_runs.append([clock_s, clock_s, float(severity)])

        transition = frame_res.alert_transition
        if transition is not None:
            raised = transition.new_state.severity > transition.previous_state.severity
            if raised:
                self.alerts_raised += 1
                self.alert_marks.append((clock_s, int(transition.new_state.severity)))
            if transition.is_recovery or transition.new_state == AlertState.NORMAL:
                label = "recovered"
            else:
                reason = getattr(transition, "reason", None)
                message = getattr(reason, "message", None) or transition.reason_code or ""
                label = f"{transition.new_state.value} {sanitize_ascii(str(message))}".strip()
            self.recent_alerts.appendleft(RecentAlert(clock_s, label))


# ---------------------------------------------------------------------------
# Scaled geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Geo:
    """Maps the 1600x900 design grid onto the actual canvas (uniform scale, centered)."""

    width: int
    height: int
    scale: float
    ox: int
    oy: int

    @staticmethod
    def for_size(size: Optional[Tuple[int, int]]) -> "_Geo":
        width, height = size if size else (DESIGN_W, DESIGN_H)
        width, height = max(320, int(width)), max(180, int(height))
        scale = max(MIN_SCALE, min(width / DESIGN_W, height / DESIGN_H))
        ox = max(0, int((width - DESIGN_W * scale) / 2))
        oy = max(0, int((height - DESIGN_H * scale) / 2))
        return _Geo(width, height, round(scale, 4), ox, oy)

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


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------


def _rounded(canvas, x1, y1, x2, y2, radius, fill=None, border=None, thickness=1) -> None:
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
        for (cx, cy), start in (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270),
                                ((x1 + r, y2 - r), 90), ((x2 - r, y2 - r), 0)):
            cv2.ellipse(canvas, (cx, cy), (r, r), start, 0, 90, border, thickness, cv2.LINE_AA)


def _add_glow(canvas, x1, y1, x2, y2, pad, draw: Callable[[np.ndarray, int, int], None], sigma, strength) -> None:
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


def _glow_frame(canvas, g: _Geo, rect_px, color, radius, strength=0.85) -> None:
    x1, y1, x2, y2 = rect_px
    pad = g.n(22)
    _add_glow(
        canvas, x1, y1, x2, y2, pad,
        lambda layer, ox, oy: _rounded(layer, x1 - ox, y1 - oy, x2 - ox, y2 - oy, radius,
                                       border=color, thickness=g.n(5)),
        sigma=g.n(8), strength=strength,
    )
    _rounded(canvas, x1, y1, x2, y2, radius, border=color, thickness=max(1, g.n(1.5)))


def _mix(color_a, color_b, t: float) -> Tuple[int, int, int]:
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(color_a, color_b))


def _t(canvas, g: _Geo, text, x, y, size, color, role="regular", align="left", max_w=None) -> int:
    """Text at a design-grid baseline point."""
    return draw_text(canvas, text, g.x(x), g.y(y), g.font(size), color, role, align,
                     None if max_w is None else g.n(max_w))


def _tpx(canvas, g: _Geo, text, x_px, y_px, size, color, role="regular", align="left", max_w_px=None) -> int:
    """Text at a pixel baseline point (design-grid font size)."""
    return draw_text(canvas, text, x_px, y_px, g.font(size), color, role, align, max_w_px)


def _bar(canvas, g: _Geo, x1, y1, x2, y2, ratio, color, track=LINE) -> None:
    px1, py1, px2, py2 = g.r((x1, y1, x2, y2))
    radius = (py2 - py1) // 2
    _rounded(canvas, px1, py1, px2, py2, radius, fill=track)
    ratio = max(0.0, min(1.0, float(ratio)))
    if ratio > 0:
        fill_x2 = px1 + max(py2 - py1, int((px2 - px1) * ratio))
        _rounded(canvas, px1, py1, fill_x2, py2, radius, fill=color)


def _centered_bar(canvas, g: _Geo, x1, y1, x2, y2, value_ratio, color) -> None:
    px1, py1, px2, py2 = g.r((x1, y1, x2, y2))
    radius = (py2 - py1) // 2
    _rounded(canvas, px1, py1, px2, py2, radius, fill=LINE)
    mid = (px1 + px2) // 2
    span = int((px2 - px1) / 2 * max(-1.0, min(1.0, value_ratio)))
    if span:
        _rounded(canvas, min(mid, mid + span), py1, max(mid, mid + span) + 1, py2, radius, fill=color)
    cv2.line(canvas, (mid, py1 - g.n(3)), (mid, py2 + g.n(3)), MUTED, 1, cv2.LINE_AA)


def _chip(canvas, g: _Geo, x_px, y_px, text, color, filled=False) -> int:
    """Pill with its top-left at a pixel point. Returns the right edge."""
    size = g.font(12)
    width = text_width(text, "semibold", size) + g.n(20)
    height = g.n(24)
    fill = _mix(PANEL, color, 0.16) if not filled else color
    _rounded(canvas, x_px, y_px, x_px + width, y_px + height, height // 2, fill=fill, border=color)
    draw_text(canvas, text, x_px + g.n(10), y_px + (height + cap_height("semibold", size)) // 2, size,
              BG if filled else color, "semibold")
    return x_px + width


def _ratio_color(value: float, limit: float) -> Tuple[int, int, int]:
    if limit <= 0:
        return TEXT
    ratio = value / limit
    if ratio >= 1.0:
        return RED
    if ratio >= 0.6:
        return AMBER
    return TEXT


# ---------------------------------------------------------------------------
# Shared pieces (detailed and driver views)
# ---------------------------------------------------------------------------


def _fit_size(text: str, role: str, g: _Geo, sizes: Sequence[float], max_w_px: int) -> int:
    """Largest design font size from ``sizes`` whose text fits ``max_w_px`` (pixel size returned)."""
    for size in sizes:
        px = g.font(size)
        if text_width(text, role, px) <= max_w_px:
            return px
    return g.font(sizes[-1])


def _wrap(text: str, role: str, size_px: int, max_w_px: int, max_rows: int) -> List[str]:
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


def _card(canvas, g: _Geo, rect, label=None, label_color=MUTED) -> None:
    x1, y1, x2, y2 = g.r(rect)
    _rounded(canvas, x1, y1, x2, y2, g.n(12), fill=PANEL, border=LINE)
    if label:
        _t(canvas, g, label, rect[0] + 16, rect[1] + 28, 13, label_color, "semibold", max_w=rect[2] - rect[0] - 32)


def _row(canvas, g: _Geo, rect, y, label, value, value_color=TEXT, value_role="semibold", size=15) -> None:
    """Label left / value right inside a card, at a design-grid baseline."""
    _t(canvas, g, label, rect[0] + 16, y, size, MUTED)
    label_w = text_width(label, "regular", g.font(size))
    _t(canvas, g, value, rect[2] - 16, y, size, value_color, value_role, align="right",
       max_w=rect[2] - rect[0] - 40 - label_w / max(g.scale, 0.01))


def _hotkey_footer(canvas, g: _Geo, hotkeys, x_design: float, y_design: float, align: str = "center") -> None:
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


def _status_chips(frame_res, service, options, limits) -> List[Tuple[str, Tuple[int, int, int], bool]]:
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
    chips.append((truncate_middle(str(profile_id), 18), TEXT, False) if profile_id else ("NOT CALIBRATED", AMBER, False))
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


def _draw_chip_row(canvas, g: _Geo, chips, center_x_px: int, top_px: int, max_w_px: int) -> None:
    size = g.font(12.5)
    gap = g.n(8)
    widths = [text_width(text, "semibold", size) + g.n(22) for text, _, _ in chips]
    while chips and sum(widths) + gap * (len(widths) - 1) > max_w_px:
        chips, widths = chips[:-1], widths[:-1]   # never overflow: drop the least important chip
    total = sum(widths) + gap * (len(widths) - 1)
    x = center_x_px - total // 2
    height = g.n(28)
    for (text, color, filled), width in zip(chips, widths):
        fill = color if filled else _mix(PANEL, color, 0.12)
        _rounded(canvas, x, top_px, x + width, top_px + height, height // 2, fill=fill, border=color)
        draw_text(canvas, text, x + g.n(11), top_px + (height + cap_height("semibold", size)) // 2, size,
                  BG if filled else color, "semibold")
        x += width + gap


def _logo(canvas, g: _Geo, x: float, y: float, size: float) -> None:
    drive_w = _t(canvas, g, "DRIVE", x, y, size, TEXT, "display")
    draw_text(canvas, "GUARD", g.x(x) + drive_w + g.n(1), g.y(y), g.font(size), CYAN, "display")


def _alert_edge(canvas, g: _Geo, card: StatusCard) -> None:
    """Thin alert-colored edge so the state is visible in peripheral vision."""
    cv2.rectangle(canvas, (0, 0), (g.width - 1, g.height - 1), TONE_COLORS.get(card.tone, MUTED), max(2, g.n(3)))


def _cached_patch(state: "DashboardState", canvas, key: tuple, rect_px, draw: Callable[[], None]) -> None:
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


def _timer_values(frame_res, limits) -> List[Tuple[str, float, float, str, bool]]:
    """(label, value ms, limit ms, limit caption, forced red) for eyes closed / off-road / head down."""
    metrics = frame_res.assessment.temporal_metrics
    rows = []
    closure_limit = limits.sustained_closure_ms if limits is not None else 0.0
    rows.append(("Eyes closed", float(metrics.active_closure_duration_ms), closure_limit,
                 f"of {closure_limit / 1000.0:.1f} s" if limits is not None else "", False))
    if limits is not None:
        in_mirror = bool(metrics.is_in_mirror_zone) and limits.mirror_suppression_enabled
        off_limit = active_off_road_limit_ms(limits, bool(metrics.is_in_mirror_zone))
        off_caption = f"of {off_limit / 1000.0:.1f} s" + (" mirror" if in_mirror else "")
    else:
        off_limit, off_caption = 0.0, ""
    rows.append(("Off-road", float(metrics.active_off_road_dwell_ms), off_limit, off_caption, False))
    nodding = bool(metrics.is_nodding_microsleep)
    rows.append(("Head down", float(metrics.downward_dwell_ms), HEAD_SLUMP_DWELL_LIMIT_MS,
                 "NODDING" if nodding else f"of {HEAD_SLUMP_DWELL_LIMIT_MS / 1000.0:.1f} s", nodding))
    return rows


def _timer_color(value_ms: float, limit_ms: float, forced: bool) -> Tuple[int, int, int]:
    if forced:
        return RED
    return _ratio_color(value_ms, limit_ms)


# ---------------------------------------------------------------------------
# Detailed view: static layer (built once per window size / view)
# ---------------------------------------------------------------------------


def _summary_rect(index: int) -> Tuple[int, int, int, int]:
    x1 = R_SUMMARY[0] + index * (SUMMARY_TILE_W + 10)
    return (x1, R_SUMMARY[1], x1 + SUMMARY_TILE_W, R_SUMMARY[3])


_SUMMARY_LABELS = ("Attention", "Warning", "Critical", "Degraded", "Off-road")


def _build_detailed_base(g: _Geo, hud_mode: str, hotkeys) -> np.ndarray:
    canvas = np.empty((g.height, g.width, 3), dtype=np.uint8)
    canvas[:] = BG
    _logo(canvas, g, 24, 46, 30)
    _t(canvas, g, "SESSION", 1584, 22, 11, DIM, "semibold", align="right")

    vx1, vy1, vx2, vy2 = g.r(R_VIDEO)
    pad = g.n(2)
    _rounded(canvas, vx1 - pad, vy1 - pad, vx2 + pad, vy2 + pad, g.n(13), border=_mix(CYAN, BG, 0.25),
             thickness=max(1, g.n(1.5)))

    _card(canvas, g, R_PERCLOS, "PERCLOS  ·  60 S")
    _card(canvas, g, R_FRAMEINFO)
    _card(canvas, g, R_EAR, "EAR  ·  LIVE 30 S", CYAN)
    _card(canvas, g, R_TIMERS, "ALERT TIMERS  ·  NOW")
    _card(canvas, g, R_POSE, "HEAD POSE  ·  VS NEUTRAL")
    _card(canvas, g, R_BLINKS)
    for index, label in enumerate(("Yaw", "Pitch", "Roll", "Mouth")):
        _t(canvas, g, label, R_POSE[0] + 16, R_POSE[1] + 62 + index * 26, 15, TEXT)

    _card(canvas, g, R_TIMELINE, None)
    _t(canvas, g, "SESSION TIMELINE", R_TIMELINE[0] + 16, R_TIMELINE[1] + 24, 12.5, MUTED, "semibold")

    if hud_mode == "diagnostics":
        _card(canvas, g, R_SUMMARY, "DIAGNOSTICS  ·  logged for analysis, not used by alert rules", CYAN)
    else:
        for index, label in enumerate(_SUMMARY_LABELS):
            _card(canvas, g, _summary_rect(index), label)
        _card(canvas, g, (RECENT_X1, R_SUMMARY[1], R_SUMMARY[2], R_SUMMARY[3]), "RECENT ALERTS")
    _hotkey_footer(canvas, g, hotkeys, 800, 891)
    return canvas


# ---------------------------------------------------------------------------
# Detailed view: data panels (redrawn at PANEL_REFRESH_MS)
# ---------------------------------------------------------------------------


def _draw_header(canvas, g: _Geo, frame_res, service, options, limits, state: "DashboardState") -> None:
    _t(canvas, g, format_mmss(state.session_clock_s()), 1584, 56, 34, TEXT, "display", align="right")
    _draw_chip_row(canvas, g, _status_chips(frame_res, service, options, limits), g.x(800), g.y(20), g.n(820))


def _draw_status_card(canvas, g: _Geo, card: StatusCard, state: "DashboardState") -> None:
    color = TONE_COLORS.get(card.tone, MUTED)
    x1, y1, x2, y2 = g.r(R_STATUS)
    pad = g.n(22)

    def draw() -> None:
        radius = g.n(12)
        _rounded(canvas, x1, y1, x2, y2, radius, fill=_mix(PANEL, color, 0.12))
        _glow_frame(canvas, g, (x1, y1, x2, y2), color, radius, 0.75)
        _t(canvas, g, "DRIVER STATUS", R_STATUS[0] + 16, R_STATUS[1] + 28, 13, MUTED, "semibold")
        width = (x2 - x1) - g.n(32)
        size = _fit_size(card.title, "display", g, (44, 36, 30, 24), width)
        draw_text(canvas, card.title, x1 + g.n(16), g.y(R_STATUS[1] + 84), size, color, "display", max_w=width)
        if card.tag:
            _t(canvas, g, card.tag, R_STATUS[0] + 16, R_STATUS[1] + 110, 13, color, "semibold")
        rows: List[Tuple[str, float, Tuple[int, int, int], str]] = []
        max_rows = 2 if card.progress is not None else 3
        for index, line in enumerate(card.lines[:3]):
            if index == 0:
                for part in _wrap(line, "semibold", g.font(15), width, max_rows=2):
                    rows.append((part, 15, TEXT, "semibold"))
            else:
                rows.append((line, 14, MUTED, "regular"))
        top = R_STATUS[1] + (138 if card.tag else 120)
        for index, (text, size_d, text_color, role) in enumerate(rows[:max_rows]):
            _t(canvas, g, text, R_STATUS[0] + 16, top + index * 22, size_d, text_color, role,
               max_w=R_STATUS[2] - R_STATUS[0] - 32)
        if card.progress is not None:
            _bar(canvas, g, R_STATUS[0] + 16, R_STATUS[3] - 18, R_STATUS[2] - 16, R_STATUS[3] - 12, card.progress, color)

    _cached_patch(state, canvas, ("status", g, card), (x1 - pad, y1 - pad, x2 + pad, y2 + pad), draw)


def _draw_perclos_ring(canvas, g: _Geo, frame_res, limits) -> None:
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


def _draw_frame_info(canvas, g: _Geo, frame_res) -> None:
    quality = frame_res.quality
    status = quality.status.value
    q_color = {"EXCELLENT": GREEN, "ACCEPTABLE": GREEN, "POOR_LIGHTING": AMBER, "BLURRY": AMBER}.get(status, RED)
    confidence = frame_res.assessment.confidence
    tier = confidence.tier.value
    c_color = {"HIGH": GREEN, "ACCEPTABLE": TEXT, "DEGRADED": AMBER}.get(tier, RED)
    r = R_FRAMEINFO
    _row(canvas, g, r, r[1] + 30, "Frame", status.replace("_", " ").title(), q_color)
    _row(canvas, g, r, r[1] + 58, "Confidence", f"{confidence.overall_confidence:.2f}  {tier.lower()}", c_color)
    _row(canvas, g, r, r[1] + 86, "Light  ·  blur", f"{quality.mean_luminance:.0f}  ·  {quality.blur_variance:.0f}")


def _draw_timers(canvas, g: _Geo, frame_res, limits) -> None:
    for index, (label, value_ms, limit_ms, caption, forced) in enumerate(_timer_values(frame_res, limits)):
        top = R_TIMERS[1] + 44 + index * 96
        color = _timer_color(value_ms, limit_ms, forced)
        _t(canvas, g, label, R_TIMERS[0] + 16, top + 18, 14, MUTED)
        _t(canvas, g, f"{value_ms / 1000.0:.1f} s", R_TIMERS[0] + 16, top + 56, 34, color, "display")
        _t(canvas, g, caption, R_TIMERS[2] - 16, top + 56, 13, RED if forced else DIM, align="right")
        ratio = 1.0 if forced else (value_ms / limit_ms if limit_ms else 0.0)
        _bar(canvas, g, R_TIMERS[0] + 16, top + 66, R_TIMERS[2] - 16, top + 71, ratio,
             GREEN if color == TEXT else color)


def _draw_pose(canvas, g: _Geo, frame_res) -> None:
    features = frame_res.features
    bar_x1, bar_x2 = R_POSE[0] + 92, R_POSE[2] - 76
    if features is None or not features.has_face:
        for index in range(4):
            _t(canvas, g, "no face", R_POSE[2] - 16, R_POSE[1] + 62 + index * 26, 14, DIM, align="right")
        return
    pose = features.head_pose
    zone_color = GREEN if pose.zone.value == "CENTER" else CYAN
    for index, angle in enumerate((pose.rel_yaw_deg, pose.rel_pitch_deg, pose.rel_roll_deg)):
        y = R_POSE[1] + 62 + index * 26
        _centered_bar(canvas, g, bar_x1, y - 7, bar_x2, y - 2, angle / HEAD_ANGLE_DISPLAY_RANGE_DEG, zone_color)
        _t(canvas, g, f"{int(round(angle)):+d}°", R_POSE[2] - 16, y, 15, TEXT, "semibold", align="right")
    mar = features.mar
    y = R_POSE[1] + 62 + 3 * 26
    _bar(canvas, g, bar_x1, y - 7, bar_x2, y - 2, min(1.0, float(mar.opening_ratio) / 3.0),
         AMBER if mar.is_yawn_in_progress else GREEN)
    _t(canvas, g, f"{mar.mar:.2f}", R_POSE[2] - 16, y, 15, TEXT, "semibold", align="right")


def _draw_blinks(canvas, g: _Geo, frame_res, limits) -> None:
    features = frame_res.features
    metrics = frame_res.assessment.temporal_metrics
    r = R_BLINKS
    prolonged = metrics.prolonged_only_count_60s
    blink_text = f"{metrics.blink_count_60s}" + (f"  ·  {prolonged} long" if prolonged else "")
    _row(canvas, g, r, r[1] + 30, "Blinks  ·  60 s", blink_text, AMBER if prolonged else TEXT)
    mean_ms = metrics.mean_blink_duration_excl_microsleep_ms_60s
    if mean_ms is None:
        mean_ms = metrics.mean_blink_duration_ms_60s
    if metrics.blink_count_60s > 0:
        slow = limits is not None and mean_ms >= limits.prolonged_blink_ms
        avg_text = f"{mean_ms:.0f}" + (f" / {limits.prolonged_blink_ms:.0f} ms" if limits is not None else " ms")
        _row(canvas, g, r, r[1] + 58, "Avg blink", avg_text, AMBER if slow else TEXT)
    else:
        _row(canvas, g, r, r[1] + 58, "Avg blink", "--", DIM)
    yawning = features is not None and features.has_face and features.mar.is_yawn_in_progress
    total_yawns = features.mar.total_yawn_count if features is not None else 0
    if yawning:
        yawn_text, yawn_color = f"YAWNING {metrics.active_yawn_duration_ms / 1000.0:.1f} s", AMBER
    else:
        yawn_text, yawn_color = f"{metrics.yawn_count_60s}  ·  total {total_yawns}", TEXT
    _row(canvas, g, r, r[1] + 86, "Yawns  ·  60 s", yawn_text, yawn_color)


def _draw_session_timeline(canvas, g: _Geo, state: "DashboardState") -> None:
    x1, x2 = g.x(R_TIMELINE[0] + 16), g.x(R_TIMELINE[2] - 16)
    band_y1, band_y2 = g.y(R_TIMELINE[1] + 38), g.y(R_TIMELINE[1] + 48)
    clock = state.session_clock_s()
    title_w = text_width("SESSION TIMELINE", "semibold", g.font(12.5))
    draw_text(canvas, f"   {format_mmss(clock)}", g.x(R_TIMELINE[0] + 16) + title_w, g.y(R_TIMELINE[1] + 24),
              g.font(12.5), DIM)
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
    _rounded(canvas, x1, band_y1, x2, band_y2, (band_y2 - band_y1) // 2, fill=LINE)
    if clock > 0 and state.severity_runs:
        width = x2 - x1
        for start_s, end_s, severity in state.severity_runs:
            sx = x1 + int(width * start_s / clock)
            ex = max(sx + 1, x1 + int(width * end_s / clock))
            cv2.rectangle(canvas, (sx, band_y1), (min(ex, x2), band_y2 - 1), SEVERITY_COLORS.get(int(severity), GREEN), -1)
        for mark_s, severity in state.alert_marks:
            mx = x1 + int(width * mark_s / clock)
            tri = np.array([(mx - g.n(5), band_y1 - g.n(9)), (mx + g.n(5), band_y1 - g.n(9)), (mx, band_y1 - g.n(2))],
                           dtype=np.int32)
            cv2.fillPoly(canvas, [tri], SEVERITY_COLORS.get(severity, AMBER), cv2.LINE_AA)
    draw_text(canvas, "0:00", x1, g.y(R_TIMELINE[3] - 8), g.font(11), DIM)
    draw_text(canvas, "now", x2, g.y(R_TIMELINE[3] - 8), g.font(11), DIM, "regular", "right")


def _draw_summary_values(canvas, g: _Geo, service, state: "DashboardState") -> None:
    get_aggregates = getattr(service, "get_session_aggregates", None)
    aggregates = get_aggregates() if callable(get_aggregates) else {}
    keys = ("attention_seconds", "warning_seconds", "critical_seconds", "degraded_seconds", "off_road_seconds")
    colors = (AMBER, ORANGE, RED, MUTED, CYAN)
    for index, (key, color) in enumerate(zip(keys, colors)):
        x1, y1, _, _ = _summary_rect(index)
        _t(canvas, g, format_mmss(float(aggregates.get(key, 0.0))), x1 + 16, y1 + 72, 32, color, "display")
    _t(canvas, g, f"{state.alerts_raised} raised this session", R_SUMMARY[2] - 16, R_SUMMARY[1] + 28, 12, DIM,
       align="right")
    x = RECENT_X1 + 16
    if not state.recent_alerts:
        _t(canvas, g, "None yet", x, R_SUMMARY[1] + 60, 14, DIM)
        return
    for index, alert in enumerate(list(state.recent_alerts)[:RECENT_ALERTS_MAX]):
        y = R_SUMMARY[1] + 54 + index * 22
        time_w = _t(canvas, g, format_mmss(alert.clock_s), x, y, 13.5, CYAN, "mono")
        draw_text(canvas, alert.label, g.x(x) + time_w + g.n(12), g.y(y), g.font(13.5), TEXT,
                  max_w=g.x(R_SUMMARY[2] - 16) - g.x(x) - time_w - g.n(12))


def _draw_diagnostics_values(canvas, g: _Geo, frame_res, service, source) -> None:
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
    _t(canvas, g, f"{ear_txt}    |    {kin_txt}    |    {shadow_txt}", R_SUMMARY[0] + 16, R_SUMMARY[1] + 54, 13,
       TEXT, "mono", max_w=width)
    _t(canvas, g, perf_txt, R_SUMMARY[0] + 16, R_SUMMARY[1] + 76, 13, MUTED, "mono", max_w=width)


def _draw_detailed_panels(g: _Geo, frame_res, service, source, options, state: "DashboardState", card: StatusCard,
                          limits: Optional[PresetLimits]) -> np.ndarray:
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
    _alert_edge(canvas, g, card)
    return canvas


def _draw_ear_trace(canvas, g: _Geo, frame_res, state: "DashboardState") -> None:
    """Every frame: restore the card from the base layer, then draw the latest EAR samples."""
    x1, y1, x2, y2 = g.r(R_EAR)
    canvas[y1:y2, x1:x2] = state._base_canvas[y1:y2, x1:x2]
    features = frame_res.features
    has_face = features is not None and features.has_face
    calibrated = bool(frame_res.calibrated_profile_id)
    if has_face:
        ear = features.ear
        _t(canvas, g, f"{ear.weighted_ear:.2f}", R_EAR[0] + 16, R_EAR[1] + 84, 44, RED if ear.is_closed else TEXT,
           "display")
        threshold = float(ear.closure_threshold)
        _t(canvas, g, f"thr {threshold:.2f}" if calibrated else "uncalibrated", R_EAR[2] - 16, R_EAR[1] + 28, 13,
           RED if calibrated else AMBER, "semibold", align="right")
        _t(canvas, g, f"L {ear.left_ear:.2f}", R_EAR[2] - 16, R_EAR[1] + 56, 13, MUTED, align="right")
        _t(canvas, g, f"R {ear.right_ear:.2f}", R_EAR[2] - 16, R_EAR[1] + 82, 13, MUTED, align="right")
    else:
        _t(canvas, g, "--", R_EAR[0] + 16, R_EAR[1] + 84, 44, DIM, "display")
        _t(canvas, g, "no face", R_EAR[2] - 16, R_EAR[1] + 56, 13, DIM, align="right")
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


# ---------------------------------------------------------------------------
# Camera tile (every frame) and its cached overlays
# ---------------------------------------------------------------------------

_CALIBRATION_CUES = {1: "LOOK STRAIGHT AHEAD", 2: "LOOK AT LEFT MIRROR", 3: "LOOK AT RIGHT MIRROR", 4: "LOOK AT DASHBOARD"}


@dataclass
class _Overlay:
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


def _source_label(source_id: object) -> str:
    """Short camera label: 'camera 0', or 'phone 127.0.0.1:8080' for a stream URL (no scheme/path)."""
    text = str(source_id or "").strip()
    prefix, _, rest = text.partition(":") if not text.lower().startswith(("http", "rtsp")) else ("", "", text)
    url = rest if "://" in rest else text
    if "://" in url:
        host = url.split("://", 1)[1].split("/", 1)[0].split("@")[-1]
        name = prefix if prefix and "/" not in prefix else "stream"
        return f"{name} {host}"
    return f"camera {truncate_middle(text, 24)}"


def _make_overlay(height: int, width: int, draw: Callable[[np.ndarray], None], base_alpha: float = 0.62) -> _Overlay:
    """Draw on a sentinel background; drawn pixels become opaque, the rest a translucent dark panel."""
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = _OVERLAY_KEY
    draw(image)
    untouched = (image == np.asarray(_OVERLAY_KEY, dtype=np.uint8)).all(axis=2, keepdims=True)
    image[untouched[..., 0]] = BG
    alpha = np.where(untouched, base_alpha, 1.0).astype(np.float32)
    return _Overlay(image, alpha)


def _composite(dst: np.ndarray, x: int, y: int, overlay: _Overlay) -> None:
    height, width = overlay.image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + width), min(dst.shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        return
    inv, pre = overlay.blend_terms()
    roi = dst[y0:y1, x0:x1]
    # OpenCV arithmetic: about 5x faster than the equivalent numpy broadcast.
    blended = cv2.multiply(roi, inv[y0 - y:y1 - y, x0 - x:x1 - x], dtype=cv2.CV_32F)
    cv2.add(blended, pre[y0 - y:y1 - y, x0 - x:x1 - x], dst=blended)
    roi[:] = blended.astype(np.uint8)


def _cached(state: "DashboardState", key: tuple, build: Callable[[], _Overlay]) -> _Overlay:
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


def _place_frame(tile: np.ndarray, frame: np.ndarray, cover: bool) -> Tuple[int, int, int, int]:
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
    tile[dy:dy + h, dx:dx + w] = scaled[sy:sy + h, sx:sx + w]
    return ox, oy, new_w, new_h


def _draw_video_tile(canvas, g: _Geo, rect, video_layer, frame_res, service, source, options, state, card, guide,
                     cover: bool = False, zone_band: bool = True) -> None:
    """
    Redrawn every frame. Overwrites the whole tile area, so it can draw into a reused canvas.

    ``zone_band`` draws the six-zone strip along the bottom (detailed view); without it the active
    zone is shown in the top band and messages sit under the top band (driver view, whose bottom
    edge is taken by the gauges).
    """
    x1, y1, x2, y2 = g.r(rect)
    tile_w, tile_h = x2 - x1, y2 - y1
    tile = canvas[y1:y2, x1:x2]
    ox, oy, scaled_w, scaled_h = _place_frame(tile, video_layer, cover)
    band_h = g.n(36)
    tone_color = TONE_COLORS.get(card.tone, MUTED)
    features = frame_res.features
    active_zone = features.head_pose.zone.value if features is not None and features.has_face else "UNKNOWN"

    # Top band: live source, tracking dots, camera rate (and the active zone when there is no zone band)
    mount = str(getattr(service, "camera_mount", "") or "").lower()
    mount_label = {"webcam": "webcam mount", "angled": "angled mount"}.get(mount, mount)
    left = f"{_source_label(source.source_id)}  ·  {mount_label}"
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

    def build_top() -> _Overlay:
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
        return _make_overlay(band_h, tile_w, draw, base_alpha=TOP_BAND_ALPHA)

    _composite(tile, 0, 0, _cached(state, ("top", g, tile_w, left, right, tracking), build_top))

    # Face brackets with the state tag, from the engine's face box
    if guide is not None and getattr(guide, "has_face", False) and features is not None and features.has_face:
        bx1, by1, bx2, by2 = guide.face_bbox_norm
        fx1, fy1 = ox + int(bx1 * scaled_w), oy + int(by1 * scaled_h)
        fx2, fy2 = ox + int(bx2 * scaled_w), oy + int(by2 * scaled_h)
        if fx2 - fx1 > 8 and fy2 - fy1 > 8:
            arm = int(0.22 * min(fx2 - fx1, fy2 - fy1))
            thick = max(2, g.n(3))
            for (cx, cy), (dx, dy) in (((fx1, fy1), (1, 1)), ((fx2, fy1), (-1, 1)),
                                       ((fx1, fy2), (1, -1)), ((fx2, fy2), (-1, -1))):
                cv2.line(tile, (cx, cy), (cx + dx * arm, cy), tone_color, thick, cv2.LINE_AA)
                cv2.line(tile, (cx, cy), (cx, cy + dy * arm), tone_color, thick, cv2.LINE_AA)
            tag_text = card.title.split()[0] if card.title else ""
            if tag_text:
                def build_tag() -> _Overlay:
                    size = g.font(12)
                    width = text_width(tag_text, "semibold", size) + g.n(16)
                    height = g.n(22)

                    def draw(img):
                        _rounded(img, 0, 0, width, height, g.n(5), fill=tone_color)
                        draw_text(img, tag_text, g.n(8), (height + cap_height("semibold", size)) // 2, size, BG, "semibold")
                    return _make_overlay(height, width, draw, base_alpha=0.0)
                tag = _cached(state, ("tag", g, tag_text, tone_color), build_tag)
                _composite(tile, fx1, fy1 - tag.image.shape[0] - g.n(6), tag)

    # Bottom band: the six engine zones, active one highlighted
    if zone_band:
        def build_zones() -> _Overlay:
            def draw(img):
                x = g.n(10)
                for zone in ZONE_ORDER:
                    is_active = zone == active_zone
                    color = (GREEN if zone == "CENTER" else CYAN) if is_active else DIM
                    x = _chip(img, g, x, (band_h - g.n(24)) // 2, zone.replace("_", " "), color, filled=is_active) + g.n(6)
            return _make_overlay(band_h, tile_w, draw)

        _composite(tile, 0, tile_h - band_h, _cached(state, ("zones", g, tile_w, active_zone), build_zones))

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

        def build_cal() -> _Overlay:
            def draw(img):
                x = _chip(img, g, g.n(12), g.n(8), f"STEP {step} / {total}", CYAN, filled=True) + g.n(10)
                x = _chip(img, g, x, g.n(8), cue, accent) + g.n(12)
                size = g.font(14)
                draw_text(img, text, x, g.n(8) + (g.n(24) + cap_height("regular", size)) // 2, size, TEXT,
                          max_w=tile_w - x - g.n(12))
                draw_text(img, feedback_text, g.n(12), g.n(54), g.font(13), accent, "semibold",
                          max_w=tile_w - g.n(24))
            return _make_overlay(height, tile_w, draw, base_alpha=0.72)

        _composite(tile, 0, above_y - height,
                   _cached(state, ("cal", g, tile_w, step, total, text, feedback_text, accent), build_cal))
        bar_y = y1 + above_y - g.n(9)
        _rounded(canvas, x1 + g.n(12), bar_y, x2 - g.n(12), bar_y + g.n(5), g.n(2), fill=LINE)
        fill_x = x1 + g.n(12) + int((tile_w - g.n(24)) * max(0.0, min(1.0, float(ratio))))
        if fill_x > x1 + g.n(14):
            _rounded(canvas, x1 + g.n(12), bar_y, fill_x, bar_y + g.n(5), g.n(2), fill=accent)
    else:
        message, accent = None, CYAN
        if options.calibration_banner:
            message = sanitize_ascii(options.calibration_banner)
            accent = RED if "FAILED" in message.upper() else GREEN
        elif options.audio_feedback_banner:
            message = sanitize_ascii(options.audio_feedback_banner)
            upper = message.upper()
            accent = AMBER if any(w in upper for w in ("MUTED", "NO AUDIO", "OFF", "RECALIBRATE", "NEEDS CALIBRATION")) else GREEN
        elif options.show_position_guide and guide is not None and getattr(guide, "primary_instruction", ""):
            message = sanitize_ascii(guide.primary_instruction)
            accent = GREEN if guide.is_optimal else AMBER
        if message:
            height = g.n(38)

            def build_msg() -> _Overlay:
                def draw(img):
                    cv2.rectangle(img, (0, 0), (g.n(4), height), accent, -1)
                    size = g.font(14)
                    draw_text(img, message, g.n(16), (height + cap_height("semibold", size)) // 2, size, TEXT,
                              "semibold", max_w=tile_w - g.n(28))
                return _make_overlay(height, tile_w, draw, base_alpha=0.72)

            message_y = above_y - height if zone_band else band_h + g.n(8)
            _composite(tile, 0, message_y, _cached(state, ("msg", g, tile_w, message, accent), build_msg))

    # No face: say so in the middle of the tile, so missing data never looks like zeros
    if features is not None and not features.has_face and calibration is None:
        lost_s = float(frame_res.assessment.temporal_metrics.face_lost_duration_ms) / 1000.0
        title = f"NO FACE  {lost_s:.1f} s"
        status = getattr(features.face_status, "value", str(features.face_status))

        def build_noface() -> _Overlay:
            width, height = g.n(380), g.n(96)

            def draw(img):
                _rounded(img, 0, 0, width, height, g.n(12), fill=PANEL, border=AMBER)
                draw_text(img, title, width // 2, g.n(48), g.font(30), AMBER, "display", "center")
                draw_text(img, f"tracking: {status}", width // 2, g.n(76), g.font(13), MUTED, "regular", "center")
            return _make_overlay(height, width, draw, base_alpha=0.0)

        card_overlay = _cached(state, ("noface", g, title, status), build_noface)
        ch, cw = card_overlay.image.shape[:2]
        _composite(tile, (tile_w - cw) // 2, (tile_h - ch) // 2 - g.n(10), card_overlay)


def _draw_help(canvas, g: _Geo, state: "DashboardState", hotkeys) -> None:
    """[H] panel listing every key, drawn over the whole view."""
    def build() -> _Overlay:
        rows = len(hotkeys)
        width, height = g.n(460), g.n(84 + rows * 30)

        def draw(img):
            _rounded(img, 0, 0, width, height, g.n(14), fill=PANEL, border=CYAN, thickness=max(1, g.n(1.5)))
            draw_text(img, "KEYBOARD", g.n(24), g.n(40), g.font(14), CYAN, "semibold")
            draw_text(img, "press H to close", width - g.n(24), g.n(40), g.font(12), DIM, "regular", "right")
            # Key caps sized to the widest key (e.g. SPACE), labels aligned after them.
            key_size = g.font(13)
            cap_w = max(g.n(34), max(text_width(key, "semibold", key_size) for key, _, _ in hotkeys) + g.n(16))
            label_x = g.n(24) + cap_w + g.n(16)
            for index, (key, label, _primary) in enumerate(hotkeys):
                y = g.n(78 + index * 30)
                _rounded(img, g.n(24), y - g.n(19), g.n(24) + cap_w, y + g.n(7), g.n(6), fill=PANEL_2, border=LINE)
                draw_text(img, key, g.n(24) + cap_w // 2, y, key_size, CYAN, "semibold", "center")
                draw_text(img, label, label_x, y, g.font(14), TEXT)
        return _make_overlay(height, width, draw, base_alpha=0.0)

    overlay = _cached(state, ("help", g, tuple(hotkeys)), build)
    oh, ow = overlay.image.shape[:2]
    _composite(canvas, (g.width - ow) // 2, (g.height - oh) // 2, overlay)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def _status_card_for(frame_res: Any, service: Any, limits: Optional[PresetLimits]) -> StatusCard:
    assessment = frame_res.assessment
    metrics = assessment.temporal_metrics
    features = frame_res.features
    alert_manager = getattr(service, "alert_manager", None)
    return resolve_status_card(
        operational_state=frame_res.operational_state,
        drowsiness_state=assessment.state,
        alert_state=frame_res.alert_state,
        is_recovering=bool(frame_res.is_recovering),
        active_reason=getattr(alert_manager, "active_reason", None) if alert_manager is not None else None,
        decision_reasons=assessment.decision.reasons,
        primary_reason_text=(
            assessment.primary_reason.message if assessment.primary_reason is not None else frame_res.active_reason_text
        ),
        calibration_progress=frame_res.calibration_progress,
        has_face=bool(features is not None and features.has_face),
        face_lost_ms=float(metrics.face_lost_duration_ms),
        face_lost_while_closed=bool(metrics.face_lost_while_closed),
        face_lost_after_head_drop=bool(metrics.face_lost_after_head_drop),
        recovery_ms=limits.recovery_ms.get(frame_res.alert_state) if limits is not None else None,
    )


def _prepare(frame_res: Any, options: Any, state: Optional[DashboardState], layout: str) -> Tuple[DashboardState, _Geo]:
    """Shared per-frame setup: history update, and cache reset when the window size or view changes."""
    state = state if state is not None else DashboardState()
    state.update(frame_res)
    geo = _Geo.for_size(getattr(options, "canvas_size", None))
    if state._geo != geo or state._layout != layout:
        state._geo = geo
        state._layout = layout
        state._base_canvas = None
        state._panels_canvas = None
        state._overlay_cache.clear()
        state._gauges = []
    return state, geo


def _redraw_key(card: StatusCard, frame_res: Any, options: Any) -> tuple:
    features = frame_res.features
    calibration = frame_res.calibration_progress
    return (
        card.title,
        card.tone,
        bool(features is not None and features.has_face),
        calibration[0] if calibration is not None else None,
        frame_res.calibrated_profile_id,
        options.hud_mode,
        options.show_position_guide,
        bool(options.recording_info and options.recording_info[0]),
    )


def render_dashboard_frame(
    video_layer: np.ndarray,
    frame_res: Any,
    service: Any,
    source: Any,
    options: Any,
    state: Optional[DashboardState] = None,
    guide: Any = None,
) -> np.ndarray:
    """
    Compose the detailed view for one processed frame.

    Args:
        video_layer: The camera frame with landmarks already drawn.
        frame_res: ``LocalMonitoringFrameResult`` for that frame.
        service: The ``LocalMonitoringService`` that produced it (read-only use).
        source: ``MonitorViewSourceInfo``.
        options: ``MonitorViewOptions`` (``canvas_size`` = window pixel size, if known).
        state: History and caches kept between frames. A throwaway one is used if omitted.
        guide: Optional ``CameraPositioningResult`` (face box for the reticle, guide hint).

    Returns:
        The image. It is reused by the next call with the same ``state``: show or save it now, or
        ``.copy()`` it to keep it.
    """
    state, geo = _prepare(frame_res, options, state, "detailed")
    limits = read_preset_limits(service)
    card = _status_card_for(frame_res, service, limits)
    redraw_key = _redraw_key(card, frame_res, options)
    if state.panels_need_redraw(redraw_key):
        state._panels_canvas = _draw_detailed_panels(geo, frame_res, service, source, options, state, card, limits)
        state._panels_key = redraw_key
        state._panels_ts_ms = state.last_ts_ms or 0.0

    # The camera tile and EAR card overwrite their whole areas every frame, so the cached panel
    # canvas is reused in place instead of copying the full canvas per frame.
    canvas = state._panels_canvas
    _draw_video_tile(canvas, geo, R_VIDEO, video_layer, frame_res, service, source, options, state, card, guide)
    _draw_ear_trace(canvas, geo, frame_res, state)
    if getattr(options, "show_help", False):
        canvas = canvas.copy()  # keep the help panel out of the reused panel canvas
        _draw_help(canvas, geo, state, getattr(options, "hotkeys", None) or LIVE_HOTKEYS)
    return canvas
