"""
DriveGuard - Detailed view: layout grid, display constants and colours.

Layouts are designed on a 1600x900 grid and scaled to the window.
"""

from __future__ import annotations

from typing import Tuple

from backend.app.alerts import AlertState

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
