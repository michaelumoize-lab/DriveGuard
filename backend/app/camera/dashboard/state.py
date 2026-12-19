"""
DriveGuard - History the display keeps between frames (EAR trace, timeline, recent alerts, caches).

Display only: nothing here is fed back to detection.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, List, Optional, Tuple

import numpy as np

from backend.app.alerts import AlertState
from backend.app.camera.dashboard.theme import (
    ALERT_MARKS_MAX,
    EAR_TRACE_S,
    PANEL_REFRESH_MS,
    RECENT_ALERTS_MAX,
    SEVERITY_RUNS_MAX,
)
from backend.app.camera.hud.drawing import sanitize_ascii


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
