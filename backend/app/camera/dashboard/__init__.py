"""DriveGuard - Detailed full-window view (``render.render_dashboard_frame``)."""

from backend.app.camera.dashboard.render import render_dashboard_frame
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.theme import DASHBOARD_WINDOW_SIZE

__all__ = [
    "DASHBOARD_WINDOW_SIZE",
    "DashboardState",
    "render_dashboard_frame",
]
