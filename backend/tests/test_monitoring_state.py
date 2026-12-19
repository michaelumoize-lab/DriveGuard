"""E2 / G2 / H3: one display status, lazy research model, and dashboard-only local API access."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.alerts.alert_state import AlertState, AlertTransition, resolve_monitoring_state
from backend.app.alerts.event_logger import AlertEventLogger
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.local_monitoring_service import LocalMonitoringService, SessionAggregateAccumulator

STATUS_PATH = "/api/v1/local/status"


@pytest.mark.parametrize(
    ("operational", "drowsiness", "alert", "expected"),
    [
        ("MONITORING_ACTIVE", "NORMAL", AlertState.NORMAL, "NORMAL"),
        ("MONITORING_ACTIVE", "INSUFFICIENT_DATA", AlertState.NORMAL, "MONITORING_UNAVAILABLE"),
        ("DEGRADED", "NORMAL", AlertState.NORMAL, "MONITORING_UNAVAILABLE"),
        ("DEGRADED", "INSUFFICIENT_DATA", AlertState.CRITICAL, "CRITICAL"),
        ("CALIBRATING", "INSUFFICIENT_DATA", AlertState.NORMAL, "MONITORING_UNAVAILABLE"),
        ("CALIBRATION_REQUIRED", "NORMAL", AlertState.NORMAL, "MONITORING_UNAVAILABLE"),
        ("ERROR", "NORMAL", AlertState.CRITICAL, "MONITORING_UNAVAILABLE"),
    ],
)
def test_normal_is_only_shown_when_the_driver_can_be_judged(
    operational: str, drowsiness: str, alert: AlertState, expected: str
) -> None:
    assert resolve_monitoring_state(operational, drowsiness, alert) == expected


def test_alert_time_is_counted_while_the_camera_is_degraded() -> None:
    aggregates = SessionAggregateAccumulator()
    for ts_ms, state, alert in (
        (0.0, "CRITICAL_WARNING", "CRITICAL"),
        (500.0, "CRITICAL_WARNING", "CRITICAL"),
        (1000.0, "NORMAL", "NORMAL"),
    ):
        aggregates.update(
            timestamp_ms=ts_ms,
            operational_state="DEGRADED",
            drowsiness_state=state,
            alert_state=alert,
            pose_zone="CENTER",
            head_pose_valid=True,
            has_face=True,
            total_yawn_count=0,
            quality_score=1.0,
        )
    snapshot = aggregates.snapshot()
    assert snapshot["critical_seconds"] == 0.5
    assert snapshot["degraded_seconds"] == 0.5


def test_alerts_are_logged_when_sound_is_off(tmp_path: Path) -> None:
    event_logger = AlertEventLogger(log_file=tmp_path / "alerts.jsonl")
    service = LocalMonitoringService(
        enable_landmarker=False, enable_audio=False, event_logger=event_logger, auto_load_profile=False
    )
    try:
        assert service.alert_dispatcher is not None
        service.alert_dispatcher.dispatch(
            AlertTransition(
                timestamp_ms=1000.0,
                previous_state=AlertState.NORMAL,
                new_state=AlertState.CRITICAL,
                severity=AlertState.CRITICAL.severity,
                alert_active=True,
            ),
            current_state=AlertState.CRITICAL,
            timestamp_ms=1000.0,
        )
        assert [entry.new_state for entry in event_logger.get_recent_entries()] == ["CRITICAL"]
        assert service.alert_dispatcher.is_audio_available is False
    finally:
        service.close()


def test_research_eye_model_starts_only_when_switched_on() -> None:
    service = LocalMonitoringService(
        enable_landmarker=False, enable_audio=False, enable_event_logging=False, auto_load_profile=False
    )
    try:
        assert service.shadow_worker is None
        assert service.toggle_shadow() is True
        assert service.shadow_worker is not None and service.shadow_worker.is_running
        assert service.toggle_shadow() is False
    finally:
        service.close()


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, 200),
        ({"Origin": "http://localhost:3000"}, 200),
        ({"Origin": "http://127.0.0.1:8000"}, 200),
        ({"Referer": "http://localhost:3000/dashboard/live"}, 200),
        ({"Origin": "http://localhost:4444"}, 403),
        ({"Origin": "null"}, 403),
        ({"Referer": "https://evil.example.com/"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Sec-Fetch-Site": "cross-site", "Referer": "http://localhost:3000/"}, 200),
    ],
)
def test_local_api_only_accepts_the_dashboard(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], expected: int
) -> None:
    monkeypatch.setattr(settings, "LOCAL_CAMERA_API_ENABLED", True)
    client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
    assert client.get(STATUS_PATH, headers=headers).status_code == expected
