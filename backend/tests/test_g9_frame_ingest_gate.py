"""
G9 / G6 / G8 quick-fix regression tests.

- G9: remote camera-frame ingestion (REST + WebSocket) is refused unless
  REMOTE_FRAME_INGEST_ENABLED is set. conftest enables it for the other suites; here it is
  switched back off to check the shipped default.
- G6: zones back-filled from CENTER are flagged as estimated and reported.
- G8: risk_score is the normalised severity level on one shared scale.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from backend.app.ai.severity import (
    SEVERITY_SCORE_ATTENTION,
    SEVERITY_SCORE_CRITICAL,
    SEVERITY_SCORE_NORMAL,
    SEVERITY_SCORE_WARNING,
    severity_score_for_state,
)
from backend.app.alerts.alert_state import AlertState
from backend.app.core.auth import create_backend_access_token
from backend.app.core.config import Settings, settings
from backend.app.main import app


def _token(user_id: str) -> str:
    return create_backend_access_token(user_id=user_id, role="user", session_id=f"auth_{user_id}")


def test_frame_ingest_flag_defaults_off() -> None:
    assert Settings.model_fields["REMOTE_FRAME_INGEST_ENABLED"].default is False


def test_rest_frame_route_refused_when_flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "REMOTE_FRAME_INGEST_ENABLED", False)
    driver_id = f"g9_{uuid.uuid4().hex[:8]}"
    sess_id = f"sess_{uuid.uuid4().hex[:8]}"
    headers = {"Authorization": f"Bearer {_token(driver_id)}"}
    client = TestClient(app)
    assert (
        client.post("/api/v1/sessions", json={"session_id": sess_id, "driver_id": driver_id}, headers=headers).status_code
        == 200
    )
    try:
        r = client.post(f"/api/v1/sessions/{sess_id}/frame", content=b"\xff\xd8\xff", headers=headers)
        assert r.status_code == 403
        assert "REMOTE_FRAME_INGEST_ENABLED" in r.json()["detail"]
        # Unauthenticated callers are still rejected first.
        assert client.post(f"/api/v1/sessions/{sess_id}/frame", content=b"123").status_code == 401
    finally:
        client.delete(f"/api/v1/sessions/{sess_id}", headers=headers)


def test_websocket_frame_stream_refused_when_flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "REMOTE_FRAME_INGEST_ENABLED", False)
    driver_id = f"g9_{uuid.uuid4().hex[:8]}"
    client = TestClient(app)
    with client.websocket_connect(
        f"/ws/v1/session/g9_ws_{uuid.uuid4().hex[:6]}?driver_id={driver_id}&token={_token(driver_id)}"
    ) as ws:
        msg = ws.receive_json()
        assert msg["type"] == "FATAL_ERROR"
        assert "REMOTE_FRAME_INGEST_ENABLED" in msg["detail"]


def test_severity_scale_is_shared() -> None:
    assert severity_score_for_state(AlertState.NORMAL) == SEVERITY_SCORE_NORMAL == 0.0
    assert severity_score_for_state(AlertState.ATTENTION) == SEVERITY_SCORE_ATTENTION == 0.33
    assert severity_score_for_state(AlertState.WARNING) == SEVERITY_SCORE_WARNING == 0.67
    assert severity_score_for_state(AlertState.CRITICAL) == SEVERITY_SCORE_CRITICAL == 1.0
    assert severity_score_for_state("CRITICAL_WARNING") == 1.0
    assert severity_score_for_state(None) == 0.0


def test_zone_baseline_is_estimated_flag() -> None:
    from backend.app.ai.pdbp_models import ZoneBaseline

    measured = ZoneBaseline(zone="CENTER", ear_median=0.3, ear_mad_scaled=0.02, pitch_median_deg=0.0,
                            yaw_median_deg=0.0, sample_count=40)
    backfilled = ZoneBaseline(zone="DASHBOARD", ear_median=0.26, ear_mad_scaled=0.02, pitch_median_deg=-10.0,
                              yaw_median_deg=0.0, sample_count=0)
    assert measured.is_estimated is False
    assert backfilled.is_estimated is True


def test_skipped_zones_are_reported_as_estimated() -> None:
    """G6: a calibration with only CENTER measured must not be labelled as a 4-zone profile."""
    import numpy as np

    from backend.app.ai.pdbp_calibration import GuidedCalibrationSession

    session = GuidedCalibrationSession(step_duration_sec=1.0, existing_profile=None)
    session.start(timestamp_ms=0.0)
    rng = np.random.default_rng(1)
    t = 0.0
    while session._step_idx == 0 and t < 3000.0:
        t += 33.0
        session.ingest_frame(
            timestamp_ms=t, face_detected=True, geometric_reliability=0.95,
            ear_value=0.30 + rng.normal(0.0, 0.004), pitch_deg=0.0, yaw_deg=0.0,
            left_ear=0.30, right_ear=0.30,
        )
    profile = None
    for i in range(5):
        profile = session.skip_current_step(timestamp_ms=t + 100.0 * (i + 1)) or profile
        if profile is not None:
            break

    assert profile is not None
    assert profile.calibration_mode.startswith("CENTER_ONLY")
    assert profile.zone_baselines["CENTER"].is_estimated is False
    for zone in ("LEFT_MIRROR", "RIGHT_MIRROR", "DASHBOARD"):
        assert profile.zone_baselines[zone].is_estimated is True
    assert any(w.startswith("ESTIMATED_ZONES:") for w in session.quality_warnings)
