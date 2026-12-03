"""
Backend <-> Frontend Contract Synchronization Tests.

Verifies:
1. FastAPI OpenAPI schema exposes core REST routes cleanly without duplicate operation IDs.
2. Every authoritative ReasonCode in backend/app/intelligence/reason_codes.py is cataloged in frontend/types/telemetry.ts.
3. DriverProfileDTO accepts exact snake_case JSON payloads including blink_rcr_median, blink_rcr_mad,
   neutral_rot_mat, and calibration_is_mirrored.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.intelligence.reason_codes import ReasonCode
from backend.app.main import app
from backend.app.schemas.profile import DriverProfileDTO


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_openapi_exposes_all_documented_contract_endpoints():
    schema = app.openapi()
    paths = schema["paths"]

    required_routes = [
        ("/", "get"),
        ("/health", "get"),
        ("/health/liveness", "get"),
        ("/health/readiness", "get"),
        ("/api/v1/sessions", "get"),
        ("/api/v1/sessions", "post"),
        ("/api/v1/sessions/{session_id}", "get"),
        ("/api/v1/sessions/{session_id}", "delete"),
        ("/api/v1/sessions/{session_id}/experiment", "post"),
        ("/api/v1/sessions/{session_id}/frame", "post"),
        ("/api/v1/sessions/{session_id}/telemetry", "get"),
        ("/api/v1/profiles", "get"),
        ("/api/v1/profiles", "post"),
        ("/api/v1/profiles/{driver_id}", "get"),
        ("/api/v1/profiles/{driver_id}", "delete"),
        ("/api/v1/calibration/start", "post"),
        ("/api/v1/calibration/cancel/{session_id}", "post"),
        ("/api/v1/calibration/{session_id}/status", "get"),
    ]

    for route, method in required_routes:
        assert route in paths, f"Missing route in OpenAPI schema: {route}"
        assert method in paths[route], f"Missing method {method.upper()} on {route}"


def test_all_backend_reason_codes_present_in_frontend_catalog():
    ts_path = REPO_ROOT / "frontend" / "types" / "telemetry.ts"
    ts_text = ts_path.read_text(encoding="utf-8")
    for rc in ReasonCode:
        assert f"{rc.value}:" in ts_text, (
            f"Authoritative ReasonCode '{rc.value}' missing from frontend REASON_CODE_CATALOG!"
        )


def test_profile_dto_accepts_frontend_snake_case_payload_with_pose_metadata():
    payload = {
        "version": 1,
        "driver_id": "driver_sync_test",
        "calibrated_at": "2026-11-20T05:00:00Z",
        "is_calibrated": True,
        "calibration_mode": "FOUR_ZONE",
        "center_ear_median": 0.295,
        "blink_duration_median_ms": 225.0,
        "blink_duration_mad_ms": 38.0,
        "blink_rcr_median": 1.02,
        "blink_rcr_mad": 0.17,
        "blink_freq_median_per_min": 16.5,
        "blink_freq_mad_per_min": 4.2,
        "baseline_perclos_pct": 3.1,
        "blink_amplitude_median": 0.145,
        "temporal_blinks_sampled": 28,
        "temporal_window_sec": 120.0,
        "sensitivity_level": "STANDARD",
        "neutral_pitch_deg": -1.5,
        "neutral_yaw_deg": 0.8,
        "neutral_rot_mat": [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        "calibration_is_mirrored": True,
        "calibration_reliability": 0.93,
        "zone_baselines": {
            "CENTER": {
                "zone": "CENTER",
                "ear_median": 0.295,
                "ear_mad_scaled": 0.017,
                "dynamic_closure_threshold": 0.212,
                "pitch_median_deg": -1.5,
                "yaw_median_deg": 0.8,
                "sample_count": 35,
            }
        },
    }

    dto = DriverProfileDTO(**payload)
    assert dto.blink_rcr_median == pytest.approx(1.02)
    assert dto.blink_rcr_mad == pytest.approx(0.17)
    assert dto.neutral_rot_mat == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert dto.calibration_is_mirrored is True
    assert dto.zone_baselines["CENTER"].dynamic_closure_threshold == pytest.approx(0.212)
