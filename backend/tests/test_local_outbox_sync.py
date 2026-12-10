"""
DriveGuard — Loopback Outbox Sync, Ownership Isolation, Claiming & Security Tests.

Verifies:
1. Causal outbox ordering per session: SESSION_START -> ALERT (by timestamp_ms) -> SESSION_END.
2. Strict driverId filtering: another user's rows are never returned; unowned/default IDs rejected.
3. Unclaimed listing exposes ONLY basic session metadata (date, duration, status) — zero alert details.
4. Claiming assigns ownership ONLY to unowned sessions (sessions + alerts + outbox payloads) and
   NEVER steals already-owned sessions.
5. Outbox result handling: 200 -> SYNCED, 409 SESSION_SEALED -> DROPPED, 503 -> PENDING (attempts+1).
6. Loopback guard rejects non-loopback peers, proxy headers, external Origin/Host, and disabled flag
   on all 4 outbox routes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes.local_monitor import get_local_camera_controller
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.local_camera_controller import LocalCameraController
from backend.app.services.local_db import LocalDB
from backend.app.services.profile_store import ProfileStore


def _make_isolated_controller(tmp_path: Path) -> tuple[LocalDB, LocalCameraController]:
    db = LocalDB(db_path=tmp_path / "outbox_routes.db")
    store = ProfileStore(storage_dir=tmp_path / "profiles")
    ctrl = LocalCameraController(db=db, store=store)
    return db, ctrl


def test_outbox_ordering_and_driver_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "LOCAL_CAMERA_API_ENABLED", True)
    db, ctrl = _make_isolated_controller(tmp_path)
    app.dependency_overrides[get_local_camera_controller] = lambda: ctrl

    try:
        # Session 1 for Alice (interleaved with Bob's session and an unowned launcher session)
        s_alice = db.create_session(driver_id="user_alice", camera_source="0")
        s_bob = db.create_session(driver_id="user_bob", camera_source="0")
        s_unowned = db.create_session(driver_id="driver_default", camera_source="0")

        # Insert out-of-order alert timestamps for Alice to verify timestamp_ms ordering
        db.record_alert(
            event_id="evt_alice_late",
            session_id=s_alice["session_id"],
            session_code=s_alice["session_code"],
            driver_id="user_alice",
            severity="CRITICAL",
            new_state="CRITICAL",
            timestamp_ms=1733900200000,
            risk_score=0.9,
            ear_value=0.14,
            perclos_pct=28.0,
            pose_zone="CENTER",
            reasons=["SUSTAINED_EYE_CLOSURE"],
        )
        db.record_alert(
            event_id="evt_alice_early",
            session_id=s_alice["session_id"],
            session_code=s_alice["session_code"],
            driver_id="user_alice",
            severity="WARNING",
            new_state="WARNING",
            timestamp_ms=1733900100000,
            risk_score=0.6,
            ear_value=0.19,
            perclos_pct=17.0,
            pose_zone="CENTER",
            reasons=["PERCLOS_ELEVATED"],
        )
        db.record_alert(
            event_id="evt_bob_1",
            session_id=s_bob["session_id"],
            session_code=s_bob["session_code"],
            driver_id="user_bob",
            severity="WARNING",
            new_state="WARNING",
            timestamp_ms=1733900150000,
            risk_score=0.6,
            ear_value=0.18,
            perclos_pct=18.0,
            pose_zone="CENTER",
            reasons=["PERCLOS_ELEVATED"],
        )
        db.end_session(
            s_alice["session_id"],
            duration_seconds=120,
            total_frames=1200,
            normal_frames_count=1000,
            attention_seconds=10.0,
            warning_seconds=5.0,
            critical_seconds=2.0,
            degraded_seconds=1.0,
            yawn_count=2,
            off_road_seconds=4.5,
            avg_quality_score=0.92,
        )
        db.end_session(s_bob["session_id"], duration_seconds=60)
        db.end_session(s_unowned["session_id"], duration_seconds=45)

        client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))

        # Alice gets ONLY her rows in strict causal order: START -> early ALERT -> late ALERT -> END
        res_alice = client.get(
            "/api/v1/local/outbox",
            params={"driverId": "user_alice", "limit": 100},
            headers={"Origin": "http://localhost:3000"},
        )
        assert res_alice.status_code == 200
        body = res_alice.json()
        assert body["driverId"] == "user_alice"
        assert body["count"] == 4
        items = body["items"]
        assert [i["entityType"] for i in items] == [
            "SESSION_START",
            "ALERT",
            "ALERT",
            "SESSION_END",
        ]
        assert [i["entityId"] for i in items] == [
            s_alice["session_id"],
            "evt_alice_early",
            "evt_alice_late",
            s_alice["session_id"],
        ]
        assert all(i["driverId"] == "user_alice" for i in items)
        assert items[-1]["payload"]["yawnCount"] == 2
        assert items[-1]["payload"]["driverId"] == "user_alice"

        # Unowned placeholder driverId is rejected (never auto-uploaded)
        res_default = client.get(
            "/api/v1/local/outbox",
            params={"driverId": "driver_default"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert res_default.status_code == 400
    finally:
        app.dependency_overrides.pop(get_local_camera_controller, None)
        db.close()


def test_unclaimed_listing_hides_alert_details_and_claim_never_steals_owned_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "LOCAL_CAMERA_API_ENABLED", True)
    db, ctrl = _make_isolated_controller(tmp_path)
    app.dependency_overrides[get_local_camera_controller] = lambda: ctrl

    try:
        s_unowned = db.create_session(driver_id="driver_default", camera_source="0")
        db.record_alert(
            event_id="evt_unowned_secret",
            session_id=s_unowned["session_id"],
            session_code=s_unowned["session_code"],
            driver_id="driver_default",
            severity="CRITICAL",
            new_state="CRITICAL",
            timestamp_ms=1733900300000,
            risk_score=0.95,
            ear_value=0.11,
            perclos_pct=31.0,
            pose_zone="DASHBOARD",
            reasons=["NODDING_MICROSLEEP"],
        )
        db.end_session(s_unowned["session_id"], duration_seconds=95)

        s_bob = db.create_session(driver_id="user_bob", camera_source="0")
        db.end_session(s_bob["session_id"], duration_seconds=75)

        client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))

        # 1. /outbox/unclaimed exposes ONLY basic info of unowned sessions, zero alert details
        res_unclaimed = client.get(
            "/api/v1/local/outbox/unclaimed",
            headers={"Origin": "http://localhost:3000"},
        )
        assert res_unclaimed.status_code == 200
        ubody = res_unclaimed.json()
        assert ubody["count"] == 1
        assert len(ubody["sessions"]) == 1
        row = ubody["sessions"][0]
        assert row["sessionId"] == s_unowned["session_id"]
        assert row["durationSeconds"] == 95
        assert "startedAt" in row
        serialized = str(ubody)
        assert "NODDING_MICROSLEEP" not in serialized
        assert "evt_unowned_secret" not in serialized
        assert s_bob["session_id"] not in serialized

        # 2. Alice attempts to claim BOTH the unowned session AND Bob's owned session
        res_claim = client.post(
            "/api/v1/local/outbox/claim",
            json={
                "driverId": "user_alice",
                "sessionIds": [s_unowned["session_id"], s_bob["session_id"]],
            },
            headers={"Origin": "http://localhost:3000"},
        )
        assert res_claim.status_code == 200
        cbody = res_claim.json()
        assert cbody["claimedSessionIds"] == [s_unowned["session_id"]]
        assert cbody["skippedSessionIds"] == [s_bob["session_id"]]
        assert cbody["claimedCount"] == 1

        # Bob's session MUST remain owned by Bob
        bob_session = db.get_session(s_bob["session_id"])
        assert bob_session is not None
        assert bob_session["driver_id"] == "user_bob"

        # Claimed session, alert, and outbox rows now belong to Alice
        claimed_session = db.get_session(s_unowned["session_id"])
        assert claimed_session is not None
        assert claimed_session["driver_id"] == "user_alice"
        claimed_alerts = db.list_session_alerts(s_unowned["session_id"])
        assert claimed_alerts[0]["driver_id"] == "user_alice"

        alice_outbox = client.get(
            "/api/v1/local/outbox",
            params={"driverId": "user_alice"},
            headers={"Origin": "http://localhost:3000"},
        ).json()
        assert alice_outbox["count"] == 3
        assert all(i["driverId"] == "user_alice" for i in alice_outbox["items"])

        # Unclaimed list is now empty
        res_unclaimed_after = client.get(
            "/api/v1/local/outbox/unclaimed",
            headers={"Origin": "http://localhost:3000"},
        ).json()
        assert res_unclaimed_after["count"] == 0
    finally:
        app.dependency_overrides.pop(get_local_camera_controller, None)
        db.close()


def test_outbox_result_endpoint_handles_synced_409_sealed_and_5xx_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "LOCAL_CAMERA_API_ENABLED", True)
    db, ctrl = _make_isolated_controller(tmp_path)
    app.dependency_overrides[get_local_camera_controller] = lambda: ctrl

    try:
        sess = db.create_session(driver_id="user_alice", camera_source="0")
        db.record_alert(
            event_id="evt_sealed",
            session_id=sess["session_id"],
            session_code=sess["session_code"],
            driver_id="user_alice",
            severity="WARNING",
            new_state="WARNING",
            timestamp_ms=1733900400000,
        )
        db.end_session(sess["session_id"], duration_seconds=30)

        client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))

        # 200 -> SYNCED
        r_start = client.post(
            "/api/v1/local/outbox/result",
            json={
                "entityType": "SESSION_START",
                "entityId": sess["session_id"],
                "httpStatus": 200,
            },
            headers={"Origin": "http://localhost:3000"},
        )
        assert r_start.status_code == 200
        assert r_start.json()["status"] == "SYNCED"

        # 409 SESSION_SEALED -> DROPPED permanently
        r_sealed = client.post(
            "/api/v1/local/outbox/result",
            json={
                "entityType": "ALERT",
                "entityId": "evt_sealed",
                "httpStatus": 409,
                "error": "SESSION_SEALED",
            },
            headers={"Origin": "http://localhost:3000"},
        )
        assert r_sealed.status_code == 200
        assert r_sealed.json()["status"] == "DROPPED"

        # 503 -> remains PENDING with attempts incremented
        r_end_fail = client.post(
            "/api/v1/local/outbox/result",
            json={
                "entityType": "SESSION_END",
                "entityId": sess["session_id"],
                "httpStatus": 503,
                "error": "Service Unavailable",
            },
            headers={"Origin": "http://localhost:3000"},
        )
        assert r_end_fail.status_code == 200
        assert r_end_fail.json()["status"] == "PENDING"

        remaining = client.get(
            "/api/v1/local/outbox",
            params={"driverId": "user_alice"},
            headers={"Origin": "http://localhost:3000"},
        ).json()
        assert remaining["count"] == 1
        assert remaining["items"][0]["entityType"] == "SESSION_END"
        assert remaining["items"][0]["attempts"] == 1
    finally:
        app.dependency_overrides.pop(get_local_camera_controller, None)
        db.close()


def test_outbox_routes_enforced_by_loopback_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    routes = [
        ("GET", "/api/v1/local/outbox?driverId=user_alice", None),
        (
            "POST",
            "/api/v1/local/outbox/result",
            {"entityType": "ALERT", "entityId": "evt_1", "httpStatus": 200},
        ),
        ("GET", "/api/v1/local/outbox/unclaimed", None),
        (
            "POST",
            "/api/v1/local/outbox/claim",
            {"driverId": "user_alice", "sessionIds": ["s1"]},
        ),
    ]

    # 1. Blocked when LOCAL_CAMERA_API_ENABLED=False
    monkeypatch.setattr(settings, "LOCAL_CAMERA_API_ENABLED", False)
    local_client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
    for method, url, payload in routes:
        res = local_client.request(method, url, json=payload)
        assert res.status_code == 403, f"Expected 403 when disabled for {method} {url}"

    # 2. Blocked from non-loopback peer IP even when enabled
    monkeypatch.setattr(settings, "LOCAL_CAMERA_API_ENABLED", True)
    remote_client = TestClient(app, base_url="http://127.0.0.1:8000", client=("203.0.113.55", 50000))
    for method, url, payload in routes:
        res = remote_client.request(method, url, json=payload)
        assert res.status_code == 403, f"Expected 403 from non-loopback peer for {method} {url}"

    # 3. Blocked with X-Forwarded-For proxy header or non-loopback Origin
    for method, url, payload in routes:
        res_xff = local_client.request(
            method, url, json=payload, headers={"X-Forwarded-For": "127.0.0.1"}
        )
        assert res_xff.status_code == 403
        res_origin = local_client.request(
            method, url, json=payload, headers={"Origin": "https://evil.example.com"}
        )
        assert res_origin.status_code == 403
