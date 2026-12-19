"""
DriveGuard — Phase 4A Tests for SQLite LocalDB & Versioned Python ProfileStore.

Verifies:
- SQLite WAL sessions & idempotent alerts persist cleanly across LocalDB restarts
- Duplicate event_id does not duplicate rows or inflate warning/critical alert counters
- Outbox preserves causal order (SESSION_START -> ALERT -> SESSION_END) and sync state updates
- ProfileStore computes deterministic content_hash, increments profile_version, archives
  superseded JSON files into history/, and reconciles PYTHON profiles while rejecting BROWSER
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.app.schemas.profile import DriverProfileDTO, ZoneBaselineDTO
from backend.app.services.local_db import LocalDB
from backend.app.services.profile_store import ProfileStore, compute_profile_content_hash


def _make_python_profile(
    driver_id: str = "driver_local_test",
    center_ear: float = 0.31,
    version: int = 1,
    calibrated_at: str = "2026-11-24T12:00:00Z",
    engine_type: str = "PYTHON",
) -> DriverProfileDTO:
    return DriverProfileDTO(
        driver_id=driver_id,
        engine_type=engine_type,
        profile_version=version,
        is_calibrated=True,
        calibration_mode="FOUR_ZONE",
        calibrated_at=calibrated_at,
        center_ear_median=center_ear,
        zone_baselines={
            "CENTER": ZoneBaselineDTO(
                zone="CENTER",
                ear_median=center_ear,
                ear_mad_scaled=0.015,
                dynamic_closure_threshold=0.20,
                pitch_median_deg=0.0,
                yaw_median_deg=0.0,
                sample_count=40,
            )
        },
    )


def test_local_db_persists_across_restart_and_enforces_alert_idempotency(tmp_path: Path) -> None:
    db_file = tmp_path / "driveguard_local.db"
    db = LocalDB(db_path=db_file)

    session = db.create_session(
        driver_id="driver_sqlite",
        camera_source="0",
        engine_type="PYTHON",
        profile_uuid="uuid-1",
        profile_version=2,
    )
    sid = session["session_id"]
    scode = session["session_code"]
    assert scode.startswith("DRV-PY-")
    assert session["status"] == "ACTIVE"

    inserted1, a1 = db.record_alert(
        event_id="evt_idemp_001",
        session_id=sid,
        session_code=scode,
        driver_id="driver_sqlite",
        severity="CRITICAL",
        previous_state="WARNING",
        new_state="CRITICAL",
        risk_score=0.92,
        ear_value=0.14,
        perclos_pct=27.5,
        pose_zone="CENTER",
        reasons=["SUSTAINED_EYE_CLOSURE"],
        timestamp_ms=1732400000000,
    )
    assert inserted1 is True
    assert a1["event_id"] == "evt_idemp_001"
    assert a1["reasons"] == ["SUSTAINED_EYE_CLOSURE"]

    # Duplicate event_id MUST NOT duplicate rows or inflate critical_alerts_count
    inserted2, a2 = db.record_alert(
        event_id="evt_idemp_001",
        session_id=sid,
        session_code=scode,
        driver_id="driver_sqlite",
        severity="CRITICAL",
        previous_state="WARNING",
        new_state="CRITICAL",
        risk_score=0.92,
        ear_value=0.14,
        perclos_pct=27.5,
        pose_zone="CENTER",
        reasons=["SUSTAINED_EYE_CLOSURE"],
        timestamp_ms=1732400000000,
    )
    assert inserted2 is False
    assert a2["event_id"] == "evt_idemp_001"

    ended = db.end_session(
        sid,
        duration_seconds=35,
        total_frames=520,
        normal_frames_count=490,
        average_fps=14.8,
        average_latency_ms=11.2,
        average_perclos_pct=9.4,
        max_perclos_pct=27.5,
        total_blinks=11,
        average_blink_rate=18.9,
        mirror_suppressions=2,
    )
    assert ended is not None
    assert ended["status"] == "COMPLETED"
    assert ended["critical_alerts_count"] == 1
    assert ended["warning_alerts_count"] == 0
    db.close()

    # Reopen fresh LocalDB instance against same SQLite file to prove crash/restart durability
    db_reopened = LocalDB(db_path=db_file)
    try:
        sessions = db_reopened.list_sessions(driver_id="driver_sqlite")
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == sid
        assert sessions[0]["duration_seconds"] == 35
        assert sessions[0]["critical_alerts_count"] == 1

        alerts = db_reopened.list_session_alerts(sid)
        assert len(alerts) == 1
        assert alerts[0]["event_id"] == "evt_idemp_001"

        outbox = db_reopened.list_pending_outbox()
        assert [o["entity_type"] for o in outbox] == ["SESSION_START", "ALERT", "SESSION_END"]

        assert db_reopened.mark_outbox_synced("ALERT", "evt_idemp_001") is True
        assert db_reopened.mark_outbox_synced("SESSION_END", sid) is True
        reloaded_session = db_reopened.get_session(sid)
        assert reloaded_session is not None
        assert reloaded_session["sync_status"] == "SYNCED"
    finally:
        db_reopened.close()


def test_profile_store_versioning_archival_and_reconciliation(tmp_path: Path) -> None:
    store = ProfileStore(storage_dir=tmp_path / "profiles")

    p1 = _make_python_profile("driver_ver", center_ear=0.31, version=1, calibrated_at="2026-11-24T10:00:00Z")
    saved1 = store.save_profile(p1)
    assert saved1.engine_type == "PYTHON"
    assert saved1.profile_uuid is not None
    assert saved1.content_hash == compute_profile_content_hash(p1)
    assert saved1.profile_version == 1

    # Save modified profile -> version auto-increments and previous JSON archived in history/
    p2 = _make_python_profile("driver_ver", center_ear=0.29, version=1, calibrated_at="2026-11-24T11:00:00Z")
    saved2 = store.save_profile(p2)
    assert saved2.profile_version == 2
    assert saved2.content_hash != saved1.content_hash
    history_files = list((tmp_path / "profiles" / "history").glob("driver_ver_v1_*.json"))
    assert len(history_files) == 1

    # Reject non-PYTHON reconciliation strictly
    browser_profile = _make_python_profile("driver_ver", center_ear=0.33, version=5, engine_type="BROWSER")
    with pytest.raises(ValueError, match="non-PYTHON"):
        store.reconcile_profile("driver_ver", browser_profile)

    # Reconcile newer remote PYTHON profile -> adopts remote and archives superseded local
    remote_newer = _make_python_profile("driver_ver", center_ear=0.33, version=4, calibrated_at="2026-11-24T13:00:00Z")
    rec = store.reconcile_profile("driver_ver", remote_newer)
    assert rec["action"] == "CONFLICT_RESOLVED_REMOTE_NEWER"
    assert rec["archived_previous"] is True
    assert rec["profile"].center_ear_median == pytest.approx(0.33)
    assert rec["profile"].sync_state == "SYNCED"

    # Reconciling identical profile again -> UNCHANGED
    rec_same = store.reconcile_profile("driver_ver", remote_newer)
    assert rec_same["action"] == "UNCHANGED"


def test_local_db_migrates_legacy_sessions_and_persists_phase1_aggregates_in_outbox(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_local.db"

    # Simulate a pre-Phase-1 SQLite database without the 7 new report aggregate columns
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            """
            CREATE TABLE local_sessions (
                session_id TEXT PRIMARY KEY,
                session_code TEXT UNIQUE NOT NULL,
                driver_id TEXT NOT NULL,
                engine_type TEXT NOT NULL DEFAULT 'PYTHON',
                camera_source TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                started_at TEXT NOT NULL,
                ended_at TEXT,
                duration_seconds INTEGER NOT NULL DEFAULT 0,
                total_frames INTEGER NOT NULL DEFAULT 0,
                normal_frames_count INTEGER NOT NULL DEFAULT 0,
                average_fps REAL NOT NULL DEFAULT 0.0,
                average_latency_ms REAL NOT NULL DEFAULT 0.0,
                average_perclos_pct REAL NOT NULL DEFAULT 0.0,
                max_perclos_pct REAL NOT NULL DEFAULT 0.0,
                total_blinks INTEGER NOT NULL DEFAULT 0,
                average_blink_rate REAL NOT NULL DEFAULT 0.0,
                warning_alerts_count INTEGER NOT NULL DEFAULT 0,
                critical_alerts_count INTEGER NOT NULL DEFAULT 0,
                mirror_suppressions INTEGER NOT NULL DEFAULT 0,
                profile_uuid TEXT,
                profile_version INTEGER,
                sync_status TEXT NOT NULL DEFAULT 'LOCAL_ONLY'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO local_sessions (
                session_id, session_code, driver_id, engine_type, camera_source,
                status, started_at, duration_seconds
            ) VALUES ('legacy-1', 'DRV-PY-LEGACY-1', 'driver_old', 'PYTHON', '0', 'COMPLETED', '2026-11-01T00:00:00Z', 42);
            """
        )
        conn.commit()
    finally:
        conn.close()

    # Opening LocalDB must safely ALTER TABLE to add nullable columns while keeping legacy row intact
    db = LocalDB(db_path=db_file)
    try:
        legacy = db.get_session("legacy-1")
        assert legacy is not None
        assert legacy["duration_seconds"] == 42
        assert legacy["attention_seconds"] is None
        assert legacy["warning_seconds"] is None
        assert legacy["critical_seconds"] is None
        assert legacy["degraded_seconds"] is None
        assert legacy["yawn_count"] is None
        assert legacy["off_road_seconds"] is None
        assert legacy["avg_quality_score"] is None

        created = db.create_session(driver_id="driver_agg", camera_source="0")
        sid = created["session_id"]

        ended = db.end_session(
            sid,
            duration_seconds=60,
            total_frames=600,
            normal_frames_count=420,
            average_fps=10.0,
            average_latency_ms=14.5,
            average_perclos_pct=8.2,
            max_perclos_pct=24.0,
            total_blinks=14,
            average_blink_rate=14.0,
            mirror_suppressions=3,
            attention_seconds=6.5,
            warning_seconds=4.25,
            critical_seconds=2.1,
            degraded_seconds=1.5,
            yawn_count=2,
            off_road_seconds=5.75,
            avg_quality_score=0.9125,
        )
        assert ended is not None
        assert ended["attention_seconds"] == pytest.approx(6.5)
        assert ended["warning_seconds"] == pytest.approx(4.25)
        assert ended["critical_seconds"] == pytest.approx(2.1)
        assert ended["degraded_seconds"] == pytest.approx(1.5)
        assert ended["yawn_count"] == 2
        assert ended["off_road_seconds"] == pytest.approx(5.75)
        assert ended["avg_quality_score"] == pytest.approx(0.912, abs=0.001)

        outbox = db.list_pending_outbox()
        end_items = [o for o in outbox if o["entity_type"] == "SESSION_END" and o["entity_id"] == sid]
        assert len(end_items) == 1
        payload = end_items[0]["payload"]
        assert payload["attentionSeconds"] == pytest.approx(6.5)
        assert payload["warningSeconds"] == pytest.approx(4.25)
        assert payload["criticalSeconds"] == pytest.approx(2.1)
        assert payload["degradedSeconds"] == pytest.approx(1.5)
        assert payload["yawnCount"] == 2
        assert payload["offRoadSeconds"] == pytest.approx(5.75)
        assert payload["avgQualityScore"] == pytest.approx(0.912, abs=0.001)
    finally:
        db.close()


def test_session_aggregate_accumulator_matches_expected_buckets_and_dt_cap() -> None:
    import backend.app.ai  # noqa: F401 — initialize package before local_monitoring_service
    from backend.app.services.local_monitoring_service import SessionAggregateAccumulator

    acc = SessionAggregateAccumulator()
    # Frame 0 (anchor ts=1000 -> dt=0)
    acc.update(
        timestamp_ms=1000.0,
        operational_state="MONITORING_ACTIVE",
        drowsiness_state="NORMAL",
        alert_state="NORMAL",
        pose_zone="CENTER",
        head_pose_valid=True,
        has_face=True,
        total_yawn_count=0,
        quality_score=1.0,
    )
    # +0.5s ATTENTION while looking at LEFT_MIRROR
    acc.update(
        timestamp_ms=1500.0,
        operational_state="MONITORING_ACTIVE",
        drowsiness_state="ATTENTION",
        alert_state="ATTENTION",
        pose_zone="LEFT_MIRROR",
        head_pose_valid=True,
        has_face=True,
        total_yawn_count=1,
        quality_score=0.8,
    )
    # +0.5s WARNING while looking at DASHBOARD
    acc.update(
        timestamp_ms=2000.0,
        operational_state="MONITORING_ACTIVE",
        drowsiness_state="DROWSINESS_WARNING",
        alert_state="WARNING",
        pose_zone="DASHBOARD",
        head_pose_valid=True,
        has_face=True,
        total_yawn_count=1,
        quality_score=0.9,
    )
    # +0.5s CRITICAL while CENTER
    acc.update(
        timestamp_ms=2500.0,
        operational_state="MONITORING_ACTIVE",
        drowsiness_state="CRITICAL_WARNING",
        alert_state="CRITICAL",
        pose_zone="CENTER",
        head_pose_valid=True,
        has_face=True,
        total_yawn_count=2,
        quality_score=0.7,
    )
    # +5.0s jump in DEGRADED -> capped at MAX_AGGREGATE_DT_SEC (2.0s), NOT counted as off-road
    acc.update(
        timestamp_ms=7500.0,
        operational_state="DEGRADED",
        drowsiness_state="INSUFFICIENT_DATA",
        alert_state="CRITICAL",
        pose_zone="LEFT_MIRROR",
        head_pose_valid=False,
        has_face=False,
        total_yawn_count=2,
        quality_score=0.1,
    )

    snap = acc.snapshot()
    assert snap["attention_seconds"] == pytest.approx(0.5)
    assert snap["warning_seconds"] == pytest.approx(0.5)
    assert snap["critical_seconds"] == pytest.approx(0.5)
    assert snap["degraded_seconds"] == pytest.approx(2.0)
    assert snap["yawn_count"] == 2
    assert snap["off_road_seconds"] == pytest.approx(1.0)
    assert snap["avg_quality_score"] == pytest.approx(0.7)


def test_local_db_outbox_drops_409_session_sealed_permanently_and_retries_5xx(tmp_path: Path) -> None:
    db_file = tmp_path / "outbox_sealed.db"
    db = LocalDB(db_path=db_file)
    try:
        sess = db.create_session(driver_id="driver_sealed", camera_source="0")
        sid = sess["session_id"]
        scode = sess["session_code"]

        db.record_alert(
            event_id="evt_sealed_drop",
            session_id=sid,
            session_code=scode,
            driver_id="driver_sealed",
            severity="WARNING",
            previous_state="NORMAL",
            new_state="WARNING",
            risk_score=0.65,
            ear_value=0.18,
            perclos_pct=19.0,
            pose_zone="CENTER",
            reasons=["PERCLOS_ELEVATED"],
            timestamp_ms=1733821320000,
        )
        db.record_alert(
            event_id="evt_retry_503",
            session_id=sid,
            session_code=scode,
            driver_id="driver_sealed",
            severity="CRITICAL",
            previous_state="WARNING",
            new_state="CRITICAL",
            risk_score=0.92,
            ear_value=0.12,
            perclos_pct=28.0,
            pose_zone="DASHBOARD",
            reasons=["SUSTAINED_EYE_CLOSURE"],
            timestamp_ms=1733821350000,
        )

        # 409 SESSION_SEALED must be treated as final (DROPPED) so it never retries forever
        status_sealed = db.record_outbox_http_result(
            "ALERT",
            "evt_sealed_drop",
            status_code=409,
            error_code="SESSION_SEALED",
        )
        assert status_sealed == "DROPPED"

        # 503 transient failure must stay PENDING with attempts incremented
        status_503 = db.record_outbox_http_result(
            "ALERT",
            "evt_retry_503",
            status_code=503,
            error_message="Service Unavailable",
        )
        assert status_503 == "PENDING"

        pending = db.list_pending_outbox()
        pending_alert_ids = [p["entity_id"] for p in pending if p["entity_type"] == "ALERT"]
        assert "evt_sealed_drop" not in pending_alert_ids
        assert "evt_retry_503" in pending_alert_ids
        retry_row = next(p for p in pending if p["entity_id"] == "evt_retry_503")
        assert retry_row["attempts"] == 1

        alerts = db.list_session_alerts(sid)
        by_id = {a["event_id"]: a for a in alerts}
        assert by_id["evt_sealed_drop"]["sync_status"] == "DROPPED"
        assert by_id["evt_retry_503"]["sync_status"] == "LOCAL_ONLY"
    finally:
        db.close()
