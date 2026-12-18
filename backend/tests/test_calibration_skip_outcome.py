"""
E4 regression: finishing calibration by skipping the last step must report its outcome.

Before the fix, `LocalMonitoringService.skip_calibration_step()` discarded the result of
`commit_and_activate_profile()`: a rejected profile cleared the session with no message,
and even an accepted one never produced a "calibration complete" frame for the UI.
"""

from __future__ import annotations

from pathlib import Path

from backend.app.services.local_monitoring_service import LocalMonitoringService
from backend.tests.test_end_to_end_authoritative_pipeline import _make_sharp_frame
from backend.tests.test_local_monitoring_service import _build_service, _lm_result


def _calibrate_normally(svc: LocalMonitoringService, frame) -> tuple:
    """Run the 4-zone calibration used by the contract test; return (completed profile, last ts)."""
    svc.start_calibration(timestamp_ms=2000.0, is_mirrored=True, four_zone_mode=True, step_duration_sec=5.0)
    svc.calibration_session.target_samples_per_zone = 22
    ts = 2000.0
    for idx, (y_deg, p_deg, e_val) in enumerate(
        [(0.0, 0.0, 0.30), (20.0, 0.0, 0.28), (-20.0, 0.0, 0.28), (0.0, -11.0, 0.27)]
    ):
        if idx > 0:
            ts += 2100.0
        for _ in range(26):
            ts += 40.0
            r = svc.process_frame(
                frame_bgr=frame,
                timestamp_ms=ts,
                frame_width=1280,
                frame_height=720,
                landmark_result_override=_lm_result(ts, ear=e_val, yaw_deg=y_deg, pitch_deg=p_deg),
            )
            if r.completed_calibration_profile is not None:
                return r.completed_calibration_profile, ts
    raise AssertionError("normal calibration did not complete")


def _next_frame(svc: LocalMonitoringService, frame, ts: float):
    return svc.process_frame(
        frame_bgr=frame,
        timestamp_ms=ts,
        frame_width=1280,
        frame_height=720,
        landmark_result_override=_lm_result(ts, ear=0.30),
    )


def test_rejected_profile_after_skip_is_reported_not_discarded(tmp_path: Path, monkeypatch) -> None:
    svc = _build_service(tmp_path, driver_id="skip_reject")
    frame = _make_sharp_frame()
    try:
        profile, ts = _calibrate_normally(svc, frame)

        svc.start_calibration(timestamp_ms=ts + 100.0, is_mirrored=True, four_zone_mode=True)
        monkeypatch.setattr(svc.calibration_session, "skip_current_step", lambda timestamp_ms=None: profile)
        monkeypatch.setattr(
            svc.feature_extractor,
            "validate_profile_feasibility",
            lambda _p: (False, "closure threshold above open-eye median"),
        )

        assert svc.skip_calibration_step() is None, "a rejected profile must not be returned as completed"
        assert svc.is_calibrating is False
        assert "closure threshold above open-eye median" in (svc.last_calibration_rejection_reason or "")

        res = _next_frame(svc, frame, ts + 200.0)
        assert res.calibration_rejection_reason is not None
        assert res.calibration_status_message.startswith("CALIBRATION FAILED")
        assert res.completed_calibration_profile is None

        # Reported once, not on every later frame.
        later = _next_frame(svc, frame, ts + 240.0)
        assert later.calibration_rejection_reason is None
        assert later.calibration_status_message is None
    finally:
        svc.close()


def test_accepted_profile_after_skip_reports_completion(tmp_path: Path, monkeypatch) -> None:
    svc = _build_service(tmp_path, driver_id="skip_accept")
    frame = _make_sharp_frame()
    try:
        profile, ts = _calibrate_normally(svc, frame)

        svc.start_calibration(timestamp_ms=ts + 100.0, is_mirrored=True, four_zone_mode=True)
        monkeypatch.setattr(svc.calibration_session, "skip_current_step", lambda timestamp_ms=None: profile)

        assert svc.skip_calibration_step() is profile
        assert svc.last_calibration_rejection_reason is None

        res = _next_frame(svc, frame, ts + 200.0)
        assert res.completed_calibration_profile is profile
        assert res.calibration_rejection_reason is None
        assert res.calibration_status_message is not None
        assert res.calibration_status_message.startswith(("CALIBRATION COMPLETE", "CALIBRATION SAVED"))
    finally:
        svc.close()
