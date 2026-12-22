"""
DriveGuard - Calibration fit check tests (backend/app/features/calibration_fit.py).

Verifies the advisory check on its own and inside the real LocalMonitoringService: what it reports,
which frames it ignores, when it restarts, and that it never changes an alert.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional

import pytest

from backend.app.alerts import AlertState
from backend.app.features.calibration_fit import (
    CalibrationFitChecker,
    CalibrationFitReason,
    CalibrationFitResult,
    CalibrationFitStatus,
    upper_quartile,
)
from backend.tests.test_end_to_end_authoritative_pipeline import _make_sharp_frame
from backend.tests.test_local_monitoring_service import _build_service, _lm_result
from scripts.run_camera_test import CALIBRATION_FIT_NOTICE, _LiveViewState, _update_fit_notice
from scripts.validation.cross_language_parity_harness import build_calibrated_profile

REFERENCE = (0.21, 0.285)  # closure limit, calibrated open-eye EAR


def _run(
    ears: List[float],
    interval_ms: float = 80.0,
    checker: Optional[CalibrationFitChecker] = None,
    start_ms: float = 0.0,
    is_usable: bool = True,
) -> CalibrationFitResult:
    checker = checker or CalibrationFitChecker()
    result = None
    for i, ear in enumerate(ears):
        result = checker.update(start_ms + i * interval_ms, ear, is_usable, REFERENCE)
    return result


@pytest.mark.parametrize(
    ("ear", "status", "reason"),
    [
        (0.285, CalibrationFitStatus.OK, None),
        (0.23, CalibrationFitStatus.MISMATCH, CalibrationFitReason.TOO_CLOSE),
        (0.39, CalibrationFitStatus.MISMATCH, CalibrationFitReason.TOO_FAR),
    ],
)
def test_compares_open_eyes_with_the_calibration(ear, status, reason) -> None:
    result = _run([ear] * 260)
    assert (result.status, result.reason, result.open_ear) == (status, reason, ear)


def test_waits_for_twenty_seconds_of_usable_time() -> None:
    assert _run([0.23] * 250).status is CalibrationFitStatus.CHECKING  # 249 gaps of 80 ms
    assert _run([0.23] * 251).status is CalibrationFitStatus.MISMATCH


def test_blinks_do_not_lower_the_open_eye_level() -> None:
    ears = [0.08 if i % 20 < 3 else 0.285 for i in range(260)]
    result = _run(ears)
    assert (result.status, result.open_ear) == (CalibrationFitStatus.OK, 0.285)


def test_reports_unverified_when_too_little_was_usable() -> None:
    assert _run([0.23] * 740, is_usable=False).status is CalibrationFitStatus.CHECKING
    assert _run([0.23] * 751, is_usable=False).status is CalibrationFitStatus.UNVERIFIED


def test_slow_camera_is_credited_at_most_250_ms_per_frame() -> None:
    assert _run([0.285] * 80, interval_ms=1000.0).status is CalibrationFitStatus.UNVERIFIED
    assert _run([0.285] * 81, interval_ms=400.0).status is CalibrationFitStatus.OK


def test_result_stays_until_reset_or_a_changed_profile() -> None:
    checker = CalibrationFitChecker()
    _run([0.23] * 260, checker=checker)
    assert _run([0.285] * 300, checker=checker, start_ms=30_000.0).status is CalibrationFitStatus.MISMATCH

    assert checker.update(60_000.0, 0.23, True, (0.16, 0.23)).status is CalibrationFitStatus.CHECKING
    assert checker.update(60_080.0, 0.23, True, None) is None
    _run([0.23] * 260, checker=checker, start_ms=61_000.0)
    checker.reset()
    assert _run([0.285], checker=checker, start_ms=90_000.0).status is CalibrationFitStatus.CHECKING


def test_upper_quartile_uses_a_measured_sample() -> None:
    assert upper_quartile([0.3]) == 0.3
    assert upper_quartile([0.4, 0.1, 0.3, 0.2, 0.5]) == 0.4


# ---------------------------------------------------------------------------
# Inside LocalMonitoringService
# ---------------------------------------------------------------------------


@pytest.fixture
def service(tmp_path):
    svc = _build_service(tmp_path)
    svc.set_profile(build_calibrated_profile()[0])
    yield svc
    svc.close()


def _drive(service, ear: float, start_ms: float = 1000.0, frames: int = 110, **landmarks):
    frame = _make_sharp_frame()
    results = []
    for i in range(frames):
        ts = start_ms + i * 200.0
        results.append(
            service.process_frame(
                frame,
                ts,
                frame_width=1280,
                frame_height=720,
                landmark_result_override=_lm_result(ts, ear=ear, **landmarks),
            )
        )
    return results


def test_service_reports_a_mismatch_without_changing_alerts_or_limits(service) -> None:
    results = _drive(service, ear=0.23)
    first, last = results[0].telemetry, results[-1].telemetry
    assert first.calibration_fit_status == "CHECKING"
    assert (last.calibration_fit_status, last.calibration_fit_reason) == ("MISMATCH", "TOO_CLOSE")
    assert last.calibration_fit_open_ear == pytest.approx(0.23, abs=0.01)
    assert last.ear_closure_threshold == first.ear_closure_threshold
    assert {r.alert_state for r in results} == {AlertState.NORMAL}
    assert last.operational_state == "MONITORING_ACTIVE"


def test_service_ignores_frames_with_the_head_turned(service) -> None:
    assert _drive(service, ear=0.23, yaw_deg=24.0)[-1].telemetry.calibration_fit_status == "CHECKING"


def test_service_has_nothing_to_check_while_uncalibrated_or_calibrating(service) -> None:
    service.start_calibration(timestamp_ms=1000.0)
    assert _drive(service, ear=0.285, frames=3)[-1].telemetry.calibration_fit_status is None
    service.cancel_calibration()
    assert _drive(service, ear=0.285, start_ms=5000.0, frames=3)[-1].telemetry.calibration_fit_status == "CHECKING"
    service.set_profile(None)
    assert _drive(service, ear=0.285, start_ms=9000.0, frames=3)[-1].telemetry.calibration_fit_status is None


def test_service_checks_again_after_resume_and_mount_change(service) -> None:
    assert _drive(service, ear=0.285)[-1].telemetry.calibration_fit_status == "OK"
    service.resume_monitoring()
    assert _drive(service, ear=0.285, start_ms=40_000.0)[0].telemetry.calibration_fit_status == "CHECKING"
    service.config = SimpleNamespace(**{**vars(service.config), "separate_mount_profiles": False})
    service.set_camera_mount("angled")
    result = _drive(service, ear=0.285, start_ms=80_000.0, frames=1)[0]
    assert result.telemetry.calibration_fit_status == "CHECKING"


# ---------------------------------------------------------------------------
# Desktop window
# ---------------------------------------------------------------------------


def test_desktop_notice_shows_once_and_gives_way_to_an_alert() -> None:
    view = _LiveViewState(
        draw_mesh=False,
        draw_eyes=True,
        show_position_guide=False,
        show_help=False,
        hud_mode="driver",
        layout="driver",
        calibrated_label=None,
    )

    def result(status: Optional[str], alert: AlertState = AlertState.NORMAL):
        return SimpleNamespace(telemetry=SimpleNamespace(calibration_fit_status=status), alert_state=alert)

    _update_fit_notice(view, result("MISMATCH", AlertState.CRITICAL), 1.0)
    assert view.audio_banner is None
    _update_fit_notice(view, result("MISMATCH"), 2.0)
    assert view.audio_banner == CALIBRATION_FIT_NOTICE
    _update_fit_notice(view, result("MISMATCH", AlertState.WARNING), 3.0)
    assert view.audio_banner is None
    _update_fit_notice(view, result("MISMATCH"), 4.0)
    assert view.audio_banner is None
    _update_fit_notice(view, result("CHECKING"), 5.0)
    _update_fit_notice(view, result("MISMATCH"), 6.0)
    assert view.audio_banner == CALIBRATION_FIT_NOTICE
