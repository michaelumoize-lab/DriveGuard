"""
DriveGuard - Dashboard layout tests (backend/app/camera/dashboard/).

Verifies:
  - The alert card maps every engine readiness / drowsiness state, readiness first (never NORMAL
    while the engine cannot judge), with recovery and multi-reason lines
  - Limits shown are read from the running DecisionEngine and follow the sensitivity preset and
    the mirror-zone rule
  - Rendering through the real LocalMonitoringService works for uncalibrated, calibrating,
    calibrated and CRITICAL frames, in driver and diagnostics views, without mutating the input
  - The overlay layout stays the default and is unchanged in size
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.alerts.alert_state import AlertState
from backend.app.camera.dashboard.state import DashboardState
from backend.app.camera.dashboard.status import (
    active_off_road_limit_ms,
    read_preset_limits,
    resolve_status_card,
)
from backend.app.camera.dashboard.theme import DASHBOARD_HEIGHT, DASHBOARD_WIDTH, TONE_COLORS
from backend.app.camera.monitor_view import (
    LAYOUT_DASHBOARD,
    LAYOUT_DRIVER,
    LAYOUT_OVERLAY,
    MonitorViewOptions,
    MonitorViewSourceInfo,
    next_layout,
    render_monitor_frame,
)
from backend.app.intelligence.reason_codes import (
    DrowsinessState,
    ExplainableReason,
    OperationalState,
    ReasonCode,
)
from backend.app.vision.face_landmarker import FaceLandmarkResult, FaceLandmarkStatus
from backend.tests.test_end_to_end_authoritative_pipeline import _make_sharp_frame
from backend.tests.test_local_monitoring_service import _build_service, _lm_result

SOURCE = MonitorViewSourceInfo(source_id="test-cam", actual_res=(1280, 720), ingestion_fps=30.0, display_fps=30.0)


def draw_card(**overrides):
    params = dict(
        operational_state=OperationalState.MONITORING_ACTIVE,
        drowsiness_state=DrowsinessState.NORMAL,
        alert_state=AlertState.NORMAL,
        is_recovering=False,
    )
    params.update(overrides)
    return resolve_status_card(**params)


# ---------------------------------------------------------------------------
# Alert card mapping
# ---------------------------------------------------------------------------


def test_card_readiness_states_take_priority_over_alert_level() -> None:
    # Even with a stale CRITICAL alert, readiness problems are what the card shows.
    assert draw_card(operational_state=OperationalState.ERROR, alert_state=AlertState.CRITICAL).title == "ERROR"
    required = draw_card(operational_state=OperationalState.CALIBRATION_REQUIRED)
    assert required.title == "CALIBRATION REQUIRED"
    assert any("[C]" in line for line in required.lines)
    degraded = draw_card(operational_state=OperationalState.DEGRADED, primary_reason_text="Too dark")
    assert degraded.title == "DEGRADED"
    assert degraded.lines == ("Too dark",)


def test_card_never_hides_an_active_alert_behind_a_sensor_problem() -> None:
    # The engine keeps CRITICAL latched when the face is lost while the eyes were closed.
    closure = ExplainableReason(ReasonCode.SUSTAINED_EYE_CLOSURE, "Continuous eye closure of 3747ms")
    card = draw_card(
        operational_state=OperationalState.DEGRADED,
        drowsiness_state=DrowsinessState.INSUFFICIENT_DATA,
        alert_state=AlertState.CRITICAL,
        active_reason=closure,
        has_face=False,
        face_lost_ms=1200.0,
    )
    assert card.title == "CRITICAL"
    assert card.tone == "critical"
    assert card.lines == ("No face for 1.2s", "Continuous eye closure of 3747ms")


def test_card_calibrating_shows_step_progress_and_instruction() -> None:
    card = draw_card(
        operational_state=OperationalState.CALIBRATING,
        calibration_progress=(2, 4, 0.5, "STEP 2/4 [LEFT_MIRROR]: Look at the left mirror", True, "Hold still"),
    )
    assert card.title == "CALIBRATING 2 / 4"
    assert card.progress == pytest.approx(0.5)
    assert card.lines[0] == "Look at the left mirror"
    assert "Hold still" in card.lines


def test_card_insufficient_data_explains_face_loss_context() -> None:
    lost_closed = draw_card(
        drowsiness_state=DrowsinessState.INSUFFICIENT_DATA,
        has_face=False,
        face_lost_ms=2400.0,
        face_lost_while_closed=True,
    )
    assert lost_closed.title == "NO FACE  2.4s"
    assert lost_closed.lines == ("Lost while eyes were closed",)
    head_drop = draw_card(
        drowsiness_state=DrowsinessState.INSUFFICIENT_DATA, has_face=False, face_lost_after_head_drop=True
    )
    assert head_drop.lines == ("Lost after head drop",)
    with_face = draw_card(
        drowsiness_state=DrowsinessState.INSUFFICIENT_DATA, has_face=True, primary_reason_text="Occluded"
    )
    assert with_face.title == "INSUFFICIENT DATA"


def test_card_alert_levels_reasons_and_recovery() -> None:
    assert draw_card().title == "NORMAL"
    assert draw_card().lines == ("No fatigue indicators",)

    main = ExplainableReason(ReasonCode.PROLONGED_BLINK, "Sluggish blinks")
    other = ExplainableReason(ReasonCode.MILD_PERCLOS, "Mild PERCLOS 11%")
    ignored = ExplainableReason(ReasonCode.ALERT_NORMAL, "Driver alert")
    card = draw_card(
        alert_state=AlertState.ATTENTION,
        active_reason=main,
        decision_reasons=[main, ignored, other],
    )
    assert card.title == "ATTENTION"
    assert card.tone == "attention"
    assert card.tag == "severity 1 of 3"
    assert card.lines == ("Sluggish blinks", "also: Mild PERCLOS 11%")

    recovering = draw_card(alert_state=AlertState.WARNING, is_recovering=True, active_reason=main, recovery_ms=1500.0)
    assert recovering.title == "WARNING  RECOVERING"
    assert recovering.lines[0] == "Keep eyes open for 1.5s to clear the alert"


# ---------------------------------------------------------------------------
# Preset limits come from the running engine
# ---------------------------------------------------------------------------


def test_limits_follow_sensitivity_preset_and_mirror_zone(tmp_path) -> None:
    svc = _build_service(tmp_path)
    try:
        standard = read_preset_limits(svc)
        assert standard is not None
        assert standard.sensitivity == "STANDARD"
        assert standard.off_road_ms == 3500.0
        assert standard.sustained_closure_ms == 1500.0
        assert active_off_road_limit_ms(standard, is_in_mirror_zone=False) == 3500.0
        assert active_off_road_limit_ms(standard, is_in_mirror_zone=True) == 5000.0

        svc.drowsiness_engine.decision_engine.apply_sensitivity_preset("HIGH")
        high = read_preset_limits(svc)
        assert high.off_road_ms == 2500.0
        assert high.sustained_closure_ms == 1200.0
        assert high.prolonged_blink_ms == 420.0
        assert high.recovery_ms[AlertState.CRITICAL] == 2000.0
    finally:
        svc.close()


def test_read_preset_limits_without_engine_returns_none() -> None:
    assert read_preset_limits(SimpleNamespace()) is None


def test_next_layout_cycles() -> None:
    assert next_layout(LAYOUT_OVERLAY) == LAYOUT_DASHBOARD
    assert next_layout(LAYOUT_DASHBOARD) == LAYOUT_DRIVER
    assert next_layout(LAYOUT_DRIVER) == LAYOUT_OVERLAY
    assert next_layout("unknown") == LAYOUT_OVERLAY
    assert MonitorViewOptions().layout == LAYOUT_OVERLAY


# ---------------------------------------------------------------------------
# Rendering through the real service
# ---------------------------------------------------------------------------


def _render(svc, frame, res, state, layout=LAYOUT_DASHBOARD, **option_overrides):
    options = MonitorViewOptions(layout=layout, dashboard_state=state, **option_overrides)
    return render_monitor_frame(frame=frame, frame_res=res, service=svc, source=SOURCE, options=options)


def test_dashboard_renders_full_session_without_touching_inputs(tmp_path) -> None:
    svc = _build_service(tmp_path, driver_id="dash_driver")
    frame = _make_sharp_frame()
    frame_before = frame.copy()
    state = DashboardState()
    try:
        # Uncalibrated
        res = svc.process_frame(
            frame, 1000.0, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(1000.0, ear=0.30)
        )
        telemetry_before = res.telemetry.to_dict()
        canvas = _render(svc, frame, res, state)
        assert canvas.shape == (DASHBOARD_HEIGHT, DASHBOARD_WIDTH, 3)
        assert canvas.dtype == np.uint8
        assert np.array_equal(frame, frame_before)
        assert res.telemetry.to_dict() == telemetry_before
        # Diagnostics view renders the research row instead of the summary.
        assert _render(svc, frame, res, state, hud_mode="diagnostics").shape == canvas.shape

        # Calibrating (wizard drawn on the video tile)
        svc.start_calibration(timestamp_ms=2000.0, is_mirrored=True, four_zone_mode=True, step_duration_sec=5.0)
        svc.calibration_session.target_samples_per_zone = 22
        ts = 2000.0
        done = False
        for idx, (yaw, pitch, ear) in enumerate(
            [(0.0, 0.0, 0.30), (20.0, 0.0, 0.28), (-20.0, 0.0, 0.28), (0.0, -11.0, 0.27)]
        ):
            if idx > 0:
                ts += 2100.0
            for _ in range(26):
                ts += 40.0
                res = svc.process_frame(
                    frame,
                    ts,
                    frame_width=1280,
                    frame_height=720,
                    landmark_result_override=_lm_result(ts, ear=ear, yaw_deg=yaw, pitch_deg=pitch),
                )
                if res.calibration_progress is not None:
                    assert _render(svc, frame, res, state).shape == canvas.shape
                if res.calibration_status_message is not None:
                    done = True
                    break
            if done:
                break
        assert done and svc.calibrated_profile_id == "dash_driver"

        # Calibrated, then a sustained closure escalates to CRITICAL.
        svc.drowsiness_engine.reset()
        svc.alert_manager.reset()
        for _ in range(5):
            ts += 33.0
            res = svc.process_frame(
                frame, ts, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(ts, ear=0.30)
            )
            _render(svc, frame, res, state)
        for _ in range(55):
            ts += 33.0
            res = svc.process_frame(
                frame, ts, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(ts, ear=0.11)
            )
            canvas = _render(svc, frame, res, state)
        assert res.alert_state == AlertState.CRITICAL
        assert state.alerts_raised >= 1
        assert state.recent_alerts and "CRITICAL" in state.recent_alerts[0].label
        # Session timeline keeps the alert history; the EAR trace keeps the last 30 s of samples.
        assert max(int(run[2]) for run in state.severity_runs) == 3
        assert state.alert_marks and state.alert_marks[-1][1] == 3
        assert any(value is not None for _, value in state.ear_trace)
        # Outer border carries the alert tone color.
        assert tuple(int(c) for c in canvas[1, 1]) == TONE_COLORS["critical"]

        # Both full-window views are drawn at the window's pixel size (no stretching), any aspect ratio.
        for layout in (LAYOUT_DASHBOARD, LAYOUT_DRIVER):
            for size in ((1280, 720), (1920, 1017), (1100, 900)):
                sized = _render(svc, frame, res, state, layout=layout, canvas_size=size)
                assert sized.shape == (size[1], size[0], 3)
                assert tuple(int(c) for c in sized[1, 1]) == TONE_COLORS["critical"]

        # The [H] panel is drawn on a copy, so it never sticks to the reused canvas.
        with_help = _render(svc, frame, res, state, show_help=True)
        assert with_help is not state._panels_canvas
    finally:
        svc.close()


def test_no_face_frame_renders(tmp_path) -> None:
    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    try:
        state = DashboardState()
        for ts in (1000.0, 1500.0, 2500.0):
            no_face = FaceLandmarkResult(
                has_face=False,
                landmarks=(),
                presence_confidence=0.0,
                timestamp_ms=int(ts),
                status=FaceLandmarkStatus.INSUFFICIENT_DATA,
                inference_latency_ms=4.0,
                reasons=("NO_FACE",),
            )
            res = svc.process_frame(frame, ts, frame_width=1280, frame_height=720, landmark_result_override=no_face)
            canvas = _render(svc, frame, res, state)
        assert res.features is None or not res.features.has_face
        assert canvas.shape == (DASHBOARD_HEIGHT, DASHBOARD_WIDTH, 3)
        # A missing face leaves a gap in the EAR trace instead of a fake value.
        assert all(value is None for _, value in state.ear_trace)
        driver = _render(svc, frame, res, state, layout=LAYOUT_DRIVER)
        assert driver.shape == (DASHBOARD_HEIGHT, DASHBOARD_WIDTH, 3)
    finally:
        svc.close()


def test_overlay_layout_is_unchanged_default(tmp_path) -> None:
    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    try:
        res = svc.process_frame(
            frame, 1000.0, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(1000.0)
        )
        out = render_monitor_frame(frame=frame, frame_res=res, service=svc, source=SOURCE)
        assert out.shape == frame.shape
    finally:
        svc.close()


def test_dashboard_state_restarts_when_clock_goes_backwards() -> None:
    def fake_result(ts_ms: float):
        return SimpleNamespace(
            telemetry=SimpleNamespace(timestamp_ms=ts_ms),
            features=None,
            alert_state=AlertState.NORMAL,
            alert_transition=None,
        )

    state = DashboardState()
    state.update(fake_result(10_000.0))
    state.update(fake_result(70_000.0))
    assert state.session_clock_s() == pytest.approx(60.0)
    state.update(fake_result(5_000.0))  # new video / restarted source
    assert state.session_clock_s() == 0.0
    assert len(state.ear_trace) == 1
    assert len(state.severity_runs) == 1


def test_long_reason_wraps_instead_of_being_cut() -> None:
    from backend.app.camera.dashboard.drawing import wrap_text
    from backend.app.camera.hud_text import text_width

    reason = "Off-road head orientation (gaze proxy) dwell of 3.5s exceeds safety threshold"
    rows = wrap_text(reason, "semibold", 18, 400, max_rows=2)
    assert len(rows) == 2
    assert " ".join(rows) == reason
    assert text_width(rows[0], "semibold", 18) <= 400
    assert wrap_text("Short line", "semibold", 18, 400, max_rows=2) == ["Short line"]


def test_dashboard_skips_overlay_guide_graphics(tmp_path, monkeypatch) -> None:
    import backend.app.camera.monitor_view as monitor_view

    calls = []
    monkeypatch.setattr(monitor_view, "draw_positioning_guide", lambda **kw: calls.append(kw) or kw["canvas"])
    svc = _build_service(tmp_path, driver_id="guide_driver")
    frame = _make_sharp_frame()
    try:
        res = svc.process_frame(
            frame, 1000.0, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(1000.0)
        )
        _render(svc, frame, res, DashboardState(), show_position_guide=True)
        assert calls == []
        render_monitor_frame(
            frame=frame, frame_res=res, service=svc, source=SOURCE, options=MonitorViewOptions(show_position_guide=True)
        )
        assert len(calls) == 1
    finally:
        svc.close()


def test_driver_cause_text_is_a_fixed_label_per_reason() -> None:
    from backend.app.camera.dashboard.status import StatusCard
    from backend.app.camera.driver_view import driver_cause_text
    from backend.app.intelligence.reason_codes import ReasonCode

    warning = StatusCard("WARNING", "warning", lines=("Off-road head orientation (gaze proxy) dwell of 3.5s",))
    active = OperationalState.MONITORING_ACTIVE
    assert driver_cause_text(warning, active, ReasonCode.PERSISTENT_DISTRACTION) == "Eyes off the road"
    critical = StatusCard("CRITICAL", "critical", lines=("Continuous eye closure",))
    assert driver_cause_text(critical, active, ReasonCode.SUSTAINED_EYE_CLOSURE) == "Eyes closed too long"
    # Unknown code: fall back to the engine's own message, never an invented one.
    assert driver_cause_text(warning, active, None) == warning.lines[0]
    assert driver_cause_text(StatusCard("NORMAL", "normal"), active, None) == "No fatigue indicators"
    assert driver_cause_text(StatusCard("NO FACE  1.2s", "neutral"), active, None) == "Face not visible"
    required = StatusCard("CALIBRATION REQUIRED", "info")
    assert driver_cause_text(required, OperationalState.CALIBRATION_REQUIRED, None) == "Press C to calibrate"
    calibrating = StatusCard("CALIBRATING 2 / 4", "info", lines=("Glance at your left mirror",))
    assert driver_cause_text(calibrating, OperationalState.CALIBRATING, None) == "Glance at your left mirror"


def test_guide_only_asks_to_calibrate_without_a_profile(tmp_path) -> None:
    from backend.app.camera.positioning_guide import evaluate_camera_position

    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    try:
        res = svc.process_frame(
            frame, 1000.0, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(1000.0)
        )
        kwargs = dict(
            landmark_result=res.landmark,
            head_pose=res.features.head_pose,
            quality=res.quality,
            camera_mount=svc.camera_mount,
        )
        uncalibrated = evaluate_camera_position(**kwargs)
        calibrated = evaluate_camera_position(**kwargs, is_calibrated=True)
        if uncalibrated.is_optimal:
            assert "calibrate" in uncalibrated.primary_instruction
            assert "calibrate" not in calibrated.primary_instruction
        else:
            assert calibrated.primary_instruction == uncalibrated.primary_instruction
    finally:
        svc.close()


def test_overlay_frames_keep_the_dashboard_session_clock_running(tmp_path) -> None:
    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    state = DashboardState()
    try:
        for ts in (1000.0, 4000.0, 7000.0):
            res = svc.process_frame(
                frame, ts, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(ts)
            )
            layout = LAYOUT_OVERLAY if ts < 7000.0 else LAYOUT_DASHBOARD
            _render(svc, frame, res, state, layout=layout)
        # Time spent in the overlay still counts, like the engine's own session totals.
        assert state.session_clock_s() == 6.0
    finally:
        svc.close()


def test_status_card_stays_drawn_in_a_small_window(tmp_path) -> None:
    from backend.app.camera.dashboard.drawing import CanvasGeometry
    from backend.app.camera.dashboard.theme import R_STATUS

    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    state = DashboardState()
    size = (1280, 720)  # the card's glow margin reaches past the left edge here
    try:
        frames = []
        for ts in (1000.0, 1300.0):
            res = svc.process_frame(
                frame, ts, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(ts)
            )
            frames.append(_render(svc, frame, res, state, canvas_size=size))
        x1, y1, x2, y2 = CanvasGeometry.for_size(size).r(R_STATUS)
        # Second frame comes from the cached patch: the card must still be there, not flat background.
        assert float(frames[1][y1 + 5 : y2 - 5, x1 + 5 : x2 - 5].std()) > 20.0
    finally:
        svc.close()


def test_camera_label_is_short_and_never_shows_stream_credentials() -> None:
    from backend.app.camera.dashboard.video_tile import source_label

    assert source_label("phone:http://127.0.0.1:8080/video") == "phone 127.0.0.1:8080"
    assert source_label("http://192.168.0.135:4747/video") == "stream 192.168.0.135:4747"
    assert source_label("rtsp://user:secret@10.0.0.2:554/live") == "stream 10.0.0.2:554"
    assert source_label("0") == "camera 0"


def test_standby_screen_shows_ready_then_paused(tmp_path) -> None:
    from backend.app.camera.dashboard.theme import AMBER, CYAN
    from backend.app.camera.standby_view import render_standby_frame

    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    cache: dict = {}
    try:
        for size in ((1280, 720), (1904, 1001), (1100, 900)):
            ready = render_standby_frame(frame, svc, canvas_size=size, cache=cache)
            assert ready.shape == (size[1], size[0], 3)
            assert tuple(int(c) for c in ready[1, 1]) == CYAN
        paused = render_standby_frame(frame, svc, paused=True, clock_s=133.0, canvas_size=(1280, 720), cache=cache)
        assert tuple(int(c) for c in paused[1, 1]) == AMBER
        # No camera frame yet: still draws (waiting message), never raises.
        assert render_standby_frame(None, svc, canvas_size=(1280, 720)).shape == (720, 1280, 3)
    finally:
        svc.close()


def test_paused_time_is_not_session_time(tmp_path) -> None:
    svc = _build_service(tmp_path)
    frame = _make_sharp_frame()
    state = DashboardState()
    try:
        for ts in (1000.0, 4000.0):
            state.update(
                svc.process_frame(
                    frame, ts, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(ts)
                )
            )
        assert state.session_clock_s() == 3.0
        state.pause()
        svc.pause_monitoring()
        svc.resume_monitoring()
        # 56 s later (paused): the clock continues from 3.0, not 59.0.
        for ts, expected in ((60000.0, 3.0), (61000.0, 4.0)):
            state.update(
                svc.process_frame(
                    frame, ts, frame_width=1280, frame_height=720, landmark_result_override=_lm_result(ts)
                )
            )
            assert state.session_clock_s() == expected
    finally:
        svc.close()


def test_pause_silences_audio_and_resume_starts_alert_logic_fresh(tmp_path) -> None:
    from backend.app.alerts.alert_state import AlertState

    svc = _build_service(tmp_path)  # MagicMock audio engine
    try:
        svc.pause_monitoring()
        svc._audio_engine.stop_critical_siren.assert_called_once()
        svc._audio_engine.silence_above.assert_called_once_with(0)
        svc.alert_manager._current_state = AlertState.CRITICAL
        svc.resume_monitoring()
        assert svc.alert_manager.current_state == AlertState.NORMAL
    finally:
        svc.close()
