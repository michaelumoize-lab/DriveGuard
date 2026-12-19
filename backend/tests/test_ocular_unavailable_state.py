"""
C3 regression: a tracked face with unmeasurable eyes is never reported as normal eye metrics.

The TypeScript twin of these scenarios lives in
frontend/__tests__/monitoring-safety-state.test.ts ("C3 parity" tests); keep both in step.
"""

from backend.app.intelligence.confidence import ConfidenceAssessment, ConfidenceTier
from backend.app.intelligence.decision_engine import DecisionEngine
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState, ReasonCode
from backend.app.intelligence.temporal_analyzer import TemporalMetrics


def _conf(ocular: bool = False) -> ConfidenceAssessment:
    return ConfidenceAssessment(
        overall_confidence=0.7,
        tier=ConfidenceTier.ACCEPTABLE,
        is_reliable=True,
        is_head_pose_available=True,
        is_ocular_available=ocular,
        is_yawn_available=True,
    )


def _metrics(ts: float, *, eye_closed, has_face: bool = True, off_road_ms: float = 0.0) -> TemporalMetrics:
    return TemporalMetrics(
        timestamp_ms=ts,
        active_closure_duration_ms=0.0,
        active_off_road_dwell_ms=off_road_ms,
        is_mirror_check_context=False,
        is_dashboard_check_context=False,
        is_nodding_microsleep=False,
        blink_count_60s=0,
        blink_count_30s=0,
        mean_blink_duration_ms_60s=0.0,
        prolonged_blink_count_60s=0,
        severe_blink_count_60s=0,
        mean_rcr_60s=1.0,
        yawn_count_60s=0,
        yawn_count_30s=0,
        active_yawn_duration_ms=0.0,
        perclos_pct=0.0,
        perclos_coverage_pct=100.0,
        perclos_is_reliable=False,
        has_face=has_face,
        face_lost_duration_ms=0.0 if has_face else 100.0,
        downward_dwell_ms=0.0,
        is_eye_closed=eye_closed,
    )


def _codes(res):
    return [r.code for r in res.reasons]


def test_unmeasurable_eyes_never_emit_alert_normal_and_degrade_after_grace():
    engine = DecisionEngine()
    timeline = []
    for ts in range(0, 1600, 100):
        res = engine.evaluate(_metrics(float(ts), eye_closed=None), _conf())
        timeline.append((ts, res))
        assert ReasonCode.ALERT_NORMAL not in _codes(res), f"ALERT_NORMAL emitted at {ts} ms"
        assert res.primary_reason.code == ReasonCode.OCULAR_UNAVAILABLE
        assert res.state == DrowsinessState.NORMAL  # not a drowsiness finding
    by_ts = dict(timeline)
    assert by_ts[900].operational_state == OperationalState.MONITORING_ACTIVE
    assert by_ts[1000].operational_state == OperationalState.DEGRADED
    assert by_ts[1500].operational_state == OperationalState.DEGRADED


def test_measurable_eyes_restore_normal_and_reset_the_timer():
    engine = DecisionEngine()
    for ts in range(0, 1200, 100):
        engine.evaluate(_metrics(float(ts), eye_closed=None), _conf())
    res = engine.evaluate(_metrics(1200.0, eye_closed=False), _conf(ocular=True))
    assert res.primary_reason.code == ReasonCode.ALERT_NORMAL
    assert res.operational_state == OperationalState.MONITORING_ACTIVE
    # A new episode starts its own grace period.
    res = engine.evaluate(_metrics(1300.0, eye_closed=None), _conf())
    assert res.operational_state == OperationalState.MONITORING_ACTIVE


def test_elevated_head_pose_reason_stays_primary():
    engine = DecisionEngine()
    res = None
    for ts in range(0, 1600, 100):
        res = engine.evaluate(_metrics(float(ts), eye_closed=None, off_road_ms=8000.0), _conf())
    assert res.primary_reason.code == ReasonCode.PERSISTENT_DISTRACTION
    assert ReasonCode.OCULAR_UNAVAILABLE in _codes(res)
    assert res.state != DrowsinessState.NORMAL


def test_face_lost_and_uncalibrated_do_not_report_ocular_unavailable():
    engine = DecisionEngine()
    res = engine.evaluate(_metrics(0.0, eye_closed=None, has_face=False), _conf())
    assert ReasonCode.OCULAR_UNAVAILABLE not in _codes(res)

    engine = DecisionEngine()
    res = engine.evaluate(_metrics(0.0, eye_closed=None), _conf(), is_profile_calibrated=False)
    assert ReasonCode.OCULAR_UNAVAILABLE not in _codes(res)
    assert res.operational_state == OperationalState.CALIBRATION_REQUIRED


def test_reset_clears_the_ocular_unavailable_timer():
    engine = DecisionEngine()
    for ts in range(0, 1200, 100):
        engine.evaluate(_metrics(float(ts), eye_closed=None), _conf())
    engine.reset()
    res = engine.evaluate(_metrics(5000.0, eye_closed=None), _conf())
    assert res.operational_state == OperationalState.MONITORING_ACTIVE


def test_driver_view_never_says_no_fatigue_indicators_for_unmeasurable_eyes():
    from backend.app.camera.dashboard.status import StatusCard
    from backend.app.camera.driver_view import driver_cause_text

    card = StatusCard("NORMAL", "normal", lines=("Eye measurements unavailable",))
    text = driver_cause_text(card, OperationalState.MONITORING_ACTIVE, ReasonCode.OCULAR_UNAVAILABLE)
    assert text == "Eyes not measurable"


def test_e1_informational_profile_fields_are_not_read_by_the_live_decision_path():
    """
    E1 guard: blink duration / RCR / frequency summaries and baseline PERCLOS are stored but are
    informational only (docs/LIMITATIONS_AND_FUTURE_WORK.md, row E1). If a live module starts
    reading one, update that documentation and the parity harness in the same change.
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "app"
    live = list((root / "intelligence").glob("*.py")) + list((root / "features").glob("*.py"))
    pattern = re.compile(
        r"\b(blink_duration_median_ms|blink_duration_mad_ms|blink_rcr_median|blink_rcr_mad|"
        r"blink_freq_median_per_min|blink_freq_mad_per_min|baseline_perclos_pct)\b"
    )
    offenders = [p.name for p in live if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == [], f"informational PDBP fields read by live modules: {offenders}"
