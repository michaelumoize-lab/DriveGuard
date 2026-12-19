"""
DriveGuard — Deterministic Multi-Indicator Decision Engine with Hysteresis (Phase 6).

Implements a 5-level deterministic state machine:
  `NORMAL` -> `ATTENTION` -> `DROWSINESS_WARNING` -> `CRITICAL_WARNING` / `INSUFFICIENT_DATA`
with strict safety-critical urgency, explainable reason codes, and asymmetric hysteresis
to eliminate alert chattering and alarm fatigue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import ClassVar, Dict, List, Optional, Tuple

from backend.app.features.blink_detector import BlinkClassification
from backend.app.intelligence.confidence import ConfidenceAssessment
from backend.app.intelligence.reason_codes import (
    DrowsinessState,
    ExplainableReason,
    OperationalState,
    ReasonCode,
)
from backend.app.intelligence.temporal_analyzer import TemporalMetrics


# Canonical Sensitivity Presets (Decision C / Section 2.4).
# Invariant: Sensitivity modifies ONLY DecisionEngine escalation thresholds;
# raw physiological features (EAR, MAR, PERCLOS, Head Pose) are 100% invariant.
SENSITIVITY_PRESETS: Dict[str, Dict[str, float]] = {
    "HIGH": {
        "sustained_closure_threshold_ms": 1200.0,
        "extended_closure_threshold_ms": 400.0,
        "perclos_attention_threshold_pct": 6.0,
        "perclos_warning_threshold_pct": 12.0,
        "severe_perclos_threshold_pct": 25.0,
        "prolonged_blink_threshold_ms": 420.0,
        "off_road_distraction_limit_ms": 2500.0,
        "mirror_zone_distraction_limit_ms": 4000.0,
        "recovery_critical_ms": 2000.0,
        "recovery_warning_ms": 1500.0,
        "recovery_attention_ms": 1000.0,
    },
    "STANDARD": {
        "sustained_closure_threshold_ms": 1500.0,
        "extended_closure_threshold_ms": 500.0,
        "perclos_attention_threshold_pct": 8.0,
        "perclos_warning_threshold_pct": 15.0,
        "severe_perclos_threshold_pct": 30.0,
        "prolonged_blink_threshold_ms": 500.0,
        "off_road_distraction_limit_ms": 3500.0,
        "mirror_zone_distraction_limit_ms": 5000.0,
        "recovery_critical_ms": 2000.0,
        "recovery_warning_ms": 1500.0,
        "recovery_attention_ms": 1000.0,
    },
    "RELAXED": {
        "sustained_closure_threshold_ms": 1800.0,
        "extended_closure_threshold_ms": 600.0,
        "perclos_attention_threshold_pct": 10.0,
        "perclos_warning_threshold_pct": 20.0,
        "severe_perclos_threshold_pct": 35.0,
        "prolonged_blink_threshold_ms": 580.0,
        "off_road_distraction_limit_ms": 4000.0,
        "mirror_zone_distraction_limit_ms": 6000.0,
        "recovery_critical_ms": 2000.0,
        "recovery_warning_ms": 1500.0,
        "recovery_attention_ms": 1000.0,
    },
}


def normalize_sensitivity_level(level: Optional[str]) -> str:
    """Normalize sensitivity preset string to HIGH | STANDARD | RELAXED (legacy HIGHWAY -> STANDARD)."""
    if not level:
        return "STANDARD"
    upper = str(level).strip().upper()
    if upper in SENSITIVITY_PRESETS:
        return upper
    return "STANDARD"


@dataclass(frozen=True)
class DecisionResult:
    """
    Final evaluated state, severity, operational readiness, and explainable reasons for a single frame.
    """
    timestamp_ms: float
    state: DrowsinessState
    severity: int  # 0: NORMAL, 1: ATTENTION, 2: WARNING, 3: CRITICAL, -1: INSUFFICIENT_DATA
    reasons: List[ExplainableReason] = field(default_factory=list)
    primary_reason: Optional[ExplainableReason] = None
    is_mirror_check_context: bool = False
    alert_active: bool = False
    unresolved_alert_state: Optional[DrowsinessState] = None
    historical_reason: Optional[ExplainableReason] = None
    is_alert_recovering: Optional[bool] = None
    operational_state: OperationalState = OperationalState.MONITORING_ACTIVE

    @property
    def summary_text(self) -> str:
        code_str = self.primary_reason.code.value if self.primary_reason else "NONE"
        return f"[{self.state.value} (Sev {self.severity}) | {code_str}]"


class DecisionEngine:
    """
    Stateful decision arbiter enforcing priority rules, hysteresis, and explainability.
    """

    OCULAR_REASON_CODES = frozenset({
        ReasonCode.SUSTAINED_EYE_CLOSURE,
        ReasonCode.NODDING_MICROSLEEP,
        ReasonCode.SEVERE_PERCLOS_CRISIS,
        ReasonCode.PERCLOS_ELEVATED,
        ReasonCode.PROLONGED_BLINK,
        ReasonCode.EXTENDED_CLOSURE,
        ReasonCode.MILD_PERCLOS,
    })

    SEVERITY_MAP: ClassVar[Dict[DrowsinessState, int]] = {
        DrowsinessState.NORMAL: 0,
        DrowsinessState.ATTENTION: 1,
        DrowsinessState.DROWSINESS_WARNING: 2,
        DrowsinessState.CRITICAL_WARNING: 3,
        DrowsinessState.INSUFFICIENT_DATA: -1,
    }

    def __init__(
        self,
        sustained_closure_threshold_ms: Optional[float] = None,
        extended_closure_threshold_ms: Optional[float] = None,
        perclos_warning_threshold_pct: Optional[float] = None,
        perclos_attention_threshold_pct: Optional[float] = None,
        severe_perclos_threshold_pct: Optional[float] = None,
        prolonged_blink_threshold_ms: Optional[float] = None,
        prolonged_blink_min_count: int = 3,
        prolonged_blink_min_fraction: float = 0.30,
        off_road_distraction_limit_ms: Optional[float] = None,
        mirror_zone_distraction_limit_ms: Optional[float] = None,
        recovery_critical_ms: Optional[float] = None,
        recovery_warning_ms: Optional[float] = None,
        recovery_attention_ms: Optional[float] = None,
        face_loss_grace_ms: float = 1000.0,
        sensor_unreliable_grace_ms: float = 1000.0,
        max_sampling_gap_ms: float = 250.0,
        max_recovery_interruption_ms: float = 1500.0,
        sensitivity_level: str = "STANDARD",
        mirror_suppression_enabled: bool = True,
        face_loss_attention_ms: Optional[float] = 3000.0,
        face_loss_warning_ms: Optional[float] = 10000.0,
    ) -> None:
        # Fix 2: losing the driver's face while driving is itself a hazard, not "no data".
        # None disables the corresponding generic face-loss escalation tier.
        self.face_loss_attention_ms = face_loss_attention_ms
        self.face_loss_warning_ms = face_loss_warning_ms
        self.sensitivity_level: str = normalize_sensitivity_level(sensitivity_level)
        self.mirror_suppression_enabled: bool = bool(mirror_suppression_enabled)
        preset = SENSITIVITY_PRESETS[self.sensitivity_level]

        self.sustained_closure_threshold_ms = (
            float(sustained_closure_threshold_ms)
            if sustained_closure_threshold_ms is not None
            else preset["sustained_closure_threshold_ms"]
        )
        self.extended_closure_threshold_ms = (
            float(extended_closure_threshold_ms)
            if extended_closure_threshold_ms is not None
            else preset["extended_closure_threshold_ms"]
        )
        self.perclos_warning_threshold_pct = (
            float(perclos_warning_threshold_pct)
            if perclos_warning_threshold_pct is not None
            else preset["perclos_warning_threshold_pct"]
        )
        self.perclos_attention_threshold_pct = (
            float(perclos_attention_threshold_pct)
            if perclos_attention_threshold_pct is not None
            else preset["perclos_attention_threshold_pct"]
        )
        self.severe_perclos_threshold_pct = (
            float(severe_perclos_threshold_pct)
            if severe_perclos_threshold_pct is not None
            else preset["severe_perclos_threshold_pct"]
        )
        self.prolonged_blink_threshold_ms = (
            float(prolonged_blink_threshold_ms)
            if prolonged_blink_threshold_ms is not None
            else preset["prolonged_blink_threshold_ms"]
        )
        # Prolonged-blink rule: at least N prolonged blinks AND they make up a meaningful share of
        # all blinks in the 60 s window. An absolute count alone fires on alert drivers who blink
        # often (3 long blinks out of 15 is normal variation, especially at ~15 fps where every
        # blink is rounded up by up to one frame).
        self.prolonged_blink_min_count = int(prolonged_blink_min_count)
        self.prolonged_blink_min_fraction = float(prolonged_blink_min_fraction)
        self.off_road_distraction_limit_ms = (
            float(off_road_distraction_limit_ms)
            if off_road_distraction_limit_ms is not None
            else preset["off_road_distraction_limit_ms"]
        )
        # Fix 13: mirror glances get a longer (not unlimited) dwell allowance.
        self.mirror_zone_distraction_limit_ms = (
            float(mirror_zone_distraction_limit_ms)
            if mirror_zone_distraction_limit_ms is not None
            else preset["mirror_zone_distraction_limit_ms"]
        )

        self.recovery_critical_ms = (
            float(recovery_critical_ms)
            if recovery_critical_ms is not None
            else preset["recovery_critical_ms"]
        )
        self.recovery_warning_ms = (
            float(recovery_warning_ms)
            if recovery_warning_ms is not None
            else preset["recovery_warning_ms"]
        )
        self.recovery_attention_ms = (
            float(recovery_attention_ms)
            if recovery_attention_ms is not None
            else preset["recovery_attention_ms"]
        )
        self.face_loss_grace_ms = face_loss_grace_ms
        self.sensor_unreliable_grace_ms = sensor_unreliable_grace_ms
        self.max_sampling_gap_ms = max_sampling_gap_ms
        # E6: a frame gap above this is a camera freeze and restarts recovery; a shorter gap above
        # max_sampling_gap_ms is a slow camera (e.g. < 4 FPS) and only credits max_sampling_gap_ms.
        self.max_recovery_interruption_ms = max(float(max_recovery_interruption_ms), float(max_sampling_gap_ms))

        # Active FSM State
        self.current_state: DrowsinessState = DrowsinessState.NORMAL
        self._recovery_start_ts_ms: Optional[float] = None
        self._recovery_candidate_sev: Optional[int] = None
        self._stable_face_start_ts_ms: Optional[float] = None
        self._sensor_unreliable_start_ts_ms: Optional[float] = None
        # Start of the current interval with the face tracked but the eyes unmeasurable.
        self._ocular_unavailable_start_ts_ms: Optional[float] = None
        self._prev_ts_ms: Optional[float] = None

        # Alert Continuity (Phase 6 Task 4)
        self.alert_active: bool = False
        self._unresolved_alert_state: Optional[DrowsinessState] = None
        self._historical_reason: Optional[ExplainableReason] = None
        self._last_elevated_reason: Optional[ExplainableReason] = None
        self._alert_recovery_start_ts_ms: Optional[float] = None
        self._ocular_elevated_active: bool = False

    def apply_sensitivity_preset(self, sensitivity_level: str) -> str:
        """Apply a canonical HIGH | STANDARD | RELAXED sensitivity preset cleanly."""
        normalized = normalize_sensitivity_level(sensitivity_level)
        preset = SENSITIVITY_PRESETS[normalized]
        self.sensitivity_level = normalized
        self.sustained_closure_threshold_ms = preset["sustained_closure_threshold_ms"]
        self.extended_closure_threshold_ms = preset["extended_closure_threshold_ms"]
        self.perclos_attention_threshold_pct = preset["perclos_attention_threshold_pct"]
        self.perclos_warning_threshold_pct = preset["perclos_warning_threshold_pct"]
        self.severe_perclos_threshold_pct = preset["severe_perclos_threshold_pct"]
        self.prolonged_blink_threshold_ms = preset["prolonged_blink_threshold_ms"]
        self.off_road_distraction_limit_ms = preset["off_road_distraction_limit_ms"]
        self.mirror_zone_distraction_limit_ms = preset["mirror_zone_distraction_limit_ms"]
        self.recovery_critical_ms = preset["recovery_critical_ms"]
        self.recovery_warning_ms = preset["recovery_warning_ms"]
        self.recovery_attention_ms = preset["recovery_attention_ms"]
        return normalized

    def set_mirror_suppression(self, enabled: bool) -> None:
        """Enable or disable context-aware mirror check suppression."""
        self.mirror_suppression_enabled = bool(enabled)

    def _evaluate_face_loss_escalation(
        self, metrics: TemporalMetrics
    ) -> Optional[Tuple[DrowsinessState, ExplainableReason]]:
        """
        Fix 2: decide whether a face-loss interval is hazardous rather than "insufficient data".

        Returns (minimum candidate state, explanatory reason), or None to keep the legacy
        grace-hold / INSUFFICIENT_DATA behaviour.
        - Eyes closed when face was lost: closure keeps accumulating in the TemporalAnalyzer,
          so normal arbitration escalates (EXTENDED -> SUSTAINED_EYE_CLOSURE); we only
          suppress the INSUFFICIENT_DATA early-exit and attach context.
        - Head dropped right before face loss (slump / reaching down): WARNING after grace.
        - Generic prolonged face loss: ATTENTION, then WARNING.
        """
        lost_ms = metrics.face_lost_duration_ms
        if metrics.face_lost_while_closed:
            return (
                DrowsinessState.NORMAL,
                ExplainableReason(
                    code=ReasonCode.FACE_LOST,
                    message="Face tracking lost while eyes were closed (suspected microsleep slump)",
                    metric_value=lost_ms,
                    threshold=0.0,
                ),
            )
        if metrics.face_lost_after_head_drop and lost_ms >= self.face_loss_grace_ms:
            return (
                DrowsinessState.DROWSINESS_WARNING,
                ExplainableReason(
                    code=ReasonCode.SUSPECTED_HEAD_SLUMP,
                    message=f"Head dropped and face left the camera view for {lost_ms:.0f}ms",
                    metric_value=lost_ms,
                    threshold=self.face_loss_grace_ms,
                ),
            )
        if self.face_loss_warning_ms is not None and lost_ms >= self.face_loss_warning_ms:
            return (
                DrowsinessState.DROWSINESS_WARNING,
                ExplainableReason(
                    code=ReasonCode.FACE_LOST,
                    message=f"Driver not visible for {lost_ms / 1000.0:.1f}s while monitoring",
                    metric_value=lost_ms,
                    threshold=self.face_loss_warning_ms,
                ),
            )
        if self.face_loss_attention_ms is not None and lost_ms >= self.face_loss_attention_ms:
            return (
                DrowsinessState.ATTENTION,
                ExplainableReason(
                    code=ReasonCode.FACE_LOST,
                    message=f"Driver not visible for {lost_ms / 1000.0:.1f}s - check camera / posture",
                    metric_value=lost_ms,
                    threshold=self.face_loss_attention_ms,
                ),
            )
        return None

    def evaluate(
        self,
        metrics: TemporalMetrics,
        confidence: ConfidenceAssessment,
        *,
        is_profile_calibrated: bool = True,
        is_calibrating: bool = False,
    ) -> DecisionResult:
        """
        Evaluate candidate state against priority rules, operational calibration gate,
        and hysteresis guards.
        """
        ts_ms = metrics.timestamp_ms
        reasons: List[ExplainableReason] = []
        fallback_op_state = (
            OperationalState.CALIBRATING
            if is_calibrating
            else (
                OperationalState.CALIBRATION_REQUIRED
                if not is_profile_calibrated
                else OperationalState.MONITORING_ACTIVE
            )
        )

        # ------------------------------------------------------------------
        # STEP 0: Timestamp Validation & Sampling Gap Guard
        # ------------------------------------------------------------------
        if not math.isfinite(ts_ms) or ts_ms < 0.0:
            return DecisionResult(
                timestamp_ms=self._prev_ts_ms if self._prev_ts_ms is not None else 0.0,
                state=self.current_state,
                severity=self.SEVERITY_MAP[self.current_state],
                reasons=[],
                primary_reason=None,
                is_mirror_check_context=False,
                alert_active=self.alert_active,
                unresolved_alert_state=self._unresolved_alert_state,
                historical_reason=self._historical_reason,
                is_alert_recovering=bool(self.alert_active and self._alert_recovery_start_ts_ms is not None),
                operational_state=fallback_op_state,
            )

        if self._prev_ts_ms is not None:
            dt_ms = ts_ms - self._prev_ts_ms
            if dt_ms <= 0.0:
                # Reject duplicate or backward timestamps without advancing recovery
                return DecisionResult(
                    timestamp_ms=self._prev_ts_ms,
                    state=self.current_state,
                    severity=self.SEVERITY_MAP[self.current_state],
                    reasons=[],
                    primary_reason=None,
                    is_mirror_check_context=False,
                    alert_active=self.alert_active,
                    unresolved_alert_state=self._unresolved_alert_state,
                    historical_reason=self._historical_reason,
                    is_alert_recovering=bool(self.alert_active and self._alert_recovery_start_ts_ms is not None),
                    operational_state=fallback_op_state,
                )
            if dt_ms > self.max_recovery_interruption_ms:
                # Camera freeze: cancel in-flight recovery (unobserved time is never credited)
                self._recovery_start_ts_ms = None
                self._recovery_candidate_sev = None
                self._alert_recovery_start_ts_ms = None
            elif dt_ms > self.max_sampling_gap_ms:
                # E6: slow camera. Resetting here made recovery restart on every frame below
                # ~4 FPS, so alerts never cleared. Keep the timers but credit at most
                # max_sampling_gap_ms of this interval: recovery is never faster than at full rate.
                uncredited_ms = dt_ms - self.max_sampling_gap_ms
                if self._recovery_start_ts_ms is not None:
                    self._recovery_start_ts_ms += uncredited_ms
                if self._alert_recovery_start_ts_ms is not None:
                    self._alert_recovery_start_ts_ms += uncredited_ms

        self._prev_ts_ms = ts_ms

        # Eyes unmeasurable while the face is tracked: TemporalAnalyzer reports is_eye_closed=None
        # (it already ignores blink-timing gaps when EAR itself is valid).
        is_ocular_unavailable = bool(
            is_profile_calibrated
            and not is_calibrating
            and metrics.has_face
            and metrics.is_eye_closed is None
        )
        if is_ocular_unavailable:
            if self._ocular_unavailable_start_ts_ms is None:
                self._ocular_unavailable_start_ts_ms = ts_ms
            ocular_unavailable_ms = ts_ms - self._ocular_unavailable_start_ts_ms
        else:
            self._ocular_unavailable_start_ts_ms = None
            ocular_unavailable_ms = 0.0

        # ------------------------------------------------------------------
        # STEP 0b: Strict Operational Calibration Gate (Decision 2)
        # Never emit NORMAL when calibration is in progress or missing/infeasible.
        # ------------------------------------------------------------------
        if is_calibrating:
            self._recovery_start_ts_ms = None
            self._recovery_candidate_sev = None
            self._alert_recovery_start_ts_ms = None
            primary = ExplainableReason(
                code=ReasonCode.CALIBRATION_IN_PROGRESS,
                message="Guided 4-Zone baseline calibration is in progress",
            )
            self.current_state = DrowsinessState.INSUFFICIENT_DATA
            return DecisionResult(
                timestamp_ms=ts_ms,
                state=DrowsinessState.INSUFFICIENT_DATA,
                severity=self.SEVERITY_MAP[DrowsinessState.INSUFFICIENT_DATA],
                reasons=[primary],
                primary_reason=primary,
                is_mirror_check_context=False,
                alert_active=False,
                unresolved_alert_state=None,
                historical_reason=None,
                is_alert_recovering=False,
                operational_state=OperationalState.CALIBRATING,
            )

        if not is_profile_calibrated:
            self._stable_face_start_ts_ms = None
            self._recovery_start_ts_ms = None
            self._recovery_candidate_sev = None
            self._alert_recovery_start_ts_ms = None
            self.alert_active = False
            self._unresolved_alert_state = None
            self._historical_reason = None
            primary = ExplainableReason(
                code=ReasonCode.CALIBRATION_REQUIRED,
                message="Personalised 4-Zone calibration is required before drowsiness monitoring activates",
            )
            self.current_state = DrowsinessState.INSUFFICIENT_DATA
            return DecisionResult(
                timestamp_ms=ts_ms,
                state=DrowsinessState.INSUFFICIENT_DATA,
                severity=self.SEVERITY_MAP[DrowsinessState.INSUFFICIENT_DATA],
                reasons=[primary],
                primary_reason=primary,
                is_mirror_check_context=False,
                alert_active=False,
                unresolved_alert_state=None,
                historical_reason=None,
                is_alert_recovering=False,
                operational_state=OperationalState.CALIBRATION_REQUIRED,
            )

        # ------------------------------------------------------------------
        # STEP 1: Sensor & Face Viability Evaluation
        # ------------------------------------------------------------------
        is_face_lost = not metrics.has_face
        is_prolonged_face_loss = is_face_lost and (metrics.face_lost_duration_ms >= self.face_loss_grace_ms)

        # Track sensor unreliability duration (optical / landmark degradation with face present)
        # Decoupled primary monitoring viability requires at least one primary channel (head pose or ocular)
        is_primary_viable = (
            confidence.head_pose_viable
            or confidence.ocular_viable
        )

        if not is_face_lost and not is_primary_viable:
            if self._sensor_unreliable_start_ts_ms is None:
                self._sensor_unreliable_start_ts_ms = ts_ms
            sensor_unreliable_duration_ms = ts_ms - self._sensor_unreliable_start_ts_ms
            is_prolonged_sensor_fault = sensor_unreliable_duration_ms >= self.sensor_unreliable_grace_ms
            is_sensor_unreliable = True
        else:
            self._sensor_unreliable_start_ts_ms = None
            sensor_unreliable_duration_ms = 0.0
            is_prolonged_sensor_fault = False
            is_sensor_unreliable = False

        face_loss_escalation = (
            self._evaluate_face_loss_escalation(metrics) if is_face_lost else None
        )

        if face_loss_escalation is None and (is_prolonged_face_loss or is_prolonged_sensor_fault):
            self._stable_face_start_ts_ms = None
            self._recovery_start_ts_ms = None
            self._recovery_candidate_sev = None
            self._alert_recovery_start_ts_ms = None
            candidate_state = DrowsinessState.INSUFFICIENT_DATA
            primary = ExplainableReason(
                code=ReasonCode.FACE_LOST if is_prolonged_face_loss else ReasonCode.SENSOR_DEGRADED,
                message=(
                    f"Driver face not detected for {metrics.face_lost_duration_ms:.0f}ms"
                    if is_prolonged_face_loss
                    else f"Sensor reliability degraded for {sensor_unreliable_duration_ms:.0f}ms"
                ),
                metric_value=metrics.face_lost_duration_ms if is_prolonged_face_loss else confidence.overall_confidence,
                threshold=self.face_loss_grace_ms if is_prolonged_face_loss else 0.50,
            )
            reasons.append(primary)
            self.current_state = candidate_state
            return DecisionResult(
                timestamp_ms=ts_ms,
                state=candidate_state,
                severity=self.SEVERITY_MAP[candidate_state],
                reasons=reasons,
                primary_reason=primary,
                is_mirror_check_context=False,
                alert_active=self.alert_active,
                unresolved_alert_state=self._unresolved_alert_state,
                historical_reason=self._historical_reason,
                is_alert_recovering=False,
                operational_state=OperationalState.DEGRADED,
            )

        if face_loss_escalation is None and (is_face_lost or is_sensor_unreliable):
            # Face loss or sensor fault within grace period: hold current state without triggering false alarms.
            # Cancel active recovery cooldown because verified observation is temporarily interrupted.
            self._recovery_start_ts_ms = None
            self._recovery_candidate_sev = None
            self._alert_recovery_start_ts_ms = None
            is_fl = is_face_lost
            code = ReasonCode.FACE_LOST if is_fl else ReasonCode.SENSOR_DEGRADED
            dur = metrics.face_lost_duration_ms if is_fl else sensor_unreliable_duration_ms
            limit = self.face_loss_grace_ms if is_fl else self.sensor_unreliable_grace_ms
            msg = (
                f"Face loss grace period active ({dur:.0f}ms)"
                if is_fl
                else f"Sensor degradation grace period active ({dur:.0f}ms)"
            )
            primary = ExplainableReason(
                code=code,
                message=msg,
                metric_value=dur,
                threshold=limit,
            )
            return DecisionResult(
                timestamp_ms=ts_ms,
                state=self.current_state,
                severity=self.SEVERITY_MAP[self.current_state],
                reasons=[primary],
                primary_reason=primary,
                is_mirror_check_context=False,
                alert_active=self.alert_active,
                unresolved_alert_state=self._unresolved_alert_state,
                historical_reason=self._historical_reason,
                is_alert_recovering=False,
                operational_state=OperationalState.DEGRADED,
            )

        if face_loss_escalation is not None:
            # Verified observation is interrupted: no recovery timers may run.
            self._stable_face_start_ts_ms = None
            self._alert_recovery_start_ts_ms = None

        # Track stable face presence recovery
        if self._stable_face_start_ts_ms is None and not is_face_lost:
            self._stable_face_start_ts_ms = ts_ms

        # ------------------------------------------------------------------
        # STEP 2: Candidate State Arbitration (Highest Severity First)
        # ------------------------------------------------------------------
        candidate_state = DrowsinessState.NORMAL

        # Tier 3: CRITICAL_WARNING (Safety Critical Urgency)
        if metrics.active_closure_duration_ms >= self.sustained_closure_threshold_ms:
            candidate_state = DrowsinessState.CRITICAL_WARNING
            reasons.append(
                ExplainableReason(
                    code=ReasonCode.SUSTAINED_EYE_CLOSURE,
                    message=f"Continuous eye closure of {metrics.active_closure_duration_ms:.0f}ms exceeds safety limit",
                    metric_value=metrics.active_closure_duration_ms,
                    threshold=self.sustained_closure_threshold_ms,
                )
            )

        if metrics.is_nodding_microsleep:
            candidate_state = DrowsinessState.CRITICAL_WARNING
            nodding_threshold_ms = 500.0 if metrics.active_closure_duration_ms < 800.0 else 800.0
            reasons.append(
                ExplainableReason(
                    code=ReasonCode.NODDING_MICROSLEEP,
                    message="Head nodding slump detected during active eye closure",
                    metric_value=metrics.active_closure_duration_ms,
                    threshold=nodding_threshold_ms,
                )
            )

        if (
            metrics.perclos_is_reliable
            and metrics.perclos_pct >= self.severe_perclos_threshold_pct
        ):
            candidate_state = DrowsinessState.CRITICAL_WARNING
            reasons.append(
                ExplainableReason(
                    code=ReasonCode.SEVERE_PERCLOS_CRISIS,
                    message=f"Critical PERCLOS accumulation of {metrics.perclos_pct:.1f}% exceeds emergency limit",
                    metric_value=metrics.perclos_pct,
                    threshold=self.severe_perclos_threshold_pct,
                )
            )

        # Tier 2: DROWSINESS_WARNING (Cumulative Fatigue)
        if candidate_state != DrowsinessState.CRITICAL_WARNING:
            if (
                metrics.perclos_is_reliable
                and metrics.perclos_pct >= self.perclos_warning_threshold_pct
            ):
                candidate_state = DrowsinessState.DROWSINESS_WARNING
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.PERCLOS_ELEVATED,
                        message=f"Rolling 60s PERCLOS of {metrics.perclos_pct:.1f}% indicates driver drowsiness",
                        metric_value=metrics.perclos_pct,
                        threshold=self.perclos_warning_threshold_pct,
                    )
                )

            prolonged_n = int(getattr(metrics, "prolonged_only_count_60s", metrics.prolonged_blink_count_60s))
            prolonged_frac = prolonged_n / metrics.blink_count_60s if metrics.blink_count_60s > 0 else 0.0
            # Mean-duration path over non-microsleep blinks (microsleeps have their own rules).
            short_n = getattr(metrics, "blink_count_excl_microsleep_60s", None)
            short_mean = getattr(metrics, "mean_blink_duration_excl_microsleep_ms_60s", None)
            if short_n is None or short_mean is None:
                short_n, short_mean = metrics.blink_count_60s, metrics.mean_blink_duration_ms_60s
            if (
                (prolonged_n >= self.prolonged_blink_min_count
                 and prolonged_frac >= self.prolonged_blink_min_fraction)
                or (short_mean >= self.prolonged_blink_threshold_ms and short_n >= 3)
            ):
                candidate_state = DrowsinessState.DROWSINESS_WARNING
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.PROLONGED_BLINK,
                        message=(
                            f"Sluggish blink kinematics ({prolonged_n}/{metrics.blink_count_60s} prolonged "
                            f"blinks, mean {short_mean:.0f}ms excl. microsleeps)"
                        ),
                        metric_value=float(short_mean),
                        threshold=self.prolonged_blink_threshold_ms,
                    )
                )

            if metrics.yawn_count_60s >= 2 and (
                (metrics.perclos_is_reliable and metrics.perclos_pct >= self.perclos_attention_threshold_pct)
                or metrics.prolonged_blink_count_60s >= 1
            ):
                candidate_state = DrowsinessState.DROWSINESS_WARNING
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.FREQUENT_YAWNING,
                        message=f"Repeated yawns ({metrics.yawn_count_60s} in 60s) combined with fatigue kinematics",
                        metric_value=float(metrics.yawn_count_60s),
                        threshold=2.0,
                    )
                )

            # Fix 13: in a mirror zone the dwell limit is longer instead of suppressed.
            # (The old "suppress while dwell <= 3 s" never overlapped the >= 3.5 s distraction
            # limit, so it had no effect on STANDARD/RELAXED.)
            in_mirror_zone = bool(self.mirror_suppression_enabled and metrics.is_in_mirror_zone)
            distraction_limit_ms = (
                max(self.mirror_zone_distraction_limit_ms, self.off_road_distraction_limit_ms)
                if in_mirror_zone
                else self.off_road_distraction_limit_ms
            )
            if metrics.active_off_road_dwell_ms >= distraction_limit_ms:
                candidate_state = DrowsinessState.DROWSINESS_WARNING
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.PERSISTENT_DISTRACTION,
                        message=(
                            f"Off-road head orientation (gaze proxy) dwell of {metrics.active_off_road_dwell_ms / 1000.0:.1f}s exceeds "
                            f"{'mirror-zone ' if in_mirror_zone else ''}safety threshold"
                        ),
                        metric_value=metrics.active_off_road_dwell_ms,
                        threshold=distraction_limit_ms,
                    )
                )

        # Tier 1: ATTENTION (Early Warning / Context)
        if candidate_state not in (DrowsinessState.CRITICAL_WARNING, DrowsinessState.DROWSINESS_WARNING):
            # Rule: Suspected head slump during sustained downward posture when ocular monitoring is unobservable
            if (
                confidence.head_pose_viable
                and not confidence.ocular_viable
                # Verified-open eyes are observable even when slow frames break blink timing.
                and metrics.is_eye_closed is not False
                and metrics.downward_dwell_ms > 2000.0
            ):
                candidate_state = DrowsinessState.ATTENTION
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.SUSPECTED_HEAD_SLUMP,
                        message=f"Sustained downward head slump ({metrics.downward_dwell_ms:.0f}ms) with eyes unobservable",
                        metric_value=metrics.downward_dwell_ms,
                        threshold=2000.0,
                    )
                )

            if metrics.active_closure_duration_ms >= self.extended_closure_threshold_ms:
                candidate_state = DrowsinessState.ATTENTION
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.EXTENDED_CLOSURE,
                        message=f"Extended eye closure of {metrics.active_closure_duration_ms:.0f}ms",
                        metric_value=metrics.active_closure_duration_ms,
                        threshold=self.extended_closure_threshold_ms,
                    )
                )

            has_completed_yawn = metrics.yawn_count_30s >= 1
            has_active_yawn = confidence.yawn_viable and metrics.active_yawn_duration_ms >= 1500.0
            if has_completed_yawn or has_active_yawn:
                candidate_state = DrowsinessState.ATTENTION
                yawn_msg = (
                    "Authentic yawn detected"
                    if has_completed_yawn
                    else f"Sustained mouth opening (candidate yawn in progress: {metrics.active_yawn_duration_ms:.0f}ms)"
                )
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.AUTHENTIC_YAWN,
                        message=yawn_msg,
                        metric_value=max(metrics.active_yawn_duration_ms, 1500.0),
                        threshold=1500.0,
                    )
                )

            if (
                metrics.perclos_is_reliable
                and metrics.perclos_pct >= self.perclos_attention_threshold_pct
            ):
                candidate_state = DrowsinessState.ATTENTION
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.MILD_PERCLOS,
                        message=f"Mildly elevated PERCLOS of {metrics.perclos_pct:.1f}% indicates emerging fatigue",
                        metric_value=metrics.perclos_pct,
                        threshold=self.perclos_attention_threshold_pct,
                    )
                )

            # Contextual Glances
            if self.mirror_suppression_enabled and metrics.is_mirror_check_context:
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.MIRROR_CHECK_CONTEXT,
                        message="Normal driving mirror check",
                        metric_value=metrics.active_off_road_dwell_ms,
                        threshold=3000.0,
                    )
                )
            elif metrics.is_dashboard_check_context:
                reasons.append(
                    ExplainableReason(
                        code=ReasonCode.DASHBOARD_CHECK_CONTEXT,
                        message="Instrument cluster glance",
                        metric_value=metrics.active_off_road_dwell_ms,
                        threshold=2000.0,
                    )
                )

        # Unmeasurable eyes: never claim normal eye metrics. Head-pose and yawn rules above still
        # run. Appended as context, not a drowsiness finding: an elevated reason or a mirror /
        # dashboard glance (which often explains the unreadable eyes) stays primary.
        if is_ocular_unavailable:
            reasons.append(ExplainableReason(
                code=ReasonCode.OCULAR_UNAVAILABLE,
                message="Eye measurements unavailable; head-pose and yawn monitoring only",
                metric_value=ocular_unavailable_ms,
                threshold=self.sensor_unreliable_grace_ms,
            ))

        if metrics.is_low_frame_rate:
            reasons.append(ExplainableReason(
                code=ReasonCode.LOW_FRAME_RATE,
                message=f"Camera frame rate too low ({metrics.frame_interval_ms:.0f}ms between frames); "
                        "short blinks cannot be measured",
                metric_value=metrics.frame_interval_ms,
                threshold=self.max_sampling_gap_ms,
            ))

        # Tier 0: NORMAL (Nominal Alert Driving)
        if candidate_state == DrowsinessState.NORMAL and not reasons:
            reasons.append(
                ExplainableReason(
                    code=ReasonCode.ALERT_NORMAL,
                    message="Driver alert; head orientation and eye metrics within nominal ranges",
                )
            )

        # Fix 2: merge face-loss escalation into the arbitrated candidate.
        if face_loss_escalation is not None:
            fl_state, fl_reason = face_loss_escalation
            reasons = [r for r in reasons if r.code != ReasonCode.ALERT_NORMAL]
            if self.SEVERITY_MAP[fl_state] > self.SEVERITY_MAP[candidate_state]:
                candidate_state = fl_state
                reasons.insert(0, fl_reason)
            else:
                reasons.append(fl_reason)

        # ------------------------------------------------------------------
        # STEP 3: Hysteresis and Persistence State Machine
        # ------------------------------------------------------------------
        # Exiting INSUFFICIENT_DATA while an alert remains unresolved must restore
        # the unresolved alert level rather than dropping abruptly to NORMAL.
        if (
            self.current_state == DrowsinessState.INSUFFICIENT_DATA
            and self.alert_active
            and self._unresolved_alert_state is not None
        ):
            self.current_state = self._unresolved_alert_state

        current_sev = self.SEVERITY_MAP[self.current_state]
        candidate_sev = self.SEVERITY_MAP[candidate_state]
        if face_loss_escalation is not None and candidate_sev < current_sev:
            # Never de-escalate while the driver cannot be observed.
            candidate_state = self.current_state
            candidate_sev = current_sev
        candidate_primary_reason = reasons[0] if reasons else None
        candidate_has_ocular_reason = any(r.code in self.OCULAR_REASON_CODES for r in reasons)
        if candidate_sev > 0 and candidate_primary_reason is not None:
            self._last_elevated_reason = candidate_primary_reason

        # Alert Lifecycle (Timer 2 Initiation / Escalation)
        if candidate_sev >= 2:
            if not self.alert_active:
                self.alert_active = True
                self._unresolved_alert_state = candidate_state
                self._historical_reason = candidate_primary_reason
                self._alert_recovery_start_ts_ms = None
            else:
                if (
                    candidate_state == DrowsinessState.CRITICAL_WARNING
                    and self._unresolved_alert_state == DrowsinessState.DROWSINESS_WARNING
                ):
                    self._unresolved_alert_state = DrowsinessState.CRITICAL_WARNING
                    self._historical_reason = candidate_primary_reason
                self._alert_recovery_start_ts_ms = None

        # Timer 1: State Machine (Hysteresis & Recovery)
        # Case A: Escalation (Immediate or Zero-Delay for Critical)
        if candidate_sev > current_sev:
            self.current_state = candidate_state
            self._recovery_start_ts_ms = None
            self._recovery_candidate_sev = None
            if candidate_sev > 0 and candidate_has_ocular_reason:
                self._ocular_elevated_active = True
            elif candidate_sev == 0:
                self._ocular_elevated_active = False

        # Case B: De-escalation (Requires Continuous Recovery Cooldown)
        elif candidate_sev < current_sev:
            # An ocular-triggered elevated state cannot de-escalate while eyes are
            # unobservable (e.g. ocular occlusion while head pose remains viable).
            # E6: eyes the temporal analyzer verified open (from a valid EAR) are observed, even when
            # blink *timing* has a sampling gap; otherwise below ~4 FPS an eye-closure alert could
            # never de-escalate.
            ocular_unobservable = metrics.is_eye_closed is not False and (
                (not confidence.ocular_viable)
                or (
                    confidence.is_ocular_available is not None
                    and metrics.is_eye_closed is None
                )
            )
            if self._ocular_elevated_active and ocular_unobservable:
                self._recovery_start_ts_ms = None
                self._recovery_candidate_sev = None
            else:
                required_cooldown = self.recovery_attention_ms
                if current_sev == 3:  # CRITICAL -> lower
                    required_cooldown = self.recovery_critical_ms
                elif current_sev == 2:  # WARNING -> lower
                    required_cooldown = self.recovery_warning_ms

                if (
                    self._recovery_start_ts_ms is None
                    or self._recovery_candidate_sev is None
                    or candidate_sev > self._recovery_candidate_sev
                ):
                    # Start recovery or restart because candidate severity deteriorated
                    self._recovery_start_ts_ms = ts_ms
                    self._recovery_candidate_sev = candidate_sev
                elif candidate_sev < self._recovery_candidate_sev:
                    # Candidate severity improved: track improved severity without restarting timer
                    self._recovery_candidate_sev = candidate_sev

                elapsed_recovery = ts_ms - self._recovery_start_ts_ms
                if elapsed_recovery >= required_cooldown:
                    # Cooldown satisfied, safely downgrade state
                    self.current_state = candidate_state
                    self._recovery_start_ts_ms = None
                    self._recovery_candidate_sev = None
                    if candidate_sev == 0:
                        self._ocular_elevated_active = False
                    elif candidate_has_ocular_reason:
                        self._ocular_elevated_active = True
                else:
                    # Still within cooldown; hold elevated state to prevent alert flapping
                    pass

        # Case C: State matches candidate
        else:
            self._recovery_start_ts_ms = None
            self._recovery_candidate_sev = None
            if candidate_sev > 0 and candidate_has_ocular_reason:
                self._ocular_elevated_active = True
            elif candidate_sev == 0:
                self._ocular_elevated_active = False

        # Timer 2: Alert Resolution Cooldown
        if self.alert_active:
            required_alert_cooldown = (
                self.recovery_critical_ms
                if self._unresolved_alert_state == DrowsinessState.CRITICAL_WARNING
                else self.recovery_warning_ms
            )

            if self._alert_recovery_start_ts_ms is None:
                # Initiation requires: candidate == NORMAL, eyes verified open, reliable, face present
                if (
                    candidate_state == DrowsinessState.NORMAL
                    and metrics.is_eye_closed is False
                    and confidence.is_reliable
                    and metrics.has_face
                ):
                    self._alert_recovery_start_ts_ms = ts_ms
            else:
                # Continuation allows normal blinks (< 500ms) but cancels on prolonged blink, ATTENTION+, face lost, etc.
                completed_blink = metrics.completed_blink
                has_completed_prolonged_blink = (
                    completed_blink is not None
                    and completed_blink.is_binocular
                    and (
                        completed_blink.classification in (
                            BlinkClassification.PROLONGED,
                            BlinkClassification.MICROSLEEP_CANDIDATE,
                        )
                        or completed_blink.duration_ms > self.prolonged_blink_threshold_ms
                    )
                )
                if (
                    candidate_state == DrowsinessState.NORMAL
                    and metrics.is_eye_closed is not None
                    and metrics.active_closure_duration_ms < self.prolonged_blink_threshold_ms
                    and not has_completed_prolonged_blink
                    and confidence.is_reliable
                    and metrics.has_face
                ):
                    pass
                else:
                    self._alert_recovery_start_ts_ms = None

            if self._alert_recovery_start_ts_ms is not None:
                elapsed_alert_recovery = ts_ms - self._alert_recovery_start_ts_ms
                if elapsed_alert_recovery >= required_alert_cooldown:
                    self.alert_active = False
                    self._unresolved_alert_state = None
                    self._historical_reason = None
                    self._alert_recovery_start_ts_ms = None

        if self.current_state == DrowsinessState.NORMAL and not self.alert_active:
            self._last_elevated_reason = None

        primary_reason = reasons[0] if reasons else None
        nominal_or_context_codes = (
            ReasonCode.ALERT_NORMAL,
            ReasonCode.MIRROR_CHECK_CONTEXT,
            ReasonCode.DASHBOARD_CHECK_CONTEXT,
            ReasonCode.OCULAR_UNAVAILABLE,
            ReasonCode.LOW_FRAME_RATE,
        )
        if (
            self.SEVERITY_MAP[self.current_state] > candidate_sev
            and (primary_reason is None or primary_reason.code in nominal_or_context_codes)
        ):
            # During hysteresis cooldown hold, retain the most recent elevated reason
            # (falling back to historical alert reason) rather than emitting a nominal or
            # contextual glance reason for an elevated drowsiness state.
            held_reason = self._last_elevated_reason or self._historical_reason
            if held_reason is not None:
                primary_reason = held_reason

        is_alert_recovering = bool(self.alert_active and self._alert_recovery_start_ts_ms is not None)

        return DecisionResult(
            timestamp_ms=ts_ms,
            state=self.current_state,
            severity=self.SEVERITY_MAP[self.current_state],
            reasons=reasons,
            primary_reason=primary_reason,
            is_mirror_check_context=bool(
                self.mirror_suppression_enabled and metrics.is_mirror_check_context
            ),
            alert_active=self.alert_active,
            unresolved_alert_state=self._unresolved_alert_state,
            historical_reason=self._historical_reason,
            is_alert_recovering=is_alert_recovering,
            # DEGRADED once the eyes have been unmeasurable past the same grace used for sensor
            # faults, so a single bad frame does not flicker the state.
            operational_state=(
                OperationalState.DEGRADED
                if is_face_lost
                or metrics.is_low_frame_rate
                or ocular_unavailable_ms >= self.sensor_unreliable_grace_ms
                else OperationalState.MONITORING_ACTIVE
            ),
        )

    def reset(self) -> None:
        """Reset decision state for a new session."""
        self.current_state = DrowsinessState.NORMAL
        self._recovery_start_ts_ms = None
        self._recovery_candidate_sev = None
        self._stable_face_start_ts_ms = None
        self._sensor_unreliable_start_ts_ms = None
        self._ocular_unavailable_start_ts_ms = None
        self._prev_ts_ms = None
        self.alert_active = False
        self._unresolved_alert_state = None
        self._historical_reason = None
        self._last_elevated_reason = None
        self._alert_recovery_start_ts_ms = None
        self._ocular_elevated_active = False
