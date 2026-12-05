"""
DriveGuard — Unified Baseline Drowsiness Intelligence Engine (Phase 6).

Coordinates the multi-signal confidence evaluation, multi-window temporal analysis,
and deterministic decision engine to produce immutable, explainable drowsiness assessments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from backend.app.camera.frame_quality import FrameQualityResult
from backend.app.features.blink_detector import BlinkState
from backend.app.features.feature_extractor import DriverFeatures
from backend.app.intelligence.confidence import (
    ConfidenceAssessment,
    SignalConfidenceEvaluator,
)
from backend.app.intelligence.decision_engine import DecisionEngine, DecisionResult
from backend.app.intelligence.reason_codes import (
    DrowsinessState,
    ExplainableReason,
    OperationalState,
)
from backend.app.intelligence.temporal_analyzer import TemporalAnalyzer, TemporalMetrics
from backend.app.vision.face_landmarker import FaceLandmarkStatus


@dataclass(frozen=True)
class DrowsinessAssessment:
    """
    Immutable comprehensive result emitted for each frame by the DrowsinessEngine.
    """
    timestamp_ms: float
    state: DrowsinessState
    severity: int
    decision: DecisionResult
    temporal_metrics: TemporalMetrics
    confidence: ConfidenceAssessment
    is_mirror_check_context: bool
    alert_active: bool = False
    unresolved_alert_state: Optional[DrowsinessState] = None
    historical_reason: Optional[ExplainableReason] = None
    is_alert_recovering: Optional[bool] = None
    operational_state: OperationalState = OperationalState.MONITORING_ACTIVE

    @property
    def is_alert_active(self) -> bool:
        return self.alert_active

    @property
    def primary_reason(self) -> Optional[ExplainableReason]:
        return self.decision.primary_reason

    @property
    def primary_reason_text(self) -> str:
        if self.decision.primary_reason is not None:
            return str(self.decision.primary_reason)
        return "Normal"

    @property
    def status_color_bgr(self) -> Tuple[int, int, int]:
        """OpenCV BGR color mapping for HUD display."""
        if self.state == DrowsinessState.NORMAL:
            return (34, 197, 94)    # Emerald-500 (Green)
        elif self.state == DrowsinessState.ATTENTION:
            return (8, 179, 234)    # Amber-500 (Yellow in BGR)
        elif self.state == DrowsinessState.DROWSINESS_WARNING:
            return (22, 115, 249)   # Orange-500 (in BGR)
        elif self.state == DrowsinessState.CRITICAL_WARNING:
            return (68, 68, 239)    # Red-500 (Alert in BGR)
        else:  # INSUFFICIENT_DATA
            return (148, 163, 184)  # Slate-400


class DrowsinessEngine:
    """
    High-level orchestrator for the DriveGuard Phase 6 intelligence subsystem.
    """

    def __init__(
        self,
        sustained_closure_threshold_ms: Optional[float] = None,
        extended_closure_threshold_ms: Optional[float] = None,
        perclos_warning_threshold_pct: Optional[float] = None,
        perclos_attention_threshold_pct: Optional[float] = None,
        severe_perclos_threshold_pct: Optional[float] = None,
        prolonged_blink_threshold_ms: Optional[float] = None,
        off_road_distraction_limit_ms: Optional[float] = None,
        recovery_critical_ms: Optional[float] = None,
        recovery_warning_ms: Optional[float] = None,
        recovery_attention_ms: Optional[float] = None,
        face_loss_grace_ms: float = 1000.0,
        sensor_unreliable_grace_ms: float = 1000.0,
        max_sampling_gap_ms: float = 250.0,
        sensitivity_level: str = "STANDARD",
        mirror_suppression_enabled: bool = True,
        max_closure_bridge_ms: float = 2000.0,
        face_loss_attention_ms: Optional[float] = 3000.0,
        face_loss_warning_ms: Optional[float] = 10000.0,
    ) -> None:
        self.temporal_analyzer = TemporalAnalyzer(
            max_sampling_gap_ms=max_sampling_gap_ms,
            max_closure_bridge_ms=max_closure_bridge_ms,
        )
        self.confidence_evaluator = SignalConfidenceEvaluator()
        self.decision_engine = DecisionEngine(
            sustained_closure_threshold_ms=sustained_closure_threshold_ms,
            extended_closure_threshold_ms=extended_closure_threshold_ms,
            perclos_warning_threshold_pct=perclos_warning_threshold_pct,
            perclos_attention_threshold_pct=perclos_attention_threshold_pct,
            severe_perclos_threshold_pct=severe_perclos_threshold_pct,
            prolonged_blink_threshold_ms=prolonged_blink_threshold_ms,
            off_road_distraction_limit_ms=off_road_distraction_limit_ms,
            recovery_critical_ms=recovery_critical_ms,
            recovery_warning_ms=recovery_warning_ms,
            recovery_attention_ms=recovery_attention_ms,
            face_loss_grace_ms=face_loss_grace_ms,
            sensor_unreliable_grace_ms=sensor_unreliable_grace_ms,
            max_sampling_gap_ms=max_sampling_gap_ms,
            sensitivity_level=sensitivity_level,
            mirror_suppression_enabled=mirror_suppression_enabled,
            face_loss_attention_ms=face_loss_attention_ms,
            face_loss_warning_ms=face_loss_warning_ms,
        )

    def apply_sensitivity_preset(self, sensitivity_level: str) -> str:
        """Apply a canonical HIGH | STANDARD | RELAXED sensitivity preset to the DecisionEngine."""
        return self.decision_engine.apply_sensitivity_preset(sensitivity_level)

    def set_mirror_suppression(self, enabled: bool) -> None:
        """Enable or disable context-aware mirror check suppression."""
        self.decision_engine.set_mirror_suppression(enabled)

    def evaluate(
        self,
        features: DriverFeatures,
        quality: Optional[FrameQualityResult] = None,
        *,
        is_profile_calibrated: bool = True,
        is_calibrating: bool = False,
    ) -> DrowsinessAssessment:
        """
        Execute full intelligence arbitration for a single frame.
        """
        # 1. Evaluate upstream sensing confidence
        confidence_res = self.confidence_evaluator.evaluate(features=features, quality=quality)

        # 2. Accumulate temporal observations across sliding windows
        # Pass explicit ocular-channel viability so unrelated head-pose or mild-blur
        # confidence penalties cannot silently suppress eye-closure tracking, while
        # preserving resilience when blink kinematics confirms closure during a single
        # degenerate EAR frame (and still gating off severely degraded optical frames).
        is_optical_and_face_viable = (
            features.has_face
            and features.face_status in (
                FaceLandmarkStatus.TRACKING,
                FaceLandmarkStatus.OCCLUDED_OR_MARGINAL,
            )
            and (quality is None or quality.is_viable_for_inference)
        )
        # Fix 1: a blink-kinematics gap (UNCERTAIN_GAP) only means blink *timing* is
        # unreliable; a valid EAR measurement is still a valid open/closed observation.
        # Without this, sustained low FPS (every frame > 250 ms apart) disabled eye-closure
        # tracking entirely.
        blink_kinematics_ok = (
            not features.blink.sampling_gap_detected
            and features.blink.state != BlinkState.UNCERTAIN_GAP
        )
        ocular_tracking_viable = is_profile_calibrated and (
            confidence_res.ocular_viable
            or (
                is_optical_and_face_viable
                and (features.ear.is_valid or blink_kinematics_ok)
            )
        )
        temporal_res = self.temporal_analyzer.update(
            features=features,
            is_reliable=confidence_res.is_reliable and is_profile_calibrated,
            is_ocular_viable=ocular_tracking_viable,
        )

        # 3. Arbitrate alert state through deterministic decision engine
        decision_res = self.decision_engine.evaluate(
            metrics=temporal_res,
            confidence=confidence_res,
            is_profile_calibrated=is_profile_calibrated,
            is_calibrating=is_calibrating,
        )

        return DrowsinessAssessment(
            timestamp_ms=features.timestamp_ms,
            state=decision_res.state,
            severity=decision_res.severity,
            decision=decision_res,
            temporal_metrics=temporal_res,
            confidence=confidence_res,
            is_mirror_check_context=decision_res.is_mirror_check_context,
            alert_active=decision_res.alert_active,
            unresolved_alert_state=decision_res.unresolved_alert_state,
            historical_reason=decision_res.historical_reason,
            is_alert_recovering=decision_res.is_alert_recovering,
            operational_state=decision_res.operational_state,
        )

    def reset(self) -> None:
        """Reset all internal state across temporal analyzer, confidence, and decision engine."""
        self.temporal_analyzer.reset()
        self.confidence_evaluator.reset()
        self.decision_engine.reset()
