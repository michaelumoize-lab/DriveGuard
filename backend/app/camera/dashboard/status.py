"""
DriveGuard - What the driver status card says, and the alert limits of the active preset.

Pure functions with no drawing. Everything is read from the frame result or the running engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from backend.app.alerts import AlertState, can_judge_driver
from backend.app.camera.dashboard.theme import ALERT_TONES
from backend.app.camera.hud.drawing import sanitize_ascii
from backend.app.intelligence.reason_codes import DrowsinessState, OperationalState, ReasonCode

# Reason codes that describe context rather than a fatigue finding.
_CONTEXT_REASON_CODES = frozenset({ReasonCode.ALERT_NORMAL})


@dataclass(frozen=True)
class StatusCard:
    """What the alert card shows: a title, an optional right-hand tag and up to three lines."""

    title: str
    tone: str
    tag: str = ""
    lines: Tuple[str, ...] = ()
    progress: Optional[float] = None


@dataclass(frozen=True)
class PresetLimits:
    """Limits read from the running DecisionEngine (they follow the sensitivity preset)."""

    sensitivity: str
    sustained_closure_ms: float
    prolonged_blink_ms: float
    off_road_ms: float
    mirror_zone_off_road_ms: float
    perclos_attention_pct: float
    perclos_warning_pct: float
    severe_perclos_pct: float
    mirror_suppression_enabled: bool
    recovery_ms: dict


def read_preset_limits(service: Any) -> Optional[PresetLimits]:
    """Read the active preset limits from the service's DecisionEngine, or None if unavailable."""
    engine = getattr(getattr(service, "drowsiness_engine", None), "decision_engine", None)
    if engine is None:
        return None
    return PresetLimits(
        sensitivity=str(engine.sensitivity_level),
        sustained_closure_ms=float(engine.sustained_closure_threshold_ms),
        prolonged_blink_ms=float(engine.prolonged_blink_threshold_ms),
        off_road_ms=float(engine.off_road_distraction_limit_ms),
        mirror_zone_off_road_ms=float(engine.mirror_zone_distraction_limit_ms),
        perclos_attention_pct=float(engine.perclos_attention_threshold_pct),
        perclos_warning_pct=float(engine.perclos_warning_threshold_pct),
        severe_perclos_pct=float(engine.severe_perclos_threshold_pct),
        mirror_suppression_enabled=bool(engine.mirror_suppression_enabled),
        recovery_ms={
            AlertState.CRITICAL: float(engine.recovery_critical_ms),
            AlertState.WARNING: float(engine.recovery_warning_ms),
            AlertState.ATTENTION: float(engine.recovery_attention_ms),
        },
    )


def active_off_road_limit_ms(limits: PresetLimits, is_in_mirror_zone: bool) -> float:
    """Same selection DecisionEngine makes: the longer mirror limit applies inside a mirror zone."""
    if limits.mirror_suppression_enabled and is_in_mirror_zone:
        return max(limits.mirror_zone_off_road_ms, limits.off_road_ms)
    return limits.off_road_ms


def _reason_lines(
    active_reason: Any,
    decision_reasons: Sequence[Any],
    max_lines: int = 3,
) -> Tuple[str, ...]:
    """Main reason first, then other distinct non-context reasons from this frame."""
    lines: List[str] = []
    seen_codes = set()
    candidates = ([active_reason] if active_reason is not None else []) + list(decision_reasons or [])
    for reason in candidates:
        code = getattr(reason, "code", None)
        message = getattr(reason, "message", None)
        if code in _CONTEXT_REASON_CODES or not message or code in seen_codes:
            continue
        seen_codes.add(code)
        lines.append(("" if not lines else "also: ") + sanitize_ascii(str(message)))
        if len(lines) >= max_lines:
            break
    return tuple(lines)


def resolve_status_card(
    *,
    operational_state: Any,
    drowsiness_state: Any,
    alert_state: AlertState,
    is_recovering: bool,
    active_reason: Any = None,
    decision_reasons: Sequence[Any] = (),
    primary_reason_text: Optional[str] = None,
    calibration_progress: Optional[tuple] = None,
    has_face: bool = True,
    face_lost_ms: float = 0.0,
    face_lost_while_closed: bool = False,
    face_lost_after_head_drop: bool = False,
    recovery_ms: Optional[float] = None,
) -> StatusCard:
    """
    Map engine state to the alert card. Order matters:
      1. ERROR / calibrating / calibration required (no alerts are possible in these states)
      2. an active alert (ATTENTION or higher) - never hidden behind a sensor problem, because the
         engine can keep an alert latched while the face is lost (e.g. lost while eyes were closed)
      3. DEGRADED / insufficient data - so the card never reads NORMAL while the engine cannot judge
      4. NORMAL
    """
    op_value = getattr(operational_state, "value", operational_state)
    drowsy_value = getattr(drowsiness_state, "value", drowsiness_state)
    can_judge = can_judge_driver(operational_state, drowsiness_state)

    if op_value == OperationalState.ERROR.value:
        return StatusCard("ERROR", "error", lines=(sanitize_ascii(primary_reason_text or "Monitoring stopped"),))

    if calibration_progress is not None or op_value == OperationalState.CALIBRATING.value:
        if calibration_progress is not None:
            step, total, ratio, instruction, _aligned, feedback = calibration_progress
            instruction_text = sanitize_ascii(str(instruction))
            if "]: " in instruction_text:
                instruction_text = instruction_text.split("]: ", 1)[1].strip()
            lines = tuple(text for text in (instruction_text, sanitize_ascii(str(feedback or ""))) if text)
            return StatusCard(
                f"CALIBRATING {step} / {total}",
                "info",
                tag="[C] cancel",
                lines=lines,
                progress=max(0.0, min(1.0, float(ratio))),
            )
        return StatusCard("CALIBRATING", "info", tag="[C] cancel")

    if op_value == OperationalState.CALIBRATION_REQUIRED.value:
        return StatusCard(
            "CALIBRATION REQUIRED",
            "info",
            lines=("Alerts need your personal profile.", "Press [C] to start the 4-zone calibration."),
        )

    if alert_state != AlertState.NORMAL:
        severity = getattr(alert_state, "severity", 0)
        title = alert_state.value
        lines = list(_reason_lines(active_reason, decision_reasons))
        if is_recovering:
            title = f"{alert_state.value}  RECOVERING"
            needed = f" for {recovery_ms / 1000.0:.1f}s" if recovery_ms else ""
            lines.insert(0, f"Keep eyes open{needed} to clear the alert")
        if not can_judge:
            sensor_note = f"No face for {face_lost_ms / 1000.0:.1f}s" if not has_face else "Camera input degraded"
            lines.insert(0, sensor_note)
        return StatusCard(
            title,
            ALERT_TONES.get(alert_state, "attention"),
            tag=f"severity {severity} of 3",
            lines=tuple(lines[:3]),
        )

    if op_value == OperationalState.DEGRADED.value:
        return StatusCard(
            "DEGRADED",
            "attention",
            tag="sensor",
            lines=(sanitize_ascii(primary_reason_text or "Camera input is not reliable"),),
        )

    if drowsy_value == DrowsinessState.INSUFFICIENT_DATA.value:
        if not has_face:
            if face_lost_while_closed:
                context = "Lost while eyes were closed"
            elif face_lost_after_head_drop:
                context = "Lost after head drop"
            else:
                context = "Center your face in the camera"
            return StatusCard(f"NO FACE  {face_lost_ms / 1000.0:.1f}s", "neutral", lines=(context,))
        return StatusCard(
            "INSUFFICIENT DATA",
            "neutral",
            lines=(sanitize_ascii(primary_reason_text or "Not enough signal to judge"),),
        )

    lines = _reason_lines(active_reason, decision_reasons) or ("No fatigue indicators",)
    return StatusCard(AlertState.NORMAL.value, "normal", lines=lines[:3])


def format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    if total >= 3600:
        return f"{total // 3600:d}:{(total % 3600) // 60:02d}:{total % 60:02d}"
    return f"{total // 60:02d}:{total % 60:02d}"


def status_card_for_frame(frame_res: Any, service: Any, limits: Optional[PresetLimits]) -> StatusCard:
    assessment = frame_res.assessment
    metrics = assessment.temporal_metrics
    features = frame_res.features
    alert_manager = getattr(service, "alert_manager", None)
    return resolve_status_card(
        operational_state=frame_res.operational_state,
        drowsiness_state=assessment.state,
        alert_state=frame_res.alert_state,
        is_recovering=bool(frame_res.is_recovering),
        active_reason=getattr(alert_manager, "active_reason", None) if alert_manager is not None else None,
        decision_reasons=assessment.decision.reasons,
        primary_reason_text=(
            assessment.primary_reason.message if assessment.primary_reason is not None else frame_res.active_reason_text
        ),
        calibration_progress=frame_res.calibration_progress,
        has_face=bool(features is not None and features.has_face),
        face_lost_ms=float(metrics.face_lost_duration_ms),
        face_lost_while_closed=bool(metrics.face_lost_while_closed),
        face_lost_after_head_drop=bool(metrics.face_lost_after_head_drop),
        recovery_ms=limits.recovery_ms.get(frame_res.alert_state) if limits is not None else None,
    )
