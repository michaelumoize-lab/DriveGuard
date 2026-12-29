"""
DriveGuard — PDBP Threshold Formulas, Structural Validation & Runtime Snapshot Types.

Extracted from `feature_extractor.py` to keep profile validation, mathematical
feasibility checks, and rollback snapshot records self-contained and easy to audit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from backend.app.features.blink_detector import BlinkState
from backend.app.features.head_pose import PoseZone, is_valid_rotation_matrix

# How far the personal "eyes closed" line is lowered from the original PDBP formula.
# 0.85 = 15 % lower, to stop slightly narrowed eyes counting as closed. 1.0 = the original line.
# Keep equal to CLOSURE_LINE_SCALE in `frontend/lib/ai/pdbp-calibration.ts`.
# Reason and undo steps: docs/evaluation/CLOSURE_LINE_CHANGE.md
CLOSURE_LINE_SCALE: float = 0.85

# Every scale a saved profile may have been written with. Profiles store the line next to the eye
# measurements it came from, so these stay loadable after the scale is changed or undone.
KNOWN_CLOSURE_LINE_SCALES: Tuple[float, ...] = (1.0, 0.85)

MIN_CLOSURE_THRESHOLD: float = 0.12
MAX_CLOSURE_THRESHOLD: float = 0.22


def compute_original_closure_threshold(ear_median: float, ear_mad_scaled: float) -> float:
    """The PDBP closure line before CLOSURE_LINE_SCALE is applied (also the calibration fit check's limit)."""
    raw_c = min(ear_median * 0.76, ear_median - 2.3 * ear_mad_scaled)
    return float(np.clip(raw_c, MIN_CLOSURE_THRESHOLD, MAX_CLOSURE_THRESHOLD))


def compute_closure_threshold(ear_median: float, ear_mad_scaled: float, scale: Optional[float] = None) -> float:
    """
    The one PDBP closure-threshold formula (D3: every other module calls this):
      c0 = clip(min(ear_median * 0.76, ear_median - 2.3 * ear_mad_scaled), 0.12, 0.22)
      c = max(0.12, c0 * CLOSURE_LINE_SCALE)
    Mirrored in TypeScript (`frontend/lib/ai/pdbp-calibration.ts`) and checked by the
    golden parity harness. ``scale`` replaces CLOSURE_LINE_SCALE when given.
    """
    line_scale = CLOSURE_LINE_SCALE if scale is None else scale
    return max(MIN_CLOSURE_THRESHOLD, compute_original_closure_threshold(ear_median, ear_mad_scaled) * line_scale)


def stored_closure_threshold_discrepancy(stored: float, ear_median: float, ear_mad_scaled: float) -> float:
    """Distance from a saved closure line to the nearest one a known scale gives for these measurements."""
    scales = (CLOSURE_LINE_SCALE, *KNOWN_CLOSURE_LINE_SCALES)
    return min(abs(stored - compute_closure_threshold(ear_median, ear_mad_scaled, scale)) for scale in scales)


def compute_zone_thresholds(
    ear_median: float,
    ear_mad_scaled: float,
) -> Tuple[float, float, float, bool]:
    """
    Compute dynamic closure threshold, reopening threshold, and feasibility for an EAR baseline.

    Closure line: see `compute_closure_threshold` (c0 = before scaling, c = after).

    Reopening line (moves down with the closure line, so the gap between them is unchanged):
      r0 = min(0.30, max(c0 + 0.025, min(ear_median * 0.82, ear_median - 0.015)))
      r = c + (r0 - c0)

    Feasibility requirements:
      span = ear_median - c >= 0.040
      c < r
      r - c >= 0.025
      ear_median - r >= 0.015
    """
    c0 = compute_original_closure_threshold(ear_median, ear_mad_scaled)
    r0 = min(0.30, max(c0 + 0.025, min(ear_median * 0.82, ear_median - 0.015)))
    c = compute_closure_threshold(ear_median, ear_mad_scaled)
    r = c + (r0 - c0)
    span = ear_median - c

    is_feasible = bool(
        (span >= 0.040 - 1e-9) and (c < r) and (r - c >= 0.025 - 1e-9) and (ear_median - r >= 0.015 - 1e-9)
    )
    return c, r, span, is_feasible


class ActivationStatus(str, Enum):
    """Status of profile activation and transition state."""

    ACTIVE = "ACTIVE"
    PENDING = "PENDING"
    FAILED = "FAILED"
    NONE = "NONE"


@dataclass
class RuntimeSnapshot:
    """Captured runtime state across DriverFeatureExtractor and BlinkKinematicsDetector."""

    # Extractor state (16)
    profile: Optional[Any]
    active_snapshot: Optional[Any]
    is_profile_feasible: bool
    zone_thresholds: Dict[PoseZone, Tuple[float, float]]
    current_active_thresholds: Optional[Tuple[float, float]]
    latched_thresholds: Optional[Tuple[float, float]]
    pending_thresholds: Optional[Tuple[float, float]]
    pending_profile_switch: bool
    pending_profile_disable: bool
    next_profile: Optional[Any]
    next_snapshot: Optional[Any]
    next_zone_thresholds: Dict[PoseZone, Tuple[float, float]]
    neutral_pitch_deg: float
    neutral_yaw_deg: float
    neutral_rot_mat: Optional[np.ndarray]
    neutral_is_mirrored: Optional[bool] = None

    # Detector state (24)
    closure_threshold: float = 0.20
    reopen_threshold: float = 0.23
    state: BlinkState = BlinkState.OPEN
    prev_ts: Optional[float] = None
    prev_ear: Optional[float] = None
    blink_start_ts: Optional[float] = None
    closing_entry_ts: Optional[float] = None
    closure_start_ts: Optional[float] = None
    reopening_entry_ts: Optional[float] = None
    closing_onset_ear: float = 0.30
    closing_min_ear: float = 0.30
    closing_last_progress_ts: Optional[float] = None
    closing_reanchored: bool = False
    min_ear: float = 1.0
    min_ear_ts: Optional[float] = None
    open_ear_before: float = 0.30
    last_open_ear: Optional[float] = None
    was_left_closed: bool = False
    was_right_closed: bool = False
    is_left_censored: bool = False
    total_blinks: int = 0
    prolonged_blinks: int = 0
    recent_duration_ms: Optional[float] = None
    recent_rcr: Optional[float] = None


# Fix 10: PERCLOS P80 counts time the eyelid is >= 80 % closed. With open EAR `o` and
# fully-closed EAR `c`, the P80 line is EAR_P80 = o - 0.8 * (o - c) = o * (1 - 0.8 * f),
# where f = (o - c) / o is the fraction of the open EAR lost at full closure.
# f is estimated from the driver's measured blink amplitude (>= 3 blinks); otherwise a
# population value is used. Blink minima sampled at ~15-30 fps under-read full closure,
# so the measured fraction is clamped to a plausible range.
POPULATION_CLOSED_FRACTION: float = 0.75
MIN_CLOSED_FRACTION: float = 0.55
MAX_CLOSED_FRACTION: float = 0.90
MIN_BLINKS_FOR_MEASURED_AMPLITUDE: int = 3


def estimate_closed_fraction(
    blink_amplitude: Optional[float],
    blinks_sampled: int,
    center_open_ear: Optional[float],
) -> float:
    """Fraction of the open EAR lost at full closure (see Fix 10 note above)."""
    if (
        blink_amplitude is not None
        and blinks_sampled >= MIN_BLINKS_FOR_MEASURED_AMPLITUDE
        and center_open_ear is not None
        and center_open_ear > 0.0
        and math.isfinite(blink_amplitude)
    ):
        return float(np.clip(blink_amplitude / center_open_ear, MIN_CLOSED_FRACTION, MAX_CLOSED_FRACTION))
    return POPULATION_CLOSED_FRACTION


def compute_perclos_p80_threshold(
    open_ear: float,
    closure_threshold: float,
    closed_fraction: float = POPULATION_CLOSED_FRACTION,
) -> float:
    """
    EAR below which the eye counts as >= 80 % closed for PERCLOS (P80).
    Never above the blink/closure threshold, so P80 is always the stricter test.
    """
    if not (math.isfinite(open_ear) and open_ear > 0.0):
        return float(closure_threshold)
    p80 = open_ear * (1.0 - 0.8 * float(closed_fraction))
    return float(min(closure_threshold, max(0.0, p80)))


def validate_profile_structure(profile: Any) -> Tuple[bool, str]:
    """
    Validate structure, types, and values of a DriverBehaviourProfile or ImmutableProfileSnapshot.
    Rejects booleans/floats for sample counts, non-finite values, and invalid zones.
    """
    from backend.app.ai.pdbp_models import (
        DriverBehaviourProfile,
        ImmutableProfileSnapshot,
        ImmutableZoneBaseline,
        ZoneBaseline,
    )

    if not isinstance(profile, (DriverBehaviourProfile, ImmutableProfileSnapshot)):
        return False, f"Expected DriverBehaviourProfile or ImmutableProfileSnapshot, got {type(profile).__name__}"

    if not (isinstance(profile.calibration_mode, str) and profile.calibration_mode.strip()):
        return False, "Profile has invalid or empty calibration_mode"

    if profile.calibration_mode.strip().upper() == "UNCALIBRATED_DEFAULT":
        return False, "Uncalibrated default profile cannot activate personalized ocular monitoring"

    if getattr(profile, "is_calibrated", None) is False:
        return False, "Profile is marked is_calibrated=False and cannot activate ocular monitoring"

    if not math.isfinite(profile.center_ear_median) or profile.center_ear_median <= 0.0:
        return False, f"Invalid center_ear_median: {profile.center_ear_median}"

    if not math.isfinite(profile.center_ear_mad_scaled) or profile.center_ear_mad_scaled <= 0.0:
        return False, f"Invalid center_ear_mad_scaled: {profile.center_ear_mad_scaled}"

    if not (math.isfinite(profile.neutral_pitch_deg) and math.isfinite(profile.neutral_yaw_deg)):
        return False, "Neutral head pose angles must be finite numbers"

    rot_mat = profile.neutral_rot_mat
    if rot_mat is not None:
        if not isinstance(rot_mat, np.ndarray):
            return False, f"Profile neutral_rot_mat must be a numpy.ndarray, got {type(rot_mat).__name__}"
        if rot_mat.dtype == bool or not np.issubdtype(rot_mat.dtype, np.number):
            return False, "Profile neutral_rot_mat contains non-numeric values"
        if not is_valid_rotation_matrix(rot_mat):
            return False, "Profile neutral_rot_mat is not a valid 3x3 SO(3) rotation matrix"

    if not isinstance(profile.zone_baselines, (dict, Mapping)) or not profile.zone_baselines:
        return False, "Profile zone_baselines must be a non-empty mapping"

    # Check for CENTER zone baseline
    center_key = None
    for zk in profile.zone_baselines:
        name = zk.value if isinstance(zk, PoseZone) else str(zk)
        if name == "CENTER":
            center_key = zk
            break

    if center_key is None:
        return False, "Profile lacks a mandatory CENTER zone baseline"

    # Validate each zone baseline
    for zk, zb in profile.zone_baselines.items():
        zk_name = zk.value if isinstance(zk, PoseZone) else str(zk)
        if not isinstance(zb, (ZoneBaseline, ImmutableZoneBaseline)):
            return False, f"Zone '{zk_name}' baseline is not a ZoneBaseline or ImmutableZoneBaseline instance"

        # Strict integer check for sample_count (reject bool, float, str)
        if isinstance(zb.sample_count, bool) or not isinstance(zb.sample_count, int):
            return False, f"Zone '{zk_name}' sample_count must be an integer, got {type(zb.sample_count).__name__}"

        if zb.sample_count < 0:
            return False, f"Zone '{zk_name}' sample_count cannot be negative ({zb.sample_count})"

        if not math.isfinite(zb.ear_median) or zb.ear_median <= 0.0:
            return False, f"Zone '{zk_name}' has non-finite or non-positive ear_median: {zb.ear_median}"

        if not math.isfinite(zb.ear_mad_scaled) or zb.ear_mad_scaled <= 0.0:
            return False, f"Zone '{zk_name}' has non-finite or non-positive ear_mad_scaled: {zb.ear_mad_scaled}"

        if not (math.isfinite(zb.pitch_median_deg) and math.isfinite(zb.yaw_median_deg)):
            return False, f"Zone '{zk_name}' has non-finite neutral angles"

        # Verify dynamic_closure_threshold property consistency
        expected_c = compute_closure_threshold(zb.ear_median, zb.ear_mad_scaled)
        if abs(zb.dynamic_closure_threshold - expected_c) > 1e-4:
            return False, (
                f"Zone '{zk_name}' dynamic_closure_threshold ({zb.dynamic_closure_threshold}) "
                f"inconsistent with formula ({expected_c:.4f})"
            )

    return True, "Profile structurally valid"


def evaluate_profile_feasibility(
    profile: Any,
) -> Tuple[bool, str, Dict[PoseZone, Tuple[float, float]]]:
    """
    Evaluate mathematical feasibility of CENTER and peripheral zones.
    Implements zone selection and fallback hierarchy.
    """
    center_zb = None
    for zk, zb in profile.zone_baselines.items():
        name = zk.value if isinstance(zk, PoseZone) else str(zk)
        if name == "CENTER":
            center_zb = zb
            break

    if center_zb is None:
        return False, "Missing CENTER baseline", {}

    if center_zb.sample_count <= 0:
        return (
            False,
            f"Infeasible CENTER zone: requires empirical samples (sample_count={center_zb.sample_count} <= 0)",
            {},
        )

    c_center, r_center, span_center, center_feasible = compute_zone_thresholds(
        center_zb.ear_median, center_zb.ear_mad_scaled
    )

    if not center_feasible:
        return (
            False,
            f"Infeasible CENTER zone: median={center_zb.ear_median:.4f}, cutoff={c_center:.4f}, span={span_center:.4f} < 0.040",
            {},
        )

    thresholds: Dict[PoseZone, Tuple[float, float]] = {
        PoseZone.CENTER: (c_center, r_center),
        PoseZone.UNKNOWN: (c_center, r_center),
    }

    # Evaluate peripheral zones
    peripheral_zones = (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR, PoseZone.DASHBOARD)
    for pz in peripheral_zones:
        pzb = None
        for zk, zb in profile.zone_baselines.items():
            name = zk.value if isinstance(zk, PoseZone) else str(zk)
            if name == pz.value:
                pzb = zb
                break

        if pzb is None or pzb.sample_count == 0:
            # Backfilled zone -> use empirical CENTER thresholds
            thresholds[pz] = (c_center, r_center)
        else:
            c_p, r_p, _span_p, p_feasible = compute_zone_thresholds(pzb.ear_median, pzb.ear_mad_scaled)
            if p_feasible:
                thresholds[pz] = (c_p, r_p)
            else:
                # Infeasible empirical peripheral zone -> fallback to empirical CENTER
                thresholds[pz] = (c_center, r_center)

    return True, "Feasible", thresholds
