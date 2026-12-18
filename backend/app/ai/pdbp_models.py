"""
DriveGuard — Personalised Driver Behaviour Profile (PDBP) Data Models & Fingerprinting.

Contains:
- Robust median + scaled MAD statistics (`compute_median_and_scaled_mad`, `compute_robust_z`)
- Mutable domain models (`ZoneBaseline`, `DriverBehaviourProfile`)
- Deeply frozen runtime snapshots (`ImmutableZoneBaseline`, `ImmutableProfileSnapshot`)
- Deterministic 64-char SHA-256 profile fingerprinting (`compute_canonical_profile_fingerprint`)
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple, Union

import numpy as np

from backend.app.core.time_utils import validate_iso_timestamp
from backend.app.features.head_pose import PoseZone


class BlinkEventLike(Protocol):
    """Structural protocol accepted by GuidedCalibrationSession for completed blinks."""

    duration_ms: float
    rcr: float
    amplitude: float
    is_binocular: bool


def compute_median_and_scaled_mad(
    values: List[float], min_floor: float = 0.01, eps: float = 1e-6
) -> Tuple[float, float]:
    """
    Compute (median, max(1.4826 * MAD + eps, min_floor)) for robust z-score normalization.
    """
    if not values:
        return 0.0, min_floor
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scaled_mad = max(1.4826 * mad + eps, min_floor)
    return med, scaled_mad


def compute_robust_z(
    x: float, median_val: float, scaled_mad: float, eps: float = 1e-6
) -> float:
    """
    Compute robust deviation score:
        z_r = (x - median(B)) / (1.4826 * MAD(B) + eps)
    """
    return float((x - median_val) / (scaled_mad + eps))


@dataclass
class ZoneBaseline:
    """Zone-specific EAR, asymmetry, and head-pose baseline."""

    zone: str
    ear_median: float
    ear_mad_scaled: float
    pitch_median_deg: float
    yaw_median_deg: float
    sample_count: int
    ear_left_median: Optional[float] = None
    ear_right_median: Optional[float] = None
    blendshape_open_median: Optional[float] = None
    confidence_median: Optional[float] = None

    @property
    def is_estimated(self) -> bool:
        """
        G6: True when this zone was NOT measured during calibration (step skipped or timed out)
        and its baseline was back-filled from the CENTER anchor (sample_count == 0).
        """
        return int(self.sample_count) <= 0

    @property
    def dynamic_closure_threshold(self) -> float:
        """Driver-specific and zone-specific eye closure cutoff."""
        raw = min(self.ear_median * 0.76, self.ear_median - 2.3 * self.ear_mad_scaled)
        return float(np.clip(raw, 0.12, 0.22))


@dataclass
class DriverBehaviourProfile:
    """
    Complete Personalised Driver Behaviour Profile (PDBP).
    Stores the immutable Calibration Anchor (B0) and the Drift-Clamped Rolling Baseline (Bt).
    """

    driver_id: str
    calibration_mode: str  # "FOUR_ZONE", "THREE_ZONE", or "CENTER_ONLY"
    # Primary Center Reference Baseline (B0)
    center_ear_median: float
    center_ear_mad_scaled: float
    # INFORMATIONAL ONLY (E1): blink duration / RCR / frequency summaries and
    # baseline_perclos_pct are stored for reports and research (and the legacy, research-only
    # risk engine) but no live DecisionEngine rule reads them; alert timing uses the preset's
    # population limits. Guarded by backend/tests/test_ocular_unavailable_state.py.
    blink_duration_median_ms: float
    blink_duration_mad_ms: float
    blink_rcr_median: float
    blink_rcr_mad: float
    blink_freq_median_per_min: float
    blink_freq_mad_per_min: float
    neutral_pitch_deg: float
    neutral_yaw_deg: float
    calibration_reliability: float
    # Per-zone baselines keyed by PoseZone value ("CENTER", "LEFT_MIRROR", "RIGHT_MIRROR", "DASHBOARD")
    zone_baselines: Dict[str, ZoneBaseline] = field(default_factory=dict)
    # Drift-clamped active center EAR baseline (Bt)
    active_center_ear_median: Optional[float] = None
    # Extended Temporal Cadence Baselines (2-Min Natural Blink Stream)
    baseline_perclos_pct: float = 3.5
    blink_amplitude_median: float = 0.14
    temporal_blinks_sampled: int = 0
    temporal_window_sec: float = 120.0
    sensitivity_level: str = "STANDARD"
    version: int = 1
    calibrated_at: Optional[str] = None
    neutral_rot_mat: Optional[np.ndarray] = None
    calibration_is_mirrored: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.active_center_ear_median is None:
            self.active_center_ear_median = self.center_ear_median

    def get_zone_baseline(self, zone: Union[PoseZone, str]) -> ZoneBaseline:
        """
        Return the baseline for `zone`, falling back to a scaled CENTER baseline if not present.
        Strictly validates that zone is either a canonical PoseZone enum member or a canonical
        PoseZone string value.
        """
        if isinstance(zone, PoseZone):
            zone_enum = zone
        elif isinstance(zone, str):
            try:
                zone_enum = PoseZone(zone)
            except ValueError:
                raise ValueError(
                    f"Invalid zone string: '{zone}'. Must be one of {[z.value for z in PoseZone]}."
                )
        else:
            raise TypeError(
                f"Zone must be a PoseZone enum or string, got {type(zone).__name__}: {zone!r}"
            )

        zone_key = zone_enum.value
        if zone_key in self.zone_baselines:
            return self.zone_baselines[zone_key]

        # Fallback scaling relative to primary CENTER baseline
        scale = 1.0
        if zone_enum in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR):
            scale = 0.92
        elif zone_enum == PoseZone.DASHBOARD:
            scale = 0.88

        return ZoneBaseline(
            zone=zone_key,
            ear_median=self.center_ear_median * scale,
            ear_mad_scaled=max(self.center_ear_mad_scaled, 0.015),
            pitch_median_deg=self.neutral_pitch_deg + (-12.0 if zone_enum == PoseZone.DASHBOARD else 0.0),
            yaw_median_deg=self.neutral_yaw_deg
            + (20.0 if zone_enum == PoseZone.LEFT_MIRROR else (-20.0 if zone_enum == PoseZone.RIGHT_MIRROR else 0.0)),
            sample_count=0,
        )

    def update_drift_safe_baseline(
        self,
        recent_open_ear: float,
        is_driver_alert: bool,
        camera_reliability: float,
        learning_rate: float = 0.005,
        max_drift_ratio: float = 0.08,
    ) -> bool:
        """
        Hybrid controlled baseline update:
        - Frozen during warnings, suspected drowsiness, or poor camera visibility.
        - Clamped within +/-8% of initial calibration anchor B0 so progressive fatigue
          is never learned as the driver's new normal.
        """
        if not is_driver_alert or camera_reliability < 0.78:
            return False

        current = self.active_center_ear_median or self.center_ear_median
        candidate = (1.0 - learning_rate) * current + learning_rate * recent_open_ear
        min_allowed = self.center_ear_median * (1.0 - max_drift_ratio)
        max_allowed = self.center_ear_median * (1.0 + max_drift_ratio)
        self.active_center_ear_median = float(np.clip(candidate, min_allowed, max_allowed))
        return True

    def save_json(self, path: str | Path) -> None:
        """Persist the driver's profile to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        if data.get("neutral_rot_mat") is not None:
            data["neutral_rot_mat"] = [
                [round(float(v), 6) for v in row] for row in data["neutral_rot_mat"]
            ]
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "DriverBehaviourProfile":
        """Load a saved driver profile from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        zones_raw = data.pop("zone_baselines", {})
        zones = {}
        for k, v in zones_raw.items():
            valid_keys = {
                "zone",
                "ear_median",
                "ear_mad_scaled",
                "pitch_median_deg",
                "yaw_median_deg",
                "sample_count",
                "ear_left_median",
                "ear_right_median",
                "blendshape_open_median",
                "confidence_median",
            }
            clean_v = {vk: vv for vk, vv in v.items() if vk in valid_keys}
            zones[k] = ZoneBaseline(**clean_v)

        valid_profile_keys = {
            "driver_id",
            "calibration_mode",
            "center_ear_median",
            "center_ear_mad_scaled",
            "blink_duration_median_ms",
            "blink_duration_mad_ms",
            "blink_rcr_median",
            "blink_rcr_mad",
            "blink_freq_median_per_min",
            "blink_freq_mad_per_min",
            "neutral_pitch_deg",
            "neutral_yaw_deg",
            "calibration_reliability",
            "active_center_ear_median",
            "baseline_perclos_pct",
            "blink_amplitude_median",
            "temporal_blinks_sampled",
            "temporal_window_sec",
            "sensitivity_level",
            "version",
            "neutral_rot_mat",
            "calibration_is_mirrored",
        }
        clean_data = {k: v for k, v in data.items() if k in valid_profile_keys}
        if clean_data.get("neutral_rot_mat") is not None:
            clean_data["neutral_rot_mat"] = np.asarray(clean_data["neutral_rot_mat"], dtype=np.float64)
        clean_data["calibrated_at"] = validate_iso_timestamp(data.get("calibrated_at"))
        return cls(**clean_data, zone_baselines=zones)

    @classmethod
    def create_default_uncalibrated(cls, driver_id: str = "default_driver") -> "DriverBehaviourProfile":
        """Create a reasonable population-average profile before personal calibration is run."""
        center_zone = ZoneBaseline(
            zone=PoseZone.CENTER.value,
            ear_median=0.285,
            ear_mad_scaled=0.020,
            pitch_median_deg=0.0,
            yaw_median_deg=0.0,
            sample_count=0,
        )
        return cls(
            driver_id=driver_id,
            calibration_mode="UNCALIBRATED_DEFAULT",
            center_ear_median=0.285,
            center_ear_mad_scaled=0.020,
            blink_duration_median_ms=235.0,
            blink_duration_mad_ms=40.0,
            blink_rcr_median=0.95,
            blink_rcr_mad=0.18,
            blink_freq_median_per_min=16.0,
            blink_freq_mad_per_min=4.5,
            neutral_pitch_deg=0.0,
            neutral_yaw_deg=0.0,
            calibration_reliability=0.50,
            zone_baselines={PoseZone.CENTER.value: center_zone},
            baseline_perclos_pct=3.5,
            blink_amplitude_median=0.14,
            temporal_blinks_sampled=0,
            temporal_window_sec=120.0,
        )


def _pack_float(v: Optional[float], field_name: str) -> bytes:
    if v is None:
        return b"\x00"
    if type(v) is bool:
        raise TypeError(f"Field '{field_name}' must be float, got bool {v!r}")
    try:
        f_val = float(v)
    except (TypeError, ValueError) as e:
        raise TypeError(f"Field '{field_name}' must be numeric: {e}")
    if not math.isfinite(f_val):
        raise ValueError(f"Field '{field_name}' contains non-finite float: {f_val}")
    if f_val == 0.0:
        f_val = 0.0
    return b"\x01" + struct.pack(">d", f_val)


def _pack_int(v: int, field_name: str) -> bytes:
    if type(v) is bool:
        raise TypeError(f"Field '{field_name}' must be int, got bool {v!r}")
    if not isinstance(v, (int, np.integer)):
        raise TypeError(f"Field '{field_name}' must be int, got {type(v).__name__}")
    return struct.pack(">q", int(v))


def _pack_str(v: Optional[str], field_name: str) -> bytes:
    if v is None:
        return b"\x00"
    if not isinstance(v, str):
        raise TypeError(f"Field '{field_name}' must be str, got {type(v).__name__}")
    encoded = v.encode("utf-8")
    return struct.pack(">I", len(encoded)) + encoded


def _pack_bool(v: bool, field_name: str) -> bytes:
    if type(v) is not bool and not isinstance(v, (bool, np.bool_)):
        raise TypeError(f"Field '{field_name}' must be bool, got {type(v).__name__}")
    return b"\x01" if bool(v) else b"\x00"


def _pack_matrix(mat: Any, field_name: str) -> bytes:
    if mat is None:
        return b"\x00"
    try:
        arr = np.asarray(mat, dtype=np.float64)
    except Exception as e:
        raise ValueError(f"Field '{field_name}' matrix conversion error: {e}")
    if arr.shape != (3, 3):
        raise ValueError(f"Field '{field_name}' must be 3x3, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Field '{field_name}' contains non-finite numbers")
    out = [b"\x01"]
    for row in arr:
        for val in row:
            f = float(val)
            if f == 0.0:
                f = 0.0
            out.append(struct.pack(">d", f))
    return b"".join(out)


def compute_canonical_profile_fingerprint(
    profile: Union[DriverBehaviourProfile, "ImmutableProfileSnapshot", Any]
) -> str:
    """
    Compute strict, deterministic 64-character SHA-256 fingerprint over all 24 profile fields
    and 11 zone fields, using big-endian IEEE 754 encoding and canonical key ordering.
    """
    h = hashlib.sha256()

    # 1. version: int
    h.update(_pack_int(profile.version, "version"))

    # 2. driver_id: str
    h.update(_pack_str(profile.driver_id, "driver_id"))

    # 3. calibrated_at: Optional[str]
    h.update(_pack_str(profile.calibrated_at, "calibrated_at"))

    # 4. is_calibrated: bool
    is_cal = getattr(profile, "is_calibrated", None)
    cal_mode = getattr(profile, "calibration_mode", None)
    if is_cal is None:
        is_cal = cal_mode is not None and cal_mode != "UNCALIBRATED_DEFAULT"
    h.update(_pack_bool(is_cal, "is_calibrated"))

    # 5. calibration_mode: str
    cal_mode_str = cal_mode or ("4ZONE" if is_cal else "UNCALIBRATED_DEFAULT")
    h.update(_pack_str(cal_mode_str, "calibration_mode"))

    # 6-15. float statistics
    h.update(_pack_float(profile.center_ear_median, "center_ear_median"))
    h.update(_pack_float(profile.center_ear_mad_scaled, "center_ear_mad_scaled"))
    h.update(_pack_float(profile.blink_duration_median_ms, "blink_duration_median_ms"))
    h.update(_pack_float(profile.blink_duration_mad_ms, "blink_duration_mad_ms"))
    h.update(_pack_float(profile.blink_rcr_median, "blink_rcr_median"))
    h.update(_pack_float(profile.blink_rcr_mad, "blink_rcr_mad"))
    h.update(_pack_float(profile.blink_freq_median_per_min, "blink_freq_median_per_min"))
    h.update(_pack_float(profile.blink_freq_mad_per_min, "blink_freq_mad_per_min"))
    h.update(_pack_float(profile.baseline_perclos_pct, "baseline_perclos_pct"))
    h.update(_pack_float(profile.blink_amplitude_median, "blink_amplitude_median"))

    # 16. temporal_blinks_sampled: int
    h.update(_pack_int(profile.temporal_blinks_sampled, "temporal_blinks_sampled"))

    # 17. temporal_window_sec: float
    h.update(_pack_float(profile.temporal_window_sec, "temporal_window_sec"))

    # 18. sensitivity_level: str
    h.update(_pack_str(profile.sensitivity_level, "sensitivity_level"))

    # 19-21. pose and reliability
    h.update(_pack_float(profile.neutral_pitch_deg, "neutral_pitch_deg"))
    h.update(_pack_float(profile.neutral_yaw_deg, "neutral_yaw_deg"))
    h.update(_pack_float(profile.calibration_reliability, "calibration_reliability"))

    # 22. active_center_ear_median: Optional[float]
    act_ear = getattr(profile, "active_center_ear_median", None)
    h.update(_pack_float(act_ear, "active_center_ear_median"))

    # 23. neutral_rot_mat
    rot_mat = getattr(profile, "neutral_rot_mat", None)
    if rot_mat is None and hasattr(profile, "_neutral_rot_mat_tuple"):
        rot_mat = profile._neutral_rot_mat_tuple
    h.update(_pack_matrix(rot_mat, "neutral_rot_mat"))

    # 23b. calibration_is_mirrored (only mixed into digest when explicitly set to preserve legacy fingerprints)
    cal_is_mirrored = getattr(profile, "calibration_is_mirrored", None)
    if cal_is_mirrored is not None:
        h.update(b"\x01" + _pack_bool(cal_is_mirrored, "calibration_is_mirrored"))

    # 24. zone_baselines
    zb_dict = profile.zone_baselines
    if not isinstance(zb_dict, (dict, Mapping)):
        raise TypeError(f"zone_baselines must be a mapping, got {type(zb_dict).__name__}")

    zone_keys = sorted(str(k.value if isinstance(k, PoseZone) else k) for k in zb_dict.keys())
    h.update(_pack_int(len(zone_keys), "zone_baselines_count"))
    for zk in zone_keys:
        zb = zb_dict[zk] if zk in zb_dict else zb_dict[PoseZone(zk)]
        h.update(_pack_str(zk, f"zone_key_{zk}"))
        h.update(_pack_str(zb.zone, f"{zk}.zone"))
        h.update(_pack_float(zb.ear_median, f"{zk}.ear_median"))
        h.update(_pack_float(zb.ear_mad_scaled, f"{zk}.ear_mad_scaled"))
        h.update(_pack_float(zb.pitch_median_deg, f"{zk}.pitch_median_deg"))
        h.update(_pack_float(zb.yaw_median_deg, f"{zk}.yaw_median_deg"))
        h.update(_pack_int(zb.sample_count, f"{zk}.sample_count"))
        h.update(_pack_float(zb.ear_left_median, f"{zk}.ear_left_median"))
        h.update(_pack_float(zb.ear_right_median, f"{zk}.ear_right_median"))
        h.update(_pack_float(zb.blendshape_open_median, f"{zk}.blendshape_open_median"))
        h.update(_pack_float(zb.confidence_median, f"{zk}.confidence_median"))
        h.update(_pack_float(zb.dynamic_closure_threshold, f"{zk}.dynamic_closure_threshold"))

    return h.hexdigest()


@dataclass(frozen=True)
class ImmutableZoneBaseline:
    """Immutable snapshot of a single spatial zone baseline."""

    zone: str
    ear_median: float
    ear_mad_scaled: float
    pitch_median_deg: float
    yaw_median_deg: float
    sample_count: int
    ear_left_median: Optional[float] = None
    ear_right_median: Optional[float] = None
    blendshape_open_median: Optional[float] = None
    confidence_median: Optional[float] = None

    @property
    def dynamic_closure_threshold(self) -> float:
        raw = min(self.ear_median * 0.76, self.ear_median - 2.3 * self.ear_mad_scaled)
        return float(np.clip(raw, 0.12, 0.22))


@dataclass(frozen=True)
class ImmutableProfileSnapshot:
    """
    Immutable, deeply frozen snapshot of a DriverBehaviourProfile.
    Guarantees that caller-owned profile mutations cannot modify queued or active runtime states.
    """

    driver_id: str
    calibration_mode: str
    center_ear_median: float
    center_ear_mad_scaled: float
    blink_duration_median_ms: float
    blink_duration_mad_ms: float
    blink_rcr_median: float
    blink_rcr_mad: float
    blink_freq_median_per_min: float
    blink_freq_mad_per_min: float
    neutral_pitch_deg: float
    neutral_yaw_deg: float
    calibration_reliability: float
    zone_baselines: Mapping[str, ImmutableZoneBaseline]
    active_center_ear_median: Optional[float] = None
    baseline_perclos_pct: float = 3.5
    blink_amplitude_median: float = 0.14
    temporal_blinks_sampled: int = 0
    temporal_window_sec: float = 120.0
    sensitivity_level: str = "STANDARD"
    version: int = 1
    calibrated_at: Optional[str] = None
    is_calibrated: bool = True
    _neutral_rot_mat_tuple: Optional[
        Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
    ] = None
    fingerprint: str = ""
    calibration_is_mirrored: Optional[bool] = None

    @property
    def neutral_rot_mat(self) -> Optional[np.ndarray]:
        if self._neutral_rot_mat_tuple is None:
            return None
        return np.asarray(self._neutral_rot_mat_tuple, dtype=np.float64)

    def get_zone_baseline(self, zone: Union[PoseZone, str]) -> ImmutableZoneBaseline:
        """Return the baseline for `zone`, falling back to scaled CENTER if missing."""
        if isinstance(zone, PoseZone):
            zone_enum = zone
        elif isinstance(zone, str):
            try:
                zone_enum = PoseZone(zone)
            except ValueError:
                raise ValueError(
                    f"Invalid zone string: '{zone}'. Must be one of {[z.value for z in PoseZone]}."
                )
        else:
            raise TypeError(
                f"Zone must be a PoseZone enum or string, got {type(zone).__name__}: {zone!r}"
            )

        zone_key = zone_enum.value
        if zone_key in self.zone_baselines:
            return self.zone_baselines[zone_key]

        scale = 1.0
        if zone_enum in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR):
            scale = 0.92
        elif zone_enum == PoseZone.DASHBOARD:
            scale = 0.88

        return ImmutableZoneBaseline(
            zone=zone_key,
            ear_median=self.center_ear_median * scale,
            ear_mad_scaled=max(self.center_ear_mad_scaled, 0.015),
            pitch_median_deg=self.neutral_pitch_deg + (-12.0 if zone_enum == PoseZone.DASHBOARD else 0.0),
            yaw_median_deg=self.neutral_yaw_deg
            + (20.0 if zone_enum == PoseZone.LEFT_MIRROR else (-20.0 if zone_enum == PoseZone.RIGHT_MIRROR else 0.0)),
            sample_count=0,
        )

    def to_domain(self) -> DriverBehaviourProfile:
        """Convert this immutable snapshot into a mutable DriverBehaviourProfile domain object."""
        return DriverBehaviourProfile(
            driver_id=self.driver_id,
            calibration_mode=self.calibration_mode,
            center_ear_median=self.center_ear_median,
            center_ear_mad_scaled=self.center_ear_mad_scaled,
            blink_duration_median_ms=self.blink_duration_median_ms,
            blink_duration_mad_ms=self.blink_duration_mad_ms,
            blink_rcr_median=self.blink_rcr_median,
            blink_rcr_mad=self.blink_rcr_mad,
            blink_freq_median_per_min=self.blink_freq_median_per_min,
            blink_freq_mad_per_min=self.blink_freq_mad_per_min,
            neutral_pitch_deg=self.neutral_pitch_deg,
            neutral_yaw_deg=self.neutral_yaw_deg,
            calibration_reliability=self.calibration_reliability,
            zone_baselines={
                k: ZoneBaseline(
                    zone=v.zone,
                    ear_median=v.ear_median,
                    ear_mad_scaled=v.ear_mad_scaled,
                    pitch_median_deg=v.pitch_median_deg,
                    yaw_median_deg=v.yaw_median_deg,
                    sample_count=v.sample_count,
                    ear_left_median=v.ear_left_median,
                    ear_right_median=v.ear_right_median,
                    blendshape_open_median=v.blendshape_open_median,
                    confidence_median=v.confidence_median,
                )
                for k, v in self.zone_baselines.items()
            },
            active_center_ear_median=self.active_center_ear_median,
            baseline_perclos_pct=self.baseline_perclos_pct,
            blink_amplitude_median=self.blink_amplitude_median,
            temporal_blinks_sampled=self.temporal_blinks_sampled,
            temporal_window_sec=self.temporal_window_sec,
            sensitivity_level=self.sensitivity_level,
            version=self.version,
            calibrated_at=self.calibrated_at,
            neutral_rot_mat=(
                np.asarray(self._neutral_rot_mat_tuple, dtype=np.float64)
                if self._neutral_rot_mat_tuple is not None
                else None
            ),
            calibration_is_mirrored=self.calibration_is_mirrored,
        )


def create_immutable_profile_snapshot(profile: DriverBehaviourProfile) -> ImmutableProfileSnapshot:
    """
    Construct a verified, deeply immutable snapshot from a DriverBehaviourProfile.
    """
    if not isinstance(profile, DriverBehaviourProfile):
        raise TypeError(f"Expected DriverBehaviourProfile instance, got {type(profile).__name__}")

    imm_zones: Dict[str, ImmutableZoneBaseline] = {}
    for zk, zb in profile.zone_baselines.items():
        zk_name = zk.value if isinstance(zk, PoseZone) else str(zk)
        imm_zones[zk_name] = ImmutableZoneBaseline(
            zone=zb.zone,
            ear_median=float(zb.ear_median),
            ear_mad_scaled=float(zb.ear_mad_scaled),
            pitch_median_deg=float(zb.pitch_median_deg),
            yaw_median_deg=float(zb.yaw_median_deg),
            sample_count=int(zb.sample_count),
            ear_left_median=float(zb.ear_left_median) if zb.ear_left_median is not None else None,
            ear_right_median=float(zb.ear_right_median) if zb.ear_right_median is not None else None,
            blendshape_open_median=float(zb.blendshape_open_median) if zb.blendshape_open_median is not None else None,
            confidence_median=float(zb.confidence_median) if zb.confidence_median is not None else None,
        )

    rot_tuple: Optional[
        Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
    ] = None
    if profile.neutral_rot_mat is not None:
        arr = np.asarray(profile.neutral_rot_mat, dtype=np.float64)
        if arr.shape != (3, 3):
            raise ValueError(f"neutral_rot_mat must have shape (3, 3), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("neutral_rot_mat contains non-finite numbers")
        rot_tuple = (
            (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
            (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
            (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
        )

    is_cal = profile.calibration_mode != "UNCALIBRATED_DEFAULT"
    fp = compute_canonical_profile_fingerprint(profile)

    return ImmutableProfileSnapshot(
        driver_id=profile.driver_id,
        calibration_mode=profile.calibration_mode,
        center_ear_median=float(profile.center_ear_median),
        center_ear_mad_scaled=float(profile.center_ear_mad_scaled),
        blink_duration_median_ms=float(profile.blink_duration_median_ms),
        blink_duration_mad_ms=float(profile.blink_duration_mad_ms),
        blink_rcr_median=float(profile.blink_rcr_median),
        blink_rcr_mad=float(profile.blink_rcr_mad),
        blink_freq_median_per_min=float(profile.blink_freq_median_per_min),
        blink_freq_mad_per_min=float(profile.blink_freq_mad_per_min),
        neutral_pitch_deg=float(profile.neutral_pitch_deg),
        neutral_yaw_deg=float(profile.neutral_yaw_deg),
        calibration_reliability=float(profile.calibration_reliability),
        zone_baselines=MappingProxyType(imm_zones),
        active_center_ear_median=float(profile.active_center_ear_median)
        if profile.active_center_ear_median is not None
        else None,
        baseline_perclos_pct=float(profile.baseline_perclos_pct),
        blink_amplitude_median=float(profile.blink_amplitude_median),
        temporal_blinks_sampled=int(profile.temporal_blinks_sampled),
        temporal_window_sec=float(profile.temporal_window_sec),
        sensitivity_level=str(profile.sensitivity_level),
        version=int(profile.version),
        calibrated_at=profile.calibrated_at,
        is_calibrated=is_cal,
        _neutral_rot_mat_tuple=rot_tuple,
        fingerprint=fp,
        calibration_is_mirrored=getattr(profile, "calibration_is_mirrored", None),
    )
