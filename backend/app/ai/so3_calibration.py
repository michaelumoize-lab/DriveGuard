"""
DriveGuard — SO(3) Neutral Head-Pose Rotation Aggregation.

Pure mathematical routines for robust geodesic medoid filtering and SVD
projection onto the special orthogonal group SO(3) with Kabsch reflection guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class NeutralRotationResult:
    """
    Structured outcome of standalone neutral rotation aggregation.

    Metric units:
        - inlier_rms_deg: Root-mean-square geodesic residual of inliers [degrees]
        - inlier_mad_deg: Scaled Median Absolute Deviation of inlier residuals [degrees] (diagnostic)
        - pre_filter_mad_deg: Scaled Median Absolute Deviation of all candidate residuals from medoid [degrees] (diagnostic)
        - inlier_ratio: Fraction of candidates accepted as inliers in [0.0, 1.0] [dimensionless]
        - total_candidates, inlier_count: Sample counts [dimensionless]
    """

    is_accepted: bool
    """True if both dominant-cluster count and inlier dispersion bounds are satisfied."""

    neutral_rot_mat: Optional[np.ndarray]
    """3x3 orthonormal SO(3) rotation matrix (det == +1.0). None if is_accepted is False."""

    inlier_count: int
    """Number of candidate rotations within geodesic neighborhood (residual <= max_residual_deg)."""

    total_candidates: int
    """Total valid candidate rotations supplied to aggregation (N >= 18)."""

    inlier_ratio: float
    """Ratio of inlier_count to total_candidates in [0.0, 1.0]."""

    medoid_idx: Optional[int]
    """0-based index of chosen geodesic medoid in input sequence (None if medoid cannot be calculated)."""

    inlier_rms_deg: float
    """Root-mean-square geodesic residual of all inliers relative to medoid [degrees]."""

    inlier_mad_deg: float
    """Scaled Median Absolute Deviation (1.4826 * MAD) of inlier residuals [degrees] (diagnostic)."""

    pre_filter_mad_deg: float
    """Scaled Median Absolute Deviation (1.4826 * MAD) of all candidate residuals from medoid [degrees] (diagnostic)."""

    rejection_reason: Optional[str]
    """None if accepted; structured rejection code string if rejected."""


def project_onto_so3(M: np.ndarray) -> np.ndarray:
    """
    Project a 3x3 real matrix M onto SO(3) using SVD with Kabsch reflection guard.

    Solves:
        argmin_{R in SO(3)} || R - M ||_F^2

    Guarantees det(R) == +1.0 even if det(U @ Vt) == -1.0.
    """
    U, s, Vt = np.linalg.svd(M)
    d = float(np.linalg.det(U @ Vt))
    sign = 1.0 if d >= 0.0 else -1.0
    S = np.diag([1.0, 1.0, sign])
    return U @ S @ Vt


def aggregate_neutral_rotation_matrix(
    rotations: Sequence[np.ndarray],
    max_residual_deg: float = 4.5,
    max_inlier_rms_deg: float = 2.2,
    min_inlier_ratio: float = 0.60,
    min_absolute_inliers: int = 18,
) -> NeutralRotationResult:
    """
    Pure mathematical aggregation of candidate SolvePnP rotation matrices into a single R_neutral in SO(3).

    Acceptance criteria:
        1. At least max(min_absolute_inliers, ceil(min_inlier_ratio * N)) inliers within max_residual_deg (4.5°)
           of the geodesic medoid.
        2. Inlier RMS geodesic dispersion <= max_inlier_rms_deg (2.2°).
    """
    # 1. Strict validation of all candidate matrices in the input sequence
    validated_rotations: List[np.ndarray] = []
    ident = np.eye(3, dtype=np.float64)

    for idx, r in enumerate(rotations):
        try:
            arr = np.asarray(r, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Candidate rotation matrix at index {idx} is malformed: {e}")

        if arr.shape != (3, 3):
            raise ValueError(
                f"Candidate rotation matrix at index {idx} has invalid shape {arr.shape}; expected (3, 3)"
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Candidate rotation matrix at index {idx} contains non-finite values (NaN or Inf)"
            )

        if not np.allclose(arr.T @ arr, ident, atol=1e-3):
            raise ValueError(f"Candidate rotation matrix at index {idx} is not orthogonal")

        det = float(np.linalg.det(arr))
        if abs(det - 1.0) > 1e-3:
            raise ValueError(
                f"Candidate rotation matrix at index {idx} is not in SO(3) "
                f"(det={det:.6f} != 1.0; reflections and invalid rotations are rejected)"
            )

        validated_rotations.append(arr)

    n_candidates = len(validated_rotations)

    # 2. Check candidate sample count budget
    if n_candidates < min_absolute_inliers:
        return NeutralRotationResult(
            is_accepted=False,
            neutral_rot_mat=None,
            inlier_count=0,
            total_candidates=n_candidates,
            inlier_ratio=0.0,
            medoid_idx=None,
            inlier_rms_deg=0.0,
            inlier_mad_deg=0.0,
            pre_filter_mad_deg=0.0,
            rejection_reason="INSUFFICIENT_CANDIDATE_SAMPLES",
        )

    # 3. Compute pairwise geodesic distance matrix D in degrees
    # D_ij = arccos(clip((Tr(R_i^T @ R_j) - 1) / 2, -1.0, 1.0)) * (180.0 / pi)
    dists = np.zeros((n_candidates, n_candidates), dtype=np.float64)
    for i in range(n_candidates):
        r_i = validated_rotations[i]
        for j in range(i + 1, n_candidates):
            r_j = validated_rotations[j]
            trace_val = float(np.trace(r_i.T @ r_j))
            cos_val = np.clip((trace_val - 1.0) / 2.0, -1.0, 1.0)
            deg = float(np.degrees(np.arccos(cos_val)))
            dists[i, j] = deg
            dists[j, i] = deg

    # 4. Deterministic medoid selection: argmin of distance sums
    # np.argmin deterministically selects the lowest index on ties
    distance_sums = np.sum(dists, axis=1)
    medoid_idx = int(np.argmin(distance_sums))
    residuals = dists[medoid_idx, :]

    # Diagnostic pre-filter MAD (scaled MAD of all candidate residuals from medoid)
    pre_filter_med = float(np.median(residuals))
    pre_filter_mad_deg = float(np.median(np.abs(residuals - pre_filter_med))) * 1.4826

    # 5. Filter inliers within max_residual_deg neighborhood
    inlier_mask = residuals <= max_residual_deg
    inlier_indices = np.where(inlier_mask)[0]
    inlier_count = int(len(inlier_indices))
    inlier_ratio = float(inlier_count / n_candidates)
    inlier_residuals = residuals[inlier_mask]

    # Diagnostic inlier dispersion metrics
    if inlier_count > 0:
        inlier_rms_deg = float(np.sqrt(np.mean(inlier_residuals ** 2)))
        inlier_res_med = float(np.median(inlier_residuals))
        inlier_mad_deg = float(np.median(np.abs(inlier_residuals - inlier_res_med))) * 1.4826
    else:
        inlier_rms_deg = 0.0
        inlier_mad_deg = 0.0

    # 6. Evaluate acceptance conditions
    min_required_inliers = max(min_absolute_inliers, int(np.ceil(min_inlier_ratio * n_candidates)))

    if inlier_count < min_required_inliers:
        return NeutralRotationResult(
            is_accepted=False,
            neutral_rot_mat=None,
            inlier_count=inlier_count,
            total_candidates=n_candidates,
            inlier_ratio=inlier_ratio,
            medoid_idx=medoid_idx,
            inlier_rms_deg=inlier_rms_deg,
            inlier_mad_deg=inlier_mad_deg,
            pre_filter_mad_deg=pre_filter_mad_deg,
            rejection_reason="INSUFFICIENT_INLIER_RATIO",
        )

    if inlier_rms_deg > max_inlier_rms_deg:
        return NeutralRotationResult(
            is_accepted=False,
            neutral_rot_mat=None,
            inlier_count=inlier_count,
            total_candidates=n_candidates,
            inlier_ratio=inlier_ratio,
            medoid_idx=medoid_idx,
            inlier_rms_deg=inlier_rms_deg,
            inlier_mad_deg=inlier_mad_deg,
            pre_filter_mad_deg=pre_filter_mad_deg,
            rejection_reason="EXCESSIVE_ANGULAR_DISPERSION",
        )

    # 7. SVD projection of inlier arithmetic mean onto SO(3)
    inlier_rotations = [validated_rotations[idx] for idx in inlier_indices]
    m_mean = np.mean(inlier_rotations, axis=0)
    r_neutral = project_onto_so3(m_mean)

    # Sanity verification of projected matrix
    if not (np.all(np.isfinite(r_neutral)) and np.allclose(r_neutral.T @ r_neutral, ident, atol=1e-5)):
        raise RuntimeError("SO(3) projection produced non-orthonormal matrix")

    det_proj = float(np.linalg.det(r_neutral))
    if abs(det_proj - 1.0) > 1e-5:
        raise RuntimeError(f"SO(3) projection produced matrix with invalid determinant: {det_proj:.6f}")

    return NeutralRotationResult(
        is_accepted=True,
        neutral_rot_mat=r_neutral,
        inlier_count=inlier_count,
        total_candidates=n_candidates,
        inlier_ratio=inlier_ratio,
        medoid_idx=medoid_idx,
        inlier_rms_deg=inlier_rms_deg,
        inlier_mad_deg=inlier_mad_deg,
        pre_filter_mad_deg=pre_filter_mad_deg,
        rejection_reason=None,
    )
