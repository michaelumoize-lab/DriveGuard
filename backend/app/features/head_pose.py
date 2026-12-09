"""
DriveGuard — Head Pose Estimation & Cockpit Zone Classifier (Phase 5).

1. What it does:
   Estimates driver 3D head orientation (Pitch, Yaw, Roll in degrees) using
   OpenCV's `cv2.solvePnP` algorithm with canonical facial anthropometric landmarks.
   Cranial rigid landmarks (Sellion, Glabella, Nose Tip, Eye Corners) are utilized to
   render pose estimation invariant to jaw movement (speech, laughing, and yawning).
   Euler angles are extracted via closed-form intrinsic Y-X-Z Cardan/Tait-Bryan
   decomposition with full 3D relative rotation decoupling (R_rel = R_neutral.T @ R_pnp).
   Classifies head orientation into discrete cockpit gaze zones with transition hysteresis.

2. Why it exists:
   Head pose provides two vital drowsiness & distraction indicators:
   - Pitch: Detects nodding microsleep episodes (head dropping forward).
   - Yaw & Zone: Identifies mirror checks and road distraction, allowing the
     decision engine to avoid false eye closure alerts when the driver looks at mirrors.

3. What data it receives:
   - Sequence of `NormalizedLandmark` points (or NumPy pixel coordinates).
   - Video frame dimensions (`frame_width`, `frame_height`).
   - Calibrated neutral pitch, yaw, or 3x3 neutral rotation matrix.
   - Camera horizontal mirroring flag (`is_mirrored`).
   - Previous cockpit zone for hysteresis deadband filtering.

4. What data it produces:
   - `HeadPoseResult` dataclass with absolute `pitch_deg`, `yaw_deg`, `roll_deg`,
     relative `rel_pitch_deg`, `rel_yaw_deg`, `rel_roll_deg`, `zone`, `rot_mat`,
     and `is_looking_away` boolean.

5. Modules that depend on it:
   - `backend.app.features.ear` (yaw-weighted and pitch-compensated EAR)
   - `backend.app.features.feature_extractor`
   - Downstream Decision Engine and Temporal Analyzer

6. Failure behavior:
   - Returns is_valid=False, is_looking_away=False, and zone=UNKNOWN on missing face,
     non-finite coordinates, solver failure, or reprojection validation failure.
     Face loss or tracking interruption is NEVER classified as looking away.
   - OUT_OF_BOUNDS is reserved exclusively for authentic extreme head poses
     (|rel_yaw| > 50° or |rel_pitch| > 38°).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from backend.app.vision.face_landmarker import NormalizedLandmark


class PoseZone(str, Enum):
    """Discrete driver cockpit orientation zones (head-pose proxy, not direct iris gaze vector)."""
    CENTER = "CENTER"              # Forward road view (primary driving orientation)
    LEFT_MIRROR = "LEFT_MIRROR"    # Head turned towards driver's side mirror (yaw >= +14°)
    RIGHT_MIRROR = "RIGHT_MIRROR"  # Head turned towards center/passenger mirror (yaw <= -14°)
    DASHBOARD = "DASHBOARD"        # Head tilted downward towards instruments (pitch <= -9° within forward cone)
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"# Extreme head turn or tilt outside normal cabin view (|yaw| > 50° or |pitch| > 38°)
    UNKNOWN = "UNKNOWN"            # Invalid pose, tracking loss, insufficient landmarks, or PnP failure


# Canonical 3D anthropometric facial model points (in mm, centered at nose tip)
# Coordinates are aligned with the OpenCV pinhole camera convention at neutral frontal pose (R = I):
# X: lateral (+X = image right / landmark 263, -X = image left / landmark 33)
# Y: vertical (+Y = image down / chin, -Y = image up / forehead & sellion)
# Z: sagittal depth (+Z = recessed away from camera lens into skull, 0 = nose tip)
CANONICAL_3D_FACE_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (idx 1)
        (0.0, 63.6, 12.5),        # Chin (idx 152)
        (-43.3, -32.7, 26.0),     # Right eye outer corner in mirrored / left in canonical (idx 33)
        (43.3, -32.7, 26.0),      # Left eye outer corner in mirrored / right in canonical (idx 263)
        (-28.9, 28.9, 24.1),      # Right mouth corner in mirrored (idx 61)
        (28.9, 28.9, 24.1),      # Left mouth corner in mirrored (idx 291)
        (0.0, -31.0, 22.0),       # Sellion / nose bridge between eyes (idx 6)
        (0.0, -68.0, 35.0),       # Glabella / lower forehead midpoint (idx 10)
    ],
    dtype=np.float64,
)

# MediaPipe landmark indices corresponding to CANONICAL_3D_FACE_POINTS
SOLVEPNP_LANDMARK_INDICES = (1, 152, 33, 263, 61, 291, 6, 10)

# Indices within CANONICAL_3D_FACE_POINTS that reside on the rigid skull / cranial bone
# (Indices: 0: nose tip, 2: eye 33, 3: eye 263, 6: sellion 6, 7: glabella 10).
# Excludes mandible / jaw points (152, 61, 291) to guarantee zero pitch shift during yawning/speech.
RIGID_SOLVEPNP_INDICES = (0, 2, 3, 6, 7)

# Indices within CANONICAL_3D_FACE_POINTS that reside on the mandible / jaw
# (Indices: 1: chin 152, 4: mouth corner 61, 5: mouth corner 291).
# Evaluated for residual consistency to detect jaw movement (speech, laughing, and yawning).
MANDIBLE_SOLVEPNP_INDICES = (1, 4, 5)


# Canonical 3D depth-to-interocular-width ratios derived directly from CANONICAL_3D_FACE_POINTS
# Used by the 2D landmark profile fallback when 3D solvePnP fails at extreme yaw:
#   eye_width_3d = X_263 - X_33 = 86.6 mm
#   dz_eye_nose  = Z_eye - Z_nose = 26.0 mm   -> k_eye  = 26.0 / 86.6 ≈ 0.30023
#   dz_sell_nose = Z_sell - Z_nose = 22.0 mm  -> k_sell = 22.0 / 86.6 ≈ 0.25404
_CANONICAL_EYE_WIDTH_MM: float = float(CANONICAL_3D_FACE_POINTS[3, 0] - CANONICAL_3D_FACE_POINTS[2, 0])
_FALLBACK_K_EYE_NOSE: float = float(
    (CANONICAL_3D_FACE_POINTS[2, 2] - CANONICAL_3D_FACE_POINTS[0, 2]) / _CANONICAL_EYE_WIDTH_MM
)
_FALLBACK_K_SELLION_NOSE: float = float(
    (CANONICAL_3D_FACE_POINTS[6, 2] - CANONICAL_3D_FACE_POINTS[0, 2]) / _CANONICAL_EYE_WIDTH_MM
)

# 2D Profile Fallback geometric sanity & uncertainty bounds
_FALLBACK_MIN_EYE_SPAN_PX: float = 10.0
_FALLBACK_MIN_FACE_HEIGHT_PX: float = 15.0
_FALLBACK_MIN_EYE_TO_HEIGHT_RATIO: float = 0.12
_FALLBACK_NOSE_RATIO_TRIGGER_LOW: float = 0.12
_FALLBACK_NOSE_RATIO_TRIGGER_HIGH: float = 0.88
_FALLBACK_NOSE_RATIO_MIN: float = -0.85
_FALLBACK_NOSE_RATIO_MAX: float = 1.85
_FALLBACK_SELLION_RATIO_MIN: float = -0.35
_FALLBACK_SELLION_RATIO_MAX: float = 1.35
_FALLBACK_MAX_CUE_DISAGREEMENT_DEG: float = 30.0
_FALLBACK_MIN_ABS_YAW_DEG: float = 25.0
_FALLBACK_MAX_ABS_YAW_DEG: float = 75.0


def _estimate_2d_profile_fallback_yaw(
    image_pts: np.ndarray,
    frame_width: int,
    is_mirrored: bool,
) -> Optional[float]:
    """
    Estimate camera-relative yaw (in driver-centric sign convention, degrees) from 2D
    cranial landmark asymmetry when 3D solvePnP fails due to severe profile foreshortening.

    Derives yaw from two weak-perspective cues grounded in CANONICAL_3D_FACE_POINTS:
      1. Nose tip relative to outer eye midpoint:
           tan(psi) ≈ (0.5 - nose_ratio) / k_eye       (mirrored; negated when unmirrored)
      2. Nose tip relative to sellion/bridge normalized by eye span:
           tan(psi) ≈ ((x_sellion - x_nose) / eye_span_x) / k_sell

    Fusing both cues cancels individual nasal-bridge depth variation and perspective
    foreshortening bias, matching 3D solvePnP closely across frontal and oblique mounts.

    Returns:
        Estimated camera-relative yaw in degrees (driver-centric sign), or None if geometry
        is anatomically implausible, non-profile, contradictory across cues, or unreliable.
    """
    if len(image_pts) < len(SOLVEPNP_LANDMARK_INDICES):
        return None

    nose_pt = image_pts[0]       # idx 1: nose tip
    chin_pt = image_pts[1]       # idx 152: chin
    left_eye_pt = image_pts[2]   # idx 33: left outer corner (image-left)
    right_eye_pt = image_pts[3]  # idx 263: right outer corner (image-right)
    sellion_pt = image_pts[6]    # idx 6: sellion / nose bridge

    # 1. Finite coordinate & vertical anatomical ordering check
    if not (
        np.all(np.isfinite(nose_pt))
        and np.all(np.isfinite(chin_pt))
        and np.all(np.isfinite(left_eye_pt))
        and np.all(np.isfinite(right_eye_pt))
        and np.all(np.isfinite(sellion_pt))
    ):
        return None

    face_height_y = float(chin_pt[1] - sellion_pt[1])
    if not (sellion_pt[1] < nose_pt[1] < chin_pt[1]) or face_height_y < _FALLBACK_MIN_FACE_HEIGHT_PX:
        return None

    nose_sellion_dx = float(sellion_pt[0] - nose_pt[0])
    if abs(nose_sellion_dx) >= 0.15 * float(frame_width) or abs(nose_sellion_dx) >= 1.2 * face_height_y:
        return None

    # 2. Horizontal eye span sanity (must be strictly positive and not collapsed relative to face height)
    eye_span_x = float(right_eye_pt[0] - left_eye_pt[0])
    if eye_span_x <= _FALLBACK_MIN_EYE_SPAN_PX:
        return None
    if (eye_span_x / face_height_y) < _FALLBACK_MIN_EYE_TO_HEIGHT_RATIO:
        return None

    # 3. Normalized horizontal landmark positions & profile asymmetry trigger
    nose_ratio = float((nose_pt[0] - left_eye_pt[0]) / eye_span_x)
    sellion_ratio = float((sellion_pt[0] - left_eye_pt[0]) / eye_span_x)

    if not (_FALLBACK_NOSE_RATIO_MIN <= nose_ratio <= _FALLBACK_NOSE_RATIO_MAX):
        return None
    if not (_FALLBACK_SELLION_RATIO_MIN <= sellion_ratio <= _FALLBACK_SELLION_RATIO_MAX):
        return None

    # Engage 2D profile fallback ONLY on genuine strong lateral profile asymmetry;
    # frontal faces with failed PnP (blur/occlusion) must return invalid/UNKNOWN.
    if _FALLBACK_NOSE_RATIO_TRIGGER_LOW <= nose_ratio <= _FALLBACK_NOSE_RATIO_TRIGGER_HIGH:
        return None

    # 4. Two-cue canonical weak-perspective yaw estimation (driver-centric sign)
    # Turning to driver's LEFT (+yaw):
    #   - Mirrored: nose shifts image-left (nose_ratio < 0.5, sellion_x - nose_x > 0)
    #   - Unmirrored: nose shifts image-right (nose_ratio > 0.5, sellion_x - nose_x < 0)
    sign = 1.0 if is_mirrored else -1.0
    cue_nose_eye = sign * (0.5 - nose_ratio)
    cue_nose_sellion = sign * (nose_sellion_dx / eye_span_x)

    yaw_eye_deg = math.degrees(math.atan2(cue_nose_eye, _FALLBACK_K_EYE_NOSE))
    yaw_sellion_deg = math.degrees(math.atan2(cue_nose_sellion, _FALLBACK_K_SELLION_NOSE))

    # 5. Cross-cue direction agreement & consistency validation
    # Both cues must agree on left vs. right turn direction (nose projects ahead of sellion)
    if (yaw_eye_deg * yaw_sellion_deg) <= 0.0:
        return None
    if abs(yaw_eye_deg - yaw_sellion_deg) > _FALLBACK_MAX_CUE_DISAGREEMENT_DEG:
        return None

    fused_yaw_deg = 0.5 * (yaw_eye_deg + yaw_sellion_deg)
    if not math.isfinite(fused_yaw_deg) or abs(fused_yaw_deg) < _FALLBACK_MIN_ABS_YAW_DEG:
        return None

    return float(np.clip(fused_yaw_deg, -_FALLBACK_MAX_ABS_YAW_DEG, _FALLBACK_MAX_ABS_YAW_DEG))


@dataclass(frozen=True)
class HeadPoseResult:
    """
    Structured 6-DoF head pose estimation result.
    """
    pitch_deg: float            # Positive = tilting back/up, Negative = nodding down
    yaw_deg: float              # Positive = turned to driver's left, Negative = turned to right
    roll_deg: float             # Positive = tilted toward right shoulder, Negative = left shoulder
    zone: PoseZone
    is_looking_away: bool       # True if driver is actively looking away from road (False on tracking loss)
    is_valid: bool              # True if solvePnP converged with valid orthogonal rotation matrix
    rel_pitch_deg: float = 0.0  # Pitch relative to calibrated neutral posture
    rel_yaw_deg: float = 0.0    # Yaw relative to calibrated neutral posture
    rel_roll_deg: float = 0.0   # Roll relative to calibrated neutral posture
    rot_mat: Optional[np.ndarray] = None  # 3x3 orthonormal rotation matrix


def is_valid_rotation_matrix(rot_mat: np.ndarray, tol: float = 1e-2) -> bool:
    """
    Validate that rot_mat is finite, 3x3, orthogonal (R^T R ~ I), and special orthogonal (det(R) ~ 1.0).
    """
    if not isinstance(rot_mat, np.ndarray) or rot_mat.shape != (3, 3):
        return False
    if not np.all(np.isfinite(rot_mat)):
        return False
    ident = np.eye(3, dtype=np.float64)
    if not np.allclose(rot_mat.T @ rot_mat, ident, atol=tol):
        return False
    det = float(np.linalg.det(rot_mat))
    if abs(det - 1.0) > tol:
        return False
    return True


def validate_pnp_solution(
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    rvec: Optional[np.ndarray],
    tvec: Optional[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    d_ref_px: float,
    max_norm_mean_res: float = 0.12,
    max_norm_max_res: float = 0.25,
    min_depth_mm: float = 100.0,
    max_depth_mm: float = 3000.0,
) -> Tuple[bool, float, float]:
    """
    Validate Perspective-n-Point solution against physical depth and normalized reprojection error.

    Validation requirements:
    1. Finite check: rvec and tvec must contain finite numeric values.
    2. Depth check: camera-space depth (tvec[2]) must be positive and within [min_depth_mm, max_depth_mm] (0.1m - 3.0m).
    3. Rotation matrix: Rodrigues rotation matrix must be strictly orthonormal with det(R) ~ 1.0.
    4. Reprojection error: mean residual <= max_norm_mean_res * d_ref and max residual <= max_norm_max_res * d_ref,
       where d_ref is the outer interocular distance in pixels.

    Returns:
        (is_valid, mean_residual_px, max_residual_px)
    """
    if rvec is None or tvec is None:
        return False, float("inf"), float("inf")

    if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
        return False, float("inf"), float("inf")

    # Depth validation: tvec[2] is camera Z (distance in front of lens in mm)
    depth_z = float(tvec[2, 0] if tvec.ndim > 1 else tvec[2])
    if depth_z < min_depth_mm or depth_z > max_depth_mm:
        return False, float("inf"), float("inf")

    # Rotation matrix orthonormality validation
    try:
        rot_mat, _ = cv2.Rodrigues(rvec)
    except cv2.error:
        return False, float("inf"), float("inf")

    if not is_valid_rotation_matrix(rot_mat):
        return False, float("inf"), float("inf")

    # Explicit point-wise camera-space depth validation: P_camera = R @ P_model + t
    # Every 3D model point must have finite, strictly positive camera-space depth (Z_camera > 0)
    try:
        if not np.all(np.isfinite(pts_3d)):
            return False, float("inf"), float("inf")
        pts_cam = (rot_mat @ pts_3d.T).T + tvec.reshape(1, 3)
        if not np.all(np.isfinite(pts_cam)):
            return False, float("inf"), float("inf")
        if np.any(pts_cam[:, 2] <= 0.0):
            return False, float("inf"), float("inf")
    except (ValueError, TypeError):
        return False, float("inf"), float("inf")

    # Reprojection residual validation
    try:
        projected, _ = cv2.projectPoints(pts_3d, rvec, tvec, camera_matrix, dist_coeffs)
        projected_2d = projected.reshape(-1, 2)
        residuals = np.linalg.norm(pts_2d - projected_2d, axis=1)
        mean_res = float(np.mean(residuals))
        max_res = float(np.max(residuals))
    except (cv2.error, ValueError):
        return False, float("inf"), float("inf")

    ref_scale = max(20.0, float(d_ref_px))
    norm_mean = mean_res / ref_scale
    norm_max = max_res / ref_scale

    if norm_mean > max_norm_mean_res or norm_max > max_norm_max_res:
        return False, mean_res, max_res

    return True, mean_res, max_res


def build_neutral_matrix(
    neutral_pitch_deg: float = 0.0,
    neutral_yaw_deg: float = 0.0,
    neutral_rot_mat: Optional[np.ndarray] = None,
    is_mirrored: bool = False,
    neutral_is_mirrored: Optional[bool] = None,
) -> np.ndarray:
    """
    Construct an orthonormal 3x3 neutral rotation matrix from calibrated angles or matrix.

    Architecture & Minimal Persistence Contract:
    To preserve clean backward compatibility without modifying the SQLite database schema or
    DriverProfileDTO persistence layer, R_neutral is dynamically reconstructed from the persisted
    scalar median angles (neutral_pitch_deg, neutral_yaw_deg) via:
        R_neutral = R_y(neutral_yaw_cam) @ R_x(neutral_pitch_cam)
    according to camera coordinate conventions:
    - Mirrored: driver left turn (+yaw) corresponds to +Y camera rotation.
    - Unmirrored: driver left turn (+yaw) corresponds to -Y camera rotation.

    If an explicit 3x3 neutral_rot_mat is supplied, it is validated for orthonormality.
    When `neutral_is_mirrored` is provided and differs from runtime `is_mirrored`, the
    matrix is conjugated by M = diag(-1, 1, 1) (R' = M @ R @ M in SO(3)), which exactly
    maps a calibrated 3D neutral pose between mirrored and unmirrored camera frames.
    """
    if neutral_rot_mat is not None and is_valid_rotation_matrix(neutral_rot_mat):
        mat = neutral_rot_mat.astype(np.float64)
        if neutral_is_mirrored is not None and bool(neutral_is_mirrored) != bool(is_mirrored):
            mirror_conj = np.diag([-1.0, 1.0, 1.0])
            mat = mirror_conj @ mat @ mirror_conj
        return mat

    cam_yaw = neutral_yaw_deg if is_mirrored else -neutral_yaw_deg
    cam_pitch = -neutral_pitch_deg
    psi = float(np.radians(cam_yaw))
    theta = float(np.radians(cam_pitch))

    Ry = np.array(
        [
            [np.cos(psi), 0.0, np.sin(psi)],
            [0.0, 1.0, 0.0],
            [-np.sin(psi), 0.0, np.cos(psi)],
        ],
        dtype=np.float64,
    )
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta)],
            [0.0, np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )
    return Ry @ Rx


def extract_euler_yxz(rot_mat: np.ndarray) -> Tuple[float, float, float]:
    """
    Extract intrinsic Y-X-Z (Yaw -> Pitch -> Roll) Cardan/Tait-Bryan Euler angles in degrees
    from a 3x3 rotation matrix R = R_y(yaw) @ R_x(pitch) @ R_z(roll).

    Matrix structure:
        R[0, 2] =  sin(yaw)*cos(pitch)
        R[1, 2] = -sin(pitch)
        R[2, 2] =  cos(yaw)*cos(pitch)
        R[1, 0] =  cos(pitch)*sin(roll)
        R[1, 1] =  cos(pitch)*cos(roll)

    Singularity (Gimbal lock):
        When cos(pitch) ~ 0 (pitch ~ +/-90°), roll is set to 0.0 and yaw is resolved safely.

    Returns:
        (raw_yaw_deg, raw_pitch_deg, raw_roll_deg)
    """
    sin_pitch = float(np.clip(-rot_mat[1, 2], -1.0, 1.0))
    pitch_rad = float(np.arcsin(sin_pitch))

    cos_pitch = float(np.sqrt(rot_mat[1, 0] ** 2 + rot_mat[1, 1] ** 2))
    if cos_pitch > 1e-4:
        # Standard non-singular branch
        yaw_rad = float(np.arctan2(rot_mat[0, 2], rot_mat[2, 2]))
        roll_rad = float(np.arctan2(rot_mat[1, 0], rot_mat[1, 1]))
    else:
        # Gimbal lock singularity branch at pitch ~ +/-90°
        yaw_rad = float(np.arctan2(-rot_mat[2, 0], rot_mat[0, 0]))
        roll_rad = 0.0

    return (
        float(np.degrees(yaw_rad)),
        float(np.degrees(pitch_rad)),
        float(np.degrees(roll_rad)),
    )


# DASHBOARD boundary (relative pitch, degrees). The population value -6° is used until a
# calibrated profile supplies the driver's own dashboard glance; the personal boundary is
# then halfway between CENTER and the calibrated DASHBOARD pitch, clamped to this range.
DEFAULT_DASHBOARD_PITCH_DEG = -6.0
DASHBOARD_PITCH_MIN_DEG = -14.0
DASHBOARD_PITCH_MAX_DEG = -6.0
# A calibrated dashboard glance shallower than this is not trusted for personalisation.
DASHBOARD_PERSONALISE_MIN_DEPTH_DEG = -8.0
# Wider deadband on the pitch boundary: head pitch is noisier than yaw on webcams.
DASHBOARD_HYSTERESIS_DEG = 2.5


def personal_dashboard_pitch_boundary(
    center_pitch_deg: Optional[float],
    dashboard_pitch_deg: Optional[float],
    dashboard_sample_count: int = 0,
    min_samples: int = 10,
) -> float:
    """
    Relative-pitch DASHBOARD boundary for one driver: midpoint between their calibrated CENTER
    and DASHBOARD head pitch, clamped to [-14°, -6°]. Falls back to -6° when the calibration is
    missing, has too few DASHBOARD samples, or the glance was too shallow to be meaningful.
    """
    if center_pitch_deg is None or dashboard_pitch_deg is None or dashboard_sample_count < min_samples:
        return DEFAULT_DASHBOARD_PITCH_DEG
    if not (math.isfinite(center_pitch_deg) and math.isfinite(dashboard_pitch_deg)):
        return DEFAULT_DASHBOARD_PITCH_DEG
    rel = float(dashboard_pitch_deg) - float(center_pitch_deg)
    if rel > DASHBOARD_PERSONALISE_MIN_DEPTH_DEG:
        return DEFAULT_DASHBOARD_PITCH_DEG
    return float(min(DASHBOARD_PITCH_MAX_DEG, max(DASHBOARD_PITCH_MIN_DEG, 0.5 * rel)))


def convert_opengl_rotation_to_opencv(rot: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation from MediaPipe/OpenGL camera coordinates (+X right, +Y up, +Z toward
    camera) to OpenCV camera coordinates (+X right, +Y down, +Z into scene):
    R_cv = C @ R_gl @ C with C = diag(1, -1, -1). Mirrors convertOpenGLRotationToOpenCV (TS).
    """
    c = np.diag([1.0, -1.0, -1.0])
    return c @ np.asarray(rot, dtype=np.float64) @ c


def rotation_from_facial_transform(
    facial_transform_matrix: Optional[Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]],
) -> Optional[np.ndarray]:
    """
    3x3 head rotation (OpenCV camera frame) from a MediaPipe facial transformation matrix, or
    None when it is missing or not a valid rotation.

    Mirrors the browser engine (frontend/lib/ai/head-pose.ts, estimateHeadPose step 1) exactly:
    - A nested 4x4 matrix: its upper-left 3x3 is used as given.
    - A flat matrix of >= 16 numbers: column-major when the translation sits in m[12..14] (and not
      in m[3], m[7], m[11]); a column-major matrix with m[14] < 0 is an OpenGL camera matrix and
      is converted with convert_opengl_rotation_to_opencv.
    MediaPipe's Python API returns a 4x4 row-major array: pass ``np.asarray(m).T.ravel()`` (the
    same column-major layout the browser receives) to get the identical conversion.
    """
    if facial_transform_matrix is None:
        return None
    try:
        arr = np.asarray(facial_transform_matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    rot: Optional[np.ndarray] = None
    if arr.ndim == 2 and arr.shape == (4, 4):
        rot = arr[:3, :3].copy()
    elif arr.ndim == 1 and arr.size >= 16:
        m = arr
        col_major_trans = float(np.hypot(np.hypot(m[12], m[13]), m[14]))
        row_major_trans = float(np.hypot(np.hypot(m[3], m[7]), m[11]))
        is_column_major = col_major_trans > 1e-3 and row_major_trans < 1e-3
        if is_column_major:
            raw = np.array([[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]])
        else:
            raw = np.array([[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]])
        is_opengl = is_column_major and m[14] < 0
        rot = convert_opengl_rotation_to_opencv(raw) if is_opengl else raw
    if rot is None or not np.all(np.isfinite(rot)) or not is_valid_rotation_matrix(rot, tol=0.1):
        return None
    return rot


def classify_pose_zone(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float = 0.0,
    neutral_pitch_deg: float = 0.0,
    neutral_yaw_deg: float = 0.0,
    current_zone: Optional[PoseZone] = None,
    hysteresis_deg: float = 1.5,
    dashboard_pitch_deg: float = DEFAULT_DASHBOARD_PITCH_DEG,
    dashboard_hysteresis_deg: Optional[float] = None,
) -> PoseZone:
    """
    Classify continuous 3D Euler angles into discrete cockpit zones relative to driver neutral posture.

    Calibrated according to Euro NCAP DMS 2026 and SAE J941 automotive ergonomics with strict priority:
    1. OUT_OF_BOUNDS: rel_yaw > 50° OR rel_yaw < -70° OR |rel_pitch| > 38° (extreme head turn outside cabin envelope)
    2. LEFT_MIRROR: rel_yaw >= 14.0° (driver-side wing mirror check, taking precedence over downward tilt)
    3. RIGHT_MIRROR: rel_yaw <= -14.0° (center rearview or passenger mirror check, -70° to -14°)
    4. DASHBOARD: rel_pitch <= dashboard_pitch_deg (default -6.0°, personalised from calibration)
       CONSTRAINED to forward yaw cone (|rel_yaw| < 16.0°)
    5. CENTER: forward road view through windshield

    Includes transition hysteresis deadband (default 1.5°) to prevent boundary chattering when
    current_zone is supplied.
    """
    if not (
        math.isfinite(pitch_deg)
        and math.isfinite(yaw_deg)
        and math.isfinite(roll_deg)
        and math.isfinite(neutral_pitch_deg)
        and math.isfinite(neutral_yaw_deg)
    ):
        return PoseZone.UNKNOWN

    rel_pitch = pitch_deg - neutral_pitch_deg
    rel_yaw = yaw_deg - neutral_yaw_deg

    # 1. OUT_OF_BOUNDS: Extreme head orientation check
    # Euro NCAP DMS 2026 / SAE J941: Near-side mirror glances are bounded within +50°,
    # while far-side (passenger) mirror glances on oblique/vent mounts extend to -68° relative yaw.
    oob_h = hysteresis_deg if current_zone == PoseZone.OUT_OF_BOUNDS else 0.0
    if rel_yaw > (50.0 - oob_h) or rel_yaw < (-70.0 + oob_h) or abs(rel_pitch) > (38.0 - oob_h):
        return PoseZone.OUT_OF_BOUNDS

    # 2. LEFT_MIRROR: Lateral driver-side glance
    left_h = hysteresis_deg if current_zone == PoseZone.LEFT_MIRROR else 0.0
    if rel_yaw >= (14.0 - left_h):
        return PoseZone.LEFT_MIRROR

    # 3. RIGHT_MIRROR: Lateral passenger/center rearview glance
    right_h = hysteresis_deg if current_zone == PoseZone.RIGHT_MIRROR else 0.0
    if rel_yaw <= (-14.0 + right_h):
        return PoseZone.RIGHT_MIRROR

    # 4. DASHBOARD: Downward glance CONSTRAINED within the forward road yaw cone
    dash_hyst = hysteresis_deg if dashboard_hysteresis_deg is None else dashboard_hysteresis_deg
    dash_h = dash_hyst if current_zone == PoseZone.DASHBOARD else 0.0
    dash_b = dashboard_pitch_deg if math.isfinite(dashboard_pitch_deg) else DEFAULT_DASHBOARD_PITCH_DEG
    if rel_pitch <= (dash_b + dash_h) and abs(rel_yaw) < 16.0:
        return PoseZone.DASHBOARD

    # 5. CENTER: Nominal forward road orientation
    return PoseZone.CENTER


def estimate_head_pose(
    landmarks: Union[Sequence[NormalizedLandmark], np.ndarray],
    frame_width: int = 1280,
    frame_height: int = 720,
    neutral_pitch_deg: float = 0.0,
    neutral_yaw_deg: float = 0.0,
    neutral_rot_mat: Optional[np.ndarray] = None,
    is_mirrored: bool = False,
    current_zone: Optional[PoseZone] = None,
    enable_mandible_refinement: bool = False,
    neutral_is_mirrored: Optional[bool] = None,
    dashboard_pitch_deg: float = DEFAULT_DASHBOARD_PITCH_DEG,
    facial_transform_matrix: Optional[Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]] = None,
) -> HeadPoseResult:
    """
    Compute 6-DoF head pose Euler angles and cockpit zone.

    Rotation source, in order (same order of preference as the browser engine):
    1. MediaPipe's facial transformation matrix, when supplied and valid
       (see rotation_from_facial_transform). It fits the full face mesh, so a downward glance
       does not leak into yaw the way the 5-point solvePnP fit does on real faces.
    2. cv2.solvePnP with rigid cranial landmarks (and its iterative fallback).
    3. 2D profile yaw fallback on extreme glances.

    Args:
        landmarks: Sequence of NormalizedLandmark points or (N, 2)/(N, 3) NumPy array.
        frame_width: Video frame width in pixels.
        frame_height: Video frame height in pixels.
        neutral_pitch_deg: Baseline resting pitch angle (default: 0.0°).
        neutral_yaw_deg: Baseline resting yaw angle (default: 0.0°).
        neutral_rot_mat: Baseline resting 3x3 rotation matrix (optional, takes precedence if valid).
        is_mirrored: True if the video frame is horizontally mirrored (selfie/webcam view).
        current_zone: Previous classified PoseZone for transition hysteresis.
        enable_mandible_refinement: If True, conditionally refines pose with mandible points when stationary.

    Returns:
        HeadPoseResult detailing Pitch, Yaw, Roll, relative angles, rotation matrix, and classified PoseZone.
    """
    invalid_result = HeadPoseResult(
        pitch_deg=0.0,
        yaw_deg=0.0,
        roll_deg=0.0,
        zone=PoseZone.UNKNOWN,
        is_looking_away=False,  # CRITICAL: Face loss or invalid measurement is NOT looking away
        is_valid=False,
        rel_pitch_deg=0.0,
        rel_yaw_deg=0.0,
        rel_roll_deg=0.0,
        rot_mat=None,
    )

    if landmarks is None:
        return invalid_result

    # Determine available landmarks count and indices
    try:
        num_landmarks = len(landmarks)
    except (TypeError, AttributeError):
        return invalid_result

    min_required = max(SOLVEPNP_LANDMARK_INDICES) + 1
    if num_landmarks < min_required:
        return invalid_result

    # Extract 2D image points in pixel space
    try:
        if isinstance(landmarks, np.ndarray):
            if landmarks.max() <= 1.5:
                # Normalized coordinates in [0, 1]
                image_pts = np.array(
                    [
                        (landmarks[idx, 0] * frame_width, landmarks[idx, 1] * frame_height)
                        for idx in SOLVEPNP_LANDMARK_INDICES
                    ],
                    dtype=np.float64,
                )
            else:
                image_pts = np.array(
                    [landmarks[idx, :2] for idx in SOLVEPNP_LANDMARK_INDICES],
                    dtype=np.float64,
                )
        else:
            image_pts = np.array(
                [
                    (landmarks[idx].x * frame_width, landmarks[idx].y * frame_height)
                    for idx in SOLVEPNP_LANDMARK_INDICES
                ],
                dtype=np.float64,
            )
    except (IndexError, AttributeError, ValueError):
        return invalid_result

    # Numerical validation: finite coordinates
    if not np.all(np.isfinite(image_pts)):
        return invalid_result

    # Bounding box span validation: reject collapsed/degenerate landmark sets (< 5 pixels)
    span = np.ptp(image_pts, axis=0)
    if span[0] < 5.0 or span[1] < 5.0:
        return invalid_result

    # Facial reference scale: outer interocular distance in pixels (landmarks 33 and 263)
    d_ref_px = float(np.linalg.norm(image_pts[2] - image_pts[3]))

    # Approximate pinhole camera intrinsic matrix
    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # Solve Perspective-n-Point pose problem
    # Primary: SQPnP on the 5 rigid cranial landmarks (1, 33, 263, 6, 10).
    # Mandible/jaw points (152, 61, 291) are excluded from the baseline solve to render pose
    # estimation invariant to jaw movement (yawning, speech, laughter).
    primary_success = False
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    mean_res = float("inf")

    # 1. MediaPipe facial transformation matrix (preferred; skips solvePnP entirely)
    matrix_rot = rotation_from_facial_transform(facial_transform_matrix)

    if matrix_rot is None and len(image_pts) >= len(SOLVEPNP_LANDMARK_INDICES):
        rigid_3d = CANONICAL_3D_FACE_POINTS[list(RIGID_SOLVEPNP_INDICES)]
        rigid_2d = image_pts[list(RIGID_SOLVEPNP_INDICES)]
        try:
            solve_ok, rvec_cand, tvec_cand = cv2.solvePnP(
                rigid_3d,
                rigid_2d,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_SQPNP,
            )
            if solve_ok:
                valid, m_res, _ = validate_pnp_solution(
                    rigid_3d,
                    rigid_2d,
                    rvec_cand,
                    tvec_cand,
                    camera_matrix,
                    dist_coeffs,
                    d_ref_px,
                )
                if valid:
                    primary_success = True
                    rvec, tvec = rvec_cand, tvec_cand
                    mean_res = m_res
        except cv2.error:
            primary_success = False

        # Conditional Mandible Consistency & Refinement Investigation
        if primary_success and rvec is not None and tvec is not None:
            mandible_3d = CANONICAL_3D_FACE_POINTS[list(MANDIBLE_SOLVEPNP_INDICES)]
            mandible_2d = image_pts[list(MANDIBLE_SOLVEPNP_INDICES)]
            try:
                proj_mandible, _ = cv2.projectPoints(mandible_3d, rvec, tvec, camera_matrix, dist_coeffs)
                resids_mandible = np.linalg.norm(mandible_2d - proj_mandible.reshape(-1, 2), axis=1)
                norm_mandible_max = float(np.max(resids_mandible)) / max(20.0, d_ref_px)

                # Only attempt refinement if enabled AND jaw is stationary (max mandible residual <= 0.06 * d_ref)
                if enable_mandible_refinement and norm_mandible_max <= 0.06:
                    ref_ok, rvec_ref, tvec_ref = cv2.solvePnP(
                        CANONICAL_3D_FACE_POINTS,
                        image_pts,
                        camera_matrix,
                        dist_coeffs,
                        rvec=rvec.copy(),
                        tvec=tvec.copy(),
                        useExtrinsicGuess=True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ref_ok:
                        ref_valid, _, _ = validate_pnp_solution(
                            CANONICAL_3D_FACE_POINTS,
                            image_pts,
                            rvec_ref,
                            tvec_ref,
                            camera_matrix,
                            dist_coeffs,
                            d_ref_px,
                        )
                        proj_rigid_ref, _ = cv2.projectPoints(rigid_3d, rvec_ref, tvec_ref, camera_matrix, dist_coeffs)
                        rigid_mean_ref = float(np.mean(np.linalg.norm(rigid_2d - proj_rigid_ref.reshape(-1, 2), axis=1)))
                        if ref_valid and rigid_mean_ref <= mean_res * 1.20:
                            rvec, tvec = rvec_ref, tvec_ref
            except (cv2.error, ValueError):
                pass  # Keep pure rigid solve on any projection or refinement issue

    if matrix_rot is None and (not primary_success or rvec is None or tvec is None):
        # Fallback: Iterative Levenberg-Marquardt solver over all available points
        pts_3d = CANONICAL_3D_FACE_POINTS[:len(image_pts)]
        try:
            fallback_ok, rvec_cand, tvec_cand = cv2.solvePnP(
                pts_3d,
                image_pts,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if fallback_ok:
                valid, _, _ = validate_pnp_solution(
                    pts_3d,
                    image_pts,
                    rvec_cand,
                    tvec_cand,
                    camera_matrix,
                    dist_coeffs,
                    d_ref_px,
                )
                if valid:
                    rvec, tvec = rvec_cand, tvec_cand
        except cv2.error:
            pass

    if matrix_rot is not None:
        rot_mat = matrix_rot
    elif rvec is not None and tvec is not None:
        # Convert rotation vector to 3x3 rotation matrix
        rot_mat, _ = cv2.Rodrigues(rvec)
        if not is_valid_rotation_matrix(rot_mat):
            rvec, tvec = None, None

    if matrix_rot is None and (rvec is None or tvec is None):
        # 2D Landmark Profile Fallback: When 3D PnP fails due to severe yaw foreshortening/far-eye occlusion
        # (e.g. driver looking out wing mirror at ~45°-65° profile relative to an oblique camera):
        # Estimate camera-relative yaw geometrically from canonical 3D nose/sellion/eye ratios.
        try:
            approx_abs_yaw = _estimate_2d_profile_fallback_yaw(
                image_pts=image_pts,
                frame_width=frame_width,
                is_mirrored=is_mirrored,
            )
            if approx_abs_yaw is not None:
                # Resolve effective neutral yaw in the current camera's driver-centric frame
                # so fallback stays consistent with both scalar and SO(3) neutral calibration.
                eff_neutral_yaw = neutral_yaw_deg
                eff_neutral_pitch = neutral_pitch_deg
                if neutral_rot_mat is not None and is_valid_rotation_matrix(neutral_rot_mat):
                    r_neut_fb = build_neutral_matrix(
                        neutral_pitch_deg=neutral_pitch_deg,
                        neutral_yaw_deg=neutral_yaw_deg,
                        neutral_rot_mat=neutral_rot_mat,
                        is_mirrored=is_mirrored,
                        neutral_is_mirrored=neutral_is_mirrored,
                    )
                    n_raw_yaw, n_raw_pitch, _ = extract_euler_yxz(r_neut_fb)
                    eff_neutral_yaw = n_raw_yaw if is_mirrored else -n_raw_yaw
                    eff_neutral_pitch = -n_raw_pitch

                approx_rel_yaw = approx_abs_yaw - eff_neutral_yaw
                fallback_zone = classify_pose_zone(
                    pitch_deg=0.0,
                    yaw_deg=approx_rel_yaw,
                    neutral_pitch_deg=0.0,
                    neutral_yaw_deg=0.0,
                    current_zone=current_zone,
                )

                # Safety guard: an approximate 2D fallback triggered after 3D solvePnP failure
                # must NEVER fabricate a false-safe CENTER classification. If the fallback
                # estimate cannot reliably distinguish off-center profile gaze from CENTER,
                # emit invalid_result (is_valid=False, zone=PoseZone.UNKNOWN).
                if fallback_zone == PoseZone.CENTER:
                    return invalid_result

                return HeadPoseResult(
                    pitch_deg=eff_neutral_pitch,
                    yaw_deg=approx_abs_yaw,
                    roll_deg=0.0,
                    zone=fallback_zone,
                    is_looking_away=True,
                    is_valid=True,
                    rel_pitch_deg=0.0,
                    rel_yaw_deg=approx_rel_yaw,
                    rel_roll_deg=0.0,
                    rot_mat=None,
                )
        except (IndexError, ZeroDivisionError, TypeError, ValueError):
            pass
        return invalid_result

    # Build calibrated neutral matrix: R_neutral
    R_neutral = build_neutral_matrix(
        neutral_pitch_deg=neutral_pitch_deg,
        neutral_yaw_deg=neutral_yaw_deg,
        neutral_rot_mat=neutral_rot_mat,
        is_mirrored=is_mirrored,
        neutral_is_mirrored=neutral_is_mirrored,
    )

    # Compute 3D relative rotation matrix: R_relative = R_neutral.T @ R_pnp
    R_relative = R_neutral.T @ rot_mat
    if not is_valid_rotation_matrix(R_relative):
        R_relative = rot_mat.copy()

    # Closed-form intrinsic Y-X-Z Euler angle extraction
    abs_raw_yaw, abs_raw_pitch, abs_raw_roll = extract_euler_yxz(rot_mat)
    rel_raw_yaw, rel_raw_pitch, rel_raw_roll = extract_euler_yxz(R_relative)

    # Convert Euler yaw and roll to driver-centric convention:
    # Turning to driver's LEFT is positive (+yaw), turning to RIGHT is negative (-yaw).
    # Tilting toward driver's RIGHT shoulder is positive (+roll).
    # Nodding DOWN is negative (-pitch), looking UP is positive (+pitch).
    # On an unmirrored camera, OpenCV camera frame has +X to right, so left turn is -Y rotation.
    # On a mirrored camera (selfie/flip), the horizontal axis is already inverted.
    if is_mirrored:
        yaw = abs_raw_yaw
        pitch = -abs_raw_pitch
        roll = -abs_raw_roll
        rel_yaw = rel_raw_yaw
        rel_pitch = -rel_raw_pitch
        rel_roll = -rel_raw_roll
    else:
        yaw = -abs_raw_yaw
        pitch = -abs_raw_pitch
        roll = abs_raw_roll
        rel_yaw = -rel_raw_yaw
        rel_pitch = -rel_raw_pitch
        rel_roll = rel_raw_roll

    zone = classify_pose_zone(
        pitch_deg=rel_pitch,
        yaw_deg=rel_yaw,
        roll_deg=rel_roll,
        neutral_pitch_deg=0.0,
        neutral_yaw_deg=0.0,
        current_zone=current_zone,
        dashboard_pitch_deg=dashboard_pitch_deg,
        dashboard_hysteresis_deg=DASHBOARD_HYSTERESIS_DEG,
    )
    is_looking_away = zone != PoseZone.CENTER

    return HeadPoseResult(
        pitch_deg=pitch,
        yaw_deg=yaw,
        roll_deg=roll,
        zone=zone,
        is_looking_away=is_looking_away,
        is_valid=True,
        rel_pitch_deg=rel_pitch,
        rel_yaw_deg=rel_yaw,
        rel_roll_deg=rel_roll,
        rot_mat=rot_mat,
    )
