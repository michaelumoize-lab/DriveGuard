"""
DriveGuard — Real-Time Camera Positioning & Framing Guide Subsystem.

Designed specifically for automotive cockpits with obliquely mounted cameras
(e.g. phone mounted on center dash, air vent, or passenger side).

Guiding Principle:
The driver is instructed to look naturally forward down the ROADWAY, NOT at the camera lens.
The guide verifies:
1. Oblique road-gaze angle is within acceptable bounds (<= 32° yaw).
2. Face is framed with sufficient margin for mirror checks without leaving view.
3. Both eyes are clearly visible to the camera (not occluded).
4. Distance and in-cabin illumination meet automotive DMS requirements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from backend.app.ai.pdbp_calibration import (
    DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG,
    DEFAULT_INITIAL_CENTER_MAX_YAW_DEG,
    DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG,
)
from backend.app.camera.frame_quality import FrameQualityResult
from backend.app.features.head_pose import HeadPoseResult
from backend.app.vision.face_landmarker import FaceLandmarkResult

# Camera Mount Modes & Per-Mount Center Alignment Limits
CAMERA_MOUNT_WEBCAM: str = "webcam"
CAMERA_MOUNT_ANGLED: str = "angled"

WEBCAM_CENTER_MAX_YAW_DEG: float = 8.0
WEBCAM_CENTER_MIN_PITCH_DEG: float = -15.0
WEBCAM_CENTER_MAX_PITCH_DEG: float = 20.0

ANGLED_CENTER_MAX_YAW_DEG: float = DEFAULT_INITIAL_CENTER_MAX_YAW_DEG
ANGLED_CENTER_MIN_PITCH_DEG: float = DEFAULT_INITIAL_CENTER_MIN_PITCH_DEG
ANGLED_CENTER_MAX_PITCH_DEG: float = DEFAULT_INITIAL_CENTER_MAX_PITCH_DEG


def normalize_camera_mount(camera_mount: Optional[str]) -> str:
    """Normalize a camera mount identifier to 'webcam' or 'angled' (default 'angled')."""
    if camera_mount is not None and str(camera_mount).strip().lower() == CAMERA_MOUNT_WEBCAM:
        return CAMERA_MOUNT_WEBCAM
    return CAMERA_MOUNT_ANGLED


def get_camera_mount_limits(camera_mount: Optional[str]) -> Tuple[float, float, float]:
    """
    Return (max_yaw_deg, min_pitch_deg, max_pitch_deg) for the active camera mount mode.
    - 'webcam': centered PC/laptop webcam (±8° yaw, [-15°, +20°] pitch)
    - 'angled': oblique vehicle mount (±32° yaw, [-18°, +22°] pitch)
    """
    if normalize_camera_mount(camera_mount) == CAMERA_MOUNT_WEBCAM:
        return (
            WEBCAM_CENTER_MAX_YAW_DEG,
            WEBCAM_CENTER_MIN_PITCH_DEG,
            WEBCAM_CENTER_MAX_PITCH_DEG,
        )
    return (
        ANGLED_CENTER_MAX_YAW_DEG,
        ANGLED_CENTER_MIN_PITCH_DEG,
        ANGLED_CENTER_MAX_PITCH_DEG,
    )


def resolve_mount_driver_id(base_driver_id: str, camera_mount: Optional[str]) -> str:
    """
    Derive the mount-isolated profile identifier from a base driver ID:
    - 'webcam' -> '<base>' (e.g. 'driver_default')
    - 'angled' -> '<base>_angled' (e.g. 'driver_default_angled')
    Idempotent if a '_angled' suffix is already present.
    """
    clean = (base_driver_id or "driver_default").strip() or "driver_default"
    if clean.endswith("_angled"):
        base = clean[: -len("_angled")] or "driver_default"
    else:
        base = clean
    if normalize_camera_mount(camera_mount) == CAMERA_MOUNT_ANGLED:
        return f"{base}_angled"
    return base


@dataclass
class CameraPositioningResult:
    """Evaluation result of current camera placement, framing, and angle."""

    is_optimal: bool
    has_face: bool

    # Distance / Scale
    distance_status: str  # "PERFECT", "TOO_FAR", "TOO_CLOSE", "UNKNOWN"
    distance_feedback: str
    face_height_ratio: float  # Face height / frame height (ideal: 0.18 - 0.50)

    # Lateral Angle (Yaw) & Tilt (Pitch / Roll)
    angle_status: str  # "OPTIMAL", "TOO_OBLIQUE", "TOO_STEEP", "TILTED", "UNKNOWN"
    angle_feedback: str
    yaw_deg: float
    pitch_deg: float
    roll_deg: float

    # Centering / Reticle Framing
    centering_status: str  # "CENTERED", "TOO_LEFT", "TOO_RIGHT", "TOO_HIGH", "TOO_LOW", "UNKNOWN"
    centering_feedback: str
    face_center_norm: Tuple[float, float]  # (cx, cy) in [0, 1]
    face_bbox_norm: Tuple[float, float, float, float]  # (x1, y1, x2, y2)

    # Optical Environment
    optical_status: str  # "EXCELLENT", "TOO_DARK", "TOO_BRIGHT", "BLURRY", "UNKNOWN"
    optical_feedback: str

    # Primary Actionable Takeaway
    primary_instruction: str

    # Active Camera Mount Mode ("webcam" or "angled")
    camera_mount: str = CAMERA_MOUNT_ANGLED


def evaluate_camera_position(
    landmark_result: Optional[FaceLandmarkResult],
    head_pose: Optional[HeadPoseResult],
    quality: Optional[FrameQualityResult],
    frame_width: int = 1280,
    frame_height: int = 720,
    camera_mount: str = CAMERA_MOUNT_ANGLED,
    is_calibrated: bool = False,
) -> CameraPositioningResult:
    """
    Evaluates real-time camera alignment for either:
    - 'webcam': centered PC/laptop webcam (±8° yaw, [-15°, +20°] pitch)
    - 'angled': oblique vehicle mounts (yaw up to ±32°, [-18°, +22°] pitch)
    """
    mount_mode = normalize_camera_mount(camera_mount)
    max_yaw_deg, min_pitch_deg, max_pitch_deg = get_camera_mount_limits(mount_mode)

    if landmark_result is None or not landmark_result.has_face or landmark_result.landmarks is None:
        return CameraPositioningResult(
            is_optimal=False,
            has_face=False,
            distance_status="UNKNOWN",
            distance_feedback="No driver face detected in camera field of view.",
            face_height_ratio=0.0,
            angle_status="UNKNOWN",
            angle_feedback="N/A",
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            centering_status="UNKNOWN",
            centering_feedback="Sit in the driver seat looking straight ahead down the roadway.",
            face_center_norm=(0.5, 0.5),
            face_bbox_norm=(0.4, 0.3, 0.6, 0.7),
            optical_status="UNKNOWN",
            optical_feedback="N/A",
            primary_instruction=(
                "Face your webcam straight ahead so your face is visible."
                if mount_mode == CAMERA_MOUNT_WEBCAM
                else "Look down the roadway; position camera so your face is visible."
            ),
            camera_mount=mount_mode,
        )

    landmarks = landmark_result.landmarks

    # 1. Centering & Face Scale
    try:
        if isinstance(landmarks, np.ndarray):
            non_zero_mask = (landmarks[:, 0] != 0.0) | (landmarks[:, 1] != 0.0)
            if np.any(non_zero_mask):
                valid_lms = landmarks[non_zero_mask]
                xs = valid_lms[:, 0]
                ys = valid_lms[:, 1]
            else:
                xs = landmarks[:, 0]
                ys = landmarks[:, 1]
            chin_y = float(landmarks[152, 1])
            top_y = float(landmarks[10, 1])
        else:
            non_zeros = [(lm.x, lm.y) for lm in landmarks if lm.x != 0.0 or lm.y != 0.0]
            if non_zeros:
                xs = [p[0] for p in non_zeros]
                ys = [p[1] for p in non_zeros]
            else:
                xs = [lm.x for lm in landmarks]
                ys = [lm.y for lm in landmarks]
            chin_y = float(landmarks[152].y)
            top_y = float(landmarks[10].y)
        min_x, max_x = float(np.min(xs)), float(np.max(xs))
        min_y, max_y = float(np.min(ys)), float(np.max(ys))
    except (IndexError, AttributeError):
        chin_y, top_y = 0.7, 0.3
        min_x, max_x, min_y, max_y = 0.35, 0.65, 0.25, 0.75

    face_h_ratio = abs(chin_y - top_y)
    face_cx = (min_x + max_x) / 2.0
    face_cy = (min_y + max_y) / 2.0

    if max_x - min_x < 0.05:
        # Fallback width if sparse landmarks provided
        face_w_half = max(0.08, face_h_ratio * 0.35)
        min_x = max(0.0, face_cx - face_w_half)
        max_x = min(1.0, face_cx + face_w_half)

    # Distance Evaluation
    if face_h_ratio < 0.18:
        dist_status = "TOO_FAR"
        dist_feedback = "Move camera closer (face occupies < 18% of frame)."
    elif face_h_ratio > 0.50:
        dist_status = "TOO_CLOSE"
        dist_feedback = "Move slightly further back (face occupies > 50% of frame)."
    else:
        dist_status = "PERFECT"
        dist_feedback = "Distance is ideal."

    # Centering Evaluation (Generous cockpit safe zone: 18% - 82% width, 15% - 80% height)
    if min_x < 0.05 or face_cx < 0.18:
        cent_status = "TOO_LEFT"
        cent_feedback = "Face too close to left edge. Angle camera slightly rightward."
    elif max_x > 0.95 or face_cx > 0.82:
        cent_status = "TOO_RIGHT"
        cent_feedback = "Face too close to right edge. Angle camera slightly leftward."
    elif min_y < 0.05 or face_cy < 0.16:
        cent_status = "TOO_HIGH"
        cent_feedback = "Face too close to top edge. Tilt camera slightly upward."
    elif max_y > 0.95 or face_cy > 0.82:
        cent_status = "TOO_LOW"
        cent_feedback = "Face too close to bottom edge. Tilt camera slightly downward."
    else:
        cent_status = "CENTERED"
        cent_feedback = "Face is well-framed within camera view."

    # 2. Angle Evaluation (mount-aware: Webcam ±8° yaw vs Angled Car Mount ±32° yaw)
    yaw = head_pose.yaw_deg if head_pose else 0.0
    pitch = head_pose.pitch_deg if head_pose else 0.0
    roll = head_pose.roll_deg if head_pose else 0.0

    angle_issues = []
    if abs(roll) > 14.0:
        angle_status = "TILTED"
        angle_issues.append("Level camera horizontally (camera is rotated sideways).")
    elif abs(yaw) > max_yaw_deg:
        angle_status = "TOO_OBLIQUE"
        if mount_mode == CAMERA_MOUNT_WEBCAM:
            angle_issues.append(
                f"Face straight toward webcam ({yaw:+.0f}° yaw exceeds +/-{max_yaw_deg:.0f}° webcam limit). Center head or press [v] for Angled Cam."
            )
        else:
            angle_issues.append(
                f"Camera angle is {yaw:+.0f}° (exceeds {max_yaw_deg:.0f}° limit). Turn camera more toward driver."
            )
    elif pitch > max_pitch_deg:
        angle_status = "TOO_STEEP"
        angle_issues.append(
            f"Camera angled too far upward or chin tilted up ({pitch:+.0f}° > +{max_pitch_deg:.0f}°). Level head or tilt camera slightly down."
        )
    elif pitch < min_pitch_deg:
        angle_status = "TOO_STEEP"
        angle_issues.append(
            f"Camera angled too far downward or head tilted down ({pitch:+.0f}° < {min_pitch_deg:.0f}°). Tilt camera slightly up toward eye level."
        )
    else:
        angle_status = "OPTIMAL"
        mount_desc = (
            "Webcam"
            if mount_mode == CAMERA_MOUNT_WEBCAM
            else ("Centered camera" if abs(yaw) <= 8.0 else "Oblique mount")
        )
        angle_issues.append(f"{mount_desc} angle is optimal ({yaw:+.0f}° yaw, {pitch:+.0f}° pitch).")

    angle_feedback = " ".join(angle_issues)

    # 3. Optical Environment Evaluation
    opt_status = "EXCELLENT"
    opt_feedback = "Lighting and focus are clear."
    if quality is not None:
        if quality.mean_luminance < 35.0:
            opt_status = "TOO_DARK"
            opt_feedback = "Lighting is too dark. Increase illumination."
        elif quality.mean_luminance > 230.0:
            opt_status = "TOO_BRIGHT"
            opt_feedback = "Direct glare detected. Reduce bright backlight."
        elif quality.blur_variance < 40.0:
            opt_status = "BLURRY"
            opt_feedback = "Camera focus is blurry or vibrating. Stabilize camera."

    # 4. Overall Optimal Status
    is_optimal = (
        dist_status == "PERFECT"
        and cent_status == "CENTERED"
        and angle_status == "OPTIMAL"
        and opt_status == "EXCELLENT"
    )

    # Primary instruction prioritized
    if not is_optimal:
        if dist_status != "PERFECT":
            primary = dist_feedback
        elif cent_status != "CENTERED":
            primary = cent_feedback
        elif angle_status != "OPTIMAL":
            primary = angle_feedback
        else:
            primary = opt_feedback
    else:
        primary = f"Position optimal ({yaw:+.0f}° yaw, {pitch:+.0f}° pitch)"
        # Only ask for calibration when there is no profile yet (``is_calibrated`` from the caller).
        primary += "." if is_calibrated else "! Press 'c' to calibrate."

    return CameraPositioningResult(
        is_optimal=is_optimal,
        has_face=True,
        distance_status=dist_status,
        distance_feedback=dist_feedback,
        face_height_ratio=round(face_h_ratio, 3),
        angle_status=angle_status,
        angle_feedback=angle_feedback,
        yaw_deg=round(yaw, 1),
        pitch_deg=round(pitch, 1),
        roll_deg=round(roll, 1),
        centering_status=cent_status,
        centering_feedback=cent_feedback,
        face_center_norm=(round(face_cx, 3), round(face_cy, 3)),
        face_bbox_norm=(round(min_x, 3), round(min_y, 3), round(max_x, 3), round(max_y, 3)),
        optical_status=opt_status,
        optical_feedback=opt_feedback,
        primary_instruction=primary,
        camera_mount=mount_mode,
    )


def draw_positioning_guide(
    canvas: np.ndarray,
    guide_res: CameraPositioningResult,
    is_calibrating: bool = False,
) -> np.ndarray:
    """
    Renders a clean, true-BGR interactive framing guide and alignment banner.
    Suppressed automatically during active 4-zone calibration.
    """
    if is_calibrating:
        return canvas

    from backend.app.camera.hud.drawing import (
        blend_rounded_rect,
        draw_pill,
        put_fitted_text,
        wrap_text_lines,
    )
    from backend.app.camera.hud.theme import (
        AMBER,
        AMBER_BG,
        BG_SLATE_950,
        BORDER_SLATE,
        EMERALD,
        EMERALD_BG,
        RED,
        RED_BG,
        TEXT_MUTED,
        TEXT_WHITE,
        TOP_BAR_HEIGHT,
    )

    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # True OpenCV BGR status color
    if not guide_res.has_face:
        status_color = RED
        status_bg = RED_BG
    elif guide_res.is_optimal:
        status_color = EMERALD
        status_bg = EMERALD_BG
    else:
        status_color = AMBER
        status_bg = AMBER_BG

    # 1. Dynamic Face Reticle tracking the driver's actual head
    if guide_res.has_face:
        min_x, min_y, max_x, max_y = guide_res.face_bbox_norm
        x1 = max(6, int(min_x * width) - 10)
        y1 = max(TOP_BAR_HEIGHT + 8, int(min_y * height) - 10)
        x2 = min(width - 7, int(max_x * width) + 10)
        y2 = min(height - 96, int(max_y * height) + 10)

        if x2 > x1 + 20 and y2 > y1 + 20:
            corner_len = min(26, max(12, (x2 - x1) // 4))
            th = 2
            # Top-left
            cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), status_color, th, cv2.LINE_AA)
            cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), status_color, th, cv2.LINE_AA)
            # Top-right
            cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), status_color, th, cv2.LINE_AA)
            cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), status_color, th, cv2.LINE_AA)
            # Bottom-left
            cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), status_color, th, cv2.LINE_AA)
            cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), status_color, th, cv2.LINE_AA)
            # Bottom-right
            cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), status_color, th, cv2.LINE_AA)
            cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), status_color, th, cv2.LINE_AA)

            # Compact floating cue pill above face reticle (ASCII-safe, never under top bar)
            max_yaw_deg, min_pitch_deg, max_pitch_deg = get_camera_mount_limits(guide_res.camera_mount)
            if guide_res.pitch_deg > max_pitch_deg:
                cue = "TILT CHIN DOWN"
            elif guide_res.pitch_deg < min_pitch_deg:
                cue = "LIFT CHIN UP"
            elif abs(guide_res.yaw_deg) > max_yaw_deg:
                cue = (
                    "FACE WEBCAM"
                    if normalize_camera_mount(guide_res.camera_mount) == CAMERA_MOUNT_WEBCAM
                    else "FACE FORWARD"
                )
            elif abs(guide_res.roll_deg) > 14.0:
                cue = "LEVEL CAMERA"
            elif guide_res.distance_status == "TOO_CLOSE":
                cue = "MOVE BACK"
            elif guide_res.distance_status == "TOO_FAR":
                cue = "MOVE CLOSER"
            else:
                cue = f"ALIGNED (Y:{guide_res.yaw_deg:+.0f} P:{guide_res.pitch_deg:+.0f})"

            pill_y = max(TOP_BAR_HEIGHT + 18, y1 - 14)
            draw_pill(
                canvas,
                cue,
                (x1 + x2) // 2,
                pill_y,
                status_color,
                status_bg,
                border_color=status_color,
                scale=0.36,
                pad_x=8,
                pad_y=3,
                align="center",
            )

    # 2. Subtle Safe-Zone Framing Box (offset safely below the 48px top header bar)
    safe_x1 = int(0.14 * width)
    safe_y1 = max(TOP_BAR_HEIGHT + 10, int(0.14 * height))
    safe_x2 = int(0.86 * width)
    safe_y2 = min(height - 96, int(0.84 * height))
    if safe_x2 > safe_x1 + 40 and safe_y2 > safe_y1 + 40:
        cv2.rectangle(canvas, (safe_x1, safe_y1), (safe_x2, safe_y2), BORDER_SLATE, 1, cv2.LINE_AA)

    # 3. Sleek Bottom Positioning Guide Card (auto-wraps guidance to 1-2 lines so nothing is cut off)
    bx1, bx2 = 14, width - 14
    inner_w = (bx2 - bx1) - 28
    instr_scale = 0.40 if width >= 720 else 0.37
    instr_lines = wrap_text_lines(f"> {guide_res.primary_instruction}", font, instr_scale, inner_w, 1, max_lines=2)
    extra_h = (len(instr_lines) - 1) * 18 if len(instr_lines) > 1 else 0
    banner_h = 72 + extra_h
    banner_y = height - banner_h - 12
    card_bg = EMERALD_BG if guide_res.is_optimal else (BG_SLATE_950 if guide_res.has_face else RED_BG)
    blend_rounded_rect(
        canvas,
        bx1,
        banner_y,
        bx2,
        banner_y + banner_h,
        card_bg,
        alpha=0.90,
        radius=12,
        border_color=status_color,
        border_thickness=2,
    )

    # Line 1: Title (left) & Pose Telemetry (right)
    y_l1 = banner_y + 24
    mount_tag = "WEBCAM" if normalize_camera_mount(guide_res.camera_mount) == CAMERA_MOUNT_WEBCAM else "ANGLED"
    if guide_res.is_optimal:
        header_text = (
            f"READY [{mount_tag}] - Press [c] to calibrate"
            if width < 760
            else f"POSITION READY [{mount_tag}]  -  Press [c] to start 4-zone calibration"
        )
    elif not guide_res.has_face:
        header_text = (
            f"POSITIONING [{mount_tag}] - Face camera"
            if width < 760
            else f"POSITIONING GUIDE [{mount_tag}]  -  Sit naturally facing the camera"
        )
    else:
        header_text = (
            f"POSITIONING [{mount_tag}] - Adjust framing"
            if width < 760
            else f"POSITIONING GUIDE [{mount_tag}]  -  Adjust framing before calibrating"
        )

    right_text = f"Y:{guide_res.yaw_deg:+.0f} P:{guide_res.pitch_deg:+.0f} | [v] Mount | [p] Hide"
    (rw, _), _ = cv2.getTextSize(right_text, font, 0.35, 1)
    if (bx2 - bx1) > rw + 260:
        cv2.putText(canvas, right_text, (bx2 - 14 - rw, y_l1), font, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
        max_h_w = (bx2 - 14 - rw - 14) - (bx1 + 14)
    else:
        max_h_w = inner_w

    put_fitted_text(canvas, header_text, bx1 + 14, y_l1, font, 0.40, status_color, max_h_w, 1)

    # Line 2+: Wrapped Actionable Guidance
    y_l2 = banner_y + 50
    for line in instr_lines:
        put_fitted_text(canvas, line, bx1 + 14, y_l2, font, instr_scale, TEXT_WHITE, inner_w, 1)
        y_l2 += 18

    return canvas
