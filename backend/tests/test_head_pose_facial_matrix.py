"""
Head pose from MediaPipe's facial transformation matrix (Python engine).

On real faces the 5-point solvePnP fit leaked downward glances into yaw (~0.7 deg of "left" per
degree of pitch), so speedometer glances, look-aways and nods crossed the 14 deg LEFT_MIRROR line.
The matrix fits the whole face mesh; the browser engine already uses it. These tests pin the
Python matrix path to the same conventions.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import backend.app.ai  # noqa: F401  (import order: avoids a circular import in the pipeline)
from backend.app.features.head_pose import (
    PoseZone,
    estimate_head_pose,
    rotation_from_facial_transform,
)
from backend.app.vision.face_landmarker import NormalizedLandmark, _column_major_transform
from scripts.validation.cross_language_parity_harness import FRAME_H, FRAME_W, create_face_landmarks


def _fixture(yaw=0.0, pitch=0.0, roll=0.0):
    lms, mat_flat = create_face_landmarks(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
    return [NormalizedLandmark(x=p["x"], y=p["y"], z=p["z"]) for p in lms], mat_flat


@pytest.mark.parametrize(
    "yaw,pitch,roll",
    [(0, 0, 0), (25, 0, 0), (-25, 0, 0), (0, -20, 0), (0, 0, 15), (25, -20, 15)],
)
def test_matrix_path_recovers_pose(yaw, pitch, roll):
    lms, mat = _fixture(yaw, pitch, roll)
    res = estimate_head_pose(lms, FRAME_W, FRAME_H, is_mirrored=False, facial_transform_matrix=mat)
    assert res.is_valid
    assert res.yaw_deg == pytest.approx(yaw, abs=0.05)
    assert res.pitch_deg == pytest.approx(pitch, abs=0.05)
    assert res.roll_deg == pytest.approx(roll, abs=0.05)


def test_matrix_takes_precedence_over_landmarks():
    """A pure downward glance in the matrix stays pure pitch even if the landmarks disagree."""
    lms_turned, _ = _fixture(yaw=25.0)  # landmarks say "turned left 25 deg"
    _, mat_down = _fixture(pitch=-22.0)  # matrix says "looking down 22 deg"
    res = estimate_head_pose(lms_turned, FRAME_W, FRAME_H, is_mirrored=False, facial_transform_matrix=mat_down)
    assert res.yaw_deg == pytest.approx(0.0, abs=0.05)
    assert res.pitch_deg == pytest.approx(-22.0, abs=0.05)
    assert res.zone == PoseZone.DASHBOARD


def test_invalid_or_missing_matrix_falls_back_to_solvepnp():
    lms, _ = _fixture(yaw=25.0)
    baseline = estimate_head_pose(lms, FRAME_W, FRAME_H, is_mirrored=False)
    for bad in (None, [0.0] * 16, [float("nan")] * 16, [1.0, 2.0, 3.0]):
        res = estimate_head_pose(lms, FRAME_W, FRAME_H, is_mirrored=False, facial_transform_matrix=bad)
        assert res.yaw_deg == pytest.approx(baseline.yaw_deg, abs=1e-9)
        assert res.pitch_deg == pytest.approx(baseline.pitch_deg, abs=1e-9)


def test_mirrored_matrix_flips_yaw_like_solvepnp():
    lms, mat = _fixture(yaw=25.0)
    plain = estimate_head_pose(lms, FRAME_W, FRAME_H, is_mirrored=False, facial_transform_matrix=mat)
    mirrored = estimate_head_pose(lms, FRAME_W, FRAME_H, is_mirrored=True, facial_transform_matrix=mat)
    assert mirrored.yaw_deg == pytest.approx(-plain.yaw_deg, abs=1e-6)
    assert mirrored.pitch_deg == pytest.approx(plain.pitch_deg, abs=1e-6)


def test_relative_angles_use_neutral_with_matrix():
    lms, mat = _fixture(yaw=5.0, pitch=-22.0)
    _, mat_neutral = _fixture(yaw=5.0, pitch=0.0)
    neutral = rotation_from_facial_transform(mat_neutral)
    res = estimate_head_pose(
        lms, FRAME_W, FRAME_H, is_mirrored=False, neutral_rot_mat=neutral, facial_transform_matrix=mat
    )
    assert res.rel_yaw_deg == pytest.approx(0.0, abs=0.5)
    assert res.rel_pitch_deg == pytest.approx(-22.0, abs=0.5)


def test_nested_4x4_and_column_major_layouts():
    _, mat_flat = _fixture(yaw=10.0, pitch=-5.0)
    rot = rotation_from_facial_transform(mat_flat)
    assert rot is not None and np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    nested = np.eye(4)
    nested[:3, :3] = rot  # nested 4x4 is used as given (browser behaviour)
    assert np.allclose(rotation_from_facial_transform(nested), rot)


def test_landmarker_exports_column_major_layout():
    """MediaPipe's Python API returns 4x4 row-major; we hand head pose the browser's column-major layout."""
    _, mat_flat = _fixture(yaw=12.0, pitch=-8.0)
    col_major = np.asarray(mat_flat, dtype=np.float64)
    row_major_4x4 = col_major.reshape(4, 4).T  # what the Python API would return
    exported = _column_major_transform(SimpleNamespace(facial_transformation_matrixes=[row_major_4x4]))
    assert exported is not None and np.allclose(exported, col_major)
    assert _column_major_transform(SimpleNamespace(facial_transformation_matrixes=[])) is None
