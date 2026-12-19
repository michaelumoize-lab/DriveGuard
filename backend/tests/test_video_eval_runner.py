"""
Tests for the offline video runner (scripts/run_video_eval.py, scripts/video_eval/).

The end-to-end tests run the real LocalMonitoringService on a generated video file. Only the
MediaPipe stage is replaced by a scripted landmarker that returns the repository's synthetic
478-point face (open eyes, periodic blinks, one long closure), so calibration, decisions, alerts,
telemetry, labels and the preview path are all exercised without real footage.
"""

from __future__ import annotations

import json
import re
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List

import cv2
import numpy as np
import pytest

from backend.app.camera.session_recorder import CSV_COLUMNS
from backend.app.vision.face_landmarker import FaceLandmarkResult, FaceLandmarkStatus
from backend.tests.test_end_to_end_authoritative_pipeline import _make_sharp_frame, _make_synthetic_landmarks
from scripts.video_eval import datasets as ds
from scripts.video_eval import runner as rn

REPO_ROOT = Path(__file__).resolve().parents[2]

OPEN_EAR = 0.30
CLOSED_EAR = 0.08
CLOSURE_START_S = 40.0
CLOSURE_END_S = 43.5


def _scripted_ear(t_s: float) -> float:
    if CLOSURE_START_S <= t_s < CLOSURE_END_S:
        return CLOSED_EAR
    # 0.2 s blink every 3 s
    return CLOSED_EAR if (t_s % 3.0) >= 2.8 else OPEN_EAR


class ScriptedLandmarker:
    """Stands in for DriveGuardFaceLandmarker: landmarks follow the video timestamp, not the pixels."""

    def __init__(self, ear_fn: Callable[[float], float] = _scripted_ear) -> None:
        self.ear_fn = ear_fn
        self._cache: Dict[float, tuple] = {}

    def detect(self, input_data, timestamp_ms=None, color_format="BGR") -> FaceLandmarkResult:
        ear = round(self.ear_fn(float(timestamp_ms) / 1000.0), 3)
        if ear not in self._cache:
            self._cache[ear] = _make_synthetic_landmarks(ear_target=ear, is_mirrored=False)
        return FaceLandmarkResult(
            has_face=True,
            landmarks=self._cache[ear],
            presence_confidence=0.96,
            timestamp_ms=int(timestamp_ms),
            status=FaceLandmarkStatus.TRACKING,
            inference_latency_ms=4.0,
            reasons=("scripted",),
        )

    def draw_landmarks(self, frame, result, **_kwargs):
        return frame.copy()

    def close(self) -> None:
        pass


def _write_video(path: Path, seconds: float, fps: float = 10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.resize(_make_sharp_frame(), (320, 180))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    assert writer.isOpened()
    for _ in range(int(seconds * fps)):
        writer.write(frame)
    writer.release()
    return path


def _rows(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def video_50s(tmp_path_factory) -> Path:
    return _write_video(tmp_path_factory.mktemp("vid") / "clip.mp4", 50.0)


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------


def test_timestamper_starts_at_zero_and_never_goes_backwards() -> None:
    stamper = rn.VideoTimestamper(fps=30.0)
    out = [stamper.next(i, pos) for i, pos in enumerate([100.0, 133.3, 133.3, 0.0, 200.0, 190.0])]
    assert out[0] == 0.0
    assert all(b > a for a, b in zip(out, out[1:]))
    # repeated / backwards decoder positions are forced forward and counted
    assert stamper.forced_forward >= 2


def test_timestamper_falls_back_to_index_over_fps() -> None:
    stamper = rn.VideoTimestamper(fps=25.0)
    out = [stamper.next(i, None) for i in range(3)]
    assert out == [0.0, 40.0, 80.0]


def test_sampler_halves_30_fps_and_keeps_all_when_disabled() -> None:
    sampler = rn.FrameSampler(15.0)
    kept = [sampler.keep(i * 1000.0 / 30.0) for i in range(30)]
    assert sum(kept) == 15
    assert all(rn.FrameSampler(None).keep(t) for t in (0.0, 1.0, 2.0))


# ---------------------------------------------------------------------------
# End to end through the real LocalMonitoringService
# ---------------------------------------------------------------------------


def test_center_calibration_then_closure_alert(video_50s: Path, tmp_path: Path) -> None:
    from backend.app.services.profile_store import profile_store

    user_store = Path(profile_store.storage_dir)
    before = sorted(p.name for p in user_store.glob("*")) if user_store.exists() else []

    out = tmp_path / "P01" / "alert"
    profile_out = tmp_path / "P01" / "_profiles" / "P01.json"
    cfg = rn.VideoRunConfig(sample_fps=None, calibration_mode="center_from_start", driver_id="P01")
    result = rn.run_video(video_50s, out, cfg, profile_out=profile_out, landmarker=ScriptedLandmarker())

    m = result.manifest
    assert m["completed"] and m["engine"] == "PYTHON"
    assert m["frames"]["processed"] == 500
    cal = m["calibration"]
    assert cal["completed"], cal
    assert cal["center_only"] is True
    assert 15.0 <= cal["completed_at_s"] <= 40.0
    assert profile_out.exists()

    rows = _rows(out / rn.TELEMETRY_NAME)
    assert len(rows) == 500
    assert rows[0]["timestamp_ms"] == 0.0
    assert all(b["timestamp_ms"] > a["timestamp_ms"] for a, b in zip(rows, rows[1:]))
    assert set(CSV_COLUMNS) <= set(rows[0]), set(CSV_COLUMNS) - set(rows[0])
    assert [r["frame_id"] for r in rows[:3]] == [1, 2, 3]

    after_cal = [r for r in rows if r["timestamp_ms"] / 1000.0 > cal["completed_at_s"] + 0.5]
    assert all(r["ear_closure_threshold"] > 0 for r in after_cal)
    in_closure = [r for r in rows if CLOSURE_START_S <= r["timestamp_ms"] / 1000.0 <= CLOSURE_END_S + 1.0]
    assert any(r["alert_state"] in ("WARNING", "CRITICAL") for r in in_closure)
    before_closure = [r for r in after_cal if r["timestamp_ms"] / 1000.0 < CLOSURE_START_S]
    assert not any(r["alert_state"] in ("WARNING", "CRITICAL") for r in before_closure)

    # The user's real profile store is never written.
    now = sorted(p.name for p in user_store.glob("*")) if user_store.exists() else []
    assert now == before


def test_profile_mode_reuses_calibration(video_50s: Path, tmp_path: Path) -> None:
    profile_out = tmp_path / "_profiles" / "p.json"
    rn.run_video(
        video_50s,
        tmp_path / "a",
        rn.VideoRunConfig(sample_fps=10.0, calibration_mode="center_from_start"),
        profile_out=profile_out,
        landmarker=ScriptedLandmarker(),
    )
    cfg = rn.VideoRunConfig(sample_fps=10.0, calibration_mode="profile", profile_path=str(profile_out), max_seconds=5.0)
    res = rn.run_video(video_50s, tmp_path / "b", cfg, landmarker=ScriptedLandmarker())
    assert res.manifest["calibration"]["completed"] is True
    rows = _rows(tmp_path / "b" / rn.TELEMETRY_NAME)
    assert rows[-1]["timestamp_ms"] <= 5000.0
    assert all(r["ear_closure_threshold"] > 0 for r in rows[1:])


def test_calibration_window_timeout_runs_uncalibrated(video_50s: Path, tmp_path: Path) -> None:
    cfg = rn.VideoRunConfig(
        sample_fps=10.0, calibration_mode="center_from_start", calibration_window_s=5.0, max_seconds=10.0
    )
    res = rn.run_video(video_50s, tmp_path / "s", cfg, landmarker=ScriptedLandmarker())
    cal = res.manifest["calibration"]
    assert cal["completed"] is False
    assert cal["window_end_s"] == pytest.approx(5.0, abs=0.2)
    assert "did not finish" in cal["failure_reason"]


def test_preview_and_realtime_do_not_change_telemetry(video_50s: Path, tmp_path: Path, monkeypatch) -> None:
    shown: List[np.ndarray] = []
    monkeypatch.setattr(rn.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(rn.cv2, "imshow", lambda _name, img: shown.append(img))
    monkeypatch.setattr(rn.cv2, "waitKey", lambda *_a: -1)
    monkeypatch.setattr(rn.cv2, "destroyWindow", lambda *_a: None)

    cfg = rn.VideoRunConfig(sample_fps=10.0, calibration_mode="center_from_start", max_seconds=25.0)
    rn.run_video(video_50s, tmp_path / "plain", cfg, landmarker=ScriptedLandmarker())
    rn.run_video(
        video_50s,
        tmp_path / "preview",
        cfg,
        landmarker=ScriptedLandmarker(),
        preview=rn.PreviewOptions(enabled=True, realtime=False, hud_mode="diagnostics"),
    )
    assert len(shown) >= 250
    # HUD frame + video-position strip
    assert shown[0].ndim == 3 and shown[0].shape[0] == 180 + rn._PREVIEW_STRIP_PX

    def strip(rows):
        return [{k: v for k, v in r.items() if k != "inference_latency_ms"} for r in rows]

    assert strip(_rows(tmp_path / "plain" / rn.TELEMETRY_NAME)) == strip(
        _rows(tmp_path / "preview" / rn.TELEMETRY_NAME)
    )


def test_preview_quit_marks_run_incomplete(video_50s: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rn.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(rn.cv2, "imshow", lambda *_a: None)
    monkeypatch.setattr(rn.cv2, "waitKey", lambda *_a: ord("q"))
    monkeypatch.setattr(rn.cv2, "destroyWindow", lambda *_a: None)
    res = rn.run_video(
        video_50s,
        tmp_path / "q",
        rn.VideoRunConfig(sample_fps=10.0),
        landmarker=ScriptedLandmarker(),
        preview=rn.PreviewOptions(enabled=True),
    )
    assert res.manifest["completed"] is False and res.manifest["interrupted_by_user"] is True


def test_cache_skips_matching_run_and_force_reruns(video_50s: Path, tmp_path: Path) -> None:
    cfg = rn.VideoRunConfig(sample_fps=5.0, max_seconds=3.0)
    first = rn.run_video(video_50s, tmp_path / "c", cfg, landmarker=ScriptedLandmarker())
    assert not first.skipped_cached
    assert rn.run_video(video_50s, tmp_path / "c", cfg, landmarker=ScriptedLandmarker()).skipped_cached
    assert not rn.run_video(video_50s, tmp_path / "c", cfg, landmarker=ScriptedLandmarker(), force=True).skipped_cached
    changed = rn.VideoRunConfig(sample_fps=10.0, max_seconds=3.0)
    assert not rn.run_video(video_50s, tmp_path / "c", changed, landmarker=ScriptedLandmarker()).skipped_cached


# ---------------------------------------------------------------------------
# Datasets & labels
# ---------------------------------------------------------------------------


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_label_names_match_typescript_labels() -> None:
    ts = (REPO_ROOT / "frontend" / "scripts" / "evaluation" / "labels.ts").read_text(encoding="utf-8")

    def ts_list(name: str) -> tuple:
        match = re.search(rf"export const {name} = \[(.*?)\] as const", ts, re.S)
        assert match, name
        return tuple(re.findall(r'"([A-Z_]+)"', match.group(1)))

    assert ts_list("NEGATIVE_LABELS") == ds.NEGATIVE_LABELS
    assert ts_list("POSITIVE_LABELS") == ds.POSITIVE_LABELS
    assert ts_list("STATE_LABELS") == ds.STATE_LABELS
    assert ts_list("IGNORED_LABELS") == ds.IGNORED_LABELS


def test_build_labels_calibration_and_annotations() -> None:
    segs = ds.build_labels(
        60.0,
        0.1,
        whole_label=None,
        calibration_end_s=22.0,
        gap_label="EXCLUDE",
        annotations=[ds.LabelSegment(30.0, 35.0, "YAWN", "yawn 1"), ds.LabelSegment(10.0, 25.0, "TALKING")],
    )
    assert [(s.start_s, s.end_s, s.label) for s in segs] == [
        (0.0, 22.0, "EXCLUDE"),
        (22.0, 25.0, "TALKING"),
        (25.0, 30.0, "EXCLUDE"),
        (30.0, 35.0, "YAWN"),
        (35.0, pytest.approx(60.1), "EXCLUDE"),
    ]
    with pytest.raises(ValueError):
        ds.build_labels(
            10.0, 0.1, whole_label="TALKING", annotations=[ds.LabelSegment(1, 3, "YAWN"), ds.LabelSegment(2, 4, "YAWN")]
        )


def test_discover_yawdd_mirror_and_dash(tmp_path: Path) -> None:
    root = tmp_path / "YawDD"
    for kind in ("Normal", "Talking", "Yawning"):
        _touch(root / "Mirror" / "Female_mirror" / f"1-FemaleNoGlasses-{kind}.avi")
    _touch(root / "Mirror" / "Male_mirror" / "2-MaleGlasses-Talking.avi")
    _touch(root / "Dash" / "Female" / "1-FemaleNoGlasses.avi")
    ann_file = tmp_path / "ann.csv"
    ann_file.write_text(
        "video,start_s,end_s,label,note\n1-FemaleNoGlasses-Yawning.avi,12,16,YAWN,first\n", encoding="utf-8"
    )

    plans = {p.participant: p for p in ds.discover("yawdd", root, ann_file)}
    p1 = plans["mirror_1-FemaleNoGlasses"]
    assert [j.session for j in p1.jobs] == ["normal", "talking", "yawning"]
    assert [j.calibration for j in p1.jobs] == ["calibrate", "use_profile", "use_profile"]
    assert [j.whole_label for j in p1.jobs] == ["NORMAL_DRIVING", "TALKING", None]
    assert p1.jobs[2].annotations[0].label == "YAWN" and not p1.jobs[2].needs_annotation
    assert all(j.camera_mount == "angled" for j in p1.jobs)
    # no Normal clip -> uncalibrated
    assert plans["mirror_2-MaleGlasses"].jobs[0].calibration == "none"
    dash = plans["dash_1-FemaleNoGlasses"].jobs[0]
    assert dash.needs_annotation and dash.camera_mount == "webcam"


def test_discover_yawdd_talking_and_yawning_is_not_labelled_talking(tmp_path: Path) -> None:
    # Real YawDD file names: "19-FemaleNoGlasses-Talking&Yawning.avi", "20-MaleGlasses-Talking&yawning.avi".
    root = tmp_path / "YawDD" / "Mirror"
    _touch(root / "Female_mirror" / "19-FemaleNoGlasses-Normal.avi")
    _touch(root / "Female_mirror" / "19-FemaleNoGlasses-Talking.avi")
    _touch(root / "Female_mirror" / "19-FemaleNoGlasses-Talking&Yawning.avi")
    _touch(root / "Male_mirror" / "20-MaleGlasses-Talking&yawning.avi")

    plans = {p.participant: p for p in ds.discover("yawdd", root, None)}
    jobs = {j.session: j for j in plans["mirror_19-FemaleNoGlasses"].jobs}
    assert jobs["talking"].whole_label == "TALKING"
    ty = next(j for s, j in jobs.items() if "yawn" in s)
    assert ty.whole_label is None and ty.gap_label == "EXCLUDE" and ty.needs_annotation
    assert ty.calibration == "use_profile"
    lone = plans["mirror_20-MaleGlasses"].jobs[0]
    assert lone.whole_label is None and lone.needs_annotation and lone.calibration == "none"


def test_discover_utarldd(tmp_path: Path) -> None:
    root = tmp_path / "RLDD"
    for cls in ("0", "5", "10"):
        _touch(root / "Fold1_part1" / "01" / f"{cls}.mov")
    _touch(root / "Fold1_part1" / "02" / "0.mp4")  # no drowsy video -> skipped
    plans = ds.discover("uta-rldd", root)
    assert [p.participant for p in plans] == ["Fold1_part1_01"]
    jobs = plans[0].jobs
    assert [(j.session, j.whole_label, j.calibration) for j in jobs] == [
        ("alert", "ALERT_STATE", "calibrate"),
        ("low_vigilance", "LOW_VIGILANCE", "use_profile"),
        ("drowsy", "DROWSY_STATE", "use_profile"),
    ]
    assert jobs[2].dataset_meta["class"] == 10


def test_utarldd_participant_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """Alert video calibrates, the drowsy video reuses the profile, labels land in the study layout."""
    import scripts.run_video_eval as cli

    root = tmp_path / "RLDD"
    _write_video(root / "01" / "0.mp4", 30.0)
    _write_video(root / "01" / "10.mp4", 8.0)
    monkeypatch.setattr(cli, "run_video", partial(rn.run_video, landmarker=ScriptedLandmarker()))
    plan = ds.discover("uta-rldd", root)[0]
    out = tmp_path / "study"
    results = cli.process_participant(plan, str(out), rn.VideoRunConfig(sample_fps=10.0), rn.PreviewOptions(), False)

    assert [r["session"] for r in results] == ["alert", "drowsy"]
    alert_m, drowsy_m = results[0]["manifest"], results[1]["manifest"]
    assert alert_m["calibration"]["completed"] and alert_m["dataset"]["name"] == "UTA-RLDD"
    assert drowsy_m["calibration"]["mode"] == "profile" and drowsy_m["calibration"]["completed"]

    alert_labels = (out / "01" / "alert" / "labels.csv").read_text(encoding="utf-8").splitlines()
    assert alert_labels[1].split(",")[2] == "EXCLUDE"
    assert alert_labels[2].split(",")[2] == "ALERT_STATE"
    drowsy_labels = (out / "01" / "drowsy" / "labels.csv").read_text(encoding="utf-8").splitlines()
    assert len(drowsy_labels) == 2 and drowsy_labels[1].split(",")[2] == "DROWSY_STATE"
    # exactly one .jsonl per session folder (evaluate-study requirement)
    assert len(list((out / "01" / "alert").glob("*.jsonl"))) == 1


def test_yawning_clip_without_annotation_writes_todo(tmp_path: Path) -> None:
    job = ds.VideoJob(Path("x.avi"), "yawning", "none", None, "angled", {"clip_type": "yawning"}, needs_annotation=True)
    manifest = {"duration_s": 20.0, "config": {"sample_fps": 15.0}, "calibration": {"mode": "none"}}
    path = ds.write_job_labels(job, tmp_path, manifest)
    assert path.name == "labels.todo.csv"
    assert not (tmp_path / "labels.csv").exists()
