"""Tests for scripts/study_session.py (checks and filing of study recordings; synthetic telemetry)."""

import json
from types import SimpleNamespace

import pytest

from scripts import study_session as ss
from scripts.make_cue_track import DEFAULT_LABELS, load_segments

SEGMENTS = load_segments(DEFAULT_LABELS)
OFFSET_S = 20.0
META = {"driver_id": "P01", "status": "COMPLETED"}


def _zone_at(t: float) -> str:
    for seg in SEGMENTS:
        if seg.start_s <= t < seg.end_s:
            if seg.label == "SYNC_RIGHT_MIRROR" or (seg.label == "MIRROR_CHECK" and seg.note.startswith("right")):
                return "RIGHT_MIRROR"
            if seg.label == "MIRROR_CHECK":
                return "LEFT_MIRROR"
    return "CENTER"


def _rows(fps: float = 12.0, end_s: float = 860.0, **changes):
    return [
        {
            "timestamp_ms": 5000.0 + i * 1000.0 / fps,
            "face_detected": True,
            "pose_zone": _zone_at(i / fps - OFFSET_S),
            "ear_closure_threshold": 0.16,
            **changes,
        }
        for i in range(int(end_s * fps))
    ]


def _check(rows, meta=META, profile=None):
    return ss.check_recording(rows, meta, "P01", SEGMENTS, profile)


def test_good_recording_passes_with_sync_offset():
    rows = _rows()
    result = _check(rows)
    assert result.failures == [] and result.warnings == []
    assert ss.find_sync_offset(rows) == pytest.approx(OFFSET_S, abs=0.1)
    assert ss.count_mirror_glances(rows, SEGMENTS, OFFSET_S) == (6, 6)


@pytest.mark.parametrize(
    ("rows", "meta", "expected"),
    [
        (_rows(), {**META, "driver_id": "driver_default"}, "another person's"),
        (_rows(ear_closure_threshold=0.0), META, "not calibrated"),
        (_rows(pose_zone="CENTER"), META, "sync cue"),
        (_rows(end_s=600.0), META, "before the last action"),
        ([], META, "empty"),
    ],
)
def test_unusable_recordings_fail(rows, meta, expected):
    assert any(expected in f for f in _check(rows, meta).failures)


def test_late_right_mirror_hold_is_not_taken_as_the_sync_cue():
    rows = [r for r in _rows()]
    for r in rows[: int(30 * 12)]:
        r["pose_zone"] = "CENTER"
    for r in rows[int(100 * 12) : int(103 * 12)]:
        r["pose_zone"] = "RIGHT_MIRROR"
    assert any("too late" in f for f in _check(rows).failures)


def test_skipped_calibration_zone_fails():
    zones = {"CENTER": SimpleNamespace(sample_count=200), "DASHBOARD": SimpleNamespace(sample_count=0)}
    failures = _check(_rows(), profile=SimpleNamespace(zone_baselines=zones)).failures
    assert len(failures) == 1 and "DASHBOARD" in failures[0]


def test_slow_recording_and_freeze_only_warn():
    rows = [r for r in _rows(fps=7.0) if not 200_000 < r["timestamp_ms"] < 203_000]
    result = _check(rows)
    assert result.failures == []
    assert any("Slow" in w for w in result.warnings) and any("froze" in w for w in result.warnings)


def _write_recording(root, rows):
    folder = root / "session_x"
    folder.mkdir(parents=True)
    (folder / "session_metadata.json").write_text(json.dumps(META), encoding="utf-8")
    (folder / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return folder


def test_filing_moves_once_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(ss.profile_store, "get_profile", lambda _id: None)
    study = tmp_path / "study"
    first = _write_recording(tmp_path / "a", _rows())
    assert ss.main(["p01", "a", "--recording", str(first), "--study", str(study)]) == 0
    target = study / "P01" / "session_A"
    assert not first.exists()
    assert (target / "labels.csv").read_bytes() == DEFAULT_LABELS.read_bytes()

    second = _write_recording(tmp_path / "b", _rows())
    with pytest.raises(SystemExit, match="already exists"):
        ss.main(["P01", "A", "--recording", str(second), "--study", str(study)])
    assert second.exists()


def test_failed_recording_stays_in_place(tmp_path, monkeypatch):
    monkeypatch.setattr(ss.profile_store, "get_profile", lambda _id: None)
    source = _write_recording(tmp_path / "a", _rows(end_s=600.0))
    assert ss.main(["P01", "A", "--recording", str(source), "--study", str(tmp_path / "study")]) == 1
    assert source.exists() and not (tmp_path / "study").exists()
