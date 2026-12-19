"""Tests for scripts/make_cue_track.py (cue placement only; no speech synthesis)."""

from pathlib import Path

import numpy as np
import pytest

from scripts import make_cue_track as mct

LABELS = Path(__file__).resolve().parents[2] / "docs" / "evaluation" / "labels_template.csv"


def _fixed_speech(seconds: float):
    return lambda text: seconds


def test_tones_sit_exactly_on_label_boundaries():
    segments = mct.load_segments(LABELS)
    cues = mct.build_cues(segments, _fixed_speech(3.0))
    actions = [s for s in segments if s.label not in mct.SILENT_LABELS]
    starts = [c for c in cues if c.kind == "start_tone"]
    ends = [c for c in cues if c.kind == "end_tone"]
    assert [c.time_s for c in starts] == [s.start_s for s in actions]
    assert [c.time_s for c in ends] == [s.end_s for s in actions]
    assert starts[0].label == "SYNC_RIGHT_MIRROR" and starts[0].time_s == 0.0


def test_speech_ends_before_start_tone_and_after_previous_end_tone():
    segments = mct.load_segments(LABELS)
    cues = mct.build_cues(segments, _fixed_speech(3.0))
    previous_end = None
    for i, cue in enumerate(cues):
        if cue.kind != "speech":
            continue
        start_tone = cues[i + 1]
        assert start_tone.kind == "start_tone"
        assert cue.time_s + 3.0 <= start_tone.time_s - mct.SPEECH_GAP_S + 1e-9
        if previous_end is not None:
            assert cue.time_s >= previous_end
        previous_end = cues[i + 2].time_s


def test_too_long_speech_is_rejected():
    segments = mct.load_segments(LABELS)
    with pytest.raises(ValueError, match="previous action"):
        mct.build_cues(segments, _fixed_speech(9.0))


def test_prompts_describe_each_action():
    seg = mct.Segment(10.0, 11.5, "EYE_CLOSURE", "")
    assert "1.5 seconds" in mct.prompt_for(seg)
    assert "one second" in mct.prompt_for(mct.Segment(0, 1.0, "EYE_CLOSURE", ""))
    assert "half a second" in mct.prompt_for(mct.Segment(0, 0.5, "EYE_CLOSURE", ""))
    assert mct.prompt_for(mct.Segment(0, 1.5, "MIRROR_CHECK", "left mirror glance (round 1)")) == "Left mirror glance."
    assert mct.prompt_for(mct.Segment(0, 1.5, "MIRROR_CHECK", "right mirror glance")) == "Right mirror glance."


def test_render_places_tones_at_lead_in_offset():
    cues = [mct.Cue("start_tone", 0.0, label="SYNC_RIGHT_MIRROR"), mct.Cue("end_tone", 3.0, label="SYNC_RIGHT_MIRROR")]
    track = mct.render(
        cues, {}, lead_in_s=2.0, intro=np.zeros(1, np.float32), outro=np.zeros(1, np.float32), session_end_s=3.0
    )
    sr = mct.SAMPLE_RATE
    loud = np.flatnonzero(np.abs(track) > 0.05)
    assert abs(loud[0] / sr - 2.0) < 0.01
    assert any(abs(i / sr - 5.0) < 0.01 for i in loud)
