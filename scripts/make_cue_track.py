"""
Generate the spoken cue track for an evaluation session (docs/evaluation/SESSION_SCRIPT.md).

The track replaces a human cue reader: play it on a phone or speaker while the participant sits in
front of the camera. It is built from ``docs/evaluation/labels_template.csv``, so the audio always
matches the labels the analysis uses.

How a cue works
---------------
- Each action is announced in speech that ends just before the action's labelled start time.
- A high tone marks the exact START of the action; a low tone marks its exact END (open the eyes,
  look back at the road, stop talking). The participant never has to count seconds, so eye-closure
  lengths and glance durations match the labels.
- Normal-driving segments are silent.
- A spoken lead-in comes first (press ``r`` to start recording during it). The analysis lines the
  labels up with the recording from the first right-mirror hold (the sync cue), so the moment
  recording starts does not need to match the track.

Speech is synthesised offline with the Windows speech engine (System.Speech, no network, no extra
packages). Output: a mono 16-bit WAV plus a CSV of every cue time, under the git-ignored ``data/``.

Usage
-----
    .\\.venv311\\Scripts\\python.exe scripts/make_cue_track.py
    .\\.venv311\\Scripts\\python.exe scripts/make_cue_track.py --voice "Microsoft David Desktop" --out data/evaluation/cue_track.wav
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = REPO_ROOT / "docs" / "evaluation" / "labels_template.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "evaluation" / "cue_track.wav"

SAMPLE_RATE = 22050
START_TONE_HZ = 880.0
END_TONE_HZ = 523.25
TONE_S = 0.15
# Speech must finish this long before the start tone.
SPEECH_GAP_S = 0.35
# ...and must not begin until this long after the previous action's end tone.
AFTER_END_TONE_S = 0.4

SILENT_LABELS = {"NORMAL_DRIVING"}

INTRO_TEXT = (
    "DriveGuard evaluation session. Stationary use only. Never do this while driving. "
    "Make sure calibration is finished. Now press R to start recording, then look at the road. "
    "Each action is announced first. Start it at the high tone, and stop at the low tone. "
    "Between actions, look at the road and blink naturally."
)
OUTRO_TEXT = "Session complete. Press R to stop recording. Thank you."
LEAD_IN_AFTER_INTRO_S = 6.0
OUTRO_DELAY_S = 1.0


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    label: str
    note: str


@dataclass(frozen=True)
class Cue:
    """One sound placed on the session timeline (seconds relative to the sync cue start)."""

    kind: str  # "speech" | "start_tone" | "end_tone"
    time_s: float
    text: str = ""
    label: str = ""


def load_segments(path: Path) -> List[Segment]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    segments = [
        Segment(float(r["start_s"]), float(r["end_s"]), r["label"].strip(), (r.get("note") or "").strip())
        for r in rows
    ]
    segments.sort(key=lambda s: s.start_s)
    if not segments or segments[0].label != "SYNC_RIGHT_MIRROR":
        raise ValueError(f"{path}: the first label must be SYNC_RIGHT_MIRROR")
    return segments


def _seconds_phrase(seconds: float) -> str:
    if abs(seconds - round(seconds)) < 1e-6:
        n = int(round(seconds))
        return "one second" if n == 1 else f"{n} seconds"
    if abs(seconds - 0.5) < 1e-6:
        return "half a second"
    return f"{seconds:g} seconds"


def prompt_for(segment: Segment) -> str:
    """The spoken announcement for an action segment."""
    duration = segment.end_s - segment.start_s
    note = segment.note.lower()
    label = segment.label
    if label == "SYNC_RIGHT_MIRROR":
        return "First, the sync cue. Look at the right mirror at the tone, and hold until the low tone."
    if label == "MIRROR_CHECK":
        side = "left" if "left" in note else "right" if "right" in note else ""
        return f"{side.capitalize()} mirror glance.".strip() if side else "Mirror glance."
    if label == "DASHBOARD_GLANCE":
        return "Speedometer glance."
    if label == "TALKING":
        return f"Talking. Talk continuously for {_seconds_phrase(duration)}. Start at the tone."
    if label == "EYE_CLOSURE":
        return f"Eye closure, {_seconds_phrase(duration)}. Close both eyes at the tone, open at the low tone."
    if label == "HEAD_NOD":
        return "Head nod. Nod slowly down with your eyes closed at the tone. Come back up at the low tone."
    if label == "LOOK_AWAY":
        return "Look away. Look down at your phone at the tone. Back to the road at the low tone."
    if label == "YAWN":
        return "Yawn. Yawn at the tone."
    if label == "EXCLUDE":
        return ""
    return segment.note or label.replace("_", " ").lower()


def build_cues(
    segments: Sequence[Segment],
    speech_duration: Callable[[str], float],
) -> List[Cue]:
    """
    Place every sound on the timeline. Speech for an action ends SPEECH_GAP_S before its start
    tone; raises ValueError if it would overlap the previous action's end tone.
    """
    cues: List[Cue] = []
    previous_end: Optional[float] = None
    for seg in segments:
        if seg.label in SILENT_LABELS:
            continue
        text = prompt_for(seg)
        if text:
            dur = speech_duration(text)
            speech_start = seg.start_s - SPEECH_GAP_S - dur
            if previous_end is not None and speech_start < previous_end + TONE_S + AFTER_END_TONE_S:
                raise ValueError(
                    f"announcement for {seg.label} at {seg.start_s} s needs {dur:.1f} s of speech but the "
                    f"previous action only ends at {previous_end} s; shorten the prompt or widen the gap"
                )
            cues.append(Cue("speech", speech_start, text, seg.label))
        cues.append(Cue("start_tone", seg.start_s, label=seg.label))
        cues.append(Cue("end_tone", seg.end_s, label=seg.label))
        previous_end = seg.end_s
    return cues


# --------------------------------------------------------------------------- audio rendering


def tone(freq_hz: float, seconds: float = TONE_S, sample_rate: int = SAMPLE_RATE, volume: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    wave_ = np.sin(2 * np.pi * freq_hz * t)
    ramp = max(1, int(0.01 * sample_rate))
    envelope = np.ones_like(wave_)
    envelope[:ramp] = np.linspace(0, 1, ramp)
    envelope[-ramp:] = np.linspace(1, 0, ramp)
    return (wave_ * envelope * volume).astype(np.float32)


def read_wav_mono(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != sample_rate or wf.getsampwidth() != 2:
            raise ValueError(f"{path}: expected {sample_rate} Hz 16-bit audio")
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if wf.getnchannels() > 1:
            data = data.reshape(-1, wf.getnchannels()).mean(axis=1)
    return trim_silence(data)


def trim_silence(audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    return audio[loud[0] : loud[-1] + 1]


def synthesize_windows(texts: Sequence[str], workdir: Path, voice: Optional[str], rate: int) -> Dict[str, Path]:
    """Synthesise each distinct text to a WAV with Windows System.Speech (offline)."""
    unique = list(dict.fromkeys(t for t in texts if t))
    jobs = [{"text": t, "path": str(workdir / f"phrase_{i:03d}.wav")} for i, t in enumerate(unique)]
    jobs_file = workdir / "jobs.json"
    jobs_file.write_text(json.dumps(jobs), encoding="utf-8")
    voice_line = f"$s.SelectVoice('{voice.replace(chr(39), chr(39) * 2)}');" if voice else ""
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"{voice_line}"
        f"$s.Rate = {int(rate)};"
        f"$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo({SAMPLE_RATE}, "
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono);"
        f"$jobs = Get-Content -Raw -Encoding UTF8 '{jobs_file}' | ConvertFrom-Json;"
        "foreach ($j in $jobs) { $s.SetOutputToWaveFile($j.path, $fmt); $s.Speak($j.text) };"
        "$s.SetOutputToNull(); $s.Dispose()"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise SystemExit("Windows PowerShell was not found; this script needs the Windows speech engine.") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Speech synthesis failed:\n{exc.stderr.strip()}") from exc
    return {j["text"]: Path(j["path"]) for j in jobs}


def render(
    cues: Sequence[Cue],
    phrases: Dict[str, np.ndarray],
    lead_in_s: float,
    intro: np.ndarray,
    outro: np.ndarray,
    session_end_s: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    start_tone = tone(START_TONE_HZ)
    end_tone = tone(END_TONE_HZ)
    total_s = lead_in_s + session_end_s + OUTRO_DELAY_S + len(outro) / sample_rate + 1.0
    track = np.zeros(int(total_s * sample_rate) + 1, dtype=np.float32)

    def place(audio: np.ndarray, at_s: float) -> None:
        i = int(round(at_s * sample_rate))
        track[i : i + len(audio)] += audio[: max(0, len(track) - i)]

    place(intro, 0.5)
    for cue in cues:
        at = lead_in_s + cue.time_s
        if cue.kind == "speech":
            place(phrases[cue.text], at)
        elif cue.kind == "start_tone":
            place(start_tone, at)
        else:
            place(end_tone, at)
    place(outro, lead_in_s + session_end_s + OUTRO_DELAY_S)
    return np.clip(track, -1.0, 1.0)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes((audio * 32767).astype(np.int16).tobytes())


def write_timeline(path: Path, cues: Sequence[Cue], lead_in_s: float) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["track_time_s", "session_time_s", "kind", "label", "text"])
        for c in cues:
            w.writerow([f"{lead_in_s + c.time_s:.3f}", f"{c.time_s:.3f}", c.kind, c.label, c.text])


def _mmss(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="label template to follow")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output WAV (keep it under data/)")
    ap.add_argument("--voice", default=None, help='Windows voice name, e.g. "Microsoft Zira Desktop"')
    ap.add_argument("--rate", type=int, default=0, help="speech rate, -10 (slow) to 10 (fast); default 0")
    args = ap.parse_args(argv)

    segments = load_segments(args.labels)
    session_end_s = max(s.end_s for s in segments)

    with tempfile.TemporaryDirectory(prefix="dg_cues_") as tmp:
        workdir = Path(tmp)
        prompts = [prompt_for(s) for s in segments if s.label not in SILENT_LABELS]
        paths = synthesize_windows([INTRO_TEXT, OUTRO_TEXT, *prompts], workdir, args.voice, args.rate)
        audio = {text: read_wav_mono(p) for text, p in paths.items()}

    cues = build_cues(segments, lambda text: len(audio[text]) / SAMPLE_RATE)
    intro = audio[INTRO_TEXT]
    first_speech = min(c.time_s for c in cues)  # negative: the sync prompt precedes t = 0
    lead_in_s = 0.5 + len(intro) / SAMPLE_RATE + LEAD_IN_AFTER_INTRO_S - first_speech

    track = render(cues, audio, lead_in_s, intro, audio[OUTRO_TEXT], session_end_s)
    write_wav(args.out, track)
    timeline_path = args.out.with_name(args.out.stem + "_timeline.csv")
    write_timeline(timeline_path, cues, lead_in_s)

    print(f"Cue track: {args.out} ({len(track) / SAMPLE_RATE / 60:.1f} min, {args.out.stat().st_size / 1e6:.1f} MB)")
    print(f"Timeline:  {timeline_path}")
    print(f"Sync cue (session time 0) starts at {_mmss(lead_in_s)} into the track.")
    print(f"{sum(c.kind == 'start_tone' for c in cues)} actions; session ends at {_mmss(lead_in_s + session_end_s)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
