"""
DriveGuard — Offline Audio Asset Generator (Phase 8).

Generates pre-rendered offline WAV audio assets for:
1. Warning tones using numpy synthesis. One tone family; urgency rises through rhythm and pitch:
   attention (soft rising chime), warning (three firm beeps), critical (alternating high alarm,
   looped as the siren) and system (two falling low tones: the camera cannot see the driver).
2. Short voice phrases (Microsoft Zira, Windows System.Speech): one per alert reason so the driver
   hears what is wrong, plus one fallback per alert level and a recovery phrase. Delivery is
   adaptive: calm for attention, firmer and faster for warning, fastest for critical.

All clips are peak-normalised to the same level. Run:
    .venv311\Scripts\python.exe scripts/generate_audio_assets.py

Zero cloud or internet dependencies. Pre-rendered assets are stored in:
`backend/app/alerts/assets/`
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import struct
import subprocess
import wave

import numpy as np

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger("driveguard.audio_gen")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "backend" / "app" / "alerts" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Tone Synthesis (Pure NumPy + Wave)
# -----------------------------------------------------------------------------

def generate_tone_wav(
    filepath: Path,
    frequencies: list[float],
    durations_ms: list[float],
    silence_ms: list[float],
    sample_rate: int = 44100,
    amplitude: float = 0.5,
    decay: float = 3.0,
) -> None:
    """
    Synthesize harmonic audio tone pulses with smooth attack and decay envelopes.
    """
    samples: list[float] = []

    for freq, dur, sil in zip(frequencies, durations_ms, silence_ms):
        n_samples = int((dur / 1000.0) * sample_rate)
        t = np.linspace(0, dur / 1000.0, n_samples, endpoint=False)
        
        # Fundamental sine wave + subtle 2nd harmonic
        wave_data = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * (freq * 2) * t)
        
        # Smooth attack (10ms) and exponential decay envelope
        attack_len = min(int(0.010 * sample_rate), n_samples // 4)
        if attack_len > 0:
            attack_env = np.linspace(0.0, 1.0, attack_len)
            wave_data[:attack_len] *= attack_env
            
        decay_env = np.exp(-decay * t / (dur / 1000.0))
        wave_data *= decay_env
        # Short release so a firm (low-decay) pulse still ends without a click.
        release_len = min(int(0.008 * sample_rate), n_samples // 4)
        if release_len > 0:
            wave_data[-release_len:] *= np.linspace(1.0, 0.0, release_len)
        
        # Normalize and scale
        max_val = np.max(np.abs(wave_data)) or 1.0
        wave_data = (wave_data / max_val) * amplitude
        samples.extend(wave_data)

        # Silence gap
        if sil > 0:
            n_silence = int((sil / 1000.0) * sample_rate)
            samples.extend(np.zeros(n_silence, dtype=np.float32))

    audio_array = np.array(samples, dtype=np.float32)
    int16_data = np.int16(audio_array * 32767.0)

    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())

    logger.info("Generated tone: %s (%.2fs)", filepath.name, len(audio_array) / sample_rate)


def generate_tones() -> None:
    """Generate all warning tones (one family: A-major notes; urgency from rhythm and pitch)."""
    # 1. Attention: soft rising two-note chime (E5 -> A5), played once. Gentle, decaying.
    generate_tone_wav(
        filepath=ASSETS_DIR / "attention_tone.wav",
        frequencies=[659.25, 880.0],
        durations_ms=[140.0, 300.0],
        silence_ms=[40.0, 0.0],
        amplitude=0.40,
        decay=3.0,
    )

    # 2. Warning: three firm beeps (A5), flatter envelope so they read as beeps, not chimes.
    generate_tone_wav(
        filepath=ASSETS_DIR / "warning_tone.wav",
        frequencies=[880.0, 880.0, 880.0],
        durations_ms=[150.0, 150.0, 150.0],
        silence_ms=[90.0, 90.0, 0.0],
        amplitude=0.60,
        decay=1.0,
    )

    # 3. Critical: alternating high alarm (B5 / E6) x2. Looped by the engine as the siren.
    generate_tone_wav(
        filepath=ASSETS_DIR / "critical_tone.wav",
        frequencies=[987.77, 1318.51, 987.77, 1318.51],
        durations_ms=[120.0, 120.0, 120.0, 120.0],
        silence_ms=[25.0, 25.0, 25.0, 0.0],
        amplitude=0.80,
        decay=0.6,
    )

    # 4. System: two falling low tones (A4 -> E4). Informational, never sounds like a drowsiness alarm.
    generate_tone_wav(
        filepath=ASSETS_DIR / "system_tone.wav",
        frequencies=[440.0, 329.63],
        durations_ms=[150.0, 220.0],
        silence_ms=[70.0, 0.0],
        amplitude=0.45,
        decay=2.5,
    )


# -----------------------------------------------------------------------------
# Voice Synthesis (Offline SAPI on Windows)
# -----------------------------------------------------------------------------

# Adaptive delivery: System.Speech rate (-10..10) per alert level.
VOICE_RATE = {"attention": 0, "warning": 1, "critical": 2, "system": 0, "recovery": 0}

# (filename, level, text). Kept short (about 1-2.5 s) so the voice never drowns the alarm.
# Reason-specific files are named after the engine's ReasonCode: voice_<reason_code>.wav.
VOICE_ANNOUNCEMENTS = [
    # Fallbacks per level (used when a reason has no clip of its own) and recovery.
    ("attention_voice.wav", "attention", "Stay alert."),
    ("warning_voice.wav", "warning", "Warning. Signs of drowsiness. Take a break."),
    ("critical_voice.wav", "critical", "Wake up! Pull over safely."),
    ("recovery_voice.wav", "recovery", "Alert cleared."),
    # Critical reasons.
    ("voice_sustained_eye_closure.wav", "critical", "Wake up! Your eyes are closed. Pull over safely."),
    ("voice_nodding_microsleep.wav", "critical", "Wake up! Possible microsleep. Pull over safely."),
    ("voice_severe_perclos_crisis.wav", "critical", "Danger. Severe fatigue. Stop as soon as it is safe."),
    # Warning reasons.
    ("voice_perclos_elevated.wav", "warning", "Warning. Your eyes are closing often. Take a break soon."),
    ("voice_prolonged_blink.wav", "warning", "Warning. Slow blinks detected."),
    ("voice_frequent_yawning.wav", "warning", "Warning. Frequent yawning. Plan a break."),
    ("voice_persistent_distraction.wav", "warning", "Eyes on the road."),
    ("voice_suspected_head_slump.wav", "warning", "Head dropping. Keep your head up."),
    # Attention reasons.
    ("voice_extended_closure.wav", "attention", "Long blink. Stay alert."),
    ("voice_authentic_yawn.wav", "attention", "Yawn detected. Stay focused."),
    ("voice_mild_perclos.wav", "attention", "Early signs of fatigue. Stay alert."),
    # System reasons (played after the low system tone).
    ("voice_face_lost.wav", "system", "Camera can't see you."),
    ("voice_sensor_degraded.wav", "system", "Camera view is poor. Monitoring is limited."),
]

# Common peak level for every clip so voice and tones play at a consistent loudness.
TARGET_PEAK = 0.85


# SAPI pads each phrase with silence and pauses ~0.7 s at every full stop. Trim the edges and
# shorten long internal pauses so phrases stay brief.
SILENCE_LEVEL = 600  # 16-bit amplitude treated as silence
EDGE_PAD_MS = 30.0
MAX_PAUSE_MS = 180.0


def tighten_silence(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim leading/trailing silence and cap internal pauses at MAX_PAUSE_MS."""
    block = max(1, int(sample_rate * 0.01))
    usable = len(data) // block * block
    if usable == 0:
        return data
    loud = np.abs(data[:usable]).reshape(-1, block).max(axis=1) > SILENCE_LEVEL
    if not loud.any():
        return data
    first, last = int(np.argmax(loud)), len(loud) - int(np.argmax(loud[::-1]))
    pad = int(EDGE_PAD_MS / 10.0)
    max_pause = int(MAX_PAUSE_MS / 10.0)
    keep: list[np.ndarray] = [data[max(0, first - pad) * block:first * block]]
    quiet_run = 0
    for index in range(first, last):
        quiet_run = 0 if loud[index] else quiet_run + 1
        if quiet_run <= max_pause:
            keep.append(data[index * block:(index + 1) * block])
    keep.append(data[last * block:min(usable, (last + pad) * block)])
    return np.concatenate(keep)


def normalize_wav(path: Path, peak: float = TARGET_PEAK, tighten: bool = False) -> None:
    """Rescale a 16-bit mono WAV in place so its peak sits at ``peak`` of full scale."""
    with wave.open(str(path), "rb") as rf:
        params = rf.getparams()
        data = np.frombuffer(rf.readframes(rf.getnframes()), dtype=np.int16).astype(np.float32)
    if tighten:
        data = tighten_silence(data, params.framerate)
    max_val = float(np.max(np.abs(data))) if data.size else 0.0
    if max_val <= 0.0:
        return
    scaled = np.clip(data * (peak * 32767.0 / max_val), -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setparams(params)
        wf.writeframes(scaled.tobytes())


def generate_voices() -> None:
    """Generate the voice phrases via Windows System.Speech (Microsoft Zira, offline)."""
    for filename, level, text in VOICE_ANNOUNCEMENTS:
        out_path = ASSETS_DIR / filename
        safe_text = text.replace("'", "''")  # PowerShell single-quoted string escaping
        ps_cmd = (
            f"Add-Type -AssemblyName System.Speech; "
            f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"try {{ $s.SelectVoice('Microsoft Zira Desktop') }} catch {{ }}; "
            f"$s.Rate = {VOICE_RATE[level]}; "
            f"$s.Volume = 100; "
            f"$s.SetOutputToWaveFile('{out_path.as_posix()}'); "
            f"$s.Speak('{safe_text}'); "
            f"$s.Dispose()"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                check=True,
            )
            if out_path.is_file() and out_path.stat().st_size > 100:
                normalize_wav(out_path, tighten=True)
                logger.info("Generated voice: %s (%d bytes)", filename, out_path.stat().st_size)
            else:
                logger.error("Failed to generate voice %s: empty file", filename)
        except Exception as e:
            logger.error("Error generating voice %s via SAPI: %s", filename, e)


def main() -> None:
    logger.info("Generating Phase 8 offline audio assets in: %s", ASSETS_DIR)
    generate_tones()
    generate_voices()
    logger.info("Audio asset generation complete.")


if __name__ == "__main__":
    main()
