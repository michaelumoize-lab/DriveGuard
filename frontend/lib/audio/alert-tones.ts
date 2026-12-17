/**
 * DriveGuard alert tones for the browser.
 *
 * Same notes and envelope as `generate_tone_wav` in scripts/generate_audio_assets.py, which writes
 * the WAV files the Local Python AI monitor plays. Computing them here means an alarm never waits
 * on (or fails with) a file download. `__tests__/audio-engine.test.ts` compares every sample with
 * those WAV files: change a tone in both places.
 */

export type AlertToneName = "ATTENTION" | "WARNING" | "CRITICAL" | "SYSTEM";

export const ALERT_TONE_SAMPLE_RATE = 44100;

/** Silence between repeats of the critical siren (`siren_gap_sec` in AudioWarningEngine). */
export const CRITICAL_SIREN_GAP_MS = 150;

interface ToneSpec {
  frequenciesHz: number[];
  durationsMs: number[];
  silencesMs: number[];
  amplitude: number;
  decay: number;
}

export const ALERT_TONES: Record<AlertToneName, ToneSpec> = {
  // Soft rising two-note chime (E5 -> A5).
  ATTENTION: {
    frequenciesHz: [659.25, 880.0],
    durationsMs: [140, 300],
    silencesMs: [40, 0],
    amplitude: 0.4,
    decay: 3.0,
  },
  // Three firm beeps (A5).
  WARNING: {
    frequenciesHz: [880.0, 880.0, 880.0],
    durationsMs: [150, 150, 150],
    silencesMs: [90, 90, 0],
    amplitude: 0.6,
    decay: 1.0,
  },
  // Alternating high alarm (B5 / E6), looped as the siren.
  CRITICAL: {
    frequenciesHz: [987.77, 1318.51, 987.77, 1318.51],
    durationsMs: [120, 120, 120, 120],
    silencesMs: [25, 25, 25, 0],
    amplitude: 0.8,
    decay: 0.6,
  },
  // Two falling low tones (A4 -> E4): a camera problem, never mistaken for a fatigue alarm.
  SYSTEM: {
    frequenciesHz: [440.0, 329.63],
    durationsMs: [150, 220],
    silencesMs: [70, 0],
    amplitude: 0.45,
    decay: 2.5,
  },
};

export function alertToneDurationMs(name: AlertToneName): number {
  const { durationsMs, silencesMs } = ALERT_TONES[name];
  return [...durationsMs, ...silencesMs].reduce((sum, ms) => sum + ms, 0);
}

/** Mono samples in [-1, 1], followed by `tailSilenceMs` of silence. */
export function renderAlertTone(name: AlertToneName, tailSilenceMs = 0): Float32Array<ArrayBuffer> {
  const { frequenciesHz, durationsMs, silencesMs, amplitude, decay } = ALERT_TONES[name];
  const rate = ALERT_TONE_SAMPLE_RATE;
  const samples: number[] = [];

  frequenciesHz.forEach((freq, index) => {
    const durationSec = durationsMs[index] / 1000;
    const count = Math.trunc(durationSec * rate);
    const attack = Math.min(Math.trunc(0.01 * rate), Math.floor(count / 4));
    const release = Math.min(Math.trunc(0.008 * rate), Math.floor(count / 4));
    const pulse: number[] = [];
    let peak = 0;

    for (let i = 0; i < count; i++) {
      const t = (i * durationSec) / count;
      let value =
        Math.sin(2 * Math.PI * freq * t) + 0.25 * Math.sin(2 * Math.PI * freq * 2 * t);
      if (i < attack) value *= i / (attack - 1);
      value *= Math.exp((-decay * t) / durationSec);
      const fromEnd = count - 1 - i;
      if (fromEnd < release) value *= fromEnd / (release - 1);
      peak = Math.max(peak, Math.abs(value));
      pulse.push(value);
    }

    for (const value of pulse) samples.push((value / (peak || 1)) * amplitude);
    const silence = Math.trunc((silencesMs[index] / 1000) * rate);
    for (let i = 0; i < silence; i++) samples.push(0);
  });

  const tail = Math.trunc((tailSilenceMs / 1000) * rate);
  const out = new Float32Array(samples.length + tail);
  out.set(samples);
  return out;
}
