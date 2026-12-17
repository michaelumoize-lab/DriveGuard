/**
 * DriveGuard Web Audio Alert Engine
 * =================================
 * Plays the same tones under the same rules as the Local Python AI monitor
 * (backend/app/alerts/audio_warning_engine.py and alert_dispatcher.py):
 *
 * 1. One tone each time the alert level rises: ATTENTION, WARNING or CRITICAL. Alerts about the
 *    camera rather than the driver use the low SYSTEM tone.
 * 2. CRITICAL loops as a siren only while the hazard is happening. An alert that is merely held
 *    while the driver recovers gets one reminder tone every 30 s instead.
 * 3. Recovery is silent: the alarm stopping is the cue.
 * 4. Mute silences everything except the CRITICAL siren (safety floor).
 * 5. The SYSTEM tone repeats every 4 s while the camera feed is gone. It never replaces the siren.
 */

import {
  ALERT_TONE_SAMPLE_RATE,
  AlertToneName,
  alertToneDurationMs,
  CRITICAL_SIREN_GAP_MS,
  renderAlertTone,
} from "./alert-tones";

export type { AlertToneName };

export type AudioEngineStatus =
  | "uninitialized"
  | "suspended"
  | "running"
  | "muted"
  | "unsupported"
  | "error";

export interface AudioEngineConfig {
  masterVolume?: number; // 0.0 to 1.0 (default 0.75)
  muted?: boolean;
}

/** Detail about the current alert, from the detection engine. */
export interface AlertSoundContext {
  /** The critical hazard is happening now, not only held from earlier. Default: true. */
  criticalLive?: boolean;
  isRecovering?: boolean;
  reasonCode?: string | null;
}

/** Interval between "monitoring lost" tones while the camera feed is gone. */
const MONITORING_LOST_REPEAT_MS = 4000;
/** Interval between reminder tones while a CRITICAL alert is held but the hazard has ended. */
const HELD_CRITICAL_REMINDER_MS = 30000;
/** The siren bypasses mute, so turning the volume down must not silence it either. */
const MIN_CRITICAL_VOLUME = 0.3;
const TONE_PREVIEW_GAP_MS = 600;

const SEVERITY: Record<string, number> = { NORMAL: 0, ATTENTION: 1, WARNING: 2, CRITICAL: 3 };
const SYSTEM_REASON_CODES = new Set(["FACE_LOST", "SENSOR_DEGRADED"]);

export class DriveGuardAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private criticalGain: GainNode | null = null;
  private readonly buffers: Map<AlertToneName, AudioBuffer> = new Map();

  // Configuration
  private _masterVolume: number = 0.75;
  private _isMuted: boolean = false;

  // Active alert
  private currentRiskState: string = "NORMAL";
  private isCriticalLoopActive: boolean = false;
  private lastCriticalToneMs: number = 0;
  private sirenSource: AudioBufferSourceNode | null = null;
  private toneSource: AudioBufferSourceNode | null = null;
  private monitoringLostTimerId: ReturnType<typeof setInterval> | null = null;
  private readonly previewTimerIds: Set<ReturnType<typeof setTimeout>> = new Set();

  private readonly handledEventIds: Set<string> = new Set();
  private lastStateTimestampMs: number | null = null;

  // Status & Telemetry
  private status: AudioEngineStatus = "uninitialized";
  private isUnlocked: boolean = false;

  constructor(config?: AudioEngineConfig) {
    this._masterVolume = Math.max(0.0, Math.min(1.0, config?.masterVolume ?? 0.75));
    this._isMuted = Boolean(config?.muted);
  }

  // ---------------------------------------------------------------------------
  // Lifecycle & Autoplay Unlock
  // ---------------------------------------------------------------------------

  /**
   * Initializes the AudioContext if not already created.
   * Safe to call multiple times. Handles browser support gracefully.
   */
  public initialize(): boolean {
    if (this.ctx && this.ctx.state !== "closed") {
      return true;
    }

    try {
      const AudioCtxClass =
        typeof window !== "undefined"
          ? window.AudioContext ||
            (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
          : null;

      if (!AudioCtxClass) {
        this.status = "unsupported";
        return false;
      }

      this.ctx = new AudioCtxClass();
      this.masterGain = this.ctx.createGain();
      this.criticalGain = this.ctx.createGain();
      this.updateGainValues();
      this.masterGain.connect(this.ctx.destination);
      this.criticalGain.connect(this.ctx.destination);
      this.buffers.clear();

      if (this.ctx.state === "running") {
        this.isUnlocked = true;
        this.status = this._isMuted ? "muted" : "running";
      } else {
        this.status = "suspended";
      }

      return true;
    } catch (err) {
      console.warn("[DriveGuardAudioEngine] Failed to initialize AudioContext:", err);
      this.status = "error";
      return false;
    }
  }

  /**
   * Attempt to unlock or resume a suspended AudioContext after a user gesture.
   */
  public async unlock(): Promise<boolean> {
    if (!this.initialize()) {
      return false;
    }

    if (!this.ctx) return false;

    if (this.ctx.state === "suspended") {
      try {
        await this.ctx.resume();
        this.isUnlocked = true;
        this.status = this._isMuted ? "muted" : "running";
        return true;
      } catch (err) {
        console.warn("[DriveGuardAudioEngine] AudioContext resume failed:", err);
        return false;
      }
    } else if (this.ctx.state === "running") {
      this.isUnlocked = true;
      this.status = this._isMuted ? "muted" : "running";
      return true;
    }

    return false;
  }

  /**
   * Suspend audio context to conserve power when idle.
   */
  public async suspend(): Promise<void> {
    this.setMonitoringLost(false);
    this.stopCurrentAlert();
    if (this.ctx && this.ctx.state === "running") {
      try {
        await this.ctx.suspend();
        this.status = "suspended";
      } catch (_) {}
    }
  }

  /**
   * Complete teardown of all audio resources, timers, and contexts.
   */
  public dispose(): void {
    this.setMonitoringLost(false);
    this.stopCurrentAlert();

    for (const gain of [this.masterGain, this.criticalGain]) {
      try {
        gain?.disconnect();
      } catch (_) {}
    }
    this.masterGain = null;
    this.criticalGain = null;
    this.buffers.clear();

    if (this.ctx && this.ctx.state !== "closed") {
      try {
        this.ctx.close();
      } catch (_) {}
      this.ctx = null;
    }

    this.handledEventIds.clear();
    this.lastStateTimestampMs = null;
    this.currentRiskState = "NORMAL";
    this.status = "uninitialized";
    this.isUnlocked = false;
  }

  // ---------------------------------------------------------------------------
  // Volume & Mute Controls
  // ---------------------------------------------------------------------------

  public setVolume(volume: number): void {
    this._masterVolume = Math.max(0.0, Math.min(1.0, volume));
    this.updateGainValues();
  }

  public getVolume(): number {
    return this._masterVolume;
  }

  /** Silences ATTENTION, WARNING and camera tones. The CRITICAL siren keeps sounding. */
  public setMuted(muted: boolean): void {
    this._isMuted = muted;
    if (this.status !== "unsupported" && this.status !== "error") {
      this.status = muted ? "muted" : this.ctx?.state === "running" ? "running" : "suspended";
    }
    if (muted) {
      this.stopTone();
      this.clearPreview();
    }
  }

  public isMuted(): boolean {
    return this._isMuted;
  }

  public getStatus(): AudioEngineStatus {
    if (this.status === "unsupported" || this.status === "error") return this.status;
    if (this._isMuted) return "muted";
    if (this.ctx?.state === "running") return "running";
    if (this.ctx?.state === "suspended") return "suspended";
    return this.status;
  }

  public isReady(): boolean {
    return Boolean(this.ctx && this.ctx.state === "running" && !this._isMuted);
  }

  private updateGainValues(): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    this.masterGain?.gain.setValueAtTime(this._masterVolume, now);
    this.criticalGain?.gain.setValueAtTime(
      Math.max(MIN_CRITICAL_VOLUME, this._masterVolume),
      now
    );
  }

  // ---------------------------------------------------------------------------
  // Alert Level Changes
  // ---------------------------------------------------------------------------

  /**
   * Follow the detection engine's alert level. Call it for every telemetry frame: repeating the
   * same level is free. States other than NORMAL / ATTENTION / WARNING / CRITICAL mean "cannot
   * judge": the siren stops, but the level is kept so its return is not announced again.
   *
   * Returns true when a sound started.
   */
  public setRiskState(
    newState: string,
    eventId?: string,
    timestampMs?: number,
    context: AlertSoundContext = {}
  ): boolean {
    // Reject frames older than the latest state we acted on
    if (typeof timestampMs === "number" && !isNaN(timestampMs)) {
      if (this.lastStateTimestampMs !== null && timestampMs < this.lastStateTimestampMs) {
        return false;
      }
      this.lastStateTimestampMs = timestampMs;
    }

    if (eventId) {
      if (this.handledEventIds.has(eventId)) {
        return false;
      }
      this.handledEventIds.add(eventId);
      if (this.handledEventIds.size > 200) {
        const [first] = this.handledEventIds;
        this.handledEventIds.delete(first);
      }
    }

    const { criticalLive = true, isRecovering = false, reasonCode } = context;
    if (newState === "CRITICAL" && criticalLive && !isRecovering) {
      this.currentRiskState = newState;
      return this.startSiren();
    }
    this.stopSiren();

    const severity = SEVERITY[newState];
    if (severity === undefined) return false;
    const previousSeverity = SEVERITY[this.currentRiskState];
    this.currentRiskState = newState;

    if (severity < previousSeverity) {
      this.stopTone();
      return false;
    }
    const tone = SYSTEM_REASON_CODES.has(reasonCode ?? "")
      ? "SYSTEM"
      : (newState as AlertToneName);
    if (severity > previousSeverity) {
      if (newState === "CRITICAL") this.lastCriticalToneMs = Date.now();
      return this.playAlert(tone);
    }
    if (
      newState === "CRITICAL" &&
      !isRecovering &&
      Date.now() - this.lastCriticalToneMs >= HELD_CRITICAL_REMINDER_MS
    ) {
      this.lastCriticalToneMs = Date.now();
      return this.playAlert(tone);
    }
    return false;
  }

  /** Play one tone once. False while muted, without audio, or while the siren sounds. */
  public playAlert(tone: AlertToneName): boolean {
    if (this._isMuted || this.isCriticalLoopActive) return false;
    if (!this.initialize() || !this.masterGain) return false;

    this.stopTone();
    const source = this.createSource(tone, this.masterGain);
    if (!source) return false;
    this.toneSource = source;
    source.onended = () => {
      source.disconnect();
      if (this.toneSource === source) this.toneSource = null;
    };
    source.start();
    return true;
  }

  /** Play every alert tone once, mildest first (volume check while parked). */
  public previewAll(): boolean {
    if (this.previewTimerIds.size > 0 || !this.playAlert("ATTENTION")) return false;
    let delayMs = alertToneDurationMs("ATTENTION") + TONE_PREVIEW_GAP_MS;
    for (const tone of ["WARNING", "CRITICAL", "SYSTEM"] as const) {
      const timerId = setTimeout(() => {
        this.previewTimerIds.delete(timerId);
        // A real alert since the preview started takes priority over the rest of it.
        if (this.currentRiskState === "NORMAL") this.playAlert(tone);
      }, delayMs);
      this.previewTimerIds.add(timerId);
      delayMs += alertToneDurationMs(tone) + TONE_PREVIEW_GAP_MS;
    }
    return true;
  }

  /** Stop every sound, including the siren. */
  public stopCurrentAlert(): void {
    this.stopSiren();
    this.stopTone();
    this.clearPreview();
  }

  /**
   * Completely silence all active/scheduled alerts and reset risk/session state
   * Must be called on session stop, pause,
   * engine switch, or component unmount.
   */
  public resetSilent(): void {
    this.setMonitoringLost(false);
    this.stopCurrentAlert();
    this.currentRiskState = "NORMAL";
    this.lastStateTimestampMs = null;
    this.handledEventIds.clear();
  }

  public get isMonitoringLost(): boolean {
    return this.monitoringLostTimerId !== null;
  }

  /**
   * Repeat a distinct warning tone while the camera feed is lost, so the driver knows nothing is
   * being watched. An active CRITICAL alarm keeps sounding instead: losing the camera is not
   * evidence that the driver recovered.
   */
  public setMonitoringLost(lost: boolean): void {
    if (lost === this.isMonitoringLost) return;
    if (this.monitoringLostTimerId !== null) {
      clearInterval(this.monitoringLostTimerId);
      this.monitoringLostTimerId = null;
      return;
    }
    const play = () => void this.playAlert("SYSTEM");
    this.monitoringLostTimerId = setInterval(play, MONITORING_LOST_REPEAT_MS);
    play();
  }

  // ---------------------------------------------------------------------------
  // Playback
  // ---------------------------------------------------------------------------

  /**
   * The siren loops inside the audio engine, so background-tab timer throttling cannot slow it.
   */
  private startSiren(): boolean {
    if (this.isCriticalLoopActive) return false;
    if (!this.initialize() || !this.criticalGain) return false;
    this.stopTone();
    this.clearPreview();
    const source = this.createSource("CRITICAL", this.criticalGain);
    if (!source) return false;
    source.loop = true;
    this.sirenSource = source;
    this.isCriticalLoopActive = true;
    this.lastCriticalToneMs = Date.now();
    source.start();
    return true;
  }

  private stopSiren(): void {
    this.isCriticalLoopActive = false;
    this.stopSource(this.sirenSource);
    this.sirenSource = null;
  }

  private stopTone(): void {
    this.stopSource(this.toneSource);
    this.toneSource = null;
  }

  private clearPreview(): void {
    for (const timerId of this.previewTimerIds) clearTimeout(timerId);
    this.previewTimerIds.clear();
  }

  private stopSource(source: AudioBufferSourceNode | null): void {
    if (!source) return;
    try {
      source.stop();
      source.disconnect();
    } catch (_) {}
  }

  private createSource(tone: AlertToneName, output: GainNode): AudioBufferSourceNode | null {
    if (!this.ctx) return null;
    let buffer = this.buffers.get(tone);
    if (!buffer) {
      const samples = renderAlertTone(tone, tone === "CRITICAL" ? CRITICAL_SIREN_GAP_MS : 0);
      buffer = this.ctx.createBuffer(1, samples.length, ALERT_TONE_SAMPLE_RATE);
      buffer.copyToChannel(samples, 0);
      this.buffers.set(tone, buffer);
    }
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(output);
    return source;
  }

  /**
   * Returns browser-reported audio output latency estimate in milliseconds (baseLatency + outputLatency),
   * or null if AudioContext is uninitialized, unsupported, or closed.
   * Note: This measures the Web Audio hardware buffer latency estimate, not acoustic audible alert latency.
   */
  public getOutputLatencyEstimateMs(): number | null {
    if (!this.ctx) return null;
    const base = typeof this.ctx.baseLatency === "number" ? this.ctx.baseLatency : 0;
    const ctxWithOutput = this.ctx as AudioContext & { outputLatency?: number };
    const output = typeof ctxWithOutput.outputLatency === "number" ? ctxWithOutput.outputLatency : 0;
    return Math.round((base + output) * 1000 * 10) / 10;
  }
}
