/**
 * Alert sound tests: the browser must sound like the Local Python AI monitor.
 *
 * 1. Tones match the WAV files Python plays, sample for sample.
 * 2. Playback rules match backend/app/alerts/alert_dispatcher.py.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { ALERT_TONES, type AlertToneName, renderAlertTone } from "../lib/audio/alert-tones";
import { DriveGuardAudioEngine } from "../lib/audio/audio-engine";
import { resolveAlertSoundInput } from "../lib/audio/telemetry-alert";
import { normalizeLocalTelemetryPayload } from "../lib/monitor/engine-adapter";

class MockSource {
  buffer: { length: number } | null = null;
  loop = false;
  playing = false;
  output: MockGain | null = null;
  onended: (() => void) | null = null;
  connect(output: MockGain) {
    this.output = output;
  }
  disconnect() {}
  start() {
    this.playing = true;
  }
  stop() {
    this.playing = false;
  }
}

class MockGain {
  value = 1;
  gain = { setValueAtTime: (value: number) => void (this.value = value) };
  connect() {}
  disconnect() {}
}

class MockAudioContext {
  state = "suspended";
  currentTime = 0;
  destination = {};
  sources: MockSource[] = [];
  createGain() {
    return new MockGain();
  }
  createBuffer(_channels: number, length: number) {
    return { length, copyToChannel() {} };
  }
  createBufferSource() {
    const source = new MockSource();
    this.sources.push(source);
    return source;
  }
  async resume() {
    this.state = "running";
  }
  async suspend() {
    this.state = "suspended";
  }
  async close() {
    this.state = "closed";
  }
}

let ctx = new MockAudioContext();
(globalThis as unknown as { window: object }).window = {
  AudioContext: function () {
    ctx = new MockAudioContext();
    return ctx;
  },
};

const toneByLength = new Map<number, AlertToneName>(
  (Object.keys(ALERT_TONES) as AlertToneName[]).map((name) => [
    renderAlertTone(name, name === "CRITICAL" ? 150 : 0).length,
    name,
  ])
);
/** Every sound started so far, oldest first. */
const heard = () =>
  ctx.sources.map((s) => `${toneByLength.get(s.buffer!.length)}${s.loop ? " siren" : ""}`);
const playing = () => ctx.sources.filter((s) => s.playing);

async function makeEngine(config = {}) {
  const engine = new DriveGuardAudioEngine(config);
  await engine.unlock();
  return engine;
}

const tests: { name: string; fn: () => void | Promise<void> }[] = [];
const test = (name: string, fn: () => void | Promise<void>) => tests.push({ name, fn });

test("Tones match the WAV files of the Python monitor", () => {
  const assets = path.resolve(__dirname, "../../backend/app/alerts/assets");
  for (const name of Object.keys(ALERT_TONES) as AlertToneName[]) {
    const wav = fs.readFileSync(path.join(assets, `${name.toLowerCase()}_tone.wav`));
    assert.equal(wav.readUInt32LE(24), 44100);
    assert.equal(wav.toString("ascii", 36, 40), "data");
    const samples = renderAlertTone(name);
    assert.equal(samples.length, wav.readUInt32LE(40) / 2, `${name} length`);
    let maxDiff = 0;
    for (let i = 0; i < samples.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(samples[i] * 32767 - wav.readInt16LE(44 + i * 2)));
    }
    assert.ok(maxDiff < 1.01, `${name} differs by ${maxDiff} of 32767`);
  }
});

test("Lifecycle: uninitialized, suspended, running after a gesture, closed on dispose", async () => {
  const engine = new DriveGuardAudioEngine();
  assert.equal(engine.getStatus(), "uninitialized");
  engine.initialize();
  assert.equal(engine.getStatus(), "suspended");
  assert.equal(engine.isReady(), false);
  await engine.unlock();
  assert.equal(engine.getStatus(), "running");
  assert.equal(engine.isReady(), true);
  engine.dispose();
  assert.equal(engine.getStatus(), "uninitialized");
  assert.equal(ctx.state, "closed");
});

test("Each level has its own tone, played once per rise", async () => {
  const engine = await makeEngine();
  for (const state of ["ATTENTION", "ATTENTION", "WARNING", "WARNING", "CRITICAL", "CRITICAL"]) {
    engine.setRiskState(state);
  }
  assert.deepEqual(heard(), ["ATTENTION", "WARNING", "CRITICAL siren"]);
  assert.equal(playing().length, 1, "each alert replaces the one before it");
  engine.dispose();
});

test("Recovery is silent and the next rise sounds again", async () => {
  const engine = await makeEngine();
  engine.setRiskState("CRITICAL");
  engine.setRiskState("NORMAL");
  assert.equal(playing().length, 0);
  assert.deepEqual(heard(), ["CRITICAL siren"]);
  engine.setRiskState("WARNING");
  engine.setRiskState("ATTENTION");
  assert.deepEqual(heard(), ["CRITICAL siren", "WARNING"]);
  engine.dispose();
});

test("Siren follows the live hazard; a held CRITICAL gets a reminder every 30 s", async () => {
  const engine = await makeEngine();
  const realNow = Date.now;
  let now = 1_000_000;
  Date.now = () => now;
  try {
    const held = { criticalLive: false };
    engine.setRiskState("CRITICAL", undefined, 1, { criticalLive: true });
    engine.setRiskState("CRITICAL", undefined, 2, held);
    assert.equal(playing().length, 0, "eyes open again: siren stops");
    now += 29_000;
    engine.setRiskState("CRITICAL", undefined, 3, held);
    assert.equal(ctx.sources.length, 1);
    now += 1_000;
    engine.setRiskState("CRITICAL", undefined, 4, held);
    assert.deepEqual(heard(), ["CRITICAL siren", "CRITICAL"]);
    now += 60_000;
    engine.setRiskState("CRITICAL", undefined, 5, { ...held, isRecovering: true });
    assert.equal(ctx.sources.length, 2, "no reminder while recovering");
    engine.setRiskState("CRITICAL", undefined, 6, { criticalLive: true });
    assert.equal(heard()[2], "CRITICAL siren", "hazard is back");
  } finally {
    Date.now = realNow;
    engine.dispose();
  }
});

test("Mute silences everything except the siren", async () => {
  const engine = await makeEngine();
  engine.setRiskState("WARNING");
  engine.setMuted(true);
  assert.equal(engine.getStatus(), "muted");
  assert.equal(playing().length, 0);
  assert.equal(engine.playAlert("WARNING"), false);
  engine.setRiskState("CRITICAL");
  assert.equal(playing()[0]?.loop, true);
  engine.setMuted(false);
  engine.setMuted(true);
  assert.equal(playing().length, 1, "muting does not stop a live siren");
  engine.setVolume(0);
  assert.ok(playing()[0].output!.value >= 0.3, "nor does turning the volume down");
  engine.dispose();
});

test("Volume is clamped to 0..1", async () => {
  const engine = await makeEngine({ masterVolume: 0.5 });
  assert.equal(engine.getVolume(), 0.5);
  engine.setVolume(1.5);
  assert.equal(engine.getVolume(), 1);
  engine.setVolume(-1);
  assert.equal(engine.getVolume(), 0);
  engine.dispose();
});

test("Camera reasons use the low system tone", async () => {
  const engine = await makeEngine();
  engine.setRiskState("ATTENTION", undefined, 1, { reasonCode: "FACE_LOST" });
  engine.setRiskState("WARNING", undefined, 2, { reasonCode: "SENSOR_DEGRADED" });
  assert.deepEqual(heard(), ["SYSTEM", "SYSTEM"]);
  engine.dispose();
});

test("An unusable frame stops the siren but does not re-announce the held level", async () => {
  const engine = await makeEngine();
  engine.setRiskState("WARNING");
  engine.setRiskState("MONITORING_UNAVAILABLE");
  engine.setRiskState("WARNING");
  assert.deepEqual(heard(), ["WARNING"]);
  engine.dispose();
});

test("Stale frames and repeated events are ignored", async () => {
  const engine = await makeEngine();
  engine.setRiskState("CRITICAL", "evt", 5000);
  engine.setRiskState("NORMAL", undefined, 4900);
  assert.equal(playing().length, 1);
  engine.setRiskState("NORMAL", undefined, 5100);
  assert.equal(engine.setRiskState("CRITICAL", "evt", 5200), false);
  assert.equal(playing().length, 0);
  engine.dispose();
});

test("Siren restarts after the sound was cut while still CRITICAL", async () => {
  const engine = await makeEngine();
  engine.setRiskState("CRITICAL");
  engine.stopCurrentAlert();
  assert.equal(playing().length, 0);
  assert.equal(engine.setRiskState("CRITICAL"), true);
  engine.dispose();
});

test("Sound test refuses while muted or alarming, and gives way to a real alert", async () => {
  const engine = await makeEngine({ muted: true });
  assert.equal(engine.previewAll(), false);
  engine.setMuted(false);
  assert.equal(engine.previewAll(), true);
  assert.equal(engine.previewAll(), false, "already running");
  engine.setRiskState("CRITICAL");
  assert.deepEqual(heard(), ["ATTENTION", "CRITICAL siren"]);
  assert.equal(engine.previewAll(), false);
  engine.dispose();
});

test("Telemetry from either engine carries the held level into the sound rules", () => {
  const raw = {
    session_id: "s",
    state: "ATTENTION",
    operational_state: "MONITORING_ACTIVE",
    drowsiness_state: "ATTENTION",
  };
  const withDisplay = normalizeLocalTelemetryPayload({
    ...raw,
    display: { held_alert_state: "CRITICAL", is_recovering: true, active_reason_code: "X" },
  });
  assert.deepEqual(resolveAlertSoundInput(withDisplay), {
    state: "CRITICAL",
    context: { isRecovering: true, criticalLive: false, reasonCode: "X" },
  });
  assert.equal(resolveAlertSoundInput(normalizeLocalTelemetryPayload(raw)).state, "ATTENTION");
});

(async () => {
  let failed = 0;
  for (const { name, fn } of tests) {
    try {
      await fn();
      console.log(`  [PASS] ${name}`);
    } catch (err) {
      failed++;
      console.error(`  [FAIL] ${name}`);
      console.error(err);
    }
  }
  console.log(`\n[Alert sound tests] ${tests.length - failed}/${tests.length} passed`);
  process.exit(failed ? 1 : 0);
})();
