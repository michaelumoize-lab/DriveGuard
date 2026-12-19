/**
 * DriveGuard — Phase 1 Session Aggregates Verification Suite.
 *
 * Verifies:
 * 1. SessionAggregateAccumulator matches Python's SessionAggregateAccumulator 1:1
 *    (state buckets, off-road time, yawns, quality mean, 2.0s dt cap, pause clock reset)
 * 2. BrowserDetectionEngine exposes all 7 new aggregates on getSessionStatsSnapshot()
 *    and sends them in the /api/sessions/end payload via queueSessionEnd()
 * 3. sanitizeSessionEndAggregates clamps invalid/out-of-range inputs and preserves null
 *    when legacy callers omit the new fields
 */

import assert from "node:assert/strict";
import {
  BrowserDetectionEngine,
  BrowserProfileStore,
  PoseZone,
  SessionAggregateAccumulator,
} from "../lib/ai";
import type { DriverBehaviourProfileData, NormalizedLandmark } from "../lib/ai";
import { sanitizeSessionEndAggregates } from "../lib/sessions/sanitize-session-aggregates";

let passed = 0;
let failed = 0;

async function runTest(name: string, fn: () => void | Promise<void>) {
  try {
    await fn();
    console.log(`  PASS  ${name}`);
    passed++;
  } catch (err) {
    console.error(`  FAIL  ${name}`);
    console.error(err);
    failed++;
  }
}

function makeSyntheticLandmarks(earScale: number = 1.0): NormalizedLandmark[] {
  const pts: NormalizedLandmark[] = Array.from({ length: 478 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0.0,
  }));
  pts[1] = { x: 0.5, y: 0.5, z: -0.05 };
  pts[152] = { x: 0.5, y: 0.68, z: -0.02 };
  pts[61] = { x: 0.44, y: 0.59, z: -0.02 };
  pts[291] = { x: 0.56, y: 0.59, z: -0.02 };

  const h = 0.016 * earScale;
  pts[33] = { x: 0.38, y: 0.44, z: 0.0 };
  pts[133] = { x: 0.46, y: 0.44, z: 0.0 };
  pts[160] = { x: 0.405, y: 0.44 - h, z: 0.0 };
  pts[158] = { x: 0.435, y: 0.44 - h, z: 0.0 };
  pts[144] = { x: 0.405, y: 0.44 + h, z: 0.0 };
  pts[153] = { x: 0.435, y: 0.44 + h, z: 0.0 };

  pts[362] = { x: 0.54, y: 0.44, z: 0.0 };
  pts[263] = { x: 0.62, y: 0.44, z: 0.0 };
  pts[385] = { x: 0.565, y: 0.44 - h, z: 0.0 };
  pts[387] = { x: 0.595, y: 0.44 - h, z: 0.0 };
  pts[380] = { x: 0.565, y: 0.44 + h, z: 0.0 };
  pts[373] = { x: 0.595, y: 0.44 + h, z: 0.0 };

  pts[13] = { x: 0.5, y: 0.585, z: -0.02 };
  pts[14] = { x: 0.5, y: 0.595, z: -0.02 };
  pts[81] = { x: 0.48, y: 0.586, z: -0.02 };
  pts[178] = { x: 0.48, y: 0.594, z: -0.02 };
  pts[311] = { x: 0.52, y: 0.586, z: -0.02 };
  pts[402] = { x: 0.52, y: 0.594, z: -0.02 };
  return pts;
}

function makeCalibratedProfile(): DriverBehaviourProfileData {
  return {
    driverId: "driver_phase1_agg",
    engineType: "BROWSER",
    profileUuid: "22222222-3333-4444-8555-666666666666",
    profileVersion: 1,
    version: 1,
    calibrationMode: "FOUR_ZONE",
    centerEarMedian: 0.32,
    centerEarMadScaled: 0.014,
    blinkDurationMedianMs: 210,
    blinkDurationMadMs: 25,
    blinkRcrMedian: 0.95,
    blinkRcrMad: 0.08,
    blinkFreqMedianPerMin: 16,
    blinkFreqMadPerMin: 4,
    baselinePerclosPct: 3.5,
    blinkAmplitudeMedian: 0.14,
    temporalBlinksSampled: 0,
    temporalWindowSec: 0,
    sensitivityLevel: "STANDARD",
    neutralPitchDeg: 0,
    neutralYawDeg: 0,
    neutralRotMat: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    calibrationIsMirrored: false,
    calibrationReliability: 0.94,
    calibratedAt: new Date().toISOString(),
    zoneBaselines: {
      [PoseZone.CENTER]: {
        zone: PoseZone.CENTER,
        earMedian: 0.32,
        earMadScaled: 0.014,
        pitchMedianDeg: 0,
        yawMedianDeg: 0,
        sampleCount: 40,
      },
      [PoseZone.LEFT_MIRROR]: {
        zone: PoseZone.LEFT_MIRROR,
        earMedian: 0.29,
        earMadScaled: 0.016,
        pitchMedianDeg: -2,
        yawMedianDeg: 24,
        sampleCount: 35,
      },
      [PoseZone.RIGHT_MIRROR]: {
        zone: PoseZone.RIGHT_MIRROR,
        earMedian: 0.29,
        earMadScaled: 0.016,
        pitchMedianDeg: -2,
        yawMedianDeg: -24,
        sampleCount: 35,
      },
      [PoseZone.DASHBOARD]: {
        zone: PoseZone.DASHBOARD,
        earMedian: 0.27,
        earMadScaled: 0.016,
        pitchMedianDeg: -14,
        yawMedianDeg: 0,
        sampleCount: 35,
      },
    },
  };
}

async function main() {
  console.log("\n=== Phase 1: Session Aggregates Verification ===");

  await runTest(
    "SessionAggregateAccumulator mirrors Python buckets, off-road, yawns, quality & dt cap",
    () => {
      const acc = new SessionAggregateAccumulator();

      // Exact same sequence as backend/tests/test_local_db.py
      acc.update({
        timestampMs: 1000,
        operationalState: "MONITORING_ACTIVE",
        drowsinessState: "NORMAL",
        alertState: "NORMAL",
        poseZone: "CENTER",
        headPoseValid: true,
        hasFace: true,
        totalYawnCount: 0,
        qualityScore: 1.0,
      });
      acc.update({
        timestampMs: 1500,
        operationalState: "MONITORING_ACTIVE",
        drowsinessState: "ATTENTION",
        alertState: "ATTENTION",
        poseZone: "LEFT_MIRROR",
        headPoseValid: true,
        hasFace: true,
        totalYawnCount: 1,
        qualityScore: 0.8,
      });
      acc.update({
        timestampMs: 2000,
        operationalState: "MONITORING_ACTIVE",
        drowsinessState: "DROWSINESS_WARNING",
        alertState: "WARNING",
        poseZone: "DASHBOARD",
        headPoseValid: true,
        hasFace: true,
        totalYawnCount: 1,
        qualityScore: 0.9,
      });
      acc.update({
        timestampMs: 2500,
        operationalState: "MONITORING_ACTIVE",
        drowsinessState: "CRITICAL_WARNING",
        alertState: "CRITICAL",
        poseZone: "CENTER",
        headPoseValid: true,
        hasFace: true,
        totalYawnCount: 2,
        qualityScore: 0.7,
      });
      acc.update({
        timestampMs: 7500,
        operationalState: "DEGRADED",
        drowsinessState: "INSUFFICIENT_DATA",
        alertState: "CRITICAL",
        poseZone: "LEFT_MIRROR",
        headPoseValid: false,
        hasFace: false,
        totalYawnCount: 2,
        qualityScore: 0.1,
      });

      const snap = acc.snapshot();
      assert.equal(snap.attentionSeconds, 0.5);
      assert.equal(snap.warningSeconds, 0.5);
      assert.equal(snap.criticalSeconds, 0.5);
      assert.equal(snap.degradedSeconds, 2.0);
      assert.equal(snap.yawnCount, 2);
      assert.equal(snap.offRoadSeconds, 1.0);
      assert.equal(snap.avgQualityScore, 0.7);

      // Pause clock reset prevents paused time from inflating buckets on resume
      acc.resetClock();
      acc.update({
        timestampMs: 50000,
        operationalState: "MONITORING_ACTIVE",
        drowsinessState: "CRITICAL_WARNING",
        alertState: "CRITICAL",
        poseZone: "CENTER",
        headPoseValid: true,
        hasFace: true,
        totalYawnCount: 2,
        qualityScore: 0.7,
      });
      assert.equal(acc.snapshot().criticalSeconds, 0.5);
    }
  );

  await runTest(
    "BrowserDetectionEngine sends all 7 Phase 1 aggregates in /api/sessions/end payload",
    async () => {
      const origFetch = globalThis.fetch;
      const delivered: { url: string; body: Record<string, unknown> }[] = [];
      try {
        globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
          delivered.push({
            url: String(input),
            body: init?.body ? JSON.parse(String(init.body)) : {},
          });
          return new Response(JSON.stringify({ success: true }), { status: 200 });
        }) as typeof fetch;

        const engine = new BrowserDetectionEngine({
          driverId: "driver_phase1_agg",
          profile: makeCalibratedProfile(),
          profileStore: new BrowserProfileStore(),
          isMirrored: false,
        });

        engine.startOfflineSession();
        const openEyes = makeSyntheticLandmarks(1.0);
        const closedEyes = makeSyntheticLandmarks(0.15);

        let ts = 10_000;
        for (let i = 0; i < 10; i++) {
          engine.evaluateFrameLandmarks(openEyes, ts);
          ts += 100;
        }
        // Sustained eye closure (> 1.8s) drives CRITICAL_WARNING
        for (let i = 0; i < 30; i++) {
          engine.evaluateFrameLandmarks(closedEyes, ts);
          ts += 100;
        }
        // Face lost beyond grace period -> DEGRADED
        for (let i = 0; i < 20; i++) {
          engine.evaluateFrameLandmarks(null, ts);
          ts += 100;
        }

        const snap = engine.getSessionStatsSnapshot();
        assert.ok(
          snap.criticalSeconds > 0,
          `Expected criticalSeconds > 0, got ${snap.criticalSeconds}`
        );
        assert.ok(
          snap.degradedSeconds > 0,
          `Expected degradedSeconds > 0, got ${snap.degradedSeconds}`
        );
        assert.ok(
          snap.avgQualityScore > 0 && snap.avgQualityScore <= 1,
          `Invalid avgQualityScore: ${snap.avgQualityScore}`
        );
        assert.equal(snap.yawnCount, 0);

        engine.queueSessionEnd(15);
        await engine.flushOfflineQueue();

        const endCall = delivered.find((d) => d.url === "/api/sessions/end");
        assert.ok(endCall, "Expected /api/sessions/end call");
        assert.equal(typeof endCall!.body.attentionSeconds, "number");
        assert.equal(typeof endCall!.body.warningSeconds, "number");
        assert.equal(typeof endCall!.body.criticalSeconds, "number");
        assert.equal(typeof endCall!.body.degradedSeconds, "number");
        assert.equal(typeof endCall!.body.yawnCount, "number");
        assert.equal(typeof endCall!.body.offRoadSeconds, "number");
        assert.equal(typeof endCall!.body.avgQualityScore, "number");
        assert.equal(endCall!.body.criticalSeconds, snap.criticalSeconds);
        assert.equal(endCall!.body.degradedSeconds, snap.degradedSeconds);
        assert.equal(endCall!.body.avgQualityScore, snap.avgQualityScore);

        engine.dispose();
      } finally {
        globalThis.fetch = origFetch;
      }
    }
  );

  await runTest(
    "sanitizeSessionEndAggregates clamps bounds and preserves null for omitted legacy fields",
    () => {
      const legacy = sanitizeSessionEndAggregates({}, 120);
      assert.equal(legacy.attentionSeconds, null);
      assert.equal(legacy.warningSeconds, null);
      assert.equal(legacy.criticalSeconds, null);
      assert.equal(legacy.degradedSeconds, null);
      assert.equal(legacy.offRoadSeconds, null);
      assert.equal(legacy.avgQualityScore, null);
      assert.equal(legacy.yawnCount, null);

      const clamped = sanitizeSessionEndAggregates(
        {
          attentionSeconds: -5,
          warningSeconds: 999,
          criticalSeconds: Number.NaN,
          degradedSeconds: 12.34567,
          yawnCount: 4.6,
          offRoadSeconds: 500,
          avgQualityScore: 1.8,
        },
        60
      );
      assert.equal(clamped.attentionSeconds, 0);
      assert.equal(clamped.warningSeconds, 60);
      assert.equal(clamped.criticalSeconds, null);
      assert.equal(clamped.degradedSeconds, 12.346);
      assert.equal(clamped.yawnCount, 5);
      assert.equal(clamped.offRoadSeconds, 60);
      assert.equal(clamped.avgQualityScore, 1);
    }
  );

  console.log(`\nPhase 1 Verification Result: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) {
    process.exit(1);
  }
}

main();
