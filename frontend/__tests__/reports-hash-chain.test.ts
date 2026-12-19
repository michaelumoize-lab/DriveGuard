/**
 * DriveGuard — Phase 3 Verifiable Session Reports Hash Chain & Ed25519 Signing Tests.
 *
 * Verifies:
 * 1. Canonical summary & alert serialisation is strictly deterministic (key order,
 *    3-decimal rounding, -0 normalisation, sorted reasons, zero PII).
 * 2. SHA-256 hash chain matches `H0 = SHA256("DG-REPORT-v1|" + canonical(summary))`
 *    and `Hn = SHA256(H(n-1) + "|" + canonical(alert_n))` ordered by (timestampMs, id).
 * 3. Tamper detection: changing ANY alert field, deleting an alert, inserting an alert,
 *    reordering alerts, or modifying the summary makes `verifyChain()` fail.
 * 4. Ed25519 signing & verification: valid signature passes, tampered hash/signature/key/keyId
 *    fails, missing env keys fail closed with ReportSigningConfigError.
 * 5. Token generation, salted IP hashing, and 90-day retention pruning helper.
 */

import assert from "node:assert/strict";
import crypto from "node:crypto";
import {
  buildChain,
  buildReportSummarySnapshot,
  canonicalizeAlert,
  canonicalizeSummary,
  formatShortCode,
  generateVerifyToken,
  getPublicKeyInfo,
  hashIpAddress,
  pruneOldReportVerifications,
  ReportSigningConfigError,
  signHash,
  verifyChain,
  verifySignature,
  type ChainAlertInput,
  type ReportSummarySnapshot,
} from "../lib/reports";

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

function makeTestKeyPair() {
  const { privateKey, publicKey } = crypto.generateKeyPairSync("ed25519");
  return {
    privateKeyPem: String(privateKey.export({ type: "pkcs8", format: "pem" })).trim(),
    publicKeyPem: String(publicKey.export({ type: "spki", format: "pem" })).trim(),
  };
}

function makeSampleSummary(): ReportSummarySnapshot {
  return buildReportSummarySnapshot(
    {
      id: "ses_test_001",
      sessionCode: "DRV-TEST-0001",
      engineType: "BROWSER",
      startedAt: new Date("2026-12-10T10:00:00.000Z"),
      endedAt: new Date("2026-12-10T10:05:00.000Z"),
      durationSeconds: 300,
      averagePerclosPct: 7.4567,
      maxPerclosPct: 24.1234,
      totalBlinks: 52,
      averageBlinkRate: 10.4,
      normalFramesCount: 2800,
      warningAlertsCount: 1,
      criticalAlertsCount: 1,
      mirrorSuppressions: 4,
      attentionSeconds: 15.25,
      warningSeconds: 8.5,
      criticalSeconds: 3.125,
      degradedSeconds: 2.0,
      yawnCount: 2,
      offRoadSeconds: 11.75,
      avgQualityScore: 0.9412,
    },
    2,
    "STANDARD"
  );
}

function makeSampleAlerts(): ChainAlertInput[] {
  return [
    {
      id: "alrt_001",
      timestampMs: 1733824860000,
      severity: "WARNING",
      perclosPct: 18.4567,
      earValue: 0.1944,
      poseZone: "CENTER",
      reasons: ["PERCLOS_ELEVATED", "PROLONGED_BLINK"],
      eventId: "evt_br_1",
    },
    {
      id: "alrt_002",
      timestampMs: 1733824920000,
      severity: "CRITICAL",
      perclosPct: 24.1234,
      earValue: 0.1321,
      poseZone: "DASHBOARD",
      reasons: ["SUSTAINED_EYE_CLOSURE", "NODDING_MICROSLEEP"],
      eventId: "evt_br_2",
    },
  ];
}

async function main() {
  console.log("\n=== Phase 3: Hash Chain & Ed25519 Signing Verification ===");

  await runTest(
    "1. Canonical serialisation is deterministic regardless of key/reason order and rounds to 3 decimals",
    () => {
      const summary = makeSampleSummary();
      assert.equal(summary.normalSeconds, 271.125); // 300 - (15.25 + 8.5 + 3.125 + 2)
      assert.equal(summary.averagePerclosPct, 7.457);
      assert.equal(summary.avgQualityScore, 0.941);

      const s1 = canonicalizeSummary(summary);
      const reorderedSummary = Object.fromEntries(
        Object.entries(summary).reverse()
      ) as unknown as ReportSummarySnapshot;
      const s2 = canonicalizeSummary(reorderedSummary);
      assert.equal(s1, s2);

      // Zero PII in canonical summary
      assert.equal(s1.includes("userId"), false);
      assert.equal(s1.includes("email"), false);

      // Alert canonicalisation sorts reasons lexicographically and normalises -0
      const a1 = canonicalizeAlert({
        timestampMs: 1733824860000.1234,
        severity: "WARNING",
        perclosPct: 18.4567,
        earValue: -0.0,
        poseZone: "CENTER",
        reasons: ["PROLONGED_BLINK", "PERCLOS_ELEVATED"],
        eventId: "evt_1",
      });
      const a2 = canonicalizeAlert({
        timestampMs: 1733824860000.1231,
        severity: "WARNING",
        perclosPct: 18.4566,
        earValue: 0,
        poseZone: "CENTER",
        reasons: ["PERCLOS_ELEVATED", "PROLONGED_BLINK"],
        eventId: "evt_1",
      });
      assert.equal(a1, a2);
      assert.equal(
        a1,
        '{"earValue":0,"eventId":"evt_1","perclosPct":18.457,"poseZone":"CENTER","reasons":["PERCLOS_ELEVATED","PROLONGED_BLINK"],"severity":"WARNING","timestampMs":1733824860000.123}'
      );
    }
  );

  await runTest(
    "2. Legacy session with null Phase 1 columns preserves null (never fakes 0)",
    () => {
      const legacy = buildReportSummarySnapshot(
        {
          id: "ses_legacy",
          sessionCode: "DRV-OLD-1",
          engineType: null,
          startedAt: "2026-11-01T08:00:00.000Z",
          endedAt: "2026-11-01T08:10:00.000Z",
          durationSeconds: 600,
          totalBlinks: 80,
          normalFramesCount: 5000,
          warningAlertsCount: 0,
          criticalAlertsCount: 0,
          mirrorSuppressions: 1,
          attentionSeconds: null,
          warningSeconds: null,
          criticalSeconds: null,
          degradedSeconds: null,
          yawnCount: null,
          offRoadSeconds: null,
          avgQualityScore: null,
        },
        0
      );
      assert.equal(legacy.normalSeconds, null);
      assert.equal(legacy.yawnCount, null);
      assert.equal(legacy.offRoadSeconds, null);
      assert.equal(legacy.avgQualityScore, null);
    }
  );

  await runTest(
    "3. Hash chain matches explicit SHA-256 specification and produces xxxx-xxxx shortCode",
    () => {
      const summary = makeSampleSummary();
      const alerts = makeSampleAlerts();
      const chain = buildChain(summary, alerts);

      const expectedH0 = crypto
        .createHash("sha256")
        .update(Buffer.from(`DG-REPORT-v1|${canonicalizeSummary(summary)}`, "utf8"))
        .digest("hex");
      const expectedH1 = crypto
        .createHash("sha256")
        .update(Buffer.from(`${expectedH0}|${canonicalizeAlert(alerts[0])}`, "utf8"))
        .digest("hex");
      const expectedH2 = crypto
        .createHash("sha256")
        .update(Buffer.from(`${expectedH1}|${canonicalizeAlert(alerts[1])}`, "utf8"))
        .digest("hex");

      assert.equal(chain.initialHash, expectedH0);
      assert.equal(chain.entries.length, 2);
      assert.equal(chain.entries[0].hash, expectedH1);
      assert.equal(chain.entries[1].hash, expectedH2);
      assert.equal(chain.finalHash, expectedH2);
      assert.equal(chain.shortCode, formatShortCode(expectedH2));
      assert.match(chain.shortCode, /^[0-9a-f]{4}-[0-9a-f]{4}$/);

      // Input array order invariance (deterministic sort by timestampMs then id)
      const chainReversedInput = buildChain(summary, [alerts[1], alerts[0]]);
      assert.equal(chainReversedInput.finalHash, chain.finalHash);

      // Zero alerts -> finalHash === H0
      const emptyChain = buildChain(summary, []);
      assert.equal(emptyChain.finalHash, expectedH0);
      assert.equal(emptyChain.alertCount, 0);
    }
  );

  await runTest(
    "4. Tampering with any alert field, deleting, inserting, reordering, or editing summary fails verifyChain",
    () => {
      const summary = makeSampleSummary();
      const alerts = makeSampleAlerts();
      const sealed = buildChain(summary, alerts);

      assert.equal(verifyChain(summary, alerts, sealed.finalHash).valid, true);

      // Mutate every single canonical alert field individually
      const alertMutations: Array<{
        label: string;
        mutate: (a: ChainAlertInput) => ChainAlertInput;
      }> = [
        { label: "timestampMs", mutate: (a) => ({ ...a, timestampMs: a.timestampMs + 1 }) },
        { label: "severity", mutate: (a) => ({ ...a, severity: "CRITICAL" }) },
        { label: "perclosPct", mutate: (a) => ({ ...a, perclosPct: a.perclosPct + 0.1 }) },
        { label: "earValue", mutate: (a) => ({ ...a, earValue: a.earValue + 0.01 }) },
        { label: "poseZone", mutate: (a) => ({ ...a, poseZone: "LEFT_MIRROR" }) },
        { label: "reasons", mutate: (a) => ({ ...a, reasons: [...a.reasons, "AUTHENTIC_YAWN"] }) },
        { label: "eventId", mutate: (a) => ({ ...a, eventId: "evt_tampered" }) },
      ];
      for (const m of alertMutations) {
        const mutated = [m.mutate(alerts[0]), alerts[1]];
        assert.equal(
          verifyChain(summary, mutated, sealed.finalHash).valid,
          false,
          `Mutating alert.${m.label} must fail verifyChain`
        );
      }

      // Delete an alert
      assert.equal(verifyChain(summary, [alerts[0]], sealed.finalHash).valid, false);

      // Insert an extra alert
      const inserted: ChainAlertInput[] = [
        ...alerts,
        {
          id: "alrt_003",
          timestampMs: 1733824950000,
          severity: "WARNING",
          perclosPct: 16.0,
          earValue: 0.2,
          poseZone: "CENTER",
          reasons: ["PROLONGED_BLINK"],
          eventId: "evt_br_3",
        },
      ];
      assert.equal(verifyChain(summary, inserted, sealed.finalHash).valid, false);

      // Reorder alerts chronologically (swap timestamps between alert 1 and alert 2)
      const reorderedByTime: ChainAlertInput[] = [
        { ...alerts[0], timestampMs: alerts[1].timestampMs },
        { ...alerts[1], timestampMs: alerts[0].timestampMs },
      ];
      assert.equal(verifyChain(summary, reorderedByTime, sealed.finalHash).valid, false);

      // Reorder two distinct alerts with identical timestampMs by swapping their tie-breaking IDs
      const sameTsAlerts: ChainAlertInput[] = [
        { ...alerts[0], id: "alrt_a", timestampMs: 1733824860000 },
        { ...alerts[1], id: "alrt_b", timestampMs: 1733824860000 },
      ];
      const sameTsSealed = buildChain(summary, sameTsAlerts);
      const swappedIds: ChainAlertInput[] = [
        { ...sameTsAlerts[0], id: "alrt_b" },
        { ...sameTsAlerts[1], id: "alrt_a" },
      ];
      assert.equal(verifyChain(summary, swappedIds, sameTsSealed.finalHash).valid, false);

      // Tamper with summary
      const tamperedSummary: ReportSummarySnapshot = {
        ...summary,
        criticalAlertsCount: 0,
      };
      assert.equal(verifyChain(tamperedSummary, alerts, sealed.finalHash).valid, false);
    }
  );

  await runTest(
    "5. Ed25519 signing verifies validly, rejects wrong signature/hash/key/keyId, and supports escaped \\n PEM",
    () => {
      const kp1 = makeTestKeyPair();
      const kp2 = makeTestKeyPair();
      const summary = makeSampleSummary();
      const chain = buildChain(summary, makeSampleAlerts());

      // Simulate single-line .env escaped newlines
      const escapedPrivateKey = kp1.privateKeyPem.replace(/\n/g, "\\n");
      const signed = signHash(chain.finalHash, {
        privateKeyPem: escapedPrivateKey,
        keyId: "dg-ed25519-test-1",
      });

      assert.equal(signed.algorithm, "Ed25519");
      assert.equal(signed.keyId, "dg-ed25519-test-1");
      assert.ok(signed.signature.length > 40);

      // Valid signature via public key
      assert.equal(
        verifySignature(chain.finalHash, signed.signature, { publicKeyPem: kp1.publicKeyPem }),
        true
      );

      // Valid signature via private key derivation + matching reportKeyId
      assert.equal(
        verifySignature(chain.finalHash, signed.signature, {
          privateKeyPem: escapedPrivateKey,
          keyId: "dg-ed25519-test-1",
          reportKeyId: "dg-ed25519-test-1",
        }),
        true
      );

      // Mismatched keyId fails
      assert.equal(
        verifySignature(chain.finalHash, signed.signature, {
          privateKeyPem: escapedPrivateKey,
          keyId: "dg-ed25519-test-1",
          reportKeyId: "dg-ed25519-other",
        }),
        false
      );

      // Wrong key fails
      assert.equal(
        verifySignature(chain.finalHash, signed.signature, { publicKeyPem: kp2.publicKeyPem }),
        false
      );

      // Wrong hash fails
      const otherHash = "0".repeat(64);
      assert.equal(
        verifySignature(otherHash, signed.signature, { publicKeyPem: kp1.publicKeyPem }),
        false
      );

      // Tampered signature fails
      const flippedChar = signed.signature[0] === "A" ? "B" : "A";
      const badSig = flippedChar + signed.signature.slice(1);
      assert.equal(
        verifySignature(chain.finalHash, badSig, { publicKeyPem: kp1.publicKeyPem }),
        false
      );

      // Derived public key matches kp1.publicKeyPem
      const pubInfo = getPublicKeyInfo({
        privateKeyPem: escapedPrivateKey,
        keyId: "dg-ed25519-test-1",
      });
      assert.equal(pubInfo.keyId, "dg-ed25519-test-1");
      assert.equal(pubInfo.publicKeyPem, kp1.publicKeyPem);
    }
  );

  await runTest("6. Missing signing key / keyId / IP salt fails closed with clear errors", () => {
    const origKey = process.env.REPORT_SIGNING_PRIVATE_KEY;
    const origKeyId = process.env.REPORT_SIGNING_KEY_ID;
    const origSalt = process.env.REPORT_IP_SALT;
    const hash = "a".repeat(64);

    try {
      delete process.env.REPORT_SIGNING_PRIVATE_KEY;
      delete process.env.REPORT_SIGNING_KEY_ID;
      delete process.env.REPORT_IP_SALT;

      assert.throws(
        () => signHash(hash),
        (err: unknown) =>
          err instanceof ReportSigningConfigError && err.message.includes("REPORT_SIGNING_KEY_ID")
      );

      process.env.REPORT_SIGNING_KEY_ID = "dg-test-key";
      assert.throws(
        () => signHash(hash),
        (err: unknown) =>
          err instanceof ReportSigningConfigError &&
          err.message.includes("REPORT_SIGNING_PRIVATE_KEY")
      );

      assert.throws(
        () => hashIpAddress("203.0.113.42"),
        (err: unknown) =>
          err instanceof ReportSigningConfigError && err.message.includes("REPORT_IP_SALT")
      );

      // verifySignature fails closed (returns false) when env key is missing
      assert.equal(verifySignature(hash, "A".repeat(86)), false);
    } finally {
      if (origKey !== undefined) process.env.REPORT_SIGNING_PRIVATE_KEY = origKey;
      else delete process.env.REPORT_SIGNING_PRIVATE_KEY;
      if (origKeyId !== undefined) process.env.REPORT_SIGNING_KEY_ID = origKeyId;
      else delete process.env.REPORT_SIGNING_KEY_ID;
      if (origSalt !== undefined) process.env.REPORT_IP_SALT = origSalt;
      else delete process.env.REPORT_IP_SALT;
    }
  });

  await runTest(
    "7. Verify token, salted IP hashing, and 90-day retention helper behave correctly",
    async () => {
      const t1 = generateVerifyToken();
      const t2 = generateVerifyToken();
      assert.notEqual(t1, t2);
      assert.match(t1, /^[A-Za-z0-9_-]{43}$/); // 32 random bytes base64url

      const ipHash1 = hashIpAddress("198.51.100.7", "secret-salt-1");
      const ipHash2 = hashIpAddress("198.51.100.7", "secret-salt-2");
      assert.match(ipHash1, /^[0-9a-f]{64}$/);
      assert.notEqual(ipHash1, ipHash2);
      assert.equal(ipHash1.includes("198.51.100.7"), false);

      let capturedCutoff: Date | null = null;
      const now = new Date("2026-12-10T12:00:00.000Z");
      const result = await pruneOldReportVerifications(
        {
          reportVerification: {
            deleteMany: async ({ where }) => {
              capturedCutoff = where.createdAt.lt;
              return { count: 42 };
            },
          },
        },
        90,
        now
      );
      assert.equal(result.deletedCount, 42);
      assert.ok(capturedCutoff);
      assert.equal(
        (capturedCutoff as Date).toISOString(),
        new Date(now.getTime() - 90 * 24 * 60 * 60 * 1000).toISOString()
      );
    }
  );

  console.log(`\nPhase 3 Verification Result: ${passed} passed, ${failed} failed\n`);
  if (failed > 0) {
    process.exit(1);
  }
}

main();
