/**
 * Calibration storage on a real (in-memory) PostgreSQL: the committed migrations, the save and
 * promote services and the rollback script. Never connects to the Neon database.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { PGlite } from "@electric-sql/pglite";
import { PrismaClient } from "@prisma/client";
import { PrismaPGlite } from "pglite-prisma-adapter";
import { keepMeasuredBlinkBaseline } from "../lib/calibration/blink-baseline";
import { buildSavedProfileRecord } from "../lib/calibration/profile-record";
import { promoteConflict } from "../lib/calibration/promote-conflict";
import { parsePromotableSnapshot, parsePromoteRequest } from "../lib/calibration/promote-payload";
import { parseCalibrationSavePayload } from "../lib/calibration/save-payload";
import { saveCalibrationProfile } from "../lib/calibration/save-profile";

const PRISMA_DIR = path.resolve(__dirname, "../prisma");
const USER_ID = "user_1";

async function test(name: string, fn: () => Promise<void> | void) {
  await fn();
  console.log(`  ✓ ${name}`);
}

/** Calibration payload in which 12 blinks were measured (RCR is never measured by the browser). */
function payload(overrides: Record<string, unknown> = {}) {
  return {
    engineType: "BROWSER",
    isCalibrated: true,
    calibrationMode: "FOUR_ZONE",
    centerEarMedian: 0.29,
    centerEarMadScaled: 0.016,
    blinkDurationMedianMs: 210,
    blinkDurationMadMs: 36,
    blinkRcrMedian: 0.95,
    blinkRcrMad: 0.18,
    blinkFreqMedianPerMin: 14,
    blinkFreqMadPerMin: 4.5,
    baselinePerclosPct: 2.1,
    blinkAmplitudeMedian: 0.16,
    temporalBlinksSampled: 12,
    temporalWindowSec: 120,
    sensitivityLevel: "STANDARD",
    neutralPitchDeg: -3,
    neutralYawDeg: 1.5,
    neutralRotMat: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    calibrationIsMirrored: false,
    calibrationReliability: 0.9,
    zoneBaselines: { CENTER: { ear_median: 0.29, ear_mad_scaled: 0.016, sample_count: 60 } },
    ...overrides,
  };
}

/** What a client sends when no blink was seen: population averages with a zero count. */
const NO_BLINKS = {
  blinkDurationMedianMs: 235,
  blinkDurationMadMs: 40,
  blinkFreqMedianPerMin: 16,
  baselinePerclosPct: 3.5,
  blinkAmplitudeMedian: 0.14,
  temporalBlinksSampled: 0,
};

function makeSave(prisma: PrismaClient) {
  return async (overrides: Record<string, unknown> = {}, baseServerVersion?: number) => {
    const parsed = parseCalibrationSavePayload(payload(overrides));
    assert.ok(parsed.ok, parsed.ok ? "" : parsed.error);
    const now = new Date();
    return prisma.$transaction((tx) =>
      saveCalibrationProfile(tx, {
        userId: USER_ID,
        engineType: parsed.value.payload.engineType,
        baseServerVersion,
        clientCalibratedAt: now,
        record: buildSavedProfileRecord(parsed.value, now),
      })
    );
  };
}

async function openDatabase() {
  const db = new PGlite();
  const [baseline, ...later] = fs
    .readdirSync(path.join(PRISMA_DIR, "migrations"), { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();
  const apply = (name: string) =>
    db.exec(fs.readFileSync(path.join(PRISMA_DIR, "migrations", name, "migration.sql"), "utf8"));
  await apply(baseline);
  await db.query(
    `INSERT INTO "user" (id, name, email, "emailVerified", "updatedAt") VALUES ($1, 'Test', 'test@example.test', true, now())`,
    [USER_ID]
  );
  // A row written before the columns became nullable: averages stored as if measured.
  await db.query(
    `INSERT INTO driver_profiles (id, "userId", "engineType", "profileUuid", "isCalibrated", "updatedAt")
     VALUES ('old_python', $1, 'PYTHON', 'uuid-old', true, now())`,
    [USER_ID]
  );
  for (const name of later) await apply(name);
  return db;
}

async function main() {
  console.log("Running calibration storage tests (in-memory PostgreSQL)...\n");

  await test("averages are never reported as measurements", () => {
    const none = keepMeasuredBlinkBaseline({ ...payload(NO_BLINKS) });
    assert.ok(Object.values(none).every((value) => value === null));

    const some = keepMeasuredBlinkBaseline(payload());
    assert.equal(some.blinkDurationMedianMs, 210);
    assert.equal(some.baselinePerclosPct, 2.1);
    assert.equal(some.blinkRcrMedian, null, "the population RCR pair is not a measurement");
    assert.equal(keepMeasuredBlinkBaseline(payload({ blinkRcrMedian: 1.1 })).blinkRcrMedian, 1.1);
  });

  await test("promote requests and snapshots are validated, not filled in", () => {
    assert.equal(parsePromoteRequest(null).ok, false);
    assert.equal(
      parsePromoteRequest({ conflictHistoryId: "x", expectedServerVersion: "2" }).ok,
      false
    );
    assert.equal(
      parsePromoteRequest({ conflictHistoryId: " ", expectedServerVersion: 2 }).ok,
      false
    );
    assert.equal(
      parsePromoteRequest({ conflictHistoryId: "x", expectedServerVersion: 2 }).ok,
      true
    );
    assert.equal(parsePromotableSnapshot(payload()).ok, true);
    const missing = parsePromotableSnapshot(payload({ calibrationReliability: undefined }));
    assert.equal(missing.ok, false);
    assert.match(missing.ok ? "" : missing.error, /calibrationReliability/);
  });

  const db = await openDatabase();
  const prisma = new PrismaClient({ adapter: new PrismaPGlite(db) });
  const save = makeSave(prisma);

  await test("the migration keeps existing rows and their values", async () => {
    const old = await prisma.driverProfile.findUniqueOrThrow({ where: { id: "old_python" } });
    assert.equal(old.blinkDurationMedianMs, 260);
    assert.equal(old.isCalibrated, true);
  });

  await test("unmeasured blink values are stored as NULL", async () => {
    const outcome = await save(NO_BLINKS);
    assert.ok(outcome.kind === "SYNCED");
    assert.equal(outcome.profile.blinkDurationMedianMs, null);
    assert.equal(outcome.profile.baselinePerclosPct, null);
    assert.equal(outcome.profile.centerEarMedian, 0.29);
  });

  await test("sending the same calibration again changes nothing", async () => {
    const outcome = await save(NO_BLINKS, 1);
    assert.ok(outcome.kind === "UNCHANGED");
    assert.equal(outcome.profile.profileVersion, 1);
  });

  await test("a recalibration archives the old version first", async () => {
    const outcome = await save({}, 1);
    assert.ok(outcome.kind === "SYNCED");
    assert.equal(outcome.profile.profileVersion, 2);
    assert.equal(outcome.profile.blinkDurationMedianMs, 210);
    const archived = await prisma.driverProfileHistory.count({
      where: { archiveReason: "RECALIBRATION" },
    });
    assert.equal(archived, 1);
  });

  await test("an uncalibrated payload cannot replace a calibrated profile", async () => {
    assert.equal((await save({ isCalibrated: false }, 2)).kind, "UNPROCESSABLE");
  });

  await test("an outdated client gets a conflict, which the user can promote once", async () => {
    const conflict = await save({ ...NO_BLINKS, centerEarMedian: 0.31 }, 1);
    assert.ok(conflict.kind === "CONFLICT");
    assert.equal(conflict.serverProfile.centerEarMedian, 0.29, "the active profile is untouched");

    const promote = (userId: string, expectedServerVersion: number) =>
      prisma.$transaction((tx) =>
        promoteConflict(tx, userId, {
          conflictHistoryId: conflict.conflictHistoryId,
          expectedServerVersion,
        })
      );
    assert.equal((await promote("someone_else", 2)).kind, "NOT_FOUND");
    assert.equal((await promote(USER_ID, 1)).kind, "STALE_VERSION");

    const promoted = await promote(USER_ID, 2);
    assert.ok(promoted.kind === "PROMOTED", JSON.stringify(promoted));
    assert.equal(promoted.profile.centerEarMedian, 0.31);
    assert.equal(promoted.profile.blinkDurationMedianMs, null, "not filled from the other profile");
    assert.equal(promoted.profile.profileVersion, 3);
    assert.equal((await promote(USER_ID, 3)).kind, "ALREADY_RESOLVED");

    const resent = await save({ ...NO_BLINKS, centerEarMedian: 0.31 }, 3);
    assert.equal(resent.kind, "UNCHANGED", "the promoted profile keeps the same content hash");
  });

  await test("the rollback script restores the old columns without losing rows", async () => {
    const script = "scripts/rollback_20261219_nullable_blink_baseline.sql";
    await db.exec(fs.readFileSync(path.join(PRISMA_DIR, script), "utf8"));
    const { rows } = await db.query<{ total: number; missing: number }>(
      `SELECT count(*)::int AS total,
              count(*) FILTER (WHERE "blinkDurationMedianMs" IS NULL)::int AS missing
       FROM driver_profiles`
    );
    assert.deepEqual(rows[0], { total: 2, missing: 0 });
    await assert.rejects(db.query(`UPDATE driver_profiles SET "blinkRcrMad" = NULL`));
  });

  await prisma.$disconnect();
  await db.close();
  console.log("\nAll calibration storage tests passed.");
  // PGlite's WebAssembly runtime sets its own exit code; every assertion has passed by now.
  process.exit(0);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
