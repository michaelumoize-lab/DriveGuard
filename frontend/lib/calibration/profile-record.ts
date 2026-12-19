/**
 * DriveGuard — builds the database fields and content hash of a calibration profile.
 *
 * One place turns a validated payload or an archived snapshot into a `driver_profiles` row, so the
 * save and promote routes cannot drift apart.
 */

import { Prisma, type EngineType } from "@prisma/client";
import { normalizeSensitivityLevel } from "@/lib/sensitivity-level";
import { keepMeasuredBlinkBaseline } from "./blink-baseline";
import { computeCanonicalProfileHash, isValidRotationMatrix } from "./profile-hash";
import type { PromotableSnapshot } from "./promote-payload";
import type { ParsedCalibrationSave } from "./save-payload";

const DEFAULT_CALIBRATION_MODE = "FOUR_ZONE";
const DEFAULT_RELIABILITY = 0.85;

function toJsonColumn(matrix: number[][] | null) {
  return matrix ? (matrix as Prisma.InputJsonValue) : Prisma.JsonNull;
}

/** Fields of a new calibration, ready for `driverProfile.create` / `update`. */
export function buildSavedProfileRecord(parsed: ParsedCalibrationSave, calibratedAt: Date) {
  const { payload, temporal, defaultedFields } = parsed;
  const measured = keepMeasuredBlinkBaseline(payload);
  const neutralRotMat = isValidRotationMatrix(payload.neutralRotMat) ? payload.neutralRotMat : null;
  const zoneBaselines = { ...(payload.zoneBaselines ?? {}) };

  const shared = {
    calibrationMode: payload.calibrationMode ?? DEFAULT_CALIBRATION_MODE,
    isCalibrated: payload.isCalibrated ?? true,
    centerEarMedian: payload.centerEarMedian,
    centerEarMadScaled: temporal.centerEarMadScaled,
    temporalBlinksSampled: temporal.temporalBlinksSampled,
    temporalWindowSec: temporal.temporalWindowSec,
    sensitivityLevel:
      normalizeSensitivityLevel(payload.sensitivityLevel || "STANDARD") ?? "STANDARD",
    neutralPitchDeg: payload.neutralPitchDeg ?? 0.0,
    neutralYawDeg: payload.neutralYawDeg ?? 0.0,
    calibrationIsMirrored: payload.calibrationIsMirrored ?? null,
    calibrationReliability: payload.calibrationReliability ?? DEFAULT_RELIABILITY,
  };

  // Hashed over the values the client sent, not the nulls stored below: rows saved before the
  // columns became nullable keep matching, so an unchanged profile is still recognised.
  const contentHash = computeCanonicalProfileHash({
    ...temporal,
    ...shared,
    engineType: payload.engineType,
    neutralRotMat,
    zoneBaselines,
  });

  // The `_`-prefixed metadata stays in JSONB for profiles read by older clients.
  const storedZones = {
    ...zoneBaselines,
    _temporalBaseline: {
      ...measured,
      temporalBlinksSampled: shared.temporalBlinksSampled,
      temporalWindowSec: shared.temporalWindowSec,
      calibratedAt: calibratedAt.toISOString(),
      defaultedFields,
    },
    _poseMetadata: {
      neutral_rot_mat: neutralRotMat,
      calibration_is_mirrored: shared.calibrationIsMirrored,
    },
  };

  return {
    neutralRotMat,
    contentHash,
    fields: {
      ...shared,
      ...measured,
      neutralRotMat: toJsonColumn(neutralRotMat),
      zoneBaselines: storedZones as Prisma.InputJsonValue,
      calibratedAt,
      contentHash,
    },
  };
}

/** Fields of an archived calibration the user chose to make active. */
export function buildPromotedProfileRecord(
  engineType: EngineType,
  snapshot: PromotableSnapshot,
  archivedHash: string | null
) {
  const measured = keepMeasuredBlinkBaseline(snapshot);
  const neutralRotMat = isValidRotationMatrix(snapshot.neutralRotMat)
    ? snapshot.neutralRotMat
    : null;
  const shared = {
    calibrationMode: snapshot.calibrationMode,
    isCalibrated: true,
    centerEarMedian: snapshot.centerEarMedian,
    centerEarMadScaled: snapshot.centerEarMadScaled,
    temporalBlinksSampled: snapshot.temporalBlinksSampled,
    temporalWindowSec: snapshot.temporalWindowSec,
    sensitivityLevel: normalizeSensitivityLevel(snapshot.sensitivityLevel) ?? "STANDARD",
    neutralPitchDeg: snapshot.neutralPitchDeg,
    neutralYawDeg: snapshot.neutralYawDeg,
    calibrationIsMirrored: snapshot.calibrationIsMirrored ?? null,
    calibrationReliability: snapshot.calibrationReliability,
  };

  return {
    ...shared,
    ...measured,
    neutralRotMat: toJsonColumn(neutralRotMat),
    zoneBaselines: snapshot.zoneBaselines as Prisma.InputJsonValue,
    calibratedAt: new Date(),
    // The server computed the archived hash from this same content when the conflict was stored.
    contentHash:
      archivedHash ??
      computeCanonicalProfileHash({
        ...shared,
        ...measured,
        engineType,
        neutralRotMat,
        zoneBaselines: snapshot.zoneBaselines,
      }),
  };
}
