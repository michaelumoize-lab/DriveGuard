/**
 * DriveGuard — stores a calibration under the server's version rules.
 *
 * Runs inside one transaction with the profile row locked. Every replaced version is archived
 * before it is changed, and a client that calibrated from an old version gets a conflict for the
 * user to resolve instead of overwriting newer data.
 */

import crypto from "crypto";
import type { DriverProfile, EngineType, Prisma } from "@prisma/client";
import type { buildSavedProfileRecord } from "./profile-record";

interface LockedDriverProfileRow {
  id: string;
  profileVersion: number;
  contentHash: string | null;
  isCalibrated: boolean;
}

export interface SaveProfileInput {
  userId: string;
  engineType: EngineType;
  /** Server version the client calibrated from; undefined when it has none. */
  baseServerVersion: number | undefined;
  clientCalibratedAt: Date;
  record: ReturnType<typeof buildSavedProfileRecord>;
}

export type SaveProfileOutcome =
  | { kind: "UNPROCESSABLE"; error: string }
  | { kind: "CONFLICT"; serverProfile: DriverProfile; conflictHistoryId: string }
  | { kind: "UNCHANGED" | "SYNCED"; profile: DriverProfile };

export function toSnapshot(profile: DriverProfile): Prisma.InputJsonValue {
  return JSON.parse(JSON.stringify(profile)) as Prisma.InputJsonValue;
}

export async function saveCalibrationProfile(
  tx: Prisma.TransactionClient,
  input: SaveProfileInput
): Promise<SaveProfileOutcome> {
  const { userId, engineType, record, baseServerVersion } = input;
  const [locked] = await tx.$queryRaw<LockedDriverProfileRow[]>`
    SELECT id, "profileVersion", "contentHash", "isCalibrated"
    FROM public.driver_profiles
    WHERE "userId" = ${userId}
      AND "engineType" = ${engineType}::public."EngineType"
    LIMIT 1
    FOR UPDATE
  `;

  if (!locked) return createFirstProfile(tx, input);

  if (locked.isCalibrated && !record.fields.isCalibrated) {
    return {
      kind: "UNPROCESSABLE",
      error: "Cannot overwrite an existing calibrated profile with an uncalibrated payload.",
    };
  }

  const existing = await tx.driverProfile.findUniqueOrThrow({ where: { id: locked.id } });

  // Same measurements sent again: nothing to store.
  if (locked.contentHash && locked.contentHash === record.contentHash) {
    return { kind: "UNCHANGED", profile: existing };
  }

  // Version numbers come from the server, so a wrong client clock cannot cause an overwrite.
  if (baseServerVersion !== undefined && baseServerVersion !== locked.profileVersion) {
    return archiveConflict(tx, input, existing, baseServerVersion);
  }

  return replaceProfile(tx, input, existing);
}

async function createFirstProfile(
  tx: Prisma.TransactionClient,
  { userId, engineType, record, clientCalibratedAt }: SaveProfileInput
): Promise<SaveProfileOutcome> {
  const created = await tx.driverProfile.create({
    data: {
      ...record.fields,
      userId,
      engineType,
      profileVersion: 1,
      profileUuid: crypto.randomUUID(),
    },
  });
  await tx.driverProfileHistory.create({
    data: {
      driverProfileId: created.id,
      userId,
      engineType,
      profileVersion: created.profileVersion,
      profileUuid: created.profileUuid,
      contentHash: created.contentHash,
      snapshot: toSnapshot(created),
      clientCalibratedAt,
      archiveReason: "INITIAL_CALIBRATION",
    },
  });
  return { kind: "SYNCED", profile: created };
}

async function archiveConflict(
  tx: Prisma.TransactionClient,
  { userId, engineType, record, clientCalibratedAt }: SaveProfileInput,
  serverProfile: DriverProfile,
  baseServerVersion: number
): Promise<SaveProfileOutcome> {
  const profileUuid = crypto.randomUUID();
  const snapshot = {
    ...record.fields,
    userId,
    engineType,
    baseServerVersion,
    profileUuid,
    neutralRotMat: record.neutralRotMat,
    calibratedAt: clientCalibratedAt.toISOString(),
  };
  const conflict = await tx.driverProfileHistory.create({
    data: {
      driverProfileId: serverProfile.id,
      userId,
      engineType,
      profileVersion: baseServerVersion,
      profileUuid,
      contentHash: record.contentHash,
      snapshot: snapshot as Prisma.InputJsonValue,
      clientCalibratedAt,
      archiveReason: "CONFLICT_PENDING_REVIEW",
    },
  });
  return { kind: "CONFLICT", serverProfile, conflictHistoryId: conflict.id };
}

async function replaceProfile(
  tx: Prisma.TransactionClient,
  { userId, engineType, record }: SaveProfileInput,
  existing: DriverProfile
): Promise<SaveProfileOutcome> {
  await tx.driverProfileHistory.create({
    data: {
      driverProfileId: existing.id,
      userId,
      engineType,
      profileVersion: existing.profileVersion,
      profileUuid: existing.profileUuid,
      contentHash: existing.contentHash,
      snapshot: toSnapshot(existing),
      clientCalibratedAt: existing.calibratedAt,
      archiveReason: "RECALIBRATION",
    },
  });
  const profile = await tx.driverProfile.update({
    where: { id: existing.id },
    data: {
      ...record.fields,
      profileVersion: existing.profileVersion + 1,
      profileUuid: crypto.randomUUID(),
    },
  });
  return { kind: "SYNCED", profile };
}
