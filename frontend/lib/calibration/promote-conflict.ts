/**
 * DriveGuard — makes an archived, conflicting calibration the active one.
 *
 * Runs inside one transaction with the profile row locked. The profile being replaced is archived
 * first, so choosing the other calibration never loses data.
 */

import crypto from "crypto";
import type { DriverProfile, Prisma } from "@prisma/client";
import { validateCalibrationBiometrics } from "./profile-hash";
import { buildPromotedProfileRecord } from "./profile-record";
import { parsePromotableSnapshot, type PromoteRequest } from "./promote-payload";
import { toSnapshot } from "./save-profile";

interface LockedDriverProfileRow {
  id: string;
  profileVersion: number;
}

export type PromoteOutcome =
  | { kind: "NOT_FOUND" | "INVALID" | "ALREADY_RESOLVED"; error: string }
  | { kind: "STALE_VERSION"; currentServerVersion: number }
  | { kind: "PROMOTED"; profile: DriverProfile };

export async function promoteConflict(
  tx: Prisma.TransactionClient,
  userId: string,
  { conflictHistoryId, expectedServerVersion }: PromoteRequest
): Promise<PromoteOutcome> {
  const conflict = await tx.driverProfileHistory.findUnique({ where: { id: conflictHistoryId } });
  if (!conflict || conflict.userId !== userId) {
    return { kind: "NOT_FOUND", error: "Conflict history record not found" };
  }
  if (conflict.archiveReason !== "CONFLICT_PENDING_REVIEW") {
    return {
      kind: "ALREADY_RESOLVED",
      error: "This calibration conflict has already been resolved.",
    };
  }

  const [locked] = await tx.$queryRaw<LockedDriverProfileRow[]>`
    SELECT id, "profileVersion"
    FROM public.driver_profiles
    WHERE "userId" = ${userId}
      AND "engineType" = ${conflict.engineType}::public."EngineType"
    LIMIT 1
    FOR UPDATE
  `;
  if (!locked) return { kind: "NOT_FOUND", error: "Active driver profile not found" };
  if (locked.profileVersion !== expectedServerVersion) {
    return { kind: "STALE_VERSION", currentServerVersion: locked.profileVersion };
  }

  const snapshot = parsePromotableSnapshot(conflict.snapshot);
  if (!snapshot.ok) return { kind: "INVALID", error: snapshot.error };
  const validation = validateCalibrationBiometrics({
    centerEarMedian: snapshot.value.centerEarMedian,
    calibrationReliability: snapshot.value.calibrationReliability,
    zoneBaselines: snapshot.value.zoneBaselines,
  });
  if (!validation.valid) {
    return { kind: "INVALID", error: validation.error ?? "Invalid snapshot biometrics" };
  }

  const active = await tx.driverProfile.findUniqueOrThrow({ where: { id: locked.id } });
  await tx.driverProfileHistory.create({
    data: {
      driverProfileId: active.id,
      userId,
      engineType: active.engineType,
      profileVersion: active.profileVersion,
      profileUuid: active.profileUuid,
      contentHash: active.contentHash,
      snapshot: toSnapshot(active),
      clientCalibratedAt: active.calibratedAt,
      archiveReason: "SUPERSEDED_BY_CONFLICT_PROMOTION",
    },
  });

  const profile = await tx.driverProfile.update({
    where: { id: active.id },
    data: {
      ...buildPromotedProfileRecord(conflict.engineType, snapshot.value, conflict.contentHash),
      profileVersion: active.profileVersion + 1,
      profileUuid: crypto.randomUUID(),
    },
  });
  // Closed so the same conflict cannot be promoted twice.
  await tx.driverProfileHistory.update({
    where: { id: conflict.id },
    data: { archiveReason: "PROMOTED_BY_USER" },
  });
  return { kind: "PROMOTED", profile };
}
