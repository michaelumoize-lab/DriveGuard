/**
 * DriveGuard — request and snapshot contracts for POST /api/calibration/promote.
 *
 * Pure (no Prisma / Next imports) so it can be unit tested. A snapshot that lacks a required
 * measurement is rejected: filling the gap from another profile would mix two calibrations.
 */

import { z } from "zod";

const finite = (min: number, max: number) => z.number().finite().min(min).max(max);
const measuredOrNull = (min: number, max: number) => finite(min, max).nullish();

const VERSION_ERROR = "expectedServerVersion must be a positive integer";
const CONFLICT_ID_ERROR = "conflictHistoryId is required";

export const promoteRequestSchema = z.object(
  {
    conflictHistoryId: z
      .string({ error: CONFLICT_ID_ERROR })
      .trim()
      .min(1, { error: CONFLICT_ID_ERROR }),
    expectedServerVersion: z
      .number({ error: VERSION_ERROR })
      .int({ error: VERSION_ERROR })
      .min(1, { error: VERSION_ERROR }),
  },
  { error: "Request body must be a JSON object" }
);

export type PromoteRequest = z.infer<typeof promoteRequestSchema>;

export const promotableSnapshotSchema = z.looseObject({
  calibrationMode: z.string().min(1).max(64),
  sensitivityLevel: z.string().max(32),
  centerEarMedian: z.number().finite().gt(0).max(1),
  centerEarMadScaled: finite(0, 0.5),
  blinkDurationMedianMs: measuredOrNull(0, 5000),
  blinkDurationMadMs: measuredOrNull(0, 5000),
  blinkRcrMedian: measuredOrNull(0, 50),
  blinkRcrMad: measuredOrNull(0, 50),
  blinkFreqMedianPerMin: measuredOrNull(0, 200),
  blinkFreqMadPerMin: measuredOrNull(0, 200),
  baselinePerclosPct: measuredOrNull(0, 100),
  blinkAmplitudeMedian: measuredOrNull(0, 1),
  temporalBlinksSampled: z.number().int().min(0).max(100000),
  temporalWindowSec: finite(0, 3600),
  neutralPitchDeg: finite(-90, 90),
  neutralYawDeg: finite(-90, 90),
  neutralRotMat: z.unknown().optional(),
  calibrationIsMirrored: z.boolean().nullish(),
  calibrationReliability: finite(0, 1),
  zoneBaselines: z.record(z.string(), z.unknown()),
});

export type PromotableSnapshot = z.infer<typeof promotableSnapshotSchema>;

export type ParseResult<T> = { ok: true; value: T } | { ok: false; error: string };

export function parsePromoteRequest(body: unknown): ParseResult<PromoteRequest> {
  const parsed = promoteRequestSchema.safeParse(body);
  if (parsed.success) return { ok: true, value: parsed.data };
  return { ok: false, error: parsed.error.issues[0]?.message ?? "Invalid request" };
}

export function parsePromotableSnapshot(snapshot: unknown): ParseResult<PromotableSnapshot> {
  const parsed = promotableSnapshotSchema.safeParse(snapshot);
  if (parsed.success) return { ok: true, value: parsed.data };
  const field = parsed.error.issues[0]?.path.join(".") || "snapshot";
  return { ok: false, error: `Archived calibration is incomplete or invalid: ${field}` };
}
