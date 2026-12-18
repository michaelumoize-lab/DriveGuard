/**
 * DriveGuard — Request contract for POST /api/calibration/save.
 *
 * Pure (no Prisma / Next imports) so it can be unit tested. The route still runs the
 * biometric feasibility checks in `validateCalibrationBiometrics` after this parse.
 *
 * Rules:
 * - `engineType` is required: a payload that does not say which engine produced it could
 *   otherwise overwrite the wrong (PYTHON) profile. Both real clients always send it.
 * - Every value that is sent must be the right type and physically plausible. A wrong type or
 *   NaN is rejected, never coerced with Number(), so it can no longer reach the database.
 * - `centerEarMedian` is required: it is the measurement every eye threshold derives from.
 * - The temporal summary fields (blink duration / rate / RCR, baseline PERCLOS, blink amplitude,
 *   window) may be omitted. The database columns are NOT NULL, so omitted values are stored with
 *   the population defaults below, and the route records their names in
 *   `zoneBaselines._temporalBaseline.defaultedFields` so a default is never mistaken for a
 *   measurement. None of these fields drive a live decision except blink amplitude, which the
 *   runtime only uses when `temporalBlinksSampled` is at least the measured-amplitude minimum.
 *   Hence the guard below: sampled blinks without a sent amplitude are rejected.
 */

import { z } from "zod";

/** Population defaults for omitted, unmeasured temporal fields (unchanged from the previous route). */
export const UNMEASURED_TEMPORAL_DEFAULTS = {
  centerEarMadScaled: 0.018,
  blinkDurationMedianMs: 235.0,
  blinkDurationMadMs: 40.0,
  blinkRcrMedian: 0.95,
  blinkRcrMad: 0.18,
  blinkFreqMedianPerMin: 16.0,
  blinkFreqMadPerMin: 4.5,
  baselinePerclosPct: 3.5,
  blinkAmplitudeMedian: 0.14,
  temporalBlinksSampled: 0,
  temporalWindowSec: 120.0,
} as const;

export type DefaultableField = keyof typeof UNMEASURED_TEMPORAL_DEFAULTS;

/** A finite number in [min, max]; `null` is treated the same as omitted. */
const bounded = (min: number, max: number) => z.number().finite().min(min).max(max).nullish();

const engineTypeSchema = z
  .string({ error: "engineType is required: 'BROWSER' or 'PYTHON'" })
  .transform((s) => s.trim().toUpperCase())
  .pipe(z.enum(["BROWSER", "PYTHON"], { error: "Invalid engineType: must be 'BROWSER' or 'PYTHON'" }));

export const calibrationSavePayloadSchema = z
  .looseObject({
    engineType: engineTypeSchema,
    profileUuid: z.string().nullish(),
    baseServerVersion: z.number().int().min(0).nullish(),
    clientCalibratedAt: z.union([z.string(), z.number()]).nullish(),
    isCalibrated: z.boolean().nullish(),
    calibrationMode: z.string().min(1).max(64).nullish(),
    sensitivityLevel: z.string().max(32).nullish(),

    centerEarMedian: z.number({ error: "centerEarMedian is required" }).finite().gt(0).max(1),
    centerEarMadScaled: bounded(0, 0.5),
    blinkDurationMedianMs: bounded(0, 5000),
    blinkDurationMadMs: bounded(0, 5000),
    blinkRcrMedian: bounded(0, 50),
    blinkRcrMad: bounded(0, 50),
    blinkFreqMedianPerMin: bounded(0, 200),
    blinkFreqMadPerMin: bounded(0, 200),
    baselinePerclosPct: bounded(0, 100),
    blinkAmplitudeMedian: bounded(0, 1),
    temporalBlinksSampled: z.number().int().min(0).max(100000).nullish(),
    temporalWindowSec: bounded(0, 3600),

    neutralPitchDeg: bounded(-90, 90),
    neutralYawDeg: bounded(-90, 90),
    neutralRotMat: z.unknown().optional(),
    calibrationIsMirrored: z.boolean().nullish(),
    calibrationReliability: bounded(0, 1),
    zoneBaselines: z.record(z.string(), z.unknown()).nullish(),
  })
  .superRefine((p, ctx) => {
    if ((p.temporalBlinksSampled ?? 0) > 0 && (p.blinkAmplitudeMedian ?? null) === null) {
      ctx.addIssue({
        code: "custom",
        path: ["blinkAmplitudeMedian"],
        message:
          "blinkAmplitudeMedian is required when temporalBlinksSampled > 0 (a default amplitude would be used as a measurement).",
      });
    }
  });

export type CalibrationSavePayload = z.infer<typeof calibrationSavePayloadSchema>;

export interface ParsedCalibrationSave {
  payload: CalibrationSavePayload;
  /** Temporal values with defaults applied for anything omitted. */
  temporal: Record<DefaultableField, number>;
  /** Names of the fields that were omitted and filled with population defaults. */
  defaultedFields: DefaultableField[];
}

export type CalibrationSaveParseResult =
  | { ok: true; value: ParsedCalibrationSave }
  | { ok: false; error: string };

export function parseCalibrationSavePayload(body: unknown): CalibrationSaveParseResult {
  const parsed = calibrationSavePayloadSchema.safeParse(body);
  if (!parsed.success) {
    const issue = parsed.error.issues[0];
    const field = issue?.path?.length ? issue.path.join(".") : "payload";
    return { ok: false, error: `Invalid calibration payload: ${field}: ${issue?.message ?? "invalid"}` };
  }
  const payload = parsed.data;
  const temporal = {} as Record<DefaultableField, number>;
  const defaultedFields: DefaultableField[] = [];
  for (const key of Object.keys(UNMEASURED_TEMPORAL_DEFAULTS) as DefaultableField[]) {
    const sent = payload[key];
    if (sent === undefined || sent === null) {
      temporal[key] = UNMEASURED_TEMPORAL_DEFAULTS[key];
      defaultedFields.push(key);
    } else {
      temporal[key] = sent;
    }
  }
  return { ok: true, value: { payload, temporal, defaultedFields } };
}
