-- Rollback of prisma/migrations/20261219000000_nullable_blink_baseline.
-- Run only after the previous application version is deployed again. No row is deleted: NULL
-- values get the population averages that version expects, then the old constraints return.
-- Afterwards run: npx prisma migrate resolve --rolled-back 20261219000000_nullable_blink_baseline

BEGIN;

UPDATE public."driver_profiles" SET
  "blinkDurationMedianMs" = COALESCE("blinkDurationMedianMs", 235.0),
  "blinkDurationMadMs"    = COALESCE("blinkDurationMadMs", 40.0),
  "blinkRcrMedian"        = COALESCE("blinkRcrMedian", 0.95),
  "blinkRcrMad"           = COALESCE("blinkRcrMad", 0.18),
  "blinkFreqMedianPerMin" = COALESCE("blinkFreqMedianPerMin", 16.0),
  "blinkFreqMadPerMin"    = COALESCE("blinkFreqMadPerMin", 4.5),
  "baselinePerclosPct"    = COALESCE("baselinePerclosPct", 3.5),
  "blinkAmplitudeMedian"  = COALESCE("blinkAmplitudeMedian", 0.14);

ALTER TABLE public."driver_profiles"
  ALTER COLUMN "blinkDurationMedianMs" SET DEFAULT 260.0,
  ALTER COLUMN "blinkDurationMedianMs" SET NOT NULL,
  ALTER COLUMN "blinkDurationMadMs" SET DEFAULT 45.0,
  ALTER COLUMN "blinkDurationMadMs" SET NOT NULL,
  ALTER COLUMN "blinkRcrMedian" SET DEFAULT 1.15,
  ALTER COLUMN "blinkRcrMedian" SET NOT NULL,
  ALTER COLUMN "blinkRcrMad" SET DEFAULT 0.20,
  ALTER COLUMN "blinkRcrMad" SET NOT NULL,
  ALTER COLUMN "blinkFreqMedianPerMin" SET DEFAULT 16.0,
  ALTER COLUMN "blinkFreqMedianPerMin" SET NOT NULL,
  ALTER COLUMN "blinkFreqMadPerMin" SET DEFAULT 4.5,
  ALTER COLUMN "blinkFreqMadPerMin" SET NOT NULL,
  ALTER COLUMN "baselinePerclosPct" SET DEFAULT 3.5,
  ALTER COLUMN "baselinePerclosPct" SET NOT NULL,
  ALTER COLUMN "blinkAmplitudeMedian" SET DEFAULT 0.14,
  ALTER COLUMN "blinkAmplitudeMedian" SET NOT NULL;

COMMIT;
