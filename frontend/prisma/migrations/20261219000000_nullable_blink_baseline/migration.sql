-- Blink summary values that were never measured are stored as NULL instead of a population average.
-- Only relaxes constraints: no row is read, changed or deleted, and the previous application
-- version keeps working because it always writes a number to these columns.
-- Rollback: prisma/scripts/rollback_20261219_nullable_blink_baseline.sql

ALTER TABLE "driver_profiles"
  ALTER COLUMN "blinkDurationMedianMs" DROP NOT NULL,
  ALTER COLUMN "blinkDurationMedianMs" DROP DEFAULT,
  ALTER COLUMN "blinkDurationMadMs" DROP NOT NULL,
  ALTER COLUMN "blinkDurationMadMs" DROP DEFAULT,
  ALTER COLUMN "blinkRcrMedian" DROP NOT NULL,
  ALTER COLUMN "blinkRcrMedian" DROP DEFAULT,
  ALTER COLUMN "blinkRcrMad" DROP NOT NULL,
  ALTER COLUMN "blinkRcrMad" DROP DEFAULT,
  ALTER COLUMN "blinkFreqMedianPerMin" DROP NOT NULL,
  ALTER COLUMN "blinkFreqMedianPerMin" DROP DEFAULT,
  ALTER COLUMN "blinkFreqMadPerMin" DROP NOT NULL,
  ALTER COLUMN "blinkFreqMadPerMin" DROP DEFAULT,
  ALTER COLUMN "baselinePerclosPct" DROP NOT NULL,
  ALTER COLUMN "baselinePerclosPct" DROP DEFAULT,
  ALTER COLUMN "blinkAmplitudeMedian" DROP NOT NULL,
  ALTER COLUMN "blinkAmplitudeMedian" DROP DEFAULT;
