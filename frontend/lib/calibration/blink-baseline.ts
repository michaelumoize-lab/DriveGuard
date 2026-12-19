/**
 * DriveGuard — separates measured blink values from population averages (audit C6).
 *
 * The engines carry a number for every blink field, using a population average when no blink was
 * seen. These helpers turn those averages into `null` before a value is stored or shown, so an
 * average is never presented as the driver's own measurement.
 *
 * Pure and safe to import from both server and client code.
 */

/** Blink summary of one calibration. `null` means "not measured". */
export interface BlinkBaseline {
  blinkDurationMedianMs: number | null;
  blinkDurationMadMs: number | null;
  blinkRcrMedian: number | null;
  blinkRcrMad: number | null;
  blinkFreqMedianPerMin: number | null;
  blinkFreqMadPerMin: number | null;
  baselinePerclosPct: number | null;
  blinkAmplitudeMedian: number | null;
}

export type BlinkBaselineField = keyof BlinkBaseline;

/** Population averages both engines use for a blink value they did not measure. */
export const POPULATION_BLINK_BASELINE = {
  blinkDurationMedianMs: 235.0,
  blinkDurationMadMs: 40.0,
  blinkRcrMedian: 0.95,
  blinkRcrMad: 0.18,
  blinkFreqMedianPerMin: 16.0,
  blinkFreqMadPerMin: 4.5,
  baselinePerclosPct: 3.5,
  blinkAmplitudeMedian: 0.14,
} as const satisfies Record<BlinkBaselineField, number>;

export const BLINK_BASELINE_FIELDS = Object.keys(
  POPULATION_BLINK_BASELINE
) as BlinkBaselineField[];

export type BlinkBaselineSource = Partial<Record<BlinkBaselineField, number | null>> & {
  temporalBlinksSampled?: number | null;
};

/**
 * Returns the blink baseline with every unmeasured value set to `null`.
 *
 * - No blinks sampled: nothing was measured. This includes resting PERCLOS, whose closed-eye line
 *   depends on the driver's blink amplitude.
 * - RCR (reopening-to-closing speed ratio) needs a velocity profile that the normal calibration
 *   does not record. Both engines then report exactly the population pair, so that pair is null.
 */
export function keepMeasuredBlinkBaseline(source: BlinkBaselineSource): BlinkBaseline {
  const hasBlinks = (source.temporalBlinksSampled ?? 0) > 0;
  const isPopulationRcr =
    source.blinkRcrMedian === POPULATION_BLINK_BASELINE.blinkRcrMedian &&
    source.blinkRcrMad === POPULATION_BLINK_BASELINE.blinkRcrMad;

  const measured = {} as BlinkBaseline;
  for (const field of BLINK_BASELINE_FIELDS) {
    measured[field] = hasBlinks ? (source[field] ?? null) : null;
  }
  if (isPopulationRcr) {
    measured.blinkRcrMedian = null;
    measured.blinkRcrMad = null;
  }
  return measured;
}
