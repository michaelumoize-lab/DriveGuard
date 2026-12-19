import type { SensitivityLevel } from "@prisma/client";

export type { SensitivityLevel };

/** Parses a stored or submitted sensitivity level; `undefined` when it is missing or unknown. */
export function normalizeSensitivityLevel(raw?: string | null): SensitivityLevel | undefined {
  if (!raw) return undefined;
  const upper = raw.trim().toUpperCase();
  if (upper === "RELAXED" || upper === "STANDARD" || upper === "HIGH") {
    return upper as SensitivityLevel;
  }
  // Legacy enum compatibility: map deprecated HIGHWAY to STANDARD defensively
  if (upper === "HIGHWAY") {
    return "STANDARD";
  }
  return undefined;
}
