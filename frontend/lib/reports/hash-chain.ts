/**
 * DriveGuard — SHA-256 Hash Chain Builder & Verifier for Verifiable Session Reports.
 *
 * Server-only module.
 *
 * Chain specification (schemaVersion 1):
 *   H0 = SHA256("DG-REPORT-v1|" + canonicalizeSummary(summary))
 *   Hn = SHA256(H(n-1) + "|" + canonicalizeAlert(alert_n))
 * where alerts are ordered deterministically by `timestampMs` ascending, then `id` ascending.
 *
 * Honesty note: This hash chain proves that the sealed session summary and alert
 * records have NOT been altered, deleted, inserted, or reordered AFTER sealing.
 * It does NOT prove the physical truth of sensor inputs prior to sealing.
 */

import crypto from "node:crypto";
import { assertServerOnly } from "./server-guard";
import {
  canonicalizeAlert,
  canonicalizeSummary,
  type CanonicalAlertInput,
  type ReportSummarySnapshot,
} from "./canonical";

assertServerOnly("lib/reports/hash-chain");

export const REPORT_CHAIN_DOMAIN_PREFIX = "DG-REPORT-v1";

export interface ChainAlertInput extends CanonicalAlertInput {
  id: string;
}

export interface HashChainEntry {
  index: number;
  alertId: string;
  hash: string;
}

export interface HashChainResult {
  initialHash: string;
  finalHash: string;
  shortCode: string;
  entries: HashChainEntry[];
  alertCount: number;
}

export interface VerifyChainResult {
  valid: boolean;
  computedFinalHash: string;
  expectedFinalHash: string;
  initialHash: string;
  alertCount: number;
}

function sha256Hex(input: string): string {
  return crypto.createHash("sha256").update(Buffer.from(input, "utf8")).digest("hex");
}

function compareAlertsDeterministic(a: ChainAlertInput, b: ChainAlertInput): number {
  if (a.timestampMs !== b.timestampMs) {
    return a.timestampMs - b.timestampMs;
  }
  const idA = String(a.id);
  const idB = String(b.id);
  return idA < idB ? -1 : idA > idB ? 1 : 0;
}

/**
 * Format the first 8 hex characters of a SHA-256 hash as `xxxx-xxxx`.
 */
export function formatShortCode(finalHash: string): string {
  const clean = String(finalHash || "")
    .trim()
    .toLowerCase();
  if (!/^[0-9a-f]{64}$/.test(clean)) {
    throw new Error("Invalid SHA-256 hex digest for shortCode formatting.");
  }
  return `${clean.slice(0, 4)}-${clean.slice(4, 8)}`;
}

/**
 * Build a deterministic SHA-256 hash chain over a session summary and its alerts.
 */
export function buildChain(
  summary: ReportSummarySnapshot,
  alerts: readonly ChainAlertInput[]
): HashChainResult {
  const orderedAlerts = [...alerts].sort(compareAlertsDeterministic);
  const initialHash = sha256Hex(`${REPORT_CHAIN_DOMAIN_PREFIX}|${canonicalizeSummary(summary)}`);

  let currentHash = initialHash;
  const entries: HashChainEntry[] = [];

  for (let i = 0; i < orderedAlerts.length; i++) {
    const alert = orderedAlerts[i];
    currentHash = sha256Hex(`${currentHash}|${canonicalizeAlert(alert)}`);
    entries.push({
      index: i + 1,
      alertId: alert.id,
      hash: currentHash,
    });
  }

  return {
    initialHash,
    finalHash: currentHash,
    shortCode: formatShortCode(currentHash),
    entries,
    alertCount: orderedAlerts.length,
  };
}

/**
 * Recompute the hash chain over current database summary + alerts and compare
 * against `expectedFinalHash` in constant time.
 */
export function verifyChain(
  summary: ReportSummarySnapshot,
  alerts: readonly ChainAlertInput[],
  expectedFinalHash: string
): VerifyChainResult {
  const normalizedExpected = String(expectedFinalHash || "")
    .trim()
    .toLowerCase();
  const rebuilt = buildChain(summary, alerts);

  if (!/^[0-9a-f]{64}$/.test(normalizedExpected)) {
    return {
      valid: false,
      computedFinalHash: rebuilt.finalHash,
      expectedFinalHash: normalizedExpected,
      initialHash: rebuilt.initialHash,
      alertCount: rebuilt.alertCount,
    };
  }

  const computedBuf = Buffer.from(rebuilt.finalHash, "utf8");
  const expectedBuf = Buffer.from(normalizedExpected, "utf8");
  const matches =
    computedBuf.length === expectedBuf.length && crypto.timingSafeEqual(computedBuf, expectedBuf);

  return {
    valid: matches,
    computedFinalHash: rebuilt.finalHash,
    expectedFinalHash: normalizedExpected,
    initialHash: rebuilt.initialHash,
    alertCount: rebuilt.alertCount,
  };
}
