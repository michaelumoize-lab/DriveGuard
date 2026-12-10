/**
 * Retention maintenance helper for `report_verifications`.
 *
 * Because every scan on `/verify/[token]` inserts an audit & rate-limit row into
 * `report_verifications`, older rows should be pruned periodically (default: 90 days)
 * to keep storage bounded. Deleting old verification logs never affects any
 * `SessionReport` record or its hash-chain / Ed25519 integrity.
 */

import { assertServerOnly } from "./server-guard";

assertServerOnly("lib/reports/retention");

export const DEFAULT_VERIFICATION_RETENTION_DAYS = 90;

export interface VerificationPruneClient {
  reportVerification: {
    deleteMany(args: { where: { createdAt: { lt: Date } } }): Promise<{ count: number }>;
  };
}

export async function pruneOldReportVerifications(
  client: VerificationPruneClient,
  retentionDays: number = DEFAULT_VERIFICATION_RETENTION_DAYS,
  now: Date = new Date()
): Promise<{ deletedCount: number; cutoff: Date }> {
  const safeDays = Math.max(1, Math.floor(retentionDays));
  const cutoff = new Date(now.getTime() - safeDays * 24 * 60 * 60 * 1000);
  const res = await client.reportVerification.deleteMany({
    where: { createdAt: { lt: cutoff } },
  });
  return { deletedCount: res.count, cutoff };
}
