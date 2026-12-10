/**
 * DriveGuard — Trusted Client IP Extraction for Serverless Rate Limiting.
 *
 * Security rationale (anti-spoofing):
 * - NEVER read the first (leftmost) entry of `x-forwarded-for`: any HTTP client
 *   can send `X-Forwarded-For: 1.2.3.4` to forge arbitrary leftmost entries and
 *   reset IP-based rate limits on every request.
 * - On Vercel, the Edge Network overwrites `x-vercel-forwarded-for` and sets
 *   `x-real-ip` directly from the client's network peer address (unless Verified
 *   Proxy is explicitly configured). Preferring those platform-injected headers
 *   ensures client-supplied `x-forwarded-for` headers are ignored completely.
 * - When falling back to `x-forwarded-for` (e.g., behind a single trusted reverse
 *   proxy outside Vercel), read the LAST (rightmost) non-empty comma-separated
 *   value appended by the trusted edge proxy, never the client-controlled prefix.
 */

import { assertServerOnly } from "./server-guard";

assertServerOnly("lib/reports/client-ip");

export interface HeaderGetter {
  get(name: string): string | null;
}

function lastNonEmptyCommaEntry(raw: string | null): string | null {
  if (!raw) return null;
  const parts = raw
    .split(",")
    .map((segment) => segment.trim())
    .filter((segment) => segment.length > 0);
  if (parts.length === 0) return null;
  return parts[parts.length - 1];
}

export function extractTrustedClientIp(hdrs: HeaderGetter): string {
  // 1. Platform-provided client IP on Vercel Edge (overwritten at edge; not client-spoofable)
  const vercelForwarded = lastNonEmptyCommaEntry(hdrs.get("x-vercel-forwarded-for"));
  if (vercelForwarded) return vercelForwarded;

  // 2. Platform-provided single client IP header (set directly by Vercel Edge / nginx)
  const realIp = hdrs.get("x-real-ip")?.trim();
  if (realIp) return realIp;

  // 3. Fallback: rightmost (proxy-appended) entry in x-forwarded-for — never the spoofable first entry
  const lastXff = lastNonEmptyCommaEntry(hdrs.get("x-forwarded-for"));
  if (lastXff) return lastXff;

  return "unknown";
}
