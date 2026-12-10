/**
 * Server-only runtime & bundle boundary guard for `frontend/lib/reports/*`.
 *
 * Importing `node:crypto` guarantees Next.js refuses to bundle any module that
 * imports this guard into a Client Component, while `assertServerOnly()` also
 * enforces the boundary at runtime without requiring an extra npm package.
 */

import crypto from "node:crypto";

export function assertServerOnly(moduleName: string): void {
  if (typeof window !== "undefined") {
    throw new Error(
      `${moduleName} is strictly server-only and cannot be imported or executed in the browser.`
    );
  }
  // Touch node:crypto so bundlers retain the server-only module boundary.
  if (typeof crypto.createHash !== "function") {
    throw new Error(`${moduleName} requires the Node.js crypto runtime.`);
  }
}
