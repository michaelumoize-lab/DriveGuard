/**
 * DriveGuard — Ed25519 Report Signing Keypair & IP Salt Generator.
 *
 * Prints environment variable definitions for `.env.local` / Vercel to stdout.
 * NEVER writes private keys to tracked files on disk.
 *
 * Usage:
 *   cd frontend && npx tsx scripts/generate-report-signing-key.ts
 */

import crypto from "node:crypto";

function main(): void {
  const { privateKey, publicKey } = crypto.generateKeyPairSync("ed25519");

  const privatePem = String(
    privateKey.export({ type: "pkcs8", format: "pem" })
  ).trim();
  const publicPem = String(
    publicKey.export({ type: "spki", format: "pem" })
  ).trim();

  const dateStamp = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  const keySuffix = crypto.randomBytes(4).toString("hex");
  const keyId = `dg-ed25519-${dateStamp}-${keySuffix}`;
  const ipSalt = crypto.randomBytes(32).toString("hex");

  const escapedPrivatePem = privatePem.replace(/\n/g, "\\n");

  console.log("# ============================================================================");
  console.log("# DriveGuard Verifiable Session Reports — Copy into frontend/.env.local");
  console.log("# Keep REPORT_SIGNING_PRIVATE_KEY and REPORT_IP_SALT secret. Never commit them.");
  console.log("# ============================================================================\n");
  console.log(`REPORT_SIGNING_KEY_ID="${keyId}"`);
  console.log(`REPORT_SIGNING_PRIVATE_KEY="${escapedPrivatePem}"`);
  console.log(`REPORT_IP_SALT="${ipSalt}"`);
  console.log("\n# Corresponding Ed25519 Public Key (for external audit reference only):");
  console.log(publicPem);
}

main();
