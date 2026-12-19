/**
 * DriveGuard — Ed25519 Report Signing, Signature Verification, Token & IP Hashing.
 *
 * Server-only module using Node.js built-in `node:crypto` (zero external packages).
 *
 * Environment variables (fail closed when missing or invalid):
 * - `REPORT_SIGNING_PRIVATE_KEY`: PKCS#8 Ed25519 private key in PEM format
 *   (literal `\n` escape sequences are normalized automatically for `.env` / Vercel).
 * - `REPORT_SIGNING_KEY_ID`: Non-empty key identifier (e.g. `dg-ed25519-2026-01`).
 * - `REPORT_IP_SALT`: Server-side secret salt for hashing verifier IP addresses.
 *
 * Honesty note: An Ed25519 signature over `finalHash` proves the report was sealed
 * by this server and has not been altered since sealing. It does NOT certify
 * forensic truth of the original camera/sensor observations prior to sealing.
 */

import crypto from "node:crypto";
import { assertServerOnly } from "./server-guard";

assertServerOnly("lib/reports/sign");

export class ReportSigningConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ReportSigningConfigError";
  }
}

export interface SigningKeyMaterial {
  keyId: string;
  privateKey: crypto.KeyObject;
  publicKey: crypto.KeyObject;
  publicKeyPem: string;
}

export interface SignedHashResult {
  signature: string;
  keyId: string;
  algorithm: "Ed25519";
}

export interface PublicKeyInfo {
  keyId: string;
  publicKeyPem: string;
}

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;
const ED25519_SIGNATURE_BYTES = 64;

export function normalizePem(rawPem: string): string {
  return rawPem.replace(/\\n/g, "\n").trim();
}

function loadPrivateKeyObject(rawPem: string | undefined): crypto.KeyObject {
  if (!rawPem || !rawPem.trim()) {
    throw new ReportSigningConfigError(
      "REPORT_SIGNING_PRIVATE_KEY environment variable is missing. Run `npx tsx scripts/generate-report-signing-key.ts` to generate an Ed25519 keypair."
    );
  }
  const pem = normalizePem(rawPem);
  let keyObj: crypto.KeyObject;
  try {
    keyObj = crypto.createPrivateKey({ key: pem, format: "pem" });
  } catch (err) {
    throw new ReportSigningConfigError(
      `REPORT_SIGNING_PRIVATE_KEY is not a valid PEM private key: ${err instanceof Error ? err.message : String(err)}`
    );
  }
  if (keyObj.asymmetricKeyType !== "ed25519") {
    throw new ReportSigningConfigError(
      `REPORT_SIGNING_PRIVATE_KEY must be an Ed25519 key, received '${String(keyObj.asymmetricKeyType)}'.`
    );
  }
  return keyObj;
}

function loadPublicKeyObject(rawPem: string): crypto.KeyObject {
  const pem = normalizePem(rawPem);
  const keyObj = crypto.createPublicKey({ key: pem, format: "pem" });
  if (keyObj.asymmetricKeyType !== "ed25519") {
    throw new ReportSigningConfigError(
      `Public key must be an Ed25519 key, received '${String(keyObj.asymmetricKeyType)}'.`
    );
  }
  return keyObj;
}

/**
 * Load and validate Ed25519 signing material from environment variables.
 * Strictly fails closed with `ReportSigningConfigError` if any required value is absent.
 */
export function getSigningKeyMaterial(options?: {
  privateKeyPem?: string;
  keyId?: string;
}): SigningKeyMaterial {
  const keyId = (options?.keyId ?? process.env.REPORT_SIGNING_KEY_ID ?? "").trim();
  if (!keyId) {
    throw new ReportSigningConfigError(
      "REPORT_SIGNING_KEY_ID environment variable is missing. Set a non-empty key identifier in your environment."
    );
  }

  const privateKey = loadPrivateKeyObject(
    options?.privateKeyPem ?? process.env.REPORT_SIGNING_PRIVATE_KEY
  );
  const publicKey = crypto.createPublicKey(privateKey);
  const publicKeyPem = String(publicKey.export({ type: "spki", format: "pem" })).trim();

  return {
    keyId,
    privateKey,
    publicKey,
    publicKeyPem,
  };
}

/**
 * Return the active Ed25519 public key PEM and keyId for external verification.
 */
export function getPublicKeyInfo(options?: {
  privateKeyPem?: string;
  keyId?: string;
}): PublicKeyInfo {
  const material = getSigningKeyMaterial(options);
  return {
    keyId: material.keyId,
    publicKeyPem: material.publicKeyPem,
  };
}

/**
 * Sign a 64-character SHA-256 hex digest using Ed25519 and return a base64url signature.
 */
export function signHash(
  finalHash: string,
  options?: { privateKeyPem?: string; keyId?: string }
): SignedHashResult {
  const normalizedHash = String(finalHash || "")
    .trim()
    .toLowerCase();
  if (!SHA256_HEX_RE.test(normalizedHash)) {
    throw new Error("signHash requires a valid 64-character SHA-256 hex digest.");
  }

  const material = getSigningKeyMaterial(options);
  const signatureBytes = crypto.sign(
    null,
    Buffer.from(normalizedHash, "utf8"),
    material.privateKey
  );

  return {
    signature: signatureBytes.toString("base64url"),
    keyId: material.keyId,
    algorithm: "Ed25519",
  };
}

/**
 * Verify a base64url Ed25519 signature over a 64-character SHA-256 hex digest.
 * Fails closed (returns `false`) on any malformed key, signature, hash, or keyId mismatch.
 */
export function verifySignature(
  finalHash: string,
  signature: string,
  options?: {
    publicKeyPem?: string;
    privateKeyPem?: string;
    keyId?: string;
    reportKeyId?: string;
  }
): boolean {
  const normalizedHash = String(finalHash || "")
    .trim()
    .toLowerCase();
  if (!SHA256_HEX_RE.test(normalizedHash)) {
    return false;
  }

  const trimmedSig = String(signature || "").trim();
  if (!trimmedSig || !/^[A-Za-z0-9_-]+$/.test(trimmedSig)) {
    return false;
  }

  const sigBuf = Buffer.from(trimmedSig, "base64url");
  if (sigBuf.length !== ED25519_SIGNATURE_BYTES) {
    return false;
  }

  try {
    let publicKey: crypto.KeyObject;
    if (options?.publicKeyPem) {
      publicKey = loadPublicKeyObject(options.publicKeyPem);
    } else {
      const material = getSigningKeyMaterial({
        privateKeyPem: options?.privateKeyPem,
        keyId: options?.keyId,
      });
      if (options?.reportKeyId && options.reportKeyId !== material.keyId) {
        return false;
      }
      publicKey = material.publicKey;
    }

    return crypto.verify(null, Buffer.from(normalizedHash, "utf8"), publicKey, sigBuf);
  } catch {
    return false;
  }
}

/**
 * Generate a 256-bit cryptographically random URL-safe verification token (base64url).
 */
export function generateVerifyToken(): string {
  return crypto.randomBytes(32).toString("base64url");
}

/**
 * Compute a salted SHA-256 hash of a client IP address so raw IPs are never stored.
 * Strictly fails closed if `REPORT_IP_SALT` is not configured.
 */
export function hashIpAddress(ip: string, saltOverride?: string): string {
  const salt = (saltOverride ?? process.env.REPORT_IP_SALT ?? "").trim();
  if (!salt) {
    throw new ReportSigningConfigError(
      "REPORT_IP_SALT environment variable is missing. Set a random 32-byte salt in your environment."
    );
  }
  const normalizedIp =
    String(ip || "unknown")
      .trim()
      .toLowerCase() || "unknown";
  return crypto
    .createHash("sha256")
    .update(Buffer.from(`${salt}|${normalizedIp}`, "utf8"))
    .digest("hex");
}
