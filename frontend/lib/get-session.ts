import { headers } from "next/headers";
import { isAPIError } from "better-auth/api";
import { auth } from "./auth";

export type ServerSessionResult = Awaited<ReturnType<typeof auth.api.getSession>>;

/**
 * The session could not be checked (for example the database is unreachable). This is not the
 * same as "signed out": callers must not answer 401 or send the user to the sign-in page, because
 * clients treat 401 as "sign in again" and stop syncing. Route handlers turn it into a 5xx, which
 * the offline queues retry; pages show their error boundary.
 */
export class AuthUnavailableError extends Error {
  constructor(cause: unknown) {
    super("Session check failed: the authentication service or database is unavailable.", {
      cause,
    });
    this.name = "AuthUnavailableError";
  }
}

let getServerSessionMock: (() => Promise<ServerSessionResult | null>) | null = null;

export function __setGetServerSessionMock(
  mockFn: (() => Promise<ServerSessionResult | null>) | null
) {
  if (process.env.NODE_ENV === "production") {
    throw new Error("__setGetServerSessionMock cannot be used in production");
  }
  getServerSessionMock = mockFn;
}

/**
 * What a failed `auth.api.getSession` call means.
 * - `SIGNED_OUT`: Better Auth refused the session itself (401, e.g. it was deleted mid-refresh).
 * - `RETHROW`: a Next.js control-flow signal that must propagate untouched.
 * - `UNAVAILABLE`: anything else, such as a database error (Better Auth wraps those as 500).
 */
export function classifySessionLookupError(
  error: unknown
): "SIGNED_OUT" | "RETHROW" | "UNAVAILABLE" {
  if (
    error &&
    typeof error === "object" &&
    "digest" in error &&
    (error as { digest?: string }).digest === "DYNAMIC_SERVER_USAGE"
  ) {
    return "RETHROW";
  }
  if (isAPIError(error) && error.statusCode === 401) {
    return "SIGNED_OUT";
  }
  return "UNAVAILABLE";
}

/**
 * The signed-in session, or `null` when nobody is signed in.
 * Throws `AuthUnavailableError` when the session cannot be checked; it never reports an outage as
 * "signed out".
 */
export async function getServerSession(
  customHeaders?: Headers
): Promise<ServerSessionResult | null> {
  if (getServerSessionMock && process.env.NODE_ENV !== "production") {
    return await getServerSessionMock();
  }

  let reqHeaders: Headers;
  try {
    reqHeaders = customHeaders ?? (await headers());
  } catch (error) {
    if (classifySessionLookupError(error) === "RETHROW") throw error;
    // Called outside a request (build time, scripts): there is no cookie, so nobody is signed in.
    if (error instanceof Error && error.message.includes("outside a request scope")) {
      return null;
    }
    throw error;
  }

  try {
    return await auth.api.getSession({ headers: reqHeaders });
  } catch (error) {
    const kind = classifySessionLookupError(error);
    if (kind === "RETHROW") throw error;
    if (kind === "SIGNED_OUT") return null;
    console.error("Session check failed (treated as unavailable, not signed out):", error);
    throw new AuthUnavailableError(error);
  }
}

/**
 * For public pages that only personalise their header: an outage shows them as signed out
 * instead of failing the whole page. Never use this to protect data.
 */
export async function getOptionalServerSession(): Promise<ServerSessionResult | null> {
  try {
    return await getServerSession();
  } catch (error) {
    if (error instanceof AuthUnavailableError) return null;
    throw error;
  }
}
