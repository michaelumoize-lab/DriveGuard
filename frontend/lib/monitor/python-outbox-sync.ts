/**
 * DriveGuard — Local Python AI Outbox Postman (Browser-Side Sync Bridge).
 *
 * Architecture:
 * - The local Python server (http://127.0.0.1:8000) is loopback-only and unauthenticated.
 * - Only the signed-in browser holds the Better Auth session cookie for Next.js routes.
 * - Therefore the browser acts as the "postman":
 *     1. Reads pending outbox rows strictly owned by `driverId` from local FastAPI.
 *     2. Uploads each session in strict causal order (`SESSION_START -> ALERT -> SESSION_END`)
 *        to Next.js `/api/sessions/start`, `/api/alerts/log`, and `/api/sessions/end`.
 *     3. Reports each HTTP outcome back to `POST /api/v1/local/outbox/result`.
 * - Uses `navigator.locks` (with an in-tab mutex fallback) so multiple open dashboard tabs
 *   never drain the outbox concurrently.
 * - Unclaimed/launcher sessions (unowned `driver_id`) are NEVER uploaded automatically;
 *   they are listed with minimal metadata (date, duration) and claimed ONLY after explicit
 *   user confirmation via `claimUnclaimedPythonSessions()`.
 */

import { LOCAL_FASTAPI_URL } from "@/lib/fastapi-url";
import { EXPECTED_USER_HEADER } from "@/lib/sessions/expected-user";

export const PYTHON_OUTBOX_LOCK_NAME = "driveguard-python-outbox-sync";
export const PYTHON_SESSION_STOPPED_EVENT = "driveguard:python-session-stopped";

const UNOWNED_DRIVER_IDS = new Set(["", "driver_default", "unclaimed"]);

export type PythonOutboxEntityType = "SESSION_START" | "ALERT" | "SESSION_END";

export interface PythonOutboxItem {
  id: number;
  entityType: PythonOutboxEntityType;
  entityId: string;
  sessionId: string;
  driverId: string;
  payload: Record<string, unknown>;
  attempts: number;
  lastError?: string | null;
  createdAt?: string;
  updatedAt?: string;
}

export interface UnclaimedPythonSession {
  sessionId: string;
  sessionCode: string;
  startedAt: string;
  endedAt: string | null;
  durationSeconds: number;
  status: string;
}

export type PythonOutboxSyncState =
  "idle" | "python_offline" | "synced" | "pending" | "auth_expired";

export interface PythonOutboxSyncResult {
  state: PythonOutboxSyncState;
  uploadedCount: number;
  droppedCount: number;
  failedCount: number;
  completedSessionsCount: number;
  remainingSessionCount: number;
  remainingItemCount: number;
  unclaimedSessions: UnclaimedPythonSession[];
  authExpired: boolean;
  lockContended: boolean;
}

export interface ClaimUnclaimedResult {
  claimedSessionIds: string[];
  skippedSessionIds: string[];
  claimedCount: number;
}

export interface SyncPythonOutboxOptions {
  driverId: string;
  localBaseUrl?: string;
  remoteBaseUrl?: string;
  batchLimit?: number;
  timeoutMs?: number;
  fetchFn?: typeof fetch;
  lockRunner?: <T>(fn: () => Promise<T>) => Promise<{ acquired: boolean; value?: T }>;
}

export function isValidSignedInDriverId(driverId: string | null | undefined): boolean {
  if (!driverId || typeof driverId !== "string") return false;
  return !UNOWNED_DRIVER_IDS.has(driverId.trim().toLowerCase());
}

export function notifyPythonSessionStopped(): void {
  if (typeof window === "undefined") return;
  try {
    window.dispatchEvent(new CustomEvent(PYTHON_SESSION_STOPPED_EVENT));
  } catch {
    // Ignore environments without CustomEvent support
  }
}

let inTabLockActive = false;

async function defaultLockRunner<T>(
  fn: () => Promise<T>
): Promise<{ acquired: boolean; value?: T }> {
  const nav =
    typeof navigator !== "undefined"
      ? (navigator as Navigator & {
          locks?: {
            request: <R>(
              name: string,
              options: { ifAvailable?: boolean; mode?: "exclusive" | "shared" },
              callback: (lock: unknown | null) => Promise<R>
            ) => Promise<R>;
          };
        })
      : undefined;

  if (nav?.locks && typeof nav.locks.request === "function") {
    return nav.locks.request(
      PYTHON_OUTBOX_LOCK_NAME,
      { ifAvailable: true, mode: "exclusive" },
      async (lock) => {
        if (!lock) {
          return { acquired: false };
        }
        const value = await fn();
        return { acquired: true, value };
      }
    );
  }

  if (inTabLockActive) {
    return { acquired: false };
  }
  inTabLockActive = true;
  try {
    const value = await fn();
    return { acquired: true, value };
  } finally {
    inTabLockActive = false;
  }
}

function isRetryableHttpStatus(status: number): boolean {
  return status === 401 || status === 408 || status === 429 || status >= 500;
}

async function fetchWithOptionalTimeout(
  fetchFn: typeof fetch,
  url: string,
  init: RequestInit,
  timeoutMs?: number
): Promise<Response> {
  if (!timeoutMs || timeoutMs <= 0 || typeof AbortController === "undefined") {
    return fetchFn(url, init);
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchFn(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function extractErrorCode(res: Response): Promise<string | undefined> {
  try {
    const body = await res.json();
    if (body && typeof body === "object") {
      if (typeof (body as { error?: unknown }).error === "string") {
        return (body as { error: string }).error;
      }
      if (typeof (body as { detail?: unknown }).detail === "string") {
        return (body as { detail: string }).detail;
      }
    }
  } catch {
    // Non-JSON error body
  }
  return undefined;
}

async function reportOutboxResultToLocal(
  fetchFn: typeof fetch,
  localBase: string,
  params: {
    entityType: PythonOutboxEntityType;
    entityId: string;
    httpStatus: number;
    error?: string;
  },
  timeoutMs?: number
): Promise<void> {
  try {
    await fetchWithOptionalTimeout(
      fetchFn,
      `${localBase}/api/v1/local/outbox/result`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entityType: params.entityType,
          entityId: params.entityId,
          httpStatus: params.httpStatus,
          ...(params.error ? { error: params.error } : {}),
        }),
      },
      timeoutMs
    );
  } catch {
    // Best-effort ack; item remains PENDING in SQLite and is idempotent on next pass
  }
}

function buildRemoteUploadRequest(
  item: PythonOutboxItem,
  remoteBase: string
): { url: string; body: Record<string, unknown> } | null {
  const p = item.payload ?? {};
  const clientSessionId =
    typeof p.clientSessionId === "string" && p.clientSessionId.trim().length > 0
      ? p.clientSessionId.trim()
      : item.sessionId;
  const sessionCode =
    typeof p.sessionCode === "string" && p.sessionCode.trim().length > 0
      ? p.sessionCode.trim()
      : undefined;

  if (item.entityType === "SESSION_START") {
    return {
      url: `${remoteBase}/api/sessions/start`,
      body: {
        clientSessionId,
        ...(sessionCode ? { sessionCode } : {}),
        engineType: "PYTHON",
        ...(p.startedAt ? { startedAt: p.startedAt } : {}),
      },
    };
  }

  if (item.entityType === "ALERT") {
    return {
      url: `${remoteBase}/api/alerts/log`,
      body: {
        eventId:
          typeof p.eventId === "string" && p.eventId.trim().length > 0
            ? p.eventId.trim()
            : item.entityId,
        clientSessionId,
        ...(sessionCode ? { sessionCode } : {}),
        severity: typeof p.severity === "string" ? p.severity : "WARNING",
        riskScore: typeof p.riskScore === "number" ? p.riskScore : 0.5,
        earValue: typeof p.earValue === "number" ? p.earValue : 0.2,
        perclosPct: typeof p.perclosPct === "number" ? p.perclosPct : 15.0,
        poseZone: typeof p.poseZone === "string" ? p.poseZone : "CENTER",
        reasons: Array.isArray(p.reasons) ? p.reasons : [],
        cascadeDecision: "GEOMETRIC_AUTHORITATIVE",
        timestampMs: typeof p.timestampMs === "number" ? p.timestampMs : Date.now(),
      },
    };
  }

  if (item.entityType === "SESSION_END") {
    return {
      url: `${remoteBase}/api/sessions/end`,
      body: {
        clientSessionId,
        ...(sessionCode ? { sessionCode } : {}),
        ...(p.finalizeToken ? { finalizeToken: p.finalizeToken } : {}),
        durationSeconds: p.durationSeconds ?? 0,
        totalFrames: p.totalFrames ?? 0,
        normalFramesCount: p.normalFramesCount ?? 0,
        averageFps: p.averageFps ?? 0,
        averageLatencyMs: p.averageLatencyMs ?? 0,
        averagePerclosPct: p.averagePerclosPct ?? 0,
        maxPerclosPct: p.maxPerclosPct ?? 0,
        totalBlinks: p.totalBlinks ?? 0,
        averageBlinkRate: p.averageBlinkRate ?? 0,
        warningAlertsCount: p.warningAlertsCount ?? 0,
        criticalAlertsCount: p.criticalAlertsCount ?? 0,
        mirrorSuppressions: p.mirrorSuppressions ?? 0,
        ...(p.attentionSeconds !== undefined ? { attentionSeconds: p.attentionSeconds } : {}),
        ...(p.warningSeconds !== undefined ? { warningSeconds: p.warningSeconds } : {}),
        ...(p.criticalSeconds !== undefined ? { criticalSeconds: p.criticalSeconds } : {}),
        ...(p.degradedSeconds !== undefined ? { degradedSeconds: p.degradedSeconds } : {}),
        ...(p.yawnCount !== undefined ? { yawnCount: p.yawnCount } : {}),
        ...(p.offRoadSeconds !== undefined ? { offRoadSeconds: p.offRoadSeconds } : {}),
        ...(p.avgQualityScore !== undefined ? { avgQualityScore: p.avgQualityScore } : {}),
        ...(p.endedAt ? { endedAt: p.endedAt } : {}),
      },
    };
  }

  return null;
}

/**
 * Execute one exclusive pass of the Python outbox postman.
 *
 * Safe to call repeatedly: silently returns `python_offline` if local Python is not
 * running, enforces single-tab exclusivity via `navigator.locks`, strictly verifies
 * `item.driverId === driverId` before every upload, and respects causal ordering
 * (`SESSION_START -> ALERT -> SESSION_END`).
 */
export async function syncPythonOutboxOnce(
  options: SyncPythonOutboxOptions
): Promise<PythonOutboxSyncResult> {
  const {
    driverId,
    localBaseUrl = LOCAL_FASTAPI_URL,
    remoteBaseUrl = "",
    batchLimit = 100,
    timeoutMs = 4000,
    fetchFn = fetch,
    lockRunner = defaultLockRunner,
  } = options;

  if (!isValidSignedInDriverId(driverId)) {
    return {
      state: "idle",
      uploadedCount: 0,
      droppedCount: 0,
      failedCount: 0,
      completedSessionsCount: 0,
      remainingSessionCount: 0,
      remainingItemCount: 0,
      unclaimedSessions: [],
      authExpired: false,
      lockContended: false,
    };
  }

  const localBase = localBaseUrl.replace(/\/+$/, "");
  const remoteBase = remoteBaseUrl.replace(/\/+$/, "");
  const cleanedDriver = driverId.trim();

  const locked = await lockRunner(async (): Promise<PythonOutboxSyncResult> => {
    let items: PythonOutboxItem[] = [];
    let unclaimedSessions: UnclaimedPythonSession[] = [];

    // 1. Fetch driver-scoped pending outbox rows & unclaimed session summaries
    try {
      const [outboxRes, unclaimedRes] = await Promise.all([
        fetchWithOptionalTimeout(
          fetchFn,
          `${localBase}/api/v1/local/outbox?driverId=${encodeURIComponent(cleanedDriver)}&limit=${Math.max(1, Math.min(500, batchLimit))}`,
          { method: "GET", headers: { Accept: "application/json" } },
          timeoutMs
        ),
        fetchWithOptionalTimeout(
          fetchFn,
          `${localBase}/api/v1/local/outbox/unclaimed`,
          { method: "GET", headers: { Accept: "application/json" } },
          timeoutMs
        ).catch(() => null),
      ]);

      if (!outboxRes.ok) {
        return {
          state: "python_offline",
          uploadedCount: 0,
          droppedCount: 0,
          failedCount: 0,
          completedSessionsCount: 0,
          remainingSessionCount: 0,
          remainingItemCount: 0,
          unclaimedSessions: [],
          authExpired: false,
          lockContended: false,
        };
      }

      const outboxData = await outboxRes.json().catch(() => ({}));
      items = Array.isArray(outboxData?.items) ? (outboxData.items as PythonOutboxItem[]) : [];

      if (unclaimedRes && unclaimedRes.ok) {
        const unclaimedData = await unclaimedRes.json().catch(() => ({}));
        unclaimedSessions = Array.isArray(unclaimedData?.sessions)
          ? (unclaimedData.sessions as UnclaimedPythonSession[])
          : [];
      }
    } catch {
      // Local Python server is not running or blocked — fail silently.
      return {
        state: "python_offline",
        uploadedCount: 0,
        droppedCount: 0,
        failedCount: 0,
        completedSessionsCount: 0,
        remainingSessionCount: 0,
        remainingItemCount: 0,
        unclaimedSessions: [],
        authExpired: false,
        lockContended: false,
      };
    }

    let uploadedCount = 0;
    let droppedCount = 0;
    let failedCount = 0;
    let completedSessionsCount = 0;
    let authExpired = false;

    const blockedSessionIds = new Set<string>();
    const remainingSessionIds = new Set<string>();
    let remainingItemCount = 0;

    // 2. Drain items in causal order per session (SESSION_START -> ALERT -> SESSION_END)
    for (const item of items) {
      // Strict client-side ownership guard: NEVER upload another user's or unowned row
      if (
        !item ||
        !isValidSignedInDriverId(item.driverId) ||
        item.driverId.trim() !== cleanedDriver
      ) {
        continue;
      }

      if (authExpired) {
        remainingItemCount++;
        remainingSessionIds.add(item.sessionId);
        continue;
      }

      if (blockedSessionIds.has(item.sessionId)) {
        // Prerequisite (SESSION_START or earlier ALERT) failed for this session
        remainingItemCount++;
        remainingSessionIds.add(item.sessionId);
        continue;
      }

      const reqSpec = buildRemoteUploadRequest(item, remoteBase);
      if (!reqSpec) continue;

      try {
        const remoteRes = await fetchWithOptionalTimeout(
          fetchFn,
          reqSpec.url,
          {
            method: "POST",
            // The sign-in cookie may belong to another account by now (account switch in another
            // tab). Naming the owner makes the server refuse with 401 ACCOUNT_MISMATCH, which keeps
            // the row queued, instead of filing this driver's drive under that account.
            headers: { "Content-Type": "application/json", [EXPECTED_USER_HEADER]: cleanedDriver },
            body: JSON.stringify(reqSpec.body),
          },
          10_000
        );

        if (remoteRes.status === 401) {
          authExpired = true;
          failedCount++;
          remainingItemCount++;
          remainingSessionIds.add(item.sessionId);
          await reportOutboxResultToLocal(
            fetchFn,
            localBase,
            {
              entityType: item.entityType,
              entityId: item.entityId,
              httpStatus: 401,
              error: "UNAUTHORIZED",
            },
            timeoutMs
          );
          continue;
        }

        if (remoteRes.ok) {
          uploadedCount++;
          if (item.entityType === "SESSION_END") {
            completedSessionsCount++;
          }
          await reportOutboxResultToLocal(
            fetchFn,
            localBase,
            {
              entityType: item.entityType,
              entityId: item.entityId,
              httpStatus: remoteRes.status,
            },
            timeoutMs
          );
          continue;
        }

        const errorCode = await extractErrorCode(remoteRes);
        await reportOutboxResultToLocal(
          fetchFn,
          localBase,
          {
            entityType: item.entityType,
            entityId: item.entityId,
            httpStatus: remoteRes.status,
            error: errorCode,
          },
          timeoutMs
        );

        if (remoteRes.status === 409 && errorCode === "SESSION_SEALED") {
          // Terminal sealed-session rejection: dropped on Python, never retried.
          droppedCount++;
          continue;
        }

        if (isRetryableHttpStatus(remoteRes.status)) {
          failedCount++;
          remainingItemCount++;
          remainingSessionIds.add(item.sessionId);
          blockedSessionIds.add(item.sessionId);
        } else {
          // Other terminal 4xx (e.g., 400/403/404): dropped by Python; block remaining
          // rows of this session if SESSION_START itself failed.
          droppedCount++;
          if (item.entityType === "SESSION_START") {
            blockedSessionIds.add(item.sessionId);
          }
        }
      } catch {
        // Transient network error talking to Next.js server
        failedCount++;
        remainingItemCount++;
        remainingSessionIds.add(item.sessionId);
        blockedSessionIds.add(item.sessionId);
        await reportOutboxResultToLocal(
          fetchFn,
          localBase,
          {
            entityType: item.entityType,
            entityId: item.entityId,
            httpStatus: 503,
            error: "NETWORK_ERROR",
          },
          timeoutMs
        );
      }
    }

    const state: PythonOutboxSyncState = authExpired
      ? "auth_expired"
      : remainingItemCount > 0
        ? "pending"
        : "synced";

    return {
      state,
      uploadedCount,
      droppedCount,
      failedCount,
      completedSessionsCount,
      remainingSessionCount: remainingSessionIds.size,
      remainingItemCount,
      unclaimedSessions,
      authExpired,
      lockContended: false,
    };
  });

  if (!locked.acquired || !locked.value) {
    return {
      state: "idle",
      uploadedCount: 0,
      droppedCount: 0,
      failedCount: 0,
      completedSessionsCount: 0,
      remainingSessionCount: 0,
      remainingItemCount: 0,
      unclaimedSessions: [],
      authExpired: false,
      lockContended: true,
    };
  }

  return locked.value;
}

/**
 * Explicitly claim unowned/launcher local Python sessions for `driverId`
 * after the signed-in driver confirms the dashboard prompt.
 */
export async function claimUnclaimedPythonSessions(options: {
  driverId: string;
  sessionIds: string[];
  localBaseUrl?: string;
  timeoutMs?: number;
  fetchFn?: typeof fetch;
}): Promise<ClaimUnclaimedResult> {
  const {
    driverId,
    sessionIds,
    localBaseUrl = LOCAL_FASTAPI_URL,
    timeoutMs = 5000,
    fetchFn = fetch,
  } = options;

  if (!isValidSignedInDriverId(driverId)) {
    throw new Error("A signed-in user ID is required to claim local Python sessions.");
  }

  const localBase = localBaseUrl.replace(/\/+$/, "");
  const res = await fetchWithOptionalTimeout(
    fetchFn,
    `${localBase}/api/v1/local/outbox/claim`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        driverId: driverId.trim(),
        sessionIds,
      }),
    },
    timeoutMs
  );

  if (!res.ok) {
    const errText = await extractErrorCode(res);
    throw new Error(errText || `Failed to claim local sessions (HTTP ${res.status}).`);
  }

  const data = await res.json().catch(() => ({}));
  return {
    claimedSessionIds: Array.isArray(data?.claimedSessionIds) ? data.claimedSessionIds : [],
    skippedSessionIds: Array.isArray(data?.skippedSessionIds) ? data.skippedSessionIds : [],
    claimedCount: typeof data?.claimedCount === "number" ? data.claimedCount : 0,
  };
}
