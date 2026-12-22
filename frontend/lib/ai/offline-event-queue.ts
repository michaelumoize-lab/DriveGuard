/**
 * DriveGuard — Offline-Resilient Causal Event Queue & Persistence Sync in TypeScript.
 *
 * Implements Phase 3 in-tab offline reliability:
 * - Strict causal flush ordering: SESSION_START -> ALERTS -> SESSION_END
 * - Supports provisional offline session creation (`DRV-...` + `clientSessionId`)
 * - Idempotent deduplication via unique `eventId`, `clientSessionId`, and `finalizeToken`
 * - Exponential backoff retry. Transient failures (network, 408, 429, 5xx) never discard an item;
 *   one is given up only after it has kept failing for `maxRetryAgeMs` (7 days by default), so
 *   an outage loses nothing and a single bad item cannot block the queue forever
 * - Every queued item is saved; if browser storage refuses the write, the queue says so
 * - Clean removal of bound `window` online/offline listeners in `dispose()` (zero leaks)
 * - Keeps each account's items apart (per-owner storage keys + expected-user header), so a drive
 *   recorded by one user is never uploaded under another user's sign-in on a shared browser
 * - Honors HTTP 401 expired authentication sessions without losing queued data
 */

import { EXPECTED_USER_HEADER } from "@/lib/sessions/expected-user";

export interface BufferedSessionStart {
  clientSessionId: string;
  sessionCode: string;
  engineType: "BROWSER" | "PYTHON";
  startedAt: string;
  attempts: number;
  /** When the first transient HTTP failure of this item happened (epoch ms). */
  firstFailedAtMs?: number;
}

export interface BufferedAlertEvent {
  eventId: string;
  sessionCode: string;
  clientSessionId?: string;
  severity: "WARNING" | "CRITICAL";
  /** G8: normalised severity score (see lib/ai/severity.ts), not a risk probability. */
  riskScore: number;
  earValue: number;
  perclosPct: number;
  poseZone: string;
  reasons: string[];
  /**
   * G8: legacy compatibility field. Always "GEOMETRIC_AUTHORITATIVE"; kept because the Neon
   * `cascadeDecision` column is non-nullable. Left over from the retired CNN cascade design.
   */
  cascadeDecision: string;
  timestampMs: number;
  attempts: number;
  /** When the first transient HTTP failure of this item happened (epoch ms). */
  firstFailedAtMs?: number;
}

export interface BufferedSessionSummary {
  sessionCode: string;
  clientSessionId?: string;
  finalizeToken?: string;
  durationSeconds: number;
  averageFps: number;
  averageLatencyMs: number;
  averagePerclosPct: number;
  maxPerclosPct: number;
  totalBlinks: number;
  averageBlinkRate: number;
  normalFramesCount: number;
  warningAlertsCount: number;
  criticalAlertsCount: number;
  mirrorSuppressions: number;
  attentionSeconds?: number;
  warningSeconds?: number;
  criticalSeconds?: number;
  degradedSeconds?: number;
  yawnCount?: number;
  offRoadSeconds?: number;
  avgQualityScore?: number;
  attempts?: number;
  /** When the first transient HTTP failure of this item happened (epoch ms). */
  firstFailedAtMs?: number;
}

export type PersistenceSyncStatus = "synced" | "pending" | "offline";

export const OFFLINE_STARTS_STORAGE_KEY = "driveguard_buffered_starts_v2";
export const OFFLINE_ALERTS_STORAGE_KEY = "driveguard_buffered_events_v1";
export const OFFLINE_ENDS_STORAGE_KEY = "driveguard_buffered_session_v1";

/** Storage key holding one owner's items. Without an owner, the original shared key is used. */
export function offlineStorageKey(baseKey: string, ownerId?: string | null): string {
  const owner = ownerId?.trim();
  return owner ? `${baseKey}:${owner}` : baseKey;
}

export interface UnsyncedOfflineSessionCounts {
  starts: number;
  alerts: number;
  ends: number;
  total: number;
}

/**
 * Read-only inspection of browser `localStorage` for unsynced offline queue items
 * belonging to a specific session (`sessionCode` and/or `clientSessionId`).
 *
 * Does not start timers or attach window listeners; safe to call from dashboard UI
 * (e.g., before sealing a verifiable SessionReport).
 */
export function getUnsyncedOfflineSessionCounts(session: {
  sessionCode?: string | null;
  clientSessionId?: string | null;
}): UnsyncedOfflineSessionCounts {
  if (typeof localStorage === "undefined") {
    return { starts: 0, alerts: 0, ends: 0, total: 0 };
  }

  const targetCode = session.sessionCode?.trim() || null;
  const targetClientId = session.clientSessionId?.trim() || null;
  if (!targetCode && !targetClientId) {
    return { starts: 0, alerts: 0, ends: 0, total: 0 };
  }

  const matchesSession = (item: { sessionCode?: unknown; clientSessionId?: unknown }): boolean => {
    const itemCode = typeof item.sessionCode === "string" ? item.sessionCode.trim() : null;
    const itemClientId =
      typeof item.clientSessionId === "string" ? item.clientSessionId.trim() : null;
    return Boolean(
      (targetCode && itemCode === targetCode) || (targetClientId && itemClientId === targetClientId)
    );
  };

  // Items are stored per owner. Session codes are unique, so matching across owners is safe.
  const readAll = (baseKey: string): Array<Record<string, unknown>> => {
    const keys = [baseKey];
    for (let i = 0; i < (localStorage.length ?? 0); i++) {
      const key = localStorage.key(i);
      if (key?.startsWith(`${baseKey}:`)) keys.push(key);
    }
    return keys.flatMap(readArray);
  };

  const readArray = (key: string): Array<Record<string, unknown>> => {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed;
      if (parsed && typeof parsed === "object") {
        return [parsed as Record<string, unknown>];
      }
      return [];
    } catch {
      return [];
    }
  };

  const starts = readAll(OFFLINE_STARTS_STORAGE_KEY).filter(matchesSession).length;
  const alerts = readAll(OFFLINE_ALERTS_STORAGE_KEY).filter(matchesSession).length;
  const ends = readAll(OFFLINE_ENDS_STORAGE_KEY).filter(matchesSession).length;
  return {
    starts,
    alerts,
    ends,
    total: starts + alerts + ends,
  };
}

export function createProvisionalOfflineSession(): {
  clientSessionId: string;
  sessionCode: string;
  startedAt: string;
} {
  const timePart = Date.now().toString(36).toUpperCase();
  const randPart = Math.random().toString(36).slice(2, 10).toUpperCase();
  const uuid =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `cses_${timePart}_${randPart}`;
  return {
    clientSessionId: uuid,
    sessionCode: `DRV-${timePart}-${randPart.slice(0, 8)}`,
    startedAt: new Date().toISOString(),
  };
}

/** HTTP statuses worth retrying. Other 4xx (401 aside, which pauses the queue) are final. */
export function isRetryableHttpStatus(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

export const DEFAULT_MAX_RETRY_AGE_MS = 7 * 24 * 60 * 60 * 1000;

export interface OfflineEventQueueOptions {
  baseRetryDelayMs?: number;
  maxRetryDelayMs?: number;
  /** How long an item may keep failing with a retryable HTTP status before it is given up. */
  maxRetryAgeMs?: number;
  autoFlushIntervalMs?: number;
  /** User who recorded these items. Only this owner's items are loaded, stored and sent. */
  ownerId?: string | null;
}

export class OfflineEventQueue {
  private readonly _startsKey: string;
  private readonly _alertsKey: string;
  private readonly _endsKey: string;
  private readonly _requestHeaders: Record<string, string>;

  private _sessionStartQueue: BufferedSessionStart[] = [];
  private _alertQueue: BufferedAlertEvent[] = [];
  private _sessionEndQueue: BufferedSessionSummary[] = [];

  private _isFlushing: boolean = false;
  private _activeFlushPromise: Promise<void> | null = null;
  private _pendingFlushRequested: boolean = false;
  private _isDisposed: boolean = false;
  private _isOnline: boolean =
    typeof navigator !== "undefined" && typeof navigator.onLine === "boolean"
      ? navigator.onLine
      : true;
  private _authExpired: boolean = false;
  private _consecutiveFailures: number = 0;

  private readonly _baseRetryDelayMs: number;
  private readonly _maxRetryDelayMs: number;
  private readonly _maxRetryAgeMs: number;
  private _abandonedCount: number = 0;
  private _storageFull: boolean = false;

  private _listeners: Set<(status: PersistenceSyncStatus, pendingCount: number) => void> =
    new Set();
  private _flushTimer: ReturnType<typeof setInterval> | null = null;
  private _retryTimer: ReturnType<typeof setTimeout> | null = null;

  private readonly _boundOnOnline: () => void;
  private readonly _boundOnOffline: () => void;

  constructor(options: OfflineEventQueueOptions = {}) {
    this._baseRetryDelayMs = options.baseRetryDelayMs ?? 2000;
    this._maxRetryDelayMs = options.maxRetryDelayMs ?? 30000;
    this._maxRetryAgeMs = options.maxRetryAgeMs ?? DEFAULT_MAX_RETRY_AGE_MS;

    const ownerId = options.ownerId?.trim() || null;
    this._startsKey = offlineStorageKey(OFFLINE_STARTS_STORAGE_KEY, ownerId);
    this._alertsKey = offlineStorageKey(OFFLINE_ALERTS_STORAGE_KEY, ownerId);
    this._endsKey = offlineStorageKey(OFFLINE_ENDS_STORAGE_KEY, ownerId);
    this._requestHeaders = {
      "Content-Type": "application/json",
      ...(ownerId ? { [EXPECTED_USER_HEADER]: ownerId } : {}),
    };

    this._loadFromStorage();

    this._boundOnOnline = () => {
      if (this._isDisposed) return;
      this._isOnline = true;
      this._consecutiveFailures = 0;
      this._clearRetryTimer();
      this._notifyListeners();
      void this.flush();
    };

    this._boundOnOffline = () => {
      if (this._isDisposed) return;
      this._isOnline = false;
      this._clearRetryTimer();
      this._notifyListeners();
    };

    if (typeof window !== "undefined") {
      window.addEventListener("online", this._boundOnOnline);
      window.addEventListener("offline", this._boundOnOffline);

      const pollMs = options.autoFlushIntervalMs ?? 8000;
      if (pollMs > 0) {
        this._flushTimer = setInterval(() => {
          if (
            !this._isDisposed &&
            this._isOnline &&
            !this._authExpired &&
            this._retryTimer === null &&
            this.pendingCount > 0
          ) {
            void this.flush();
          }
        }, pollMs);
      }
    }
  }

  public get status(): PersistenceSyncStatus {
    if (!this._isOnline) return "offline";
    if (this.pendingCount > 0) return "pending";
    return "synced";
  }

  public get pendingCount(): number {
    return this._sessionStartQueue.length + this._alertQueue.length + this._sessionEndQueue.length;
  }

  public get isAuthExpired(): boolean {
    return this._authExpired;
  }

  public get consecutiveFailures(): number {
    return this._consecutiveFailures;
  }

  /** Items given up after failing for longer than `maxRetryAgeMs` (since this queue was created). */
  public get abandonedCount(): number {
    return this._abandonedCount;
  }

  /** True while browser storage refuses writes: queued items then survive only in this tab. */
  public get isStorageFull(): boolean {
    return this._storageFull;
  }

  /**
   * Records a retryable HTTP failure of the item at the head of a queue.
   * @returns true when the item has been failing for longer than `maxRetryAgeMs` and must go.
   */
  private _recordRetryableFailure(
    item: { attempts?: number; firstFailedAtMs?: number },
    label: string,
    status: number
  ): boolean {
    const now = Date.now();
    item.attempts = (item.attempts ?? 0) + 1;
    item.firstFailedAtMs ??= now;
    this._consecutiveFailures++;
    if (now - item.firstFailedAtMs > this._maxRetryAgeMs) {
      this._abandonedCount++;
      console.error(
        `[OfflineQueue] Giving up on ${label}: HTTP ${status} on every attempt since ${new Date(
          item.firstFailedAtMs
        ).toISOString()} (${item.attempts} attempts).`
      );
      return true;
    }
    this._saveToStorage();
    return false;
  }

  public subscribe(
    listener: (status: PersistenceSyncStatus, pendingCount: number) => void
  ): () => void {
    this._listeners.add(listener);
    listener(this.status, this.pendingCount);
    return () => {
      this._listeners.delete(listener);
    };
  }

  private _notifyListeners(): void {
    const s = this.status;
    const c = this.pendingCount;
    for (const listener of this._listeners) {
      try {
        listener(s, c);
      } catch (err) {
        console.warn("[OfflineQueue] Listener error:", err);
      }
    }
  }

  private _clearRetryTimer(): void {
    if (this._retryTimer !== null) {
      clearTimeout(this._retryTimer);
      this._retryTimer = null;
    }
  }

  private _scheduleBackoffRetry(): void {
    if (this._isDisposed || this._authExpired || !this._isOnline || this.pendingCount === 0) {
      return;
    }
    this._clearRetryTimer();
    const exponent = Math.max(0, this._consecutiveFailures - 1);
    const delayMs = Math.min(this._maxRetryDelayMs, this._baseRetryDelayMs * Math.pow(2, exponent));
    this._retryTimer = setTimeout(() => {
      this._retryTimer = null;
      if (!this._isDisposed && this._isOnline && !this._authExpired) {
        void this.flush();
      }
    }, delayMs);
  }

  public enqueueSessionStart(start: Omit<BufferedSessionStart, "attempts">): void {
    if (this._isDisposed) return;
    const exists = this._sessionStartQueue.some((s) => s.clientSessionId === start.clientSessionId);
    if (exists) return;

    this._sessionStartQueue.push({ ...start, attempts: 0 });
    this._saveToStorage();
    this._notifyListeners();

    if (this._isOnline && !this._authExpired) {
      void this.flush();
    }
  }

  public enqueueAlert(event: Omit<BufferedAlertEvent, "attempts">): void {
    if (this._isDisposed) return;
    const existing = this._alertQueue.some((e) => e.eventId === event.eventId);
    if (existing) return;

    this._alertQueue.push({
      ...event,
      attempts: 0,
    });
    this._saveToStorage();
    this._notifyListeners();

    if (this._isOnline && !this._authExpired) {
      void this.flush();
    }
  }

  public enqueueSessionEnd(summary: BufferedSessionSummary): void {
    if (this._isDisposed) return;
    const existing = this._sessionEndQueue.some(
      (s) =>
        s.sessionCode === summary.sessionCode ||
        (summary.finalizeToken && s.finalizeToken === summary.finalizeToken)
    );
    if (existing) return;

    this._sessionEndQueue.push({ ...summary, attempts: 0 });
    this._saveToStorage();
    this._notifyListeners();

    if (this._isOnline && !this._authExpired) {
      void this.flush();
    }
  }

  /**
   * Flush queued items in strict causal order:
   * 1. SESSION_START (register provisional offline sessions before alerts reference them)
   * 2. ALERTS (idempotent via eventId)
   * 3. SESSION_END (idempotent via finalizeToken)
   */
  public async flush(): Promise<void> {
    if (this._isDisposed || !this._isOnline || this._authExpired) {
      return;
    }
    if (this._isFlushing && this._activeFlushPromise) {
      this._pendingFlushRequested = true;
      await this._activeFlushPromise;
      return;
    }

    const runPass = async (): Promise<void> => {
      do {
        this._pendingFlushRequested = false;
        await this._flushOnce();
      } while (
        this._pendingFlushRequested &&
        !this._isDisposed &&
        this._isOnline &&
        !this._authExpired &&
        this.pendingCount > 0
      );
    };

    this._activeFlushPromise = runPass().finally(() => {
      this._activeFlushPromise = null;
    });
    await this._activeFlushPromise;
  }

  private async _flushOnce(): Promise<void> {
    if (this._isDisposed || this._isFlushing || !this._isOnline || this._authExpired) {
      return;
    }
    this._isFlushing = true;
    let transientFailure = false;

    try {
      // 1. Flush SESSION_START items first
      while (this._sessionStartQueue.length > 0) {
        const item = this._sessionStartQueue[0];
        try {
          const res = await fetch("/api/sessions/start", {
            method: "POST",
            headers: this._requestHeaders,
            body: JSON.stringify({
              clientSessionId: item.clientSessionId,
              sessionCode: item.sessionCode,
              engineType: item.engineType,
              startedAt: item.startedAt,
            }),
          });

          if (res.status === 401) {
            this._authExpired = true;
            break;
          }

          if (res.ok || !isRetryableHttpStatus(res.status)) {
            this._sessionStartQueue.shift();
            this._consecutiveFailures = 0;
            this._saveToStorage();
            this._notifyListeners();
          } else {
            transientFailure = true;
            const label = `session start ${item.sessionCode}`;
            if (this._recordRetryableFailure(item, label, res.status)) {
              this._sessionStartQueue.shift();
              this._saveToStorage();
            }
            break;
          }
        } catch {
          this._consecutiveFailures++;
          transientFailure = true;
          break;
        }
      }

      // Causal barrier: do not flush alerts/ends while any SESSION_START failed transiently
      if (transientFailure || this._authExpired) {
        return;
      }

      // 2. Flush buffered alerts in FIFO order
      while (this._alertQueue.length > 0) {
        const item = this._alertQueue[0];
        try {
          const res = await fetch("/api/alerts/log", {
            method: "POST",
            headers: this._requestHeaders,
            body: JSON.stringify({
              eventId: item.eventId,
              sessionCode: item.sessionCode,
              ...(item.clientSessionId ? { clientSessionId: item.clientSessionId } : {}),
              severity: item.severity,
              riskScore: item.riskScore,
              earValue: item.earValue,
              perclosPct: item.perclosPct,
              poseZone: item.poseZone,
              reasons: item.reasons,
              cascadeDecision: item.cascadeDecision,
              timestampMs: item.timestampMs,
            }),
          });

          if (res.status === 401) {
            this._authExpired = true;
            break;
          }

          if (res.ok) {
            this._alertQueue.shift();
            this._consecutiveFailures = 0;
            this._saveToStorage();
            this._notifyListeners();
          } else if (res.status === 409) {
            const body = await res.json().catch(() => null);
            const errCode =
              body && typeof body === "object" && "error" in body
                ? String((body as { error?: unknown }).error ?? "")
                : "";
            if (errCode === "SESSION_SEALED") {
              console.warn(
                "[OfflineQueue] Session already sealed (409 SESSION_SEALED), dropping late alert permanently:",
                item.eventId
              );
            } else {
              console.warn(
                `[OfflineQueue] Alert conflict (${res.status} ${errCode || "CONFLICT"}), dropping permanently:`,
                item.eventId
              );
            }
            this._alertQueue.shift();
            this._consecutiveFailures = 0;
            this._saveToStorage();
            this._notifyListeners();
          } else if (isRetryableHttpStatus(res.status)) {
            transientFailure = true;
            if (this._recordRetryableFailure(item, `alert ${item.eventId}`, res.status)) {
              this._alertQueue.shift();
              this._saveToStorage();
            }
            break;
          } else {
            console.warn(
              `[OfflineQueue] Alert rejected by server (${res.status}), dropping:`,
              item.eventId
            );
            this._alertQueue.shift();
            this._consecutiveFailures = 0;
            this._saveToStorage();
            this._notifyListeners();
          }
        } catch {
          this._consecutiveFailures++;
          transientFailure = true;
          break;
        }
      }

      if (transientFailure || this._authExpired) {
        return;
      }

      // 3. Flush pending session completions in FIFO order
      while (this._sessionEndQueue.length > 0) {
        const item = this._sessionEndQueue[0];
        try {
          const { attempts: _attempts, firstFailedAtMs: _firstFailedAtMs, ...payload } = item;
          const res = await fetch("/api/sessions/end", {
            method: "POST",
            headers: this._requestHeaders,
            body: JSON.stringify(payload),
          });

          if (res.status === 401) {
            this._authExpired = true;
            break;
          }

          if (res.ok || !isRetryableHttpStatus(res.status)) {
            this._sessionEndQueue.shift();
            this._consecutiveFailures = 0;
            this._saveToStorage();
            this._notifyListeners();
          } else {
            transientFailure = true;
            const label = `session end ${item.sessionCode}`;
            if (this._recordRetryableFailure(item, label, res.status)) {
              this._sessionEndQueue.shift();
              this._saveToStorage();
            }
            break;
          }
        } catch {
          this._consecutiveFailures++;
          transientFailure = true;
          break;
        }
      }
    } finally {
      this._isFlushing = false;
      if (transientFailure) {
        this._scheduleBackoffRetry();
      }
      this._notifyListeners();
    }
  }

  private _saveToStorage(): void {
    if (typeof localStorage === "undefined") return;
    // Everything is saved (no trimming). Smallest lists first, so they survive a full storage.
    try {
      localStorage.setItem(this._startsKey, JSON.stringify(this._sessionStartQueue));
      localStorage.setItem(this._endsKey, JSON.stringify(this._sessionEndQueue));
      localStorage.setItem(this._alertsKey, JSON.stringify(this._alertQueue));
      this._storageFull = false;
    } catch (err) {
      if (!this._storageFull) {
        console.error(
          "[OfflineQueue] Browser storage refused the queued items (full or blocked). They are kept in this tab and still sent, but are lost if it closes before they sync.",
          err
        );
      }
      this._storageFull = true;
    }
  }

  private _loadFromStorage(): void {
    if (typeof localStorage === "undefined") return;
    try {
      const rawStarts = localStorage.getItem(this._startsKey);
      if (rawStarts) {
        const parsed = JSON.parse(rawStarts);
        if (Array.isArray(parsed)) this._sessionStartQueue = parsed;
      }

      const rawAlerts = localStorage.getItem(this._alertsKey);
      if (rawAlerts) {
        const parsed = JSON.parse(rawAlerts);
        if (Array.isArray(parsed)) this._alertQueue = parsed;
      }

      const rawEnds = localStorage.getItem(this._endsKey);
      if (rawEnds) {
        const parsed = JSON.parse(rawEnds);
        if (Array.isArray(parsed)) {
          this._sessionEndQueue = parsed;
        } else if (parsed && typeof parsed === "object") {
          // Backward-compatible migration from single-object v1 format
          this._sessionEndQueue = [parsed as BufferedSessionSummary];
        }
      }
    } catch {
      this._sessionStartQueue = [];
      this._alertQueue = [];
      this._sessionEndQueue = [];
    }
  }

  public dispose(): void {
    this._isDisposed = true;
    if (typeof window !== "undefined") {
      window.removeEventListener("online", this._boundOnOnline);
      window.removeEventListener("offline", this._boundOnOffline);
    }
    if (this._flushTimer !== null) {
      clearInterval(this._flushTimer);
      this._flushTimer = null;
    }
    this._clearRetryTimer();
    this._listeners.clear();
  }
}
