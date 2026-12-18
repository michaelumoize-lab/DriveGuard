"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  PYTHON_SESSION_STOPPED_EVENT,
  claimUnclaimedPythonSessions,
  isValidSignedInDriverId,
  syncPythonOutboxOnce,
  type PythonOutboxSyncState,
  type UnclaimedPythonSession,
} from "@/lib/monitor/python-outbox-sync";

export interface UsePythonOutboxSyncReturn {
  state: PythonOutboxSyncState;
  isSyncing: boolean;
  isClaiming: boolean;
  pendingSessionCount: number;
  pendingItemCount: number;
  unclaimedSessions: UnclaimedPythonSession[];
  dismissedUnclaimed: boolean;
  lastError: string | null;
  syncNow: () => Promise<void>;
  claimAllUnclaimed: () => Promise<void>;
  dismissUnclaimed: () => void;
}

const SYNC_POLL_INTERVAL_MS = 60_000;

/**
 * Dashboard postman hook: drains local Python SQLite outbox rows owned by `userId`
 * into Next.js API routes on dashboard load, after a python-local session stops,
 * and every 60s while open. Remains silent when local Python is not running.
 */
export function usePythonOutboxSync(
  userId: string | null | undefined
): UsePythonOutboxSyncReturn {
  const router = useRouter();
  const [state, setState] = useState<PythonOutboxSyncState>("python_offline");
  const [isSyncing, setIsSyncing] = useState(false);
  const [isClaiming, setIsClaiming] = useState(false);
  const [pendingSessionCount, setPendingSessionCount] = useState(0);
  const [pendingItemCount, setPendingItemCount] = useState(0);
  const [unclaimedSessions, setUnclaimedSessions] = useState<UnclaimedPythonSession[]>([]);
  const [dismissedUnclaimed, setDismissedUnclaimed] = useState(false);
  const [lastError, setLastError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const isEnabled = isValidSignedInDriverId(userId);

  const syncNow = useCallback(async () => {
    if (!isEnabled || !userId) return;
    setIsSyncing(true);
    setLastError(null);
    try {
      const result = await syncPythonOutboxOnce({ driverId: userId });
      if (!mountedRef.current || result.lockContended) return;

      setState(result.state);
      setPendingSessionCount(result.remainingSessionCount);
      setPendingItemCount(result.remainingItemCount);
      setUnclaimedSessions(result.unclaimedSessions);

      if (result.completedSessionsCount > 0) {
        router.refresh();
      }
    } catch {
      if (!mountedRef.current) return;
      setState("python_offline");
    } finally {
      if (mountedRef.current) {
        setIsSyncing(false);
      }
    }
  }, [isEnabled, userId, router]);

  const claimAllUnclaimed = useCallback(async () => {
    if (!isEnabled || !userId || unclaimedSessions.length === 0) return;
    setIsClaiming(true);
    setLastError(null);
    try {
      const sessionIds = unclaimedSessions.map((s) => s.sessionId);
      await claimUnclaimedPythonSessions({ driverId: userId, sessionIds });
      if (!mountedRef.current) return;
      setDismissedUnclaimed(false);
      await syncNow();
    } catch (err) {
      if (!mountedRef.current) return;
      setLastError(
        err instanceof Error ? err.message : "Could not add local drives to your account."
      );
    } finally {
      if (mountedRef.current) {
        setIsClaiming(false);
      }
    }
  }, [isEnabled, userId, unclaimedSessions, syncNow]);

  const dismissUnclaimed = useCallback(() => {
    setDismissedUnclaimed(true);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    if (!isEnabled || !userId) return;

    // 1. Run once on dashboard load (deferred a tick so state is not set inside the effect body)
    const initialSyncId = setTimeout(() => {
      void syncNow();
    }, 0);

    // 2. Run immediately after a python-local session stops
    const handlePythonStopped = () => {
      void syncNow();
    };
    window.addEventListener(PYTHON_SESSION_STOPPED_EVENT, handlePythonStopped);

    // 3. Poll every 60s while the dashboard stays open
    const intervalId = setInterval(() => {
      if (typeof document === "undefined" || document.visibilityState === "visible") {
        void syncNow();
      }
    }, SYNC_POLL_INTERVAL_MS);

    return () => {
      mountedRef.current = false;
      clearTimeout(initialSyncId);
      window.removeEventListener(PYTHON_SESSION_STOPPED_EVENT, handlePythonStopped);
      clearInterval(intervalId);
    };
  }, [isEnabled, userId, syncNow]);

  return {
    state,
    isSyncing,
    isClaiming,
    pendingSessionCount,
    pendingItemCount,
    unclaimedSessions,
    dismissedUnclaimed,
    lastError,
    syncNow,
    claimAllUnclaimed,
    dismissUnclaimed,
  };
}
