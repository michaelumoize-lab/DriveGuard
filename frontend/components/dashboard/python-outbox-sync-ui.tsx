"use client";

import React, { createContext, useContext } from "react";
import {
  CheckCircle2,
  CloudOff,
  CloudUpload,
  HardDrive,
  RefreshCw,
} from "lucide-react";
import {
  usePythonOutboxSync,
  type UsePythonOutboxSyncReturn,
} from "@/hooks/use-python-outbox-sync";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { FormattedTimestamp } from "@/components/ui/formatted-timestamp";
import { Spinner } from "@/components/ui/spinner";

const PythonOutboxSyncContext = createContext<UsePythonOutboxSyncReturn | null>(null);

export function PythonOutboxSyncProvider({
  userId,
  children,
}: {
  userId: string;
  children: React.ReactNode;
}) {
  const value = usePythonOutboxSync(userId);
  return (
    <PythonOutboxSyncContext.Provider value={value}>
      {children}
    </PythonOutboxSyncContext.Provider>
  );
}

function usePythonOutboxSyncContext(): UsePythonOutboxSyncReturn | null {
  return useContext(PythonOutboxSyncContext);
}

function formatShortDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}

/**
 * Compact header status pill showing local Python outbox sync state.
 */
export function PythonOutboxSyncBadge() {
  const sync = usePythonOutboxSyncContext();
  if (!sync) return null;

  const { state, isSyncing, pendingSessionCount, unclaimedSessions, syncNow } = sync;

  if (isSyncing) {
    return (
      <button
        type="button"
        onClick={() => void syncNow()}
        aria-label="Syncing local Python sessions"
        className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-border bg-muted/80 text-xs font-mono text-muted-foreground transition-colors cursor-pointer"
      >
        <RefreshCw className="size-3 animate-spin motion-reduce:animate-none" aria-hidden="true" />
        <span>Syncing…</span>
      </button>
    );
  }

  if (state === "python_offline" || state === "idle") {
    return (
      <button
        type="button"
        onClick={() => void syncNow()}
        aria-label="Local Python server not running. Click to recheck."
        className="hidden lg:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-border bg-muted/50 hover:bg-muted text-xs font-mono text-muted-foreground transition-colors cursor-pointer"
      >
        <CloudOff className="size-3" aria-hidden="true" />
        <span>Python not running</span>
      </button>
    );
  }

  if (state === "pending" || pendingSessionCount > 0) {
    const label =
      pendingSessionCount === 1
        ? "1 session waiting"
        : `${pendingSessionCount} sessions waiting`;
    return (
      <button
        type="button"
        onClick={() => void syncNow()}
        aria-label={`${label} to sync from local Python. Click to sync now.`}
        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-amber-500/30 bg-amber-500/10 hover:bg-amber-500/20 text-xs font-mono text-amber-600 dark:text-amber-400 transition-colors cursor-pointer"
      >
        <CloudUpload className="size-3" aria-hidden="true" />
        <span>{label}</span>
      </button>
    );
  }

  if (state === "auth_expired") {
    return (
      <span className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-destructive/30 bg-destructive/10 text-xs font-mono text-destructive">
        <CloudOff className="size-3" aria-hidden="true" />
        <span>Sign in to sync</span>
      </span>
    );
  }

  const unclaimedCount = unclaimedSessions.length;
  return (
    <button
      type="button"
      onClick={() => void syncNow()}
      aria-label={
        unclaimedCount > 0
          ? `Local Python synced (${unclaimedCount} unowned drives awaiting confirmation). Click to refresh.`
          : "Local Python sessions synced. Click to refresh."
      }
      className="hidden lg:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-emerald-500/25 bg-muted/70 hover:bg-muted text-xs font-mono text-emerald-600 dark:text-emerald-400 transition-colors cursor-pointer"
    >
      <CheckCircle2 className="size-3" aria-hidden="true" />
      <span>
        {unclaimedCount > 0 ? `Synced (${unclaimedCount} unclaimed)` : "Synced"}
      </span>
    </button>
  );
}

/**
 * Explicit opt-in prompt for unowned local Python launcher drives.
 * Never claims sessions silently; shows only date and duration (no alert details).
 */
export function PythonUnclaimedSessionsBanner() {
  const sync = usePythonOutboxSyncContext();
  if (!sync) return null;

  const {
    unclaimedSessions,
    dismissedUnclaimed,
    isClaiming,
    lastError,
    claimAllUnclaimed,
    dismissUnclaimed,
  } = sync;

  if (unclaimedSessions.length === 0 || dismissedUnclaimed) {
    return null;
  }

  const count = unclaimedSessions.length;
  const preview = unclaimedSessions.slice(0, 3);

  return (
    <div className="px-4 sm:px-6 md:px-8 pt-4 max-w-7xl mx-auto w-full">
      <Alert className="border-primary/30 bg-muted/40">
        <HardDrive className="size-4 text-primary" aria-hidden="true" />
        <AlertTitle className="text-sm font-semibold">
          {count === 1
            ? "1 drive was recorded on this computer without an account. Add it to your account?"
            : `${count} drives were recorded on this computer without an account. Add them to your account?`}
        </AlertTitle>
        <AlertDescription className="flex flex-col gap-3 mt-1">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
            {preview.map((s) => (
              <span key={s.sessionId} className="font-mono">
                <FormattedTimestamp date={s.startedAt} mode="datetime" /> (
                {formatShortDuration(s.durationSeconds)})
              </span>
            ))}
            {count > preview.length && (
              <span className="font-mono">+{count - preview.length} more</span>
            )}
          </div>

          {lastError && (
            <p className="text-xs text-destructive" role="alert">
              {lastError}
            </p>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="button"
              size="sm"
              onClick={() => void claimAllUnclaimed()}
              disabled={isClaiming}
            >
              {isClaiming ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <CloudUpload data-icon="inline-start" aria-hidden="true" />
              )}
              {isClaiming ? "Adding drives…" : "Add to my account"}
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={dismissUnclaimed}
              disabled={isClaiming}
            >
              Not now
            </Button>
          </div>
        </AlertDescription>
      </Alert>
    </div>
  );
}
