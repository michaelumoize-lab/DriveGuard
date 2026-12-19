"use client";

import React from "react";
import { RefreshCw } from "lucide-react";
import { useSystemHealth } from "@/hooks/use-system-health";

/**
 * Navbar status pill for cloud sync (Neon PostgreSQL via the Next.js API).
 *
 * Detection runs on-device (Browser AI) or on this machine (Local Python AI), so no server
 * status says anything about whether drowsiness is being detected. What the server does
 * provide is syncing sessions, alerts and calibration profiles; that is what this shows.
 * While sync is unavailable, data queues locally and uploads later.
 */
export function NavbarSystemHealthBadge() {
  const { health, isLoading, isRefreshing, refresh } = useSystemHealth();

  const dbStatus = health?.services?.postgresql?.status;
  const dbLatencyMs = health?.services?.postgresql?.latencyMs;

  if (isLoading && !health) {
    return (
      <button
        type="button"
        onClick={() => refresh()}
        aria-label="Checking cloud sync status. Click to refresh."
        className="relative flex items-center gap-1.5 sm:gap-2 px-2.5 sm:px-3 py-1.5 sm:py-1 bg-muted/80 hover:bg-muted border border-border rounded-full text-xs font-mono text-muted-foreground transition-colors cursor-pointer focus-visible:ring-2 focus-visible:ring-ring outline-none after:content-[''] after:absolute after:-inset-y-2 after:inset-x-0 pointer-fine:after:hidden"
      >
        <span
          className="size-2 rounded-full bg-muted-foreground animate-pulse motion-reduce:animate-none"
          aria-hidden="true"
        />
        <span className="hidden sm:inline">Checking sync…</span>
        <span className="inline sm:hidden text-[10px]">Sync…</span>
      </button>
    );
  }

  if (dbStatus === "connected") {
    return (
      <button
        type="button"
        onClick={() => refresh()}
        aria-label={`Cloud sync online${dbLatencyMs ? `, latency ${dbLatencyMs}ms` : ""}. Click to refresh.`}
        className="relative flex items-center gap-1.5 sm:gap-2 px-2.5 sm:px-3 py-1.5 sm:py-1 bg-muted/80 hover:bg-muted border border-emerald-500/20 hover:border-emerald-500/40 rounded-full text-xs font-mono text-emerald-600 dark:text-emerald-400 transition-colors cursor-pointer focus-visible:ring-2 focus-visible:ring-ring outline-none after:content-[''] after:absolute after:-inset-y-2 after:inset-x-0 pointer-fine:after:hidden"
      >
        {isRefreshing ? (
          <RefreshCw
            className="size-3 animate-spin motion-reduce:animate-none text-emerald-500"
            aria-hidden="true"
          />
        ) : (
          <span className="size-2 rounded-full bg-emerald-500" aria-hidden="true" />
        )}
        <span className="hidden sm:inline">Cloud sync: Online</span>
        <span className="inline sm:hidden text-[10px] font-semibold">Sync OK</span>
      </button>
    );
  }

  return (
    <button
      type="button"
      onClick={() => refresh()}
      aria-label="Cloud sync unavailable; sessions and alerts are queued on this device. Click to retry."
      className="relative flex items-center gap-1.5 sm:gap-2 px-2.5 sm:px-3 py-1.5 sm:py-1 bg-amber-500/10 hover:bg-amber-500/20 border border-amber-500/30 rounded-full text-xs font-mono text-amber-600 dark:text-amber-400 transition-colors cursor-pointer focus-visible:ring-2 focus-visible:ring-ring outline-none after:content-[''] after:absolute after:-inset-y-2 after:inset-x-0 pointer-fine:after:hidden"
    >
      {isRefreshing ? (
        <RefreshCw
          className="size-3 animate-spin motion-reduce:animate-none text-amber-500"
          aria-hidden="true"
        />
      ) : (
        <span className="size-2 rounded-full bg-amber-500" aria-hidden="true" />
      )}
      <span className="hidden sm:inline">Cloud sync: Offline</span>
      <span className="inline sm:hidden text-[10px] font-semibold">Sync OFF</span>
    </button>
  );
}
