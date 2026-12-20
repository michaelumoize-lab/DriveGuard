"use client";

import React, { useEffect } from "react";
import Link from "next/link";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error("DriveGuard unhandled root error:", error);
  }, [error]);

  return (
    <html lang="en">
      <body className="min-h-svh flex items-center justify-center p-4 bg-background text-foreground antialiased">
        <div className="max-w-md w-full rounded-xl border border-destructive/40 bg-card p-6 shadow-lg space-y-4">
          <div className="space-y-1">
            <h1 className="text-lg font-semibold text-foreground">Application Error</h1>
            <p className="text-xs text-muted-foreground">
              DriveGuard encountered an unexpected root-level error. Your local calibration and
              offline queues remain safely stored on this device.
            </p>
          </div>
          <div className="p-3 rounded-lg bg-muted/50 border border-border font-mono text-[11px] text-muted-foreground break-words">
            {error.message || "Unexpected runtime error"}
            {error.digest && (
              <span className="block mt-1 text-[10px] opacity-70">Digest: {error.digest}</span>
            )}
          </div>
          <div className="flex items-center justify-between gap-2 pt-2 border-t border-border">
            <Link
              href="/"
              className="inline-flex items-center justify-center rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted transition-colors"
            >
              Return Home
            </Link>
            <button
              type="button"
              onClick={() => reset()}
              className="inline-flex items-center justify-center rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90 transition-opacity cursor-pointer"
            >
              Try Again
            </button>
          </div>
        </div>
      </body>
    </html>
  );
}
