"use client";

import React from "react";
import { usePathname } from "next/navigation";

const ROUTE_SEGMENTS: Record<string, string[]> = {
  "/dashboard": ["Safety Dashboard"],
  "/dashboard/live-monitor": ["Live Monitoring"],
  "/dashboard/calibration": ["Driver Calibration"],
  "/dashboard/sessions": ["Driving Sessions"],
  "/dashboard/alerts": ["Fatigue Alerts"],
  "/dashboard/project-overview": ["Research & System", "Project Overview"],
  "/dashboard/fps-benchmark": ["Research & System", "Frame-Rate Benchmark"],
  "/dashboard/hardware": ["Research & System", "Hardware Co-Processor"],
  "/dashboard/defense-guide": ["Research & System", "Defense Companion"],
  "/dashboard/help": ["Help"],
};

function resolveSegments(pathname: string): string[] {
  if (ROUTE_SEGMENTS[pathname]) {
    return ROUTE_SEGMENTS[pathname];
  }
  if (pathname.startsWith("/dashboard/sessions/")) {
    return ["Driving Sessions", "Session Replay"];
  }
  if (pathname.startsWith("/settings")) {
    return ["Settings"];
  }
  return ["Driver Safety Center"];
}

export function WorkspaceBreadcrumb() {
  const pathname = usePathname();
  const segments = resolveSegments(pathname);

  return (
    // Header space shrinks fast once the sidebar is open, so the prefix crumbs only
    // appear on wide screens; the current page always stays visible and truncates last.
    <nav
      aria-label="Breadcrumb"
      className="hidden sm:flex min-w-0 items-center gap-2 text-xs font-mono text-muted-foreground"
    >
      <span className="hidden xl:inline shrink-0 text-muted-foreground/70">DriveGuard</span>
      {segments.map((segment, index) => {
        const isLast = index === segments.length - 1;
        return (
          <React.Fragment key={segment}>
            <span className="hidden xl:inline shrink-0 text-border">/</span>
            <span
              className={
                isLast
                  ? "min-w-0 truncate text-foreground font-medium"
                  : "hidden xl:inline shrink-0 text-muted-foreground/80"
              }
              aria-current={isLast ? "page" : undefined}
            >
              {segment}
            </span>
          </React.Fragment>
        );
      })}
    </nav>
  );
}
