"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { InspectorTab } from "@/components/monitor/inspector-workspace";
import type { RuntimeMode, UnifiedLiveMonitorProps } from "@/components/monitor/monitor-types";
import { useSidebar } from "@/components/ui/sidebar";

type MonitorLayoutOptions = Pick<
  UnifiedLiveMonitorProps,
  "initialConsoleMode" | "initialInspectorTab" | "initialRuntimeMode" | "initialOrientation"
>;

/**
 * Which engine, view, tab and orientation the Live Monitor shows. The choice is kept in the URL
 * and in localStorage, so a reload or a shared link opens the same view.
 */
export function useMonitorLayout({
  initialConsoleMode,
  initialInspectorTab,
  initialRuntimeMode,
  initialOrientation,
}: MonitorLayoutOptions) {
  const { setOpen: setSidebarOpen } = useSidebar();
  const hasAutoCollapsedRef = useRef(false);

  // Auto-collapse left navigation sidebar once on mount for maximum cockpit breathing room
  useEffect(() => {
    if (hasAutoCollapsedRef.current) return;
    hasAutoCollapsedRef.current = true;
    setSidebarOpen(false);
  }, [setSidebarOpen]);

  // Layout & UI States (Default to On-Device Browser AI + calm Driver Cockpit)
  const [runtimeMode, setRuntimeMode] = useState<RuntimeMode>(initialRuntimeMode ?? "browser");
  const [viewOrientation, setViewOrientation] = useState<"portrait" | "landscape">(
    initialOrientation ?? "landscape",
  );
  const [consoleMode, setConsoleMode] = useState<"cockpit" | "diagnostics">(
    initialConsoleMode ?? "cockpit",
  );
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>(initialInspectorTab ?? "overview");
  const [framingMode, setFramingMode] = useState<"cover" | "fit">("cover");
  const [isMobileDevice, setIsMobileDevice] = useState(false);

  // Restore saved preferences asynchronously after hydration when URL params didn't specify them
  useEffect(() => {
    let cancelled = false;
    Promise.resolve().then(() => {
      if (cancelled) return;
      try {
        if (!initialRuntimeMode) {
          const savedMode = localStorage.getItem("driveguard_runtime_mode");
          if (savedMode === "browser" || savedMode === "python-local") {
            setRuntimeMode(savedMode);
          }
        }
        if (!initialConsoleMode) {
          const saved = localStorage.getItem("driveguard_console_mode");
          if (saved === "cockpit" || saved === "diagnostics") {
            setConsoleMode(saved);
          }
        }
      } catch {
        // Safe fallback if localStorage is disabled
      }
    });
    return () => {
      cancelled = true;
    };
  }, [initialRuntimeMode, initialConsoleMode]);

  // Sync workspace state to URL search params
  useEffect(() => {
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    url.searchParams.set("mode", consoleMode === "cockpit" ? "driver" : "inspector");
    if (consoleMode === "diagnostics") {
      url.searchParams.set("tab", inspectorTab);
    } else {
      url.searchParams.delete("tab");
    }
    url.searchParams.set("runtime", runtimeMode);
    url.searchParams.set("view", viewOrientation);
    window.history.replaceState(null, "", url.pathname + url.search);
  }, [consoleMode, inspectorTab, runtimeMode, viewOrientation]);

  const handleConsoleModeChange = useCallback((mode: "cockpit" | "diagnostics") => {
    setConsoleMode(mode);
    try {
      localStorage.setItem("driveguard_console_mode", mode);
    } catch {
      // Ignore
    }
  }, []);

  // Auto-detect mobile device on mount
  useEffect(() => {
    if (typeof window === "undefined") return;
    const detectMobile = (applyOrientation: boolean) => {
      const isSmallScreen = window.innerWidth <= 768;
      const isMobileUA = /Android|iPhone|iPad|iPod|webOS|BlackBerry|IEMobile|Opera Mini/i.test(
        navigator.userAgent,
      );
      const mobile = isSmallScreen || isMobileUA;
      setIsMobileDevice(mobile);

      if (applyOrientation && !initialOrientation) {
        setViewOrientation(mobile ? "portrait" : "landscape");
        setFramingMode("cover");
      }
    };

    detectMobile(true);
    const onResize = () => detectMobile(false);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [initialOrientation]);

  return {
    runtimeMode,
    setRuntimeMode,
    viewOrientation,
    setViewOrientation,
    consoleMode,
    handleConsoleModeChange,
    inspectorTab,
    setInspectorTab,
    framingMode,
    setFramingMode,
    isMobileDevice,
  };
}
