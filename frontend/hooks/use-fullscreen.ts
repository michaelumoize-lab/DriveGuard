"use client";

import { useCallback, useEffect, useState, type RefObject } from "react";

/**
 * Fullscreen state and toggle for one element, kept in sync with the browser (for example when the
 * user leaves fullscreen with Escape).
 *
 * `onUnavailable` runs when the browser refuses fullscreen. Without it the screen still switches
 * to its fullscreen layout, filling the window instead (iPhone browsers have no fullscreen API).
 */
export function useFullscreen(
  containerRef: RefObject<HTMLElement | null>,
  onUnavailable?: () => void
) {
  const [isFullscreen, setIsFullscreen] = useState(false);

  useEffect(() => {
    const syncState = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", syncState);
    return () => document.removeEventListener("fullscreenchange", syncState);
  }, []);

  const toggleFullscreen = useCallback(async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await containerRef.current?.requestFullscreen();
      }
    } catch {
      if (onUnavailable) onUnavailable();
      else setIsFullscreen((prev) => !prev);
    }
  }, [containerRef, onUnavailable]);

  return { isFullscreen, toggleFullscreen };
}
