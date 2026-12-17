"use client";

import { useEffect, useRef } from "react";

/** Actions by key: a lowercase letter, a digit, or "space". */
export type MonitorShortcutActions = Partial<Record<string, () => void>>;

/**
 * Single-key shortcuts for the live monitor, matching the desktop window. Ignored while typing, with
 * a dialog or menu open, and (for Space) on a focused control, which keeps its own meaning.
 */
export function useMonitorShortcuts(actions: MonitorShortcutActions): void {
  const actionsRef = useRef(actions);
  useEffect(() => {
    actionsRef.current = actions;
  });

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.repeat) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const key = event.key === " " ? "space" : event.key.toLowerCase();
      const action = actionsRef.current[key];
      if (!action || isShortcutBlocked(event.target, key)) return;
      event.preventDefault();
      action();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);
}

const TYPING = "input, textarea, select, [contenteditable='true'], [role='combobox']";
const CONTROLS =
  "button, a[href], summary, [role='button'], [role='tab'], [role='switch'], [role='slider']";
const OVERLAYS = "[role='dialog'], [role='alertdialog'], [role='menu'], [role='listbox']";

function isShortcutBlocked(target: EventTarget | null, key: string): boolean {
  if (target instanceof Element) {
    if (target.closest(TYPING)) return true;
    if (key === "space" && target.closest(CONTROLS)) return true;
  }
  return document.querySelector(OVERLAYS) !== null;
}
