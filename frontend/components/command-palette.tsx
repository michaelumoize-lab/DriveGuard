"use client";

import React, { useEffect, useState, useCallback } from "react";
import { useRouter } from "next/navigation";
import { useTheme } from "next-themes";
import {
  CommandDialog,
  CommandInput,
  CommandList,
  CommandEmpty,
  CommandGroup,
  CommandItem,
  CommandSeparator,
  CommandShortcut,
} from "@/components/ui/command";
import {
  LayoutDashboard,
  Camera,
  Eye,
  History,
  ShieldAlert,
  Settings,
  Sun,
  Moon,
  Laptop,
  Search,
  Sparkles,
  CircleHelp,
  Check,
  BarChart3,
  Cpu,
  Brain,
  Video,
} from "lucide-react";

export function CommandPalette() {
  const [open, setOpen] = useState(false);
  const router = useRouter();
  const { theme, setTheme } = useTheme();

  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if ((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setOpen((prev) => !prev);
      }
    };

    document.addEventListener("keydown", down);
    return () => document.removeEventListener("keydown", down);
  }, []);

  const runCommand = useCallback((command: () => void) => {
    setOpen(false);
    command();
  }, []);

  return (
    <>
      <CommandDialog open={open} onOpenChange={setOpen}>
        <CommandInput placeholder="Type a command, page, or search term..." />
        <CommandList className="max-h-80">
          <CommandEmpty>No matching command or destination found.</CommandEmpty>

          {/* Quick Actions */}
          <CommandGroup heading="Quick Actions">
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/live-monitor"))}
              className="gap-2.5 cursor-pointer"
            >
              <Camera className="w-4 h-4 text-primary" />
              <span>Launch Live Driver Monitor</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/calibration"))}
              className="gap-2.5 cursor-pointer"
            >
              <Eye className="w-4 h-4 text-emerald-500" />
              <span>Run 4-Zone Pose Calibration Wizard</span>
            </CommandItem>
          </CommandGroup>

          <CommandSeparator />

          {/* Navigation */}
          <CommandGroup heading="Navigation">
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard"))}
              className="gap-2.5 cursor-pointer"
            >
              <LayoutDashboard className="w-4 h-4 text-muted-foreground" />
              <span>Driver Safety Overview Dashboard</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/sessions"))}
              className="gap-2.5 cursor-pointer"
            >
              <History className="w-4 h-4 text-muted-foreground" />
              <span>Driving Session History & Analytics</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/alerts"))}
              className="gap-2.5 cursor-pointer"
            >
              <ShieldAlert className="w-4 h-4 text-muted-foreground" />
              <span>Drowsiness & Safety Alert Logs</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/project-overview"))}
              className="gap-2.5 cursor-pointer"
            >
              <Sparkles className="w-4 h-4 text-muted-foreground" />
              <span>AI Architecture & Research Overview</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/help"))}
              className="gap-2.5 cursor-pointer"
            >
              <CircleHelp className="w-4 h-4 text-muted-foreground" />
              <span>System Guide & Troubleshooting</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/settings/account"))}
              className="gap-2.5 cursor-pointer"
            >
              <Settings className="w-4 h-4 text-muted-foreground" />
              <span>Driver Preferences & Account Settings</span>
            </CommandItem>
          </CommandGroup>

          <CommandSeparator />

          {/* Research & System */}
          <CommandGroup heading="Research & System">
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/benchmarks"))}
              className="gap-2.5 cursor-pointer"
            >
              <BarChart3 className="w-4 h-4 text-muted-foreground" />
              <span>Historical Benchmarks</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/hardware"))}
              className="gap-2.5 cursor-pointer"
            >
              <Cpu className="w-4 h-4 text-muted-foreground" />
              <span>Hardware Co-Processor (ESP32)</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/camera-simulation"))}
              className="gap-2.5 cursor-pointer"
            >
              <Video className="w-4 h-4 text-muted-foreground" />
              <span>Camera Simulation</span>
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => router.push("/dashboard/defense-guide"))}
              className="gap-2.5 cursor-pointer"
            >
              <Brain className="w-4 h-4 text-muted-foreground" />
              <span>Defense Companion</span>
            </CommandItem>
          </CommandGroup>

          <CommandSeparator />

          {/* Theme Preferences */}
          <CommandGroup heading="Theme Preferences">
            <CommandItem
              onSelect={() => runCommand(() => setTheme("light"))}
              className="gap-2.5 cursor-pointer flex items-center justify-between"
            >
              <div className="flex items-center gap-2.5">
                <Sun className="w-4 h-4 text-amber-500" />
                <span>Light Mode</span>
              </div>
              {theme === "light" && <Check className="w-3.5 h-3.5 text-primary" />}
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => setTheme("dark"))}
              className="gap-2.5 cursor-pointer flex items-center justify-between"
            >
              <div className="flex items-center gap-2.5">
                <Moon className="w-4 h-4 text-blue-400" />
                <span>Dark Mode</span>
              </div>
              {theme === "dark" && <Check className="w-3.5 h-3.5 text-primary" />}
            </CommandItem>
            <CommandItem
              onSelect={() => runCommand(() => setTheme("system"))}
              className="gap-2.5 cursor-pointer flex items-center justify-between"
            >
              <div className="flex items-center gap-2.5">
                <Laptop className="w-4 h-4 text-muted-foreground" />
                <span>System Default</span>
              </div>
              {theme === "system" && <Check className="w-3.5 h-3.5 text-primary" />}
            </CommandItem>
          </CommandGroup>
        </CommandList>
      </CommandDialog>
    </>
  );
}

export function CommandPaletteTrigger() {
  const [mounted, setMounted] = useState(false);
  const [isMac, setIsMac] = useState(false);

  useEffect(() => {
    setMounted(true);
    setIsMac(navigator?.platform?.toUpperCase()?.indexOf("MAC") >= 0);
  }, []);

  const handleClick = () => {
    const event = new KeyboardEvent("keydown", {
      key: "k",
      metaKey: true,
      ctrlKey: true,
      bubbles: true,
    });
    document.dispatchEvent(event);
  };

  return (
    <button
      onClick={handleClick}
      type="button"
      className="hidden md:flex items-center gap-2 h-8 px-3 rounded-xl border border-input bg-muted/40 hover:bg-muted text-muted-foreground hover:text-foreground text-xs transition-colors shadow-2xs cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      <Search className="size-3.5 text-muted-foreground" aria-hidden="true" />
      <span className="font-normal">Search or Jump to…</span>
      <kbd className="pointer-events-none inline-flex h-4 select-none items-center gap-0.5 rounded border border-border bg-background px-1.5 font-mono text-[10px] font-medium text-muted-foreground ml-2">
        {mounted && isMac ? "⌘K" : "Ctrl+K"}
      </kbd>
    </button>
  );
}
