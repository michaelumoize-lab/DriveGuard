"use client";

import { useState, type FormEvent, type ReactNode } from "react";
import Link from "next/link";
import { ArrowLeft, Compass, Plus, Trash2, UserCheck, Wifi, WifiOff } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import type { LocalDriverSlot } from "@/lib/pwa/local-profile-slots";
import type { SensitivityLevel } from "@/lib/sensitivity-level";

const SENSITIVITY_OPTIONS: readonly SensitivityLevel[] = ["RELAXED", "STANDARD", "HIGH"];

interface LocalMonitorHeaderProps {
  storageMode: string;
  isOnline: boolean;
  slots: LocalDriverSlot[];
  activeSlotId: string;
  onSelectSlot: (slotId: string) => void;
  onCreateSlot: (name: string) => void;
  onClearSlot: () => void;
  sensitivityLevel: SensitivityLevel;
  onSensitivityChange: (level: SensitivityLevel) => void;
  mirrorSuppression: boolean;
  onMirrorSuppressionChange: (isEnabled: boolean) => void;
  isCalibrated: boolean;
  onCalibrate: () => void;
  /** Extra controls at the end of the settings row. */
  children?: ReactNode;
}

/** Title, connection state, driver slots and detection settings of the offline monitor. */
export function LocalMonitorHeader({
  storageMode,
  isOnline,
  slots,
  activeSlotId,
  onSelectSlot,
  onCreateSlot,
  onClearSlot,
  sensitivityLevel,
  onSensitivityChange,
  mirrorSuppression,
  onMirrorSuppressionChange,
  isCalibrated,
  onCalibrate,
  children,
}: LocalMonitorHeaderProps) {
  const [newSlotName, setNewSlotName] = useState("");
  const [showNewSlotInput, setShowNewSlotInput] = useState(false);

  const handleCreateSlot = (event: FormEvent) => {
    event.preventDefault();
    onCreateSlot(newSlotName);
    setNewSlotName("");
    setShowNewSlotInput(false);
  };

  return (
    <header className="rounded-2xl border border-border/80 bg-card/80 backdrop-blur-xs p-3.5 sm:p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex items-center gap-2.5 min-w-0">
          <Button
            asChild
            variant="outline"
            size="sm"
            className="min-h-11 sm:h-9 sm:min-h-0 px-3 shrink-0"
          >
            <Link href="/">
              <ArrowLeft className="size-4 mr-1.5" aria-hidden="true" />
              Home
            </Link>
          </Button>
          <div className="min-w-0">
            <h1 className="text-base sm:text-lg font-bold tracking-tight text-foreground truncate">
              Offline Local Monitor
            </h1>
            <p className="text-xs text-muted-foreground text-pretty">
              On-device MediaPipe WASM · Device-isolated IndexedDB storage ({storageMode})
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Badge
            variant="outline"
            className={`text-[11px] font-mono gap-1 ${
              isOnline
                ? "border-emerald-500/40 text-emerald-600 dark:text-emerald-400 bg-emerald-500/10"
                : "border-amber-500/40 text-amber-600 dark:text-amber-400 bg-amber-500/10"
            }`}
          >
            {isOnline ? (
              <>
                <Wifi className="size-3" aria-hidden="true" />
                ONLINE (LOCAL-ONLY MODE)
              </>
            ) : (
              <>
                <WifiOff className="size-3" aria-hidden="true" />
                OFFLINE MODE ACTIVE
              </>
            )}
          </Badge>

          {isOnline && (
            <Button
              asChild
              variant="secondary"
              size="sm"
              className="min-h-11 sm:h-8 sm:min-h-0 text-xs"
            >
              <Link href="/dashboard/live-monitor">Cloud Cockpit</Link>
            </Button>
          )}
        </div>
      </div>

      {/* Local Driver Slot Selector & Privacy Isolation Controls */}
      <div className="pt-2.5 border-t border-border/60 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
            <UserCheck className="size-4 text-primary shrink-0" aria-hidden="true" />
            <label htmlFor="local-slot-select">Driver Slot:</label>
          </div>
          <select
            id="local-slot-select"
            value={activeSlotId}
            onChange={(e) => onSelectSlot(e.target.value)}
            className="min-h-11 sm:h-9 sm:min-h-0 rounded-lg border border-input bg-background px-2.5 text-xs font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {slots.map((slot) => (
              <option key={slot.id} value={slot.id}>
                {slot.label}
              </option>
            ))}
          </select>

          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => setShowNewSlotInput((prev) => !prev)}
            className="min-h-11 sm:h-9 sm:min-h-0 text-xs gap-1"
          >
            <Plus className="size-3.5" aria-hidden="true" />
            New Slot
          </Button>

          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onClearSlot}
            className="min-h-11 sm:h-9 sm:min-h-0 text-xs gap-1 text-destructive hover:text-destructive"
          >
            <Trash2 className="size-3.5" aria-hidden="true" />
            Clear Slot
          </Button>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            role="group"
            aria-label="Sensitivity preset"
            className="inline-flex items-center rounded-lg border border-border bg-muted/50 p-0.5 text-[11px]"
          >
            {SENSITIVITY_OPTIONS.map((preset) => (
              <button
                key={preset}
                type="button"
                aria-pressed={sensitivityLevel === preset}
                onClick={() => onSensitivityChange(preset)}
                className={`min-h-10 sm:min-h-7 px-2.5 rounded-md font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                  sensitivityLevel === preset
                    ? "bg-primary text-primary-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {preset}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer min-h-11 sm:min-h-0">
            <Switch
              checked={mirrorSuppression}
              onCheckedChange={onMirrorSuppressionChange}
              aria-label="Mirror glance dwell suppression"
            />
            <span>Mirror Suppression</span>
          </label>

          <Button
            type="button"
            variant={isCalibrated ? "outline" : "default"}
            size="sm"
            onClick={onCalibrate}
            className="min-h-11 sm:h-9 sm:min-h-0 text-xs gap-1.5"
          >
            <Compass className="size-3.5" aria-hidden="true" />
            {isCalibrated ? "Recalibrate 4-Zone" : "Calibrate 4-Zone"}
          </Button>

          {children}
        </div>
      </div>

      {showNewSlotInput && (
        <form onSubmit={handleCreateSlot} className="flex flex-col sm:flex-row gap-2 pt-1">
          <Input
            type="text"
            value={newSlotName}
            onChange={(e) => setNewSlotName(e.target.value)}
            placeholder="Enter driver slot name (e.g. Commuter)"
            aria-label="New local driver slot name"
            className="min-h-11 sm:h-9 sm:min-h-0 text-xs sm:max-w-xs"
          />
          <Button type="submit" size="sm" className="min-h-11 sm:h-9 sm:min-h-0 text-xs">
            Create Local Slot
          </Button>
        </form>
      )}
    </header>
  );
}
