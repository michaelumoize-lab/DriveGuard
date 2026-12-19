"use client";

import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import {
  clearAndRemoveLocalSlot,
  createLocalDriverSlot,
  DEFAULT_LOCAL_SLOT_ID,
  getActiveLocalSlotId,
  listLocalDriverSlots,
  setActiveLocalSlotId,
  type LocalDriverSlot,
} from "@/lib/pwa/local-profile-slots";

const DEFAULT_SLOT: LocalDriverSlot = {
  id: DEFAULT_LOCAL_SLOT_ID,
  label: "Local Driver 1",
  createdAt: "2026-01-01T00:00:00.000Z",
};

/**
 * Driver slots of the offline monitor: each keeps its own calibration on this device.
 *
 * Monitoring must be stopped before the slot changes, so one driver is never measured against
 * another driver's calibration. That is the caller's job.
 */
export function useLocalDriverSlots() {
  const [slots, setSlots] = useState<LocalDriverSlot[]>([DEFAULT_SLOT]);
  const [activeSlotId, setActiveSlotId] = useState(DEFAULT_LOCAL_SLOT_ID);

  // Read after mounting: the server has no access to this device's storage.
  useEffect(() => {
    queueMicrotask(() => {
      const loadedSlots = listLocalDriverSlots();
      setSlots(loadedSlots);
      setActiveSlotId(getActiveLocalSlotId(loadedSlots));
    });
  }, []);

  const labelOf = (id: string) => slots.find((slot) => slot.id === id)?.label;

  const selectSlot = (slotId: string) => {
    setActiveLocalSlotId(slotId);
    setActiveSlotId(slotId);
    toast.info(`Switched local profile slot to ${labelOf(slotId) ?? "driver"}.`);
  };

  const createSlot = useCallback((name: string) => {
    const { slots: updated, created } = createLocalDriverSlot(name);
    setSlots(updated);
    setActiveSlotId(created.id);
    toast.success(`Created isolated local profile "${created.label}".`);
  }, []);

  const clearActiveSlot = async () => {
    const label = labelOf(activeSlotId) ?? "current slot";
    const { slots: remaining, activeId } = await clearAndRemoveLocalSlot(activeSlotId);
    setSlots(remaining);
    setActiveSlotId(activeId);
    toast.success(`Cleared calibration data for "${label}".`);
  };

  return {
    slots,
    activeSlotId,
    activeSlotLabel: labelOf(activeSlotId) ?? DEFAULT_SLOT.label,
    selectSlot,
    createSlot,
    clearActiveSlot,
  };
}
