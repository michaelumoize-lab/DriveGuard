"use client";

import { useCallback, useState } from "react";
import { toast } from "sonner";
import type { useCamera } from "@/hooks/use-camera";
import type { CapturedFrame } from "@/types/camera";

/** Takes a still picture from the browser camera and shows it in the preview dialog. */
export function useCameraSnapshot(
  { cameraState, captureSnapshot }: ReturnType<typeof useCamera>,
  isPortrait: boolean
) {
  const [snapshot, setSnapshot] = useState<CapturedFrame | null>(null);
  const [isSnapshotOpen, setIsSnapshotOpen] = useState(false);
  const [isCapturing, setIsCapturing] = useState(false);

  const handleCaptureSnapshot = useCallback(async () => {
    if (cameraState !== "active") {
      toast.error("Camera must be active to capture a frame snapshot.");
      return;
    }
    setIsCapturing(true);
    try {
      const frame = await captureSnapshot({
        format: "image/jpeg",
        quality: 0.92,
        cropToAspectRatio: isPortrait ? 9 / 16 : undefined,
      });
      if (!frame) return;
      setSnapshot(frame);
      setIsSnapshotOpen(true);
      toast.success(
        `Captured ${frame.width}×${frame.height} frame (${(frame.sizeBytes / 1024).toFixed(0)} KB)`
      );
    } catch {
      toast.error("Error occurred while capturing frame.");
    } finally {
      setIsCapturing(false);
    }
  }, [cameraState, captureSnapshot, isPortrait]);

  const closeSnapshot = useCallback(() => setIsSnapshotOpen(false), []);
  const clearSnapshot = useCallback(() => {
    setSnapshot(null);
    setIsSnapshotOpen(false);
  }, []);

  return {
    snapshot,
    isSnapshotOpen,
    isCapturing,
    handleCaptureSnapshot,
    closeSnapshot,
    clearSnapshot,
  };
}
