import { Download } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { DriverBehaviourProfileData } from "@/lib/ai";

interface LocalExportCardProps {
  isCalibrated: boolean;
  activeProfile: DriverBehaviourProfileData | null;
  activeSlotLabel: string;
  cameraCount: number;
  recordedFrameCount: number;
  onExport: () => void;
}

/** Calibration saved on this device, and the download of the recorded measurements. */
export function LocalExportCard({
  isCalibrated,
  activeProfile,
  activeSlotLabel,
  cameraCount,
  recordedFrameCount,
  onExport,
}: LocalExportCardProps) {
  return (
    <div>
      <div className="rounded-2xl border border-border/80 bg-card/80 p-4 space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-foreground text-sm">
              Device-Local Calibration &amp; Export
            </h2>
            <p className="text-muted-foreground">
              {isCalibrated && activeProfile
                ? `Calibrated baseline EAR ${activeProfile.centerEarMedian.toFixed(
                    3,
                  )} stored locally for ${activeSlotLabel}.`
                : `No 4-zone calibration saved yet for ${activeSlotLabel}.`}
            </p>
          </div>
          <Badge variant="outline" className="font-mono text-[10px]">
            {isCalibrated ? "LOCAL PROFILE READY" : "CALIBRATION REQUIRED"}
          </Badge>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-border/60">
          <span className="font-mono text-muted-foreground tabular-nums">
            {cameraCount} camera(s) · {recordedFrameCount} local frames buffered
          </span>
          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={onExport}
            disabled={recordedFrameCount === 0}
            className="min-h-11 sm:h-8 sm:min-h-0 gap-1.5 text-xs"
          >
            <Download className="size-3.5" aria-hidden="true" />
            Export .jsonl
          </Button>
        </div>
      </div>
    </div>
  );
}
