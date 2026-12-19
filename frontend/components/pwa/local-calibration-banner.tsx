import { Compass, FastForward, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { useBrowserDetection } from "@/hooks/use-browser-detection";

interface LocalCalibrationBannerProps {
  calibration: ReturnType<typeof useBrowserDetection>["calibration"];
  onStart: () => void;
  onSkip: () => void;
  onCancel: () => void;
}

/** Guides the driver through the four calibration zones. */
export function LocalCalibrationBanner({
  calibration,
  onStart,
  onSkip,
  onCancel,
}: LocalCalibrationBannerProps) {
  const activeStep = calibration && !calibration.isCompleted ? calibration : null;

  return (
    <div className="rounded-xl border border-primary/40 bg-primary/10 p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 text-xs">
      <div className="space-y-0.5 min-w-0">
        <p className="font-semibold text-foreground flex items-center gap-1.5">
          <Compass className="size-3.5 text-primary shrink-0" aria-hidden="true" />
          <span>
            {activeStep
              ? `Zone ${activeStep.stepIndex}/${activeStep.totalSteps}: ${activeStep.currentZone}`
              : "4-Zone Local Calibration Ready"}
          </span>
        </p>
        <p className="text-muted-foreground text-pretty">
          {calibration?.guidanceText ??
            "Start monitoring, keep your eyes open naturally, and follow each gaze prompt."}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2 shrink-0">
        {activeStep ? (
          <>
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={onSkip}
              className="min-h-11 sm:h-8 sm:min-h-0 text-xs gap-1"
            >
              <FastForward className="size-3.5" aria-hidden="true" />
              Skip Step
            </Button>
            <Button
              type="button"
              size="sm"
              variant="destructive"
              onClick={onCancel}
              className="min-h-11 sm:h-8 sm:min-h-0 text-xs gap-1"
            >
              <Square className="size-3.5" aria-hidden="true" />
              Cancel
            </Button>
          </>
        ) : (
          <Button
            type="button"
            size="sm"
            onClick={onStart}
            className="min-h-11 sm:h-8 sm:min-h-0 text-xs"
          >
            Start Calibration
          </Button>
        )}
      </div>
    </div>
  );
}
