import { TriangleAlert } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import type { CalibrationFitNoticeKind } from "@/hooks/use-calibration-fit-notice";
import { cn } from "@/lib/utils";

interface CalibrationFitNoticeProps {
  kind: CalibrationFitNoticeKind;
  onRecalibrate: () => void;
  onDismiss: () => void;
  /** Solid background, for showing it over a fullscreen camera. */
  overCamera?: boolean;
}

/** Advice that the saved calibration may not fit today. Silent, and never shown during an alert. */
export function CalibrationFitNotice({
  kind,
  onRecalibrate,
  onDismiss,
  overCamera = false,
}: CalibrationFitNoticeProps) {
  if (kind === null) return null;
  if (kind === "unverified") {
    // A small note, not worth covering the camera for.
    return overCamera ? null : (
      <p role="status" className="px-1 text-xs text-muted-foreground">
        Calibration fit not checked: your eyes weren&apos;t clearly visible for long enough.
      </p>
    );
  }
  return (
    <Alert
      role="status"
      className={cn(
        "flex flex-wrap items-center justify-between gap-3 border-warning/60 px-4 py-3",
        overCamera ? "pointer-events-auto mx-auto max-w-3xl bg-background/90" : "bg-warning/10"
      )}
    >
      <div className="flex min-w-0 flex-1 basis-60 items-start gap-2.5">
        <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden="true" />
        <div className="min-w-0">
          <AlertTitle>Your calibration may not fit today</AlertTitle>
          <AlertDescription>When you&apos;re parked and alert, recalibrate.</AlertDescription>
        </div>
      </div>
      <div className="flex gap-2">
        <Button type="button" onClick={onRecalibrate} className="min-h-11 px-4">
          Recalibrate
        </Button>
        <Button type="button" variant="ghost" onClick={onDismiss} className="min-h-11 px-4">
          Dismiss
        </Button>
      </div>
    </Alert>
  );
}
