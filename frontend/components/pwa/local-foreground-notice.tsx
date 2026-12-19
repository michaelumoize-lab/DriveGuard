import { ShieldAlert } from "lucide-react";

interface LocalForegroundNoticeProps {
  /** Monitoring was paused because the app left the foreground. */
  isSuspended: boolean;
  activeSlotLabel: string;
}

/** Says that phones stop the camera in the background, and when that has just happened. */
export function LocalForegroundNotice({
  isSuspended,
  activeSlotLabel,
}: LocalForegroundNoticeProps) {
  return (
    <div
      role={isSuspended ? "alert" : "note"}
      className={`rounded-xl border px-3.5 py-2.5 text-xs flex items-start gap-2.5 ${
        isSuspended
          ? "border-amber-500/50 bg-amber-500/15 text-amber-800 dark:text-amber-200"
          : "border-border/80 bg-muted/35 text-muted-foreground"
      }`}
    >
      <ShieldAlert className="size-4 text-amber-500 shrink-0 mt-0.5" aria-hidden="true" />
      <div className="space-y-0.5">
        {isSuspended ? (
          <p className="font-semibold text-foreground">
            Monitoring paused when DriveGuard left the foreground. Mobile browsers suspend camera
            feeds when backgrounded or locked—tap Resume to continue.
          </p>
        ) : (
          <p>
            <strong className="text-foreground">Privacy &amp; Foreground Policy:</strong> Video
            stays on your device, and profiles are isolated under &ldquo;{activeSlotLabel}
            &rdquo;. Mobile browsers suspend camera processing if you lock the screen or switch
            apps.
          </p>
        )}
      </div>
    </div>
  );
}
