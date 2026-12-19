import { AlertTriangle, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";

interface PythonTelemetryNoticeProps {
  message: string;
  /** Shown as a Retry button; omitted while Local Python AI is not running. */
  onRetry?: () => void;
}

export function PythonTelemetryNotice({ message, onRetry }: PythonTelemetryNoticeProps) {
  return (
    <div
      role="region"
      aria-label="Local Python Telemetry Notice"
      className="p-3.5 rounded-2xl border border-amber-500/40 bg-amber-500/10 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs"
    >
      <div className="space-y-0.5">
        <div className="font-bold text-foreground flex items-center gap-1.5">
          <AlertTriangle className="size-4 text-amber-500 shrink-0" aria-hidden="true" />
          <span>Local Python Telemetry Stream Issue</span>
        </div>
        <p className="text-muted-foreground">{message}</p>
      </div>
      {onRetry && (
        <Button
          size="sm"
          variant="outline"
          onClick={onRetry}
          className="min-h-11 sm:h-8 sm:min-h-0 text-xs gap-1.5 shrink-0"
        >
          <RefreshCw className="size-3.5" aria-hidden="true" /> Retry Telemetry WS
        </Button>
      )}
    </div>
  );
}
