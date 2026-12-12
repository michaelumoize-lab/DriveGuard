import { VideoOff } from "lucide-react";

/** Shown while the camera feed is lost, when nothing can be detected. Also visible in fullscreen. */
export function MonitoringLostBanner({ isFullscreen = false }: { isFullscreen?: boolean }) {
  return (
    <div
      role="alert"
      className={`rounded-2xl border border-rose-400/80 bg-rose-950 text-rose-50 p-4 flex items-start gap-3 ${
        isFullscreen
          ? "fixed z-50 top-[max(1rem,env(safe-area-inset-top,0px))] left-[max(1rem,env(safe-area-inset-left,0px))] right-[max(1rem,env(safe-area-inset-right,0px))] shadow-xl"
          : ""
      }`}
    >
      <VideoOff className="size-6 text-rose-300 shrink-0" aria-hidden="true" />
      <div className="space-y-0.5">
        <p className="font-bold text-base">Monitoring stopped: camera lost</p>
        <p className="text-sm text-rose-100">
          DriveGuard can&apos;t see you and can&apos;t detect drowsiness. When it is safe, check the
          camera connection and restart monitoring.
        </p>
      </div>
    </div>
  );
}
