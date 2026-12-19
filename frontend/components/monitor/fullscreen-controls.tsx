import { Crop, Minimize2, Volume2, VolumeX } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { AudioDisplayStatus } from "@/hooks/use-driveguard-audio";

interface FullscreenControlsProps {
  isRunning: boolean;
  audioStatus: AudioDisplayStatus;
  isMuted: boolean;
  framingMode: "cover" | "fit";
  onStop: () => void;
  onUnlockAudio: () => void;
  onToggleMute: () => void;
  onToggleFraming: () => void;
  onExitFullscreen: () => void;
}

/** The few large buttons a driver can reach while the camera fills the screen. */
export function FullscreenControls({
  isRunning,
  audioStatus,
  isMuted,
  framingMode,
  onStop,
  onUnlockAudio,
  onToggleMute,
  onToggleFraming,
  onExitFullscreen,
}: FullscreenControlsProps) {
  return (
    <>
      {isRunning ? (
        <Button
          variant="secondary"
          onClick={onStop}
          className="min-h-11 px-4"
        >
          Stop
        </Button>
      ) : (
        <span />
      )}
      <div className="flex items-center gap-2">
        {audioStatus === "blocked" ? (
          <Button
            size="icon"
            variant="secondary"
            onClick={onUnlockAudio}
            className="size-11"
            title="Enable alert sound"
            aria-label="Enable alert sound"
          >
            <VolumeX aria-hidden="true" />
          </Button>
        ) : (
          <Button
            size="icon"
            variant="secondary"
            onClick={onToggleMute}
            className="size-11"
            title={
              isMuted
                ? "Unmute alert audio"
                : "Mute alert audio (the critical alarm still sounds)"
            }
            aria-label={
              isMuted
                ? "Unmute alert audio"
                : "Mute alert audio (the critical alarm still sounds)"
            }
          >
            {isMuted ? (
              <VolumeX aria-hidden="true" />
            ) : (
              <Volume2 aria-hidden="true" />
            )}
          </Button>
        )}
        <Button
          size="icon"
          variant="secondary"
          onClick={onToggleFraming}
          className="size-11"
          title={
            framingMode === "cover" ? "Show the whole picture" : "Fill the screen"
          }
          aria-label={
            framingMode === "cover" ? "Show the whole picture" : "Fill the screen"
          }
        >
          <Crop aria-hidden="true" />
        </Button>
        <Button
          size="icon"
          variant="secondary"
          onClick={onExitFullscreen}
          className="size-11"
          title="Exit fullscreen"
          aria-label="Exit fullscreen"
        >
          <Minimize2 aria-hidden="true" />
        </Button>
      </div>
    </>
  );
}
