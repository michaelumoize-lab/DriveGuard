/** Behaviour of the offline monitor: sound gating, driver slots and background pause. */

import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LocalMonitorShell } from "@/components/pwa/local-monitor-shell";
import { DrowsinessState } from "@/lib/ai";
import type { CalibrationFit } from "@/types/telemetry";
import { makeAudio, makeBrowserEngine, makeCamera, makeDetection } from "./monitor-fixtures";

const fakes = vi.hoisted(() => ({
  camera: {} as ReturnType<typeof import("./monitor-fixtures").makeCamera>,
  browser: {} as ReturnType<typeof import("./monitor-fixtures").makeBrowserEngine>,
  audio: {} as ReturnType<typeof import("./monitor-fixtures").makeAudio>,
}));

vi.mock("@/hooks/use-camera", () => ({ useCamera: () => fakes.camera }));
vi.mock("@/hooks/use-driveguard-audio", () => ({ useDriveGuardAudio: () => fakes.audio }));
vi.mock("@/hooks/use-browser-detection", () => ({ useBrowserDetection: () => fakes.browser }));

beforeEach(() => {
  fakes.camera = makeCamera();
  fakes.browser = makeBrowserEngine();
  fakes.audio = makeAudio();
});

async function startMonitoring() {
  const view = render(<LocalMonitorShell />);
  fireEvent.click(screen.getAllByRole("button", { name: /^start/i })[0]);
  await waitFor(() => expect(fakes.browser.startMonitoring).toHaveBeenCalledTimes(1));
  fakes.camera = { ...fakes.camera, cameraState: "active" };
  fakes.browser = { ...fakes.browser, engineStatus: "running", telemetry: makeDetection() };
  view.rerender(<LocalMonitorShell />);
  return view;
}

describe("LocalMonitorShell", () => {
  it("starts on the device only, and stops silently", async () => {
    await startMonitoring();
    expect(fakes.audio.engine.setRiskState).toHaveBeenCalled();
    fakes.audio.engine.resetSilent.mockClear();
    fireEvent.click(screen.getAllByRole("button", { name: /stop/i })[0]);
    expect(fakes.audio.engine.resetSilent).toHaveBeenCalledTimes(1);
    expect(fakes.browser.stopMonitoring).toHaveBeenCalledTimes(1);
    expect(fakes.camera.stopCamera).toHaveBeenCalledTimes(1);
  });

  it("pauses in the background and says why", async () => {
    await startMonitoring();
    vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    act(() => void document.dispatchEvent(new Event("visibilitychange")));
    expect(fakes.browser.pauseMonitoring).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/left the foreground/i)).toBeTruthy();
  });

  it("stops monitoring before changing the driver slot", async () => {
    await startMonitoring();
    fireEvent.click(screen.getByRole("button", { name: /new slot/i }));
    fireEvent.change(screen.getByLabelText(/new local driver slot name/i), {
      target: { value: "Commuter" },
    });
    fireEvent.click(screen.getByRole("button", { name: /create local slot/i }));
    expect(fakes.browser.stopMonitoring).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("option", { name: "Commuter" })).toBeTruthy();
  });

  it("advises recalibrating when the calibration does not fit, with a small note if unchecked", async () => {
    const view = await startMonitoring();
    const showFit = (calibrationFit: CalibrationFit) => {
      fakes.browser = { ...fakes.browser, telemetry: makeDetection({ calibrationFit }) };
      view.rerender(<LocalMonitorShell />);
    };
    showFit({ status: "UNVERIFIED", reason: null, open_ear: null });
    expect(screen.getByText(/calibration fit not checked/i)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Recalibrate" })).toBeNull();

    showFit({ status: "MISMATCH", reason: "TOO_FAR", open_ear: 0.4 });
    fireEvent.click(screen.getByRole("button", { name: "Recalibrate" }));
    expect(fakes.browser.startCalibration).toHaveBeenCalledTimes(1);
  });

  it("keeps the advice for after the drive when an alert never cleared, for that driver only", async () => {
    const view = await startMonitoring();
    fakes.browser = {
      ...fakes.browser,
      telemetry: makeDetection({
        calibrationFit: { status: "MISMATCH", reason: "TOO_CLOSE", open_ear: 0.22 },
        alertState: DrowsinessState.CRITICAL_WARNING,
        reasons: ["SUSTAINED_EYE_CLOSURE"],
      }),
    };
    view.rerender(<LocalMonitorShell />);
    const advice = () => screen.queryByText(/calibration may not fit today/i);
    expect(advice()).toBeNull();

    fireEvent.click(screen.getAllByRole("button", { name: /stop/i })[0]);
    fakes.camera = { ...fakes.camera, cameraState: "stopped" };
    fakes.browser = { ...fakes.browser, engineStatus: "stopped", telemetry: null };
    view.rerender(<LocalMonitorShell />);
    expect(advice()).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /new slot/i }));
    fireEvent.change(screen.getByLabelText(/new local driver slot name/i), {
      target: { value: "Second driver" },
    });
    fireEvent.click(screen.getByRole("button", { name: /create local slot/i }));
    expect(advice()).toBeNull();
  });

  it("silences the alarm when the screen is closed", async () => {
    const view = await startMonitoring();
    fakes.audio.engine.resetSilent.mockClear();
    view.unmount();
    expect(fakes.audio.engine.resetSilent).toHaveBeenCalledTimes(1);
  });
});
