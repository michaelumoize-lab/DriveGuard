/** Behaviour of the main Live Monitor screen: sessions, sound gating, alerts and engine switching. */

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { UnifiedLiveMonitor } from "@/components/monitor/unified-live-monitor";
import { SidebarProvider } from "@/components/ui/sidebar";
import {
  DrowsinessState,
  type AlertTransition,
  type DecisionResult,
  type DetectionTelemetry,
} from "@/lib/ai";
import type { SafetyEvent } from "@/types/telemetry";
import {
  makeAudio,
  makeBrowserEngine,
  makeCamera,
  makeDetection,
  makePythonEngine,
} from "./monitor-fixtures";

type SafetyAlertHandler = (
  decision: DecisionResult,
  telemetry: DetectionTelemetry,
  transition?: AlertTransition
) => void;

const fakes = vi.hoisted(() => ({
  camera: {} as ReturnType<typeof import("./monitor-fixtures").makeCamera>,
  browser: {} as ReturnType<typeof import("./monitor-fixtures").makeBrowserEngine>,
  python: {} as ReturnType<typeof import("./monitor-fixtures").makePythonEngine>,
  audio: {} as ReturnType<typeof import("./monitor-fixtures").makeAudio>,
  onSafetyAlert: undefined as unknown,
  onSafetyEvent: undefined as unknown,
}));

vi.mock("@/hooks/use-camera", () => ({ useCamera: () => fakes.camera }));
vi.mock("@/hooks/use-driveguard-audio", () => ({ useDriveGuardAudio: () => fakes.audio }));
vi.mock("@/hooks/use-browser-detection", () => ({
  useBrowserDetection: (options: { onSafetyAlert: unknown }) => {
    fakes.onSafetyAlert = options.onSafetyAlert;
    return fakes.browser;
  },
}));
vi.mock("@/hooks/use-python-local-engine", () => ({
  usePythonLocalEngine: (options: { onSafetyEvent: unknown }) => {
    fakes.onSafetyEvent = options.onSafetyEvent;
    return fakes.python;
  },
}));
vi.mock("@/lib/monitor/preflight-handshake", () => ({
  runPreFlightHandshake: async () => ({
    canStart: true,
    failedSubsystems: [],
    persistenceMode: "ONLINE",
  }),
}));

const fetchMock = vi.fn<typeof fetch>();

function monitor(props: React.ComponentProps<typeof UnifiedLiveMonitor> = {}) {
  return (
    <SidebarProvider>
      <UnifiedLiveMonitor driverId="user_1" {...props} />
    </SidebarProvider>
  );
}

/** Starts Browser AI through the Start button and waits for the session to open. */
async function startBrowserSession() {
  const view = render(monitor());
  fireEvent.click(screen.getAllByRole("button", { name: /^start/i })[0]);
  await waitFor(() =>
    expect(fetchMock).toHaveBeenCalledWith("/api/sessions/start", expect.anything())
  );
  await waitFor(() => expect(fakes.browser.setSessionCode).toHaveBeenCalledWith("S-1"));
  fakes.camera = { ...fakes.camera, cameraState: "active" };
  fakes.browser = { ...fakes.browser, engineStatus: "running", telemetry: makeDetection() };
  view.rerender(monitor());
  return view;
}

const criticalDecision = {
  state: DrowsinessState.CRITICAL_WARNING,
  isAlertRecovering: false,
} as DecisionResult;

beforeEach(() => {
  fakes.camera = makeCamera();
  fakes.browser = makeBrowserEngine();
  fakes.python = makePythonEngine();
  fakes.audio = makeAudio();
  fetchMock.mockReset();
  fetchMock.mockImplementation(async () => Response.json({ sessionCode: "S-1" }));
  vi.stubGlobal("fetch", fetchMock);
  window.history.replaceState(null, "", "/dashboard/live-monitor");
});

describe("UnifiedLiveMonitor", () => {
  it("opens a session, allows sound only then, and silences it on stop", async () => {
    await startBrowserSession();
    const alert = fakes.onSafetyAlert as SafetyAlertHandler;
    act(() => alert(criticalDecision, makeDetection()));
    expect(fakes.audio.engine.setRiskState).toHaveBeenCalledWith(
      "CRITICAL",
      expect.any(String),
      expect.any(Number),
      expect.objectContaining({ criticalLive: true })
    );
    expect(screen.getAllByRole("alert")[0].textContent).toMatch(/Critical drowsiness alert/);

    fakes.audio.engine.resetSilent.mockClear();
    fakes.audio.engine.setRiskState.mockClear();
    fireEvent.click(screen.getAllByRole("button", { name: /stop/i })[0]);
    await waitFor(() => expect(fakes.camera.stopCamera).toHaveBeenCalled());
    expect(fakes.browser.queueSessionEnd).toHaveBeenCalledTimes(1);
    expect(fakes.audio.engine.resetSilent).toHaveBeenCalledTimes(2);

    act(() => alert(criticalDecision, makeDetection()));
    expect(fakes.audio.engine.setRiskState).not.toHaveBeenCalled();
  });

  it("plays no alert sound before monitoring starts", () => {
    render(monitor());
    act(() => (fakes.onSafetyAlert as SafetyAlertHandler)(criticalDecision, makeDetection()));
    expect(fakes.audio.engine.setRiskState).not.toHaveBeenCalled();
  });

  it("falls back to an offline session when the server cannot be reached", async () => {
    fetchMock.mockRejectedValue(new TypeError("offline"));
    render(monitor());
    fireEvent.click(screen.getAllByRole("button", { name: /^start/i })[0]);
    await waitFor(() => expect(fakes.browser.startOfflineSession).toHaveBeenCalledTimes(1));
  });

  it("ends the session once on page close, not when the session timer ticks", async () => {
    const view = await startBrowserSession();
    for (const streamDurationSec of [66, 67, 68]) {
      fakes.camera = { ...fakes.camera, streamDurationSec };
      view.rerender(monitor());
    }
    expect(fakes.browser.queueSessionEnd).not.toHaveBeenCalled();
    act(() => void window.dispatchEvent(new Event("pagehide")));
    view.unmount();
    expect(fakes.browser.queueSessionEnd).toHaveBeenCalledTimes(1);
    expect(fakes.audio.engine.resetSilent).toHaveBeenCalled();
  });

  it("pauses when the tab is hidden and waits for the driver to resume", async () => {
    const view = await startBrowserSession();
    vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    act(() => void document.dispatchEvent(new Event("visibilitychange")));
    expect(fakes.browser.pauseMonitoring).toHaveBeenCalledTimes(1);
    expect(fakes.camera.pauseCamera).toHaveBeenCalledTimes(1);

    fakes.camera = { ...fakes.camera, cameraState: "paused" };
    view.rerender(monitor());
    expect(screen.getByText(/tab was hidden/i)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /resume monitoring/i }));
    expect(fakes.browser.resumeMonitoring).toHaveBeenCalledTimes(1);
  });

  it("uses the Python camera without asking the browser for one, and logs an alert once", async () => {
    const view = render(monitor({ initialRuntimeMode: "python-local" }));
    fireEvent.click(screen.getAllByRole("button", { name: /^start/i })[0]);
    await waitFor(() => expect(fakes.python.start).toHaveBeenCalledTimes(1));
    expect(fakes.camera.startCamera).not.toHaveBeenCalled();

    const event = {
      event_id: "evt-1",
      new_state: "WARNING",
      timestamp: 1_700_000_000,
      metrics: { ear: 0.2, perclos: 15 },
    } as unknown as SafetyEvent;
    act(() => (fakes.onSafetyEvent as (e: SafetyEvent) => void)(event));
    act(() => (fakes.onSafetyEvent as (e: SafetyEvent) => void)(event));
    expect(fakes.audio.engine.setRiskState).toHaveBeenCalledTimes(1);
    view.unmount();
  });

  it("stops the browser camera before switching to Python", async () => {
    render(monitor({ initialConsoleMode: "diagnostics", initialInspectorTab: "setup" }));
    fireEvent.click(screen.getByRole("button", { name: /python/i }));
    await waitFor(() => expect(fakes.camera.stopCamera).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(localStorage.getItem("driveguard_runtime_mode")).toBe("python-local")
    );
  });

  it("advises recalibrating when the calibration does not fit, but never over an alert", async () => {
    const view = await startBrowserSession();
    const showTelemetry = (overrides: Partial<DetectionTelemetry>) => {
      fakes.browser = { ...fakes.browser, telemetry: makeDetection(overrides) };
      view.rerender(monitor());
    };
    const mismatch = { status: "MISMATCH", reason: "TOO_CLOSE", open_ear: 0.22 } as const;
    const advice = () =>
      screen.queryByText(/calibration may not fit today/i)?.closest<HTMLElement>("[role=status]") ??
      null;
    expect(advice()).toBeNull();

    showTelemetry({
      calibrationFit: mismatch,
      alertState: DrowsinessState.CRITICAL_WARNING,
      reasons: ["SUSTAINED_EYE_CLOSURE"],
    });
    expect(advice()).toBeNull();

    fakes.audio.engine.setRiskState.mockClear();
    showTelemetry({ calibrationFit: mismatch });
    expect(advice()).toBeTruthy();
    expect(fakes.audio.engine.setRiskState).not.toHaveBeenCalledWith(
      expect.stringMatching(/WARNING|CRITICAL/),
      undefined,
      expect.any(Number),
      expect.anything()
    );
    fireEvent.click(within(advice()!).getByRole("button", { name: "Recalibrate" }));
    expect(fakes.browser.startCalibration).toHaveBeenCalledTimes(1);

    fireEvent.click(within(advice()!).getByRole("button", { name: "Dismiss" }));
    expect(advice()).toBeNull();
    showTelemetry({ calibrationFit: mismatch, frameId: 2 });
    expect(advice()).toBeNull();

    // A new check (after a resume) may advise again.
    showTelemetry({ calibrationFit: { status: "CHECKING", reason: null, open_ear: null } });
    showTelemetry({ calibrationFit: mismatch, frameId: 3 });
    expect(advice()).toBeTruthy();
  });

  it("starts, switches view and opens help from the keyboard", async () => {
    render(monitor());
    fireEvent.keyDown(window, { key: "d", code: "KeyD" });
    expect(await screen.findByRole("tabpanel")).toBeTruthy();
    expect(new URL(window.location.href).searchParams.get("mode")).toBe("inspector");
    fireEvent.keyDown(window, { key: " ", code: "Space" });
    await waitFor(() => expect(fakes.camera.startCamera).toHaveBeenCalledTimes(1));
  });
});
