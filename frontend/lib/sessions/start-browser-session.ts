import { EXPECTED_USER_HEADER } from "@/lib/sessions/expected-user";

/**
 * Opens a Browser AI driving session on the server.
 *
 * @returns The session code, or `null` when the server answered without one.
 * @throws When the server cannot be reached or refuses, so the caller can go offline.
 */
export async function requestBrowserSession(
  driverId: string,
  device: string
): Promise<string | null> {
  const response = await fetch("/api/sessions/start", {
    method: "POST",
    headers: { "Content-Type": "application/json", [EXPECTED_USER_HEADER]: driverId },
    body: JSON.stringify({ engineType: "BROWSER", mode: "HYBRID", device }),
  });
  if (!response.ok) {
    throw new Error(`Session start returned HTTP ${response.status}`);
  }
  const data = await response.json();
  return data?.sessionCode ?? null;
}
