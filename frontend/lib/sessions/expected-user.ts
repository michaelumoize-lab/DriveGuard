/**
 * Guards queued browser uploads against an account switch.
 *
 * Offline items are sent with whatever sign-in cookie the browser holds at that moment, which may
 * belong to a different account than the one that recorded the drive (shared browser, second tab).
 * The client states whose data it is; a mismatch is refused so nothing is filed under the wrong
 * account. Clients that do not send the header are unaffected.
 */
export const EXPECTED_USER_HEADER = "x-driveguard-expected-user";

export function isExpectedUserMismatch(headers: Headers, userId: string): boolean {
  const expected = headers.get(EXPECTED_USER_HEADER)?.trim();
  return Boolean(expected) && expected !== userId;
}
