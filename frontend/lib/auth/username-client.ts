import type { usernameClient } from "better-auth/client/plugins";
import type { createAuthClient } from "better-auth/react";

/**
 * Auth client typed with the username plugin.
 *
 * Replaces the type of the same name from `@better-auth-ui/react` 1.6, which loses the username
 * fields on Better Auth 1.7 (its `usernameClient` is now generic over `displayUsername`).
 */
export type UsernameAuthClient = ReturnType<
  typeof createAuthClient<{
    plugins: [ReturnType<typeof usernameClient<{ displayUsername: true }>>];
  }>
>;
