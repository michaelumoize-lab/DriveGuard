"use client";

import Link from "next/link";
import { ArrowRight, LayoutDashboard, LogIn } from "lucide-react";
import { UserButton } from "@/components/auth/user/user-button";
import { ThemeToggle } from "@/components/theme-toggle";
import { useSession } from "@/lib/auth-client";

import type { User } from "better-auth";

export interface LandingHeaderUser {
  id: string;
  name?: string | null;
  email?: string | null;
  image?: string | null;
  username?: string | null;
  displayUsername?: string | null;
}

interface LandingHeaderAuthProps {
  user?: LandingHeaderUser | null;
  /**
   * For headers with no mobile menu (e.g. /help): on phones keep the theme toggle
   * and show the Dashboard / Sign in button as an icon instead of hiding them.
   */
  compact?: boolean;
}

/**
 * Prefer the server-passed user on first paint (no flicker), then follow the live
 * client session once it has loaded (e.g. after sign-out).
 */
function useEffectiveUser(user?: LandingHeaderUser | null) {
  const { data: clientSession, isPending, error } = useSession();
  return isPending || error ? (user ?? null) : (clientSession?.user ?? null);
}

const primaryCtaClass =
  "min-h-11 md:min-h-9 px-3 sm:px-3.5 py-2 bg-primary hover:bg-primary/90 text-primary-foreground font-semibold text-xs rounded-xl transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 shadow-xs outline-none focus-visible:ring-2 focus-visible:ring-ring";
const signInCtaClass =
  "min-h-11 md:min-h-9 px-3 sm:px-3.5 py-2 text-xs font-semibold text-foreground hover:bg-accent border border-border rounded-xl transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 outline-none focus-visible:ring-2 focus-visible:ring-ring";

/**
 * Header actions. On phones (< sm) only the avatar stays in the bar; the theme
 * toggle and the Dashboard / Sign in button move into the mobile menu
 * (see LandingMobileMenuActions) so they can't collide with the wordmark.
 */
export function LandingHeaderAuth({ user, compact = false }: LandingHeaderAuthProps) {
  const effectiveUser = useEffectiveUser(user);
  const isAuthenticated = !!effectiveUser;
  const mobileHide = compact ? "" : "hidden sm:flex";

  return (
    <div className="flex items-center gap-1.5 sm:gap-2.5">
      <ThemeToggle className={compact ? undefined : "hidden sm:inline-flex"} />

      {isAuthenticated ? (
        <Link
          href="/dashboard"
          aria-label="Dashboard"
          className={`${mobileHide} ${primaryCtaClass} ${compact ? "max-sm:min-w-11 max-sm:justify-center max-sm:px-0" : ""}`}
        >
          <LayoutDashboard className="size-3.5" aria-hidden="true" />
          <span className={compact ? "hidden sm:inline" : undefined}>Dashboard</span>
          <ArrowRight
            className={`size-3.5 ${compact ? "hidden sm:block" : ""}`}
            aria-hidden="true"
          />
        </Link>
      ) : (
        <Link
          href="/auth/sign-in"
          aria-label="Sign in"
          className={`${mobileHide} ${signInCtaClass} ${compact ? "max-sm:min-w-11 max-sm:justify-center max-sm:px-0" : ""}`}
        >
          <LogIn className="size-3.5" aria-hidden="true" />
          <span className={compact ? "hidden sm:inline" : undefined}>Sign In</span>
        </Link>
      )}
      <UserButton
        size="icon"
        className="size-11 md:size-8"
        user={isAuthenticated ? (effectiveUser as User) : null}
      />
    </div>
  );
}

/** Theme toggle and primary action for the phone-only menu drawer. */
export function LandingMobileMenuActions({
  user,
  onNavigate,
}: LandingHeaderAuthProps & { onNavigate?: () => void }) {
  const effectiveUser = useEffectiveUser(user);
  const isAuthenticated = !!effectiveUser;

  return (
    <div className="sm:hidden mt-2 flex items-center gap-2 border-t border-border pt-3">
      {isAuthenticated ? (
        <Link
          href="/dashboard"
          onClick={onNavigate}
          className={`flex-1 justify-center ${primaryCtaClass}`}
        >
          <LayoutDashboard className="size-3.5" aria-hidden="true" />
          <span>Open dashboard</span>
          <ArrowRight className="size-3.5" aria-hidden="true" />
        </Link>
      ) : (
        <Link
          href="/auth/sign-in"
          onClick={onNavigate}
          className={`flex-1 justify-center ${signInCtaClass}`}
        >
          <LogIn className="size-3.5" aria-hidden="true" />
          <span>Sign In</span>
        </Link>
      )}
      <ThemeToggle className="border border-border rounded-xl" align="end" />
    </div>
  );
}
