import type { Metadata } from "next";
import { headers } from "next/headers";
import Link from "next/link";
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Clock,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  REPORT_DISCLAIMER_TEXT,
  REPORT_INTEGRITY_NOTE,
  ReportSigningConfigError,
  verifyPublicReportToken,
  type PublicVerificationOutcome,
  type VerificationStatus,
} from "@/lib/reports";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "Verify Session Report",
  description: "Public tamper-evident verification status for a DriveGuard driving session report.",
  robots: {
    index: false,
    follow: false,
    nocache: true,
    googleBot: {
      index: false,
      follow: false,
    },
  },
};

interface VerifyPageProps {
  params: Promise<{ token: string }>;
}

function extractClientIp(hdrs: Headers): string {
  const xff = hdrs.get("x-forwarded-for");
  if (xff) {
    const first = xff.split(",")[0]?.trim();
    if (first) return first;
  }
  const realIp = hdrs.get("x-real-ip")?.trim();
  if (realIp) return realIp;
  return "unknown";
}

function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) return `${hrs}h ${mins}m ${secs}s`;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}

function formatUtcStartTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toISOString().slice(11, 19)} UTC`;
}

interface StatusPresentation {
  label: string;
  headline: string;
  summary: string;
  badgeVariant: "default" | "secondary" | "destructive" | "outline";
  badgeClassName?: string;
  Icon: typeof CheckCircle2;
  iconClassName: string;
}

function getStatusPresentation(status: VerificationStatus): StatusPresentation {
  switch (status) {
    case "VERIFIED":
      return {
        label: "Verified",
        headline: "Report Integrity Verified",
        summary:
          "The SHA-256 hash chain matches the stored session alerts and the Ed25519 server signature is valid.",
        badgeVariant: "outline",
        badgeClassName: "border-emerald-500/50 text-emerald-600 dark:text-emerald-400",
        Icon: CheckCircle2,
        iconClassName: "text-emerald-600 dark:text-emerald-400",
      };
    case "REVOKED":
      return {
        label: "Revoked",
        headline: "Verification Code Revoked",
        summary:
          "The driver who created this session report has revoked its verification link.",
        badgeVariant: "destructive",
        Icon: Ban,
        iconClassName: "text-destructive",
      };
    case "EXPIRED":
      return {
        label: "Expired",
        headline: "Verification Link Expired",
        summary: "This report verification link is past its expiration date.",
        badgeVariant: "secondary",
        Icon: Clock,
        iconClassName: "text-muted-foreground",
      };
    case "RATE_LIMITED":
      return {
        label: "Rate limited",
        headline: "Too Many Verification Attempts",
        summary:
          "Verification requests are temporarily rate-limited. Please wait one minute and try again.",
        badgeVariant: "secondary",
        Icon: AlertTriangle,
        iconClassName: "text-amber-600 dark:text-amber-400",
      };
    case "INVALID":
    default:
      return {
        label: "Not valid",
        headline: "Report Could Not Be Verified",
        summary:
          "The verification link is unknown, or the stored data no longer matches the sealed hash chain and signature.",
        badgeVariant: "destructive",
        Icon: XCircle,
        iconClassName: "text-destructive",
      };
  }
}

export default async function VerifyReportPage({ params }: VerifyPageProps) {
  const { token } = await params;
  const reqHeaders = await headers();
  const clientIp = extractClientIp(reqHeaders);

  let outcome: PublicVerificationOutcome | null = null;
  let serviceUnavailable = false;

  try {
    outcome = await verifyPublicReportToken(token, clientIp);
  } catch (err) {
    if (err instanceof ReportSigningConfigError) {
      serviceUnavailable = true;
    } else {
      console.error("Public report verification failed:", err);
      serviceUnavailable = true;
    }
  }

  const presentation = outcome ? getStatusPresentation(outcome.status) : null;

  return (
    <div className="min-h-svh bg-background text-foreground flex flex-col">
      <header className="border-b border-border bg-background/95">
        <div className="max-w-lg mx-auto px-4 py-4 flex items-center justify-between gap-3">
          <Link
            href="/"
            className="inline-flex items-center gap-2 text-sm font-semibold tracking-tight text-foreground hover:opacity-80"
          >
            <ShieldCheck className="size-5 text-primary" aria-hidden="true" />
            <span>DriveGuard Verification</span>
          </Link>
          <Badge variant="outline" className="font-mono text-xs">
            Public Record Check
          </Badge>
        </div>
      </header>

      <main
        id="main-content"
        tabIndex={-1}
        className="flex-1 w-full max-w-lg mx-auto px-4 py-8 sm:py-12 flex flex-col gap-6 outline-none"
      >
        {serviceUnavailable || !outcome || !presentation ? (
          <Card className="border-border/80">
            <CardHeader>
              <div className="flex items-center gap-2">
                <ShieldAlert className="size-5 text-destructive" aria-hidden="true" />
                <CardTitle>
                  <h1 className="text-lg font-semibold">Verification Unavailable</h1>
                </CardTitle>
              </div>
              <CardDescription>
                Server verification keys are not configured for this environment. Please contact the system administrator.
              </CardDescription>
            </CardHeader>
            <CardFooter className="text-xs text-muted-foreground">
              {REPORT_DISCLAIMER_TEXT}
            </CardFooter>
          </Card>
        ) : (
          <Card className="border-border/80">
            <CardHeader className="flex flex-col gap-3">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div className="flex items-center gap-2.5">
                  <presentation.Icon
                    className={`size-6 shrink-0 ${presentation.iconClassName}`}
                    aria-hidden="true"
                  />
                  <h1 className="text-xl font-bold tracking-tight text-foreground">
                    {presentation.headline}
                  </h1>
                </div>
                <Badge
                  variant={presentation.badgeVariant}
                  className={`font-mono text-xs ${presentation.badgeClassName ?? ""}`}
                >
                  {presentation.label}
                </Badge>
              </div>
              <CardDescription className="text-sm text-muted-foreground">
                {presentation.summary}
              </CardDescription>
            </CardHeader>

            {outcome.record && (
              <>
                <Separator />
                <CardContent className="pt-5 flex flex-col gap-4">
                  <dl className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
                    <div className="flex flex-col gap-1 rounded-lg border border-border/70 bg-muted/30 p-3">
                      <dt className="text-xs text-muted-foreground">Session Date</dt>
                      <dd className="font-mono font-semibold text-foreground">
                        {outcome.record.date}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-1 rounded-lg border border-border/70 bg-muted/30 p-3">
                      <dt className="text-xs text-muted-foreground">Start Time</dt>
                      <dd className="font-mono font-semibold text-foreground">
                        {formatUtcStartTime(outcome.record.startedAt)}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-1 rounded-lg border border-border/70 bg-muted/30 p-3">
                      <dt className="text-xs text-muted-foreground">Duration</dt>
                      <dd className="font-mono font-semibold text-foreground">
                        {formatDuration(outcome.record.durationSeconds)}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-1 rounded-lg border border-border/70 bg-muted/30 p-3">
                      <dt className="text-xs text-muted-foreground">Critical Alerts</dt>
                      <dd className="font-mono font-semibold text-foreground">
                        {outcome.record.criticalAlertsCount}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-1 rounded-lg border border-border/70 bg-muted/30 p-3 sm:col-span-2">
                      <dt className="text-xs text-muted-foreground">Short Verification Code</dt>
                      <dd className="font-mono text-base font-bold tracking-wider text-foreground">
                        {outcome.record.shortCode}
                      </dd>
                    </div>
                  </dl>

                  <p className="text-xs text-muted-foreground">
                    To protect driver privacy, this public verification page displays only minimal summary metadata and never exposes personal details, event timelines, or alert reasons.
                  </p>
                </CardContent>
              </>
            )}

            <Separator />
            <CardFooter className="pt-4 flex flex-col items-start gap-2">
              <Alert>
                <ShieldAlert className="size-4" aria-hidden="true" />
                <AlertTitle className="text-xs font-semibold">Academic Prototype Notice</AlertTitle>
                <AlertDescription className="text-xs flex flex-col gap-1">
                  <span>{REPORT_DISCLAIMER_TEXT}</span>
                  <span>{REPORT_INTEGRITY_NOTE}</span>
                </AlertDescription>
              </Alert>
            </CardFooter>
          </Card>
        )}
      </main>

      <footer className="border-t border-border py-4">
        <div className="max-w-lg mx-auto px-4 text-center text-xs text-muted-foreground">
          DriveGuard Academic Research Prototype — Data-Minimised Public Verification
        </div>
      </footer>
    </div>
  );
}
