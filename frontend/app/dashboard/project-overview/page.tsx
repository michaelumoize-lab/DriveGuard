import React from "react";
import { redirect } from "next/navigation";
import Link from "next/link";
import { getServerSession } from "@/lib/get-session";
import { prisma } from "@/lib/prisma";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Camera,
  CircleSlash,
  Cpu,
  Database,
  Eye,
  EyeOff,
  FileCheck2,
  Gauge,
  Layers,
  Lock,
  MessageSquareWarning,
  Microchip,
  Moon,
  Scale,
  Server,
  ShieldCheck,
  Sparkles,
  Target,
  WifiOff,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

export const dynamic = "force-dynamic";

// Content source: "DriveGuard: A Personalized Real-Time AI Driver Drowsiness Detection
// and Early Warning System", Graduation Project I report (EUL, January 2026).
// Threshold examples mirror the STANDARD preset in lib/ai/decision-engine.ts.

const PROBLEMS = [
  {
    icon: Target,
    title: "Fixed global thresholds",
    body: "Most low-cost detectors call the eyes closed below one EAR value such as 0.20. Eye shape varies with anatomy, age and camera angle, so narrow eyes trigger constant false alarms and wide eyes can hide real closure.",
  },
  {
    icon: MessageSquareWarning,
    title: "False alarms during normal driving",
    body: "Mirror checks, dashboard glances, talking, blinking and changing light get mistaken for drowsiness, until the driver learns to ignore the alerts or real microsleeps are missed.",
  },
  {
    icon: Lock,
    title: "No explanation, privacy risk",
    body: "Cloud systems upload in-car video and fail without a connection. Deep-learning systems need huge datasets and can't say why an alarm fired.",
  },
  {
    icon: CircleSlash,
    title: "Saying “Normal” when it can’t see",
    body: "Simple systems keep reporting the driver as normal without calibration, in poor light or with the face out of view, which gives a false sense of safety.",
  },
] as const;

const GOALS = [
  {
    title: "Multi-indicator detection",
    body: "Eye closure, microsleeps, PERCLOS, long blinks, yawns, head nods and look-aways in real time on a laptop webcam or phone camera.",
  },
  {
    title: "Personal 4-zone calibration",
    body: "About 35 seconds of calibration sets each driver's own closure, reopening and P80 limits per zone, plus a neutral head pose.",
  },
  {
    title: "Fewer false alarms, never less safety",
    body: "Separate blinks, talking, mirror checks and bad frames from real fatigue, without muting eye-closure rules during mirror glances.",
  },
  {
    title: "Explainable graded warnings",
    body: "Five alert levels, each with a readable reason, three sensitivity presets and confirmed recovery before an alert clears.",
  },
  {
    title: "Private and offline",
    body: "Browser and Python engines with no video upload, working without internet and checked to behave identically.",
  },
  {
    title: "Hardware alert unit",
    body: "Design and simulate an ESP32 unit with OLED display, buzzer, status LED, optional haptics and an alarm-stop button.",
  },
  {
    title: "Session report",
    body: "A tamper-evident report after every drive that the driver owns and chooses whether to share.",
  },
] as const;

const CALIBRATION_STEPS = [
  { zone: "Road (centre)", seconds: 20, weight: "4fr" },
  { zone: "Left mirror", seconds: 5, weight: "1fr" },
  { zone: "Right mirror", seconds: 5, weight: "1fr" },
  { zone: "Dashboard", seconds: 5, weight: "1fr" },
] as const;

const ALERT_LEVELS = [
  {
    level: "NORMAL",
    tone: "bg-emerald-500",
    text: "No warning signs. Only shown after a valid calibration.",
  },
  {
    level: "ATTENTION",
    tone: "bg-sky-500",
    text: "Early signs: eye closure of 0.5 s or more, a yawn, PERCLOS of 8% or more, or the head down for over 2 s while the eyes can't be seen.",
  },
  {
    level: "WARNING",
    tone: "bg-amber-500",
    text: "Tiredness or distraction: for example, looking away from the road for 3.5 s (5 s at a mirror).",
  },
  {
    level: "CRITICAL",
    tone: "bg-rose-500",
    text: "Signs of microsleep: for example, eyes closed for 1.5 s. The alarm repeats while it lasts.",
  },
  {
    level: "DEGRADED",
    tone: "bg-muted-foreground",
    text: "The camera can't see the driver well enough. The system says so instead of guessing.",
  },
] as const;

const COMPARISONS = [
  {
    name: "Fixed-limit EAR projects",
    them: "One EAR cutoff for everyone; breaks across faces and head angles.",
    us: "Same EAR formula, judged against the driver's own value for each of the four zones.",
  },
  {
    name: "Infrared probabilistic systems",
    them: "Work at night, but need special cameras and give probabilistic output.",
    us: "Normal webcam and readable rules, e.g. “eyes closed 1.6 s, limit 1.5 s”.",
  },
  {
    name: "Deep-learning classifiers",
    them: "Can be accurate, but need large datasets and are hard to explain.",
    us: "Deep learning only finds the face; every safety decision is a testable rule.",
  },
  {
    name: "Commercial in-car DMS",
    them: "Reliable high-speed infrared hardware, only in newer, expensive cars.",
    us: "Runs offline in a browser or on a laptop at almost no cost, tuned for 12–30 FPS.",
  },
] as const;

const MODULES = [
  {
    icon: Eye,
    title: "Computer vision and features",
    body: "MediaPipe finds 478 face points and the head's 3D rotation on the device. Frames are checked for brightness and blur, and the head is placed in one of four zones relative to the driver's own straight-ahead pose.",
    detail:
      "EAR with near-eye weighting (up to 80%), blink timing, 60 s PERCLOS, yawns lasting 1.5–8 s",
  },
  {
    icon: Gauge,
    title: "Personal calibration and decision",
    body: "Each zone stores the median open-eye value and its median absolute deviation, which ignore blinks and odd readings. Rules are checked from most to least dangerous, and alerts rise at once but fall only after confirmed recovery.",
    detail:
      "Pipeline mode GEOMETRIC_AUTHORITATIVE: rules decide, no neural classifier. Infeasible profiles are rejected; limits never change mid-blink",
  },
  {
    icon: FileCheck2,
    title: "Web platform, report and testing",
    body: "One web app drives both engines and hands the camera over safely between them. After every drive, a numbers-only report is hash-chained (SHA-256), signed by the server and carries a revocable QR verification code.",
    detail: "Parity harness checks more than 6,000 results match across both engines",
  },
  {
    icon: Microchip,
    title: "Hardware alert unit (planned)",
    body: "An ESP32-WROOM-32 unit with an SSD1306 OLED, piezo buzzer, RGB LED, alarm-stop button and optional DRV2605L haptics. The laptop stays in charge of detection; the unit only shows the result.",
    detail:
      "500 ms watchdog: on link loss the unit shows a fault and the laptop falls back to its own speakers",
  },
] as const;

const STACK = [
  {
    icon: Layers,
    title: "Web app and browser engine",
    body: "Next.js 16, React 19 and TypeScript, with MediaPipe Face Landmarker (WASM) and Web Audio warnings.",
  },
  {
    icon: Server,
    title: "Desktop engine",
    body: "Python 3.11, FastAPI, OpenCV and NumPy for webcam or phone capture, image-quality checks and backup head pose.",
  },
  {
    icon: Database,
    title: "Storage and sign-in",
    body: "Neon PostgreSQL, Prisma and Better Auth in the cloud, with IndexedDB and SQLite on the device for offline use.",
  },
  {
    icon: Cpu,
    title: "Alert unit firmware",
    body: "C++ on the Arduino framework (FreeRTOS) built with PlatformIO; pyserial links it to the laptop over USB.",
  },
] as const;

const RISKS = [
  {
    icon: EyeOff,
    title: "Hidden eyes",
    body: "Sunglasses or a hand can leave plausible-looking eye points. An eye-visibility check is planned.",
  },
  {
    icon: Moon,
    title: "Night, backlight and glare",
    body: "A normal webcam can't see well; the system reports DEGRADED. Infrared night use is future work.",
  },
  {
    icon: Scale,
    title: "Not yet tested on participants",
    body: "Accuracy will be measured with public datasets and volunteers in Graduation Project II.",
  },
  {
    icon: AlertTriangle,
    title: "Over-trust and link failure",
    body: "Clearly labelled as a prototype; the planned alert unit's watchdog falls back to laptop sound if its link drops.",
  },
] as const;

export default async function ProjectOverviewPage() {
  const session = await getServerSession();

  if (!session?.user) {
    redirect("/auth/sign-in?redirectTo=/dashboard/project-overview");
  }

  const userId = session.user.id;

  const [totalSessionsCount, driverProfiles, warningAlertsCount, criticalAlertsCount] =
    await Promise.all([
      prisma.drivingSession.count({ where: { userId } }),
      prisma.driverProfile.findMany({ where: { userId } }),
      prisma.drowsinessAlert.count({ where: { severity: "WARNING", session: { userId } } }),
      prisma.drowsinessAlert.count({ where: { severity: "CRITICAL", session: { userId } } }),
    ]);

  const driverProfile =
    driverProfiles.find((p) => p.engineType === "PYTHON" && p.isCalibrated) ??
    driverProfiles.find((p) => p.isCalibrated) ??
    driverProfiles[0] ??
    null;

  const VALID_SPATIAL_ZONES = ["CENTER", "LEFT_MIRROR", "RIGHT_MIRROR", "DASHBOARD"] as const;
  const rawZones = (driverProfile?.zoneBaselines ?? null) as Record<string, unknown> | null;
  const calibratedZonesCount =
    driverProfile?.isCalibrated && rawZones
      ? VALID_SPATIAL_ZONES.filter((z) => rawZones[z] && typeof rawZones[z] === "object").length
      : 0;

  const metrics = [
    { label: "Your sessions", value: String(totalSessionsCount), tone: "text-foreground" },
    {
      label: "Baseline",
      value: driverProfile?.isCalibrated ? "Calibrated" : "Pending",
      tone: driverProfile?.isCalibrated ? "text-emerald-500" : "text-muted-foreground",
    },
    { label: "Calibrated zones", value: `${calibratedZonesCount} / 4`, tone: "text-foreground" },
    { label: "Warning alerts", value: String(warningAlertsCount), tone: "text-amber-500" },
    { label: "Critical alerts", value: String(criticalAlertsCount), tone: "text-rose-500" },
  ];

  return (
    <div className="mx-auto w-full max-w-7xl min-w-0 space-y-10 p-4 sm:p-6 md:p-8">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-2xl border border-primary/20 bg-gradient-to-br from-primary/10 via-primary/5 to-transparent p-5 shadow-sm sm:p-8">
        <div className="max-w-3xl space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge
              variant="outline"
              className="border-primary/40 bg-primary/10 font-mono text-xs uppercase text-primary"
            >
              Graduation Project I
            </Badge>
            <Badge variant="secondary" className="font-mono text-xs">
              Academic research prototype
            </Badge>
          </div>

          <h1 className="text-2xl font-extrabold leading-[1.15] tracking-tight text-balance text-foreground sm:text-3xl xl:text-5xl">
            A personalized real-time AI driver drowsiness detection and early warning system
          </h1>

          <p className="text-base leading-relaxed text-muted-foreground sm:text-lg">
            DriveGuard watches for drowsiness and distraction using a laptop webcam or a mounted
            phone camera, without uploading any video. Instead of one fixed eye-closure cutoff for
            everyone, a short four-zone calibration learns each driver&apos;s normal eye openness
            and head position, so ordinary glances aren&apos;t mistaken for fatigue, and every
            warning states why it fired.
          </p>

          <p className="text-xs text-muted-foreground">
            Michael Eneyufoh Umoize &middot; Supervisor: Prof. Dr. Cem Kalyoncu &middot; European
            University of Lefke, Faculty of Engineering
          </p>

          <div className="flex flex-col gap-3 pt-1 sm:flex-row sm:flex-wrap">
            <Button asChild size="lg" className="gap-2">
              <Link href="/dashboard/live-monitor">
                <Activity className="size-4" /> Launch driver monitor
              </Link>
            </Button>
            <Button asChild size="lg" variant="outline" className="gap-2">
              <Link href="/dashboard/calibration">
                <Eye className="size-4 text-primary" /> 4-zone calibration
              </Link>
            </Button>
          </div>
        </div>

        <dl className="mt-6 grid grid-cols-2 gap-3 border-t border-border/60 pt-6 sm:grid-cols-3 xl:grid-cols-5">
          {metrics.map((m, i) => (
            <div
              key={m.label}
              className={`min-w-0 rounded-xl border border-border/80 bg-card/60 p-3 backdrop-blur-md ${
                i === metrics.length - 1 ? "col-span-2 sm:col-span-1" : ""
              }`}
            >
              <dt className="font-mono text-xs uppercase leading-snug text-muted-foreground">
                {m.label}
              </dt>
              <dd
                className={`mt-0.5 whitespace-nowrap font-mono text-lg font-bold tabular-nums xl:text-2xl ${m.tone}`}
              >
                {m.value}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      {/* Problem */}
      <section className="space-y-4" aria-labelledby="problem-heading">
        <SectionHeading
          id="problem-heading"
          eyebrow="The problem"
          title="Why low-cost drowsiness detectors fail"
          lead="Looking away from the road for more than two seconds at least doubles near-crash risk, and in-car driver monitoring is now expected in new cars. But it's mostly limited to newer, expensive vehicles with built-in infrared cameras. Low-cost alternatives tend to share four problems."
        />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {PROBLEMS.map(({ icon: Icon, title, body }) => (
            <Card key={title} className="border-border/80 bg-card/60">
              <CardContent className="flex gap-3 p-4 sm:p-5">
                <div className="h-fit shrink-0 rounded-lg bg-destructive/10 p-2 text-destructive">
                  <Icon className="size-4" />
                </div>
                <div className="min-w-0 space-y-1">
                  <h3 className="text-sm font-semibold text-foreground">{title}</h3>
                  <p className="text-sm leading-relaxed text-muted-foreground">{body}</p>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* Goals */}
      <section className="space-y-4" aria-labelledby="goals-heading">
        <SectionHeading
          id="goals-heading"
          eyebrow="Goals"
          title="An early warning on hardware you already own"
          lead="The aim is to warn any driver before tiredness or distraction becomes dangerous."
        />
        <ol className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {GOALS.map((g, i) => (
            <li
              key={g.title}
              className="flex gap-3 rounded-xl border border-border/80 bg-card/60 p-4"
            >
              <span className="flex size-7 shrink-0 items-center justify-center rounded-full bg-primary/10 font-mono text-xs font-bold text-primary">
                {i + 1}
              </span>
              <div className="min-w-0 space-y-1">
                <h3 className="text-sm font-semibold text-foreground">{g.title}</h3>
                <p className="text-sm leading-relaxed text-muted-foreground">{g.body}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      {/* Calibration + alert levels */}
      <section
        className="grid grid-cols-1 gap-6 lg:grid-cols-2"
        aria-label="Calibration and alert levels"
      >
        <Card className="min-w-0 border-border/80 bg-card/60">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Sparkles className="size-4 text-primary" /> Personal calibration in about 35 seconds
            </CardTitle>
            <CardDescription>
              The driver looks at the road, then each mirror and the dashboard. Frames with blinks,
              fast movement or poor image quality are discarded.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div
              className="grid h-10 gap-1 overflow-hidden rounded-lg"
              style={{ gridTemplateColumns: CALIBRATION_STEPS.map((s) => s.weight).join(" ") }}
              role="img"
              aria-label="Calibration timeline: road 20 seconds, left mirror 5 seconds, right mirror 5 seconds, dashboard 5 seconds"
            >
              {CALIBRATION_STEPS.map((s, i) => (
                <div
                  key={s.zone}
                  className={`flex items-center justify-center font-mono text-xs font-bold ${
                    i === 0 ? "bg-primary text-primary-foreground" : "bg-primary/25 text-foreground"
                  }`}
                >
                  {s.seconds}s
                </div>
              ))}
            </div>
            <ul className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm text-muted-foreground">
              {CALIBRATION_STEPS.map((s) => (
                <li key={s.zone} className="flex justify-between gap-2">
                  <span className="min-w-0">{s.zone}</span>
                  <span className="font-mono tabular-nums">{s.seconds} s</span>
                </li>
              ))}
            </ul>
            <p className="rounded-lg bg-muted/40 p-3 text-sm leading-relaxed text-muted-foreground">
              Each zone keeps the median open-eye value and its scaled median absolute deviation. A
              personal &ldquo;eyes closed&rdquo; limit is derived per zone, a profile that
              doesn&apos;t make sense is rejected, and the system never reports NORMAL before
              calibration.
            </p>
          </CardContent>
        </Card>

        <Card className="min-w-0 border-border/80 bg-card/60">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <ShieldCheck className="size-4 text-primary" /> Five graded alert levels
            </CardTitle>
            <CardDescription>
              Rules are checked from most to least dangerous. Examples use the STANDARD preset;
              RELAXED and HIGH shift the limits.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ul className="space-y-3">
              {ALERT_LEVELS.map((a) => (
                <li key={a.level} className="flex gap-3">
                  <span
                    className={`mt-1.5 size-2.5 shrink-0 rounded-full ${a.tone}`}
                    aria-hidden="true"
                  />
                  <div className="min-w-0">
                    <p className="font-mono text-xs font-bold text-foreground">{a.level}</p>
                    <p className="text-sm leading-relaxed text-muted-foreground">{a.text}</p>
                  </div>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      </section>

      {/* Modules */}
      <section className="space-y-4" aria-labelledby="modules-heading">
        <SectionHeading
          id="modules-heading"
          eyebrow="How it works"
          title="Three software modules and one hardware module"
          lead="Detection logic is kept separate from the interface and runs in two engines: a TypeScript browser engine and a Python desktop engine."
        />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {MODULES.map(({ icon: Icon, title, body, detail }) => (
            <Card key={title} className="border-border/80 bg-card/60">
              <CardHeader className="pb-2">
                <div className="mb-2 w-fit rounded-xl bg-primary/10 p-2.5 text-primary">
                  <Icon className="size-5" />
                </div>
                <CardTitle className="text-base">{title}</CardTitle>
              </CardHeader>
              <CardContent className="space-y-3">
                <p className="text-sm leading-relaxed text-muted-foreground">{body}</p>
                <p className="rounded-lg bg-muted/40 p-2.5 font-mono text-xs leading-relaxed text-foreground/80">
                  {detail}
                </p>
              </CardContent>
            </Card>
          ))}
        </div>
        <p className="text-xs text-muted-foreground">
          The ESP32 alert unit is planned work. Today it is shown in the{" "}
          <Link
            href="/dashboard/hardware"
            className="font-medium text-primary underline-offset-4 hover:underline"
          >
            simulated hardware console
          </Link>
          , not as live hardware.
        </p>
      </section>

      {/* Comparison */}
      <section className="space-y-4" aria-labelledby="compare-heading">
        <SectionHeading
          id="compare-heading"
          eyebrow="Literature survey"
          title="How DriveGuard differs from existing systems"
        />
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {COMPARISONS.map((c) => (
            <div
              key={c.name}
              className="space-y-2 rounded-xl border border-border/80 bg-card/60 p-4"
            >
              <h3 className="text-sm font-semibold text-foreground">{c.name}</h3>
              <p className="text-sm leading-relaxed text-muted-foreground">{c.them}</p>
              <p className="flex gap-2 text-sm leading-relaxed text-foreground">
                <ArrowRight className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
                <span>{c.us}</span>
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Stack */}
      <section className="space-y-4" aria-labelledby="stack-heading">
        <SectionHeading id="stack-heading" eyebrow="Tech stack" title="Software and tools" />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STACK.map(({ icon: Icon, title, body }) => (
            <div
              key={title}
              className="space-y-2 rounded-xl border border-border/80 bg-card/60 p-4"
            >
              <div className="flex items-center gap-2 text-sm font-semibold text-foreground">
                <Icon className="size-4 shrink-0 text-primary" /> {title}
              </div>
              <p className="text-sm leading-relaxed text-muted-foreground">{body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Risks + ethics */}
      <section
        className="grid grid-cols-1 gap-6 lg:grid-cols-5"
        aria-label="Limitations and ethics"
      >
        <div className="space-y-4 lg:col-span-3">
          <SectionHeading id="risks-heading" eyebrow="Risk analysis" title="Known limitations" />
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {RISKS.map(({ icon: Icon, title, body }) => (
              <div
                key={title}
                className="flex gap-3 rounded-xl border border-border/80 bg-card/60 p-4"
              >
                <Icon className="mt-0.5 size-4 shrink-0 text-amber-500" aria-hidden="true" />
                <div className="min-w-0 space-y-1">
                  <h3 className="text-sm font-semibold text-foreground">{title}</h3>
                  <p className="text-sm leading-relaxed text-muted-foreground">{body}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-4 lg:col-span-2">
          <SectionHeading id="ethics-heading" eyebrow="Ethics" title="Privacy and fairness" />
          <ul className="space-y-3 rounded-xl border border-border/80 bg-card/60 p-4 text-sm leading-relaxed text-muted-foreground">
            <li className="flex gap-2">
              <WifiOff className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
              Face video is processed only on the driver&apos;s device and never uploaded. Only
              summaries and alert times are saved.
            </li>
            <li className="flex gap-2">
              <Camera className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
              Local recording is off unless the user turns it on, and reports are shared only with
              the driver&apos;s permission.
            </li>
            <li className="flex gap-2">
              <Scale className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
              Personal calibration reduces bias from differing eye shapes; skin tone, glasses and
              lighting still need testing with a diverse group.
            </li>
            <li className="flex gap-2">
              <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
              Follows the IEEE Code of Ethics: labelled an academic prototype, not certified safety
              equipment.
            </li>
          </ul>
        </div>
      </section>

      {/* Future work + CTA */}
      <Card className="border-primary/30 bg-primary/5">
        <CardContent className="flex flex-col gap-5 p-5 sm:p-6 md:flex-row md:items-center md:justify-between">
          <div className="min-w-0 space-y-2">
            <h2 className="text-base font-bold text-foreground">
              Next: Graduation Project II and beyond
            </h2>
            <p className="text-sm leading-relaxed text-muted-foreground">
              Building the ESP32 alert unit and evaluating accuracy with public datasets and
              volunteers. Later: infrared night driving, a check for hidden eyes, eye-gaze tracking,
              a phone app and a larger driver study.
            </p>
          </div>
          <Button asChild size="lg" className="w-full shrink-0 gap-2 md:w-auto">
            <Link href="/dashboard/live-monitor">
              <Camera className="size-4" /> Start live demo
            </Link>
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}

function SectionHeading({
  id,
  eyebrow,
  title,
  lead,
}: {
  id: string;
  eyebrow: string;
  title: string;
  lead?: string;
}) {
  return (
    <div className="space-y-2">
      <Badge variant="outline" className="font-mono text-xs uppercase">
        {eyebrow}
      </Badge>
      <h2
        id={id}
        className="text-xl font-bold tracking-tight text-balance text-foreground sm:text-2xl"
      >
        {title}
      </h2>
      {lead && <p className="max-w-3xl text-sm leading-relaxed text-muted-foreground">{lead}</p>}
    </div>
  );
}
