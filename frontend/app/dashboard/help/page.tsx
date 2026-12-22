"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, CircleHelp, ExternalLink, Search, Terminal } from "lucide-react";

import { Card, CardContent } from "@/components/ui/card";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

type Category = "start" | "calibration" | "alerts" | "engines" | "research" | "troubleshooting";

const CATEGORIES: Array<{ value: "all" | Category; label: string }> = [
  { value: "all", label: "All topics" },
  { value: "start", label: "Getting started" },
  { value: "calibration", label: "Calibration" },
  { value: "alerts", label: "Alerts & metrics" },
  { value: "engines", label: "AI engines" },
  { value: "research", label: "Research pages" },
  { value: "troubleshooting", label: "Troubleshooting" },
];

interface HelpTopic {
  id: string;
  category: Category;
  title: string;
  summary: string;
  /** Extra words that should match a search (not shown). */
  keywords: string;
  content: React.ReactNode;
}

const prose = "space-y-3 text-sm text-muted-foreground leading-relaxed";
const list = "list-disc pl-5 space-y-1.5";
const code = "font-mono text-[12px] text-foreground bg-muted px-1 py-0.5 rounded break-words";
const pre =
  "mt-1.5 p-2.5 rounded-lg bg-muted font-mono text-xs text-foreground overflow-x-auto whitespace-pre max-w-full";

function PageLink({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <Link
      href={href}
      className="inline-flex items-center gap-1 font-medium text-primary hover:underline underline-offset-4"
    >
      {children}
      <ArrowRight className="size-3.5" aria-hidden="true" />
    </Link>
  );
}

const TOPICS: HelpTopic[] = [
  {
    id: "what-is-driveguard",
    category: "start",
    title: "What DriveGuard does",
    summary:
      "A personal, on-device drowsiness early-warning system that runs on a phone or laptop camera.",
    keywords: "overview about project mediapipe landmarks",
    content: (
      <div className={prose}>
        <p>
          DriveGuard watches the driver&apos;s face through an ordinary camera and warns early when
          signs of drowsiness or distraction appear. MediaPipe Face Landmarker finds 478 face points
          in every frame; from them DriveGuard measures eye openness (EAR), mouth opening (MAR, for
          yawns), head direction and blinks.
        </p>
        <p>
          Instead of one fixed &ldquo;eyes closed&rdquo; limit for everyone, it first learns how
          your eyes look in 4 normal driving head positions, then judges every frame against your
          own baseline for the zone your head is in. Decisions come from clear rules (
          <span className={code}>GEOMETRIC_AUTHORITATIVE</span>), so every alert carries a reason
          you can read.
        </p>
        <p>
          Read the full design on the{" "}
          <PageLink href="/dashboard/project-overview">Project Overview</PageLink>.
        </p>
      </div>
    ),
  },
  {
    id: "first-drive",
    category: "start",
    title: "Your first session, step by step",
    summary: "Mount the camera, calibrate once, then start Live Monitoring.",
    keywords: "quick start mount phone camera setup begin",
    content: (
      <div className={prose}>
        <ol className="list-decimal pl-5 space-y-1.5">
          <li>
            <strong className="text-foreground">Mount the camera</strong> so it sees your whole face
            at normal driving distance: a windshield, vent or dashboard mount works. Look down the
            road, not at the lens.
          </li>
          <li>
            <strong className="text-foreground">Calibrate</strong> on the{" "}
            <PageLink href="/dashboard/calibration">Calibration</PageLink> page (about 35 seconds).
          </li>
          <li>
            <strong className="text-foreground">Start monitoring</strong> on{" "}
            <PageLink href="/dashboard/live-monitor">Live Monitoring</PageLink>. A 5-point readiness
            check (camera feed, face tracking, eye calibration, AI engine, alert audio) must pass
            first.
          </li>
          <li>
            <strong className="text-foreground">Review</strong> the drive afterwards under{" "}
            <PageLink href="/dashboard/sessions">Driving Sessions</PageLink> and{" "}
            <PageLink href="/dashboard/alerts">Fatigue Alerts</PageLink>.
          </li>
        </ol>
        <p>
          While monitoring runs, the browser keeps the screen awake. Low light, glare and a blurry
          lens are flagged on the camera preview so you can fix the setup.
        </p>
      </div>
    ),
  },
  {
    id: "calibration-guide",
    category: "calibration",
    title: "How the 4-zone calibration works",
    summary: "About 35 seconds across road ahead, both mirrors and the dashboard.",
    keywords: "zones center left mirror right mirror dashboard baseline mad median recalibrate",
    content: (
      <div className={prose}>
        <p>
          Turning your head changes how open your eyes look to the camera. A mirror check can make
          wide-awake eyes look half closed, which is why a single fixed limit raises false alarms.
          Calibration records your eyes in each position. Only steady, well-aligned frames count:
        </p>
        <ul className={list}>
          <li>
            <strong className="text-foreground">CENTER, 20 s:</strong> look down the road. Sets your
            main baseline and your natural blink pattern.
          </li>
          <li>
            <strong className="text-foreground">LEFT_MIRROR, 5 s:</strong> glance at the left mirror
            (at least 14° of head turn).
          </li>
          <li>
            <strong className="text-foreground">RIGHT_MIRROR, 5 s:</strong> glance at the right or
            rear-view mirror.
          </li>
          <li>
            <strong className="text-foreground">DASHBOARD, 5 s:</strong> glance down at the
            instrument cluster.
          </li>
        </ul>
        <p>
          Each zone stores the median open-eye value and its spread (scaled median absolute
          deviation), so a few odd frames can&apos;t skew it, and a personal &ldquo;eyes
          closed&rdquo; limit is derived from them. Blinks made during the road step set your blink
          duration and rate; with fewer than 2 blinks, typical values are used.
        </p>
        <p>
          Baselines don&apos;t change during a drive. Recalibrate if the lighting, your seat or the
          camera position changes noticeably.
        </p>
        <p>
          When monitoring starts, DriveGuard also compares how open your eyes are with your saved
          calibration, using about 20 seconds of looking straight ahead. If they differ too much, it
          says &ldquo;Your calibration may not fit today&rdquo;. The message waits while an alert is
          on, and then also shows after you stop. Alerts keep working as before; recalibrate when
          you&apos;re parked and alert. Being tired can also cause this message, so take a break if
          you feel sleepy.
        </p>
      </div>
    ),
  },
  {
    id: "calibration-engines",
    category: "calibration",
    title: "Browser and Python profiles are separate",
    summary: "Each AI engine keeps its own calibration, so calibrate in the engine you drive with.",
    keywords: "profile engine type python browser calibrate twice",
    content: (
      <div className={prose}>
        <p>
          Browser AI and Local Python AI see the camera differently, so each has its own calibration
          profile. One never overwrites the other. The dashboard shows the status of both. If you
          switch engines, calibrate once in the new one too.
        </p>
      </div>
    ),
  },
  {
    id: "alert-levels",
    category: "alerts",
    title: "Alert levels and what triggers them",
    summary: "NORMAL, ATTENTION, WARNING and CRITICAL, with the Standard preset's limits.",
    keywords:
      "critical warning attention normal microsleep perclos look away yawn sound mute sensitivity preset relaxed standard high",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>
            <strong className="text-foreground">NORMAL:</strong> no fatigue signs.
          </li>
          <li>
            <strong className="text-foreground">ATTENTION:</strong> early signs: PERCLOS above 8 %,
            eyes closed for 0.5 s, or a yawn (1.5–8 s of wide mouth opening).
          </li>
          <li>
            <strong className="text-foreground">WARNING:</strong> PERCLOS above 15 %, frequent
            yawning, or looking away from the road for more than 3.5 s (5 s while checking a
            mirror).
          </li>
          <li>
            <strong className="text-foreground">CRITICAL:</strong> eyes closed for 1.5 s or more (a
            microsleep), or PERCLOS above 30 %. The alarm repeats while it lasts.
          </li>
        </ul>
        <p>
          The microsleep limit depends on the sensitivity preset in Settings: HIGH 1.20 s, STANDARD
          1.50 s, RELAXED 1.80 s. A level only drops back after the signs have stayed clear for a
          short recovery time, so alerts don&apos;t flicker.
        </p>
        <p>
          Sound can be muted from the monitor controls. Muting silences every level, including
          CRITICAL, so keep sound on while driving.
        </p>
      </div>
    ),
  },
  {
    id: "metrics-explained",
    category: "alerts",
    title: "What the numbers on screen mean",
    summary: "EAR, PERCLOS, blinks, head pose and the severity score.",
    keywords: "ear perclos blink duration head pose yaw pitch risk score severity telemetry",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>
            <strong className="text-foreground">EAR (Eye Aspect Ratio):</strong> eyelid height
            divided by eye width. It falls as the eye closes; DriveGuard compares it with your own
            baseline, not a fixed number.
          </li>
          <li>
            <strong className="text-foreground">PERCLOS:</strong> the share of the last 60 seconds
            your eyes spent mostly closed.
          </li>
          <li>
            <strong className="text-foreground">Blinks:</strong> duration and how quickly the eye
            reopens. Slow, long blinks are an early fatigue sign.
          </li>
          <li>
            <strong className="text-foreground">Head pose:</strong> yaw (left/right) and pitch
            (up/down), used to pick the zone you are looking at.
          </li>
          <li>
            <strong className="text-foreground">Severity score:</strong> the alert level written as
            a number (NORMAL 0, ATTENTION 0.33, WARNING 0.67, CRITICAL 1). It is not a probability.
          </li>
        </ul>
      </div>
    ),
  },
  {
    id: "engines",
    category: "engines",
    title: "Browser AI vs Local Python AI",
    summary: "Two independent engines with the same rules. Browser AI needs no setup.",
    keywords: "wasm python fastapi uvicorn local engine switch launcher webcam phone camera",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>
            <strong className="text-foreground">Browser AI (default):</strong> runs MediaPipe in
            your browser. Nothing to install, and it keeps working offline. Sessions made offline
            are queued and sync once you&apos;re back online.
          </li>
          <li>
            <strong className="text-foreground">Local Python AI:</strong> a FastAPI service on your
            own computer that opens the camera itself (laptop webcam or an IP phone camera). From
            the repository root:
            <pre className={pre}>
              LOCAL_CAMERA_API_ENABLED=true python -m uvicorn backend.app.main:app --host 127.0.0.1
              --port 8000
            </pre>
            <span className="block mt-1.5">On Windows PowerShell:</span>
            <pre className={pre}>
              $env:LOCAL_CAMERA_API_ENABLED=&quot;true&quot;; .\.venv311\Scripts\python.exe -m
              uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
            </pre>
            <span className="block mt-1.5">
              Then choose <strong className="text-foreground">Local Python AI</strong> in the Live
              Monitor. Only the computer itself (127.0.0.1) can reach it.
            </span>
          </li>
        </ul>
        <p>
          Both engines apply the same calculations and rules, checked against each other by an
          automated parity test. Switching engines releases the camera from one before the other
          opens it.
        </p>
      </div>
    ),
  },
  {
    id: "privacy",
    category: "engines",
    title: "Privacy: what is stored and what never leaves your device",
    summary: "Video stays on your device. Only numbers are saved to your account.",
    keywords: "privacy video upload storage database data delete",
    content: (
      <div className={prose}>
        <p>
          Camera frames are processed in memory on your device, in the browser or on your own
          computer, and are never uploaded or saved to the database. The microphone isn&apos;t used.
        </p>
        <p>
          Your account stores only numbers: calibration baselines, session summaries and alert
          records. A telemetry recording (<span className={code}>Export .jsonl</span>) stays in the
          browser until you download it yourself.
        </p>
      </div>
    ),
  },
  {
    id: "research-pages",
    category: "research",
    title: "Research & System pages",
    summary:
      "Project Overview, Frame-Rate Benchmark, the simulated hardware console and the Defense Companion.",
    keywords: "benchmark fps frame rate hardware esp32 defense viva examiner overview",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>
            <strong className="text-foreground">Project Overview:</strong> problem, design, alert
            rules and risks, with your own usage figures.{" "}
            <PageLink href="/dashboard/project-overview">Open</PageLink>
          </li>
          <li>
            <strong className="text-foreground">Frame-Rate Benchmark:</strong> measures how fast
            Browser AI runs on this device.{" "}
            <PageLink href="/dashboard/fps-benchmark">Open</PageLink>
          </li>
          <li>
            <strong className="text-foreground">Hardware Co-Processor:</strong> a <em>simulated</em>{" "}
            console for the planned ESP32 alert unit (vibration, small screen, buzzer). No real
            hardware is connected. <PageLink href="/dashboard/hardware">Open</PageLink>
          </li>
          <li>
            <strong className="text-foreground">Defense Companion:</strong> the project&apos;s
            contributions and 10 likely examiner questions with answers.{" "}
            <PageLink href="/dashboard/defense-guide">Open</PageLink>
          </li>
        </ul>
      </div>
    ),
  },
  {
    id: "trouble-camera",
    category: "troubleshooting",
    title: "The camera won't start or no face is found",
    summary: "Permissions, another app holding the camera, and framing.",
    keywords: "camera permission denied blocked black screen no face detected lighting",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>
            Allow camera access when the browser asks. If you blocked it, allow it again from the
            lock icon in the address bar.
          </li>
          <li>
            Close other apps or tabs using the camera. If Local Python AI is running, it holds the
            camera; switch back to Browser AI in the Live Monitor.
          </li>
          <li>
            &ldquo;No face detected&rdquo;: move so your whole face is inside the frame, and add
            light in front of you rather than behind.
          </li>
          <li>Pick a different camera or switch front/rear with the buttons under the preview.</li>
        </ul>
      </div>
    ),
  },
  {
    id: "trouble-python",
    category: "troubleshooting",
    title: "Local Python AI won't connect",
    summary: "Check the service is running and that local camera access is enabled.",
    keywords: "python connect error 127.0.0.1 8000 backend offline connecting",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>Make sure the uvicorn command above is still running and reports port 8000.</li>
          <li>
            <span className={code}>LOCAL_CAMERA_API_ENABLED</span> must be{" "}
            <span className={code}>true</span>, or the local camera routes stay switched off.
          </li>
          <li>
            Open DriveGuard on the same computer (localhost). The local engine refuses other
            devices.
          </li>
          <li>The service&apos;s API reference is at http://127.0.0.1:8000/docs while it runs.</li>
        </ul>
      </div>
    ),
  },
  {
    id: "trouble-alerts",
    category: "troubleshooting",
    title: "Too many or too few alerts",
    summary: "Recalibrate, check the setup, or change the sensitivity preset.",
    keywords: "false alarm sensitivity too many alerts no sound audio",
    content: (
      <div className={prose}>
        <ul className={list}>
          <li>Recalibrate after moving the camera, changing seats or a big change in lighting.</li>
          <li>
            Glasses with strong reflections can hide the eyes; tilt the camera slightly or reduce
            glare.
          </li>
          <li>
            Change the sensitivity preset in Settings: RELAXED gives fewer alerts, HIGH alerts
            sooner.
          </li>
          <li>
            No sound? Tap the speaker button once: browsers only allow audio after you interact with
            the page.
          </li>
        </ul>
      </div>
    ),
  },
  {
    id: "disclaimer",
    category: "start",
    title: "Safety notice",
    summary: "DriveGuard is an academic prototype, not a certified safety device.",
    keywords: "disclaimer certified iso 26262 safety prototype",
    content: (
      <div className="p-3 rounded-lg border border-amber-500/30 bg-amber-500/10 text-sm leading-relaxed text-amber-700 dark:text-amber-300">
        DriveGuard is an academic Computer Engineering prototype. It is not a certified automotive
        safety system (such as ISO 26262 or Euro NCAP). Never use it as a reason to keep driving
        while tired: stop and rest.
      </div>
    ),
  },
];

export default function HelpPage() {
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<"all" | Category>("all");

  const filteredTopics = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return TOPICS.filter((t) => {
      const matchCat = selectedCategory === "all" || t.category === selectedCategory;
      const matchSearch =
        q === "" || [t.title, t.summary, t.keywords].join(" ").toLowerCase().includes(q);
      return matchCat && matchSearch;
    });
  }, [selectedCategory, searchQuery]);

  const categoryLabel = (c: Category) => CATEGORIES.find((x) => x.value === c)?.label ?? c;

  return (
    <div className="p-4 sm:p-6 md:p-8 space-y-6 max-w-4xl mx-auto w-full">
      <div className="space-y-2">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-foreground text-balance">
          Help &amp; guide
        </h1>
        <p className="text-sm text-muted-foreground max-w-2xl text-pretty">
          How to set up DriveGuard, calibrate, read the alerts, and fix common problems.
        </p>
      </div>

      <div className="relative">
        <Search
          className="absolute left-3.5 top-1/2 -translate-y-1/2 size-4 text-muted-foreground pointer-events-none"
          aria-hidden="true"
        />
        <Input
          type="search"
          aria-label="Search help topics"
          placeholder="Search help, e.g. calibration, PERCLOS, camera"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className="pl-10 h-11"
        />
      </div>

      <div role="group" aria-label="Filter topics by category" className="flex flex-wrap gap-2">
        {CATEGORIES.map((c) => {
          const active = selectedCategory === c.value;
          return (
            <button
              key={c.value}
              type="button"
              aria-pressed={active}
              onClick={() => setSelectedCategory(c.value)}
              className={cn(
                "min-h-9 px-3 rounded-full border text-xs font-medium transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                active
                  ? "bg-primary text-primary-foreground border-primary"
                  : "bg-card text-muted-foreground border-border hover:text-foreground hover:bg-muted"
              )}
            >
              {c.label}
            </button>
          );
        })}
      </div>

      {filteredTopics.length === 0 ? (
        <Card className="p-8 text-center text-muted-foreground">
          <CircleHelp className="size-8 mx-auto mb-2 text-muted-foreground/60" aria-hidden="true" />
          <p className="text-sm font-medium">No topics match your search.</p>
          <p className="text-xs mt-1">
            Try &quot;calibration&quot;, &quot;camera&quot; or &quot;PERCLOS&quot;.
          </p>
        </Card>
      ) : (
        <Accordion type="single" collapsible className="space-y-3">
          {filteredTopics.map((topic) => (
            <AccordionItem
              key={topic.id}
              value={topic.id}
              className="border border-border/80 rounded-xl px-4 bg-card shadow-xs last:border-b"
            >
              <AccordionTrigger className="hover:no-underline py-3.5 gap-3">
                <span className="flex flex-col gap-1 text-left min-w-0">
                  <span className="font-semibold text-foreground text-sm text-pretty">
                    {topic.title}
                  </span>
                  <span className="text-xs font-normal text-muted-foreground text-pretty">
                    {topic.summary}
                  </span>
                </span>
                <Badge
                  variant="outline"
                  className="hidden md:inline-flex ml-auto shrink-0 text-[10px] font-normal"
                >
                  {categoryLabel(topic.category)}
                </Badge>
              </AccordionTrigger>
              <AccordionContent className="pt-3 pb-4 border-t border-border/40">
                {topic.content}
              </AccordionContent>
            </AccordionItem>
          ))}
        </Accordion>
      )}

      <Card className="border-border/80 bg-muted/20">
        <CardContent className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
          <div className="flex items-start gap-3 min-w-0">
            <div className="p-2.5 rounded-xl bg-primary/10 text-primary shrink-0">
              <Terminal className="size-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <div className="font-semibold text-foreground">Backend API reference</div>
              <div className="text-muted-foreground text-pretty">
                Endpoints of the Local Python AI service. Opens only while it is running on this
                computer.
              </div>
            </div>
          </div>
          <Button
            asChild
            size="sm"
            variant="outline"
            className="min-h-11 sm:min-h-8 gap-1.5 shrink-0 self-start sm:self-auto"
          >
            <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noopener noreferrer">
              Open API docs <ExternalLink className="size-3.5" aria-hidden="true" />
            </a>
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}
