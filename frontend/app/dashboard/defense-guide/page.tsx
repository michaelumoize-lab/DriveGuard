import React from "react";
import Link from "next/link";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Sparkles, Brain, Layers } from "lucide-react";

// Answers are grounded in the Graduation Project I report (EUL, January 2026) and the
// current code (STANDARD preset in lib/ai/decision-engine.ts, yawn limits in lib/ai/mar.ts,
// near-eye weighting in lib/ai/ear.ts). No accuracy figures are quoted: none have been
// measured on participants yet.

const CONTRIBUTIONS = [
  {
    title: "1. Personal thresholds instead of one cutoff",
    tone: "text-sky-500",
    body: "Each driver's open-eye value is learned per zone (road, both mirrors, dashboard) with median and MAD, so narrow or wide eyes are judged against their own baseline.",
  },
  {
    title: "2. Normal driving isn't fatigue",
    tone: "text-amber-500",
    body: "Mirror glances get their own baselines and a longer look-away limit, the nearer eye is trusted more when the head turns, and yawns must last 1.5–8 s so talking isn't counted.",
  },
  {
    title: "3. Honest about what it can't see",
    tone: "text-purple-500",
    body: "Without calibration it never says NORMAL; with poor frames it reports DEGRADED instead of guessing, and every alert carries a readable reason.",
  },
  {
    title: "4. Two engines, one behaviour",
    tone: "text-emerald-500",
    body: "The same rules run in TypeScript and Python, and a parity harness checks that more than 6,000 results match exactly before any change is accepted.",
  },
] as const;

const QUESTIONS = [
  {
    q: "Why didn't you train an end-to-end deep-learning model on video clips?",
    a: [
      "Neural networks can classify eye images or whole clips as drowsy or alert, but they need large training datasets, can fail on new cameras, and can't easily explain why an alarm fired.",
      "DriveGuard uses deep learning only to find the face (MediaPipe Face Landmarker, 478 points plus head rotation, on the device). Every safety decision is a readable rule that can be tested, for example “eyes closed 1.6 s, the limit is 1.5 s”. A webcam gives only 12–30 frames per second, so the rules rely on signs that stay stable at that speed, such as closure time and PERCLOS.",
    ],
  },
  {
    q: "How do you handle drivers with naturally narrow eyes?",
    a: [
      "A fixed EAR cutoff such as 0.20 gives constant false alarms to drivers with narrow eyes and can miss real closure for drivers with wide eyes, because eye shape varies with anatomy, age and camera angle.",
      "During a ~35 s calibration (20 s road, 5 s per mirror, 5 s dashboard), frames with blinks, fast movement or poor quality are discarded. Each zone stores the median open-eye value and its scaled median absolute deviation, which single odd readings can't skew, and a personal “eyes closed” limit is derived from them. Calibration reduces this bias, but skin tone, glasses and lighting still need testing with a diverse group.",
    ],
  },
  {
    q: "Won't a mirror check look like closed eyes?",
    a: [
      "When the head turns, the far eye looks narrower even when it's open. The engine weights the eye nearer the camera more, up to 80% at a 30° turn, and judges the reading against that driver's own mirror baseline.",
      "Looking at a mirror also gets a longer look-away limit (5 s instead of 3.5 s at STANDARD), but eye-closure rules are never switched off during a mirror glance.",
    ],
  },
  {
    q: "What stops alarms when the driver talks, laughs or yawns?",
    a: [
      "A yawn only counts when the mouth stays open for 1.5 to 8 seconds, so ordinary talking isn't counted. A yawn on its own raises ATTENTION, the lowest alert level, not a critical alarm.",
      "Blinks are timed and sorted as normal, long or possible microsleep, so a single normal blink never triggers a warning.",
    ],
  },
  {
    q: "What happens when the camera can't see the driver properly?",
    a: [
      "Each frame is checked for brightness and blur. Unreliable frames are marked as such, and the system reports DEGRADED instead of guessing. Before calibration it reports that calibration is required and never shows NORMAL.",
      "A known limitation: with sunglasses or a hand over the eyes, MediaPipe can still guess plausible eye points. This is stated openly, and an eye-visibility check is planned.",
    ],
  },
  {
    q: "How do you know the browser and Python engines behave the same?",
    a: [
      "An automated parity harness runs the same scenarios through both engines and checks that more than 6,000 results match exactly. It has to pass before any change to the detection maths or rules is accepted.",
    ],
  },
  {
    q: "How accurate is it?",
    a: [
      "Accuracy has not yet been measured with participants, so no accuracy figure is claimed. Evaluation with public drowsiness datasets and volunteers is part of Graduation Project II; real drowsiness is studied with datasets rather than tired drivers on the road.",
      "Numbers from the earlier MobileNetV3 research experiments came from an older pipeline and must not be quoted as results for the current system. What is measured today is frame rate, with the Frame-Rate Benchmark.",
    ],
    link: { href: "/dashboard/fps-benchmark", label: "Frame-Rate Benchmark" },
  },
  {
    q: "Why add an ESP32 alert unit?",
    a: [
      "It gives visible, audible and physical warnings that don't depend on the laptop's speakers: an OLED display, buzzer, RGB LED, an alarm-stop button that also measures reaction time, and optional DRV2605L vibration.",
      "The laptop stays in charge of detection and the unit only shows the result, so the rules are the same in every engine. The unit sends a heartbeat four times a second and runs a 500 ms watchdog; if messages stop, it shows a fault and the laptop falls back to its own speakers. The unit is planned work and is shown today in a simulated console.",
    ],
    link: { href: "/dashboard/hardware", label: "Simulated hardware console" },
  },
  {
    q: "Is DriveGuard a certified safety system?",
    a: [
      "No. Following the IEEE Code of Ethics, which asks engineers to be honest about what their work can't do, it is labelled an academic prototype, not certified safety equipment. Driver over-trust is listed as a risk in the report.",
    ],
  },
  {
    q: "What happens to the driver's face video?",
    a: [
      "It's processed only on the driver's own device and never uploaded. Only summaries and alert times are saved, local recording is off unless the user turns it on, and session reports hold numbers only.",
      "Reports are hash-chained with SHA-256 and signed by the server. Their QR code shows only whether a report is genuine, never the driver's identity, and the driver can revoke it at any time.",
    ],
  },
] as const;

export default function DefenseGuidePage() {
  return (
    <div className="p-3 sm:p-5 lg:p-6 max-w-5xl mx-auto space-y-6">
      {/* Header */}
      <div className="border-b border-border/80 pb-5 space-y-2">
        <div className="inline-flex items-center gap-2 px-2.5 py-0.5 rounded-full border border-primary/20 bg-primary/5 text-primary text-xs font-mono">
          <Brain className="size-3" />
          <span>Viva companion</span>
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold text-foreground tracking-tight text-balance">
          Defense guide: design decisions and honest limits
        </h1>
        <p className="text-sm text-muted-foreground max-w-3xl leading-relaxed">
          Answers to the questions examiners usually ask, based on the Graduation Project I report
          and the current code.
        </p>
      </div>

      {/* Production vs research clarification */}
      <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 p-3.5 flex items-start gap-3">
        <Layers className="size-4 text-sky-500 shrink-0 mt-0.5" />
        <p className="text-xs text-muted-foreground leading-relaxed">
          <strong className="text-foreground">What runs today:</strong> live monitoring is
          rule-based in <span className="font-mono text-foreground">GEOMETRIC_AUTHORITATIVE</span>{" "}
          mode in both the browser engine and the Python engine, with no neural classifier making
          decisions. Older MobileNetV3 experiments are research history only, and the ESP32 alert
          unit is shown in a simulated console, not as live hardware.
        </p>
      </div>

      {/* Core critique */}
      <div className="p-4 sm:p-5 rounded-2xl border border-primary/30 bg-primary/5 space-y-3">
        <div className="flex items-center gap-2 text-primary font-bold text-sm">
          <Sparkles className="size-4" />
          <span>The classic critique</span>
        </div>
        <blockquote className="border-l-2 border-primary/60 pl-3 italic text-foreground text-sm font-medium">
          &quot;All you did was use MediaPipe and put an `if (EAR &lt; 0.2)` on it. Where is your
          contribution?&quot;
        </blockquote>
        <p className="text-xs text-muted-foreground leading-relaxed pt-1">
          The contribution isn&apos;t the face tracker. It&apos;s solving the four problems that
          make low-cost detectors fail in a real car:
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
          {CONTRIBUTIONS.map((c) => (
            <div
              key={c.title}
              className="p-3 rounded-lg bg-card/60 border border-border/80 space-y-1"
            >
              <span className={`font-bold text-xs font-mono block ${c.tone}`}>{c.title}</span>
              <span className="text-xs leading-relaxed text-muted-foreground block">{c.body}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Q&A */}
      <Card className="border-border/80 shadow-xs">
        <CardHeader className="p-4 sm:p-5 border-b border-border/60">
          <CardTitle className="text-base font-bold text-foreground">Examiner questions</CardTitle>
          <CardDescription className="text-xs">
            Threshold examples use the STANDARD sensitivity preset.
          </CardDescription>
        </CardHeader>
        <CardContent className="p-4 sm:p-5">
          <Accordion type="single" collapsible className="w-full space-y-3">
            {QUESTIONS.map((item, i) => (
              <AccordionItem
                key={item.q}
                value={`q${i + 1}`}
                className="border border-border/80 rounded-xl px-4 py-1"
              >
                <AccordionTrigger className="text-sm font-semibold text-left hover:no-underline py-2.5">
                  Q{i + 1}: &ldquo;{item.q}&rdquo;
                </AccordionTrigger>
                <AccordionContent className="text-sm text-muted-foreground leading-relaxed space-y-2 pt-2">
                  {item.a.map((p) => (
                    <p key={p.slice(0, 32)}>{p}</p>
                  ))}
                  {"link" in item && (
                    <p>
                      <Link
                        href={item.link.href}
                        className="font-medium text-primary underline-offset-4 hover:underline"
                      >
                        {item.link.label}
                      </Link>
                    </p>
                  )}
                </AccordionContent>
              </AccordionItem>
            ))}
          </Accordion>
        </CardContent>
      </Card>
    </div>
  );
}
