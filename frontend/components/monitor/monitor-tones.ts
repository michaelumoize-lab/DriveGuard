import {
  Camera,
  CircleCheck,
  Info,
  Siren,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";
import type { MonitorTone } from "@/lib/monitor/monitor-view-model";

/** One look per state, so the status pill, gauges, timeline and alert list always agree. */
export const TONE: Record<
  MonitorTone,
  { text: string; fill: string; surface: string; icon: LucideIcon }
> = {
  safe: {
    text: "text-safe",
    fill: "bg-safe",
    surface: "border-safe/50 bg-safe/10",
    icon: CircleCheck,
  },
  attention: {
    text: "text-warning",
    fill: "bg-warning",
    surface: "border-warning/60 bg-warning/10",
    icon: TriangleAlert,
  },
  warning: {
    text: "text-orange-700 dark:text-orange-400",
    fill: "bg-orange-600 dark:bg-orange-500",
    surface: "border-orange-600/70 bg-orange-600/15 dark:border-orange-500/70",
    icon: TriangleAlert,
  },
  critical: {
    text: "text-critical",
    fill: "bg-critical",
    surface: "border-critical bg-critical/15",
    icon: Siren,
  },
  info: {
    text: "text-primary",
    fill: "bg-primary",
    surface: "border-primary/50 bg-primary/10",
    icon: Info,
  },
  neutral: {
    text: "text-foreground",
    fill: "bg-muted-foreground",
    surface: "border-border bg-muted/50",
    icon: Camera,
  },
};
