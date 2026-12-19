"use client";

import React, { useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { formatSeverity } from "@/lib/ai/severity";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Search } from "lucide-react";
import { explainReasonCode } from "@/types/telemetry";
import { FormattedTimestamp } from "@/components/ui/formatted-timestamp";
import type { SerializedAlertItem } from "@/components/dashboard/sessions-table-interactive";

interface AlertsTableInteractiveProps {
  alerts: SerializedAlertItem[];
  initialSeverity?: string;
}

export function AlertsTableInteractive({ alerts, initialSeverity }: AlertsTableInteractiveProps) {
  const [severityFilter, setSeverityFilter] = useState<"ALL" | "CRITICAL" | "WARNING">(
    initialSeverity === "CRITICAL" || initialSeverity === "WARNING" ? initialSeverity : "ALL"
  );
  const [zoneFilter, setZoneFilter] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState("");

  const filteredAlerts = useMemo(() => {
    return alerts.filter((a) => {
      const matchesSeverity =
        severityFilter === "ALL" || a.severity.toUpperCase() === severityFilter;
      const matchesZone = zoneFilter === "ALL" || a.poseZone === zoneFilter;
      const q = searchQuery.trim().toLowerCase();
      const matchesSearch =
        !q ||
        a.reasons.some(
          (r) => r.toLowerCase().includes(q) || explainReasonCode(r).title.toLowerCase().includes(q)
        ) ||
        a.cascadeDecision.toLowerCase().includes(q) ||
        a.poseZone.toLowerCase().includes(q);
      return matchesSeverity && matchesZone && matchesSearch;
    });
  }, [alerts, severityFilter, zoneFilter, searchQuery]);

  return (
    <div className="space-y-4">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div
          className="flex flex-wrap items-center gap-1.5"
          role="group"
          aria-label="Filter alerts by severity"
        >
          {[
            { id: "ALL" as const, label: `All (${alerts.length})` },
            {
              id: "CRITICAL" as const,
              label: `Critical (${alerts.filter((a) => a.severity === "CRITICAL").length})`,
            },
            {
              id: "WARNING" as const,
              label: `Warning (${alerts.filter((a) => a.severity === "WARNING").length})`,
            },
          ].map((tab) => (
            <Button
              key={tab.id}
              type="button"
              variant={severityFilter === tab.id ? "default" : "outline"}
              size="sm"
              onClick={() => setSeverityFilter(tab.id)}
              className="min-h-11 sm:h-7 sm:min-h-0 text-[11px] px-3 sm:px-2.5"
            >
              {tab.label}
            </Button>
          ))}
        </div>

        <div className="flex flex-col sm:flex-row sm:flex-wrap sm:items-center gap-2">
          <select
            aria-label="Filter alerts by cabin gaze zone"
            value={zoneFilter}
            onChange={(e) => setZoneFilter(e.target.value)}
            className="min-h-11 sm:h-8 sm:min-h-0 w-full sm:w-auto rounded-md border border-input bg-background text-foreground px-2.5 text-xs font-mono focus-visible:ring-2 focus-visible:ring-ring outline-none"
          >
            <option value="ALL">All Gaze Zones</option>
            <option value="CENTER">CENTER (Road Ahead)</option>
            <option value="LEFT_MIRROR">LEFT_MIRROR (Driver Side)</option>
            <option value="RIGHT_MIRROR">RIGHT_MIRROR (Passenger Side)</option>
            <option value="DASHBOARD">DASHBOARD (Instrument Cluster)</option>
          </select>

          <div className="relative w-full sm:w-56">
            <Search
              className="size-3.5 text-muted-foreground absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <Input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter reason or authority…"
              aria-label="Filter alerts by reason code or cascade authority"
              className="pl-8 min-h-11 sm:h-8 sm:min-h-0 text-xs"
            />
          </div>
        </div>
      </div>

      {filteredAlerts.length === 0 ? (
        <div className="text-center py-10 text-muted-foreground text-xs border border-dashed border-border rounded-lg">
          No safety alert events match the active filters.
        </div>
      ) : (
        <div
          className="overflow-x-auto rounded-lg border border-border/60 focus-visible:outline-hidden focus-visible:ring-1 focus-visible:ring-ring"
          tabIndex={0}
          role="region"
          aria-label="Interactive Fatigue Alerts Table"
        >
          <table className="w-full text-xs text-left">
            <caption className="sr-only">
              Auditable log of DriveGuard fatigue and drowsiness alert interventions
            </caption>
            <thead className="sticky top-0 bg-background/95 backdrop-blur-xs border-b border-border z-10 text-muted-foreground">
              <tr>
                <th scope="col" className="py-2.5 px-3 font-medium">
                  Timestamp
                </th>
                <th scope="col" className="py-2.5 px-3 font-medium">
                  Severity
                </th>
                <th
                  scope="col"
                  className="py-2.5 px-3 font-medium"
                  title="Alert severity level (1 = attention, 2 = warning, 3 = critical). Not a risk probability."
                >
                  Severity Level
                </th>
                <th scope="col" className="py-2.5 px-3 font-medium">
                  EAR
                </th>
                <th scope="col" className="py-2.5 px-3 font-medium">
                  PERCLOS (60s)
                </th>
                <th scope="col" className="py-2.5 px-3 font-medium">
                  Gaze Zone
                </th>
                <th scope="col" className="py-2.5 px-3 font-medium">
                  Explainable Reasons
                </th>
                <th
                  scope="col"
                  className="py-2.5 px-3 font-medium"
                  title="Legacy compatibility field from the retired CNN cascade design"
                >
                  Decision Source (legacy)
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {filteredAlerts.map((a) => (
                <tr key={a.id} className="hover:bg-muted/30 transition-colors">
                  <td className="py-2.5 px-3 font-mono text-muted-foreground whitespace-nowrap">
                    <FormattedTimestamp date={a.createdAt} mode="datetime" showSeconds={true} />
                  </td>
                  <td className="py-2.5 px-3">
                    <Badge
                      variant={a.severity === "CRITICAL" ? "destructive" : "outline"}
                      className={
                        a.severity === "CRITICAL"
                          ? "text-[10px] font-mono"
                          : "text-[10px] font-mono text-amber-500 border-amber-500/30"
                      }
                    >
                      {a.severity}
                    </Badge>
                  </td>
                  <td className="py-2.5 px-3 font-mono font-semibold">
                    {formatSeverity(a.riskScore).step}
                  </td>
                  <td className="py-2.5 px-3 font-mono">{a.earValue.toFixed(3)}</td>
                  <td className="py-2.5 px-3 font-mono">{a.perclosPct.toFixed(1)}%</td>
                  <td className="py-2.5 px-3">
                    <Badge variant="outline" className="text-[10px] font-mono">
                      {a.poseZone}
                    </Badge>
                  </td>
                  <td className="py-2.5 px-3">
                    <div className="flex flex-wrap gap-1">
                      {a.reasons.length === 0 ? (
                        <span className="text-muted-foreground">—</span>
                      ) : (
                        a.reasons.map((code) => {
                          const info = explainReasonCode(code);
                          return (
                            <span
                              key={code}
                              title={info.explanation}
                              className="inline-flex items-center gap-1 rounded border border-border bg-muted/40 px-1.5 py-0.5 text-[10px] font-mono text-foreground"
                            >
                              {info.title}
                            </span>
                          );
                        })
                      )}
                    </div>
                  </td>
                  <td className="py-2.5 px-3 font-mono text-muted-foreground">
                    {a.cascadeDecision}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
