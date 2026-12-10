import Link from "next/link";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { AlertTriangle, ArrowRight, FlaskConical, Gauge, History, Info } from "lucide-react";

/**
 * Historical research results.
 *
 * These figures are copied from `backend/research/outputs/experiment_metrics.csv`
 * and `mobilenetv3_mrl_metrics.json`, produced by an earlier offline research
 * pipeline (including a MobileNetV3 eye-CNN cascade that the live system does
 * not use). They have NOT been re-run against the current engine, so this page
 * shows them for history only and offers no copy/export for reports.
 * Report numbers must come from the evaluation study
 * (docs/evaluation/EVALUATION_PROTOCOL.md) and the Frame-Rate Benchmark.
 */

const SOURCE_FILE = "backend/research/outputs/experiment_metrics.csv";

const personalisationRows = [
  { name: "Fixed cutoff (EAR < 0.22)", fa: "956", mirrorFa: "34", faPerHour: "1,716.9", precision: "53.5%", recall: "100.0%", f1: "69.7%" },
  { name: "1-zone personalised (centre only)", fa: "899", mirrorFa: "2", faPerHour: "166.2", precision: "55.0%", recall: "100.0%", f1: "71.0%" },
  { name: "4-zone personalised", fa: "537", mirrorFa: "0", faPerHour: "55.4", precision: "67.2%", recall: "100.0%", f1: "80.4%" },
];

const cascadeRows = [
  { name: "A: geometric only", fa: "536", cnnRate: "0.0%", latency: "1.13 ms" },
  { name: "B: eye CNN on every frame", fa: "537", cnnRate: "100.0%", latency: "5.36 ms" },
  { name: "C: CNN on ambiguous frames only", fa: "537", cnnRate: "38.9%", latency: "2.23 ms" },
];

export default function BenchmarksPage() {
  return (
    <div className="p-3 sm:p-5 lg:p-6 max-w-6xl mx-auto space-y-6">
      {/* Page Header */}
      <div className="border-b border-border/80 pb-5">
        <div className="inline-flex items-center gap-2 px-2.5 py-0.5 rounded-full border border-border bg-muted/40 text-muted-foreground text-xs font-mono mb-2">
          <History className="size-3" aria-hidden="true" />
          <span>Research history</span>
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold text-foreground tracking-tight">
          Historical Benchmarks (not verified)
        </h1>
        <p className="text-sm text-muted-foreground mt-1 max-w-2xl">
          Results from an earlier offline research pipeline, kept for reference. They describe an older
          version of the system and have not been reproduced against the current engine.
        </p>
      </div>

      {/* Not-evidence warning */}
      <div
        role="note"
        className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 flex items-start gap-3"
      >
        <AlertTriangle className="size-5 text-amber-500 shrink-0 mt-0.5" aria-hidden="true" />
        <div className="min-w-0 space-y-1.5 text-xs text-muted-foreground leading-relaxed">
          <p>
            <strong className="text-foreground">Do not quote these numbers as results.</strong> They were
            produced by an older offline script (source:{" "}
            <span className="font-mono text-foreground break-all">{SOURCE_FILE}</span>). The data, labels and scoring
            behind them are not documented, and nobody has re-run them on the current engine. The live system
            runs <span className="font-mono text-foreground break-words">GEOMETRIC_AUTHORITATIVE</span> only (MediaPipe
            landmarks, 4-zone calibration and timing rules); the eye-CNN cascade measured in Table 2 is not
            part of it.
          </p>
          <p>
            Measured results for the report come from the evaluation study and the Frame-Rate Benchmark below.
          </p>
        </div>
      </div>

      {/* Where real numbers come from */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <Card className="border-border/80 shadow-xs">
          <CardHeader className="p-4 pb-2">
            <CardTitle className="text-sm font-bold text-foreground flex items-center gap-2">
              <FlaskConical className="size-4 text-primary" aria-hidden="true" />
              Evaluation study
            </CardTitle>
            <CardDescription className="text-xs">
              Detection rate, false alarms per hour and threshold sweep, with 95% confidence intervals, from
              labelled sessions replayed through the current engine.
            </CardDescription>
          </CardHeader>
          <CardContent className="p-4 pt-1 text-xs text-muted-foreground space-y-1.5">
            <p>
              Protocol: <span className="font-mono text-foreground break-all">docs/evaluation/EVALUATION_PROTOCOL.md</span>
            </p>
            <p>
              Run from <span className="font-mono text-foreground">frontend/</span>:{" "}
              <span className="font-mono text-foreground break-all">
                npm run evaluate -- --study ../data/evaluation/study --out ../data/evaluation/results --sweep
              </span>
            </p>
          </CardContent>
        </Card>

        <Card className="border-border/80 shadow-xs">
          <CardHeader className="p-4 pb-2">
            <CardTitle className="text-sm font-bold text-foreground flex items-center gap-2">
              <Gauge className="size-4 text-primary" aria-hidden="true" />
              Frame-Rate Benchmark
            </CardTitle>
            <CardDescription className="text-xs">
              Measures the frames per second, frame time and page load the live browser engine reaches on this
              device.
            </CardDescription>
          </CardHeader>
          <CardContent className="p-4 pt-1">
            <Button asChild size="sm" variant="outline" className="text-xs">
              <Link href="/dashboard/fps-benchmark">
                Open Frame-Rate Benchmark <ArrowRight className="size-3.5 ml-1" aria-hidden="true" />
              </Link>
            </Button>
          </CardContent>
        </Card>
      </div>

      {/* Historical tables */}
      <Tabs defaultValue="personalisation" className="space-y-4">
        <TabsList className="grid grid-cols-1 sm:grid-cols-3 max-w-xl h-auto sm:h-9 bg-muted/60 p-1 rounded-xl">
          <TabsTrigger value="personalisation" className="text-xs font-medium rounded-lg">
            Table 1: Personalisation
          </TabsTrigger>
          <TabsTrigger value="cascade" className="text-xs font-medium rounded-lg">
            Table 2: Eye-CNN cascade
          </TabsTrigger>
          <TabsTrigger value="dataset" className="text-xs font-medium rounded-lg">
            Eye-CNN dataset
          </TabsTrigger>
        </TabsList>

        <TabsContent value="personalisation" className="space-y-4 focus-visible:outline-none">
          <Card className="border-border/80 shadow-xs">
            <CardHeader className="p-4 sm:p-5 border-b border-border/60">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base font-bold text-foreground">
                    Table 1: Fixed vs personalised thresholds (historical)
                  </CardTitle>
                  <CardDescription className="text-xs">
                    As recorded by the old offline script. Recall of 100% in every row suggests a small or easy test
                    set; the frame and episode definitions are not documented.
                  </CardDescription>
                </div>
                <Badge variant="outline" className="text-xs font-mono text-amber-600 dark:text-amber-400 border-amber-500/40 shrink-0">
                  Not verified
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="p-0 overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <caption className="sr-only">Historical, unverified personalisation results</caption>
                <thead>
                  <tr className="border-b border-border/80 bg-muted/40 font-mono text-muted-foreground">
                    <th scope="col" className="py-3 px-4 font-semibold">Configuration</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">False-alarm frames</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">Mirror-check frames</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">FA episodes / hour</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">Precision</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">Recall</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60 font-mono tabular-nums text-muted-foreground">
                  {personalisationRows.map((row) => (
                    <tr key={row.name}>
                      <th scope="row" className="py-3 px-4 font-medium text-foreground font-sans">{row.name}</th>
                      <td className="py-3 px-4 text-center">{row.fa}</td>
                      <td className="py-3 px-4 text-center">{row.mirrorFa}</td>
                      <td className="py-3 px-4 text-center">{row.faPerHour}</td>
                      <td className="py-3 px-4 text-center">{row.precision}</td>
                      <td className="py-3 px-4 text-center">{row.recall}</td>
                      <td className="py-3 px-4 text-center">{row.f1}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="cascade" className="space-y-4 focus-visible:outline-none">
          <Card className="border-border/80 shadow-xs">
            <CardHeader className="p-4 sm:p-5 border-b border-border/60">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base font-bold text-foreground">
                    Table 2: Eye-CNN cascade cost (historical, not in the live system)
                  </CardTitle>
                  <CardDescription className="text-xs">
                    Compared running a MobileNetV3 eye classifier never, always, or only on ambiguous frames. The
                    live engine does not run this classifier, so these latencies say nothing about it.
                  </CardDescription>
                </div>
                <Badge variant="outline" className="text-xs font-mono text-amber-600 dark:text-amber-400 border-amber-500/40 shrink-0">
                  Not verified
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="p-0 overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse font-mono tabular-nums">
                <caption className="sr-only">Historical, unverified eye-CNN cascade results</caption>
                <thead>
                  <tr className="border-b border-border/80 bg-muted/40 text-muted-foreground">
                    <th scope="col" className="py-3 px-4 font-semibold font-sans">Experiment</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">False-alarm frames</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">CNN runs on</th>
                    <th scope="col" className="py-3 px-4 font-semibold text-center">Mean latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60 text-muted-foreground">
                  {cascadeRows.map((row) => (
                    <tr key={row.name}>
                      <th scope="row" className="py-3 px-4 font-medium text-foreground font-sans">{row.name}</th>
                      <td className="py-3 px-4 text-center">{row.fa}</td>
                      <td className="py-3 px-4 text-center">{row.cnnRate}</td>
                      <td className="py-3 px-4 text-center">{row.latency}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="dataset" className="space-y-4 focus-visible:outline-none">
          <Card className="border-border/80 shadow-xs">
            <CardHeader className="p-4 sm:p-5 border-b border-border/60">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base font-bold text-foreground">
                    MRL Eye dataset: eye-CNN training record (historical)
                  </CardTitle>
                  <CardDescription className="text-xs">
                    From <span className="font-mono">backend/research/outputs/mobilenetv3_mrl_metrics.json</span>.
                  </CardDescription>
                </div>
                <Badge variant="outline" className="text-xs font-mono text-amber-600 dark:text-amber-400 border-amber-500/40 shrink-0">
                  Not verified
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="p-4 sm:p-5 space-y-3 text-xs text-muted-foreground leading-relaxed">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 font-mono">
                <div className="p-3 rounded-xl border border-border bg-muted/20">
                  <span className="text-[10px] block">IMAGES</span>
                  <span className="text-lg font-bold text-foreground">84,898 eye crops</span>
                </div>
                <div className="p-3 rounded-xl border border-border bg-muted/20">
                  <span className="text-[10px] block">SPLIT</span>
                  <span className="text-lg font-bold text-foreground">By subject (recorded)</span>
                </div>
                <div className="p-3 rounded-xl border border-border bg-muted/20">
                  <span className="text-[10px] block">TEST ROC-AUC (RECORDED)</span>
                  <span className="text-lg font-bold text-foreground">97.44%</span>
                </div>
              </div>
              <p className="flex items-start gap-2">
                <Info className="size-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>
                  This classifier sorts single eye images into open or closed. It is a research-only model, not
                  used for live alerts, and a score on still eye crops does not measure drowsiness detection in
                  driving.
                </span>
              </p>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}
