import { NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import { generateSessionReportPdf, loadReportForPdf } from "@/lib/reports";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

interface RouteParams {
  params: Promise<{ id: string }>;
}

function safeFilenamePart(raw: string): string {
  return raw.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 48) || "report";
}

export async function GET(_req: NextRequest, context: RouteParams) {
  try {
    const session = await getServerSession();
    const userId = session?.user?.id;
    if (!userId) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const { id } = await context.params;
    const reportId = typeof id === "string" ? id.trim() : "";
    if (!reportId || reportId.length > 128) {
      return NextResponse.json({ error: "Report not found" }, { status: 404 });
    }

    const loaded = await loadReportForPdf(userId, reportId);
    if (!loaded.ok) {
      return NextResponse.json({ error: loaded.error }, { status: loaded.status });
    }

    const pdfBytes = await generateSessionReportPdf(loaded.payload);
    const codePart = safeFilenamePart(loaded.payload.report.summary.sessionCode);
    const shortPart = safeFilenamePart(loaded.payload.report.shortCode);
    const filename = `driveguard-report-${codePart}-${shortPart}.pdf`;

    return new Response(new Uint8Array(pdfBytes), {
      status: 200,
      headers: {
        "Content-Type": "application/pdf",
        "Content-Disposition": `attachment; filename="${filename}"`,
        "Cache-Control": "no-store, private",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch (error) {
    console.error("Failed to generate report PDF:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
