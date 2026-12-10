import { NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import { listReportVerifications } from "@/lib/reports";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

interface RouteParams {
  params: Promise<{ id: string }>;
}

export async function GET(req: NextRequest, context: RouteParams) {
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

    const { searchParams } = new URL(req.url);
    const parsedLimit = Number.parseInt(searchParams.get("limit") || "50", 10);
    const safeLimit = Number.isFinite(parsedLimit)
      ? Math.max(1, Math.min(200, parsedLimit))
      : 50;

    const outcome = await listReportVerifications(userId, reportId, safeLimit);
    if (!outcome.ok) {
      return NextResponse.json(
        { error: outcome.error },
        { status: outcome.status }
      );
    }

    return NextResponse.json(
      {
        success: true,
        verifications: outcome.verifications,
      },
      {
        headers: {
          "Cache-Control": "no-store, private",
        },
      }
    );
  } catch (error) {
    console.error("Failed to fetch report verifications:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
