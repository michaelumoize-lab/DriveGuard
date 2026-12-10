import { NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import { revokeSessionReport } from "@/lib/reports";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

interface RouteParams {
  params: Promise<{ id: string }>;
}

export async function POST(_req: NextRequest, context: RouteParams) {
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

    const outcome = await revokeSessionReport(userId, reportId);
    if (!outcome.ok) {
      return NextResponse.json(
        { error: outcome.error },
        { status: outcome.status }
      );
    }

    return NextResponse.json({
      success: true,
      alreadyRevoked: outcome.alreadyRevoked,
      report: outcome.report,
    });
  } catch (error) {
    console.error("Failed to revoke session report:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
