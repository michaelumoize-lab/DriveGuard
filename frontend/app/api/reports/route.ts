import { NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import {
  createOrGetSessionReport,
  ReportSigningConfigError,
} from "@/lib/reports";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(req: NextRequest) {
  try {
    const session = await getServerSession();
    const userId = session?.user?.id;
    if (!userId) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const body = await req.json().catch(() => null);
    const rawSessionId =
      body && typeof body === "object" ? (body as Record<string, unknown>).sessionId : undefined;
    const sessionId =
      typeof rawSessionId === "string" ? rawSessionId.trim() : "";

    if (!sessionId || sessionId.length > 128) {
      return NextResponse.json(
        { error: "Valid sessionId is required" },
        { status: 400 }
      );
    }

    const outcome = await createOrGetSessionReport(userId, sessionId);
    if (!outcome.ok) {
      return NextResponse.json(
        { error: outcome.error },
        { status: outcome.status }
      );
    }

    return NextResponse.json(
      {
        success: true,
        created: outcome.created,
        report: outcome.report,
      },
      { status: outcome.created ? 201 : 200 }
    );
  } catch (error) {
    if (error instanceof ReportSigningConfigError) {
      console.error("Report signing configuration error:", error.message);
      return NextResponse.json(
        { error: "Report signing is not configured on this server." },
        { status: 503 }
      );
    }
    console.error("Failed to create verifiable session report:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
