import { type NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import { isExpectedUserMismatch } from "@/lib/sessions/expected-user";
import { endDrivingSessionForUser } from "@/lib/sessions/session-end-service";

export async function POST(req: NextRequest) {
  try {
    const session = await getServerSession();
    const userId = session?.user?.id;
    if (!userId) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    // 401 (not 403) so the client keeps the item queued for its owner instead of dropping it.
    if (isExpectedUserMismatch(req.headers, userId)) {
      return NextResponse.json({ error: "ACCOUNT_MISMATCH" }, { status: 401 });
    }

    let body: unknown;
    try {
      body = await req.json();
    } catch {
      return NextResponse.json({ error: "Invalid JSON payload" }, { status: 400 });
    }
    const outcome = await endDrivingSessionForUser(
      userId,
      body && typeof body === "object" ? (body as Record<string, unknown>) : {}
    );

    if (outcome.status !== 200) {
      return NextResponse.json({ error: outcome.error }, { status: outcome.status });
    }

    return NextResponse.json({
      success: true,
      deduplicated: outcome.deduplicated,
      session: outcome.session,
    });
  } catch (error) {
    console.error("Failed to end driving session:", error);
    return NextResponse.json({ error: "Internal Server Error" }, { status: 500 });
  }
}
