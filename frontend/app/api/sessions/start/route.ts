import { NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import { isExpectedUserMismatch } from "@/lib/sessions/expected-user";
import { startDrivingSessionForUser } from "@/lib/sessions/session-start-service";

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

    const body = await req.json().catch(() => ({}));
    const outcome = await startDrivingSessionForUser(userId, body);

    if (outcome.status !== 200) {
      return NextResponse.json({ error: outcome.error }, { status: outcome.status });
    }

    return NextResponse.json({
      success: true,
      sessionCode: outcome.row.sessionCode,
      sessionId: outcome.row.id,
      clientSessionId: outcome.row.clientSessionId,
      engineType: outcome.row.engineType,
      status: outcome.row.status,
      deduplicated: outcome.deduplicated,
    });
  } catch (error) {
    console.error("Failed to start driving session:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
