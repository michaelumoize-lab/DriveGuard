import { NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import { isExpectedUserMismatch } from "@/lib/sessions/expected-user";
import { logDrowsinessAlertForUser } from "@/lib/sessions/alert-log-service";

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

    const body = await req.json();
    const result = await logDrowsinessAlertForUser(userId, body);

    if (result.status !== 200) {
      return NextResponse.json({ error: result.error }, { status: result.status });
    }

    return NextResponse.json({
      success: true,
      alertId: result.alertId,
      deduplicated: result.deduplicated,
    });
  } catch (error) {
    console.error("Failed to log drowsiness alert:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
