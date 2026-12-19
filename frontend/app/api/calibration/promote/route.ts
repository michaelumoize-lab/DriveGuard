import { type NextRequest, NextResponse } from "next/server";
import { promoteConflict, type PromoteOutcome } from "@/lib/calibration/promote-conflict";
import { parsePromoteRequest } from "@/lib/calibration/promote-payload";
import { getServerSession } from "@/lib/get-session";
import { prisma } from "@/lib/prisma";

function toResponse(outcome: PromoteOutcome) {
  switch (outcome.kind) {
    case "NOT_FOUND":
      return NextResponse.json({ error: outcome.error }, { status: 404 });
    case "INVALID":
      return NextResponse.json({ error: outcome.error }, { status: 422 });
    case "STALE_VERSION":
      return NextResponse.json(
        {
          success: false,
          status: "STALE_EXPECTED_VERSION",
          currentServerVersion: outcome.currentServerVersion,
        },
        { status: 409 }
      );
    case "ALREADY_RESOLVED":
      return NextResponse.json(
        { success: false, status: "CONFLICT_ALREADY_RESOLVED", error: outcome.error },
        { status: 409 }
      );
    case "PROMOTED":
      return NextResponse.json({ success: true, status: "PROMOTED", profile: outcome.profile });
  }
}

export async function POST(req: NextRequest) {
  try {
    const session = await getServerSession();
    const userId = session?.user?.id;
    if (!userId) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const request = parsePromoteRequest(await req.json().catch(() => null));
    if (!request.ok) {
      return NextResponse.json({ error: request.error }, { status: 400 });
    }

    return toResponse(
      await prisma.$transaction((tx) => promoteConflict(tx, userId, request.value))
    );
  } catch (error) {
    console.error("Failed to promote calibration conflict:", error);
    return NextResponse.json({ error: "Internal Server Error" }, { status: 500 });
  }
}
