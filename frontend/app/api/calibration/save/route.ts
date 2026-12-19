import { type NextRequest, NextResponse } from "next/server";
import { validateCalibrationBiometrics } from "@/lib/calibration/profile-hash";
import { buildSavedProfileRecord } from "@/lib/calibration/profile-record";
import { parseCalibrationSavePayload } from "@/lib/calibration/save-payload";
import { saveCalibrationProfile, type SaveProfileOutcome } from "@/lib/calibration/save-profile";
import { getServerSession } from "@/lib/get-session";
import { prisma } from "@/lib/prisma";

function parseClientDate(raw: string | number | null | undefined): Date | null {
  const isUsable =
    typeof raw === "string" ? raw.trim().length > 0 : typeof raw === "number" && raw > 0;
  if (!isUsable) return null;
  const date = new Date(raw as string | number);
  return Number.isNaN(date.getTime()) ? null : date;
}

function toResponse(outcome: SaveProfileOutcome, contentHash: string) {
  if (outcome.kind === "UNPROCESSABLE") {
    return NextResponse.json({ error: outcome.error }, { status: 422 });
  }
  if (outcome.kind === "CONFLICT") {
    return NextResponse.json(
      {
        success: false,
        status: "CONFLICT_SERVER_AUTHORITATIVE",
        serverProfile: outcome.serverProfile,
        conflictHistoryId: outcome.conflictHistoryId,
        contentHash,
      },
      { status: 409 }
    );
  }
  return NextResponse.json({ success: true, status: outcome.kind, profile: outcome.profile });
}

export async function POST(req: NextRequest) {
  try {
    const session = await getServerSession();
    const userId = session?.user?.id;
    if (!userId) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const body = await req.json().catch(() => null);
    const parsed = parseCalibrationSavePayload(body);
    if (!parsed.ok) {
      return NextResponse.json({ error: parsed.error }, { status: 400 });
    }

    const { payload } = parsed.value;
    const validation = validateCalibrationBiometrics({
      centerEarMedian: payload.centerEarMedian,
      calibrationReliability: payload.calibrationReliability ?? undefined,
      neutralRotMat: (payload.neutralRotMat ?? null) as number[][] | null,
      zoneBaselines: payload.zoneBaselines,
    });
    if (!validation.valid) {
      return NextResponse.json({ error: validation.error }, { status: 400 });
    }

    const now = new Date();
    // The hash is always computed here; a hash sent by the client is ignored.
    const record = buildSavedProfileRecord(parsed.value, now);
    const outcome = await prisma.$transaction((tx) =>
      saveCalibrationProfile(tx, {
        userId,
        engineType: payload.engineType,
        baseServerVersion: payload.baseServerVersion ?? undefined,
        clientCalibratedAt: parseClientDate(payload.clientCalibratedAt) ?? now,
        record,
      })
    );
    return toResponse(outcome, record.contentHash);
  } catch (error) {
    console.error("Failed to save calibration profile:", error);
    return NextResponse.json({ error: "Internal Server Error" }, { status: 500 });
  }
}
