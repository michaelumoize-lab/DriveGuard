import { type NextRequest, NextResponse } from "next/server";
import { getServerSession } from "@/lib/get-session";
import {
  getOrCreateUserProfile,
  saveOnboardingStep,
  type OnboardingUpdatePayload,
} from "@/lib/user-profile";

const MAX_SHORT_TEXT = 120;
const ALLOWED_STEP_KEYS = new Set([
  "profile",
  "vehicle",
  "safety",
  "calibration",
  "review",
  "driver_profile",
  "vehicle_info",
  "safety_prefs",
  "complete",
]);

function readOptionalString(value: unknown, maxLength = MAX_SHORT_TEXT): string | undefined | null {
  if (value === undefined) return undefined;
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  if (trimmed.length > maxLength) return null;
  return trimmed;
}

function readOptionalBoolean(value: unknown): boolean | undefined | null {
  if (value === undefined) return undefined;
  if (typeof value !== "boolean") return null;
  return value;
}

export async function GET() {
  const session = await getServerSession();
  if (!session || !session.user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const profile = await getOrCreateUserProfile(session.user.id);
  return NextResponse.json({
    user: {
      id: session.user.id,
      name: session.user.name,
      email: session.user.email,
    },
    profile,
  });
}

export async function POST(req: NextRequest) {
  const session = await getServerSession();
  if (!session || !session.user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  let rawBody: unknown;
  try {
    rawBody = await req.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON payload" }, { status: 400 });
  }

  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return NextResponse.json({ error: "Request body must be a JSON object" }, { status: 400 });
  }

  const body = rawBody as Record<string, unknown>;
  const step = body.step;

  if (typeof step !== "number" || !Number.isInteger(step) || step < 1 || step > 5) {
    return NextResponse.json({ error: "Invalid step number" }, { status: 400 });
  }

  const completedStepKey = readOptionalString(body.completedStepKey, 64);
  if (
    completedStepKey === null ||
    (completedStepKey !== undefined &&
      completedStepKey.length > 0 &&
      !ALLOWED_STEP_KEYS.has(completedStepKey) &&
      !/^[a-z0-9_-]{1,64}$/i.test(completedStepKey))
  ) {
    return NextResponse.json({ error: "Invalid completedStepKey" }, { status: 400 });
  }

  const fullName = readOptionalString(body.fullName);
  const phoneNumber = readOptionalString(body.phoneNumber, 40);
  const licenseNumber = readOptionalString(body.licenseNumber, 64);
  const vehicleMake = readOptionalString(body.vehicleMake, 64);
  const vehicleModel = readOptionalString(body.vehicleModel, 64);
  const licensePlate = readOptionalString(body.licensePlate, 32);
  const emergencyContactName = readOptionalString(body.emergencyContactName);
  const emergencyContactPhone = readOptionalString(body.emergencyContactPhone, 40);
  const sensitivityLevel = readOptionalString(body.sensitivityLevel, 32);

  if (
    fullName === null ||
    phoneNumber === null ||
    licenseNumber === null ||
    vehicleMake === null ||
    vehicleModel === null ||
    licensePlate === null ||
    emergencyContactName === null ||
    emergencyContactPhone === null ||
    sensitivityLevel === null
  ) {
    return NextResponse.json(
      { error: "Invalid text field in onboarding payload" },
      { status: 400 }
    );
  }

  let vehicleYear: number | undefined;
  if (body.vehicleYear !== undefined && body.vehicleYear !== null && body.vehicleYear !== "") {
    if (
      typeof body.vehicleYear !== "number" ||
      !Number.isInteger(body.vehicleYear) ||
      body.vehicleYear < 1900 ||
      body.vehicleYear > 2100
    ) {
      return NextResponse.json({ error: "Invalid vehicleYear" }, { status: 400 });
    }
    vehicleYear = body.vehicleYear;
  }

  const audioAlertsEnabled = readOptionalBoolean(body.audioAlertsEnabled);
  const mirrorSuppression = readOptionalBoolean(body.mirrorSuppression);
  const wearsGlasses = readOptionalBoolean(body.wearsGlasses);

  if (audioAlertsEnabled === null || mirrorSuppression === null || wearsGlasses === null) {
    return NextResponse.json(
      { error: "Invalid boolean field in onboarding payload" },
      { status: 400 }
    );
  }

  const payload: OnboardingUpdatePayload = {
    step,
    ...(completedStepKey ? { completedStepKey } : {}),
    isFinalStep: Boolean(body.isFinalStep),
    ...(fullName !== undefined && { fullName }),
    ...(phoneNumber !== undefined && { phoneNumber }),
    ...(licenseNumber !== undefined && { licenseNumber }),
    ...(vehicleMake !== undefined && { vehicleMake }),
    ...(vehicleModel !== undefined && { vehicleModel }),
    ...(vehicleYear !== undefined && { vehicleYear }),
    ...(licensePlate !== undefined && { licensePlate }),
    ...(emergencyContactName !== undefined && { emergencyContactName }),
    ...(emergencyContactPhone !== undefined && { emergencyContactPhone }),
    ...(sensitivityLevel !== undefined && { sensitivityLevel }),
    ...(audioAlertsEnabled !== undefined && { audioAlertsEnabled }),
    ...(mirrorSuppression !== undefined && { mirrorSuppression }),
    ...(wearsGlasses !== undefined && { wearsGlasses }),
  };

  try {
    const updatedProfile = await saveOnboardingStep(session.user.id, payload);

    return NextResponse.json({
      success: true,
      profile: updatedProfile,
    });
  } catch (error) {
    console.error("Failed to save onboarding progress:", error);
    return NextResponse.json(
      { error: "Internal server error saving onboarding progress" },
      { status: 500 }
    );
  }
}
