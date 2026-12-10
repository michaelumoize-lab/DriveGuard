import { NextResponse } from "next/server";
import { getPublicKeyInfo, ReportSigningConfigError } from "@/lib/reports";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const info = getPublicKeyInfo();
    return NextResponse.json(
      {
        keyId: info.keyId,
        publicKeyPem: info.publicKeyPem,
      },
      {
        headers: {
          "Cache-Control": "public, max-age=300",
        },
      }
    );
  } catch (error) {
    if (error instanceof ReportSigningConfigError) {
      return NextResponse.json(
        { error: "Report signing public key is not configured." },
        { status: 503 }
      );
    }
    console.error("Failed to read report signing public key:", error);
    return NextResponse.json(
      { error: "Internal Server Error" },
      { status: 500 }
    );
  }
}
