import { type NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { getServerSession } from "@/lib/get-session";
import type { HealthCheckResponse } from "@/types/health";

export const dynamic = "force-dynamic";
export type { HealthCheckResponse };

async function checkUserAuth() {
  const session = await getServerSession();
  if (!session || !session.user) {
    return {
      error: NextResponse.json(
        { success: false, error: "UNAUTHORIZED", message: "Authentication required." },
        { status: 401 }
      ),
    };
  }
  return { session };
}

// Server-side in-memory cache for health check probes (15-second TTL to avoid burst storms while staying responsive)
let cachedHealth: { data: HealthCheckResponse; timestamp: number } | null = null;
let activeProbePromise: Promise<HealthCheckResponse> | null = null;
const CACHE_TTL_MS = 15 * 1000; // 15 seconds

async function runHealthCheckProbe(): Promise<HealthCheckResponse> {
  // 1. Next.js Local Timing
  const nextjsStart = Date.now();
  const nextjsStatus = { status: "online" as const, latencyMs: 0 };
  nextjsStatus.latencyMs = Date.now() - nextjsStart;

  // The cloud FastAPI service was retired (the AI runs on-device), so only the
  // web server and the PostgreSQL sync database are probed.

  // 2. PostgreSQL Health Check
  let postgresStatus: { status: "connected" | "disconnected"; latencyMs?: number } = {
    status: "disconnected",
  };

  try {
    const pgStart = Date.now();
    await prisma.$queryRaw`SELECT 1 as alive`;
    const pgLatency = Date.now() - pgStart;
    postgresStatus = { status: "connected", latencyMs: pgLatency };
  } catch (err: unknown) {
    console.error("Database health check probe failed:", err);
    postgresStatus = { status: "disconnected" };
  }

  return {
    success: true,
    services: {
      nextjs: nextjsStatus,
      postgresql: postgresStatus,
    },
  };
}

export async function GET(req: NextRequest) {
  const authCheck = await checkUserAuth();
  if (authCheck.error) return authCheck.error;

  const forceRefresh = req.nextUrl.searchParams.get("force") === "true";
  const now = Date.now();

  const noCacheHeaders = {
    "Cache-Control": "no-store, no-cache, must-revalidate, proxy-revalidate",
    Pragma: "no-cache",
    Expires: "0",
  };

  // Return cached health report if within short 15s TTL and not forced
  if (!forceRefresh && cachedHealth && now - cachedHealth.timestamp < CACHE_TTL_MS) {
    return NextResponse.json(
      {
        ...cachedHealth.data,
        cached: true,
        cachedAt: new Date(cachedHealth.timestamp).toISOString(),
      },
      { headers: noCacheHeaders }
    );
  }

  // If a probe is currently in-flight, reuse it (including for force=true to prevent burst storms and overlapping probes)
  if (activeProbePromise) {
    const data = await activeProbePromise;
    return NextResponse.json(data, { headers: noCacheHeaders });
  }

  // Execute a new probe and coordinate concurrent requests
  const probePromise: Promise<HealthCheckResponse> = runHealthCheckProbe()
    .then((result) => {
      if (activeProbePromise === probePromise) {
        cachedHealth = {
          data: result,
          timestamp: Date.now(),
        };
      }
      return result;
    })
    .finally(() => {
      if (activeProbePromise === probePromise) {
        activeProbePromise = null;
      }
    });

  activeProbePromise = probePromise;
  const data = await probePromise;

  return NextResponse.json(data, { headers: noCacheHeaders });
}
