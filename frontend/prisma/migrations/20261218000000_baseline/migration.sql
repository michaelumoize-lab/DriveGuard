-- CreateSchema
CREATE SCHEMA IF NOT EXISTS "public";

-- CreateEnum
CREATE TYPE "SensitivityLevel" AS ENUM ('RELAXED', 'STANDARD', 'HIGH');

-- CreateEnum
CREATE TYPE "EngineType" AS ENUM ('BROWSER', 'PYTHON');

-- CreateEnum
CREATE TYPE "SessionStatus" AS ENUM ('ACTIVE', 'COMPLETED');

-- CreateEnum
CREATE TYPE "ReportVerificationResult" AS ENUM ('VERIFIED', 'INVALID', 'REVOKED', 'EXPIRED', 'RATE_LIMITED');

-- CreateTable
CREATE TABLE "user" (
    "id" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "email" TEXT NOT NULL,
    "emailVerified" BOOLEAN NOT NULL DEFAULT false,
    "image" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "role" TEXT DEFAULT 'USER',
    "banned" BOOLEAN DEFAULT false,
    "banReason" TEXT,
    "banExpires" TIMESTAMP(3),

    CONSTRAINT "user_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "session" (
    "id" TEXT NOT NULL,
    "expiresAt" TIMESTAMP(3) NOT NULL,
    "token" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "ipAddress" TEXT,
    "userAgent" TEXT,
    "userId" TEXT NOT NULL,
    "impersonatedBy" TEXT,

    CONSTRAINT "session_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "account" (
    "id" TEXT NOT NULL,
    "accountId" TEXT NOT NULL,
    "providerId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "accessToken" TEXT,
    "refreshToken" TEXT,
    "idToken" TEXT,
    "accessTokenExpiresAt" TIMESTAMP(3),
    "refreshTokenExpiresAt" TIMESTAMP(3),
    "scope" TEXT,
    "password" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "account_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "verification" (
    "id" TEXT NOT NULL,
    "identifier" TEXT NOT NULL,
    "value" TEXT NOT NULL,
    "expiresAt" TIMESTAMP(3) NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "verification_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "user_profiles" (
    "id" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "onboardingCompleted" BOOLEAN NOT NULL DEFAULT false,
    "onboardingStep" INTEGER NOT NULL DEFAULT 1,
    "completedSteps" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "phoneNumber" TEXT,
    "licenseNumber" TEXT,
    "vehicleMake" TEXT,
    "vehicleModel" TEXT,
    "vehicleYear" INTEGER,
    "licensePlate" TEXT,
    "emergencyContactName" TEXT,
    "emergencyContactPhone" TEXT,
    "sensitivityLevel" "SensitivityLevel" NOT NULL DEFAULT 'STANDARD',
    "audioAlertsEnabled" BOOLEAN NOT NULL DEFAULT true,
    "mirrorSuppression" BOOLEAN NOT NULL DEFAULT true,
    "wearsGlasses" BOOLEAN NOT NULL DEFAULT false,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "user_profiles_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "driver_profiles" (
    "id" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "engineType" "EngineType" NOT NULL,
    "profileVersion" INTEGER NOT NULL DEFAULT 1,
    "profileUuid" TEXT NOT NULL,
    "contentHash" TEXT,
    "calibrationMode" TEXT NOT NULL DEFAULT 'UNIVARIATE_CENTER',
    "centerEarMedian" DOUBLE PRECISION NOT NULL DEFAULT 0.29,
    "centerEarMadScaled" DOUBLE PRECISION NOT NULL DEFAULT 0.015,
    "blinkDurationMedianMs" DOUBLE PRECISION NOT NULL DEFAULT 260.0,
    "blinkDurationMadMs" DOUBLE PRECISION NOT NULL DEFAULT 45.0,
    "blinkRcrMedian" DOUBLE PRECISION NOT NULL DEFAULT 1.15,
    "blinkRcrMad" DOUBLE PRECISION NOT NULL DEFAULT 0.20,
    "blinkFreqMedianPerMin" DOUBLE PRECISION NOT NULL DEFAULT 16.0,
    "blinkFreqMadPerMin" DOUBLE PRECISION NOT NULL DEFAULT 4.5,
    "baselinePerclosPct" DOUBLE PRECISION NOT NULL DEFAULT 3.5,
    "blinkAmplitudeMedian" DOUBLE PRECISION NOT NULL DEFAULT 0.14,
    "temporalBlinksSampled" INTEGER NOT NULL DEFAULT 0,
    "temporalWindowSec" DOUBLE PRECISION NOT NULL DEFAULT 120.0,
    "sensitivityLevel" TEXT NOT NULL DEFAULT 'STANDARD',
    "neutralPitchDeg" DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    "neutralYawDeg" DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    "neutralRotMat" JSONB,
    "calibrationIsMirrored" BOOLEAN,
    "calibrationReliability" DOUBLE PRECISION NOT NULL DEFAULT 0.50,
    "zoneBaselines" JSONB,
    "isCalibrated" BOOLEAN NOT NULL DEFAULT false,
    "calibratedAt" TIMESTAMP(3),
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "driver_profiles_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "driver_profile_history" (
    "id" TEXT NOT NULL,
    "driverProfileId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "engineType" "EngineType" NOT NULL,
    "profileVersion" INTEGER NOT NULL,
    "profileUuid" TEXT NOT NULL,
    "contentHash" TEXT,
    "snapshot" JSONB NOT NULL,
    "clientCalibratedAt" TIMESTAMP(3),
    "serverRecordedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "archiveReason" TEXT NOT NULL,

    CONSTRAINT "driver_profile_history_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "driving_sessions" (
    "id" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "engineType" "EngineType",
    "sessionCode" TEXT NOT NULL,
    "clientSessionId" TEXT,
    "status" "SessionStatus" NOT NULL DEFAULT 'ACTIVE',
    "finalizeToken" TEXT,
    "startedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "endedAt" TIMESTAMP(3),
    "durationSeconds" INTEGER NOT NULL DEFAULT 0,
    "averageFps" DOUBLE PRECISION,
    "averageLatencyMs" DOUBLE PRECISION,
    "averagePerclosPct" DOUBLE PRECISION,
    "maxPerclosPct" DOUBLE PRECISION,
    "totalBlinks" INTEGER NOT NULL DEFAULT 0,
    "averageBlinkRate" DOUBLE PRECISION,
    "normalFramesCount" INTEGER NOT NULL DEFAULT 0,
    "warningAlertsCount" INTEGER NOT NULL DEFAULT 0,
    "criticalAlertsCount" INTEGER NOT NULL DEFAULT 0,
    "mirrorSuppressions" INTEGER NOT NULL DEFAULT 0,
    "attentionSeconds" DOUBLE PRECISION,
    "warningSeconds" DOUBLE PRECISION,
    "criticalSeconds" DOUBLE PRECISION,
    "degradedSeconds" DOUBLE PRECISION,
    "yawnCount" INTEGER,
    "offRoadSeconds" DOUBLE PRECISION,
    "avgQualityScore" DOUBLE PRECISION,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "driving_sessions_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "drowsiness_alerts" (
    "id" TEXT NOT NULL,
    "sessionId" TEXT NOT NULL,
    "eventId" TEXT,
    "timestampMs" DOUBLE PRECISION NOT NULL,
    "severity" TEXT NOT NULL,
    "riskScore" DOUBLE PRECISION NOT NULL,
    "earValue" DOUBLE PRECISION NOT NULL,
    "perclosPct" DOUBLE PRECISION NOT NULL,
    "poseZone" TEXT NOT NULL,
    "reasons" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "cascadeDecision" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "drowsiness_alerts_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "session_reports" (
    "id" TEXT NOT NULL,
    "sessionId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "verifyToken" TEXT NOT NULL,
    "shortCode" TEXT NOT NULL,
    "finalHash" TEXT NOT NULL,
    "signature" TEXT NOT NULL,
    "keyId" TEXT NOT NULL,
    "schemaVersion" INTEGER NOT NULL DEFAULT 1,
    "summary" JSONB NOT NULL,
    "revokedAt" TIMESTAMP(3),
    "expiresAt" TIMESTAMP(3),
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "session_reports_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "report_verifications" (
    "id" TEXT NOT NULL,
    "reportId" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "ipHash" TEXT NOT NULL,
    "result" "ReportVerificationResult" NOT NULL,

    CONSTRAINT "report_verifications_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "user_email_key" ON "user"("email");

-- CreateIndex
CREATE UNIQUE INDEX "session_token_key" ON "session"("token");

-- CreateIndex
CREATE INDEX "session_userId_idx" ON "session"("userId");

-- CreateIndex
CREATE INDEX "account_userId_idx" ON "account"("userId");

-- CreateIndex
CREATE INDEX "verification_identifier_idx" ON "verification"("identifier");

-- CreateIndex
CREATE UNIQUE INDEX "user_profiles_userId_key" ON "user_profiles"("userId");

-- CreateIndex
CREATE UNIQUE INDEX "driver_profiles_profileUuid_key" ON "driver_profiles"("profileUuid");

-- CreateIndex
CREATE UNIQUE INDEX "driver_profiles_userId_engineType_key" ON "driver_profiles"("userId", "engineType");

-- CreateIndex
CREATE INDEX "driver_profile_history_userId_engineType_idx" ON "driver_profile_history"("userId", "engineType", "serverRecordedAt" DESC);

-- CreateIndex
CREATE INDEX "driver_profile_history_driverProfileId_idx" ON "driver_profile_history"("driverProfileId");

-- CreateIndex
CREATE UNIQUE INDEX "driving_sessions_sessionCode_key" ON "driving_sessions"("sessionCode");

-- CreateIndex
CREATE UNIQUE INDEX "driving_sessions_clientSessionId_key" ON "driving_sessions"("clientSessionId");

-- CreateIndex
CREATE INDEX "driving_sessions_userId_idx" ON "driving_sessions"("userId");

-- CreateIndex
CREATE INDEX "driving_sessions_userId_engineType_idx" ON "driving_sessions"("userId", "engineType");

-- CreateIndex
CREATE INDEX "driving_sessions_startedAt_idx" ON "driving_sessions"("startedAt");

-- CreateIndex
CREATE UNIQUE INDEX "drowsiness_alerts_eventId_key" ON "drowsiness_alerts"("eventId");

-- CreateIndex
CREATE INDEX "drowsiness_alerts_sessionId_idx" ON "drowsiness_alerts"("sessionId");

-- CreateIndex
CREATE INDEX "drowsiness_alerts_severity_idx" ON "drowsiness_alerts"("severity");

-- CreateIndex
CREATE UNIQUE INDEX "session_reports_sessionId_key" ON "session_reports"("sessionId");

-- CreateIndex
CREATE UNIQUE INDEX "session_reports_verifyToken_key" ON "session_reports"("verifyToken");

-- CreateIndex
CREATE INDEX "session_reports_userId_idx" ON "session_reports"("userId");

-- CreateIndex
CREATE INDEX "report_verifications_reportId_idx" ON "report_verifications"("reportId");

-- CreateIndex
CREATE INDEX "report_verifications_ipHash_createdAt_idx" ON "report_verifications"("ipHash", "createdAt");

-- AddForeignKey
ALTER TABLE "session" ADD CONSTRAINT "session_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "account" ADD CONSTRAINT "account_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "user_profiles" ADD CONSTRAINT "user_profiles_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "driver_profiles" ADD CONSTRAINT "driver_profiles_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "driver_profile_history" ADD CONSTRAINT "driver_profile_history_driverProfileId_fkey" FOREIGN KEY ("driverProfileId") REFERENCES "driver_profiles"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "driver_profile_history" ADD CONSTRAINT "driver_profile_history_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "driving_sessions" ADD CONSTRAINT "driving_sessions_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "drowsiness_alerts" ADD CONSTRAINT "drowsiness_alerts_sessionId_fkey" FOREIGN KEY ("sessionId") REFERENCES "driving_sessions"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "session_reports" ADD CONSTRAINT "session_reports_sessionId_fkey" FOREIGN KEY ("sessionId") REFERENCES "driving_sessions"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "session_reports" ADD CONSTRAINT "session_reports_userId_fkey" FOREIGN KEY ("userId") REFERENCES "user"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "report_verifications" ADD CONSTRAINT "report_verifications_reportId_fkey" FOREIGN KEY ("reportId") REFERENCES "session_reports"("id") ON DELETE CASCADE ON UPDATE CASCADE;

