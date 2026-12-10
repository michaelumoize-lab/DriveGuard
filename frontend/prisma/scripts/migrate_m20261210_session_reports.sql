-- DriveGuard Verifiable Session Reports Forward Migration: m20261210_session_reports
-- Strictly additive migration: adds nullable Phase 1 session aggregates to
-- public.driving_sessions and introduces public.session_reports and
-- public.report_verifications (+ ReportVerificationResult enum).
--
-- Pre-migration Neon backup snapshot branch: backup-pre-session-reports-20261210
-- (parent: production / br-super-waterfall-begt3ijn, LSN: 0/2E640F0)
--
-- Retention note: `report_verifications` grows with every verification scan.
-- Periodically prune rows older than 90 days (e.g., via scheduled job or manual
-- maintenance: DELETE FROM public.report_verifications WHERE "createdAt" < NOW() - INTERVAL '90 days').

BEGIN;

-- CreateEnum
CREATE TYPE public."ReportVerificationResult" AS ENUM (
  'VERIFIED',
  'INVALID',
  'REVOKED',
  'EXPIRED',
  'RATE_LIMITED'
);

-- AlterTable: nullable Phase 1 aggregate columns so pre-existing sessions show "not recorded"
ALTER TABLE public."driving_sessions"
  ADD COLUMN "attentionSeconds" DOUBLE PRECISION,
  ADD COLUMN "avgQualityScore"  DOUBLE PRECISION,
  ADD COLUMN "criticalSeconds"  DOUBLE PRECISION,
  ADD COLUMN "degradedSeconds"  DOUBLE PRECISION,
  ADD COLUMN "offRoadSeconds"   DOUBLE PRECISION,
  ADD COLUMN "warningSeconds"   DOUBLE PRECISION,
  ADD COLUMN "yawnCount"        INTEGER;

-- CreateTable
CREATE TABLE public."session_reports" (
  "id"            TEXT NOT NULL,
  "sessionId"     TEXT NOT NULL,
  "userId"        TEXT NOT NULL,
  "verifyToken"   TEXT NOT NULL,
  "shortCode"     TEXT NOT NULL,
  "finalHash"     TEXT NOT NULL,
  "signature"     TEXT NOT NULL,
  "keyId"         TEXT NOT NULL,
  "schemaVersion" INTEGER NOT NULL DEFAULT 1,
  "summary"       JSONB NOT NULL,
  "revokedAt"     TIMESTAMP(3),
  "expiresAt"     TIMESTAMP(3),
  "createdAt"     TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

  CONSTRAINT "session_reports_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE public."report_verifications" (
  "id"        TEXT NOT NULL,
  "reportId"  TEXT,
  "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
  "ipHash"    TEXT NOT NULL,
  "result"    public."ReportVerificationResult" NOT NULL,

  CONSTRAINT "report_verifications_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "session_reports_sessionId_key" ON public."session_reports"("sessionId");
CREATE UNIQUE INDEX "session_reports_verifyToken_key" ON public."session_reports"("verifyToken");
CREATE INDEX "session_reports_userId_idx" ON public."session_reports"("userId");

CREATE INDEX "report_verifications_reportId_idx" ON public."report_verifications"("reportId");
CREATE INDEX "report_verifications_ipHash_createdAt_idx" ON public."report_verifications"("ipHash", "createdAt");

-- AddForeignKey
ALTER TABLE public."session_reports"
  ADD CONSTRAINT "session_reports_sessionId_fkey"
  FOREIGN KEY ("sessionId") REFERENCES public."driving_sessions"("id")
  ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE public."session_reports"
  ADD CONSTRAINT "session_reports_userId_fkey"
  FOREIGN KEY ("userId") REFERENCES public."user"("id")
  ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE public."report_verifications"
  ADD CONSTRAINT "report_verifications_reportId_fkey"
  FOREIGN KEY ("reportId") REFERENCES public."session_reports"("id")
  ON DELETE CASCADE ON UPDATE CASCADE;

COMMIT;
