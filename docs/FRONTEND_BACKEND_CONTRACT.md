# DriveGuard — Frontend & Backend Contract

> **Source of truth:** `backend/app/main.py`, `backend/app/api/routes/local_monitor.py`, `backend/app/schemas/` and `frontend/app/api/`.
>
> **Architecture:** frames are analysed only on the driver's device (Browser AI, or the Local Python AI on the same machine). The Python backend exposes a **loopback-only** API; the Next.js API routes are the only server-side endpoints and handle auth and persistence. See [ARCHITECTURE.md](./ARCHITECTURE.md).
>
> **Earlier design (retired):** this contract used to include cloud FastAPI endpoints (`/api/v1/sessions`, `/api/v1/profiles`, `/api/v1/calibration`, frame upload to `POST /api/v1/sessions/{id}/frame`, the `/ws/v1/session/{id}` WebSocket), backend-signed tokens from `/api/auth/backend-token`, and a Next.js `/api/v1/[...path]` proxy. They were removed together with the Render deployment; they remain in git history.

---

## 1. Access Model

- **Python backend (`http://127.0.0.1:8000`)**: every `/api/v1/local/*` route and `/ws/local/telemetry` passes through `backend/app/core/local_guard.py`. Requests are refused with `403` unless `LOCAL_CAMERA_API_ENABLED=true` **and** the client and `Host` are loopback (`127.0.0.1` / `localhost` / `::1`). There are no bearer tokens: only processes on the same machine can reach it. `CORS_ORIGINS` lists the web origins allowed to call it from the browser.
- **Next.js API routes**: every route validates the Better Auth session server-side and scopes database queries to `session.user.id`.

---

## 2. Python Backend: Status & Health (public)

| Method | URL | Response fields |
|---|---|---|
| `GET`, `HEAD` | `/` | `service`, `version`, `status` (`"RUNNING"`), `authoritative_engine` (`"DrowsinessEngine"`), `orchestrator` (`"LocalMonitoringService"`), `docs_url` |
| `GET`, `HEAD` | `/health` | `status` (`"HEALTHY"`), `uptime_sec`, `liveness`, `readiness`, `weights.{face_landmarker_task, mobilenetv3_eye_onnx}` |
| `GET`, `HEAD` | `/health/liveness` | `status` (`"ALIVE"`), `service`, `uptime_sec` |
| `GET`, `HEAD` | `/health/readiness` | `status` (`"READY"` \| `"NOT_READY"`), `ready`, `uptime_sec`, `components.{authoritative_pipeline, face_landmarker_task, local_camera_api, desktop_audio, eye_verifier}`; `503` when `face_landmarker.task` is missing |

---

## 3. Python Backend: Local Engine API (`/api/v1/local`, loopback only)

Consumers: `frontend/hooks/use-python-local-engine.ts`, `frontend/lib/monitor/engine-adapter.ts`, `frontend/lib/monitor/python-outbox-sync.ts`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/status` | Engine state: `running`, `camera_opened`, `camera_source`, `operational_state`, `engine_type`, `driver_id`, `is_calibrated`, `is_calibrating`, `frames_processed`, `active_session`, `last_error`, `camera_stream_lost`, `telemetry_age_ms`, `latest_telemetry_stale`, `latest_telemetry` |
| `GET` | `/devices` | Available local camera indices |
| `POST` | `/start` | Open the camera (webcam index or phone URL) and start monitoring |
| `POST` | `/stop` | Stop monitoring and release the camera (`camera_released` confirms the handoff) |
| `POST` | `/calibration/start`, `/calibration/skip`, `/calibration/cancel`, `/calibration/recalibrate` | Guided 4-zone calibration control |
| `GET` | `/profile` | Current `PYTHON` driver profile (`DriverProfileDTO`) |
| `POST` | `/profile/reconcile` | Reconcile the local profile with the cloud copy (`{ driver_id, remote_profile: DriverProfileDTO }`) |
| `GET` | `/sessions`, `/sessions/{session_id}/alerts` | Local SQLite session and alert history |
| `GET` | `/outbox`, `/outbox/unclaimed` | Pending session/alert records to sync to the cloud database |
| `POST` | `/outbox/result` | Report the HTTP outcome of one synced record (`entityType`, `entityId`, `httpStatus`, `error?`) |
| `POST` | `/outbox/claim` | Attach unclaimed records to a signed-in driver |
| `GET` | `/preview.mjpg` | MJPEG preview of the local camera, for display on this machine only |
| `WS` | `/ws/local/telemetry` (mounted at the root) | Server → client stream: an initial `STATUS` snapshot, then telemetry, calibration updates and `SAFETY_EVENT` alerts. The frontend falls back to polling `/status` if the socket drops. |

### Calibration fit in telemetry (`calibration_fit`)

Both engines send the same object in every telemetry frame (Browser AI: `calibrationFit` in `DetectionTelemetry`, mapped to `calibration_fit`). It is `null` while there is nothing to check (not calibrated, or calibrating).

- `status: "CHECKING" | "OK" | "MISMATCH" | "UNVERIFIED"`
- `reason: "TOO_CLOSE" | "TOO_FAR" | null` (set only for `MISMATCH`)
- `open_ear: number | null` (today's open-eye EAR, once measured)

The check runs once per monitoring run and again after a resume, a profile change or (Python) a camera-mount change. It collects 20 s of usable frames (face clear, head in `CENTER`, mouth not wide open), takes the 75th percentile of the EAR and compares it with the calibrated `CENTER` values. `UNVERIFIED` means 60 s passed first. It is advice only: no threshold, alert or operational state depends on it. Recordings store it as `calibration_fit_status`, `calibration_fit_reason` and `calibration_fit_open_ear`. Limits and their reasons: `backend/app/features/calibration_fit.py`, mirrored by `frontend/lib/ai/calibration-fit.ts`.

### Exact `DriverProfileDTO` Schema (`backend/app/schemas/profile.py`)

- `version: int` (default `1`)
- `driver_id: str`
- `calibrated_at: Optional[str]` (ISO-8601 timestamp)
- `is_calibrated: bool` (must be consistent with `calibration_mode`)
- `calibration_mode: Optional[str]` (`"4ZONE"`, `"FOUR_ZONE"`, `"THREE_ZONE"`, `"CENTER_ONLY"`, `"UNCALIBRATED_DEFAULT"`, etc.)
- `zone_baselines: Record<string, ZoneBaselineDTO>` where `ZoneBaselineDTO` has:
  - `zone`, `ear_median`, `ear_mad_scaled`, `dynamic_closure_threshold`, `pitch_median_deg`, `yaw_median_deg`, `sample_count`, `ear_left_median?`, `ear_right_median?`, `blendshape_open_median?`, `confidence_median?`
- `center_ear_median: float` (`[0.0, 1.0]`)
- `blink_duration_median_ms: float`, `blink_duration_mad_ms: float`
- `blink_rcr_median: float`, `blink_rcr_mad: float` (**strict snake_case**)
- `blink_freq_median_per_min: float`, `blink_freq_mad_per_min: float`
- `baseline_perclos_pct: float` (`[0.0, 100.0]`)
- `blink_amplitude_median: float` (`[0.0, 1.0]`)
- `temporal_blinks_sampled: int`, `temporal_window_sec: float`
- `sensitivity_level: str` (`"STANDARD"` \| `"HIGH"` \| `"RELAXED"`)
- `neutral_pitch_deg: float`, `neutral_yaw_deg: float`
- `neutral_rot_mat: Optional<number[3][3]>` (validated SO(3) orthonormal rotation matrix, `det(R) = 1.0 ± 1e-5`)
- `calibration_is_mirrored: Optional<boolean>`
- `calibration_reliability: float`

### Exact `CalibrationPhaseDTO` Schema (`backend/app/schemas/calibration.py`)

- `current_zone: string` (`"CENTER" | "LEFT_MIRROR" | "RIGHT_MIRROR" | "DASHBOARD" | "BLINK_CADENCE"`)
- `phase_index: number` (1-based)
- `total_phases: number`
- `phase_type: "SPATIAL_ZONE" | "BLINK_CADENCE"`
- `zone_progress_pct: number` (`0..100`)
- `total_progress_pct: number` (`0..100`)
- `stable_samples_count: number`
- `target_samples_count: number`
- `elapsed_sec: number`
- `target_duration_sec: number`
- `collected_blinks_count: number`
- `live_blink_rate_per_min: number`
- `last_blink_duration_ms: number | null`
- `live_median_blink_duration_ms: number | null`
- `live_median_blink_rcr: number | null`
- `instruction: string`
- `is_head_in_target_zone: boolean`
- `stability_feedback: string`
- `zone_quality_score: number`
- `is_completed: boolean`
- `rejection_reason: string | null`
- `quality_warnings: string[]`
- `profile: DriverProfileDTO | null`

---

## 4. Next.js API Routes (`frontend/app/api/`)

All routes require a Better Auth session and are scoped to the signed-in user. None of them receive video or frames.

| Method | URL | Role |
|---|---|---|
| `ALL` | `/api/auth/[...all]` | Better Auth handler |
| `GET`, `POST` | `/api/onboarding` | Read and save onboarding choices |
| `GET` | `/api/calibration/profile` | Read the user's `BROWSER` / `PYTHON` calibration profiles |
| `POST` | `/api/calibration/save` | Validate (`lib/calibration/save-payload.ts`) and persist a calibration profile to Neon, per `engineType`. Blink values that were not measured are stored as `NULL` |
| `POST` | `/api/calibration/promote` | Resolve a profile conflict by promoting a stored version (`lib/calibration/promote-payload.ts`); an incomplete snapshot is rejected |
| `POST` | `/api/sessions/start`, `/api/sessions/end` | Create and close a `DrivingSession` record with summary aggregates |
| `GET`, `POST` | `/api/alerts`, `/api/alerts/log` | Read alerts; log a `DrowsinessAlert` and update session counters |
| various | `/api/reports/*` | Signed session reports (PDF, verification, revocation, public key) |
| `GET` | `/api/dashboard/health` | Probes the Next.js server and PostgreSQL (`services.{nextjs, postgresql}`); used by the navbar sync badge and the monitor pre-flight check |
