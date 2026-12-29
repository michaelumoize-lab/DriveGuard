# DriveGuard — Development Setup

How to set up a Windows development machine, configure the environment and run each
monitoring mode. Architecture lives in [`ARCHITECTURE.md`](ARCHITECTURE.md); agent and
engineering rules live in the root [`AGENTS.md`](../AGENTS.md).

## 1. Prerequisites

| Tool | Version | Used for |
| :--- | :--- | :--- |
| Python | 3.11 | Local Python AI backend, desktop launchers, tests |
| Node.js | 22 (22.22.2 or newer; needed by the test tools) | Next.js dashboard, browser AI, frontend tests |
| Git | any recent | Source control |
| Webcam or phone camera app | — | Live monitoring (DroidCam / IP Webcam for a phone) |

## 2. Install

```powershell
# Python backend (from the repository root)
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints.txt
# Optional: audible alarms for the desktop launchers
.\.venv311\Scripts\python.exe -m pip install -r requirements-desktop-audio.txt -c constraints.txt

# Frontend (runs `prisma generate` on postinstall)
cd frontend
npm ci
```

| File | Purpose |
| :--- | :--- |
| `requirements.txt` | What the Python engine needs to run |
| `requirements-dev.txt` | The same, plus the test and lint tools |
| `constraints.txt` | The exact versions that were tested |

The Python engine downloads MediaPipe's `face_landmarker.task` into `backend/weights/`
the first time it starts if the file is missing. The browser engine loads its own copy
from `frontend/public/models/` and its WASM runtime from `frontend/public/wasm/`.

## 3. Environment variables

Never commit a real `.env`. Start from [`.env.example`](../.env.example).

**Backend** (`.env` in the repository root, read by `backend/app/core/config.py`):

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `LOCAL_CAMERA_API_ENABLED` | `false` | Must be `true` to serve `/api/v1/local/*` and `/ws/local/telemetry`. The launch scripts set it. |
| `ALERT_UNIT_PORT` | empty (off) | ESP32 alert unit: `auto` finds it by its USB chip, or name a port such as `COM5`. |
| `CORS_ORIGINS` | localhost:3000 and the Vercel site | Comma-separated list. |
| `DEBUG` | `false` | |

**Frontend** (`frontend/.env`, read by Next.js):

| Variable | Required | Notes |
| :--- | :--- | :--- |
| `DATABASE_URL` | yes | Neon PostgreSQL connection string (Prisma). |
| `BETTER_AUTH_SECRET` | yes | Generate with `openssl rand -base64 32`. |
| `BETTER_AUTH_URL`, `NEXT_PUBLIC_APP_URL` | yes | `http://localhost:3000` locally. |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | for Google sign-in | |
| `REPORT_SIGNING_KEY_ID`, `REPORT_SIGNING_PRIVATE_KEY`, `REPORT_IP_SALT` | for signed session reports | Generate a key pair with `npx tsx scripts/generate-report-signing-key.ts`. |
| `IMAGEKIT_URL_ENDPOINT` | optional | Image delivery. |
| `NEXT_PUBLIC_ENABLE_DEV_SW` | optional | Enables the service worker in `next dev`. |

**Database.** Schema changes and the steps to apply them to Neon are in
[`frontend/prisma/README.md`](../frontend/prisma/README.md). Always create a backup branch first.

## 4. Running each mode

### Browser AI (default)

Runs fully in the browser; no Python process is needed.

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`, sign in, and start monitoring from the dashboard.

### Local Python AI (dashboard + FastAPI)

The dashboard on `localhost` drives the Python engine, which opens the camera itself.

```powershell
.\dev.ps1            # starts both: backend on 127.0.0.1:8000, frontend on :3000
.\dev.ps1 backend    # or one at a time (also: run_backend.bat / run_frontend.bat)
```

Choose the Python engine in the monitor. Switching engines hands the camera over between them;
calibration profiles are stored separately for each engine.

### Standalone desktop monitor (no dashboard)

| Launcher | Source |
| :--- | :--- |
| `launchers\02_run_laptop_webcam.bat` | Built-in webcam |
| `launchers\01_run_phone_camera.bat` | Phone stream URL (menu of presets) |
| `launchers\04_probe_cameras.bat` | Lists local camera indices |

Or run the script directly:

```powershell
.\.venv311\Scripts\python.exe scripts/run_camera_test.py --device 0
```

The window opens on a READY screen: press `SPACE` to start, `c` to calibrate, `h` for help
and `q` to quit. `--record` (or the `r` key) saves a local recording under `data/recordings/`.

## 5. Tests and checks

```powershell
# Python
.\.venv311\Scripts\python.exe -m pytest backend/tests
.\.venv311\Scripts\python.exe -m ruff check .
.\.venv311\Scripts\python.exe -m ruff format .

# Parity fixtures: create them once before `npm test`, and again after any change to
# detection maths or the decision rules. The file is about 20 MB and is not stored in Git.
.\.venv311\Scripts\python.exe scripts/validation/cross_language_parity_harness.py
cd frontend; .\node_modules\.bin\tsx.cmd scripts/verify-parity-harness.ts

# Frontend (inside frontend/)
npm test                  # engine, contract, parity and screen tests
npm run test:coverage     # screen tests with a coverage report
npm run typecheck
npm run lint
npm run format
npm run build
```

`npx tsx scripts/run-tests.ts monitor` runs only the test files whose name contains `monitor`.
`npm run test:e2e` is different: it writes temporary records to the database in `frontend/.env`.

Run all of these on your computer before every push: no hosted service repeats them. The code style is described in
[`CODE_STYLE.md`](CODE_STYLE.md).

Offline video evaluation and recording analysis are described in
[`evaluation/EVALUATION_PROTOCOL.md`](evaluation/EVALUATION_PROTOCOL.md).
