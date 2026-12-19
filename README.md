<div align="center">

# DriveGuard
### Personalized Real-Time AI Driver Drowsiness Detection & Early Warning System

*A camera-based driver monitor that learns how **your** eyes and head look when you are alert, then warns you when you start to fall asleep or stop watching the road.*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-drive--guard--mu.vercel.app-000000.svg?logo=vercel&logoColor=white)](https://drive-guard-mu.vercel.app)
[![Next.js](https://img.shields.io/badge/Next.js-16.5-000000.svg?logo=next.js&logoColor=white)](https://nextjs.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6.svg?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20Vision-4285F4.svg?logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![PostgreSQL](https://img.shields.io/badge/Neon-PostgreSQL-00E599.svg?logo=postgresql&logoColor=white)](https://neon.tech/)

</div>

> [!WARNING]
> **Academic research prototype.** DriveGuard is not certified to automotive safety standards (ISO 26262 / Euro NCAP) and must never be relied on instead of an alert driver. Its detection accuracy has **not yet been measured on study participants** (see [Evaluation status](#evaluation-status)).

---

## Contents

- [The problem](#the-problem)
- [What DriveGuard does differently](#what-driveguard-does-differently)
- [How it works](#how-it-works)
- [Alert levels](#alert-levels)
- [Ways to run it](#ways-to-run-it)
- [Privacy](#privacy)
- [Architecture](#architecture)
- [Validation and evaluation](#validation-and-evaluation)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Known limitations and future work](#known-limitations-and-future-work)

---

## The problem

Most drowsiness detectors watch how open your eyes are and sound an alarm when that value drops below **one fixed number** for everyone. That causes two kinds of mistakes:

- **False alarms for some drivers.** People with naturally narrower eyes, or who squint in sunlight, look "drowsy" to a fixed threshold all the time.
- **False alarms during normal driving.** Looking down at the speedometer or turning to a mirror changes how open the eyes appear on camera, so ordinary glances can trigger warnings.

Drivers who get frequent false alarms learn to ignore them, which defeats the purpose.

## What DriveGuard does differently

1. **It learns each driver.** A short calibration records what *your* open eyes look like in four directions you naturally look while driving: the road (`CENTER`), the left mirror, the right mirror and the dashboard. Each driver gets their own **Personalized Driver Behaviour Profile (PDBP)**, and their own eye-closure thresholds.
2. **It knows where you are looking.** It estimates head direction in 3D, so it can tell a mirror check or a speedometer glance from a dangerous look-away, and compare your eyes against the right baseline for that direction.
3. **It looks at behaviour over time, not single frames.** It combines how long the eyes stay closed, how sluggish blinks are, how much of the last minute the eyes were mostly closed (PERCLOS), yawning, head nodding, and how long you have looked away from the road.
4. **Every alert explains itself.** Each warning carries a reason code and the measured value that triggered it, for example *"Continuous eye closure of 1578 ms exceeds safety limit (1500 ms)"*.
5. **It works offline, on the device.** Video is analysed on your own computer or in your own browser and is never uploaded.

---

## How it works

Each camera frame goes through the same steps:

```text
Camera frame
   │
   ▼
1. Face landmarks ── MediaPipe Face Landmarker finds 478 points on the face
   │                 and a 3D head transformation matrix
   ▼
2. Measurements ──── • Eye openness (EAR, Eye Aspect Ratio)
   │                 • Mouth openness (MAR, for yawns)
   │                 • Head direction (yaw = left/right, pitch = up/down, roll = tilt)
   │                 • Image quality (light level, blur, face visible?)
   ▼
3. Personal check ── Which of the 4 calibrated zones is the head in?
   │                 Is the eye closed compared with *this driver's* baseline for that zone?
   ▼
4. Over time ─────── Closure duration, blink speed, PERCLOS over 60 s,
   │                 yawn detection, nodding, time spent looking away
   ▼
5. Decision ──────── Rule-based state machine picks an alert level and its reason
   │
   ▼
6. Alert ─────────── Sound + on-screen status; recorded in the session history
```

**Calibration in plain words.** The driver looks at each of the four zones for a few seconds while their eyes are open and relaxed. For each zone DriveGuard stores the typical (median) eye openness and how much it normally varies (scaled median absolute deviation, never treated as smaller than 0.015). The eye-closed threshold for that zone sits safely below the driver's own open-eye level. Until calibration is complete the system reports `CALIBRATION_REQUIRED` instead of pretending everything is normal.

**Head direction.** Both engines read head rotation from MediaPipe's facial transformation matrix, converted to the camera's coordinate system. Turning left reads as `LEFT_MIRROR`, turning right as `RIGHT_MIRROR`, and looking down as `DASHBOARD`, each relative to the driver's own calibrated straight-ahead position.

---

## Alert levels

| Level | Meaning | Typical triggers (`STANDARD` sensitivity) |
| :--- | :--- | :--- |
| **NORMAL** | Driver alert | Eyes open, head on the road, or a normal short mirror / dashboard glance |
| **ATTENTION** | Early sign, be careful | Eyes closed for 0.5 s or more · a yawn · PERCLOS at 8 % or more |
| **WARNING** | Fatigue is building up | PERCLOS at 15 % or more · repeated sluggish blinks · repeated yawns together with other fatigue signs · looking away from the road for 3.5 s (5 s while in a mirror zone) |
| **CRITICAL** | Immediate danger | Eyes closed for 1.5 s or more · head nodding down while the eyes are closed · PERCLOS at 30 % or more |

The driver can choose how sensitive the system is. Only the alert limits change; the measurements stay the same.

| Setting | Eyes-closed ATTENTION | Eyes-closed CRITICAL | Look-away WARNING | Mirror-zone limit |
| :--- | :---: | :---: | :---: | :---: |
| `HIGH` | 0.4 s | 1.2 s | 2.5 s | 4 s |
| `STANDARD` (default) | 0.5 s | 1.5 s | 3.5 s | 5 s |
| `RELAXED` | 0.6 s | 1.8 s | 4 s | 6 s |

If the face is lost, the image is too dark or blurry, or the camera stops delivering frames, the system reports **degraded / insufficient data** rather than `NORMAL`. Alerts also have a short recovery time and repeat cool-downs so that one event does not cause a storm of warnings.

---

## Ways to run it

The same detection logic exists twice, once in **TypeScript** (runs in the browser) and once in **Python** (runs on the desktop). An automated harness checks that both give the same answers.

| Mode | Where the AI runs | Camera | Works offline | Best for |
| :--- | :--- | :--- | :---: | :--- |
| **Browser AI** *(default)* | In the browser (MediaPipe WebAssembly) | Webcam via the browser | Yes | Using the web app with nothing to install, including the [live demo](https://drive-guard-mu.vercel.app) |
| **Local Python AI** | Local server on `127.0.0.1:8000` | Webcam or phone camera, opened directly | Yes | Higher frame rate; running the locally hosted web dashboard against the desktop engine |
| **Desktop launchers** | Standalone Python window ([`launchers/`](launchers/)) | Webcam or phone camera | Yes | Camera test tools (`01_*`, `02_*`) that write optional local `.jsonl` recordings, not syncable dashboard sessions |

> [!NOTE]
> Local Python AI and its outbox sync require the dashboard to run on localhost; the deployed site uses the Browser engine. The desktop launchers (`launchers/01_*`, `02_*`) are camera test tools that write optional `.jsonl` recordings, not syncable sessions.

**Frame rates.** The browser engine is deliberately limited to about 12 frames per second so it does not overload laptop processors. At that rate blink-speed details are rough, so they are shown for information only and never decide an alert on their own. The Python engine typically runs at about 14 FPS on a laptop webcam.

**The web dashboard** (Next.js) also provides sign-in, calibration, the live monitor, driving session history and alert timelines, and an FPS benchmark. The **hardware page is a simulation** of a planned alert unit; no physical hardware is connected.

---

## Privacy

- **Video never leaves the device.** Frames are analysed in the browser or on the local machine. Only session summaries and alert events are synced to the cloud database, and only for a signed-in user.
- **No video in the database.** PostgreSQL stores profiles, sessions and alerts, never images.
- **Recordings are opt-in and local.** Browser telemetry stays in memory until the user exports it. Desktop recordings (video plus per-frame data) are only made when the user presses `r` or starts with `--record`, and are saved to the local `data/recordings/` folder.
- **The local Python server only accepts connections from the same computer**, and only when explicitly enabled. No part of the system accepts camera frames over the network.
- **Every cloud request is checked against the signed-in user**, so drivers can only see their own data.

---

## Architecture

```mermaid
flowchart LR
    subgraph Client ["Next.js 16 Dashboard (Browser)"]
        UI["Live Monitor, Calibration & Analytics"]
        WASM["Browser AI Engine\n(MediaPipe WASM + TS Pipeline)"]
        IDB[("IndexedDB\nOffline Queue & Profile")]
        AUDIO["Web Audio Alert Engine"]
        UI <--> WASM
        WASM <--> IDB
        UI --> AUDIO
    end

    subgraph LocalPy ["Local Python AI (Optional / Desktop)"]
        API["FastAPI Loopback Server\n(127.0.0.1:8000)"]
        PY["Python DrowsinessEngine\n(MediaPipe + OpenCV)"]
        SQLITE[("Local SQLite &\nJSON Profiles")]
        API <--> PY
        PY <--> SQLITE
    end

    subgraph Cloud ["Cloud Persistence & Auth"]
        PG[("Neon Serverless PostgreSQL\n(Prisma ORM + Better Auth)")]
    end

    UI <-->|"HTTP / WS / MJPEG\n(Local Python Mode)"| API
    UI <-->|"Authenticated REST Sync"| PG
```

| Layer | Technology |
| :--- | :--- |
| Web app | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, shadcn/ui, Recharts |
| Browser AI | MediaPipe Tasks Vision (WebAssembly), TypeScript pipeline in `frontend/lib/ai/`, Web Audio API |
| Desktop AI | Python 3.11, MediaPipe, OpenCV, NumPy, FastAPI + Uvicorn |
| Sign-in | Better Auth |
| Storage | Neon PostgreSQL via Prisma (cloud); IndexedDB (browser, offline); SQLite + JSON (desktop) |

Browser and Python calibration profiles are stored separately, because the two engines see the camera differently. Switching between them releases the camera from one before the other opens it.

---

## Validation and evaluation

### Correctness checks

- **Cross-language parity harness.** Feeds the same inputs to the Python and TypeScript engines and checks that every measurement, zone and alert decision matches: **10,364 checks** across static head poses, multi-frame fatigue sequences and all three sensitivity settings.
- **Automated tests.** Python and TypeScript test suites cover eye and mouth geometry, calibration limits, head-pose conversion, mirror-zone time limits, alert storm protection, the offline sync queue, camera hand-over and the session recorder.
- **Checks before every push.** Both test suites, the parity harness, the linters and a production build are run on the development computer.

### Evaluation tooling

| Tool | What it does |
| :--- | :--- |
| Session recording (desktop launchers, `r` key) | Saves a real-time review video plus one data row per processed frame |
| Spoken cue track ([`scripts/make_cue_track.py`](scripts/make_cue_track.py)) | Generates an audio file that tells the participant when to look at a mirror, close their eyes, nod, yawn and so on, so every session follows the same script |
| Study evaluator ([`frontend/scripts/evaluate-study.ts`](frontend/scripts/evaluate-study.ts)) | Compares recordings with the scripted events: detection rate, alert delay, false alarms per hour, and threshold sweeps |
| Offline video runner ([`scripts/run_video_eval.py`](scripts/run_video_eval.py)) | Runs the Python engine on video files (for example the YawDD dataset) and produces data in the same format |
| Recording analysers | [`scripts/analyze_recording.py`](scripts/analyze_recording.py) (Python) and `npm run analyze:frontend` (browser `.jsonl` exports) |
| FPS benchmark | Dashboard page that measures what frame rate the browser engine reaches on a given computer |

### Evaluation status

The study protocol and analysis tools are complete and tested ([`EVALUATION_PROTOCOL.md`](docs/evaluation/EVALUATION_PROTOCOL.md)). **Pilot sessions are in progress and participant recordings have not been made yet**, so no accuracy, false-alarm or delay figures are claimed. Recordings, datasets and results stay on the local machine in the git-ignored `data/` folder.

---

## Project structure

```text
DriveGuard/
├── frontend/               # Next.js dashboard, Prisma schema, browser AI engine (lib/ai/), evaluation scripts
├── backend/                # FastAPI service, Python detection engine, camera + session recorder, tests
├── launchers/              # Double-click desktop launchers (phone camera, laptop webcam, tests, camera probe)
├── scripts/
│   ├── validation/         # Python ↔ TypeScript parity harness (creates its fixtures)
│   ├── video_eval/         # Offline video runner internals (used by run_video_eval.py)
│   ├── research/           # Research-only experiments, not used by live monitoring
│   └── *.py                # Cue track, recording analyser, video runner, utilities
├── docs/                   # Documentation (start at docs/README.md)
│   ├── evaluation/         # Study protocol, session script, label template
│   └── archive/            # Finished audits and plans
└── data/                   # Local only (git-ignored): recordings, datasets, study results
```

---

## Documentation

The full list is in the [documentation index](docs/README.md).

| Document | What it covers |
| :--- | :--- |
| [Development Setup](docs/DEVELOPMENT.md) | Installing, configuring, running and testing the project |
| [Code Style and Organisation](docs/CODE_STYLE.md) | Where code belongs and how it is written |
| [Mathematical & Algorithmic Spec](docs/02_mathematical_and_algorithmic_spec.md) | EAR/MAR formulas, calibration statistics, head pose and PERCLOS |
| [System Architecture & Schemas](docs/03_system_architecture_and_schemas.md) | Data flows, telemetry format and database design |
| [Supervisor Architecture Guide](docs/SUPERVISOR_ARCHITECTURE_GUIDE.md) | Walk-through of the code for reviewers |
| [Limitations & Future Work](docs/LIMITATIONS_AND_FUTURE_WORK.md) | What the system cannot do yet, and why |
| [Evaluation Protocol](docs/evaluation/EVALUATION_PROTOCOL.md) and [Session Script](docs/evaluation/SESSION_SCRIPT.md) | How study sessions are recorded, labelled and scored |
| [Phone Camera Setup Guide](docs/PHONE_CAMERA_SETUP_GUIDE.md) | Using a phone as the camera for the desktop engine |
| [Embedded Hardware Subsystem](docs/05_embedded_hardware_subsystem.md) | Specification of the planned physical alert unit |
| [Academic Novelty & Defense Guide](docs/ACADEMIC_NOVELTY_AND_DEFENSE_GUIDE.md) | Research contributions, comparison with existing work, viva preparation |

---

## Known limitations and future work

**Current limitations** (full list in [Limitations & Future Work](docs/LIMITATIONS_AND_FUTURE_WORK.md)):

- **Daylight only.** An ordinary camera cannot see the eyes in a dark cabin; the system reports degraded conditions instead of warning.
- **Hidden eyes.** Behind sunglasses or strong glare the face model still guesses eye shape, which can cause missed or false alarms.
- **Looking down lowers the eyelids.** Long downward looks (for example at a phone) can be read as eye closure.
- **Fixed baseline.** Posture and lighting drift over a long drive, but the personal baseline stays fixed until the driver recalibrates.
- **Thresholds come from the literature**, not yet tuned on recorded data.

**Future work:**

- Complete the participant study and report measured results.
- Build the physical alert unit (ESP32 with buzzer, display, status LED and acknowledge button), which is specified but not yet built.
- Infrared camera support for night driving.
- Adapting the baseline during long drives.

---

<div align="center">
Developed by <b>Michael Umoize</b> · Computer Vision & Intelligent Transportation Systems
</div>
