# DriveGuard — System Architecture

**Status:** Current architecture (local-only processing)
**Detection engines:** Browser AI (`frontend/lib/ai/`, default) and Local Python AI (`backend/app/`, optional)
**Python orchestrator:** `LocalMonitoringService` (`backend/app/services/local_monitoring_service.py`)
**Python intelligence core:** `DrowsinessEngine` (`backend/app/intelligence/drowsiness_engine.py`)

---

## 1. Architectural Overview

Camera frames are analysed only on the driver's own device. There are two interchangeable detection engines, kept in step by the cross-language golden parity harness:

- **Browser AI (default):** MediaPipe Face Landmarker (WASM) plus the TypeScript pipeline in `frontend/lib/ai/` (`BrowserDetectionEngine`). Runs entirely in the browser tab and keeps working offline; events queue in IndexedDB (`OfflineEventQueue`).
- **Local Python AI (optional):** the FastAPI app in `backend/app/main.py`, run on the same machine. It opens the camera itself (OpenCV webcam or phone IP stream), runs `LocalMonitoringService`, and exposes a **loopback-only** API under `/api/v1/local/*` plus the `/ws/local/telemetry` WebSocket (enabled with `LOCAL_CAMERA_API_ENABLED=true`). The desktop launchers (`scripts/run_camera_test.py`) use the same service directly, without FastAPI.

The **Next.js app** (`frontend/`) is the user interface and the only server-side component. Its API routes (`frontend/app/api/`) authenticate the user with Better Auth and store session summaries, alert events and calibration profiles in **Neon PostgreSQL** via Prisma. No video or frames are sent to it.

```mermaid
flowchart TD
    subgraph Device ["Driver's device"]
        subgraph Browser ["Browser tab"]
            GUM["getUserMedia camera"]
            BAI["Browser AI\n(MediaPipe WASM + frontend/lib/ai)"]
            UI["Next.js UI\n(live monitor, calibration, dashboard)"]
            IDB["IndexedDB\n(profiles + offline event queue)"]
        end
        subgraph Python ["Local Python AI (optional, 127.0.0.1:8000)"]
            CAM["OpenCV webcam / phone IP camera"]
            LCC["LocalCameraController"]
            LMS["LocalMonitoringService"]
            SQL["SQLite outbox + JSON ProfileStore"]
        end
    end

    subgraph Cloud ["Next.js server + Neon PostgreSQL"]
        API["Next.js API routes\n(Better Auth session check)"]
        DB["Neon PostgreSQL\n(sessions, alerts, profiles)"]
    end

    GUM --> BAI --> UI
    BAI --> IDB
    CAM --> LCC --> LMS --> LCC
    LCC -->|"/ws/local/telemetry, /api/v1/local/*\n(loopback only)"| UI
    LMS --> SQL
    UI -->|"summaries, alerts, profiles\n(no video)"| API --> DB
```

The two engines never share the camera: switching modes runs the two-phase camera handoff (`executeTwoPhaseCameraHandoff`), and calibration profiles are stored per engine (`@@unique([userId, engineType])`).

> **Earlier design (retired).** Before the local-only design, the backend also ran as a cloud service (deployed on Render): the browser could upload frames to `POST /api/v1/sessions/{id}/frame` or the `/ws/v1/session/{id}` WebSocket, behind a `REMOTE_FRAME_INGEST_ENABLED` gate and backend-signed tokens, with a Next.js `/api/v1/*` proxy and cloud profile sync. Once the browser engine reached parity it was no longer used, and it was removed (with `SessionAIEngine`, `SessionManager` and their tests) so that frames can no longer leave the device by any route. The code remains in git history.

---

## 2. Authoritative Processing Pipeline

Every frame entering `LocalMonitoringService.process_adapted_frame()` executes the same deterministic sequence:

1. **Frame Quality Analysis (`backend/app/camera/frame_quality.py`)**  
   Computes grayscale luminance and Laplacian blur variance to produce `FrameQualityResult` (`EXCELLENT`, `ACCEPTABLE`, `BLURRY`, `POOR_LIGHTING`, `UNUSABLE`, and `is_viable_for_inference`).
2. **Facial Landmark Localization (`backend/app/vision/face_landmarker.py`)**  
   Runs MediaPipe Tasks `FaceLandmarker` in `RunningMode.VIDEO`, enforcing strict monotonic millisecond timestamps, genuine landmark/framing confidence (`_estimate_landmark_confidence`), and frame-timestamp-driven face-loss grace handling (`FaceLandmarkResult`).
3. **Physiological Feature Extraction (`backend/app/features/feature_extractor.py`)**  
   Orchestrates:
   - `estimate_head_pose` (`head_pose.py`): head rotation is taken first from MediaPipe's facial transformation matrix (`rotation_from_facial_transform`, OpenGL→OpenCV basis conjugation); `cv2.solvePnP` is only a fallback. Then 3D $SO(3)$ neutral-frame decoupling ($R_{\text{relative}} = R_{\text{neutral}}^T R$), mirror conjugation (`M @ R @ M`), and zone classification with hysteresis.
   - `YawnDetector` (`mar.py`): inner-lip MAR with Schmitt hysteresis, a 1500 ms freeze limit, and bounded authentic yawn durations.
   - Safe-latch PDBP threshold switching (`validate_profile_feasibility` rejects `UNCALIBRATED_DEFAULT` / `sample_count == 0`).
   - `extract_eye_aspect_ratio` (`ear.py`): aspect-ratio-corrected 6-point EAR, C1-continuous yaw weighting, and bounded downward-pitch compensation.
   - `BlinkKinematicsDetector` (`blink_detector.py`): 6-state Schmitt-trigger hysteretic FSM preserving closure onset across single-frame EAR jitter, `REOPENING_TIMEOUT_MS = 1000 ms`, and sub-frame velocity/RCR kinematics.
   - `PerclosCalculator` (`perclos.py`): rolling 60 s time-weighted P80 with exact boundary clipping, exclusion of freezes over 1500 ms, and 50% coverage gating.
4. **Optional Calibration & Passive Shadow Side-Branches**  
   - `GuidedCalibrationSession` (`backend/app/ai/pdbp_calibration.py`) consumes raw uncompensated `weighted_ear`, genuine `compute_calibration_geometric_reliability()`, and 3D `rot_mat` for $SO(3)$ geodesic medoid aggregation.
   - `EyeCNNShadowWorker` (`backend/app/ai/eye_shadow_observer.py`) runs asynchronously on a daemon thread strictly as a passive diagnostic observer when enabled locally; it **never** feeds into or overrides drowsiness decisions.
5. **Drowsiness Intelligence (`backend/app/intelligence/drowsiness_engine.py`)**  
   - `SignalConfidenceEvaluator` (`confidence.py`) computes scalar confidence and independent channel viability (`head_pose_viable`, `ocular_viable`, `yawn_viable`).
   - `TemporalAnalyzer` (`temporal_analyzer.py`) tracks continuous eye closure (gated by channel-specific `ocular_viable`), nodding microsleep, rolling 30 s/60 s blinks and yawns, and off-road/downward head-orientation dwell.
   - `DecisionEngine` (`decision_engine.py`) arbitrates the 5-level `DrowsinessState` (`CRITICAL_WARNING > DROWSINESS_WARNING > ATTENTION > NORMAL`, plus `INSUFFICIENT_DATA`) with dual recovery timers and authoritative `is_alert_recovering`.
6. **Alert State Management (`backend/app/alerts/alert_state_manager.py`)**  
   Translates `DrowsinessAssessment` into discrete user-facing `AlertState` (`NORMAL`, `ATTENTION`, `WARNING`, `CRITICAL`) and `AlertTransition` events.
   - In **local desktop mode**, `AlertDispatcher` dispatches priority-ordered audio warnings (`AudioWarningEngine`) and UTC-timestamped JSONL records (`AlertEventLogger`).
   - When the web app drives the local engine (`LocalCameraController`), alert states are streamed to the browser over `/ws/local/telemetry`, which plays the warning through the Web Audio API.

---

## 3. Role of Each Core Python Service

| Service / Module | File Path | Responsibility |
|---|---|---|
| **Frame Adapters** | `backend/app/services/frame_adapters.py` | Normalise `FramePacket`, encoded bytes, RGB24 and BGR24 arrays into validated `AdaptedFrame` envelopes. |
| **LocalMonitoringService** | `backend/app/services/local_monitoring_service.py` | The single Python pipeline orchestrator, shared by the desktop launchers, the offline video evaluator and the loopback API. Produces `LocalMonitoringFrameResult` and the zero-video `ProcessedTelemetrySnapshot`. |
| **LocalCameraController** | `backend/app/services/local_camera_controller.py` | Owns the camera and capture thread for the loopback API: start/stop, calibration commands, MJPEG preview, WebSocket fan-out, camera-stream-lost and stale-telemetry reporting, and the SQLite outbox. |
| **ProfileStore** | `backend/app/services/profile_store.py` | Thread-safe atomic JSON persistence for `DriverProfileDTO` with path sanitisation, corrupt-file quarantine and rollback. |
| **Local API routes** | `backend/app/api/routes/local_monitor.py` | `/api/v1/local/*` REST routes and `/ws/local/telemetry`, all behind the loopback guard (`require_loopback_http` / `require_loopback_ws`). |

---

## 4. How the Web App Uses the Local Python Engine

1. The user starts `backend.app.main` locally with `LOCAL_CAMERA_API_ENABLED=true`. On startup the app verifies `backend/weights/face_landmarker.task`.
2. `frontend/hooks/use-python-local-engine.ts` calls `POST /api/v1/local/start` on `http://127.0.0.1:8000` (after the browser has released its own camera) and subscribes to `/ws/local/telemetry`, falling back to polling `GET /api/v1/local/status`.
3. Calibration runs on the Python side (`/api/v1/local/calibration/*`); the resulting `PYTHON` profile is reconciled with Neon through the Next.js calibration routes.
4. Sessions and alerts are written to the local SQLite outbox. `frontend/lib/monitor/python-outbox-sync.ts` reads it (`/api/v1/local/outbox`), posts each item to the Next.js routes (`/api/sessions/start`, `/api/alerts/log`, `/api/sessions/end`), and reports the outcome back (`/api/v1/local/outbox/result`).

---

## 5. How the Desktop Launchers Use the Engine

`scripts/run_camera_test.py` (started by `launchers/01_run_phone_camera.bat` and `launchers/02_run_laptop_webcam.bat`) is a desktop capture, HUD, keyboard-control and recording harness:

1. Opens a USB webcam (`OpenCVCamera`) or phone IP stream (`PhoneCamera`) via `backend/app/camera/camera_manager.create_camera()`.
2. Creates `LocalMonitoringService` with local audio warnings (`AudioWarningEngine`) and event logging (`AlertEventLogger`) enabled.
3. Adapts each `FramePacket` with `CameraFrameAdapter` and calls `process_adapted_frame()`.
4. Draws the landmark overlay and HUD (`backend/app/camera/monitor_view.py`) and optionally records telemetry with `SessionRecorder`.

---

## 6. Legacy Research Code

The older direct AI stack (`ai.risk_engine`, `ai.blink_kinematics`, `ai.gaze_attention`, `ai.landmarker`, `ai.geometry`, `ai.cascade_classifier`) lives in `backend/app/ai/legacy/` and is research-only; research scripts and tests import it as `backend.app.ai.legacy.*` (the old `backend/app/ai/*.py` re-export shims were removed). The detection pipeline never imports it, which AST and fresh-process tests in `backend/tests/test_technical_debt_remediation.py` enforce. The one exception is the optional, non-authoritative eye-shadow observer (`eye_shadow_observer.py`, off by default), which reuses the legacy eye-crop helper (see [TECHNICAL_DEBT.md](archive/TECHNICAL_DEBT.md)).

---

## 7. Adding a New Camera or Video Source

1. Add an adapter in `backend/app/services/frame_adapters.py` that validates frame shape/dtype and emits an immutable `AdaptedFrame(frame_bgr, timestamp_ms, frame_width, frame_height, frame_index, source_id, is_mirrored)`.
2. Feed it into `LocalMonitoringService.process_adapted_frame(adapted)` on the same machine (as `scripts/run_video_eval.py` does for video files).
3. Do **not** compute EAR, MAR, blinks, PERCLOS, head pose or alert transitions inside the adapter.
