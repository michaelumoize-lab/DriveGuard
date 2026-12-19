# DriveGuard — Feature Audit, Research Verification and Graduate Report 1 Material

> **Archived.** Kept as a record of its date; file names, numbers and plans may be out of date.
> Current documents are listed in [the documentation index](../README.md).

**Project:** DriveGuard: a personalised, AI-based system that detects driver drowsiness and gives early warnings
**Audit type:** Read-only repository audit (no source, configuration, model or database files were changed)
**Repository state audited:** branch `main`, commit `659316c` (merge of PR #24, which contains commit `431d72e`, "Safety and accuracy fixes…")
**Audit date:** 9 December 2026

---

## How to read this document

The five deliverables you asked for are in this order:

| Part | Content |
|---|---|
| **0** | Audit method, scope and what was *not* verified |
| **Deliverable 1** | Complete feature inventory (table with status and file evidence) |
| **Deliverable 2** | Technical explanation of every feature, metric and formula |
| **Deliverable 3** | Comparison with published research, with references and URLs |
| **Deliverable 4** | Technical gap analysis, ordered by priority |
| **Deliverable 5** | Draft material for Graduate Report 1 (Sections 1–20) |
| **References** | Full list of sources with working URLs |

**Status labels used throughout**

| Label | Meaning in this audit |
|---|---|
| **IMPLEMENTED** | The code exists and is executed in the live monitoring pipeline (an execution path was traced) |
| **PARTIAL** | Some of it exists, but an important part is missing, or it exists in one engine only |
| **EXPERIMENTAL** | The code exists, but it is off by default or used only by research scripts. It never influences alerts |
| **PLANNED** | Only designed or documented. No working code |
| **UNVERIFIED** | Code exists, but there is not enough evidence that it works correctly (for example, accuracy was never measured) |

---

## 0. Audit method and limitations

### 0.1 What was inspected

The full live execution path was traced in **both** monitoring engines:

- **Python engine (local desktop / FastAPI):**
  `backend/app/services/local_monitoring_service.py` → `camera/frame_quality.py` → `vision/face_landmarker.py` → `features/feature_extractor.py` (`ear.py`, `head_pose.py`, `mar.py`, `blink_detector.py`, `perclos.py`, `profile_validation.py`) → `intelligence/drowsiness_engine.py` (`confidence.py`, `temporal_analyzer.py`, `decision_engine.py`) → `alerts/alert_state_manager.py` → `alerts/alert_dispatcher.py` → `alerts/audio_warning_engine.py`.
  The guided calibration is in `ai/pdbp_calibration.py`, and the optional CNN is in `ai/eye_shadow_observer.py`.
- **Browser engine (default in the web app):** `frontend/lib/ai/browser-detection-engine.ts`, `mediapipe-service.ts`, `feature-extractor.ts`, `head-pose.ts`, `decision-engine.ts`, `temporal-analyzer.ts`, `pdbp-calibration.ts`, `confidence.ts`, `frontend/lib/camera/optical-quality.ts`, `frontend/lib/audio/audio-engine.ts`.
- **Persistence and privacy:** `frontend/prisma/schema.prisma`, `frontend/lib/ai/offline-event-queue.ts`, `browser-profile-store.ts`, `backend/app/services/profile_store.py`, `local_db.py`, `backend/app/core/local_guard.py`, `backend/app/camera/session_recorder.py`, and the FastAPI routes.
- **Hardware:** a search of the whole repository for serial/ESP32/OLED/buzzer code, plus `frontend/app/dashboard/hardware/page.tsx` and `docs/05_embedded_hardware_subsystem.md`.
- **Model assets:** `backend/weights/face_landmarker.task`, `backend/weights/mobilenetv3_eye.onnx`, `frontend/public/models/face_landmarker.task`, `data/benchmark_models/*.onnx`.

### 0.2 What was NOT done (important for honesty in your report)

- **No tests were run** during this audit: not `pytest`, not the golden parity harness, not `tsc`. The pass counts quoted here come from commit messages, not from this session.
- **No accuracy or latency figures were measured.** The repository contains research outputs (`backend/research/outputs/*.json`, figures, `mobilenetv3_mrl_metrics.json`), but this audit did **not** reproduce them. Do not quote them in the report until you have re-run and checked them yourself.
- The live application was **not** run with a camera. All behaviour statements come from reading code.

### 0.3 The most important findings, in brief

1. **The decision system is rule-based, not a weighted risk score.** No neural network and no weighted sum decides alerts. A *deterministic state machine* applies explicit rules to EAR-based eye closure, PERCLOS, blink duration, yawns, head pose and face visibility, with time-based hysteresis. (The old weighted "risk engine" sits in `backend/app/ai/legacy/` and is not used.)
2. **MediaPipe Face Landmarker is the only machine-learning model in the live pipeline.** The MobileNetV3 ONNX eye classifier is EXPERIMENTAL. It is off by default (`cnn_shadow_enabled=False`), it runs only as a passive "shadow" observer when enabled with `--cnn-shadow`, and it can never change an alert.
3. **No physical hardware is implemented.** There is no ESP32 firmware, no serial (pyserial) code, no OLED, buzzer, LED or button code. `/dashboard/hardware` is a browser simulation that says so on screen. The hardware design document also differs from your intended architecture (see Gap G5).
4. **The two engines are no longer equivalent.** Commit `431d72e` added several safety fixes to the **Python engine only**: P80 PERCLOS, closure bridging across gaps, face-loss escalation, the prolonged-blink fraction rule and the mirror-zone dwell limit. The commit message itself says the browser engine was not updated and the parity fixtures were not regenerated. **The Browser engine is the default in the web app**, so this is the most important gap (G1).
5. **There is no measured evaluation of detection accuracy** in the current code base (G2). Every threshold is a reasoned heuristic, not a validated optimum.

---

# DELIVERABLE 1 — Complete feature inventory

"Py" = Python engine, "Br" = Browser engine. Paths are relative to the repository root.

### A. Camera and face detection

| # | Feature | Purpose | How it is implemented | Key files / functions | Status |
|---|---|---|---|---|---|
| A1 | Laptop webcam capture (Py) | Get frames | OpenCV `VideoCapture`, target 1280×720 @ 30 FPS, buffer size 1 (always the newest frame), 5 warm-up frames, reconnect timeout 5 s | `backend/app/camera/camera_config.py` (`CameraConfig`), `opencv_camera.py` | IMPLEMENTED |
| A2 | Phone / IP camera capture (Py) | Use a smartphone as the car camera | Network stream reader | `backend/app/camera/phone_camera.py`, `launchers/01_run_phone_camera.bat` | IMPLEMENTED |
| A3 | Browser webcam capture (Br) | Get frames in the web app | `getUserMedia`, ideal 640×480, user-facing; AI inference scheduled at 12 FPS by default (clamped to 5–30) | `frontend/lib/camera/camera-utils.ts`, `browser-detection-engine.ts` (`targetInferenceFps: 12`) | IMPLEMENTED |
| A4 | Camera-positioning guide | Help the user place the camera | Face height must be 18–50 % of the frame height; face centre must lie in a safe zone; yaw/pitch limits depend on the mount (webcam ±8° yaw, angled mount ±32° yaw) | `backend/app/camera/positioning_guide.py` (`evaluate_camera_position`), `frontend/lib/camera/positioning-evaluator.ts` | IMPLEMENTED |
| A5 | Camera-mount modes | Support a centred webcam and an oblique car mount | `webcam` / `angled` modes change the calibration yaw/pitch limits; optional separate profile per mount | `positioning_guide.py`, `LocalMonitoringService.set_camera_mount` | IMPLEMENTED (Py) |
| A6 | Face Landmarker (478 3D points) | Find the face and its landmarks | MediaPipe Tasks FaceLandmarker, VIDEO mode, `num_faces=1`, detection/presence/tracking confidence 0.5, blendshapes off | Py: `backend/app/vision/face_landmarker.py`; Br: `frontend/lib/ai/mediapipe-service.ts` | IMPLEMENTED |
| A7 | Landmark confidence estimate (Py) | Rate how trustworthy a detected face is | Heuristic: share of 16 anchor landmarks inside the frame margins, plus face-scale checks, plus native presence scores where available | `DriveGuardFaceLandmarker._estimate_landmark_confidence` | IMPLEMENTED (heuristic, UNVERIFIED as a calibrated probability) |
| A8 | Face-loss grace | Ignore very short tracking drop-outs | Landmarker: 0.4 s `FACE_LOST_GRACE`; decision engine: 1.0 s grace before `INSUFFICIENT_DATA` / escalation | `face_landmarker.py`, `decision_engine.py` | IMPLEMENTED |
| A9 | Frame-quality check (Py) | Detect dark, glaring or blurry frames | Mean grey-level luminance (dark < 35, glare > 225); variance of the Laplacian for blur (< 80, or an adaptive threshold of 0.5 × P75 of recent sharpness, floor 30; severe ≤ 20) | `backend/app/camera/frame_quality.py` (`FrameQualityAnalyzer`) | IMPLEMENTED |
| A10 | Frame-quality check (Br) | Same, in the browser | Computed on a 160×90 down-sampled canvas; dark < 38, glare > 215, blur < 75; no adaptive threshold | `frontend/lib/camera/optical-quality.ts` | IMPLEMENTED (thresholds differ from Py) |
| A11 | Head pose, Py | 3D head orientation | `cv2.solvePnP` (SQPnP) on 5 rigid landmarks against a canonical 3D face model; reprojection checks; 2D fallback at extreme yaw | `backend/app/features/head_pose.py` (`estimate_head_pose`) | IMPLEMENTED |
| A12 | Head pose, Br | 3D head orientation | MediaPipe facial transformation matrix, converted from OpenGL to OpenCV axes (R_cv = C·R_gl·C, C = diag(1,−1,−1)) | `frontend/lib/ai/head-pose.ts` | IMPLEMENTED |
| A13 | Sunglasses / eye-occlusion detection | Know when the eyes cannot be seen | **None.** Only geometric validity is checked (finite values, eye width > 0, EAR in [0, 1.5]) | — | NOT IMPLEMENTED |
| A14 | Infrared / night operation | Work in darkness | **None.** RGB cameras only; dark frames become `POOR_LIGHTING` / `SEVERELY_DEGRADED` | — | NOT IMPLEMENTED |

### B. Eye-based detection

| # | Feature | Purpose | How it is implemented | Key files / functions | Status |
|---|---|---|---|---|---|
| B1 | Eye Aspect Ratio (EAR) per eye | Measure how open each eye is | Soukupová & Čech formula on MediaPipe indices (33,160,158,133,153,144) and (362,385,387,263,373,380), with aspect-ratio correction | `backend/app/features/ear.py` (`calculate_single_eye_ear_with_validity`), `frontend/lib/ai/ear.ts` | IMPLEMENTED |
| B2 | Yaw-weighted EAR | Trust the eye facing the camera more | Smoothstep weight from 20 % to 80 % over yaw −30°…+30° | `calculate_yaw_weighted_ear` | IMPLEMENTED |
| B3 | Pitch-compensated EAR | Correct an open eye that looks smaller when you look down | Boost of up to 18 % when relative pitch < −4°, applied **only** when EAR > closure threshold; never used for the closure decision | `calculate_pitch_compensated_ear` | IMPLEMENTED (telemetry / baseline only) |
| B4 | Binocular closure decision | Decide "eyes closed" | Both eyes below c, or (asymmetric case) weighted EAR < c and both eyes below r; a wink does not count | `is_binocular_closed` | IMPLEMENTED |
| B5 | Personalised closure / reopen thresholds | Adapt to each face | c = clip(min(0.76·m, m − 2.3·MAD), 0.12, 0.22); r = min(0.30, max(c+0.025, min(0.82·m, m−0.015))); per zone | `backend/app/features/profile_validation.py` (`compute_zone_thresholds`) | IMPLEMENTED |
| B6 | Blink state machine | Detect individual blinks | States OPEN → CLOSING → CLOSED → REOPENING (→ PROLONGED_CLOSURE, UNCERTAIN_GAP); sub-frame interpolation of the threshold-crossing times | `backend/app/features/blink_detector.py` (`BlinkKinematicsDetector`), `frontend/lib/ai/blink-detector.ts` | IMPLEMENTED |
| B7 | Blink duration classes | Separate normal blinks from long ones | NORMAL 40–500 ms, PROLONGED 500–800 ms, MICROSLEEP candidate ≥ 800 ms, min amplitude 0.04 | `BlinkClassification` | IMPLEMENTED |
| B8 | Closing / reopening velocity and RCR | Eyelid speed | v_close = amplitude / closing time; v_reopen = amplitude / reopening time; **RCR = v_reopen / v_close** (Reopening-to-Closing velocity Ratio, *not* "Rapid Closure Ratio") | `blink_detector.py` (blink completion) | IMPLEMENTED (measured and logged; **not used** by any alert rule) |
| B9 | Threshold latching during a blink | Avoid changing thresholds mid-blink | Thresholds are frozen while the blink detector is not OPEN; profile switches wait for a safe moment | `feature_extractor.py` (`_latched_thresholds`, `_apply_pending_switch`) | IMPLEMENTED |
| B10 | PERCLOS (P80) | % of time the eyes are ≥ 80 % closed | 60 s sliding window, exact time integration, reliable only at ≥ 50 % coverage; Py uses a personal P80 EAR line | `backend/app/features/perclos.py` (`PerclosCalculator`), `feature_extractor._perclos_p80_threshold` | IMPLEMENTED (Py); PARTIAL (Br uses the closure threshold, not the P80 line) |
| B11 | Blink frequency (blinks/min) | Blink rate | Counted over 60 s and 30 s windows, shown in telemetry | `temporal_analyzer.py` (`blink_count_60s`) | IMPLEMENTED as telemetry; **not used** in decisions |
| B12 | Mean blink duration rule | Slow blinks = fatigue | Mean duration of non-microsleep blinks ≥ 500 ms (STANDARD) with ≥ 3 blinks → WARNING | `decision_engine.py` | IMPLEMENTED |
| B13 | Sustained closure / microsleep | Eyes closed too long | Continuous closure ≥ 500 ms → ATTENTION; ≥ 1500 ms → CRITICAL (STANDARD) | `temporal_analyzer.py`, `decision_engine.py` | IMPLEMENTED |
| B14 | Closure bridging across gaps (Py) | A dropped frame must not reset a microsleep timer | A closure seen on both sides of a gap ≤ 2 s counts as one closure; unverified time is not credited until confirmed | `TemporalAnalyzer._hold_closure` | IMPLEMENTED (Py only) |
| B15 | Hysteresis-band hold cap (Py) | Narrowed-but-open eyes must not count as closed | Time spent between c and r counts as closure for at most 300 ms | `TemporalAnalyzer.max_hysteresis_hold_ms` | IMPLEMENTED (Py only) |
| B16 | AVR (Average Velocity of Reopening) | — | Not present. (The per-blink reopening velocity exists, B8, but there is no AVR statistic) | — | NOT IMPLEMENTED |
| B17 | CV of inter-blink interval (CV_IBI) | Blink-rhythm irregularity | Only in `backend/app/ai/legacy/blink_kinematics.py` and the legacy risk engine; a schema field `blink_cv_ibi` exists but is never filled | legacy only | EXPERIMENTAL / unused |
| B18 | Neural eye-state classifier | Second opinion on open/closed | MobileNetV3-Small ONNX on 64×64 eye crops, asynchronous shadow worker | `backend/app/ai/eye_shadow_observer.py`, `backend/weights/mobilenetv3_eye.onnx` | EXPERIMENTAL (off by default, never affects alerts) |

### C. Mouth and yawning

| # | Feature | Purpose | How it is implemented | Key files | Status |
|---|---|---|---|---|---|
| C1 | Mouth Aspect Ratio (MAR) | Measure mouth opening | Mean of 3 inner-lip vertical distances (13–14, 81–178, 311–402) ÷ outer-corner width (61–291) | `backend/app/features/mar.py` (`calculate_mar_with_validity`), `frontend/lib/ai/mar.ts` | IMPLEMENTED |
| C2 | Yawn candidate detector | Separate yawns from talking | Schmitt trigger (start at ≥ 0.55, hold at ≥ 0.45); counted only if the *observed* opening lasts 1.5–8 s; 200 ms drop-out grace; gaps > 400 ms abort | `YawnDetector` | IMPLEMENTED |
| C3 | Resting-mouth baseline | Personal mouth reference | EMA (α = 0.02) of MAR ≤ 0.28 while not looking away; gives `opening_ratio` | `YawnDetector` | IMPLEMENTED (telemetry only; not used in decisions) |
| C4 | Yawn frequency in decisions | Repeated yawning | 1 yawn in 30 s (or an active candidate ≥ 1.5 s) → ATTENTION; ≥ 2 yawns in 60 s **plus** another fatigue sign → WARNING | `decision_engine.py` | IMPLEMENTED |

### D. Head pose and driver behaviour

| # | Feature | How it is implemented | Status |
|---|---|---|---|
| D1 | Pitch / yaw / roll (absolute and relative to the calibrated neutral) | R_rel = R_neutralᵀ · R; Y-X-Z Euler extraction | IMPLEMENTED (roll is computed but not used in any rule) |
| D2 | Cockpit zones | CENTER, LEFT_MIRROR (rel. yaw ≥ +14°), RIGHT_MIRROR (≤ −14°), DASHBOARD (rel. pitch ≤ personal boundary, default −6°, clamped −14…−6°, with \|yaw\| < 16°), OUT_OF_BOUNDS (yaw > 50° or < −70°, \|pitch\| > 38°), UNKNOWN; 1.5° hysteresis (2.5° for dashboard) | IMPLEMENTED |
| D3 | Off-road dwell / distraction | Continuous time outside CENTER; WARNING at 3.5 s (STANDARD), 5 s inside a mirror zone (Py) | IMPLEMENTED (Py); Br uses the older "suppress if it is a mirror check ≤ 3 s" logic |
| D4 | Mirror / dashboard check context | Mirror glance ≤ 3 s, dashboard glance ≤ 2 s are labelled as normal context | IMPLEMENTED |
| D5 | Nodding microsleep | Closure ≥ 800 ms with rel. pitch ≤ −15°, or closure ≥ 500 ms with a pitch drop ≥ 16° in 2.5 s ending ≤ −12° → CRITICAL | IMPLEMENTED |
| D6 | Downward-slump dwell | DASHBOARD zone, rel. pitch ≤ −12°, for > 2 s while the eyes cannot be measured → ATTENTION | IMPLEMENTED |
| D7 | Face-loss escalation (Py) | Face lost after a head drop → WARNING; lost ≥ 3 s → ATTENTION; ≥ 10 s → WARNING; lost while eyes closed → closure keeps counting | IMPLEMENTED (Py only) |

### E. Personalised calibration (PDBP)

| # | Feature | How it is implemented | Status |
|---|---|---|---|
| E1 | Guided 4-zone calibration | CENTER → LEFT_MIRROR → RIGHT_MIRROR → DASHBOARD; requires steady, in-zone, good-quality collection time of 20 / 5 / 5 / 5 s (Py) | IMPLEMENTED |
| E2 | Robust baseline statistics | Open-eye frame filter (0.80–1.25 × provisional median, Py; 10 % two-sided trimming, Br), then median + 1.4826·MAD with a 0.015 floor | IMPLEMENTED |
| E3 | Frame acceptance checks | Face present and frame viable; geometric reliability score; rapid head motion > 80°/s rejected; ≥ 60 % valid frames and ≥ 10 samples | IMPLEMENTED |
| E4 | Neutral head pose | Median pitch/yaw plus SO(3) rotation averaging with outlier rejection | `backend/app/ai/so3_calibration.py` — IMPLEMENTED |
| E5 | Feasibility gate | Span ≥ 0.040, r − c ≥ 0.025, m − r ≥ 0.015; an infeasible profile is rejected | IMPLEMENTED |
| E6 | Back-filled zones | If a zone is skipped, its baseline is **synthesised** from CENTER (EAR × 0.92 for mirrors, × 0.88 for dashboard; yaw ± 20°, pitch −10°) with `sample_count = 0` | IMPLEMENTED — a weakness (G6) |
| E7 | Calibration blink measurement and optional 120 s blink-cadence phase | Blink duration, RCR, amplitude, rate baselines | IMPLEMENTED (Py) |
| E8 | Operational calibration gate | Without a feasible profile: `CALIBRATION_REQUIRED`; during calibration: `CALIBRATING`; the eye-based rules are disabled and NORMAL is never emitted | IMPLEMENTED |
| E9 | Profile storage | Py: JSON `ProfileStore` with history archive and atomic commit/rollback, plus local SQLite; Br: IndexedDB `driveguard_browser_ai_v2` + Neon PostgreSQL `DriverProfile` with `@@unique([userId, engineType])` | IMPLEMENTED |
| E10 | Sensitivity presets | RELAXED / STANDARD / HIGH change only the decision thresholds | IMPLEMENTED |

### F. Machine-learning models

| Model | File | Role | Status |
|---|---|---|---|
| MediaPipe Face Landmarker (BlazeFace detector + face-mesh model) | `backend/weights/face_landmarker.task`, `frontend/public/models/face_landmarker.task` | Face detection, 478 landmarks, transformation matrix (Br only) | IMPLEMENTED — the only active model |
| MobileNetV3-Small eye classifier (trained on MRL Eye) | `backend/weights/mobilenetv3_eye.onnx`, training in `backend/research/train_mobilenetv3_mrl.py` | Passive shadow observer | EXPERIMENTAL |
| Confidence-gated cascade (geometric → CNN) | `backend/app/ai/legacy/cascade_classifier.py` | Former design | EXPERIMENTAL / legacy, not imported by production |
| Weighted risk engine | `backend/app/ai/legacy/risk_engine.py` | Former design (included CV_IBI) | legacy, unused |
| Gaze models (ResNet18, MobileOne-S0) | `data/benchmark_models/*.onnx` | Benchmarks only | unused |
| MediaPipe blendshapes | — | Disabled (`output_face_blendshapes=False`) | not used |

### G. Reliability and gating

| Feature | How it is implemented | Status |
|---|---|---|
| Signal confidence score | Starts at 1.0, multiplied by 0.5 (marginal landmarks), 0.6 (invalid eyes), 0.7 (invalid pose), 0.3 (unviable optics), 0.75 (poor light), 0.70 (blur); reliable if ≥ 0.50 | IMPLEMENTED (`intelligence/confidence.py`) |
| Per-channel availability | Separate flags: head pose, eyes, yawn | IMPLEMENTED |
| Sensor-degraded grace | Unreliable for ≥ 1 s → `INSUFFICIENT_DATA` / `DEGRADED` | IMPLEMENTED |
| Missing-data handling in PERCLOS | Unmeasured time is "unobserved", never counted as open or closed | IMPLEMENTED |
| No de-escalation while blind | An alert raised by the eye rules cannot be cleared while the eyes cannot be measured | IMPLEMENTED |

### H. Decision engine

| Feature | Status |
|---|---|
| 5-level drowsiness states: NORMAL, ATTENTION, DROWSINESS_WARNING, CRITICAL_WARNING, INSUFFICIENT_DATA | IMPLEMENTED |
| Operational states: CALIBRATION_REQUIRED, CALIBRATING, DEGRADED, MONITORING_ACTIVE | IMPLEMENTED |
| Immediate escalation, timed de-escalation (CRITICAL 2.0 s, WARNING 1.5 s, ATTENTION 1.0 s) | IMPLEMENTED |
| Alert-resolution cooldown (eyes must be verified open and the frames reliable) | IMPLEMENTED |
| Explainable reason codes | IMPLEMENTED (`intelligence/reason_codes.py`) |
| Weighted fusion / probabilistic risk score | **Not implemented** in production; Br sends a hard-coded `riskScore` of 0.95 / 0.65 to the database |

### I. Alerts

| Feature | Status |
|---|---|
| User-facing alert states NORMAL / ATTENTION / WARNING / CRITICAL with priority preservation | IMPLEMENTED (`alerts/alert_state_manager.py`, `frontend/lib/ai/alert-state-manager.ts`) |
| Py audio: pre-rendered WAV tones (NumPy sine synthesis) + voice clips generated **offline once** with Windows SAPI, played via `sounddevice` | IMPLEMENTED (needs the optional `sounddevice` package and a speaker) |
| Continuous CRITICAL siren while the hazard is live; CRITICAL bypasses mute | IMPLEMENTED (Py) |
| Anti-repeat cooldowns: attention 12 s, warning 15 s, critical reminder 10 s (30 s while the siren plays), recovery voice 30 s | IMPLEMENTED (Py) |
| Br audio: Web Audio oscillator tones only (no voice) | IMPLEMENTED |
| Visual indicators (dashboard UI, desktop HUD) | IMPLEMENTED |
| Live text-to-speech at runtime | NOT IMPLEMENTED (voice files are pre-rendered) |
| Manual alert reset (`AlertStateManager.force_recovery`) | IMPLEMENTED in software; no physical button |
| Buzzer, OLED, RGB LED, haptics, acknowledgement button, ESP32 link | PLANNED (simulation only) |

### J–L. Hardware, software, privacy

| Feature | Status |
|---|---|
| ESP32 + USB serial protocol (8-byte packet, 115200 baud, 500 ms watchdog) | PLANNED (`docs/05_embedded_hardware_subsystem.md`) |
| Simulated Hardware Console | IMPLEMENTED as a simulation (`frontend/app/dashboard/hardware/page.tsx`) |
| FastAPI local API (loopback-guarded, `LOCAL_CAMERA_API_ENABLED`) + WebSocket telemetry + MJPEG preview | IMPLEMENTED |
| Next.js dashboard, Better Auth, Neon/Prisma, offline event queue with retry | IMPLEMENTED |
| Session recording (Py launchers, opt-in via `--record` or the `r` key): MP4 video + CSV/JSONL telemetry stored on the **local disk** | IMPLEMENTED |
| Browser `.jsonl` telemetry export (kept in RAM until downloaded) | IMPLEMENTED |
| Cross-language golden parity harness | IMPLEMENTED, but currently **out of date** (fixtures not regenerated after `431d72e`) — UNVERIFIED |

---

# DELIVERABLE 2 — Technical explanations

Each subsection follows the structure you asked for: **purpose → concept → DriveGuard implementation → formulas → thresholds → contribution → limitations → research check** (the detailed research comparison is in Deliverable 3).

## A. Camera and face detection

### A.1 Camera configuration (what is actually implemented)

- **Python engine:** OpenCV capture with a requested resolution of **1280×720 at 30 FPS** and a buffer of one frame, so the system always processes the newest frame and never builds up lag. Phone cameras are read over the network (`phone_camera.py`).
- **Browser engine:** `getUserMedia` asks for about 640×480. The preview runs at full camera rate, but AI inference runs at **12 FPS by default** (`targetInferenceFps: 12`, allowed range 5–30).
- **Mirroring:** the Python service assumes a mirrored (selfie-style) image by default (`is_mirrored=True`). The browser assumes raw, unmirrored pixels. Both pass the flag into the EAR yaw weighting and the head-pose sign conventions.

**Recommended placement vs. implemented checks.** `docs/PHONE_CAMERA_SETUP_GUIDE.md` *recommends* a windscreen or A-pillar mount at about eye level, **60–90 cm** from the face. The code does **not** measure distance in centimetres. What it actually checks (`positioning_guide.py`) is:

- **Distance proxy:** face height (forehead landmark 10 to chin 152) must be **18–50 % of the frame height**. Below that → "TOO_FAR"; above → "TOO_CLOSE".
- **Centring:** face centre between 18 % and 82 % of the width and between about 16 % and 82 % of the height.
- **Angle:** in `webcam` mode, the neutral yaw must be within ±8° (pitch −15° to +20°). In `angled` mode, ±32° yaw (pitch −18° to +22°).

**Does camera position affect EAR and MAR?** Yes. EAR and MAR are ratios measured in the 2D image, so they shrink when the face is viewed from an angle (foreshortening). DriveGuard reduces this in three ways: (1) yaw-weighted EAR, (2) separate calibrated baselines for each head zone, and (3) all thresholds are relative to the driver's own calibrated open-eye EAR. The camera's own mounting angle is absorbed into the calibrated "neutral" pose. A large vertical camera angle (for example a laptop far below the face) still makes the eyes look more closed, and that is only partly corrected.

### A.2 Face detection and landmarks (MediaPipe Face Landmarker)

- **Concept:** MediaPipe Face Landmarker is a Google model package with two stages. A fast face *detector* finds the face. A face-mesh *regression network* then predicts **478 3D landmarks**: 468 face-mesh points plus 10 iris points. In video mode it re-uses the previous frame's face region for tracking, so the detector does not need to run on every frame (Kartynnik et al., 2019; MediaPipe guide).
- **DriveGuard:** both engines use `running_mode=VIDEO`, `num_faces=1`, and 0.5 for minimum detection, presence and tracking confidence. The Python engine keeps timestamps strictly increasing, which VIDEO mode requires. The browser loads the model from `/models/face_landmarker.task` and tries the GPU delegate first, falling back to CPU.
- **"3D" landmarks:** each landmark has x and y (normalised image coordinates) and a relative depth z. DriveGuard uses **only x and y** for EAR and MAR. Depth is used indirectly for head pose: Python fits a 3D face model, and the browser uses MediaPipe's transformation matrix.
- **Landmark confidence (Python):** MediaPipe's Python bindings do not reliably give a per-face score, so DriveGuard estimates one. It uses (a) the fraction of 16 anchor landmarks that lie inside the frame (1.0 inside a 2 % margin, 0.75 near the edge), (b) sanity checks on eye span and face height, and (c) any native presence scores. If the result is below 0.5, the face status is `OCCLUDED_OR_MARGINAL`. **This is a framing-quality heuristic, not a true probability that the landmarks are correct.**
- **Face leaving the view:** for up to 0.4 s the landmarker reports `FACE_LOST_GRACE`, then `INSUFFICIENT_DATA`. The decision engine waits 1 s before acting (Section H).

**Limitations:** the model is trained mainly on visible-light images. Accuracy drops with strong side lighting, motion blur, faces turned beyond about 60°, and hands over the face. With sunglasses MediaPipe **still outputs eye landmarks**: it guesses them from the face shape, so EAR becomes meaningless, and DriveGuard has no check for this (Gap G3).

### A.3 Head pose (pitch, yaw, roll)

**Python engine — Perspective-n-Point (PnP).** PnP finds the rotation R and translation t that best line up a known 3D model with its 2D image (OpenCV `solvePnP` documentation).

- 3D model: a canonical face in millimetres. Points used: nose tip (1), outer eye corners (33, 263), nose bridge/sellion (6) and glabella (10). These are **rigid skull points**. The chin and mouth corners are excluded so that talking or yawning does not move the pitch estimate.
- Camera model: focal length f = image width, principal point at the image centre, no lens distortion (a standard approximation when the camera is not calibrated).
- Solver: `SOLVEPNP_SQPNP` (a globally optimal PnP method). An optional iterative refinement adds the mandible points only when the jaw is still. The solution is checked for positive depth and small reprojection error. At extreme yaw, a 2D geometric fallback estimates yaw from where the nose sits relative to the eyes.
- **Relative pose:** R_rel = R_neutralᵀ · R, where R_neutral comes from calibration. Euler angles use the intrinsic Y-X-Z (yaw-pitch-roll) order.

**Browser engine:** uses MediaPipe's `facialTransformationMatrixes` (a 4×4 column-major OpenGL matrix). The 3×3 rotation is converted to OpenCV axes:

$$R_{cv} = C\,R_{gl}\,C,\qquad C=\mathrm{diag}(1,-1,-1)$$

**Sign convention (both engines):** +yaw = driver turns to their LEFT, −yaw = RIGHT, −pitch = head down.

**Contribution:** head pose (1) selects the cockpit zone and so the correct personal EAR threshold, (2) detects nodding and slumping, (3) measures off-road distraction time, and (4) feeds the EAR yaw weighting.
**Limitations:** the approximate focal length biases absolute angles. Using angles relative to the calibrated neutral reduces this but does not remove it. Python and browser use different methods, so their angles will not match exactly. Roll is computed but never used.

### A.4 Frame quality and lighting

- **Luminance:** mean grey value L of the frame (0–255). Python: L < 35 = underexposed, L > 225 = overexposed, L < 15 = pitch black (not usable).
- **Blur (variance of the Laplacian):** the Laplacian ∇²I highlights edges. A sharp image has strong edges, so a high variance.

$$\text{sharpness} = \mathrm{Var}\big(\nabla^2 I\big)$$

  Python flags BLURRY below 80, or below an *adaptive* threshold: min(80, 0.5 × the 75th percentile of recent well-lit sharpness values), never below 30. The adaptive part exists because compressed phone streams are always "soft". At or below 20 the frame is unusable.
- **Overall status:** EXCELLENT / ACCEPTABLE / POOR_LIGHTING / BLURRY / SEVERELY_DEGRADED, plus `is_viable_for_inference`. Blur combined with bad lighting is not viable.
- **Browser:** the same idea on a 160×90 thumbnail with different thresholds (dark < 38, glare > 215, blur < 75).

**Limitation:** the whole-frame mean brightness does not show a dark face against a bright window (back-lighting), and the Laplacian also reacts to image noise. Glasses glare is not detected.

## B. Eye-based drowsiness detection

### B.1 Eye Aspect Ratio (EAR)

- **Meaning:** EAR is the eye's height divided by its width. It is about 0.25–0.35 for an open eye and drops towards 0 when the eye closes. Because it is a ratio, it does not change much with face size or distance (Soukupová & Čech, 2016).
- **Formula** (p1…p6 are six eyelid landmarks: p1 and p4 are the eye corners, p2/p3 the upper lid, p6/p5 the lower lid):

$$\mathrm{EAR}=\frac{\lVert p_2-p_6\rVert+\lVert p_3-p_5\rVert}{2\,\lVert p_1-p_4\rVert}$$

- **Landmarks used:** image-left eye (33, 160, 158, 133, 153, 144) and image-right eye (362, 385, 387, 263, 373, 380). This is the commonly used MediaPipe mapping of the six-point EAR model.
- **Aspect-ratio correction:** MediaPipe x and y are normalised to [0, 1] separately, so horizontal differences are multiplied by width/height before taking distances. Without this, EAR would be wrong on a 16:9 image.
- **Yaw weighting:** when the head turns, the far eye looks narrower. DriveGuard mixes the two eyes with a smooth weight:

$$u=\frac{\mathrm{clamp}(\psi,-30^\circ,30^\circ)+30}{60},\quad S(u)=3u^2-2u^3,\quad w_L=0.2+0.6\,S(u),\quad \mathrm{EAR}_w=w_L\,\mathrm{EAR}_L+(1-w_L)\,\mathrm{EAR}_R$$

  ψ is the yaw (sign flipped for mirrored images). If only one eye is valid, that eye gets 100 % weight.
- **Closure decision:** "closed" means both eyes below the closure threshold c. There is also an asymmetric case: the weighted EAR is below c **and** both eyes are below the reopen threshold r. A wink (one eye clearly open) never counts.
- **Fixed vs. personalised thresholds:** the literature often uses a fixed EAR of about 0.2. DriveGuard does **not** use any fixed threshold for alerts. Without a feasible calibrated profile, the eye rules are switched off completely (Section E). With a profile, c and r come from the driver's own data (B.5).
- **Contribution:** EAR is the base signal for blink detection, closure duration, PERCLOS and microsleep.
- **Limitations:** landmark jitter of about 1 pixel changes EAR noticeably when the face is small. EAR is lower when looking down or at a steep camera angle. Narrow eyes, squinting and smiling reduce it. Sunglasses make it meaningless.

### B.2 Personalised thresholds (PDBP formulas)

For each zone, with open-eye median m and scaled MAD s (Section E):

$$c=\mathrm{clip}\big(\min(0.76\,m,\; m-2.3\,s),\,0.12,\,0.22\big)$$
$$r=\min\big(0.30,\;\max(c+0.025,\;\min(0.82\,m,\; m-0.015))\big)$$

- c (closure threshold): EAR below it starts a closure. It is placed both 24 % below the open median **and** 2.3 robust standard deviations below it, whichever is lower, so normal noise rarely crosses it.
- r (reopening threshold): EAR must rise above r to end a closure. The gap between c and r is **hysteresis**, which stops flicker around one line.
- **Feasibility:** m − c ≥ 0.040, r − c ≥ 0.025 and m − r ≥ 0.015. Otherwise the profile is rejected, because closed and open eyes could not be told apart reliably.

### B.3 Blink detection and kinematics

- **State machine:** OPEN → CLOSING (EAR falling towards c) → CLOSED (below c) → REOPENING (rising, still below r) → OPEN (above r). A closure longer than 800 ms becomes PROLONGED_CLOSURE. A camera gap longer than 250 ms or face loss leads to UNCERTAIN_GAP, and no blink is invented.
- **Sub-frame interpolation:** the exact time EAR crossed a threshold is estimated by linear interpolation between two frames, which reduces the timing error caused by the frame rate.
- **Measurements for each completed blink:**
  - duration D = t_end − t_start
  - amplitude A = EAR_open,before − EAR_min
  - closing velocity v_c = A / (t_min − t_start), reopening velocity v_o = A / (t_end − t_min) (EAR units per second)
  - **RCR = v_o / v_c** (reopening-to-closing velocity ratio). Velocities are marked unreliable if either phase lasts ≤ 5 ms.
- **Classes:** UNCERTAIN (< 40 ms or amplitude < 0.04, discarded as noise), NORMAL (≤ 500 ms), PROLONGED (500–800 ms), MICROSLEEP candidate (≥ 800 ms).
- **How fatigue blinks differ:** in drowsiness, blinks get longer, mainly because the eyelid reopens more slowly, and long blinks become more frequent (Caffier et al., 2003; Schleicher et al., 2008).
- **What DriveGuard actually uses in decisions:** the *prolonged-blink* rule and the *mean blink duration* rule (Section H). Velocity and RCR are **computed and logged but not used** by any rule. Blink frequency is also not used.
- **Limitation:** at 12 FPS (browser), frames are 83 ms apart, so a 150 ms blink gives only 1–2 samples. Durations are then coarse and velocities unreliable. At 30 FPS (Python) the samples are 33 ms apart, which is better but still coarse for velocity (G7).

**About the requested extra metrics:**
- **RCR:** implemented, but it means *Reopening-to-Closing velocity Ratio*, not "Rapid Closure Ratio". Not used in decisions.
- **AVR:** not implemented.
- **CV_IBI:** coefficient of variation of inter-blink intervals, CV = σ_IBI / μ_IBI. It exists only in legacy code and is never computed in production.
- **Eye-state confidence:** there is no per-eye probability. The eye channel is simply "available" or "unavailable" (Section G).
- **Neural eye state:** experimental only (Section F).

### B.4 PERCLOS

- **Meaning:** PERCLOS is the percentage of time, within a window, that the eyes are closed. The common standard is **P80**: time with the eyelid covering at least 80 % of the pupil (Wierwille et al., 1994; Dinges et al., 1998).
- **Formula (time-weighted):**

$$\mathrm{PERCLOS}=\frac{\sum_i \Delta t_i\,[\text{closed}_i]}{\sum_i \Delta t_i}\times100\%,\qquad\text{over the last }60\text{ s}$$

  Only intervals where both end frames are valid and Δt ≤ 0.25 s are counted. Coverage = observed time ÷ 60 s. PERCLOS is used only when **coverage ≥ 50 %**.
- **P80 line (Python):** EAR does not directly measure pupil coverage, so DriveGuard estimates an "80 % closed" EAR level:

$$\mathrm{EAR}_{P80}=o\,(1-0.8f),\qquad f=\frac{o-\mathrm{EAR}_{closed}}{o}$$

  o is the open-eye median for the current zone. f is the fraction of EAR lost at full closure, estimated from the driver's measured blink amplitude (at least 3 blinks), clamped to 0.55–0.90, with a default of 0.75. The P80 line is never above c, so PERCLOS is a stricter test than blink closure.
- **Browser:** still counts any closure below c (the older behaviour), so browser PERCLOS will read higher than Python PERCLOS for the same driver.
- **Thresholds (STANDARD):** ≥ 8 % → ATTENTION, ≥ 15 % → WARNING, ≥ 30 % → CRITICAL. (HIGH: 6/12/25; RELAXED: 10/20/35.)
- **Limitations:** a 60 s window reacts slowly. The research uses 1–3 minute windows, and some studies found PERCLOS weaker than EEG/EOG (Sommer & Golz, 2010). The P80 mapping from EAR is an approximation and has not been validated against pupil-coverage ground truth.

### B.5 Sustained closure and microsleep

- The temporal analyser measures continuous closure time. Python bridges gaps of up to 2 s when the eye is confirmed closed on both sides, and caps time spent in the c–r hysteresis band at 300 ms.
- STANDARD thresholds: closure ≥ **500 ms → ATTENTION** ("extended closure"), closure ≥ **1500 ms → CRITICAL** ("sustained eye closure").
- This lines up with how Euro NCAP describes microsleeps (brief sleep episodes of up to a few seconds) in its driver-monitoring tests.

## C. Mouth and yawning

### C.1 MAR

$$\mathrm{MAR}=\frac{\tfrac13\big(\lVert p_{13}-p_{14}\rVert+\lVert p_{81}-p_{178}\rVert+\lVert p_{311}-p_{402}\rVert\big)}{\lVert p_{61}-p_{291}\rVert}$$

The numerator is the average inner-lip gap at three points (centre, left, right). The denominator is the mouth width between the outer corners. A closed mouth is about 0.0–0.2, and a wide yawn is well above 0.5.

### C.2 Yawn classification (opening alone is not a yawn)

A **candidate yawn** is counted only when all of these hold:
1. MAR rises to **≥ 0.55** (start).
2. It stays **≥ 0.45** (hold; Schmitt-trigger hysteresis).
3. The **measured** open time is **1.5–8 s**. Time during tracking drop-outs is not counted. Drop-outs < 200 ms are tolerated; gaps > 400 ms cancel the candidate.

Talking produces many short openings (well under 1.5 s), so it is rejected by the duration rule. Singing a long note, laughing, or a shout that lasts over 1.5 s can still be counted as a yawn. A hand covering the mouth hides the yawn. There is no check of the mouth shape (blendshapes are off).

**Use in decisions:** one yawn in 30 s → ATTENTION; **≥ 2 yawns in 60 s together with** PERCLOS ≥ 8 % or at least one prolonged blink → WARNING. Yawning alone never causes WARNING or CRITICAL. This is reasonable, because yawning is a weaker and later sign than eye signs.

## D. Head pose and driver behaviour

- **Zones** (relative to the calibrated neutral): see Deliverable 1, D2. The DASHBOARD boundary is personal: half of the calibrated dashboard pitch, clamped between −14° and −6°, used only if the calibrated dashboard glance was deeper than −8°.
- **Normal behaviour vs. drowsiness:**
  - A mirror glance ≤ 3 s or a dashboard glance ≤ 2 s is labelled as *context*, not a hazard.
  - Looking away continuously for ≥ 3.5 s (STANDARD) → WARNING `PERSISTENT_DISTRACTION`. In Python, a mirror zone gets the longer limit (5 s STANDARD).
  - **Eye-closure rules are never suppressed by a zone.** The zone only selects which personal EAR threshold applies. This is safe: closing your eyes while "checking a mirror" still counts.
  - **Nodding:** see D5. Both rules require the eyes to be closed as well, so nodding while awake (for example agreeing in conversation) does not fire.
  - **Slump:** head down (≤ −12°) for > 2 s while the eyes cannot be measured → ATTENTION. In Python, a head drop followed by face loss → WARNING.
- **Limitation:** head orientation is used as a stand-in for gaze (the iris landmarks are not used for gaze). Moving only the eyes to a mirror is not detected as a mirror check.

## E. Personalised calibration (PDBP)

**Why it is needed:** resting eye openness differs a lot between people because of eyelid anatomy, ethnicity, age and camera angle. A fixed EAR threshold of 0.2 would give constant false alarms for people with naturally narrow eyes and would miss closures for people with wide eyes (Dewi et al., 2022 discuss EAR threshold sensitivity; Schleicher et al., 2008 report large individual differences in blink parameters).

**Procedure (`GuidedCalibrationSession`):**
1. **CENTER** (sit normally, look ahead, blink normally): at least 20 s of steady, in-zone, good-quality frames (Python). The neutral head pose is learned here using medians plus SO(3) rotation averaging with outlier rejection.
2. **LEFT_MIRROR, RIGHT_MIRROR, DASHBOARD:** at least 5 s each. The head must actually be in the zone (for example mirror yaw ≥ 14°).
3. Frames are rejected if the face is missing, the frame is unusable, reliability is low, the eye geometry is invalid, or the head moves faster than 80°/s.
4. Open-eye samples: frames outside 0.80–1.25 × the provisional median are dropped (they are blinks or noise). Then:

$$m=\mathrm{median}(x),\qquad s=\max\big(1.4826\cdot\mathrm{median}(|x-m|),\;0.015\big)$$

   1.4826 makes the MAD equal to the standard deviation for normally distributed data, while staying robust to outliers (Leys et al., 2013).
5. Each zone gets its own (c, r). The profile is checked for feasibility and saved atomically. On failure, the old profile is restored.
6. Optional: a 120 s **blink-cadence** phase records blink duration, RCR, amplitude and rate baselines.

**Storage and loading:** Python stores JSON through `ProfileStore` (with a version history) plus local SQLite. The browser stores profiles in IndexedDB and syncs them to Neon. BROWSER and PYTHON profiles are kept separate (`engineType`). When monitoring starts, the saved profile is loaded automatically for that driver (and camera mount, if separate profiles are enabled).

**At run time:** the current zone selects its (c, r) pair. Thresholds are frozen during a blink. Calibration blinks are cleared from history when monitoring starts.

**Effect on false alarms:** (1) per-person thresholds, (2) per-zone thresholds, so a lower EAR during a mirror glance is not read as closure, (3) a personal dashboard boundary, (4) a personal P80 line. **No study in this repository has measured how much this reduces false alarms**; that claim needs an experiment (G2).

**Weakness:** skipped zones are filled with synthetic values (E6). A profile can therefore look "4-zone" while containing only one measured zone.

## F. Machine-learning models

- **Active:** MediaPipe Face Landmarker only (A.2).
- **MobileNetV3 shadow observer (EXPERIMENTAL):**
  - Enabled only with `scripts/run_camera_test.py --cnn-shadow` (or the config flag). It runs on a background thread at up to 15 Hz with a queue of one frame (newest wins).
  - Pre-processing: eye crop from the landmarks → 64×64 → grey copied into 3 channels → scaled to [0, 1] → ImageNet mean/std → NCHW tensor. Class 0 = OPEN, 1 = CLOSED.
  - Output is shown in telemetry (`shadow_left_cnn`, `shadow_binoc_agreement`), and `shadow_is_authoritative` is always False.
  - Training code: `backend/research/train_mobilenetv3_mrl.py` (MRL Eye dataset, subject-disjoint split). **Its accuracy figures were not reproduced in this audit.**
- **Geometric vs. neural:** DriveGuard chose geometric features (EAR) as the authority because they are explainable, need no training data, run in real time on a laptop CPU, and can be personalised with a few seconds of calibration. A CNN can help when landmarks are unreliable (for example glasses or poor light). That is the motivation for the shadow mode, but the combination has not been validated.

## G. Image quality and reliability gating

**Confidence score** (from 1.0, multiplied down):

| Condition | Factor |
|---|---|
| Landmarks marginal / occluded | × 0.5 |
| Eye landmarks invalid | × 0.6 |
| Head-pose solve failed | × 0.7 |
| Frame not viable | × 0.3 |
| Poor lighting | × 0.75 |
| Blur | × 0.70 |

Reliable if ≥ 0.50. Tiers: HIGH ≥ 0.80, ACCEPTABLE ≥ 0.50, DEGRADED ≥ 0.25, otherwise UNAVAILABLE. Separate availability flags exist for head pose, eyes and yawning.

**What happens when the driver cannot be observed:**
- Face lost < 1 s, or sensor unreliable < 1 s: the current state is **held**. Nothing escalates or recovers.
- Longer: `INSUFFICIENT_DATA` / `DEGRADED`. In Python, face loss can **escalate** (Section D).
- Eyes unmeasurable: PERCLOS records the time as unobserved; an eye-triggered alert cannot be cleared; a closure in progress is frozen, not reset (Python).
- **Not covered:** cases where the landmarks look geometrically valid but are wrong (sunglasses, a hand over the eyes, strong glare on glasses). These pass every check (G3).

## H. Drowsiness decision engine

**Architecture:** `DrowsinessEngine` = `SignalConfidenceEvaluator` → `TemporalAnalyzer` → `DecisionEngine`, followed by `AlertStateManager`. It is a **rule-based, priority-ordered state machine**. There are no weights and no probabilistic fusion.

**Gate first:** while calibrating → `INSUFFICIENT_DATA` with operational state **CALIBRATING**. With no feasible profile → **CALIBRATION_REQUIRED**. Neither ever emits NORMAL. (Note: CALIBRATING is an *operational* state, not one of the drowsiness levels.)

**Rule table (STANDARD preset):**

| Level | Triggers (any one is enough) |
|---|---|
| **CRITICAL_WARNING** (sev 3) | Continuous closure ≥ 1500 ms · Nodding microsleep · PERCLOS ≥ 30 % (reliable) |
| **DROWSINESS_WARNING** (sev 2) | PERCLOS ≥ 15 % · ≥ 3 prolonged blinks **and** ≥ 30 % of blinks in 60 s prolonged (Py) · Mean non-microsleep blink duration ≥ 500 ms with ≥ 3 blinks · ≥ 2 yawns in 60 s + (PERCLOS ≥ 8 % or ≥ 1 prolonged blink) · Off-road dwell ≥ 3.5 s (5 s in a mirror zone, Py) · Head drop then face loss (Py) · Face lost ≥ 10 s (Py) |
| **ATTENTION** (sev 1) | Closure ≥ 500 ms · Yawn in last 30 s or active candidate ≥ 1.5 s · PERCLOS ≥ 8 % · Head down > 2 s with eyes unmeasurable · Face lost ≥ 3 s (Py) |
| **NORMAL** (sev 0) | None of the above |

**State transitions:**
- **Escalation is immediate.** Raising the level needs no extra delay, because every trigger already contains its own time condition (500 ms, 1500 ms, a 60 s window, 3.5 s dwell, and so on).
- **De-escalation needs a continuous recovery period:** from CRITICAL 2.0 s, from WARNING 1.5 s, from ATTENTION 1.0 s. If the situation gets worse during recovery, the timer restarts.
- **Alert latch:** once WARNING or CRITICAL fires, `alert_active` stays on until the eyes are **verified open**, the data is reliable, the face is present and the candidate is NORMAL for the cooldown time. Normal blinks are allowed during this; a prolonged blink cancels the recovery.
- **No recovery while blind:** an alert raised by an eye rule cannot drop while the eyes cannot be measured.

**Protection against single bad frames:** (1) every trigger needs a minimum duration or a windowed statistic, (2) EAR and MAR use hysteresis, (3) zone hysteresis, (4) blinks shorter than 40 ms or with amplitude < 0.04 are discarded, (5) face-loss and sensor grace periods, (6) timestamp checks reject duplicate or backwards frames, (7) camera gaps > 250 ms cancel recovery timers instead of counting as good data.

**Sensitivity presets** change only the decision thresholds. The measured features (EAR, PERCLOS and so on) are identical across presets.

## I. Alert and warning mechanism

- **AlertStateManager** maps drowsiness states to NORMAL / ATTENTION / WARNING / CRITICAL. It keeps the highest unresolved level, records transitions (up to 1000), and ignores `INSUFFICIENT_DATA` frames instead of clearing an alert.
- **AlertDispatcher (Python):** plays tone + voice when the state changes. It suppresses repeats with cooldowns: ATTENTION 12 s, WARNING 15 s, CRITICAL reminder 10 s (30 s while the siren is playing), recovery voice 30 s. **CRITICAL ignores the mute setting** as a safety floor. The continuous siren plays only while the critical condition is actually present, not while the alert is merely latched.
- **AudioWarningEngine:** priority queue, CRITICAL interrupts lower levels, uses `sounddevice`. If no speaker or package is present, it uses a silent backend and reports `audio_available=False` on the HUD.
- **"Offline TTS":** voice clips are generated **once, offline**, with Windows SAPI by `scripts/generate_audio_assets.py` and stored as WAV files. There is no speech synthesis at run time.
- **Browser:** Web Audio oscillator tones (different patterns per level), with clean teardown (`audioEngine.resetSilent()`). No voice.
- **Visual:** dashboard status cards and the Python desktop HUD (`camera/hud/`).
- **Not implemented:** buzzer, OLED, RGB LED, haptics, physical acknowledgement, escalation when an alert is not acknowledged, and ESP32 disconnection handling.

## J. Hardware and communication

**Actual status: nothing physical is implemented.** No firmware, no serial library in `requirements.txt`, no serial code in the backend. The web page `/dashboard/hardware` simulates a UART link, OLED, DRV2605L haptics and INA219 readings in the browser and says so explicitly.

**Documented design (`docs/05_embedded_hardware_subsystem.md`, PLANNED):**

| Component | Planned role |
|---|---|
| ESP32-WROOM-32 | Safety co-processor; receives telemetry over USB-UART at 115200 baud (8-N-1) |
| 8-byte binary packet | Compact state message from the laptop to the ESP32 |
| 500 ms hardware watchdog | If packets stop (laptop freeze or < 10 FPS) → `SYSTEM_FAULT` with a tone and an OLED message |
| SSD1306 OLED 128×64 (I²C 0x3C) | Shows the state, a PERCLOS bar, the zone and the link FPS |
| Passive piezo on GPIO 25 (PWM) | Sirens with frequency sweeps |
| DRV2605L + LRA (I²C 0x5A) | Haptic pulses |
| Push button on GPIO 14 | Silences the alarm and measures reaction time; no press within 3 s → escalate |
| INA219 | Power measurement |

**Spec alignment update (10 Dec 2026):** Resolved. `docs/05_embedded_hardware_subsystem.md` and `docs/PHASE_BY_PHASE_PLAN.md` are now unified on one planned architecture: **Core** = ESP32-WROOM-32 + 0.96" SSD1306 OLED (`0x3C`) + **Passive Piezo Buzzer** (`GPIO 25`, LEDC PWM) + **4-pin Common-Cathode RGB Status LED** (`GPIO 26/27/33` + 3× 220 Ω) + **Driver Acknowledge / Alarm-Stop Button** (`GPIO 14`, episode-scoped silence + 3.0 s unacknowledged escalation); **Optional I²C Extensions** = DRV2605L haptics (`0x5A`) and INA219 power monitor (`0x40`). Bidirectional 8-byte UART frames (`0xAA..0x55` Host → MCU and `0xBB..0x55` MCU → Host heartbeat/ACK) and host-disconnect fail-safe behaviour are also specified. Physical build remains **PLANNED**.

## K. Software architecture

- **Python engine:** Python 3.11, OpenCV (capture, Laplacian, solvePnP), MediaPipe Tasks, NumPy (all maths), SciPy (rotation helpers in the calibration and SO(3) code), FastAPI + Uvicorn (local API, WebSocket telemetry at `/ws/local/telemetry`, MJPEG preview, sessions, profiles, calibration). The local camera routes work only from loopback addresses and only when `LOCAL_CAMERA_API_ENABLED=true`. Desktop launchers run the HUD directly.
- **Browser engine:** Next.js 16 / React 19. All detection runs in `frontend/lib/ai/` (MediaPipe WASM + TypeScript). React components only display and orchestrate.
- **Switching modes:** a two-phase camera handoff (the browser releases its camera, then Python opens the device) prevents both engines from grabbing the camera.
- **Cloud side:** Better Auth (server-side session checks), Neon PostgreSQL through Prisma (users, driver profiles, profile history, driving sessions, alerts), and an offline event queue with retry and back-off.
- **Are both engines operational?** Both have complete pipelines. The Python engine contains newer safety logic than the browser engine (G1).

## L. Privacy, reliability and offline operation

- **Browser engine:** video frames are processed in the browser and never uploaded. Only session summaries and alert events go to Neon. Recorded telemetry stays in RAM until the user exports it. **Detection works without internet** once the page and model files are loaded. If the local `/wasm` files are missing, the WASM runtime is downloaded from a CDN (`jsdelivr …@latest`); this is code, not video.
- **Python engine:** fully local. Profiles are JSON/SQLite on disk. **The desktop launchers can record MP4 video and telemetry to `data/recordings/` on the local disk** when the user passes `--record` or presses `r` (recording is off by default). This is local, but it *is* raw video at rest, so your privacy statement must mention it.
- **Remote frame endpoint:** `POST /api/v1/sessions/{id}/frame` accepts uploaded images (authenticated). No frontend code calls it. However, if the FastAPI backend were deployed to a server (there is a `render.yaml`), frames sent there would leave the device. Say this precisely in the report.
- **Loss of connectivity:** IndexedDB profile and event queue; ordered SESSION_START → ALERTS → SESSION_END; retry with back-off when back online.
- **Failure handling:** strict timestamp validation, camera reconnect, audio failures isolated from the vision loop, atomic profile commit with rollback.

---

# DELIVERABLE 3 — Research verification

For each feature: the accepted approach, how DriveGuard compares, whether the maths is correct, whether the thresholds are reasonable, and better alternatives.

### 3.1 EAR-based eye closure

| Question | Assessment |
|---|---|
| Accepted approach | Six-landmark EAR (Soukupová & Čech, 2016), usually with a fixed threshold of about 0.2 and/or a temporal classifier (an SVM over a 13-frame EAR window in the original paper) |
| DriveGuard | Same formula. Correct MediaPipe index mapping. Correct aspect-ratio handling (an often-missed step). Adds yaw weighting, per-zone personal thresholds and hysteresis |
| Mathematically correct? | **Yes.** Formula, epsilon guard, validity checks and smoothstep weighting are correct. The asymmetric closure rule is logically sound |
| Thresholds reasonable? | Personal c in [0.12, 0.22] (≈ 76 % of open EAR) is a sensible, conservative design. The 0.76 / 0.82 / 2.3 constants are **engineering choices, not values taken from a paper**; say so in the report |
| Better alternatives | Temporal EAR classifiers (SVM/LSTM over a window), as in the original paper; CNN eye-state models such as MRL-trained MobileNet (already prototyped). For a laptop prototype, keeping EAR as the authority is justified: it is explainable, fast and personalisable |
| Limitation | EAR depends on head pose and camera angle (Dewi et al., 2022 adjust EAR for this). Sunglasses are not handled |

### 3.2 PERCLOS

| Question | Assessment |
|---|---|
| Accepted approach | P80 PERCLOS; FHWA/NHTSA work found it the most reliable of the ocular measures they tested (Wierwille et al., 1994; Dinges et al., 1998, FHWA Tech Brief FHWA-MCRT-98-006). Windows are typically 1–3 minutes (the 1998 work used 1-minute and 20-minute windows) |
| DriveGuard | P80 over 60 s with time weighting, coverage gating and a personal P80 EAR line (Python) |
| Correct? | Time-weighted integration, window clipping and treating missing data as "unobserved" are **correct and better than simple frame counting**. The P80 line o(1 − 0.8f) is a reasonable geometric approximation; f is estimated, not measured |
| Thresholds reasonable? | 8 / 15 / 30 % are within the ranges used in the literature for alert, drowsy and very drowsy drivers, but they are **not standardised**. Different studies use different cut-offs, and none were validated for this camera/EAR pipeline |
| Concerns | Some studies found PERCLOS less sensitive than EEG/EOG (Sommer & Golz, 2010). Camera PERCLOS reacts to measurement noise. 60 s is a slow response, which is why DriveGuard also has fast closure rules |
| Improvement | Report PERCLOS as a *cumulative fatigue* indicator, not as the main alarm. Validate the P80 line against recordings |

### 3.3 Blink duration, frequency and velocity

| Question | Assessment |
|---|---|
| Accepted approach | Blink duration and delayed reopening are among the best ocular indicators of sleepiness (Caffier et al., 2003; Schleicher et al., 2008). Eyelid velocity / amplitude-velocity ratios are the basis of the commercial Johns Drowsiness Scale (Johns et al., 2008) |
| DriveGuard | Duration classes and two duration rules are used. Velocities and RCR are measured but not used. Frequency is not used |
| Correct? | The state machine, sub-frame interpolation and velocity definitions are correct. **Caveat:** a 500 ms "prolonged" boundary and an 800 ms "microsleep" boundary are plausible but are DriveGuard's own choices |
| Concern | Velocity needs a high sampling rate. JDS-type measures use infrared reflectance oculography sampling at hundreds of Hz. At 12–30 FPS, RCR is very noisy, so leaving it out of decisions is the **right decision**; report it as exploratory |
| Better options | Raise the browser inference rate, or use the 30 FPS Python engine for kinematics; consider a ratio such as amplitude ÷ peak reopening velocity only after a validation study |

### 3.4 MAR and yawning

| Question | Assessment |
|---|---|
| Accepted approach | Mouth-opening ratio with a duration rule; datasets such as YawDD include talking and singing to test false positives (Abtahi et al., 2014) |
| DriveGuard | Inner-lip MAR, hysteresis, 1.5–8 s duration, robust handling of gaps |
| Correct? | Yes. Using inner-lip height with outer-corner width is a valid choice (the formula differs from the 8-point dlib "MAR" variants, so state your exact definition) |
| Thresholds | 0.55 / 0.45 and 1.5 s are reasonable heuristics; not validated on YawDD |
| Limitation | Hand-covered yawns, long laughs or singing. No mouth-shape check |
| Improvement | Validate on YawDD; optionally use MediaPipe blendshapes (`jawOpen`) as a second cue |

### 3.5 Head pose

| Question | Assessment |
|---|---|
| Accepted approach | PnP with a 3D face model (OpenCV), or the model's own pose output. Glances off road for more than 2 s are associated with at least double the near-crash/crash risk (Klauer et al., 2006) |
| DriveGuard | Rigid-point SQPnP with validation (Py); MediaPipe transformation matrix with correct basis conversion (Br) |
| Correct? | Yes. Excluding the jaw points from the pose fit is a good idea. The OpenGL→OpenCV conjugation is correct |
| Thresholds | ±14° mirror and a personal −6…−14° dashboard boundary are reasonable for cabin geometry but depend on the car; a 3.5 s distraction limit is longer than the 2 s risk point from naturalistic data, so it is lenient (fewer false alarms, slower distraction warnings) |
| Limitation | Head pose is a stand-in for gaze; uncalibrated camera intrinsics; the two engines use different methods |

### 3.6 Personalised calibration

| Question | Assessment |
|---|---|
| Research basis | Large differences between individuals in ocular measures are well documented (Schleicher et al., 2008). Robust statistics (median/MAD) are recommended over mean/SD for data with outliers (Leys et al., 2013) |
| DriveGuard | Per-zone baselines with median + scaled MAD, feasibility checks and atomic storage. This is a **real methodological contribution** of the project |
| Concern | Synthetic back-filled zones; calibration while alert may not reflect drowsy-state eyes; baselines drift with lighting and over long drives (no automatic re-baselining) |

### 3.7 Temporal fusion, decision logic and false-positive reduction

| Question | Assessment |
|---|---|
| Accepted approaches | Rule-based multi-cue systems; probabilistic fusion (e.g., Bayesian networks with infrared cameras, Ji et al., 2004); machine-learning temporal models (e.g., the UTA-RLDD baseline, Ghoddoosian et al., 2019). Recent reviews list image, biological, vehicle and hybrid methods (Albadawi et al., 2022) |
| DriveGuard | Deterministic, explainable rules with asymmetric hysteresis and recovery timers |
| Evaluation | Rule-based logic is **easy to defend**: each alarm has a stated reason and threshold. The trade-off is that the thresholds are hand-tuned and the system cannot learn interactions between signals |
| Industry reference | Euro NCAP's driver-engagement protocol (2026 versions) tests distraction, microsleep and sleep scenarios; its earlier versions describe microsleep tests with eyes closed for up to about 4 s. DriveGuard's 1.5 s CRITICAL closure is stricter than this |

### 3.8 Camera placement and illumination

| Question | Assessment |
|---|---|
| Accepted approach | Production DMS cameras use **near-infrared (NIR) illumination** so that they work at night and through most sunglasses (Ji et al., 2004; the MRL Eye dataset is NIR) |
| DriveGuard | RGB webcam/phone, no IR. Frame-quality gating reports darkness instead of guessing |
| Implication | DriveGuard is a **daytime / well-lit prototype**. The report must state this clearly |

### 3.9 MediaPipe as the landmark model

MediaPipe Face Landmarker gives 478 3D landmarks, optional 52 blendshapes, and an optional transformation matrix. It runs in real time on CPUs and mobile GPUs (MediaPipe guide; Kartynnik et al., 2019). It is an appropriate choice for a laptop-based system. Replacing it with a heavier model would not clearly improve results for this hardware. Two features could be useful: **blendshapes** (eye-blink and jaw-open scores as extra cues) and **iris landmarks** (for gaze).

---

# DELIVERABLE 4 — Technical gap analysis (prioritised)

**Essential** = must be fixed or clearly disclosed before you claim the feature works. **Recommended** = clear benefit. **Optional** = nice to have.

### G1 — Browser engine behind the Python engine (ESSENTIAL)
- **Problem:** the safety fixes in commit `431d72e` exist only in Python: P80 PERCLOS, closure bridging, the 300 ms hysteresis cap, face-loss escalation, the prolonged-blink fraction rule, the mirror-zone dwell limit and time-based calibration. The browser still uses absolute prolonged-blink counts, closure-threshold PERCLOS and the older mirror suppression, and has no face-loss escalation.
- **Where:** `frontend/lib/ai/decision-engine.ts` (lines ~451, ~476), `feature-extractor.ts`, `temporal-analyzer.ts`, `pdbp-calibration.ts`.
- **Why it matters:** the browser is the default engine. The two engines give different alerts for the same driver, and the parity harness (a key validation claim) is currently out of date.
- **Evidence:** commit message of `431d72e` ("Python engine only… parity fixtures were NOT regenerated").
- **Fix:** port the changes to TypeScript, regenerate the fixtures and re-run both parity scripts. Until then, describe the browser engine as using the earlier rule set.

### G2 — No measured accuracy evaluation (ESSENTIAL)
- **Problem:** no current, reproducible measurement of detection rate, false alarms per hour, latency or FPS for the live pipeline.
- **Why it matters:** you cannot claim the system "works" or that calibration "reduces false alarms" without data. AGENTS.md also requires evidence before claims.
- **Fix (protocol):** (a) record about 10 participants under alert conditions (talking, mirror checks, dashboard glances) to count false alarms per hour; (b) record scripted closures of 0.5–4 s and nods to measure detection rate and delay; (c) use public data: YawDD (yawning vs. talking) and UTA-RLDD (real drowsiness) through `scripts/analyze_recording.py`; (d) compare calibrated vs. fixed-threshold (0.2) operation on the same recordings; (e) report FPS and latency on your laptop.

### G3 — No eye-occlusion / sunglasses detection (ESSENTIAL to disclose; RECOMMENDED to fix)
- **Problem:** MediaPipe returns plausible eye landmarks even when the eyes are hidden, so EAR is accepted as valid.
- **Effect:** false negatives (closed eyes behind dark glasses read as open) and possible false positives.
- **Recommended handling:** disclose G3 together with G4 as an inherent limitation of an RGB camera, and leave eye-occlusion detection to Future Work.
- **Why not a simple "sunglasses" toggle:** a toggle that switches off the eye rules would remove microsleep detection completely. A driver asleep upright behind dark glasses would get no warning. If such a mode is ever added, it must be an explicit **"Head-pose only (reduced safety)"** mode with a permanent warning banner, and it must be described that way in the report.
- **Future-work options:** eye-region contrast/variance check; agreement between the CNN shadow and EAR; MediaPipe `eyeBlink` blendshape agreement; a near-infrared camera plus CNN agreement (see G4).

### G4 — No night/IR operation (ESSENTIAL to disclose)
- RGB-only. Research and production DMS use NIR. The system correctly goes DEGRADED in darkness, but it gives no drowsiness detection at night. Optional future work: an NIR camera with 850/940 nm illumination.

### G5 — Hardware not implemented (PLANNED; spec discrepancy resolved)
- Present ESP32 / OLED / passive piezo buzzer / 4-pin RGB LED / driver acknowledge button (plus optional DRV2605L haptics and INA219 power monitor) as **planned**.
- **Spec aligned (10 Dec 2026):** `docs/05_embedded_hardware_subsystem.md` and `docs/PHASE_BY_PHASE_PLAN.md` now match on the Core vs. Optional BOM, RGB LED state mapping, episode-scoped driver alarm-stop button with 3.0 s unacknowledged escalation, bidirectional 8-byte UART heartbeat/ACK frames (`0xAA`/`0xBB`), and host-disconnect fail-safe (keep laptop audio active, display `"HARDWARE OFFLINE"`, auto-reconnect). Physical construction and firmware remain planned for Phase 9.

### G6 — Synthetic back-filled calibration zones (RECOMMENDED)
- `pdbp_calibration.py` (~lines 1215–1250) invents baselines for skipped zones (`sample_count=0`).
- Risk: thresholds in those zones are guesses, yet the profile is treated as calibrated.
- Fix: mark the zone as "estimated" in telemetry and the UI, require re-calibration, or fall back to CENTER thresholds with a warning.

### G7 — Low inference rate for blink kinematics (RECOMMENDED)
- Browser 12 FPS (83 ms per sample). Blink duration is quantised; velocities and RCR are unreliable.
- 12 FPS was probably chosen so MediaPipe WASM does not overload laptop CPUs, so do **not** raise it blindly.
- Fix: during G2, benchmark 15 / 20 / 24 FPS on the target laptop and measure CPU load and UI frame stability before changing the default. Report blink kinematics only from the 30 FPS Python engine. Keep eyelid velocity and RCR documented as diagnostic telemetry, not decision inputs, until validated.

### G8 — Unused or misleading data fields (RECOMMENDED)
- `riskScore` is hard-coded (0.95 / 0.65) in `browser-detection-engine.ts`, and `cascadeDecision` is a legacy label. Do **not** present them as a computed risk in the report.
- **Do not simply delete them:** both are **non-nullable columns** in `frontend/prisma/schema.prisma` (`riskScore Float`, `cascadeDecision String`). Removing them from the payload would break database sync unless you also run a Prisma migration against Neon (which needs explicit approval under AGENTS.md §15).
- **Fix:** keep the schema stable. Map `riskScore` deterministically from severity and document it as a *normalised severity score*, not a risk probability. Document `cascadeDecision` as a legacy compatibility field fixed to `"GEOMETRIC_AUTHORITATIVE"`.
- Computed but unused: RCR, `mean_rcr_60s`, `severe_blink_count_60s`, blink rate, roll, MAR baseline / opening ratio. Either use them with justification, or describe them as diagnostic telemetry.
- AGENTS.md still says "mirror-check dwell suppression caps at 3000 ms", which no longer matches the Python code (Fix 13). Update the documentation.

### G9 — Precise privacy statement (RECOMMENDED)
- Local MP4 recording in the Python launchers, plus the `/sessions/{id}/frame` upload endpoint. State both in the report.
- **Gate the endpoint; don't delete it.** `backend/tests/test_fastapi_authoritative_integration.py` (lines ~403–419) tests its 401 / 403 / 404 / bad-input responses, and two other test files reference it. Put the route behind an explicit environment flag (default `false` in deployed builds) or the loopback guard, and have the tests enable the flag.
- Make local video recording opt-in in the launchers.
- **Done (quick-fix branch):** the frame route and the `/ws/v1/session/{id}` frame WebSocket are gated behind `REMOTE_FRAME_INGEST_ENABLED` (default `false`; the test suite enables it). On re-check, launcher recording was **already opt-in** (`--record` / `r` key; `record_session` defaults to `False`). The earlier statement that the launchers record automatically was wrong, so only the documentation was corrected.

### L9 — Unpinned WASM CDN fallback (quick win)
- `frontend/lib/ai/mediapipe-service.ts` falls back to `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm`. A new upstream release could break a live demo.
- Fix: pin it to the installed version (`@mediapipe/tasks-vision@1.2.3`, which matches `frontend/package.json` `^1.2.3`).

### G10 — Head-pose method differs between engines; camera intrinsics approximated (OPTIONAL)
- Relative angles reduce the bias. For the report, explain the two methods and that parity is checked on the downstream logic. Optional: a one-time camera calibration (checkerboard) for the Python engine.

### G11 — Thresholds are heuristic (RECOMMENDED: justify; OPTIONAL: tune)
- MAR 0.55/0.45, PERCLOS 8/15/30 %, closure 0.5/1.5 s, 3.5 s distraction. Give each one a short rationale in the report and, after G2, a sensitivity analysis (for example, how the false-alarm rate changes with the PERCLOS cut-off).

### G12 — Optical-quality thresholds and methods differ between engines (OPTIONAL)
- Python: full frame plus adaptive blur; browser: 160×90, fixed thresholds. Harmonise, or document the difference.

### G13 — No long-drive baseline drift handling (OPTIONAL)
- Lighting and posture change over time. Consider slow, guarded re-baselining during verified-alert periods.

### G14 — Missing additional fatigue cues that research supports (OPTIONAL)
- A blink-rate trend (per-driver change from baseline), not an absolute rate. CV_IBI has weaker evidence; keep it optional. A temporal ML model (for example trained on UTA-RLDD) could be compared against the rules **as research**, not as a replacement.

### G15 — Verification not repeated in this audit (ESSENTIAL before submission)
- Re-run `pytest backend/tests`, both parity scripts, the frontend regression suites, `tsc --noEmit`, `npm run build` and the recording analyzers, and quote only results you have run yourself.
- **Done (9 Dec 2026, refreshed on `53f720e`):** see [`docs/verification/G15_VERIFICATION_RECORD.md`](../verification/G15_VERIFICATION_RECORD.md). Backend 742 passed / 7 skipped (clean checkout), parity 6,030/6,030, frontend 178/178 across 15 suites, `tsc` and 26-page build clean. Two timing-flaky backend tests were made robust during the initial `2347273` run (test-only). The recording analyzers exit cleanly without input and could not be run on real data because no recordings exist yet (G2).

### Priorities and execution order (revised after review)

- **G1** is the top **engineering** priority. **G2** (with G11) is the top **academic** priority: it is what turns DriveGuard from a prototype into a defensible research project, and it also provides the threshold justification.
- The quick fixes are bundled **before** the test run so that a single frozen codebase is verified and evaluated (otherwise the tests have to be run twice).

| Step | Work | Outcome |
|---|---|---|
| 1 | **G1:** port the `431d72e` AI/FSM fixes to TypeScript; regenerate the parity fixtures | Both engines apply the same rules that will be evaluated |
| 2 | **Quick fixes:** G6 (mark back-filled zones as *estimated*), G8 (severity mapping + docs, AGENTS.md mirror rule), G9 (gate the frame route, opt-in recording), L9 (pin the CDN version) | Code and documentation honest and consistent |
| 3 | **G15:** full verification suite | Fresh, directly observed evidence |
| 4 | **G2 + G11:** evaluation study and threshold sensitivity analysis on the frozen build | Measured results for the report |
| 5 | **G5** (update the hardware design doc and mark it planned) and the write-up of **G3, G4, G10, G12–G14, L1–L10** as Limitations and Future Work | Final report sections |

---

# DELIVERABLE 5 — Graduate Report 1 draft material

> Plain academic English. Replace bracketed items with your own data. Do not add accuracy numbers until you have measured them (see G2).

## 1. Project overview

DriveGuard is a camera-based system that watches a driver's face in real time and warns them when they show signs of drowsiness or long distraction. It runs on an ordinary laptop with a webcam or a smartphone camera. All image processing happens on the user's own device. The system has two equivalent monitoring engines: one runs inside the web browser, and one runs as a local Python program. A web dashboard handles user accounts, calibration, session history and settings. The distinguishing feature of DriveGuard is **personalisation**: before monitoring, the system measures how open each driver's eyes normally are in four head positions, and it sets all eye-closure thresholds relative to that individual baseline.

## 2. Problem statement and motivation

Drowsy driving is a recognised road-safety problem. NHTSA reports that drowsy driving is under-counted in police data, and independent estimates place its share of fatal crashes much higher than official counts. Naturalistic driving data showed that drowsiness raises near-crash/crash risk several times over, and that glances away from the road longer than two seconds at least double the risk (Klauer et al., 2006). Commercial driver-monitoring systems exist in new vehicles but are not available for older cars. Many low-cost academic systems use a single fixed eye threshold, which produces false alarms for some drivers and missed detections for others. DriveGuard addresses this with a low-cost, privacy-preserving, personalised design.

## 3. System objectives

1. Detect eye closure, prolonged blinks, PERCLOS, yawning, head nodding and long off-road head orientation in real time from a single camera.
2. Personalise detection thresholds to each driver through a short guided calibration.
3. Prevent false alarms caused by normal driving behaviour (blinks, mirror and dashboard checks, talking) and by poor image quality.
4. Issue graded warnings (Attention, Warning, Critical) with clear reasons.
5. Process video locally without uploading it, and keep working without an internet connection.
6. (Planned) Extend the warnings to a dedicated microcontroller unit with a buzzer, a display and an acknowledgement button.

## 4. System architecture

The processing chain is the same in both engines:

**Camera → frame-quality check → MediaPipe face landmarks → feature extraction (EAR, blink, PERCLOS, MAR/yawn, head pose and zone) → confidence evaluation → temporal analysis → decision engine → alert state manager → audio and visual alerts → (planned) ESP32 hardware.**

*[Insert a block diagram here. The Browser engine runs in `frontend/lib/ai/`; the Python engine runs in `backend/app/`, orchestrated by `LocalMonitoringService`. Cloud storage (Neon PostgreSQL) receives only session summaries and alert events.]*

## 5. Camera and facial detection methodology

The system accepts a laptop webcam (Python: 1280×720 at 30 FPS; browser: about 640×480, analysed at 12 FPS) or a phone camera. A positioning guide asks the user to place the camera so that the face fills 18–50 % of the image height and stays near the centre. Each frame is checked for brightness (mean grey level) and sharpness (variance of the Laplacian). Unusable frames are marked instead of analysed. Faces are located with MediaPipe Face Landmarker, which outputs 478 three-dimensional facial landmarks per frame and tracks the face between frames. Head orientation is estimated either by fitting a 3D face model to five rigid landmarks with OpenCV's `solvePnP` (Python), or from MediaPipe's facial transformation matrix (browser). In both cases the angles are expressed relative to the driver's calibrated neutral posture.

## 6. Eye-based drowsiness detection

Eye openness is measured with the Eye Aspect Ratio (EAR) of Soukupová and Čech (2016):

$$\mathrm{EAR}=\frac{\lVert p_2-p_6\rVert+\lVert p_3-p_5\rVert}{2\lVert p_1-p_4\rVert}$$

where p1 and p4 are the eye corners and p2, p3, p5, p6 are points on the upper and lower eyelids. The two eyes are combined with a weight that favours the eye facing the camera when the head is turned. An eye is considered closed when EAR falls below a personal closure threshold c, and open again when it rises above a reopening threshold r > c. This gap (hysteresis) prevents flickering. A blink state machine records each blink's start, lowest point and end, and from these its duration, amplitude and closing and reopening speeds. Blinks are classed as normal (≤ 500 ms), prolonged (500–800 ms) or microsleep candidates (≥ 800 ms). Continuous closure ≥ 0.5 s produces an Attention alert and ≥ 1.5 s a Critical alert. PERCLOS, the percentage of time in the last 60 seconds that the eyes were at least 80 % closed (P80), is calculated by time-weighted integration and used only when at least half of the window was actually observed.

## 7. Mouth and yawning detection

Mouth opening is measured by the Mouth Aspect Ratio (MAR): the mean of three inner-lip vertical gaps divided by the mouth width. An opening is treated as a *candidate yawn* only if MAR exceeds 0.55, stays above 0.45, and the measured opening lasts between 1.5 and 8 seconds. This rejects the short openings of normal speech. One yawn produces an Attention alert. Repeated yawns raise a Warning only when another fatigue sign (elevated PERCLOS or a prolonged blink) is also present, because yawning alone is a weak indicator.

## 8. Head pose and driver behaviour monitoring

Head orientation is classified into cockpit zones: centre (road), left mirror, right mirror, dashboard, and out-of-bounds. Short mirror (≤ 3 s) and dashboard (≤ 2 s) glances are treated as normal driving. Continuous off-road orientation longer than 3.5 s raises a distraction Warning (longer limits apply in mirror zones). A head-nodding microsleep is detected when the eyes are closed for at least 0.5–0.8 s together with a downward head drop. This produces a Critical alert. Head pose is used as a proxy for gaze direction; eye-in-head gaze is not measured.

## 9. Personalised calibration

Because resting eye openness varies between people and with camera angle, DriveGuard calibrates each driver in four zones: centre (about 20 s of steady data), left mirror, right mirror and dashboard (about 5 s each). Frames with poor quality, fast head motion or partial blinks are excluded. The open-eye baseline of each zone is the median EAR m, and its spread is the scaled median absolute deviation s = 1.4826·MAD (minimum 0.015), which resists outliers. Thresholds are then

$$c=\mathrm{clip}\big(\min(0.76m,\,m-2.3s),\,0.12,\,0.22\big),\qquad r=\min\big(0.30,\max(c+0.025,\min(0.82m,\,m-0.015))\big)$$

A profile is accepted only if the open and closed levels are far enough apart. During monitoring, the zone the driver is facing selects the matching thresholds, and thresholds are never switched in the middle of a blink. Without a valid profile, eye-based monitoring is disabled and the system reports "calibration required" rather than falsely reporting the driver as normal.

## 10. Machine-learning models

The only learned model in the live pipeline is MediaPipe Face Landmarker. All drowsiness decisions are made by explicit geometric and temporal rules, so every alert can be explained. A MobileNetV3-Small eye-state classifier trained on the MRL Eye dataset was developed as an experimental second opinion. It runs only when enabled, in a background "shadow" mode, and does not affect alerts. *[If you include its accuracy, re-run the evaluation first and state the dataset split.]*

## 11. Image quality and reliability assessment

Every frame receives a confidence score built from frame quality, landmark quality, eye-landmark validity and head-pose validity. Each signal channel (eyes, head, mouth) is marked available or unavailable. When the face is briefly lost (< 1 s) the system holds its state. Longer loss produces an "insufficient data" state, or, in the Python engine, an escalation if the head had dropped or the eyes were closed just before. Missing eye data is never counted as open or closed in PERCLOS, and an eye-triggered alarm cannot be cleared while the eyes cannot be seen.

## 12. Drowsiness classification and decision engine

A deterministic, priority-ordered state machine combines the indicators into five levels: Normal, Attention, Drowsiness Warning, Critical Warning, and Insufficient Data. Escalation is immediate once a time-based rule is met. De-escalation requires a continuous recovery period (2.0 s from Critical, 1.5 s from Warning, 1.0 s from Attention), and a raised alarm stays active until the eyes have been verified open with reliable data. Three sensitivity presets (Relaxed, Standard, High) change only the decision thresholds. *[Insert the rule table from Deliverable 2, Section H.]*

## 13. Alert and warning system

Alerts are given as graded sounds and on-screen indicators. The Python engine plays pre-recorded warning tones and voice messages (generated offline). It repeats them with cooldowns to avoid alarm fatigue, and plays a continuous siren during a live critical condition. Critical alerts cannot be muted. The browser engine generates distinct warning tones with the Web Audio API. All alert transitions are logged with their reason.

## 14. Hardware architecture (planned)

The planned hardware extension uses an ESP32-WROOM-32 microcontroller connected to the laptop by bidirectional USB serial (8-byte binary frames at 115200 baud). The laptop sends compact state telemetry and the ESP32 returns heartbeats and driver acknowledgements. The core unit drives a passive piezo buzzer (hardware PWM frequency-graded tones), a 0.96" SSD1306 OLED display, a 4-pin common-cathode RGB status LED, and a driver acknowledge / alarm-stop button (episode-scoped silence with 3.0 s unacknowledged escalation), with a 500 ms watchdog timer to detect loss of communication. Haptic vibration (DRV2605L) and power profiling (INA219) are specified as optional I²C extensions. *This subsystem is at the design stage. The current software contains a simulated console only.*

## 15. Software architecture

The Python engine uses OpenCV, MediaPipe, NumPy and SciPy, with a FastAPI server that exposes local-only control and telemetry endpoints. The browser engine uses MediaPipe's WebAssembly runtime and TypeScript implementations of the same algorithms. The dashboard is built with Next.js and React; authentication uses Better Auth; and data is stored in Neon PostgreSQL through Prisma, with IndexedDB for offline use. A cross-language test harness compares the two engines' outputs on shared fixtures.

## 16. Privacy and offline processing

Video is processed on the user's device and is not uploaded or stored in the cloud database. Only session summaries and alert events are synchronised. Detection works offline. Profiles and pending events are queued locally and synchronised when a connection returns. The local camera API accepts only loopback connections and is disabled by default. *Limitation:* the desktop launchers save session video to the local disk for analysis, and an authenticated frame-upload API exists in the backend but is not used by the web app.

## 17. Research comparison and technical justification

*[Summarise Deliverable 3 here.]* Key points: EAR and PERCLOS follow established methods and are implemented correctly, with improvements such as aspect-ratio correction, time-weighted PERCLOS with coverage gating, and personal thresholds. Blink duration is supported by the literature as a strong sleepiness indicator. Eyelid velocity is supported too, but needs higher sampling rates than DriveGuard has, so it is logged rather than used. MediaPipe is appropriate for laptop real-time use. A rule-based engine was chosen for explainability and because no labelled in-car training data was available.

## 18. Current implementation status

*[Insert the Deliverable 1 tables, condensed.]* Implemented: both detection engines, calibration, decision engine, audio/visual alerts, dashboard, persistence, offline queue. Experimental: CNN eye classifier. Planned: ESP32 hardware, physical acknowledgement, haptics, infrared operation.

## 19. Limitations and identified gaps

*Full write-up (checked against the code): [`LIMITATIONS_AND_FUTURE_WORK.md`](../LIMITATIONS_AND_FUTURE_WORK.md).*

Daytime/visible-light only; no detection of sunglasses or hidden eyes; head pose used instead of gaze; thresholds not yet validated on a dataset; browser engine behind the latest Python safety rules; limited frame rate for blink-velocity measurement; hardware not built; academic prototype, not a certified automotive safety system.

## 20. Recommended future improvements

1. Bring the browser engine up to date and re-validate parity.
2. Run a structured evaluation (false alarms per hour, detection rate, delay) on your own recordings and on YawDD/UTA-RLDD.
3. Add eye-occlusion detection and an NIR camera option.
4. Build the ESP32 alert unit with a heartbeat, acknowledgement and fault handling.
5. Investigate MediaPipe blendshapes and iris landmarks as extra cues, and a learned temporal model as a research comparison.

---

# References

1. Soukupová, T. & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks.* 21st Computer Vision Winter Workshop. https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf
2. Wierwille, W. W. & Ellsworth, L. A. et al. (1994). *Research on Vehicle-Based Driver Status/Performance Monitoring; Development, Validation, and Refinement of Algorithms for Detection of Driver Drowsiness.* NHTSA DOT HS 808 247. https://rosap.ntl.bts.gov/view/dot/2578
3. Dinges, D. F., Mallis, M. M., Maislin, G. & Powell, J. W. (1998). *Evaluation of Techniques for Ocular Measurement as an Index of Fatigue and the Basis for Alertness Management.* NHTSA DOT HS 808 762. https://trid.trb.org/View/647942
4. FHWA (1998). *PERCLOS: A Valid Psychophysiological Measure of Alertness as Assessed by Psychomotor Vigilance.* Tech Brief FHWA-MCRT-98-006. https://rosap.ntl.bts.gov/view/dot/113
5. Caffier, P. P., Erdmann, U. & Ullsperger, P. (2003). Experimental evaluation of eye-blink parameters as a drowsiness measure. *European Journal of Applied Physiology*, 89(3), 319–325. https://link.springer.com/doi/10.1007/s00421-003-0807-5
6. Schleicher, R., Galley, N., Briest, S. & Galley, L. (2008). Blinks and saccades as indicators of fatigue in sleepiness warnings: looking tired? *Ergonomics*, 51(7). https://www.ingentaconnect.com/content/10.1080/00140130701817062
7. Johns, M. W., Chapman, R., Crowley, K. & Tucker, A. (2008). A new method for assessing the risks of drowsiness while driving. *Somnologie*, 12, 66–74. https://link.springer.com/doi/10.1007/s11818-008-0330-3
8. Sommer, D. & Golz, M. (2010). Evaluation of PERCLOS based current fatigue monitoring technologies. *Proc. IEEE EMBC 2010.* https://swov.nl/en/publicatie/evaluation-perclos-based-current-fatigue-monitoring-technologies-paper-presented-2010
9. Kartynnik, Y., Ablavatski, A., Grishchenko, I. & Grundmann, M. (2019). *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs.* CVPR Workshops. https://arxiv.org/abs/1907.06724
10. Google (current). *MediaPipe Face Landmarker guide.* https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
11. OpenCV (4.x). *Perspective-n-Point (PnP) pose computation.* https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
12. Pech-Pacheco, J. L., Cristóbal, G., Chamorro-Martínez, J. & Fernández-Valdivia, J. (2000). Diatom autofocusing in brightfield microscopy: a comparative study. *Proc. ICPR*, 15(3), 314–317. https://bibbase.org/network/publication/pechpacheco-cristbal-chamorromartnez-fernndezvaldivia-diatomautofocusinginbrightfieldmicroscopyacomparativestudy-2000
13. Abtahi, S., Omidyeganeh, M., Shirmohammadi, S. & Hariri, B. (2014). YawDD: A yawning detection dataset. *Proc. ACM MMSys '14*, 24–28. https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset
14. Ghoddoosian, R., Galib, M. & Athitsos, V. (2019). *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection* (UTA-RLDD). CVPR Workshops. https://arxiv.org/abs/1904.07312
15. Ji, Q., Zhu, Z. & Lan, P. (2004). Real-time nonintrusive monitoring and prediction of driver fatigue. *IEEE Transactions on Vehicular Technology*, 53(4), 1052–1068. https://ieeexplore.ieee.org/document/1317209
16. Leys, C., Ley, C., Klein, O., Bernard, P. & Licata, L. (2013). Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median. *Journal of Experimental Social Psychology*, 49(4), 764–766. https://orbilu.uni.lu/handle/10993/59204
17. Albadawi, Y., Takruri, M. & Awad, M. (2022). A review of recent developments in driver drowsiness detection systems. *Sensors*, 22(5), 2069. https://www.mdpi.com/1424-8220/22/5/2069
18. Dewi, C., Chen, R.-C., Jiang, X. & Yu, H. (2022). Adjusting eye aspect ratio for strong eye blink detection based on facial landmarks. *PeerJ Computer Science*, 8, e943. https://peerj.com/articles/cs-943
19. Klauer, S. G., Dingus, T. A., Neale, V. L., Sudweeks, J. D. & Ramsey, D. J. (2006). *The Impact of Driver Inattention on Near-Crash/Crash Risk.* NHTSA DOT HS 810 594. https://www.nhtsa.gov/document/810594driverinattentionnearcrashcrashriskpdf
20. Euro NCAP (2026). *Safe Driving — Driver Engagement Protocol v1.2* and *SD 202 Driver Monitoring Test Procedure v1.2.* https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf · https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf
21. Fusek, R. (2018). Pupil localization using geodesic distance (MRL Eye Dataset). *ISVC 2018.* https://mrl.cs.vsb.cz/eyedataset.html
22. NHTSA. *Drowsy Driving.* https://www.nhtsa.gov/risky-driving/drowsy-driving

*Note on citations:* the details above were checked against publisher or index pages found in December 2026. For some items (Schleicher 2008, Sommer & Golz 2010, Euro NCAP v1.2 test parameters) only abstracts or index records were seen, not the full text. Read the full papers before quoting specific numbers from them. In particular, the "eyes closed up to ~4 s" microsleep test figure comes from Euro NCAP protocol v1.0 and should be checked against v1.2.
