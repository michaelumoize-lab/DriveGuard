# DriveGuard — Academic Architecture & Engineering Guide

**Project:** DriveGuard — Personalized AI-Based Driver Drowsiness Detection and Early Warning System  
**Audience:** Developer, Academic Supervisor, External Examiners  
**Engineering Discipline:** Computer Engineering / Applied Machine Learning  

---

## 1. Project Overview & Motivation

Driver drowsiness and inattention contribute significantly to road traffic collisions globally. Traditional vehicle-based driver monitoring systems (DMS) often rely on fixed, population-wide thresholds for eye closure or require dedicated, expensive proprietary in-cabin ECUs.

**DriveGuard** is an open, modular, local-first driver monitoring system designed to run on accessible consumer computing hardware (e.g., laptop or edge computing SBC) using standard UVC-compliant optical sensors (laptop webcam, phone camera, or near-infrared USB camera), with a planned future extension for external microcontroller warning peripherals (ESP32; currently simulated in the web dashboard).

### Core Research Contributions
1. **Local-First Real-Time Edge Processing:** Eliminates cloud/network latency, ensuring immediate safety alerts and strict privacy preservation (zero video transmission to remote servers).
2. **Personalized Driver Behaviour Profile (PDBP):** Calibrates individual baseline eye aspect ratio (EAR) and head orientation across 4 natural driving gaze zones (Center, Left Mirror, Right Mirror, Dashboard).
3. **Bounded Adaptive Safety Bounds:** Combines statistical personalization (Median, MAD) with strict population safety limits, preventing the system from normalizing hazardous prolonged eye closures.
4. **Hardware-Decoupled Warning Dispatch (Planned Embedded Extension):** Modular alert dispatch architecture supporting live Web Audio / desktop audio today and designed for a future fail-safe serial bridge to an ESP32 microcontroller with visual, acoustic, and haptic indicators (simulated in `/dashboard/hardware`).

---

## 2. Directory Structure & Modular Breakdown

The repository is structured to enforce strict **Separation of Concerns (SoC)**:

```text
DriveGuard/
├── backend/app/                # Local Python engine
│   ├── camera/                 # Webcam and phone cameras, frame quality, recorder, desktop views
│   ├── vision/                 # MediaPipe Face Landmarker (478 points and head matrix)
│   ├── features/               # EAR, MAR, blinks, PERCLOS and head pose
│   ├── intelligence/           # Signal confidence, timing and the decision rules
│   ├── ai/                     # 4-zone calibration; passive eye model; legacy/ is research only
│   ├── alerts/                 # Alert states, sounds and alert log
│   ├── services/               # Monitoring service, camera controller, profiles, SQLite
│   ├── api/routes/             # Loopback-only local API
│   └── core/                   # Settings and access guard
├── backend/tests/              # pytest suite
│
├── frontend/                   # Next.js web app
│   ├── app/                    # Pages and API routes
│   ├── components/             # What the user sees, grouped by feature
│   ├── hooks/                  # Camera, engine, alert and session state
│   ├── lib/ai/                 # The browser engine, kept equal to backend/app
│   ├── lib/                    # Audio, reports, calibration storage, monitor rules
│   ├── prisma/                 # Database schema and migrations
│   └── __tests__/              # Engine, contract, parity and screen tests
│
├── scripts/                    # Desktop monitor, parity harness, video evaluation
├── launchers/                  # Double-click Windows launchers
└── docs/                       # Documentation (start at docs/README.md)
```

---

## 3. Viva Defense: Key Architectural Questions & Answers

### Q1: Why not stream webcam frames from the browser to the backend using WebSockets or WebRTC?
**Answer:** In safety-critical driver monitoring, latency and jitter must be strictly bounded. Browser-based capture introduces:
1. Frame conversion overhead (`Canvas` / WebRTC encoder in JavaScript).
2. Dynamic network jitter buffers (adding 200–800 ms of unpredictable delay).
3. Browser tab throttling when in the background.
4. Total loss of native camera controls (DirectShow / UVC manual exposure and infrared lighting).

By capturing directly in Python via `cv2.CAP_DSHOW` with a dedicated thread and a 1-slot buffer (`maxlen=1`), old frames are automatically dropped rather than creating a dangerous processing backlog. In hardware verification, this design benchmarked at a mean frame latency of 1.30 ms and 95th percentile age of 15.05 ms on the HP EliteBook 840 G4 webcam at 1280x720@30FPS via DirectShow.

### Q2: How does the system prevent false alarms when the driver checks rear-view mirrors?
**Answer (Planned/Proposed Architecture for Phase 6 & 8):** DriveGuard is designed to use **4-Zone Pose-Conditioned Calibration**. When the driver turns their head to check the left or right mirror (detected via 6-DoF SolvePnP head pose), the decision engine is planned to apply the calibrated baseline for that specific zone, preventing false alerts from temporary profile-angle eye narrowing or brief head rotation.

### Q3: What prevents the adaptive algorithm from learning that prolonged eye closure is "normal"?
**Answer (Planned/Proposed Architecture for Phase 7 & 8):** The planned architecture enforces **bounded adaptive thresholds**. Personalization will adjust sensitivity relative to natural facial geometry (e.g., naturally narrow eyelids or deep-set eyes), while hard mathematical safety clamps remain permanently active. For instance, any eye closure exceeding 1.5 seconds immediately bypasses personalization and triggers an urgent warning.

### Q4: What happens if the ESP32 hardware or camera disconnects while driving?
**Answer (Planned/Proposed Architecture for Phase 9 & 10):** All modules are designed around the **Fault Isolation Principle**:
- If the ESP32 disconnects, the serial worker is planned to mark hardware as unavailable and continue local visual/audio alerts without stalling the vision thread.
- If the camera disconnects, the engine is designed to enter an explicit `INSUFFICIENT_DATA` / `CAMERA_FAULT` state, warning the driver rather than assuming the driver is asleep or awake.
