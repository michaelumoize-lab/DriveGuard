# DriveGuard — Academic Novelty, Technical Contributions & Defense Guide

**Project:** DriveGuard — Personalized Real-Time AI Driver Drowsiness Detection & Early Warning System  
**Document Purpose:** Viva preparation: what DriveGuard contributes, what evidence supports it, and how to answer difficult questions accurately.

> [!IMPORTANT]
> **Detection accuracy has not yet been measured in a participant study.** Do not quote an accuracy, false-alarm reduction or early-warning time as a finding. Earlier versions of this guide quoted figures from a simulated drive; [Section 3.3](#33-withdrawn-figures) explains why they were withdrawn.

---

## 1. Executive Summary: Answering the Core Examiner Critique

> **The Examiner's Classic Critique:**  
> *"All you did was import an open-source library (MediaPipe) and put an `if (EAR < 0.2)` statement on it. Where is your original engineering and scientific contribution?"*

### The Defense Philosophy
MediaPipe supplies face landmarks and a head transformation matrix. It does not decide whether a driver is drowsy. DriveGuard's contribution is everything between those landmarks and an explainable alert, designed around known weaknesses of simple detectors:

1. **Perspective distortion:** turning toward a mirror or looking down changes the measured Eye Aspect Ratio ($\text{EAR}$) even when the eyes are open.
2. **Differences between people:** one fixed EAR threshold does not suit every eye shape.
3. **Single-frame decisions:** a blink, a yawn and a dangerous closure can look the same in one frame.
4. **Unreliable input:** darkness, blur, a lost face or a frozen camera must not be reported as "normal".

### Status of each component

| Component | Status | May be presented as |
| :--- | :--- | :--- |
| Four-zone personal calibration | Live in both engines | A core contribution |
| Temporal, explainable decision engine | Live in both engines | A core contribution |
| Python ↔ TypeScript parity harness | Live verification tool | A core contribution |
| Blink duration measurement | Live; slow blinks can raise an alert | A supporting feature |
| Eyelid velocity and reopening ratio ($\text{RCR}$) | Computed, not used in decisions | Diagnostic telemetry |
| `MobileNetV3-Small` eye classifier | Research only; off by default and never decides an alert | An experiment |
| Confidence-gated cascade and weighted arbitration | Legacy research code (`backend/app/ai/legacy/`) | An explored alternative |
| Drift-safe baseline adaptation | Legacy research code; the live baseline is fixed | Future work |

---

## 2. Technical Contributions

```
                    [ Live Camera Frame ]
                              │
                              ▼
        ┌───────────────────────────────────────────┐
        │ MediaPipe Face Landmarker                 │
        │ 478 landmarks + head transformation matrix│
        └─────────────────────┬─────────────────────┘
                              ▼
        ┌───────────────────────────────────────────┐
        │ Measurements: EAR, MAR, head pose, quality│
        └─────────────────────┬─────────────────────┘
                              ▼
        ┌───────────────────────────────────────────┐
        │ CONTRIBUTION 1: Four-zone calibration     │
        │ Compare with this driver, in this zone    │
        └─────────────────────┬─────────────────────┘
                              ▼
        ┌───────────────────────────────────────────┐
        │ CONTRIBUTION 2: Temporal decision engine  │
        │ Closure, PERCLOS, slow blinks, yawns,     │
        │ nods and look-away time, with reasons     │
        └─────────────────────┬─────────────────────┘
                              ▼
                  [ Alert level + reason ]

  CONTRIBUTION 3: the same logic in Python and TypeScript,
  checked by the parity harness
```

### Contribution 1: Four-Zone Pose-Conditioned Personal Calibration
* **The Problem:** A single threshold assumes the driver always faces forward. Head rotation changes the apparent eye opening on camera.
* **DriveGuard's Solution:** A short guided calibration measures the driver's open eyes in four zones. Angles are relative to the driver's own straight-ahead position:
  1. `CENTER`: looking at the road
  2. `LEFT_MIRROR`: positive yaw (driver's left)
  3. `RIGHT_MIRROR`: negative yaw (driver's right)
  4. `DASHBOARD`: negative pitch (looking down)
* **Mathematical Formulation:** For each zone $z$, the baseline is the median EAR with a scaled Median Absolute Deviation ($\text{MAD}$), which resists outliers such as blinks:
  $$\text{MAD}_z = \text{median}\left(\left|\text{EAR}_i - \text{median}(\text{EAR}_z)\right|\right)$$
  $$\sigma_z = \max(1.4826 \cdot \text{MAD}_z,\ 0.015)$$
  The eye-closure threshold is:
  $$T_z = \max\left(0.12,\ 0.85 \cdot \text{clip}\left(\min\left(0.76 \cdot \text{median}(\text{EAR}_z),\ \text{median}(\text{EAR}_z) - 2.3\,\sigma_z\right),\ 0.12,\ 0.22\right)\right)$$
  The factor 0.85 was added on 30 December 2026 to reduce false alarms from narrowed eyes ([change record](evaluation/CLOSURE_LINE_CHANGE.md)).
* **Safety checks:** An infeasible baseline is rejected, and the active threshold cannot change in the middle of a blink. Until calibration is complete, the system reports `CALIBRATION_REQUIRED`, not `NORMAL`.
* **Where it is in the code:** `backend/app/features/profile_validation.py` and `frontend/lib/ai/pdbp-calibration.ts`.
* **Evidence so far:** The formula is checked by automated tests and the parity harness. Its effect on real false alarms is **not yet established** (Section 3.2).

### Contribution 2: Temporal, Explainable Decision Engine
* **The Problem:** Drowsiness is a pattern over time, not a property of one frame.
* **DriveGuard's Solution:** A rule-based state machine combines closure duration, PERCLOS over 60 seconds, repeated slow blinks, yawning, head nodding and time spent looking away.
* **Explainability:** Every alert has a reason code, the measured value and the limit it exceeded.
* **Fail-safe behaviour:** Poor image quality, a lost face or missing frames produce a degraded or insufficient-data state. Slow-camera and frozen-camera gaps are handled differently, so a freeze does not count as eye closure.
* **Limit of the claim:** The time limits come from published research and engineering judgement. They have not been optimised on recorded data.

### Contribution 3: One Detection Method, Two Verified Engines
* **The Problem:** Two implementations of the same method can drift apart without anyone noticing.
* **DriveGuard's Solution:** The Python and TypeScript engines receive the same inputs, and a harness compares their measurements, zones and alert decisions across 14,453 checks.
* **Limit of the claim:** Parity shows that the engines **agree with each other**. It does not show that they detect drowsiness accurately.

### Supporting measurement: blink kinematics
DriveGuard estimates when the eyelid crosses each threshold by linear interpolation between frames. From this it calculates blink duration, closing velocity, reopening velocity and:

$$\text{RCR} = \frac{v_{\text{open}}}{v_{\text{close}}}$$

Repeated **long blinks** can raise a WARNING. Velocity and $\text{RCR}$ are telemetry only: at about 12 FPS in the browser there are too few samples per blink to measure them reliably.

### Research explored but not used live
* **Confidence-gated neural cascade:** call an eye-image classifier only when the geometric result is uncertain.
* **Reliability-weighted arbitration:** combine geometry and the classifier according to the quality of each.
* **Drift-safe adaptation:** let the baseline move within a small limit, and stop it adapting while the driver shows fatigue.

These can be discussed as design exploration and future work. Do not describe them as features of the running system.

---

## 3. Evidence

### 3.1 What has been verified

| Evidence | What it supports | What it does not support |
| :--- | :--- | :--- |
| Automated Python and TypeScript tests | The code behaves as specified | Accuracy on real drivers |
| Parity harness (14,453 checks) | Both engines give matching results | That those results are correct for real drowsiness |
| Evaluation protocol and tools | The study can be run and scored consistently | Any result before the study is complete |

### 3.2 Preliminary recordings

These small runs, generated on 9 and 10 December 2026, checked the evaluation process. Use them to discuss progress and problems found, **not as accuracy results**. The reports are in the git-ignored `data/evaluation/` folder on the development computer.

**Pilot: one person, two sessions, acted events** (26.0 minutes of normal driving scored, `STANDARD` preset)

| Measure | Result |
| :--- | :--- |
| Eye closures reaching ATTENTION or higher | 10 of 10 (95 % interval: 72–100 %) |
| Eye closures of 1.5 s or longer reaching WARNING or higher | 6 of 6 |
| False alarms at WARNING or higher | 4 (9.2 per hour) |
| False alarms at ATTENTION or higher | 27 (62.3 per hour) |

**YawDD: 10 calibrated participants, 20 clips** (6.6 minutes of normal driving and talking scored)

| Configuration | False alarms at ATTENTION or higher | False alarms at WARNING or higher |
| :--- | :---: | :---: |
| Personalised thresholds, `STANDARD` | 18 | 5 |
| Fixed EAR 0.20, no personal PERCLOS line | 26 | 10 |

**How to read these results:**
- The YawDD direction is encouraging, but 6.6 minutes is far too little to claim an improvement.
- YawDD calibration covered `CENTER` only, so this run does **not** test four-zone calibration.
- The same YawDD study has 205 clips, but only 20 were calibrated. Do not use the 205-clip table to compare personalised and fixed thresholds.
- The false-alarm rate is a known problem. Most pilot false alarms came from the `EXTENDED_CLOSURE` rule (closures of 0.5 s or more).

### 3.3 Withdrawn figures

Do not quote these figures in the report, slides or viva:

| Withdrawn claim | Why |
| :--- | :--- |
| 96.8 % fewer false alarms per hour; mirror-check false alarms reduced from 34 to 0 | Simulated data |
| 40-second early warning | Simulated data |
| 67.2 % precision, 100 % recall, 80.4 % F1 | Simulated data |
| 61 % or 75 % less neural computation; 2.23 ms latency | Simulated data, for a cascade that is not used live |

They came from `backend/research/evaluate_experiments.py`, which generates a 120-second drive instead of using a recording. Its mirror-check eye values were **deliberately set** below the one-zone threshold and above the four-zone threshold, so the four-zone method was bound to win. The script also tests an older pipeline, not the current engine. It can illustrate the idea, but it cannot prove that the idea works.

### 3.4 What will provide the evidence

The participant study in [`evaluation/EVALUATION_PROTOCOL.md`](evaluation/EVALUATION_PROTOCOL.md) will report detection rates with confidence intervals, alert delay, false alarms per hour, and personalised against fixed thresholds. Its events are acted, so it will measure how the system responds to signs of drowsiness, not its accuracy on genuinely drowsy drivers.

---

## 4. Multi-Platform Deployment Architecture

DriveGuard supports two ways of running the same detection logic:

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             DRIVEGUARD PLATFORM                                  │
├────────────────────────────────────────┬─────────────────────────────────────────┤
│    TARGET 1: LOCAL PYTHON AI           │      TARGET 2: BROWSER AI (DEFAULT)     │
├────────────────────────────────────────┼─────────────────────────────────────────┤
│ • Runs on: the driver's computer       │ • Runs in: the driver's web browser     │
│ • Camera: OpenCV webcam / IP phone     │ • Camera: browser getUserMedia          │
│ • AI: MediaPipe, geometric decisions   │ • AI: MediaPipe WASM, geometric         │
│ • Network: loopback only               │   decisions                             │
│ • Storage: local SQLite and JSON       │ • Storage: IndexedDB, synced to Neon    │
│ • Hardware: ESP32 unit is planned,     │ • Hardware page: simulation only        │
│   not built                            │                                         │
└────────────────────────────────────────┴─────────────────────────────────────────┘
```

### Design trade-offs

| Concern | Streaming video to a server | DriveGuard (on-device) |
| :--- | :--- | :--- |
| **Driver privacy** | Video leaves the vehicle | Video stays on the device |
| **Connection loss** | Detection stops | Detection continues |
| **Network delay** | Added to every frame | None in the detection path |
| **Main cost** | Server and bandwidth | Limited by the driver's own computer |

Typical processing rates are about 12 FPS in the browser, which is deliberately capped, and about 14 FPS for the Python engine on a laptop webcam.

---

## 5. Defense Q&A: Preparing for Tough Examiner Questions

### Q1: *"Why didn't you just train an end-to-end 3D CNN or Vision Transformer on full video clips?"*
* **Defense Answer:**  
  *"A model like that needs a large, varied set of labelled drowsy-driving video, which I did not have, and it is harder to run on an ordinary laptop. It is also harder to explain why it raised an alert. I used a pretrained landmark model for the vision task and designed an explainable decision layer on top. The cost is that my thresholds are reasoned rather than learned, and a trained model might find patterns my rules miss."*

### Q2: *"How do you handle drivers with naturally narrower eyes or different facial features?"*
* **Defense Answer:**  
  *"Each driver is compared with their own open-eye baseline, not one universal value. That is designed to reduce errors caused by differences in eye shape. I have not shown that it performs equally well across demographic groups, because that needs a larger and more diverse study. The threshold is also limited to between 0.12 and 0.22, so someone with a very low open-eye EAR may fail the feasibility check."*

### Q3: *"Did you train a neural network, and does it make the decisions?"*
* **Defense Answer:**  
  *"I trained a MobileNetV3-Small eye-state classifier on the MRL Eye Dataset as an experiment. Its saved result is 92.77% accuracy on 2,906 test eye images. That is accuracy at telling open eyes from closed eyes, not at detecting drowsiness. It is off by default and never decides an alert; the live system uses geometric measurements."*
* **Check before the viva:** The training script separates people between training and test sets when subject IDs are available, and otherwise falls back to an ordinary split. The saved metrics do not record which split was used. Confirm it from the training run before saying the test subjects were unseen.

### Q4: *"What prevents the system from sounding alarms when a driver simply talks, laughs, or yawns?"*
* **Defense Answer:**  
  *"Mouth opening must last long enough to count as a yawn, and a yawn on its own only raises ATTENTION. Repeated yawns need another fatigue sign before they raise a WARNING. This reduces false alarms but does not remove them: a long laugh can still count as a yawn, and facial movement can affect the eye measurement."*

### Q5: *"How accurate is your system?"*
* **Defense Answer:**  
  *"I have not completed the participant study, so I do not claim an accuracy figure. I have verified that the software follows its specification and that both engines agree. A one-person pilot tested the evaluation process and showed that false alarms still need work. The protocol and scoring tools for the full study are ready."*
* **After the study:** Replace this answer with the measured results and their confidence intervals.

### Q6: *"An earlier version claimed a 96.8% reduction in false alarms. What happened to it?"*
* **Defense Answer:**  
  *"That figure came from a simulated drive whose values favoured the four-zone method. When I reviewed the evidence, I withdrew it because a simulation built that way cannot show real performance. The replacement is a participant study using recorded sessions."*

### Q7: *"Is this safe to use in a car?"*
* **Defense Answer:**  
  *"No. It is an academic prototype and is not certified to ISO 26262 or Euro NCAP requirements. It uses an ordinary camera, so it does not work in darkness, and sunglasses can hide the eyes. It must not be relied on instead of an alert driver."*

---

## 6. Thesis / Capstone Report Mapping

* **Chapter 1: Introduction**  
  $\to$ Explain the problem with fixed thresholds and single-frame decisions, and state the project's scope.
* **Chapter 2: Literature Review & Competitive Analysis**  
  $\to$ Review EAR, PERCLOS and driver-monitoring research. Support any claim about other systems with a citation.
* **Chapter 3: Methodology & Mathematical Formulation**  
  $\to$ Section 3.1: Landmark extraction and head pose.  
  $\to$ Section 3.2: Four-zone calibration and the threshold formula.  
  $\to$ Section 3.3: Temporal measurements, including blink duration and PERCLOS.  
  $\to$ Section 3.4: Decision rules, alert states and fail-safe behaviour.
* **Chapter 4: Implementation & System Architecture**  
  $\to$ Describe the Python and browser engines, the parity harness and the privacy design.
* **Chapter 5: Testing & Evaluation**  
  $\to$ Present software verification separately from detection performance. Report the participant study once complete, and label pilot data as preliminary. Do not use the withdrawn figures.
* **Chapter 6: Conclusion, Limitations & Future Work**  
  $\to$ State the limits in [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md). Future work includes infrared sensing, the physical alert unit, baseline adaptation and a validated neural verifier.
