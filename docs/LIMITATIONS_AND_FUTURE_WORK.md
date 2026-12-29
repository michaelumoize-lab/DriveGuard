# DriveGuard — Limitations and Future Work

Material for the report's *Limitations* and *Future Work* chapters. Section 4 is a condensed,
ready-to-paste version. The statements were checked against the code in
December 2026. Gap ids (G…, L…) refer to
[`GRADUATE_REPORT_1_TECHNICAL_AUDIT.md`](archive/GRADUATE_REPORT_1_TECHNICAL_AUDIT.md).

DriveGuard is an academic research prototype. It is not certified to ISO 26262, Euro NCAP or any
other automotive safety standard, and it must not be relied on to keep a driver safe.

---

## 1. Limitations

### 1.1 Sensing: what the camera can and cannot see

| # | Limitation | Effect | Why it exists |
|---|---|---|---|
| G4 | **Daylight / visible-light only.** The system uses an ordinary RGB camera, with no infrared illumination. | No drowsiness detection at night or in a dark cabin. The system correctly reports *degraded* instead of *normal* when it is too dark, but it cannot warn. | Commercial driver-monitoring systems use near-infrared (850/940 nm) cameras. These were outside the project's budget and scope. |
| G3 | **Hidden eyes are not recognised.** Behind sunglasses, a hand or strong glare, MediaPipe still returns plausible eye landmarks. | Closed eyes behind dark glasses can read as open (missed alarm), and reflections can look like closure (false alarm). | Landmark models predict a face shape even when the eyes are not visible; no check compares the landmarks with what the pixels show. |
| L5 | **Back-lighting and glare on glasses are not detected.** The brightness and blur checks use the whole frame, not the face. | A dark face against a bright window can pass the quality check while the eyes are poorly measured. | The browser check samples a 160 × 90 version of the whole frame (`optical-quality.ts`) for speed. |
| L1 | **Head direction stands in for gaze.** "Looking away" is measured from head pose, not eye direction. | Moving only the eyes (to a mirror or a phone held low) is not seen; turning the head while still watching the road can be. | Head pose is robust with an ordinary camera; eye-gaze estimation needs higher resolution and per-user calibration. |
| G10 | **Approximate camera model.** Both engines take head rotation from MediaPipe's facial transformation matrix (since 9 Dec 2026; the Python engine previously used OpenCV `solvePnP`, which on real faces added about 0.7° of yaw per degree of downward pitch and misread dashboard glances, look-aways and nods as left-mirror glances). `solvePnP` with estimated intrinsics remains the Python fallback when no valid matrix is available. | Absolute angles carry a small bias. | No per-camera checkerboard calibration was done. Angles are used relative to the driver's calibrated zones, which removes most of the bias; the parity harness checks the matrix conversion in both engines to within 0.01°. |
| G12 | **Image-quality checks differ between engines.** Python uses the full frame with an adaptive blur limit; the browser uses a 160 × 90 sample with fixed limits. | The same scene can be rated slightly differently by the two engines. | Each engine was tuned for its own performance budget. |

### 1.2 Detection method

| # | Limitation | Effect | Note |
|---|---|---|---|
| G11 | **Thresholds are reasoned, not optimised.** EAR closure, the 0.5 / 1.5 s closure limits, PERCLOS 8 / 15 / 30 %, MAR 0.55 / 0.45 and the 3.5 s distraction limit come from the literature and engineering judgement. The closure line was then lowered by 15 % on one pilot and 20 YawDD clips ([change record](evaluation/CLOSURE_LINE_CHANGE.md)), with no independent test yet. | Different values could give a better balance of missed alarms and false alarms. | The evaluation tooling includes a threshold sweep (`npm run evaluate -- --sweep`) to show how results change with each value, once recordings exist. |
| L10 | **Calibration records the driver while awake.** | A drowsy driver's eye opening is not represented in the personal baseline. | The P80 PERCLOS line and fixed time limits partly cover this. |
| L4 | **The P80 PERCLOS line is an EAR estimate,** not a measurement of how much of the pupil is covered (the original PERCLOS definition). | PERCLOS values are an approximation of the clinical measure. | Described as "PERCLOS (EAR-based approximation)" in the report. |
| L3 | **PERCLOS reacts slowly** because it uses a 60-second window. | It indicates fatigue that builds over a minute, not a sudden lapse. | Sudden events are handled by the separate closure and nod rules. |
| L6 | **The 3.5 s distraction limit (STANDARD) is lenient.** Research links glances longer than 2 s to a clearly higher crash risk. | A dangerous glance of 2–3.5 s raises no warning in STANDARD. | Chosen to keep false alarms low during normal mirror and dashboard checks. The HIGH preset uses 2.5 s. |
| L2 | **Yawn detection relies on mouth opening over time.** | A long laugh or a sung note can count as a yawn; a yawn behind a hand is missed. | Yawns only raise ATTENTION on their own, never a critical alarm. |
| G7 | **Low frame rate for blink measurement in the browser** (12 FPS, one sample every 83 ms). | Blink duration is coarse; eyelid speed and reopening ratio are unreliable. | 12 FPS keeps MediaPipe WASM from overloading laptop CPUs. These blink-speed values are diagnostic telemetry only and never decide an alert. The Python engine targets 30 FPS. |
| L7 | **Head roll and several blink statistics are computed but not used** in decisions (roll, eyelid velocity, reopening ratio, blink rate). | — | Kept as diagnostic telemetry, not presented as detection inputs. |
| E1 | **Personalisation covers eye thresholds and head angles, not alert timing.** Live decisions use the driver's per-zone EAR closure/reopen thresholds, neutral head pose and rotation, the personal dashboard pitch boundary and (when at least the minimum number of blinks were sampled) the measured blink amplitude for the P80 PERCLOS line. The stored blink duration, blink rate, reopening ratio (RCR) and baseline PERCLOS summaries are **informational only**. | Alert time limits (closure, PERCLOS, distraction) are the same for every driver within a sensitivity preset. | Deliberately not turned into ad-hoc personal formulas without evidence; validating personal timing rules needs the recorded study (G2). A summary that was not measured is stored as empty (`NULL`) and shown as "Not measured". |
| G13 | **No handling of baseline drift on long drives.** Lighting and posture change over an hour, but the personal baseline stays fixed until the driver recalibrates. | Thresholds can become less suitable during a long trip. | The calibration fit check (next row) looks only at the start of monitoring and after a resume. |
| — | **The calibration fit check is advice, not a correction.** After 20 s of usable driving, both engines compare the driver's open-eye level with the saved calibration and suggest recalibrating if it does not fit. | Alerts and limits stay as they are, so false alarms continue until the driver recalibrates. An alarm in the first 20 s comes before the check. A tired driver with half-closed eyes can look like a badly fitting calibration, so the message says to recalibrate when alert. | The "too close" limit (15 % above the original closure line, before the 15 % reduction) was chosen on 35 YawDD clips from 11 people, where it marked 3 clips, and has not been tested on other recordings. The "too far" limit (30 % above the calibrated level) is reasoned; no recording has reached it. |
| G14 | **Some fatigue cues from research are not used:** a change in blink rate relative to the driver's own baseline, and learned temporal models. | — | Kept out to keep the system explainable and rule-based. |

### 1.3 Evaluation

| # | Limitation | Note |
|---|---|---|
| G2 | **Detection accuracy has not yet been measured in a participant study.** The protocol and analysis tools are complete and tested ([`evaluation/EVALUATION_PROTOCOL.md`](evaluation/EVALUATION_PROTOCOL.md)). Only a one-person pilot (two sessions) has been recorded; the 10-participant study is still to be done. | Until then, no accuracy, false-alarm or delay figure may be claimed as a finding. |
| — | **False alarms are a known problem in the preliminary runs.** The pilot gave 4 false alarms at WARNING or higher (9.2 per hour) and 27 at ATTENTION or higher (62.3 per hour) in 26.0 minutes of normal driving. Most came from the 0.5 s `EXTENDED_CLOSURE` rule. | One person, so these figures are for finding problems, not for estimating performance. |
| — | **The planned study uses acted events** (deliberate eye closures, forced yawns) in a stationary setting. | It shows how the system responds to the signs it targets, not its accuracy on genuinely drowsy drivers in a moving car. |
| — | **Small, local sample** (target 10 participants). | Results cannot be generalised to all drivers, ages, ethnicities or eyewear. |
| — | **Public-dataset evidence is preliminary.** A first YawDD run used `scripts/run_video_eval.py`, but only 20 of its 205 clips (10 participants) were calibrated, giving 6.6 minutes of scored normal driving and talking. Personalised thresholds gave 5 false alarms at WARNING or higher, against 10 with a fixed threshold. UTA-RLDD has not been evaluated with the current engine. | Too little data to claim an improvement. Calibration covered `CENTER` only, so four-zone calibration was not tested, and yawn detection was not scored. |

### 1.4 Hardware and alerts

| # | Limitation | Note |
|---|---|---|
| G5 | **No physical alert hardware.** The ESP32 unit (passive piezo buzzer, SSD1306 OLED, 4-pin RGB status LED, driver acknowledge button; optional DRV2605L haptics & INA219) is fully specified ([`05_embedded_hardware_subsystem.md`](05_embedded_hardware_subsystem.md)) but not built. `/dashboard/hardware` is an on-screen simulation and says so. | Alerts are laptop-only: sound and on-screen status. |
| — | **No driver acknowledgement or escalation.** The driver cannot confirm a warning, so there is no "not acknowledged → escalate" step. | Planned with the hardware unit. |
| L8 | **Voice warnings exist only in the Python engine,** as pre-recorded WAV clips generated offline. The browser plays tones without voice. | No speech is synthesised while driving. |

### 1.5 Privacy and deployment

| Limitation | Note |
|---|---|
| The Python launchers can save raw video (MP4) to the local disk when recording is switched on (`--record` or the `r` key; off by default). | Local only, but it is video at rest; delete recordings after analysis. |
| **Software on the same computer can reach the local Python API.** It accepts only this computer and the dashboard's own address, which stops other web pages. A program running on the computer can imitate the dashboard. | A per-start access token would close this gap. The API is off unless `LOCAL_CAMERA_API_ENABLED=true`. |
| The browser engine needs the MediaPipe model and runtime files once (from the app or a version-pinned CDN). | After that, detection works without internet; only session summaries and alert events are synced. |

### 1.6 Issues found and fixed during the project

Reported for transparency; these are **no longer** limitations.

| # | Was | Fixed by |
|---|---|---|
| G1 | The browser engine lacked several Python safety rules (P80 PERCLOS, closure bridging, face-loss escalation, mirror-zone dwell limit). | Ported to TypeScript; golden parity re-generated (6,030 / 6,030 assertions). |
| G6 | Skipped calibration zones were filled with invented baselines and treated as calibrated. | Such zones are marked *estimated* in the profile and the dashboard. |
| — | The backend kept a cloud frame-upload path (REST and WebSocket, deployed on Render), disabled by default but able to send frames off the device if switched on. | Removed with the Render deployment, the Next.js `/api/v1` proxy and the cloud health check. Frames can no longer leave the device by any route; the code remains in git history. |
| G8 | `riskScore` looked like a computed risk probability. | Now a documented normalised severity level (0 / 0.33 / 0.67 / 1.0). |
| G9 | The frame-upload route was always on. | Gated behind a flag, off by default. |
| L9 | The runtime fallback downloaded the *latest* MediaPipe version. | Pinned to 1.2.3. |
| C1 | A failed MediaPipe inference in the browser was treated as "no face" (escalating face-loss alerts), and a later per-frame exception left the engine looking idle. | Failures are tracked as processing health (transient → persistent after 5 frames or 1.5 s), never fed in as face loss; a persistent failure shows "Detection stopped" and raises one error. |
| C2 | The dashboard monitor kept a frozen last reading while its tab was hidden (browsers stop animation frames in background tabs). | Browser AI pauses on `visibilitychange` (audio silenced, clock stopped) and says why; the driver resumes manually. |
| C3 | With the face tracked but the eyes unmeasurable, both engines still reported "Driver alert … eye metrics within nominal ranges". | New `OCULAR_UNAVAILABLE` reason in Python and TypeScript; never `ALERT_NORMAL`, and `DEGRADED` after 1 s. Head-pose and yawn rules keep running. |
| C4 | The Python controller kept reporting its last state and telemetry as current after the camera stopped delivering frames. | `/status` and a one-time WebSocket `STATUS` report `camera_stream_lost`, `DEGRADED` and stale telemetry; the first new frame reports recovery. |
| C6 | `/api/calibration/save` defaulted a missing `engineType` to `PYTHON` and coerced any value with `Number()`. | Typed contract: `engineType` required, wrong types or implausible values rejected, and blink values that were never measured stored as `NULL` instead of a population average. The database columns need migration `20261219000000_nullable_blink_baseline`. |
| E6 | Below 4 frames per second the timers restarted on every frame, so no time-based alert could be raised. | Both engines now count time between frames up to 1.5 s apart, and report a slow camera as *degraded*. Not yet tried on a physically slow camera. |
| G15 | Test results came from old commit messages. | Full suite re-run and recorded ([`verification/G15_VERIFICATION_RECORD.md`](verification/G15_VERIFICATION_RECORD.md)). |

---

## 2. Future work

Ordered by value to the project. "Short term" items fit within Graduation Project II.

### 2.1 Short term

1. **Run the evaluation study (G2, G11).** Record 10 participants with the existing protocol, then report false alarms per hour, detection rate with confidence intervals, alert delay, the personalised vs. fixed-threshold comparison and the threshold sweep. Use the sweep to confirm or adjust the default thresholds.
2. **Build the ESP32 alert unit (G5).** Implement the aligned specification in [`05_embedded_hardware_subsystem.md`](05_embedded_hardware_subsystem.md): ESP32-WROOM-32, passive piezo buzzer (LEDC PWM), 0.96" SSD1306 OLED, 4-pin common-cathode RGB status LED, and driver acknowledge/alarm-stop button over bidirectional 8-byte USB serial (with DRV2605L haptics and INA219 as optional I²C extensions), enforcing:
   - a bidirectional heartbeat (`0xAA`/`0xBB` frames); if the laptop stops sending > 500 ms, the unit enters `SYSTEM_FAULT` with its own fault alarm;
   - if the serial port disappears, the laptop keeps sounding its own alerts, shows `"HARDWARE OFFLINE"`, and retries in the background;
   - pressing the button silences the current alarm episode (never permanently mutes), logs reaction time, and sends an ACK frame to the host; an alert unacknowledged after 3.0 s escalates.
3. **Benchmark the browser frame rate (G7).** The tool now exists (`/dashboard/fps-benchmark`, see the evaluation protocol §8): it measures 12 / 15 / 20 / 24 FPS on the target laptop (achieved rate, time per frame, page load, smoothness). Run it, and raise the default only if a higher rate stays within its limits.
4. **Face-region quality check (L5).** Measure brightness and contrast on the face and eye area, not the whole frame, to catch back-lighting and glare.

### 2.2 Medium term

5. **Hidden-eye detection (G3).** Combine independent signals: eye-region contrast, agreement between EAR and MediaPipe's `eyeBlink` blendshape, and agreement with the experimental CNN eye classifier. When they disagree, report the eyes as *unmeasurable* rather than open.
   A simple "sunglasses mode" that switches off the eye rules is **not** recommended: it would remove microsleep detection entirely. If ever added, it must be an explicit "head-pose only (reduced safety)" mode with a permanent warning.
6. **Second yawn cue (L2).** Turn on MediaPipe blendshapes and require `jawOpen` agreement; validate against YawDD's yawning-vs-talking clips.
7. **Eye-gaze cue (L1).** Use MediaPipe's iris landmarks to estimate eye direction within the head, so eye-only glances are seen.
8. **Public-dataset evaluation.** Extend the preliminary YawDD run: calibrate more clips and annotate yawn times so that yawn detection can be scored. Then run UTA-RLDD (real, self-reported drowsiness) and report the results.
9. **Long-drive re-baselining (G13).** Slowly update the personal baseline during periods verified as alert, with limits on how far it can move.
10. **Align the engines further (G10, G12).** One head-pose method and one image-quality method for both engines, or a camera-calibration step for the Python engine.

### 2.3 Long term / research

11. **Near-infrared camera (G4)** with 850/940 nm illumination for night driving and better performance behind sunglasses.
12. **Personal blink-rate trend (G14):** compare the driver's blink rate with their own baseline over the drive.
13. **Learned temporal model as a comparison.** Train a sequence model (for example on UTA-RLDD) and compare it with the rule-based engine — as research, not as a replacement, so the deployed system stays explainable.
14. **In-vehicle trial** under supervision and with ethics approval, after the stationary study, to measure performance with real vibration, lighting changes and motion.
15. **Haptic seat or steering-wheel alerts** with the hardware unit.

---

## 3. How to present this in the viva

- Lead with what was **measured** (tests, parity, and the evaluation study once done), then state the limits plainly.
- Group the limits by cause: *the camera* (no night vision, hidden eyes), *the method* (head pose as gaze, heuristic thresholds), *the evaluation* (acted events, small sample) and *the scope* (hardware planned).
- For each, say what reduces it today (for example, *degraded* state in darkness; a yawn on its own only raises ATTENTION) and what the future-work fix is.
- Never describe the simulated hardware console, the experimental CNN, or the synthetic evaluation demo as working features or evidence.

---

## 4. Ready-to-paste version

### Limitations

DriveGuard is an academic prototype and has not been certified as an automotive safety system. It
uses an ordinary RGB camera, so it cannot detect drowsiness in darkness; it reports a degraded
state instead. It cannot tell when the eyes are hidden by sunglasses, a hand or glare, because the
landmark model still returns plausible eye positions. Its quality checks measure the whole frame,
so a dark face against a bright window can pass. "Looking away" is measured from head direction,
not eye gaze, so eye-only glances are missed.

The detection thresholds are based on published research and engineering judgement rather than
optimised on data. PERCLOS is an EAR-based approximation computed over 60 seconds, and personal
calibration records the driver while alert. In the browser, the 12 FPS processing rate is too
low to measure blink speed reliably, so blink-speed values are reported as diagnostic telemetry
only. The baseline is not updated during long drives.

The evaluation protocol and analysis tools are complete, but detection accuracy has not yet been
measured in a participant study. A one-person pilot and a small run on the public YawDD dataset
tested the evaluation process and showed that false alarms need further work; they are too small to
estimate performance. The planned study uses acted events in a stationary setting
with a small sample, so it will show how the system responds to the signs it targets rather than
its accuracy on genuinely drowsy drivers. The ESP32 alert unit is designed but not built; alerts
are currently delivered by the laptop only, without driver acknowledgement.

### Future work

The immediate priorities are to run the evaluation study and use its threshold sweep to justify
the defaults, and to build the ESP32 alert unit with a heartbeat, an acknowledgement button and
safe behaviour when the connection is lost. Next, hidden-eye detection would combine eye-region
contrast with MediaPipe blendshapes and the experimental CNN classifier. A second yawn cue would
use the jaw-opening blendshape, and an eye-gaze estimate would use iris landmarks. Extending the
preliminary YawDD run and evaluating on UTA-RLDD would add outside evidence. In the longer term, a
near-infrared camera would enable night operation, and a learned temporal model could be compared
with the rule-based engine as research. A supervised in-vehicle trial would follow the stationary
study.
