# DriveGuard — Evaluation Protocol (G2 + G11)

This protocol produces the measured results for the report: how often DriveGuard raises a false
alarm during normal behaviour, how reliably and how quickly it responds to the signs it is designed
to detect, and how sensitive those results are to the chosen thresholds.

> **Safety: run every session in a stationary setting** (a parked car with the engine off, or a desk
> set up like a driving position). Participants deliberately close their eyes and look away. **Never
> perform this script while driving.**

> **Recording day:** print [`kit/DriveGuard_Study_Kit.pdf`](kit/DriveGuard_Study_Kit.pdf) (setup checklist,
> operator steps, consent form, session record, study log). It covers the laptop webcam route.

## 1. What this study can and cannot show

| Can show | Cannot show |
|---|---|
| False alarms per hour during normal behaviour (glances, talking, natural blinking) | Accuracy on *genuinely* drowsy drivers (events are acted) |
| Detection rate and delay for eye closures (0.5–3 s), nods, look-aways and yawns | Performance while really driving (vibration, sunlight, motion) |
| Whether personalised calibration beats a fixed 0.20 EAR threshold on the same data | Certification-grade safety (DriveGuard is an academic prototype) |
| How results change with each threshold (G11) | Population-level claims beyond the participants recorded |

State these limits in the report next to the results.

## 2. Participants

- **Target: 10 participants.** If that is not possible, record fewer and say so; never pad with
  synthetic data.
- Use anonymous ids (`P01`, `P02`, …). Keep any id-to-name list offline and out of the repository.
- Record for each participant: glasses (none / glasses / sunglasses), and the lighting
  (daylight / indoor / low light). Optional extra sessions with glasses or low light give the
  condition analysis (see 6).
- Get informed consent before recording. Explain that video (Python launcher) stays on the
  recording laptop, that it is used only for this project, and that they can stop at any time.

## 3. Equipment and setup

- The laptop and camera you will use in the demo. Camera at eye height, centred (webcam) or on the
  A-pillar (phone, angled mount), about 50–80 cm from the face.
- Even lighting on the face; avoid a bright window behind the participant.
- The **spoken cue track** (recommended), or a stopwatch (phone) for the operator and a printout of
  [`SESSION_SCRIPT.md`](SESSION_SCRIPT.md). Generate the track once with
  `.\.venv311\Scripts\python.exe scripts/make_cue_track.py` (offline Windows speech, built from
  `labels_template.csv`; writes `data/evaluation/cue_track.wav`, about 14.6 min, plus
  `cue_track_timeline.csv`). Each action is announced, a **high tone** marks its exact start and a
  **low tone** its exact end, so nobody has to count seconds and every session has identical timing.
  Normal-driving stretches are silent. Play it from a phone or speaker, not from the recording
  laptop, so no audio player competes with the camera.
- Mark four look targets: the road (straight ahead), left mirror, right mirror, speedometer.

Recording route — choose one per participant and note it:

| Route | Start | Stop | Output |
|---|---|---|---|
| **Python launcher (recommended)** | Run the launcher with `--driver-id P01` (this participant's id), press SPACE, calibrate with `c`, then press **`r`** to start recording | Press `r` again | `data/recordings/session_<timestamp>/telemetry.csv` + `stream.mp4` (video helps fix labels) |
| Browser AI | Calibrate in the dashboard, then start monitoring | Stop monitoring, click **Export .jsonl** | One `.jsonl` file (no video). The buffer holds about 25 min at 12 FPS, enough for one session |

Give every participant their own `--driver-id`. Without it, all recordings share the `driver_default`
calibration. Mute the laptop: the alarms would otherwise prompt participants to open their eyes.

Recordings made with this branch include `ear_reopen_threshold` and `perclos_threshold`, so the
replay matches the live engine exactly. Older recordings still work with an estimated P80 line.

## 4. Procedure (about 40 minutes per participant)

1. **Explain** the script and practise each action once: mirror glances, a speedometer glance,
   eye closures of different lengths, a slow nod with eyes closed, looking down at a phone, a yawn.
2. **Calibrate** (about 35 s): follow the on-screen 4-zone calibration and do not skip a zone. If a
   zone was skipped or timed out, calibrate again. (In the web dashboard such a zone is marked
   *estimated*; the Python launcher records it as an `ESTIMATED_ZONES` warning in the profile.)
3. **Session A (about 14 min).** *With the cue track:* start the track; during its spoken
   introduction (about 30 s) press `r` to start recording, then follow the announcements, starting
   each action at the high tone and stopping at the low tone. *Without it:* start recording, start the
   stopwatch **at the same moment**, and read each cue from `SESSION_SCRIPT.md` at the time shown;
   the participant holds each action until the next cue. The first cue is the **sync cue**: hold a look at the right mirror for 3 s. The
   analysis uses it to line the labels up with the recording automatically.
4. **Break** (3–5 min).
5. **Session B:** repeat step 3 with the same script.
6. Stop recording. Note anything that went off-script (a sneeze, a missed cue, a phone call) with its
   stopwatch time.

Why the long gaps: PERCLOS uses a 60-second window, and a CRITICAL alert only clears once the
decision has returned to normal. Every event that closes the eyes is therefore followed by 65 s of
normal driving, and a yawn by 40 s, so each event is measured independently.

## 5. Labelling and folder layout

For each recorded session:

1. Before the participant leaves, run `.\.venv311\Scripts\python.exe scripts/study_session.py P01 A`. It
   checks the newest launcher recording (participant id, calibration, sync cue, length, frame rate),
   moves it to the folder below and adds [`labels_template.csv`](labels_template.csv) as `labels.csv`.
   For a browser export, make the folder and copy the template by hand. The template holds the
   script times; with the sync cue, these need no shifting.
2. Correct any row that did not happen as scripted. If a cue was given late, move that row; if
   something unscripted happened, cover that time with an `EXCLUDE` row. For Python recordings,
   check doubtful moments against `stream.mp4`.
3. Do not change labels to match what the system did. Labels describe what the participant did.

| Label | Meaning | Scored as |
|---|---|---|
| `NORMAL_DRIVING` | Looking at the road, blinking naturally | Negative (alerts = false alarms) |
| `MIRROR_CHECK` | Normal mirror glance | Negative |
| `DASHBOARD_GLANCE` | Normal speedometer glance | Negative |
| `TALKING` | Talking continuously | Negative |
| `EYE_CLOSURE` | Deliberate closure of both eyes (length from the times) | Positive |
| `HEAD_NOD` | Slow nod down with eyes closed | Positive |
| `LOOK_AWAY` | Looking down/away from the road for about 5 s | Positive |
| `YAWN` | Yawn | Positive |
| `SYNC_RIGHT_MIRROR` | The sync cue | Ignored |
| `EXCLUDE` | Anything off-script | Ignored |

Folder layout (the `data/` folder is git-ignored, so recordings never reach GitHub):

```
data/evaluation/main_study/
  P01/
    session_A/   telemetry.csv  stream.mp4  labels.csv
    session_B/   telemetry.csv  stream.mp4  labels.csv
  P02/
    session_A/   browser_export.jsonl  labels.csv
    ...
```

The one-person pilot (`P00`) stays in `data/evaluation/study/`, so it is not mixed into the results.

The first folder level is the participant id. Extra conditions can be separate session folders
(for example `P03/session_A_sunglasses`).

## 6. Running the analysis

From `frontend/`:

```powershell
npm run evaluate -- --study ../data/evaluation/main_study --out ../data/evaluation/results_main_study --sweep
```

Outputs in `data/evaluation/results_main_study/`:

| File | Content |
|---|---|
| `report.md` | All tables for the report: main results, closure detection by duration, alert delay, false-alarm causes, per-participant results, and the G11 threshold sweep |
| `summary.csv` | One row per configuration (for charts) |
| `events.csv` | Every labelled event with its outcome and delay |
| `false_alarms.csv` | Every false alarm with the rule that caused it |

To check the tooling without real data: `npm run evaluate -- --synthetic-demo --sweep`. That report
is stamped **SYNTHETIC DEMO — NOT EVIDENCE** and must never be quoted as a result.

## 7. Metrics

All scoring uses the alert level the driver actually experiences (the managed alert state), at two
levels: **≥ ATTENTION** (any prompt) and **≥ WARNING** (a warning or critical alarm).

- **Detection rate:** share of positive events where the alert reaches the level between 0.5 s
  before the labelled start and 2 s after the labelled end. Events that start while the alert is
  already at that level are counted as *pre-alerted* and left out of the rate (the report lists
  how many). Rates come with Wilson 95 % confidence intervals.
- **Alert delay:** time from the labelled event start to the first frame at the level (median and
  90th percentile).
- **False alarms per hour:** alert onsets that begin inside negative segments, divided by the hours
  of negative time. Onsets within 5 s after a positive event are not counted.
- **Closure detection by duration:** eye closures grouped by their nominal length (0.5, 1, 1.5,
  2, 3 s). Under the STANDARD preset, 0.5 s is the ATTENTION limit and 1.5 s the CRITICAL limit, so
  this table shows where each limit actually falls on real recordings.

Configurations compared (G2): personalised thresholds with the RELAXED, STANDARD and HIGH presets,
and a **non-personalised baseline** (fixed EAR 0.20, no P80 line) on the same recordings.
Threshold sweep (G11, `--sweep`): closure threshold ×0.85 to ×1.15, the CRITICAL closure limit from
1000 to 2000 ms, the look-away warning limit from 2.0 to 4.0 s (default 3.5 s), and fixed thresholds
from 0.16 to 0.24. For the look-away limit, compare look-away detection against false alarms during
mirror and dashboard glances to choose the value.

## 8. Frame-rate benchmark (G7)

Run once on the laptop used for the demo and the study, before recording:

1. Build and start the production app from `frontend/` (development mode adds overhead and would
   understate what the laptop can do):
   ```powershell
   npm run build
   ```
   ```powershell
   npm start
   ```
2. Plug the laptop in, close other heavy apps, stop the Python launcher and the Live Monitor.
3. Sign in, open **Engineering & Viva → Frame-Rate Benchmark** (`/dashboard/fps-benchmark`), start the
   camera, sit in view and start the benchmark. Keep the tab visible for the whole run (about 1.5 min).
4. Download the report (.md and .json) and keep it with the study results.

It runs the real Browser AI engine at 12, 15, 20 and 24 FPS and reports the achieved rate, the time
per frame, how busy the page gets and whether the screen stays smooth, with a recommended rate. It
changes no setting: the default (12 FPS) is changed in code only after reviewing the result, and
before the study recordings so that the study measures the final setting.

The engine starts frames on screen refreshes, so on a 60 Hz screen a requested 24 FPS is delivered as
20 FPS. The report marks such rows as *scheduler-limited*.

## 9. How the replay works (for the method section)

Each recording stores per-frame features: EAR for each eye, head pose, MAR, the pose zone and the
active thresholds. `frontend/scripts/evaluation/replay.ts` feeds these frame by frame through the
same TypeScript classes the live Browser AI engine uses: binocular closure with the reopen
threshold, blink kinematics, P80 PERCLOS, yawn detection, confidence, temporal analysis, decision
rules and alert management. This lets every configuration be compared on identical input. The
landmark stage itself is not re-run, so landmark errors stay as recorded, and configurations can
only change what happens after it.

## 10. Optional: public datasets

YawDD (yawning vs. talking) and UTA-RLDD (real drowsiness, self-reported) add outside evidence.
Both are video datasets with their own licences and request forms: request them yourself, keep
them under `data/external/` (git-ignored) and never commit videos or derived telemetry.

`scripts/run_video_eval.py` runs the real Python engine (`LocalMonitoringService`: frame quality,
MediaPipe Face Landmarker, feature extraction, decision engine, alert manager) on video files and
writes a study folder that `evaluate-study.ts` scores unchanged:

```
<out>/<participant>/<clip>/telemetry.jsonl     same rows as the desktop launcher's recorder
<out>/<participant>/<clip>/labels.csv          from the dataset's own labels or your annotations
<out>/<participant>/<clip>/run_manifest.json   source hash, settings, calibration, git commit
<out>/<participant>/_profiles/<participant>.json
```

```powershell
.\.venv311\Scripts\python.exe scripts/run_video_eval.py --dataset uta-rldd --root data/external/UTA-RLDD --out data/evaluation/datasets/uta_rldd --workers 4
.\.venv311\Scripts\python.exe scripts/run_video_eval.py --dataset yawdd --root data/external/YawDD --out data/evaluation/datasets/yawdd --annotations data/external/yawdd_annotations.csv
cd frontend; npx tsx scripts/evaluate-study.ts --study ../data/evaluation/datasets/uta_rldd --out ../data/evaluation/results_uta_rldd
```

Score each dataset separately (one `--study` folder each) so the reports don't mix.

**How it works**

- **Time** comes from the video (decoder position, else frame index / fps), starting at 0 and kept
  strictly increasing. The wall clock is never used, so a run gives the same telemetry with or
  without the preview. Frames are processed at `--sample-fps` (default 15, close to live rates)
  and downscaled to `--max-width` (default 960).
- **Calibration.** Public videos have no guided four-zone calibration. Each participant is
  calibrated with the existing CENTER-only plan (20 s of steady straight-ahead collection) at the
  start of their alert / normal clip. That span is labelled `EXCLUDE`, and the participant's
  other clips reuse the saved profile. If calibration doesn't finish within
  `--calibration-window` (60 s) the clip runs uncalibrated; the manifest records why, and only the
  fixed-threshold rows in the report are meaningful for it.
- **Isolation.** No audio, no alert-event log, no CNN shadow worker. Your real profile store is
  never touched. Only processed telemetry is written: no frames, no landmarks.
- **Labels.**
  - *UTA-RLDD:* the `0`, `5` and `10` videos become `ALERT_STATE`, `LOW_VIGILANCE` and
    `DROWSY_STATE` for the whole video. These are *state* labels, scored in the report's
    "Real drowsiness — state level" section: alerts per hour, time at alert, time to first
    alert, and a within-participant check of whether the drowsy video alerts more than the alert one.
  - *YawDD mirror:* `*-Normal` becomes `NORMAL_DRIVING` and `*-Talking` becomes `TALKING` (the
    false alarms from speech). YawDD has no yawn times, so `*-Yawning` and the dash clips are only
    scored from a human annotation file (`video,start_s,end_s,label[,note]`, seconds from the first
    frame); time you don't annotate is `EXCLUDE`. Without annotations those clips get
    `labels.todo.csv`, which the analysis ignores. Never generate yawn labels from the system's
    own MAR output.
  - Short YawDD Normal clips can be used up entirely by the 20 s calibration window, leaving no
    `NORMAL_DRIVING` time. The Talking clips still provide the false-alarm measurement.
- **Engine output vs. replay.** Because these recordings carry the Python engine's own alert
  states, the report adds an "Engine output as recorded" row (the Python engine's actual
  decisions) and a table of how often it agrees, frame by frame, with the Browser AI replay of the
  same features.
- **Assumptions to check per dataset:** `--mirrored` if the videos are selfie-mirrored (this swaps
  left and right yaw); YawDD mirror clips use the `angled` mount, dash clips and UTA-RLDD use
  `webcam`. YawDD participant ids come from file names; check that they match the dataset's
  subject list before reporting per-participant figures.

**Watching a run.** `--preview` shows the same HUD as the webcam launcher (landmarks, EAR,
thresholds, head pose, MAR, PERCLOS, alert state, calibration progress), plus a strip with the
video position. `--realtime` plays at the video's own speed. Keys: space pauses, q / Esc stops
(the run is marked incomplete), and d / w / e / p toggle the HUD view, mesh, eye contours and
positioning guide. Preview runs one video at a time.

```powershell
.\.venv311\Scripts\python.exe scripts/run_video_eval.py --video clip.mp4 --out data/evaluation/video/clip --calibrate --label NORMAL_DRIVING --preview --realtime
```

Status: the runner, labels and report path are covered by tests, using generated videos and a
scripted face (`backend/tests/test_video_eval_runner.py`, `frontend/__tests__/evaluation-study.test.ts`).
Run one real clip from each dataset with `--preview` before relying on the numbers.

## 11. What to put in the report

- The main results table, the closure-by-duration table and the false-alarm rate, with confidence
  intervals and the number of participants and hours.
- The personalised vs. fixed-threshold comparison (the core claim of personalised calibration).
- The G11 sweep as a sensitivity figure, used to justify the default thresholds.
- The limitations from section 1, stated plainly.
