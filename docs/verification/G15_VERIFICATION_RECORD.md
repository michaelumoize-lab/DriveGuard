# DriveGuard — G15 Verification Record

Full verification suite re-run on `main` (`53f720e`) after G1, the G6 / G8 / G9 / L9 quick fixes,
and the 5 post-`2347273` evaluation, limitations, FPS benchmark, and UI truthfulness commits.
Every number below was produced by a command run on **9 December 2026**; the raw output is in
[`G15_logs/`](G15_logs/). Nothing here is taken from an earlier run or from documentation.

## Code under test

| Item | Value |
|---|---|
| Branch | `main` (`origin/main`) |
| Final commit verified | `53f720e` (Merge PR #26 from `feat/evaluation-study` / `0e1764f`) |
| Changes since initial `2347273` run | Five evaluation, documentation, and UI commits merged into `main`: `d5bd5c8` (G2/G11 study protocol, replay scoring, threshold sweep, recorder columns, graceful `analyze:frontend` missing-input error), `a47b3ba` (Merge PR #25), `e403808` (Limitations & Future Work), `60f8215` (look-away sweep + `/dashboard/fps-benchmark`), and `0e1764f` (historical benchmarks UI truthfulness). |
| Previous frozen baseline | `2347273` (`fix/quick-fixes-g6-g8-g9-l9`, product code `62a9896`); diagnostic logs `01`–`01e` from that run are kept for traceability. |

## Environment

From [`00_environment.txt`](G15_logs/00_environment.txt):

| Component | Version |
|---|---|
| OS / hardware | Windows 11 Pro, Intel Core i5-8250U @ 1.60 GHz, 8 GB RAM |
| Python | 3.11.9 (`.venv311`) |
| MediaPipe (Python) / tasks-vision (browser) | 1.2.3 / 1.2.3 |
| OpenCV / NumPy / FastAPI | 5.0.0 / 2.4.6 / 0.162.5 |
| Node.js / Next.js / TypeScript | 22.23.1 / 16.3.0 / 5.9.3 |

## Results

| # | Check | Command | Result | Log |
|---|---|---|---|---|
| 1 | Python backend tests | `.venv311\Scripts\python.exe -m pytest backend/tests` | **742 passed, 7 skipped, 0 failed** (clean checkout of `53f720e`; +3 tests from `test_recording_replay_columns.py`) | [`01f`](G15_logs/01f_pytest_backend_final.txt) |
| 2 | Golden parity, step 1 (Python generates fixtures) | `python scripts/validation/cross_language_parity_harness.py` | Exit 0; regenerated `parity_fixtures.json` is **byte-identical** to the committed file (Python engine is deterministic) | [`02`](G15_logs/02_parity_python_generate.txt) |
| 3 | Golden parity, step 2 (TypeScript replays fixtures) | `tsx scripts/verify-parity-harness.ts` | **6,030 / 6,030 assertions passed** | [`03`](G15_logs/03_parity_typescript_verify.txt) |
| 4 | Frontend regression suites (15 suites) | `npm test` | **178 / 178 passed**, exit 0 | [`04`](G15_logs/04_frontend_npm_test.txt) |
| 5 | Typecheck | `tsc --noEmit` | Exit 0, no errors | [`07`](G15_logs/07_tsc_noemit.txt) |
| 6 | Production build | `npm run build` | Exit 0; compiled, **26/26** pages generated (includes `/dashboard/fps-benchmark`) | [`08`](G15_logs/08_next_build.txt) |
| 7 | Python recording analyzer | `python scripts/analyze_recording.py` | **Not run on data: no recorded sessions exist.** Exits cleanly with `[ERROR] No valid recording session found to analyze.` (exit 1). Its unit tests (`test_analyze_recording.py`, `test_recording_replay_columns.py`) pass in check 1. | [`05`](G15_logs/05_python_analyzer_no_input.txt) |
| 8 | Browser recording analyzer | `npm run analyze:frontend` | **Not run on data: no recorded sessions exist.** Exits cleanly with `[ERROR] Recordings directory not found` and usage instructions (exit 1; unhandled stack trace fixed in `d5bd5c8`). | [`06`](G15_logs/06_frontend_analyzer_no_input.txt) |

### Frontend suite breakdown (check 4)

| Suite | Passed |
|---|---|
| Web Audio engine | 19 / 19 |
| Camera / MediaDevices | 20 / 20 |
| Security & telemetry contracts | 7 / 7 |
| Browser AI parity unit tests | 50 / 50 |
| Phase 0 contracts | 6 / 6 |
| Phase 1 browser safety | 8 / 8 |
| Phase 3 browser independence | 9 / 9 |
| Phase 4C dual-engine handoff | 3 / 3 |
| Phase 5 UI truthfulness | 8 / 8 |
| Phase 6 performance & security | 6 / 6 |
| Live-testing fixes | 10 / 10 |
| G1 Python-parity port | 11 / 11 |
| Quick fixes (G6 / G8 / G9 / L9) | 6 / 6 |
| Evaluation study tooling (G2 / G11) | 9 / 9 |
| Browser FPS benchmark (G7) | 6 / 6 |
| **Total** | **178 / 178** |

The `npm test` chain also re-runs the golden parity replay (6,030 / 6,030).

### Parity tolerances (check 3)

| Quantity | Largest Python vs. TypeScript difference | Limit |
|---|---|---|
| EAR | 4.7 × 10⁻⁷ | ≤ 1 × 10⁻⁴ |
| MAR | 4.5 × 10⁻⁷ | ≤ 1 × 10⁻⁴ |
| Euler angles (head pose) | **0.81°** | ≤ 1.0° |

The head-pose difference is within tolerance but uses about 80 % of the margin. Any future change
to the pose code should be checked against this limit.

The seven skipped backend tests in a clean `53f720e` checkout (`6` in `test_dataset_preparation_phase_b1_2.py`
and `1` in `test_eye_cnn_phase_a.py::test_4_real_labelled_dataset_accuracy`) require gitignored CNN dataset
files (`data/evaluation/` and `backend/datasets/`) that are not committed. All seven belong to the retired
research CNN pipeline, not to the live engine.

## Test reliability fixes found during the initial G15 run (`62a9896` → `2347273`)

The first full backend run on `62a9896` had **1 failure out of 746** tests; a second run had a
different single failure. Both were timing-sensitive tests that wait a fixed time for a
background thread, not defects in the product code:

| Test | What happened | Evidence | Fix |
|---|---|---|---|
| `test_camera_subsystem.py::test_opencv_camera_read_exception_disconnects` | Waits a fixed 0.4 s for 30 failed camera reads (≥ 10 ms apart). With Windows timer granularity (~15.6 ms) that takes ~0.47 s. | Failed **4 / 10** runs in isolation ([`01b`](G15_logs/01b_flaky_camera_test_x10.txt)); **10 / 10** after the fix ([`01c`](G15_logs/01c_camera_test_fixed_x10.txt)) | Poll for the disconnect with a 3 s deadline (`c804ee1`) |
| `test_audio_safety_fixes.py::test_fix7_siren_loops_while_critical` | Expects ≥ 5 siren repeats in a fixed 0.5 s; under full-suite load it got 4. | **10 / 10** in isolation ([`01e`](G15_logs/01e_siren_test_x10.txt)); failed only in the full suite ([`01d`](G15_logs/01d_pytest_backend_rerun.txt)) | Poll for the repeats with a 3 s deadline (`2347273`) |

The assertions are unchanged: the camera must still disconnect, and the siren must still loop at
least 5 times. Only the waiting is more tolerant. The run before the fixes is kept in
[`01_pytest_backend.txt`](G15_logs/01_pytest_backend.txt) (739 passed, 1 failed).

## What this verification does not cover

- **Real recordings.** Neither recording analyzer has been run on a real driving or camera
  session, because none are on disk. That data comes from the G2 evaluation study.
- **Live camera behaviour.** All checks are automated and synthetic. A live-webcam smoke test
  of Browser AI calibration and monitoring is still to be done by hand.
- **Detection accuracy.** Passing tests and parity show the two engines are consistent and that
  the rules behave as specified. They do not measure false-alarm rate, detection rate or
  latency on real drivers (G2 / G11).
