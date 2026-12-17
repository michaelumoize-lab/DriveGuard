# DriveGuard — Convenience Launchers

This directory contains one-click executable shortcuts to launch DriveGuard subsystems without needing to type long commands manually.

> **Note:** `01_run_phone_camera.*` and `02_run_laptop_webcam.bat` are standalone camera test tools (`scripts/run_camera_test.py`) that write optional local `.jsonl`/MP4 recordings—not syncable dashboard sessions. Local Python AI and its outbox sync require running the dashboard on `localhost` alongside the FastAPI server (`127.0.0.1:8000`); the deployed site uses the Browser engine.

You can run them in **two ways**:
1. **Double-click** any `.bat` file directly in Windows File Explorer.
2. **Execute from terminal** (PowerShell or Command Prompt).

---

## Available Launchers

| File | What It Runs | Shortcut Purpose |
| :--- | :--- | :--- |
| `01_run_phone_camera.bat` | `python scripts/run_camera_test.py --url <phone_url>` | Streams live video from your Android/iPhone |
| `02_run_laptop_webcam.bat` | `python scripts/run_camera_test.py --device 0` | Streams from built-in HP EliteBook webcam |
| `03_run_unit_tests.bat` | `pytest -v` | Runs the full automated verification test suite |
| `04_probe_cameras.bat` | `python scripts/run_camera_test.py --probe` | Probes and lists all local video capture indices |
| `05_sync_to_school_repo.bat` | `scripts/sync_to_school_hg.ps1`, then `hg push` | Copies new GitHub `main` commits into the school Mercurial repo; asks before copying and before pushing |

---

## Configuring the Phone Camera Stream URL

`01_run_phone_camera.bat` and `01_run_phone_camera.ps1` provide an interactive menu with presets:

- **Option [1]**: `http://192.168.0.135:4747/video` (DroidCam / Port 4747)
- **Option [2]**: `http://192.168.0.103:8080/video` (IP Webcam / Port 8080)
- **Option [3]**: Custom URL (manually entered)

URL resolution priority:
1. **Interactive Prompt**: When double-clicking the batch file, choose `1`, `2`, or `3` (or press **ENTER** to accept the default / last-selected source). You can also type or paste any custom URL directly.
2. **CLI Parameter**: Pass `1`, `2`, or the full URL directly when running from command line:
   ```cmd
   launchers\01_run_phone_camera.bat 1
   launchers\01_run_phone_camera.bat 2
   launchers\01_run_phone_camera.bat http://192.168.1.50:8080/video
   ```
3. **Environment Variable**: Set `DRIVEGUARD_PHONE_URL`:
   ```cmd
   set DRIVEGUARD_PHONE_URL=http://192.168.1.50:8080/video
   ```
4. **Configuration File**: Saved in `launchers/phone_url.txt` after every selection.

### Phone over USB (Android)

Steadier than Wi-Fi and charges the phone. One-time setup: turn on **USB debugging** on the phone
(Developer options), install Google's Android SDK Platform-Tools (`adb`), plug in and allow the
prompt. Then start DroidCam / IP Webcam on the phone and use a `127.0.0.1` URL:

```cmd
launchers\01_run_phone_camera.bat http://127.0.0.1:8080/video
```

For a `127.0.0.1` / `localhost` URL, `01_run_phone_camera.bat` renews the adb port forward
(`adb forward tcp:<port> tcp:<port>`) on every run, because the forward is lost whenever the phone
reconnects. It finds `adb` via `DRIVEGUARD_ADB`, `PATH`, `C:\platform-tools` or the Android SDK
folder, and only warns (`[USB] ...`) if adb or the phone is missing. The `.ps1` launcher does not
do this yet.

---

## Detailed and Driver Views

Both camera launchers open in the full-window **detailed view**. Pick another view at start with
`--layout`:

```cmd
02_run_laptop_webcam.bat --layout driver
02_run_laptop_webcam.bat --layout overlay
01_run_phone_camera.bat 1 --layout driver
```

- **Detailed view** (`dashboard`): the camera in the centre with the driver status, PERCLOS gauge,
  a live 30-second EAR trace, the alert timers (eyes closed / off-road / head down), head pose,
  blink and yawn statistics, a session timeline, time in each alert state and recent alerts around it.
  **`d`** swaps the bottom row for diagnostics.
- **Driver view** (`driver`): a large camera with only the state, a short plain-English cause and four
  gauges (PERCLOS, eyes closed, off-road, head down) filling toward their limits. The gauge behind
  the current alert lights up; the engine's full reason stays in the footer.

Limits shown come from the running engine and follow the sensitivity preset (and the longer
mirror-zone off-road limit). Press **`l`** to cycle detailed -> driver -> overlay and **`h`** for the
list of every key. Both views are drawn at the window's own pixel size, so text stays sharp at any
window size or display scaling. The same flag works for the video-file preview
(`scripts/run_video_eval.py ... --preview --layout driver`), which still opens in the overlay by default.

---

## Keyboard Controls While Previewing

The window opens on a **READY** screen showing the live camera, so you can frame the shot and start a
screen recorder first. Nothing is measured until you start: no session time, alerts or statistics.

- **`SPACE`** : Start monitoring, then pause / resume. Pausing returns to the camera screen (PAUSED,
  with the session time so far) and silences any alarm. The session clock and totals leave out paused
  time, and the alert logic starts fresh on resume, so a long pause cannot raise a false alert.
  Finish or cancel calibration before pausing. Start at once with `--autostart` (headless runs
  always do).
- **`l`** : Switch view (detailed -> driver -> overlay).
- **`h`** : Show / hide the list of every key (detailed and driver views).
- **`t`** : Test the alert sounds while parked: attention, warning, critical and the camera tone.
  Needs audio on (**`a`**); a real alert always cuts in.
- **`m`** : Toggle horizontal mirror flip on/off live in real time.
- **`s`** : Save a diagnostic snapshot PNG to disk.
- **`r`** : Start / stop session recording (MP4 video + CSV/JSONL telemetry in `data/recordings/`). Recording is **off by default**; you can also start it at launch with `--record` (e.g. `02_run_laptop_webcam.bat --record`).
- **`q`** or **`ESC`** : Exit cleanly and print performance summary.

## Alert Sounds

Beeps only, no speech: a spoken phrase could still be playing after the driver was already back to
normal. One tone family; urgency rises through rhythm and pitch, not just volume. The screen shows
the reason.

| Level | Tone |
| --- | --- |
| Attention | soft rising two-note chime |
| Warning | three firm beeps |
| Critical | alternating high alarm, looped until the driver recovers (still sounds when muted) |
| Camera can't see you / poor view | two falling low tones |

Recovery is silent: the alarm stopping is the cue. Regenerate the tones with
`.venv311\Scripts\python.exe scripts/generate_audio_assets.py` (Windows). That script also renders
short Zira phrases per alert reason; they stay on disk for `AudioWarningEngine(voice_enabled=True)`,
but the live monitor does not play them. The browser engine keeps its own Web Audio tones.
