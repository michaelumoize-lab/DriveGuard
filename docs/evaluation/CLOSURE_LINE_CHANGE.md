# Change record: "eyes closed" line lowered by 15 %

**Status:** active
**Applied:** 30 December 2026
**Why:** to stop slightly narrowed eyes counting as closed. See [the finding](FALSE_ALARM_FINDINGS.md).

## The setting

One number, written once in each engine. Both must always hold the same value.

| Engine | File | Setting |
|---|---|---|
| Python (local monitoring, desktop launchers) | `backend/app/features/profile_validation.py` | `CLOSURE_LINE_SCALE: float = 0.85` |
| Browser | `frontend/lib/ai/pdbp-calibration.ts` | `export const CLOSURE_LINE_SCALE: number = 0.85;` |

`0.85` is the new line, 15 % lower. `1.0` is the original line. `0.90` is the more cautious 10 % option.

## How to undo it

1. Change `0.85` to `1.0` in both `CLOSURE_LINE_SCALE` lines above. Leave `KNOWN_CLOSURE_LINE_SCALES` alone.
2. Restart the launcher, the local backend and the web app. A deployed web app changes only when it is
   deployed again.
3. From the project folder, check that both engines agree:

   ```powershell
   .\.venv311\Scripts\python.exe scripts/validation/cross_language_parity_harness.py
   ```

   ```powershell
   cd frontend; npx tsx scripts/verify-parity-harness.ts; cd ..
   ```

4. Change **Status** at the top of this file to "undone", with the date and what you noticed.

Nobody has to recalibrate, for the change or for the undo. Both engines work the line out again from the
saved eye measurements each time. The tests follow the setting, so they need no edits.

For any value other than `1.0` or `0.85`, also add it to `KNOWN_CLOSURE_LINE_SCALES` in the Python file, so
profiles saved with it can still be loaded later.

## When to undo it

Undo it, or try `0.90`, if any of these happens:

- Your eyes are clearly shut for 2 seconds and no alarm comes.
- Heavy, half-closed eyes no longer raise anything where they did before.
- Alarms for real closures arrive noticeably later.

Test only while parked or at a desk, never while driving.

## What changed

The original line is `c0 = clip(min(0.76 · median, median − 2.3 · MAD), 0.12, 0.22)`.

| | Before | Now |
|---|---|---|
| Closed line `c` | `c0` | `max(0.12, 0.85 · c0)` |
| Open-again line `r` | `r0 = min(0.30, max(c0 + 0.025, min(0.82 · median, median − 0.015)))` | `c + (r0 − c0)`: same gap as before |
| Example, normal eye opening 0.208 | closed below 0.158 | closed below 0.134 |

Related effects:

- **Saved profiles.** The Python engine rejects a profile whose stored line does not match the formula. It now
  accepts a line written with either setting, so old and new profiles both load.
- **Calibration fit check.** It still compares against the original line, so its advice is unchanged. Tied to
  the new line, it would have stopped marking the four badly fitting recordings it marks today.
- **Calibration page.** It may show the old line for a saved profile until the next calibration. This is
  display only.
- **Small eyes.** The line cannot go below 0.12, so drivers with a normal opening under about 0.185 get less
  than the full 15 %. Calibrations with an opening from 0.160 to 0.167, rejected before, are now accepted.
- **Not changed:** alert timers, PERCLOS thresholds, head, yawn and look-away rules.

## Evidence at the time of the change

Replay of existing recordings, STANDARD preset. The line was chosen on these same recordings, so this is not
an accuracy result and must not be quoted as one.

| | Before | After |
|---|---|---|
| Pilot, false alarms (ATTENTION or higher) | 27 | 2 |
| Pilot, false alarms (WARNING or higher) | 4 | 0 |
| Pilot, scripted eye closures caught | 10 of 10 | 10 of 10 |
| Pilot, median delay to ATTENTION | 0.47 s | 0.51 s |
| YawDD, false alarms (ATTENTION or higher) | 18 | 9 |
| YawDD, false alarms (WARNING or higher) | 5 | 2 |

Not yet tested with a live camera or on new recordings.

## For the study

- Keep the setting the same for every participant. Recordings made with different values are hard to combine.
- Recordings store the line that was active. For recordings made after this change, `x0.85` in the sweep means
  15 % below the **new** line, and `x1.00` is the new line itself.
