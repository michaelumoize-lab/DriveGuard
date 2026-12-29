# False alarms: finding and proposed fix

**Status:** approved and applied on 30 December 2026. What changed and how to undo it:
[change record](CLOSURE_LINE_CHANGE.md).
**Date:** 24 December 2026
**Data:** pilot (one person, two sessions, 26.0 minutes of scored normal driving) and 20 calibrated YawDD
clips (10 people, 6.6 minutes).

## The problem

DriveGuard counts slightly narrowed eyes as closed. The personal "eyes closed" line sits too near the
driver's normal eye opening, so a small squint or a tilted head can cross it. After 0.5 s below the line,
the `EXTENDED_CLOSURE` rule raises ATTENTION. After 1.5 s, `SUSTAINED_EYE_CLOSURE` raises CRITICAL.

The 0.5 s timer is not the main cause. Making it longer leaves the false WARNING and CRITICAL alarms in
place.

## Evidence

Eye opening is measured as EAR (eye aspect ratio). Lower means more closed.

| Pilot measurement | EAR |
|---|---|
| Normal open eyes | about 0.21 |
| Closed line (76 % of normal) | about 0.16 |
| Lowest point in the scripted eye closures | 0.01 to 0.06 |

- The pilot gave 27 false alarms at ATTENTION or higher. Four of them were WARNING or higher.
- In 19 of the 27, EAR was below 0.11 for less than 0.2 s, or never. Both CRITICAL alarms are in this group.
- The other 8 look like real blinks or closures. Some may be correct alerts during time labelled as normal
  driving.
- Session A caused 20 of the 27. Its open-eye EAR fell from 0.215 to 0.195 while the head pitch rose by
  about 14 degrees, which brought normal eyes closer to the line. The tilt is a likely cause, not a proven one.
- At least four stretches of session A marked `EXCLUDE` ("participant error") show the same narrowed-eye
  pattern. The 27 may therefore be too low.

## Fixes compared

Each option was replayed on the recordings with the STANDARD preset. "Line lower" moves both the closed
line and the "open again" line down together and keeps the gap between them.

| Change | Pilot false alarms | WARNING or higher | Scripted closures caught | YawDD false alarms | YawDD WARNING or higher |
|---|---|---|---|---|---|
| Current | 27 | 4 | 10/10 | 18 | 5 |
| Timer 0.5 s to 0.8 s | 11 | 4 | 9/10 | 13 | 5 |
| Line 10 % lower | 3 | 0 | 10/10 | 15 | 4 |
| **Line 15 % lower** | **2** | **0** | **10/10** | **9** | **2** |
| Line 20 % lower | 2 | 0 | 9/10 | 10 | 1 |
| Closed line only, to 65 % of normal | 3 | 0 | 10/10 | 17 | 2 |

With the original script labels (nothing excluded or retimed), session A goes from 35 false alarms to 10
when the line is 15 % lower.

## Proposal

Lower the closed line by 15 %, from 76 % to about 65 % of normal eye opening, and move the "open again"
line down with it.

In the pilot, the median alert delay rose from 0.47 s to 0.51 s for ATTENTION and from 1.48 s to 1.50 s for
WARNING. Detection of nods, look-aways and yawns did not get worse.

### What would change

| Place | Change |
|---|---|
| `backend/app/features/profile_validation.py` | `compute_closure_threshold` and the reopen formula in `compute_zone_thresholds` |
| `frontend/lib/ai/pdbp-calibration.ts` | The same formulas in `computeZoneThresholds` |
| Tests with the 0.76 value written in | New expected values |
| `docs/02_mathematical_and_algorithmic_spec.md` | The new formula. Line 67 also needs correcting: it gives a different formula from the code. |
| Calibration fit check | Its "too close" limit is set relative to the closed line, so it must be checked again |

Then run the parity check, all tests and the production build. (When applied, recalibration turned out not to
be needed: both engines work the line out from the saved eye measurements.)

## Risks and limits

- **Little data.** The value was chosen on the same recordings it was tested on. "27 to 2" is not a result
  and must not be quoted as one. The 10-person study has to confirm it.
- **Half-closed, drowsy eyes** would trigger the closure alerts less often. PERCLOS uses its own lower line,
  which stays the same.
- **Close to the edge.** At 20 % lower, one of the 10 scripted closures was missed. Lowering by 10 % is the
  more cautious choice.
- **Small eyes gain less.** The closed line cannot go below EAR 0.12, so drivers with a normal EAR under
  about 0.185 would not get the full change.
- **Replay only.** The fix has not been tried with a live camera.

## Decision

- [x] Lower the line by 15 % (recommended)
- [ ] Lower the line by 10 %
- [ ] Record a P99 rehearsal first and test the fix on it
- [ ] Leave it as it is

Decide before recording the first participant. Changing the line partway through the study would make the
recordings hard to combine.

## Checking the numbers

From `frontend/`:

```powershell
npm run evaluate -- --study ../data/evaluation/study --out ../data/evaluation/results_line_check --sweep
```

In the report's sweep table, `x0.90` and `x0.85` are the "10 % lower" and "15 % lower" rows. The timer, 20 %
and "closed line only" rows came from a temporary script that is not in the project.
