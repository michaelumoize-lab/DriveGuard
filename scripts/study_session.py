"""
Check a finished study recording and file it into the study folder.

Run it after every session, while the participant is still there, so a bad recording can be repeated
(docs/evaluation/EVALUATION_PROTOCOL.md, printable sheets in docs/evaluation/kit/).

It takes the newest folder in ``data/recordings/``, checks it, then moves it to
``data/evaluation/main_study/<participant>/session_<A|B>/`` and adds the label template as
``labels.csv``. A recording that fails a check is left where it is. Nothing is overwritten or deleted.

Usage
-----
    .\\.venv311\\Scripts\\python.exe scripts/study_session.py P01 A
    .\\.venv311\\Scripts\\python.exe scripts/study_session.py P01 A --check-only
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.app.services.profile_store import profile_store
from scripts.make_cue_track import DEFAULT_LABELS, Segment, load_segments

RECORDINGS_DIR = REPO_ROOT / "data" / "recordings"
STUDY_DIR = REPO_ROOT / "data" / "evaluation" / "main_study"

# Same rule as computeSync() in frontend/scripts/evaluation/labels.ts.
SYNC_MIN_HOLD_S = 1.5
# The cue track asks for `r` about 24 s before the sync cue; a later first hold is probably not the cue.
MAX_SYNC_OFFSET_S = 45.0
# Pilot sessions ran at 14.4 and 6.8 FPS; short closures are poorly measured at the lower rate.
MIN_FPS = 10.0
# Both engines treat a longer gap as a camera freeze and restart their timers.
FREEZE_GAP_MS = 1500.0
MIN_FACE_SHARE = 0.95
GLANCE_MARGIN_S = 1.0
MIN_GLANCES_SEEN = 4


@dataclass
class CheckResult:
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)


def newest_recording(root: Path) -> Path:
    found = [p.parent for p in root.glob("*/session_metadata.json")]
    if not found:
        raise SystemExit(f"No recording found in {root}. Was 'r' pressed to start and again to stop?")
    return max(found, key=lambda p: (p / "session_metadata.json").stat().st_mtime)


def load_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_sync_offset(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Seconds from the first frame to the first right-mirror hold of at least SYNC_MIN_HOLD_S."""
    t0 = rows[0]["timestamp_ms"]
    run_start: Optional[float] = None
    for row in rows:
        t = (row["timestamp_ms"] - t0) / 1000.0
        if row.get("face_detected") and row.get("pose_zone") == "RIGHT_MIRROR":
            if run_start is None:
                run_start = t
            if t - run_start >= SYNC_MIN_HOLD_S:
                return run_start
        else:
            run_start = None
    return None


def count_mirror_glances(
    rows: Sequence[Dict[str, Any]], segments: Sequence[Segment], offset_s: float
) -> tuple[int, int]:
    """(scripted mirror glances where the head reached the expected mirror zone, scripted glances)."""
    t0 = rows[0]["timestamp_ms"]
    seen = total = 0
    for seg in segments:
        if seg.label != "MIRROR_CHECK":
            continue
        zone = "LEFT_MIRROR" if seg.note.startswith("left") else "RIGHT_MIRROR"
        lo, hi = seg.start_s + offset_s - GLANCE_MARGIN_S, seg.end_s + offset_s + GLANCE_MARGIN_S
        total += 1
        seen += any(lo <= (r["timestamp_ms"] - t0) / 1000.0 <= hi and r.get("pose_zone") == zone for r in rows)
    return seen, total


def check_recording(
    rows: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    participant: str,
    segments: Sequence[Segment],
    profile: Any = None,
) -> CheckResult:
    """Check one recording. Failures make it unusable for the analysis; warnings need a judgement."""
    result = CheckResult()
    if len(rows) < 2:
        result.failures.append("The recording is empty.")
        return result

    if meta.get("driver_id") != participant:
        result.failures.append(
            f"Recorded as '{meta.get('driver_id')}', not '{participant}', so it may have used another person's "
            f"calibration. Restart the launcher with --driver-id {participant} and calibrate."
        )

    times = [float(r["timestamp_ms"]) for r in rows]
    duration_s = (times[-1] - times[0]) / 1000.0
    fps = (len(rows) - 1) / duration_s if duration_s > 0 else 0.0
    result.facts.append(f"Length {duration_s / 60:.1f} min, {fps:.1f} frames per second")
    if fps < MIN_FPS:
        result.warnings.append(
            f"Slow recording ({fps:.1f} FPS, want {MIN_FPS:.0f} or more). Plug in the laptop and close other apps."
        )
    freezes = sum(b - a > FREEZE_GAP_MS for a, b in zip(times, times[1:]))
    if freezes:
        result.warnings.append(f"The camera froze {freezes} time(s) for over {FREEZE_GAP_MS / 1000:.1f} s.")

    face_share = sum(bool(r.get("face_detected")) for r in rows) / len(rows)
    result.facts.append(f"Face visible in {face_share:.1%} of frames")
    if face_share < MIN_FACE_SHARE:
        result.warnings.append("The face was often lost. Check the camera position and lighting.")

    if any(r.get("face_detected") and not float(r.get("ear_closure_threshold") or 0) > 0 for r in rows):
        result.failures.append("Part of the recording was not calibrated. Calibrate with 'c' before pressing 'r'.")
    if any(r.get("calibration_fit_status") == "MISMATCH" for r in rows):
        result.warnings.append("DriveGuard said the calibration may not fit. Recalibrate before the next session.")
    estimated = [zone for zone, base in (getattr(profile, "zone_baselines", None) or {}).items() if _is_estimated(base)]
    if estimated:
        result.failures.append(f"Calibration skipped {', '.join(estimated)}. Recalibrate all four zones.")

    offset = find_sync_offset(rows)
    if offset is None:
        result.failures.append(
            "The sync cue (3 s look at the right mirror) was not found, so labels cannot be aligned."
        )
        return result
    result.facts.append(f"Sync cue found {offset:.1f} s after recording started")
    if offset > MAX_SYNC_OFFSET_S:
        result.failures.append(f"The first right-mirror hold came at {offset:.0f} s, too late to be the sync cue.")
        return result
    missing_s = max(s.end_s for s in segments) + offset - duration_s
    last_action_end_s = max(s.end_s for s in segments if s.label != "NORMAL_DRIVING") + offset
    if duration_s < last_action_end_s:
        result.failures.append(f"The recording stopped {missing_s:.0f} s early, before the last action.")
    elif missing_s > 0:
        result.warnings.append(f"The recording stopped {missing_s:.0f} s early, during the final normal driving.")
    seen, total = count_mirror_glances(rows, segments, offset)
    result.facts.append(f"{seen} of {total} scripted mirror glances seen where expected")
    if seen < min(MIN_GLANCES_SEEN, total):
        result.warnings.append("Few mirror glances match the script. Check the sync against stream.mp4.")
    return result


def _is_estimated(base: Any) -> bool:
    """Zones that calibration skipped are filled in with sample_count 0 (ZoneBaseline.is_estimated)."""
    return int(base["sample_count"] if isinstance(base, dict) else base.sample_count) == 0


def file_recording(source: Path, target: Path, info: Dict[str, Any]) -> None:
    """Move the recording into the study folder with a label file. Never replaces an existing session."""
    if target.exists():
        raise SystemExit(f"{target} already exists. Check the participant number and session letter.")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    shutil.copyfile(DEFAULT_LABELS, target / "labels.csv")
    (target / "study_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def _git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check a study recording and file it into the study folder.")
    ap.add_argument("participant", type=str.upper, help="participant number, e.g. P01")
    ap.add_argument("session", type=str.upper, choices=["A", "B"], help="session letter")
    ap.add_argument("--recording", type=Path, default=None, help="recording folder (default: the newest)")
    ap.add_argument("--study", type=Path, default=STUDY_DIR, help="study folder (keep it under data/)")
    ap.add_argument("--check-only", action="store_true", help="check without moving anything")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"P\d{2}", args.participant):
        ap.error("the participant number must look like P01")

    source = args.recording or newest_recording(RECORDINGS_DIR)
    meta = json.loads((source / "session_metadata.json").read_text(encoding="utf-8"))
    if meta.get("status") != "COMPLETED":
        raise SystemExit(f"{source.name} is still recording or was cut off. Press 'r' to stop it, then try again.")
    target = args.study / args.participant / f"session_{args.session}"
    if not args.check_only and target.exists():
        raise SystemExit(f"{target} already exists. Check the participant number and session letter.")

    result = check_recording(
        load_rows(source / "telemetry.jsonl"),
        meta,
        args.participant,
        load_segments(DEFAULT_LABELS),
        profile_store.get_profile(args.participant),
    )
    print(f"\nRecording: {source.name}")
    for text in result.facts:
        print(f"  [ok]   {text}")
    for text in result.warnings:
        print(f"  [WARN] {text}")
    for text in result.failures:
        print(f"  [FAIL] {text}")

    if result.failures:
        print(f"\nNOT USABLE. Record this session again. The files are still in {source}")
        return 1
    if args.check_only:
        print("\nUSABLE. Nothing was moved (--check-only).")
        return 0
    info = {
        "participant": args.participant,
        "session": args.session,
        "recording": source.name,
        "code_commit": _git_commit(),
        "facts": result.facts,
        "warnings": result.warnings,
    }
    file_recording(source, target, info)
    print(f"\nFILED in {target}")
    print("Correct labels.csv there for anything that went off-script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
