"""
DriveGuard — Offline video-file runner for the Python engine.

Runs the real MediaPipe + Python pipeline (LocalMonitoringService, as used by the live desktop
launchers) on video files and writes telemetry that frontend/scripts/evaluate-study.ts scores
directly. Read docs/evaluation/EVALUATION_PROTOCOL.md section 10 first.

Single video (optionally with the live HUD, exactly as the webcam launcher shows it):
  .\\.venv311\\Scripts\\python.exe scripts/run_video_eval.py --video clip.mp4 --out data/evaluation/video/clip --calibrate --preview --realtime
  .\\.venv311\\Scripts\\python.exe scripts/run_video_eval.py --video clip.mp4 --out <dir> --label TALKING

Whole dataset (writes a study folder: <out>/<participant>/<session>/{telemetry.jsonl,labels.csv}):
  .\\.venv311\\Scripts\\python.exe scripts/run_video_eval.py --dataset yawdd --root data/external/YawDD --out data/evaluation/datasets/yawdd --annotations data/external/yawdd_annotations.csv --workers 4
  .\\.venv311\\Scripts\\python.exe scripts/run_video_eval.py --dataset uta-rldd --root data/external/UTA-RLDD --out data/evaluation/datasets/uta_rldd --workers 4

Then score it (from frontend/):
  npx tsx scripts/evaluate-study.ts --study ../data/evaluation/datasets/yawdd --out ../data/evaluation/results_yawdd

Preview keys: space pause/resume, q/Esc stop (manifest marked incomplete), d HUD mode, w mesh, e eyes, p guide.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.video_eval.datasets import (  # noqa: E402
    ALL_LABELS,
    ParticipantPlan,
    build_labels,
    discover,
    labels_to_csv,
    write_job_labels,
)
from scripts.video_eval.runner import (  # noqa: E402
    PreviewOptions,
    VideoRunConfig,
    run_video,
    summarize_manifests,
)

logger = logging.getLogger("driveguard.video_eval")


def process_participant(
    plan: ParticipantPlan,
    out_root: str,
    base_config: VideoRunConfig,
    preview: PreviewOptions,
    force: bool,
) -> List[Dict[str, object]]:
    """Run every job of one participant in order (calibrating job first). Top-level for multiprocessing."""
    _setup_logging()
    participant_dir = Path(out_root) / plan.participant
    profile_path = participant_dir / "_profiles" / f"{plan.participant}.json"
    profile_ok = False
    results: List[Dict[str, object]] = []
    for job in plan.jobs:
        session_dir = participant_dir / job.session
        if job.calibration == "calibrate":
            cfg = replace(
                base_config,
                calibration_mode="center_from_start",
                camera_mount=job.camera_mount,
                driver_id=plan.participant,
            )
        elif job.calibration == "use_profile" and profile_ok:
            cfg = replace(
                base_config,
                calibration_mode="profile",
                profile_path=str(profile_path),
                camera_mount=job.camera_mount,
                driver_id=plan.participant,
            )
        else:
            cfg = replace(
                base_config, calibration_mode="none", camera_mount=job.camera_mount, driver_id=plan.participant
            )
        meta = dict(job.dataset_meta, participant=plan.participant, session=job.session)
        try:
            result = run_video(
                job.video,
                session_dir,
                cfg,
                preview=preview,
                dataset_meta=meta,
                profile_out=profile_path if job.calibration == "calibrate" else None,
                force=force,
            )
        except Exception as exc:  # keep going with the other videos; report at the end
            logger.error("%s/%s failed: %s", plan.participant, job.session, exc)
            results.append({"participant": plan.participant, "session": job.session, "error": str(exc)})
            continue
        if job.calibration == "calibrate":
            profile_ok = bool(result.manifest.get("calibration", {}).get("completed")) and profile_path.exists()
        labels_path = write_job_labels(job, session_dir, result.manifest) if result.completed else None
        results.append(
            {
                "participant": plan.participant,
                "session": job.session,
                "manifest": result.manifest,
                "cached": result.skipped_cached,
                "labels": labels_path.name if labels_path else None,
            }
        )
        if result.manifest.get("interrupted_by_user"):
            break
    return results


def _setup_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")


def _base_config(args: argparse.Namespace) -> VideoRunConfig:
    return VideoRunConfig(
        sample_fps=args.sample_fps if args.sample_fps and args.sample_fps > 0 else None,
        max_width=args.max_width,
        is_mirrored=args.mirrored,
        camera_mount=args.mount or "webcam",
        sensitivity=args.sensitivity,
        calibration_window_s=args.calibration_window,
        max_seconds=args.max_seconds,
    )


def _preview(args: argparse.Namespace) -> PreviewOptions:
    return PreviewOptions(enabled=args.preview, realtime=args.realtime, hud_mode=args.hud_mode, layout=args.layout)


def run_single(args: argparse.Namespace) -> int:
    if args.calibrate and args.profile:
        raise SystemExit("--calibrate and --profile are mutually exclusive")
    cfg = _base_config(args)
    out_dir = Path(args.out)
    profile_out = None
    if args.calibrate:
        cfg = replace(cfg, calibration_mode="center_from_start")
        profile_out = out_dir / "_profiles" / "calibration_profile.json"
    elif args.profile:
        cfg = replace(cfg, calibration_mode="profile", profile_path=str(Path(args.profile).resolve()))
    result = run_video(
        Path(args.video), out_dir, cfg, preview=_preview(args), profile_out=profile_out, force=args.force
    )
    if args.label:
        label = args.label.upper()
        if label not in ALL_LABELS:
            raise SystemExit(f"Unknown label {label}; use one of {sorted(ALL_LABELS)}")
        manifest = result.manifest
        calib = manifest.get("calibration", {})
        calib_end = (
            (calib.get("completed_at_s") if calib.get("completed") else calib.get("window_end_s"))
            if calib.get("mode") == "center_from_start"
            else None
        )
        fps = cfg.sample_fps or manifest.get("source", {}).get("fps_reported") or 30.0
        segments = build_labels(
            float(manifest.get("duration_s") or 0.0), 1.0 / float(fps), whole_label=label, calibration_end_s=calib_end
        )
        (out_dir / "labels.csv").write_text(labels_to_csv(segments), encoding="utf-8")
    _print_summary(
        [{"participant": "-", "session": out_dir.name, "manifest": result.manifest, "cached": result.skipped_cached}]
    )
    return 0 if result.completed else 2


def run_dataset(args: argparse.Namespace) -> int:
    plans = discover(args.dataset, Path(args.root), Path(args.annotations) if args.annotations else None)
    if args.participants:
        wanted = {p.strip() for p in args.participants.split(",") if p.strip()}
        plans = [p for p in plans if p.participant in wanted]
    if args.limit:
        plans = plans[: args.limit]
    if not plans:
        raise SystemExit(f"No {args.dataset} videos found under {args.root}")
    logger.info("%d participant(s), %d video(s)", len(plans), sum(len(p.jobs) for p in plans))

    base = _base_config(args)
    preview = _preview(args)
    workers = max(1, int(args.workers))
    if preview.enabled and workers > 1:
        logger.warning("--preview shows one video at a time; using --workers 1")
        workers = 1

    results: List[Dict[str, object]] = []
    if workers == 1:
        for plan in plans:
            part = process_participant(plan, args.out, base, preview, args.force)
            results.extend(part)
            if any(
                r.get("manifest", {}).get("interrupted_by_user") for r in part if isinstance(r.get("manifest"), dict)
            ):
                logger.info("Stopped by user.")
                break
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_participant, plan, args.out, base, preview, args.force) for plan in plans]
            for fut in as_completed(futures):
                results.extend(fut.result())

    Path(args.out).mkdir(parents=True, exist_ok=True)
    index = [
        {k: v for k, v in r.items() if k != "manifest"}
        | (
            {
                "duration_s": r["manifest"].get("duration_s"),
                "calibrated": r["manifest"].get("calibration", {}).get("completed"),
            }
            if isinstance(r.get("manifest"), dict)
            else {}
        )
        for r in results
    ]
    (Path(args.out) / "video_eval_index.json").write_text(
        json.dumps({"dataset": args.dataset, "runs": index}, indent=2), encoding="utf-8"
    )
    _print_summary(results)
    todo = [r for r in results if r.get("labels") == "labels.todo.csv"]
    if todo:
        print(
            f"\n[!] {len(todo)} clip(s) need human annotation before they are scored (labels.todo.csv); pass --annotations."
        )
    errors = [r for r in results if "error" in r]
    return 1 if errors else 0


def _print_summary(results: List[Dict[str, object]]) -> None:
    manifests = [r["manifest"] for r in results if isinstance(r.get("manifest"), dict)]
    n, hours, calibrated = summarize_manifests(manifests)
    print("\n=== Video evaluation summary ===")
    for r in results:
        if "error" in r:
            print(f"  {r['participant']}/{r['session']}: ERROR {r['error']}")
            continue
        m = r["manifest"]
        cal = m.get("calibration", {})
        cal_txt = (
            "calibrated" if cal.get("completed") else f"uncalibrated ({cal.get('failure_reason') or cal.get('mode')})"
        )
        frames = m.get("frames", {})
        face_pct = 100.0 * frames.get("face_detected", 0) / max(1, frames.get("processed", 0))
        print(
            f"  {r['participant']}/{r['session']}: {m.get('duration_s', 0):.1f} s, {frames.get('processed', 0)} frames, "
            f"face {face_pct:.0f} %, {cal_txt}{' [cached]' if r.get('cached') else ''}"
        )
    print(f"  Total: {n} video(s), {hours:.2f} h, {calibrated} calibrated")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the DriveGuard Python engine on video files (offline evaluation)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Single video file")
    src.add_argument("--dataset", choices=["yawdd", "uta-rldd"], help="Process a whole public dataset")
    parser.add_argument("--root", help="Dataset root folder (with --dataset)")
    parser.add_argument("--out", required=True, help="Output session folder (--video) or study folder (--dataset)")
    parser.add_argument("--annotations", help="YawDD human annotation CSV: video,start_s,end_s,label[,note]")
    parser.add_argument("--label", help="(--video) write labels.csv with this label for the whole clip")
    parser.add_argument(
        "--calibrate", action="store_true", help="(--video) center-only calibration from the start of the clip"
    )
    parser.add_argument("--profile", help="(--video) use an existing calibration profile JSON")
    parser.add_argument(
        "--sample-fps", type=float, default=15.0, help="Process frames at this rate (0 = every frame; default 15)"
    )
    parser.add_argument("--max-width", type=int, default=960, help="Downscale wider frames to this width (default 960)")
    parser.add_argument("--mirrored", action="store_true", help="Video is horizontally mirrored (selfie view)")
    parser.add_argument(
        "--mount", choices=["webcam", "angled"], help="(--video) camera mount; datasets set it per subset"
    )
    parser.add_argument("--sensitivity", choices=["RELAXED", "STANDARD", "HIGH"], default="STANDARD")
    parser.add_argument(
        "--calibration-window", type=float, default=60.0, help="Give up calibration after this many video seconds"
    )
    parser.add_argument("--max-seconds", type=float, help="Only process the first N seconds of each video")
    parser.add_argument("--participants", help="(--dataset) comma-separated participant ids to run")
    parser.add_argument("--limit", type=int, help="(--dataset) only the first N participants")
    parser.add_argument("--workers", type=int, default=1, help="(--dataset) parallel participants (default 1)")
    parser.add_argument("--force", action="store_true", help="Re-run even when a matching run is cached")
    parser.add_argument(
        "--preview", action="store_true", help="Show the live HUD while processing (same view as the webcam launcher)"
    )
    parser.add_argument("--realtime", action="store_true", help="With --preview: play at the video's own speed")
    parser.add_argument(
        "--hud-mode", choices=["driver", "diagnostics"], default="diagnostics", help="Initial HUD view (toggle with d)"
    )
    parser.add_argument(
        "--layout",
        choices=["overlay", "dashboard", "driver"],
        default="overlay",
        help="With --preview: 'overlay' (default), 'dashboard' (detailed) or 'driver' view (cycle with l)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _setup_logging()
    args = build_parser().parse_args(argv)
    if args.realtime and not args.preview:
        args.preview = True
    if args.dataset:
        if not args.root:
            raise SystemExit("--dataset needs --root")
        return run_dataset(args)
    return run_single(args)


if __name__ == "__main__":
    sys.exit(main())
