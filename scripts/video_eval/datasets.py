"""
DriveGuard — Public-dataset adapters for the offline video runner.

Each adapter turns a downloaded dataset folder into a list of participants, each with an ordered
list of video jobs, and knows how to write ``labels.csv`` for every job once its run is finished
(label times depend on when calibration actually completed).

Output layout matches ``frontend/scripts/evaluate-study.ts``:

    <out>/<participant>/<session>/telemetry.jsonl
    <out>/<participant>/<session>/labels.csv
    <out>/<participant>/<session>/run_manifest.json
    <out>/<participant>/_profiles/<participant>.json   (center-only calibration profile)

Ground truth comes only from the dataset itself (file names / class folders) or from a human
annotation file. Nothing here derives labels from the system's own output.

Datasets:
  * YawDD  (Abtahi et al., 2014): per-subject clips. Mirror subset: ``*-Normal``, ``*-Talking``,
    ``*-Yawning`` clips from a camera under the rear-view mirror. Dash subset: one clip per subject
    from a dashboard camera. Yawn times are NOT part of the dataset, so yawning / dash clips need a
    human annotation file (``--annotations``).
  * UTA-RLDD (Ghoddoosian et al., 2019): per-subject videos ``0`` (alert), ``5`` (low vigilance),
    ``10`` (drowsy), labelled by the participant's own state. One label per video, no event times.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from scripts.video_eval.runner import VIDEO_EXTENSIONS

# Must match frontend/scripts/evaluation/labels.ts (checked by backend/tests/test_video_eval_runner.py).
NEGATIVE_LABELS = ("NORMAL_DRIVING", "MIRROR_CHECK", "DASHBOARD_GLANCE", "TALKING")
POSITIVE_LABELS = ("EYE_CLOSURE", "HEAD_NOD", "LOOK_AWAY", "YAWN")
STATE_LABELS = ("ALERT_STATE", "LOW_VIGILANCE", "DROWSY_STATE")
IGNORED_LABELS = ("SYNC_RIGHT_MIRROR", "EXCLUDE")
ALL_LABELS = frozenset(NEGATIVE_LABELS + POSITIVE_LABELS + STATE_LABELS + IGNORED_LABELS)

CALIBRATION_NOTE = "center-only calibration window (not scored)"


@dataclass(frozen=True)
class LabelSegment:
    start_s: float
    end_s: float
    label: str
    note: str = ""


@dataclass
class VideoJob:
    """One video to process, and how to label it afterwards."""

    video: Path
    session: str
    # "calibrate": run center-only calibration from the start and save the participant profile.
    # "use_profile": load the participant profile written by the calibrate job (if it succeeded).
    # "none": no calibration.
    calibration: str
    # Label covering the whole clip after any calibration window (None = annotations only).
    whole_label: Optional[str]
    camera_mount: str
    dataset_meta: Dict[str, object] = field(default_factory=dict)
    # Human annotations for this clip (times in seconds from the first frame).
    annotations: List[LabelSegment] = field(default_factory=list)
    # Label for time not covered by annotations when whole_label is None.
    gap_label: str = "EXCLUDE"
    # True when the clip cannot be scored until a person annotates it.
    needs_annotation: bool = False


@dataclass
class ParticipantPlan:
    participant: str
    jobs: List[VideoJob]


def safe_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return cleaned.strip("._") or "unknown"


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def build_labels(
    duration_s: float,
    frame_period_s: float,
    *,
    whole_label: Optional[str],
    calibration_end_s: Optional[float] = None,
    annotations: Sequence[LabelSegment] = (),
    gap_label: str = "EXCLUDE",
    note: str = "",
) -> List[LabelSegment]:
    """
    Build non-overlapping label segments covering [0, duration_s + one frame).

    * ``[0, calibration_end_s)`` is EXCLUDE when calibration ran in this clip.
    * Annotations are kept as given, clipped to the scored range; everything else is
      ``whole_label`` (or ``gap_label`` when there is no whole-clip label).
    """
    end_all = duration_s + max(frame_period_s, 1e-3)
    start_scored = 0.0
    out: List[LabelSegment] = []
    if calibration_end_s is not None and calibration_end_s > 0:
        cut = min(calibration_end_s, end_all)
        out.append(LabelSegment(0.0, cut, "EXCLUDE", CALIBRATION_NOTE))
        start_scored = cut
    fill = whole_label or gap_label

    for seg in annotations:
        if seg.label not in ALL_LABELS:
            raise ValueError(f"Unknown label {seg.label!r} in annotations")
    cursor = start_scored
    for seg in sorted(annotations, key=lambda s: s.start_s):
        s0, s1 = max(seg.start_s, start_scored), min(seg.end_s, end_all)
        if s1 <= s0:
            continue
        if s0 < cursor - 1e-9:
            raise ValueError(f"Overlapping annotations near {seg.start_s:.2f} s")
        if s0 > cursor + 1e-9:
            out.append(LabelSegment(cursor, s0, fill, note if fill == whole_label else ""))
        out.append(LabelSegment(s0, s1, seg.label, seg.note))
        cursor = s1
    if end_all > cursor + 1e-9:
        out.append(LabelSegment(cursor, end_all, fill, note if fill == whole_label else ""))
    return [s for s in out if s.end_s - s.start_s > 1e-6]


def labels_to_csv(segments: Iterable[LabelSegment]) -> str:
    lines = ["start_s,end_s,label,note"]
    for s in segments:
        note = s.note.replace(",", ";").replace("\n", " ")
        lines.append(f"{s.start_s:.3f},{s.end_s:.3f},{s.label},{note}")
    return "\n".join(lines) + "\n"


def write_job_labels(job: VideoJob, session_dir: Path, manifest: Dict[str, object]) -> Path:
    """
    Write ``labels.csv`` (or ``labels.todo.csv`` if the clip still needs a human annotation, which
    evaluate-study ignores) for a finished run. Returns the written path.
    """
    duration_s = float(manifest.get("duration_s") or 0.0)
    cfg = manifest.get("config") or {}
    sample_fps = cfg.get("sample_fps") if isinstance(cfg, dict) else None
    src = manifest.get("source") or {}
    fps = float(sample_fps or (src.get("fps_reported") if isinstance(src, dict) else 0) or 30.0)
    calib = manifest.get("calibration") or {}
    calib_end = None
    if isinstance(calib, dict) and calib.get("mode") == "center_from_start":
        # If calibration failed, its whole attempted window is still unscored.
        calib_end = calib.get("completed_at_s") if calib.get("completed") else calib.get("window_end_s")
    segments = build_labels(
        duration_s,
        1.0 / fps,
        whole_label=job.whole_label,
        calibration_end_s=float(calib_end) if calib_end is not None else None,
        annotations=job.annotations,
        gap_label=job.gap_label,
        note=str(job.dataset_meta.get("clip_type", "")),
    )
    name = "labels.todo.csv" if job.needs_annotation else "labels.csv"
    path = session_dir / name
    stale = session_dir / ("labels.csv" if job.needs_annotation else "labels.todo.csv")
    if stale.exists():
        stale.unlink()
    path.write_text(labels_to_csv(segments), encoding="utf-8")
    return path


def load_annotations(path: Optional[Path]) -> Dict[str, List[LabelSegment]]:
    """
    Human annotation file: ``video,start_s,end_s,label[,note]``. ``video`` is the file name or stem.
    Returns segments keyed by lower-case file stem.
    """
    if path is None:
        return {}
    out: Dict[str, List[LabelSegment]] = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(line for line in handle if not line.lstrip().startswith("#"))]
    for i, row in enumerate(rows, start=2):
        try:
            video = Path(str(row["video"]).strip()).stem.lower()
            seg = LabelSegment(
                float(row["start_s"]),
                float(row["end_s"]),
                str(row["label"]).strip().upper(),
                str(row.get("note") or "").strip(),
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path} line {i}: expected video,start_s,end_s,label[,note] ({exc})") from exc
        if seg.end_s <= seg.start_s:
            raise ValueError(f"{path} line {i}: end_s must be after start_s")
        if seg.label not in ALL_LABELS:
            raise ValueError(f"{path} line {i}: unknown label {seg.label!r}")
        out.setdefault(video, []).append(seg)
    return out


# ---------------------------------------------------------------------------
# YawDD
# ---------------------------------------------------------------------------

_YAWDD_CLIP_RE = re.compile(r"^(?P<subject>.+?)[-_ ](?P<kind>normal|talking|yawning)(?P<rest>.*)$", re.IGNORECASE)


def _yawdd_subset(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    return "dash" if any("dash" in p for p in parts) else "mirror"


def discover_yawdd(root: Path, annotations: Optional[Dict[str, List[LabelSegment]]] = None) -> List[ParticipantPlan]:
    """
    Mirror clips are grouped by subject (file name before ``-Normal`` / ``-Talking`` / ``-Yawning``).
    The Normal clip is processed first and calibrates the subject (center-only); the other clips
    reuse that profile. A subject without a Normal clip runs uncalibrated (fixed-threshold results only).
    Dash clips (one per subject, no clip type in the name) need annotations and calibrate from their start.
    """
    annotations = annotations or {}
    groups: Dict[str, Dict[str, Path]] = {}
    dash: List[Path] = []
    for video in sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS):
        match = _YAWDD_CLIP_RE.match(video.stem)
        if _yawdd_subset(video) == "mirror" and match:
            subject = f"mirror_{safe_id(match.group('subject'))}"
            rest = match.group("rest").strip(" -_")
            kind = match.group("kind").lower() + (f"_{safe_id(rest).lower()}" if rest else "")
            groups.setdefault(subject, {})[kind] = video
        else:
            dash.append(video)

    plans: List[ParticipantPlan] = []
    for subject, clips in sorted(groups.items()):
        has_normal = any(k.startswith("normal") and "yawn" not in k for k in clips)
        jobs: List[VideoJob] = []
        for kind in sorted(clips, key=lambda k: (not k.startswith("normal"), k)):
            video = clips[kind]
            ann = annotations.get(video.stem.lower(), [])
            meta = {"name": "YawDD", "subset": "mirror", "clip_type": kind, "file": video.name}
            # Any clip with yawns in it (e.g. "Talking&Yawning") must not get a whole-clip
            # negative label, or its real yawn alerts would be scored as false alarms.
            has_yawns = "yawn" in kind
            if kind.startswith("normal") and not has_yawns:
                jobs.append(VideoJob(video, kind, "calibrate", "NORMAL_DRIVING", "angled", meta, ann))
            elif kind.startswith("talking") and not has_yawns:
                jobs.append(
                    VideoJob(video, kind, "use_profile" if has_normal else "none", "TALKING", "angled", meta, ann)
                )
            else:
                # Yawning clips also contain talking/neutral time; only annotated spans are scored.
                jobs.append(
                    VideoJob(
                        video,
                        kind,
                        "use_profile" if has_normal else "none",
                        None,
                        "angled",
                        meta,
                        ann,
                        gap_label="EXCLUDE",
                        needs_annotation=not ann,
                    )
                )
        plans.append(ParticipantPlan(subject, jobs))

    for video in dash:
        ann = annotations.get(video.stem.lower(), [])
        meta = {"name": "YawDD", "subset": "dash", "clip_type": "dash", "file": video.name}
        plans.append(
            ParticipantPlan(
                f"dash_{safe_id(video.stem)}",
                [
                    VideoJob(
                        video,
                        "dash",
                        "calibrate",
                        None,
                        "webcam",
                        meta,
                        ann,
                        gap_label="EXCLUDE",
                        needs_annotation=not ann,
                    )
                ],
            )
        )
    return plans


# ---------------------------------------------------------------------------
# UTA-RLDD
# ---------------------------------------------------------------------------

_RLDD_CLASSES: Dict[str, Tuple[str, str]] = {
    "0": ("alert", "ALERT_STATE"),
    "5": ("low_vigilance", "LOW_VIGILANCE"),
    "10": ("drowsy", "DROWSY_STATE"),
}


def discover_utarldd(root: Path) -> List[ParticipantPlan]:
    """
    Participant folders hold ``0.*``, ``5.*`` and ``10.*`` videos (class = file stem).
    The alert video runs first: its opening becomes the center-only calibration window (EXCLUDE),
    the rest is ALERT_STATE. The other videos reuse that profile.
    """
    plans: List[ParticipantPlan] = []
    for folder in sorted(p for p in Path(root).rglob("*") if p.is_dir()):
        by_class: Dict[str, Path] = {}
        for video in sorted(folder.iterdir()):
            if video.is_file() and video.suffix.lower() in VIDEO_EXTENSIONS and video.stem.strip() in _RLDD_CLASSES:
                by_class.setdefault(video.stem.strip(), video)
        if "0" not in by_class or len(by_class) < 2:
            continue
        rel = folder.relative_to(root)
        participant = safe_id("_".join(rel.parts)) if rel.parts else safe_id(folder.name)
        jobs: List[VideoJob] = []
        for cls in ("0", "5", "10"):
            if cls not in by_class:
                continue
            session, label = _RLDD_CLASSES[cls]
            meta = {"name": "UTA-RLDD", "class": int(cls), "clip_type": session, "file": by_class[cls].name}
            jobs.append(
                VideoJob(by_class[cls], session, "calibrate" if cls == "0" else "use_profile", label, "webcam", meta)
            )
        plans.append(ParticipantPlan(participant, jobs))
    return plans


def discover(dataset: str, root: Path, annotations_path: Optional[Path] = None) -> List[ParticipantPlan]:
    dataset = dataset.lower().replace("-", "").replace("_", "")
    if dataset == "yawdd":
        return discover_yawdd(root, load_annotations(annotations_path))
    if dataset in ("utarldd", "rldd"):
        if annotations_path is not None:
            raise ValueError("UTA-RLDD has per-video labels only; --annotations is not used")
        return discover_utarldd(root)
    raise ValueError(f"Unknown dataset {dataset!r} (use yawdd or uta-rldd)")
