"""
Recordings carry the thresholds the evaluation replay needs (frontend/scripts/evaluation/replay.ts):
the live reopen threshold and the P80 PERCLOS line. Mirrors the Browser AI recording row fields
`ear_reopen_threshold` / `perclos_threshold`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from backend.app.camera.session_recorder import CSV_COLUMNS
from backend.app.services.local_monitoring_service import ProcessedTelemetrySnapshot

REPO = Path(__file__).resolve().parents[2]


def test_recorder_csv_has_replay_columns() -> None:
    assert "ear_reopen_threshold" in CSV_COLUMNS
    assert "perclos_threshold" in CSV_COLUMNS
    # Placed next to the closure threshold for readability
    i = CSV_COLUMNS.index("ear_closure_threshold")
    assert CSV_COLUMNS[i + 1 : i + 3] == ["ear_reopen_threshold", "perclos_threshold"]


def test_snapshot_exposes_replay_fields_with_safe_defaults() -> None:
    fields = {f.name: f for f in dataclasses.fields(ProcessedTelemetrySnapshot)}
    assert fields["ear_reopen_threshold"].default is None
    assert fields["perclos_threshold"].default is None


def test_browser_recording_row_has_same_replay_fields() -> None:
    src = (REPO / "frontend" / "lib" / "ai" / "browser-detection-engine.ts").read_text(encoding="utf-8")
    assert "ear_reopen_threshold: number;" in src
    assert "perclos_threshold: number | null;" in src
