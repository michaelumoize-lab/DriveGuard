"""
Pytest configuration for DriveGuard backend tests.

Isolates the global `profile_store` singleton and `settings.PROFILES_DIR` into a
temporary per-test directory so unit and integration tests never leak synthetic
`*_profile.json` artifacts into the developer's local `backend/data/profiles/` folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from backend.app.core.config import settings
from backend.app.services.profile_store import profile_store


@pytest.fixture(autouse=True)
def _isolate_global_profile_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    isolated_dir = tmp_path / "isolated_profiles"
    isolated_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "PROFILES_DIR", isolated_dir)
    # G9: the frame-ingest routes are off by default; the existing suites exercise them.
    # test_g9_frame_ingest_gate.py turns the flag back off to check the default.
    monkeypatch.setattr(settings, "REMOTE_FRAME_INGEST_ENABLED", True)
    monkeypatch.setattr(profile_store, "storage_dir", isolated_dir)
    yield
