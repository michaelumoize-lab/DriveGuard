"""
Application Configuration and Environment Settings using Pydantic Settings.
"""

from pathlib import Path
from typing import Annotated, Any, List

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _parse_origin_list(value: Any) -> Any:
    """Accept either a JSON array, a Python list, or a comma-separated string."""
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            import json

            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in raw.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    """DriveGuard Backend Settings."""

    model_config = SettingsConfigDict(
        env_file=(
            ".env",
            "backend/.env",
            str(Path(__file__).resolve().parents[2] / ".env"),
            str(Path(__file__).resolve().parents[2] / "backend" / ".env"),
        ),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PROJECT_NAME: str = "DriveGuard"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    DEBUG: bool = False

    # CORS Allowed Origins (accepts comma-separated string or JSON array in .env)
    CORS_ORIGINS: Annotated[List[str], NoDecode] = [
        "https://drive-guard-mu.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parents[2]
    WEIGHTS_DIR: Path = BASE_DIR / "weights"
    DATASETS_DIR: Path = BASE_DIR / "datasets"
    PROFILES_DIR: Path = BASE_DIR / "data" / "profiles"
    LOCAL_DB_PATH: Path = BASE_DIR / "data" / "driveguard_local.db"

    # Standalone Local Python Camera API (Loopback-only, hard opt-in; defaults False for cloud safety)
    LOCAL_CAMERA_API_ENABLED: bool = False

    # Pages allowed to use the local camera API: the dashboard when it runs on this machine.
    # Set this in backend/.env if the dashboard uses another port.
    LOCAL_DASHBOARD_ORIGINS: Annotated[List[str], NoDecode] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    # ESP32 alert unit: "" = off, "auto" = find it by its USB chip, or a port name such as "COM5".
    ALERT_UNIT_PORT: str = ""

    @field_validator("CORS_ORIGINS", "LOCAL_DASHBOARD_ORIGINS", mode="before")
    @classmethod
    def _validate_origins(cls, value: Any) -> Any:
        return _parse_origin_list(value)

    # The remote frame-ingest routes (and their REMOTE_FRAME_INGEST_ENABLED gate and bearer-token
    # settings) were retired with the cloud session architecture: no route accepts camera
    # frames over the network, so raw video can only be read on this machine.


settings = Settings()
