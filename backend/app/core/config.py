"""
Application Configuration and Environment Settings using Pydantic Settings.
"""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    # Server Binding
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # CORS Allowed Origins (Wildcards removed; regex handles Vercel & localhost securely)
    CORS_ORIGINS: List[str] = [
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
    LOCAL_DASHBOARD_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    # The remote frame-ingest routes (and their REMOTE_FRAME_INGEST_ENABLED gate and bearer-token
    # settings) were retired with the cloud session architecture: no route accepts camera
    # frames over the network, so raw video can only be read on this machine.


settings = Settings()
