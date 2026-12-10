"""Application configuration using pydantic-settings.

Loads environment variables from .env (gitignored). Provides typed,
validated settings for the whole application.

All directory paths are resolved to absolute paths rooted at the project
directory so the app behaves identically regardless of the current working
directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve(path: str) -> str:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((PROJECT_ROOT / p).resolve())


class Settings(BaseSettings):
    """Application settings.

    All values can be overridden via environment variables.
    """

    # --- Database ---
    database_url: str = "postgresql+psycopg://tsad_user:tsad_password@localhost:5432/timeseries_anomaly_db"

    # --- Uploads ---
    upload_dir: str = "backend/uploads"
    max_upload_mb: int = 50

    # --- Model artifacts ---
    model_dir: str = "ml/artifacts"

    # --- CORS ---
    cors_origins: str = "http://localhost:5173"

    # --- API ---
    api_base_url: str = "http://localhost:8000"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

    def model_post_init(self, __context) -> None:
        """Resolve directory paths to absolute project-root paths."""
        self.upload_dir = _resolve(self.upload_dir)
        self.model_dir = _resolve(self.model_dir)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()


settings = get_settings()
