"""Application configuration using pydantic-settings.

Loads environment variables from .env (gitignored). Provides typed,
validated settings for the whole application.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings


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
    model_dir: str = "../ml/artifacts"

    # --- CORS ---
    cors_origins: str = "http://localhost:5173"

    # --- API ---
    api_base_url: str = "http://localhost:8000"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()


settings = get_settings()
