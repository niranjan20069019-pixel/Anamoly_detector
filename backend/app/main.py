"""FastAPI application factory.

Creates the FastAPI app, configures CORS, registers routes and exception handlers.
Automatically creates SQLite tables on startup.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable so the `ml` package can be found.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analysis, anomaly, charts, dashboard, datasets, health, models, reports, telemetry
from app.api.routes import explanation
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.services.background_jobs import job_processor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown lifecycle handler."""
    # Auto-create tables when using SQLite (dev mode)
    if "sqlite" in settings.database_url.lower():
        from app.core.database import create_all_tables
        await create_all_tables()
        # Add new columns that may be missing from an existing DB
        await _migrate_sqlite_columns()
    # Start background job processor
    job_processor.start()
    yield
    job_processor.stop()


async def _migrate_sqlite_columns() -> None:
    """Add any new columns to existing SQLite tables without breaking old data."""
    from app.core.database import engine
    from sqlalchemy import text

    new_columns = [
        ("analysis_runs", "stage", "TEXT"),
        ("analysis_runs", "profile_result", "JSON"),
        ("analysis_runs", "model_selection", "JSON"),
    ]
    async with engine.begin() as conn:
        for table, column, col_type in new_columns:
            try:
                await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}"))
            except Exception:
                pass  # Column already exists


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    configure_logging()

    app = FastAPI(
        title="Hybrid Industrial Time Series Anomaly Detection",
        description=(
            "Upload industrial sensor CSV datasets and run anomaly detection "
            "with six ML models: Robust Z-Score, Isolation Forest, LSTM Autoencoder, "
            "USAD, Random Forest, and LSTM Forecasting."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    # --- CORS ---
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Exception handlers ---
    register_exception_handlers(app)

    # --- Routers ---
    app.include_router(health.router, prefix="/api")
    app.include_router(datasets.router, prefix="/api")
    app.include_router(analysis.router, prefix="/api")
    app.include_router(anomaly.router, prefix="/api")
    app.include_router(charts.router, prefix="/api")
    app.include_router(dashboard.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(reports.router, prefix="/api")
    app.include_router(explanation.router, prefix="/api")
    app.include_router(telemetry.router, prefix="/api")

    @app.get("/")
    async def root():
        return {
            "service": "hybrid-industrial-anomaly-detector",
            "version": "2.0.0",
            "models": [
                "robust_zscore",
                "isolation_forest",
                "lstm_autoencoder",
                "usad",
                "random_forest",
                "lstm_forecasting",
                "ensemble",
            ],
        }

    return app
