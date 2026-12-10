"""FastAPI application factory.

Creates the FastAPI app, configures CORS, registers routes and exception handlers.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable so the `ml` package can be found.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analysis, anomaly, dashboard, datasets, health, models
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.services.background_jobs import job_processor


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    configure_logging()

    app = FastAPI(
        title="Time Series Anomaly Detector",
        description="Upload time-series CSV datasets and run anomaly detection with statistical and ML models.",
        version="1.0.0",
    )

    # Start the background job worker for async analysis runs
    job_processor.start()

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
    app.include_router(dashboard.router, prefix="/api")
    app.include_router(models.router, prefix="/api")

    @app.get("/")
    async def root():
        return {"service": "time-series-anomaly-detector", "version": "1.0.0"}

    return app
