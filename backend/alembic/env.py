"""Alembic environment configuration.

Configures SQLAlchemy metadata and runs migrations in online or offline mode.
"""

from __future__ import annotations

import asyncio
import sys
from logging.config import fileConfig
from typing import Any
from pathlib import Path

from alembic import context

# Ensure the backend package is importable regardless of CWD.
BACKEND_DIR = str(Path(__file__).resolve().parents[1])
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.core.database import engine
from app.models.database import Base

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Set the target metadata for autogenerate support.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_migrations(connection: Any) -> None:
    """Run migrations within a (sync) connection context."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_online() -> None:
    """Run migrations in 'online' mode with the async engine."""
    async with engine.connect() as connection:
        await connection.run_sync(do_migrations)


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.
    """
    asyncio.run(run_async_online())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
