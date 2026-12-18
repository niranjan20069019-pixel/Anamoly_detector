"""Database connection and session management.

Creates the SQLAlchemy async engine and session factory from the
configured DATABASE_URL. Supports both SQLite (via aiosqlite) and
PostgreSQL (via psycopg). Provides a FastAPI dependency that yields a
transactional session per request.
"""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings


def _normalize_database_url(url: str) -> str:
    """Ensure the URL uses an async-compatible driver.

    - sqlite:// → sqlite+aiosqlite://
    - postgresql+psycopg:// → kept as-is (SQLAlchemy async uses it directly)
    """
    if url.startswith("sqlite://") and "+aiosqlite" not in url:
        return url.replace("sqlite://", "sqlite+aiosqlite://", 1)
    if url.startswith("sqlite+aiosqlite"):
        return url
    return url


_db_url = _normalize_database_url(settings.database_url)

# SQLite needs check_same_thread=False
_connect_args = {}
if "sqlite" in _db_url:
    _connect_args = {"check_same_thread": False}

engine = create_async_engine(
    _db_url,
    echo=False,
    pool_pre_ping=True,
    connect_args=_connect_args,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: yields an AsyncSession and closes it after use."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def create_all_tables() -> None:
    """Create all tables (used for SQLite / initial setup)."""
    from app.models.database import Base
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
