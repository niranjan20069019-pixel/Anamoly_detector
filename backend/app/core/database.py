"""Database connection and session management.

Creates the SQLAlchemy async engine and session factory from the
configured DATABASE_URL. Provides a FastAPI dependency that yields a
transactional session per request.
"""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings


def _normalize_database_url(url: str) -> str:
    """Ensure the URL uses an async-compatible driver.

    SQLAlchemy 2.0 async requires an async driver (e.g. psycopg or asyncpg).
    The settings URL may use psycopg; we keep it as-is since SQLAlchemy will
    select the async variant when create_async_engine is used.
    """
    return url


engine = create_async_engine(
    _normalize_database_url(settings.database_url),
    echo=False,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: yields an AsyncSession and closes it after use.

    The session is committed automatically if no exception occurs, otherwise
    rolled back.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
