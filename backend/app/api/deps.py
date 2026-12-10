"""FastAPI dependencies.

Provides get_db (database session) and other request-scoped dependencies.
"""

from __future__ import annotations

from typing import AsyncGenerator, Annotated

from fastapi import Depends

from app.core.database import AsyncSession, AsyncSessionLocal


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield a transactional AsyncSession per request.

    Commits on success, rolls back on exception, closes on exit.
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


DbSession = Annotated[AsyncSession, Depends(get_db)]
