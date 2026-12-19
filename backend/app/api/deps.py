"""FastAPI dependencies.

Provides get_db (database session) and other request-scoped dependencies.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends

from app.core.database import AsyncSession, get_db

DbSession = Annotated[AsyncSession, Depends(get_db)]
