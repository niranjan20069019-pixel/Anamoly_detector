"""Common reusable schemas: pagination and error responses."""

from __future__ import annotations

from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class PaginationMeta(BaseModel):
    """Pagination metadata for list responses."""

    page: int = Field(ge=1, default=1, description="Current page number (1-based).")
    page_size: int = Field(ge=1, le=100, default=20, description="Items per page.")
    total: int = Field(ge=0, description="Total number of items.")
    total_pages: int = Field(ge=0, description="Total number of pages.")


class ErrorDetail(BaseModel):
    """A single error detail entry."""

    field: Optional[str] = Field(None, description="Field name that caused the error, if any.")
    message: str = Field(..., description="Human-readable error message.")
    code: Optional[str] = Field(None, description="Machine-readable error code.")


class ErrorResponse(BaseModel):
    """Standardized error response envelope."""

    error: bool = True
    message: str = Field(..., description="Top-level error message.")
    details: Optional[list[ErrorDetail]] = Field(
        None, description="List of field-level error details."
    )
    request_id: Optional[str] = Field(None, description="Opaque request identifier for support.")


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic paginated list envelope."""

    items: list[T]
    pagination: PaginationMeta
