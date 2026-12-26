"""Dialect-aware SQLAlchemy column types for PostgreSQL + pgvector and SQLite fallback."""

from __future__ import annotations

from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Dialect, TypeDecorator
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import TypeEngine

from support_platform.shared.errors import DomainValidationError


class JSONBType(TypeDecorator[Any]):
    """Uses native JSONB on PostgreSQL and standard JSON on other dialects."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(JSONB(astext_type=None))
        return dialect.type_descriptor(JSON())


class EmbeddingVectorType(TypeDecorator[list[float] | None]):
    """Uses pgvector Vector(dim) on PostgreSQL and validated JSON float list elsewhere."""

    impl = JSON
    cache_ok = True

    def __init__(self, dimensions: int = 384) -> None:
        super().__init__()
        self.dimensions = dimensions

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dimensions))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: list[float] | None, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        if len(value) != self.dimensions:
            raise DomainValidationError(
                f"Embedding vector length {len(value)} does not match expected {self.dimensions}."
            )
        return [float(x) for x in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        return [float(x) for x in value]
