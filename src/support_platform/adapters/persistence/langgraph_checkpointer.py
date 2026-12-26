"""PostgreSQL-backed LangGraph checkpointer lifecycle manager."""

from __future__ import annotations

import os
from typing import Self, cast

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from support_platform.shared.errors import DomainValidationError


def normalize_psycopg_conninfo(database_url: str) -> str:
    """Convert SQLAlchemy PostgreSQL URLs to libpq/psycopg connection strings."""
    cleaned = database_url.strip()
    if not cleaned.startswith("postgresql"):
        raise DomainValidationError(
            "PostgreSQL LangGraph checkpointer requires a postgresql database_url."
        )
    if cleaned.startswith("postgresql+psycopg://"):
        return "postgresql://" + cleaned.removeprefix("postgresql+psycopg://")
    if cleaned.startswith("postgresql+asyncpg://"):
        return "postgresql://" + cleaned.removeprefix("postgresql+asyncpg://")
    return cleaned


class PostgresCheckpointerManager:
    """Manages an AsyncConnectionPool and AsyncPostgresSaver for LangGraph state persistence.

    By default (`auto_setup=False`), never runs DDL at runtime; production schema tables are
    provisioned exclusively through Alembic migrations (`20261218_0010`).
    """

    def __init__(
        self,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        strict_msgpack: bool = True,
        auto_setup: bool = False,
    ) -> None:
        self._conninfo = normalize_psycopg_conninfo(database_url)
        self._min_size = min_size
        self._max_size = max_size
        self._strict_msgpack = strict_msgpack
        self._auto_setup = auto_setup
        self._pool: AsyncConnectionPool[AsyncConnection[DictRow]] | None = None
        self._saver: AsyncPostgresSaver | None = None

    @property
    def checkpointer(self) -> AsyncPostgresSaver:
        if self._saver is None:
            raise DomainValidationError(
                "PostgresCheckpointerManager has not been opened. Call open() first."
            )
        return self._saver

    async def open(self) -> AsyncPostgresSaver:
        if self._saver is not None:
            return self._saver

        if self._strict_msgpack:
            os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

        pool = cast(
            AsyncConnectionPool[AsyncConnection[DictRow]],
            AsyncConnectionPool(
                conninfo=self._conninfo,
                min_size=self._min_size,
                max_size=self._max_size,
                open=False,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
            ),
        )
        await pool.open()
        saver = AsyncPostgresSaver(conn=pool, serde=JsonPlusSerializer())
        if self._auto_setup:
            await saver.setup()
        self._pool = pool
        self._saver = saver
        return saver

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        self._pool = None
        self._saver = None

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        await self.close()
