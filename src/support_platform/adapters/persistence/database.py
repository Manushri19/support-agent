"""Centralized asynchronous SQLAlchemy 2 engine, session factory, and health check."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


class DatabaseManager:
    """Manages async SQLAlchemy engine lifecycle and session creation.

    Never calls `Base.metadata.create_all()`; schema management is handled strictly by Alembic.
    """

    def __init__(
        self,
        database_url: str,
        *,
        pool_size: int = 10,
        max_overflow: int = 20,
        pool_timeout: int = 30,
        pool_recycle: int = 1800,
        echo: bool = False,
    ) -> None:
        self._database_url = database_url
        is_sqlite = database_url.startswith("sqlite")

        engine_kwargs: dict[str, Any] = {
            "echo": echo,
            "pool_pre_ping": True,
        }
        if not is_sqlite:
            engine_kwargs.update(
                {
                    "pool_size": pool_size,
                    "max_overflow": max_overflow,
                    "pool_timeout": pool_timeout,
                    "pool_recycle": pool_recycle,
                }
            )

        self._engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)
        if is_sqlite:
            event.listen(Engine, "connect", _enable_sqlite_foreign_keys)

        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        return self._session_factory

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Provide an async session closing cleanly on exit."""
        async with self._session_factory() as session:
            yield session

    async def ping(self) -> bool:
        """Verify live database connectivity for readiness checks."""
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def dispose(self) -> None:
        """Cleanly dispose connection pool on application shutdown."""
        if self._database_url.startswith("sqlite"):
            with contextlib.suppress(Exception):
                event.remove(Engine, "connect", _enable_sqlite_foreign_keys)
        await self._engine.dispose()
