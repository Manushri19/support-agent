"""Pytest fixtures for Alembic-migrated async database and UnitOfWork testing."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.unit_of_work import SqlAlchemyUnitOfWork
from support_platform.core.ports.repositories import UnitOfWork

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

REPO_ROOT = Path(__file__).resolve().parents[1]

if sys.platform == "win32" and os.environ.get("TEST_DATABASE_URL"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def make_alembic_config(database_url: str) -> Config:
    """Create an Alembic Config bound to the given database URL."""
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_dir = REPO_ROOT / "src/support_platform/adapters/persistence/alembic"
    cfg.set_main_option("script_location", str(alembic_dir))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


@pytest.fixture
def migrated_db_url(tmp_path: Path) -> str:
    """Return a clean Alembic-migrated database URL (PostgreSQL if configured, else SQLite)."""
    external_pg_url = os.environ.get("TEST_DATABASE_URL")
    if external_pg_url:
        cfg = make_alembic_config(external_pg_url)
        command.downgrade(cfg, "base")
        command.upgrade(cfg, "head")
        return external_pg_url

    db_file = tmp_path / "test_support_platform.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    cfg = make_alembic_config(db_url)
    command.upgrade(cfg, "head")
    return db_url


@pytest.fixture
async def db_manager(migrated_db_url: str) -> AsyncIterator[DatabaseManager]:
    """Provide an initialized DatabaseManager connected to the Alembic-migrated database."""
    manager = DatabaseManager(migrated_db_url)
    try:
        yield manager
    finally:
        await manager.dispose()


@pytest.fixture
def uow_factory(db_manager: DatabaseManager) -> Callable[[], UnitOfWork]:
    """Provide a UnitOfWork factory backed by the test DatabaseManager."""

    def _factory() -> UnitOfWork:
        return SqlAlchemyUnitOfWork(db_manager.session_factory)

    return _factory
