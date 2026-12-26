"""Tests for Alembic migration upgrade, downgrade, and PostgreSQL DDL generation."""

from __future__ import annotations

import io
from pathlib import Path
from uuid import uuid4

from alembic import command
from sqlalchemy import create_engine, inspect, text

from tests.conftest import make_alembic_config

EXPECTED_TABLES = {
    "tenants",
    "tenant_settings",
    "users",
    "memberships",
    "channel_accounts",
    "email_accounts",
    "customers",
    "customer_identities",
    "conversations",
    "messages",
    "attachments",
    "knowledge_documents",
    "document_chunks",
    "agent_runs",
    "response_drafts",
    "audit_events",
    "outbox_events",
    "auth_sessions",
    "user_invitations",
    "auth_rate_limits",
    "channel_sync_cursors",
    "outbound_deliveries",
}


def test_alembic_upgrade_downgrade_roundtrip(tmp_path: Path) -> None:
    """Verify full upgrade -> schema inspection -> downgrade -> re-upgrade cycle."""
    db_file = tmp_path / "migration_roundtrip.db"
    async_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    cfg = make_alembic_config(async_url)

    command.upgrade(cfg, "head")

    sync_engine = create_engine(sync_url)
    try:
        inspector = inspect(sync_engine)
        tables = set(inspector.get_table_names())
        assert EXPECTED_TABLES.issubset(tables)

        conversation_indexes = {idx["name"] for idx in inspector.get_indexes("conversations")}
        assert "ix_conversations_tenant_status_updated" in conversation_indexes
        assert "ix_conversations_tenant_assigned_status" in conversation_indexes
        assert "ix_conversations_tenant_priority_status" in conversation_indexes
        assert "ix_conversations_tenant_channel_thread" in conversation_indexes

        message_indexes = {idx["name"] for idx in inspector.get_indexes("messages")}
        assert "uq_messages_tenant_channel_inbound_external_id" in message_indexes
    finally:
        sync_engine.dispose()

    command.downgrade(cfg, "base")

    sync_engine = create_engine(sync_url)
    try:
        inspector = inspect(sync_engine)
        remaining_tables = set(inspector.get_table_names())
        assert EXPECTED_TABLES.isdisjoint(remaining_tables)
    finally:
        sync_engine.dispose()

    command.upgrade(cfg, "head")

    sync_engine = create_engine(sync_url)
    try:
        inspector = inspect(sync_engine)
        assert EXPECTED_TABLES.issubset(set(inspector.get_table_names()))
    finally:
        sync_engine.dispose()


def test_alembic_offline_postgresql_ddl_includes_pgvector_and_indexes() -> None:
    """Verify PostgreSQL offline migration emits pgvector, HNSW, and partial unique index."""
    output_buffer = io.StringIO()
    cfg = make_alembic_config(
        "postgresql+psycopg://support:support@localhost:5432/support_platform"
    )
    cfg.output_buffer = output_buffer

    command.upgrade(cfg, "head", sql=True)
    ddl = output_buffer.getvalue()
    ddl_lower = ddl.lower()

    assert "create extension if not exists vector" in ddl_lower
    assert "embedding vector(1536)" in ddl_lower
    assert "alter column embedding type vector(1024)" in ddl_lower
    assert "alter column embedding type vector(384)" in ddl_lower
    assert "alter column configuration_reference type text" in ddl_lower
    assert "add column document_type" in ddl_lower
    assert "add column access_scope" in ddl_lower
    assert "ix_knowledge_documents_tenant_retrieval" in ddl_lower
    assert "add column content_tsv tsvector" in ddl_lower
    assert "ix_document_chunks_content_tsv_gin" in ddl_lower
    assert "ix_document_chunks_embedding_hnsw" in ddl_lower
    assert "uq_messages_tenant_channel_inbound_external_id" in ddl_lower
    assert "where direction = 'inbound' and external_id is not null" in ddl_lower
    assert "create table if not exists checkpoint_migrations" in ddl_lower
    assert "create table if not exists checkpoints" in ddl_lower
    assert "create table if not exists checkpoint_blobs" in ddl_lower
    assert "create table if not exists checkpoint_writes" in ddl_lower
    assert "checkpoints_thread_id_idx" in ddl_lower
    assert "add column edited_subject" in ddl_lower
    assert "add column provider_response_metadata_json" in ddl_lower
    assert "uq_agent_runs_tenant_idempotency_key" in ddl_lower
    assert "uq_response_drafts_tenant_agent_run" in ddl_lower
    assert "uq_outbound_deliveries_tenant_response_draft" in ddl_lower
    assert "uq_outbound_deliveries_tenant_message_id" in ddl_lower


def test_migration_0002_updates_existing_legacy_membership_roles(tmp_path: Path) -> None:
    """Verify 0002 drops the old check constraint before updating legacy role rows."""
    db_file = tmp_path / "legacy_roles.db"
    async_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    cfg = make_alembic_config(async_url)

    command.upgrade(cfg, "20261217_0001")

    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.begin() as conn:
            t_id = uuid4().hex
            u_id = uuid4().hex
            m_id = uuid4().hex
            now = "2026-12-17 10:00:00+00:00"
            conn.execute(
                text(
                    "INSERT INTO tenants (id, name, slug, status, created_at, updated_at) "
                    "VALUES (:id, 'Legacy', 'legacy', 'active', :now, :now)"
                ),
                {"id": t_id, "now": now},
            )
            conn.execute(
                text(
                    "INSERT INTO users (id, email, password_hash, status, created_at, updated_at) "
                    "VALUES (:id, 'legacy@test.local', 'hash', 'active', :now, :now)"
                ),
                {"id": u_id, "now": now},
            )
            conn.execute(
                text(
                    "INSERT INTO memberships "
                    "(id, tenant_id, user_id, role, status, created_at, updated_at) "
                    "VALUES (:id, :tid, :uid, 'admin', 'active', :now, :now)"
                ),
                {"id": m_id, "tid": t_id, "uid": u_id, "now": now},
            )
    finally:
        sync_engine.dispose()

    command.upgrade(cfg, "20261217_0002")

    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.connect() as conn:
            role = conn.execute(text("SELECT role FROM memberships")).scalar_one()
            assert role == "tenant_admin"
    finally:
        sync_engine.dispose()

    command.downgrade(cfg, "20261217_0001")

    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.connect() as conn:
            role = conn.execute(text("SELECT role FROM memberships")).scalar_one()
            assert role == "admin"
    finally:
        sync_engine.dispose()


def test_migration_0005_updates_legacy_document_statuses(tmp_path: Path) -> None:
    """Verify 0005 updates legacy pending/archived document statuses cleanly."""
    db_file = tmp_path / "legacy_docs.db"
    async_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    cfg = make_alembic_config(async_url)

    command.upgrade(cfg, "20261217_0004")

    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.begin() as conn:
            t_id = uuid4().hex
            d_id = uuid4().hex
            now = "2026-12-17 10:00:00+00:00"
            conn.execute(
                text(
                    "INSERT INTO tenants (id, name, slug, status, created_at, updated_at) "
                    "VALUES (:id, 'DocTenant', 'doctenant', 'active', :now, :now)"
                ),
                {"id": t_id, "now": now},
            )
            conn.execute(
                text(
                    "INSERT INTO knowledge_documents "
                    "(id, tenant_id, filename, title, source_type, mime_type, storage_key, "
                    "content_hash, status, version, created_at, updated_at) "
                    "VALUES (:id, :tid, 'a.txt', 'A', 'upload', 'text/plain', 'tenants/x/a.txt', "
                    "'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', "
                    "'pending', 1, :now, :now)"
                ),
                {"id": d_id, "tid": t_id, "now": now},
            )
    finally:
        sync_engine.dispose()

    command.upgrade(cfg, "20261217_0005")

    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.connect() as conn:
            status_val = conn.execute(text("SELECT status FROM knowledge_documents")).scalar_one()
            assert status_val == "uploaded"
    finally:
        sync_engine.dispose()

    command.downgrade(cfg, "20261217_0004")

    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.connect() as conn:
            status_val = conn.execute(text("SELECT status FROM knowledge_documents")).scalar_one()
            assert status_val == "pending"
    finally:
        sync_engine.dispose()
