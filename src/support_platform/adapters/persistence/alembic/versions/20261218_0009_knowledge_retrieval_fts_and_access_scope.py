"""Add document_type, access_scope, retrieval index, and PostgreSQL FTS tsvector/GIN.

Revision ID: 20261218_0009
Revises: 20261218_0008
Create Date: 2026-12-18 22:30:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261218_0009"
down_revision: str | Sequence[str] | None = "20261218_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _is_postgresql() -> bool:
    return op.get_context().dialect.name == "postgresql"


def upgrade() -> None:
    op.add_column(
        "knowledge_documents",
        sa.Column(
            "document_type",
            sa.String(length=64),
            nullable=False,
            server_default="general",
        ),
    )
    op.add_column(
        "knowledge_documents",
        sa.Column(
            "access_scope",
            sa.String(length=64),
            nullable=False,
            server_default="public",
        ),
    )

    constraint_name = op.f("ck_knowledge_documents_knowledge_access_scope")
    allowed_sql = "access_scope IN ('public', 'internal', 'restricted')"
    if op.get_context().dialect.name == "sqlite":
        with op.batch_alter_table("knowledge_documents", recreate="always") as batch_op:
            batch_op.create_check_constraint(constraint_name, allowed_sql)
    else:
        op.create_check_constraint(constraint_name, "knowledge_documents", allowed_sql)

    op.create_index(
        "ix_knowledge_documents_tenant_retrieval",
        "knowledge_documents",
        ["tenant_id", "status", "access_scope", "document_type"],
    )

    if _is_postgresql():
        op.execute(
            "ALTER TABLE document_chunks "
            "ADD COLUMN content_tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED"
        )
        op.execute(
            "CREATE INDEX ix_document_chunks_content_tsv_gin "
            "ON document_chunks USING gin (content_tsv)"
        )


def downgrade() -> None:
    if _is_postgresql():
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_content_tsv_gin")
        op.execute("ALTER TABLE document_chunks DROP COLUMN IF EXISTS content_tsv")

    op.drop_index("ix_knowledge_documents_tenant_retrieval", table_name="knowledge_documents")

    constraint_name = op.f("ck_knowledge_documents_knowledge_access_scope")
    if op.get_context().dialect.name == "sqlite":
        with op.batch_alter_table("knowledge_documents", recreate="always") as batch_op:
            batch_op.drop_constraint(constraint_name, type_="check")
    else:
        op.drop_constraint(constraint_name, "knowledge_documents", type_="check")

    op.drop_column("knowledge_documents", "access_scope")
    op.drop_column("knowledge_documents", "document_type")
