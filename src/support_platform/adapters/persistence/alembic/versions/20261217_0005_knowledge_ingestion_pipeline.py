"""Add knowledge ingestion statuses, versioning, and embedding metadata columns.

Revision ID: 20261217_0005
Revises: 20261217_0004
Create Date: 2026-12-17 23:55:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261217_0005"
down_revision: str | Sequence[str] | None = "20261217_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _replace_document_status_check(allowed_sql: str, updates: list[str]) -> None:
    constraint_name = op.f("ck_knowledge_documents_knowledge_document_status")
    if op.get_context().dialect.name == "sqlite":
        with op.batch_alter_table("knowledge_documents", recreate="always") as batch_op:
            batch_op.drop_constraint(constraint_name, type_="check")
        for stmt in updates:
            op.execute(stmt)
        with op.batch_alter_table("knowledge_documents", recreate="always") as batch_op:
            batch_op.create_check_constraint(constraint_name, allowed_sql)
    else:
        op.drop_constraint(constraint_name, "knowledge_documents", type_="check")
        for stmt in updates:
            op.execute(stmt)
        op.create_check_constraint(constraint_name, "knowledge_documents", allowed_sql)


def upgrade() -> None:
    _replace_document_status_check(
        "status IN ('uploaded', 'processing', 'indexed', 'failed', 'deleted')",
        [
            "UPDATE knowledge_documents SET status = 'uploaded' WHERE status = 'pending'",
            "UPDATE knowledge_documents SET status = 'deleted' WHERE status = 'archived'",
        ],
    )

    op.add_column(
        "knowledge_documents",
        sa.Column("parent_document_id", sa.Uuid(), nullable=True),
    )
    op.add_column(
        "knowledge_documents",
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "knowledge_documents",
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "knowledge_documents",
        sa.Column("embedding_dimension", sa.Integer(), nullable=True),
    )
    op.add_column(
        "knowledge_documents",
        sa.Column("embedding_version", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "knowledge_documents",
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )

    if op.get_context().dialect.name != "sqlite":
        op.create_foreign_key(
            op.f("fk_knowledge_documents_parent_document_id_knowledge_documents"),
            "knowledge_documents",
            "knowledge_documents",
            ["parent_document_id"],
            ["id"],
            ondelete="SET NULL",
        )

    op.add_column(
        "document_chunks",
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_dimension", sa.Integer(), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_version", sa.String(length=64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("document_chunks", "embedding_version")
    op.drop_column("document_chunks", "embedding_dimension")
    op.drop_column("document_chunks", "embedding_model")

    if op.get_context().dialect.name != "sqlite":
        op.drop_constraint(
            op.f("fk_knowledge_documents_parent_document_id_knowledge_documents"),
            "knowledge_documents",
            type_="foreignkey",
        )

    op.drop_column("knowledge_documents", "deleted_at")
    op.drop_column("knowledge_documents", "embedding_version")
    op.drop_column("knowledge_documents", "embedding_dimension")
    op.drop_column("knowledge_documents", "embedding_model")
    op.drop_column("knowledge_documents", "chunk_count")
    op.drop_column("knowledge_documents", "parent_document_id")

    _replace_document_status_check(
        "status IN ('pending', 'processing', 'indexed', 'failed', 'archived')",
        [
            "UPDATE knowledge_documents SET status = 'pending' WHERE status = 'uploaded'",
            "UPDATE knowledge_documents SET status = 'archived' WHERE status = 'deleted'",
        ],
    )
