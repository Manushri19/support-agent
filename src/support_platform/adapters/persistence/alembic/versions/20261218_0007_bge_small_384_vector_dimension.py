"""Switch pgvector document_chunks.embedding column to 384 dimensions for BAAI/bge-small-en-v1.5.

Revision ID: 20261218_0007
Revises: 20261218_0006
Create Date: 2026-12-18 16:00:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "20261218_0007"
down_revision: str | Sequence[str] | None = "20261218_0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _is_postgresql() -> bool:
    return op.get_context().dialect.name == "postgresql"


def upgrade() -> None:
    if _is_postgresql():
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw")
        op.execute(
            "UPDATE document_chunks "
            "SET embedding = NULL, embedding_model = NULL, "
            "embedding_dimension = NULL, embedding_version = NULL "
            "WHERE embedding_dimension IS DISTINCT FROM 384"
        )
        op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(384) USING NULL")
        op.execute(
            "CREATE INDEX ix_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
        )


def downgrade() -> None:
    if _is_postgresql():
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw")
        op.execute(
            "UPDATE document_chunks "
            "SET embedding = NULL, embedding_model = NULL, "
            "embedding_dimension = NULL, embedding_version = NULL "
            "WHERE embedding_dimension IS DISTINCT FROM 1024"
        )
        op.execute(
            "ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1024) USING NULL"
        )
        op.execute(
            "CREATE INDEX ix_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
        )
