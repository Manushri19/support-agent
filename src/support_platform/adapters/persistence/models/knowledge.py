"""KnowledgeDocument and DocumentChunk (pgvector) SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    default_json_dict,
    str_enum_type,
)
from support_platform.adapters.persistence.types import EmbeddingVectorType, JSONBType
from support_platform.core.domain.enums import KnowledgeAccessScope, KnowledgeDocumentStatus


class KnowledgeDocumentModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Tenant-scoped knowledge source document."""

    __tablename__ = "knowledge_documents"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "content_hash",
            "version",
            name="uq_knowledge_documents_tenant_hash_version",
        ),
        Index("ix_knowledge_documents_tenant_status", "tenant_id", "status"),
        Index(
            "ix_knowledge_documents_tenant_retrieval",
            "tenant_id",
            "status",
            "access_scope",
            "document_type",
        ),
    )

    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    document_type: Mapped[str] = mapped_column(String(64), nullable=False, default="general")
    access_scope: Mapped[KnowledgeAccessScope] = mapped_column(
        str_enum_type(KnowledgeAccessScope, constraint_name="knowledge_access_scope"),
        nullable=False,
        default=KnowledgeAccessScope.PUBLIC,
    )
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[KnowledgeDocumentStatus] = mapped_column(
        str_enum_type(KnowledgeDocumentStatus, constraint_name="knowledge_document_status"),
        nullable=False,
        default=KnowledgeDocumentStatus.UPLOADED,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    parent_document_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_documents.id", ondelete="SET NULL"),
        nullable=True,
    )
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dimension: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    chunks: Mapped[list[DocumentChunkModel]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunkModel.chunk_index",
    )


class DocumentChunkModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Tenant-scoped knowledge chunk with pgvector embedding."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "document_id",
            "chunk_index",
            name="uq_document_chunks_tenant_doc_idx",
        ),
        Index("ix_document_chunks_tenant_document", "tenant_id", "document_id"),
    )

    document_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        EmbeddingVectorType(384),
        nullable=True,
    )
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dimension: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )

    document: Mapped[KnowledgeDocumentModel] = relationship(back_populates="chunks")
