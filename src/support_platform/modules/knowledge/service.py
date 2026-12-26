"""Tenant-scoped knowledge document upload, versioning, re-indexing, and deletion service."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import PurePosixPath
from uuid import UUID, uuid4

from pydantic import JsonValue

from support_platform.core.domain.entities import DocumentChunk, KnowledgeDocument
from support_platform.core.domain.enums import KnowledgeAccessScope, KnowledgeDocumentStatus
from support_platform.core.ports.channels import AttachmentStoragePort
from support_platform.core.ports.knowledge import IngestionTaskDispatcher
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import (
    DomainValidationError,
    IdempotencyConflictError,
    ResourceNotFoundError,
)
from support_platform.shared.types import TenantContext, utc_now

_ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
}

_ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "text/html",
        "application/octet-stream",
    }
)


def _sanitize_filename(filename: str) -> str:
    base = PurePosixPath(filename.replace("\\", "/")).name.strip()
    if not base or base in (".", ".."):
        raise DomainValidationError("Invalid document filename.")
    cleaned = "".join(c if (c.isalnum() or c in "._-") else "_" for c in base)
    return cleaned[:255]


class KnowledgeService:
    """Coordinates document upload validation, MinIO storage, versioning, and deletion."""

    def __init__(
        self,
        uow_factory: Callable[[], UnitOfWork],
        *,
        storage: AttachmentStoragePort | None = None,
        task_dispatcher: IngestionTaskDispatcher | None = None,
        max_file_bytes: int = 26_214_400,
    ) -> None:
        self._uow_factory = uow_factory
        self._storage = storage
        self._task_dispatcher = task_dispatcher
        self._max_file_bytes = max_file_bytes

    async def upload_document(
        self,
        ctx: TenantContext,
        *,
        filename: str,
        content_type: str | None,
        content_bytes: bytes,
        title: str | None = None,
        source_uri: str | None = None,
        document_type: str = "general",
        access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC,
        replaces_document_id: UUID | None = None,
    ) -> KnowledgeDocument:
        """Validate file, detect duplicates, store in MinIO, persist metadata, and enqueue task."""
        if self._storage is None:
            raise DomainValidationError("Object storage is not configured for document upload.")

        safe_name = _sanitize_filename(filename)
        ext = PurePosixPath(safe_name).suffix.lower()
        if ext not in _ALLOWED_EXTENSIONS:
            raise DomainValidationError(
                "Unsupported file extension. Allowed: .pdf, .docx, .txt, .md, .markdown, .html."
            )

        if not content_bytes:
            raise DomainValidationError("Uploaded document file cannot be empty.")
        if len(content_bytes) > self._max_file_bytes:
            raise DomainValidationError(
                f"Uploaded document exceeds maximum allowed size ({self._max_file_bytes} bytes)."
            )

        normalized_mime = (
            (content_type or _ALLOWED_EXTENSIONS[ext]).split(";", 1)[0].strip().lower()
        )
        if normalized_mime not in _ALLOWED_MIME_TYPES:
            raise DomainValidationError(f"Unsupported MIME type '{normalized_mime}'.")
        if normalized_mime == "application/octet-stream":
            normalized_mime = _ALLOWED_EXTENSIONS[ext]

        content_hash = hashlib.sha256(content_bytes).hexdigest()
        doc_title = (title or PurePosixPath(safe_name).stem or safe_name).strip()[:256]
        now = utc_now()

        async with self._uow_factory() as uow:
            existing_active = await uow.knowledge.find_active_by_hash(
                tenant_id=ctx.tenant_id,
                content_hash=content_hash,
            )
            if existing_active is not None:
                raise IdempotencyConflictError(
                    f"Duplicate upload: identical document '{existing_active.id}' already exists."
                )

            version = (
                await uow.knowledge.get_max_version_for_hash(
                    tenant_id=ctx.tenant_id,
                    content_hash=content_hash,
                )
                + 1
            )
            if replaces_document_id is not None:
                parent_doc = await uow.knowledge.get_document(
                    tenant_id=ctx.tenant_id,
                    document_id=replaces_document_id,
                )
                if parent_doc is None or parent_doc.status == KnowledgeDocumentStatus.DELETED:
                    raise ResourceNotFoundError("Parent document to replace not found.")
                version = max(version, parent_doc.version + 1)

        storage_key = f"tenants/{ctx.tenant_id}/knowledge/{uuid4()}/v{version}/{safe_name}"
        stored_key = await self._storage.put_bytes(
            tenant_id=ctx.tenant_id,
            key=storage_key,
            data=content_bytes,
            mime_type=normalized_mime,
        )

        try:
            async with self._uow_factory() as uow:
                doc = await uow.knowledge.create_document(
                    tenant_id=ctx.tenant_id,
                    filename=safe_name,
                    title=doc_title,
                    source_type="upload",
                    source_uri=source_uri,
                    mime_type=normalized_mime,
                    storage_key=stored_key,
                    content_hash=content_hash,
                    document_type=document_type.strip() or "general",
                    access_scope=access_scope,
                    status=KnowledgeDocumentStatus.UPLOADED,
                    version=version,
                    parent_document_id=replaces_document_id,
                )
                await uow.outbox.enqueue(
                    tenant_id=ctx.tenant_id,
                    event_type="knowledge.ingest_requested",
                    aggregate_type="knowledge_document",
                    aggregate_id=doc.id,
                    payload={"document_id": str(doc.id), "version": doc.version},
                    available_at=now,
                )
                await uow.audit_events.append(
                    tenant_id=ctx.tenant_id,
                    actor_type=ctx.actor_type,
                    actor_id=ctx.actor_id,
                    event_type="knowledge_document.uploaded",
                    resource_type="knowledge_document",
                    resource_id=str(doc.id),
                    details={"version": doc.version, "content_hash": doc.content_hash},
                    occurred_at=now,
                )
        except Exception:
            await self._storage.delete_bytes(tenant_id=ctx.tenant_id, key=stored_key)
            raise

        if self._task_dispatcher is not None:
            self._task_dispatcher.enqueue_ingest(
                tenant_id=ctx.tenant_id,
                document_id=doc.id,
                force_reindex=False,
            )
        return doc

    async def register_document(
        self,
        ctx: TenantContext,
        *,
        filename: str,
        title: str,
        source_type: str,
        source_uri: str | None,
        mime_type: str,
        storage_key: str,
        content_hash: str,
        document_type: str = "general",
        access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC,
        version: int = 1,
    ) -> KnowledgeDocument:
        """Register a pre-stored knowledge document and emit an ingestion outbox event."""
        now = utc_now()
        async with self._uow_factory() as uow:
            doc = await uow.knowledge.create_document(
                tenant_id=ctx.tenant_id,
                filename=filename,
                title=title,
                source_type=source_type,
                source_uri=source_uri,
                mime_type=mime_type,
                storage_key=storage_key,
                content_hash=content_hash,
                document_type=document_type.strip() or "general",
                access_scope=access_scope,
                status=KnowledgeDocumentStatus.UPLOADED,
                version=version,
            )
            await uow.outbox.enqueue(
                tenant_id=ctx.tenant_id,
                event_type="knowledge.ingest_requested",
                aggregate_type="knowledge_document",
                aggregate_id=doc.id,
                payload={"document_id": str(doc.id)},
                available_at=now,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="knowledge_document.registered",
                resource_type="knowledge_document",
                resource_id=str(doc.id),
                details={"version": doc.version},
                occurred_at=now,
            )
            return doc

    async def store_indexed_chunks(
        self,
        ctx: TenantContext,
        *,
        document_id: UUID,
        chunks: list[tuple[int, str, int, list[float] | None, dict[str, JsonValue]]],
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        embedding_version: str | None = None,
    ) -> tuple[KnowledgeDocument, list[DocumentChunk]]:
        """Persist document chunks and mark the document indexed in one transaction."""
        async with self._uow_factory() as uow:
            created_chunks = await uow.knowledge.add_chunks(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
                chunks=chunks,
                embedding_model=embedding_model,
                embedding_dimension=embedding_dimension,
                embedding_version=embedding_version,
            )
            updated_doc = await uow.knowledge.update_document_status(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
                status=KnowledgeDocumentStatus.INDEXED,
                chunk_count=len(created_chunks),
                embedding_model=embedding_model,
                embedding_dimension=embedding_dimension,
                embedding_version=embedding_version,
            )
            return updated_doc, created_chunks

    async def list_documents(
        self,
        ctx: TenantContext,
        *,
        include_deleted: bool = False,
        status: KnowledgeDocumentStatus | None = None,
        document_type: str | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> list[KnowledgeDocument]:
        async with self._uow_factory() as uow:
            return await uow.knowledge.list_documents(
                tenant_id=ctx.tenant_id,
                include_deleted=include_deleted,
                status=status,
                document_type=document_type,
                access_scope=access_scope,
            )

    async def get_document(self, ctx: TenantContext, *, document_id: UUID) -> KnowledgeDocument:
        async with self._uow_factory() as uow:
            doc = await uow.knowledge.get_document(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
            )
        if doc is None:
            raise ResourceNotFoundError("Knowledge document not found.")
        return doc

    async def list_document_chunks(
        self, ctx: TenantContext, *, document_id: UUID
    ) -> list[DocumentChunk]:
        async with self._uow_factory() as uow:
            doc = await uow.knowledge.get_document(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
            )
            if doc is None:
                raise ResourceNotFoundError("Knowledge document not found.")
            return await uow.knowledge.list_chunks(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
            )

    async def request_reindex(self, ctx: TenantContext, *, document_id: UUID) -> KnowledgeDocument:
        """Schedule retry-safe re-indexing of an existing non-deleted document."""
        now = utc_now()
        async with self._uow_factory() as uow:
            doc = await uow.knowledge.get_document(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
            )
            if doc is None:
                raise ResourceNotFoundError("Knowledge document not found.")
            if doc.status == KnowledgeDocumentStatus.DELETED:
                raise DomainValidationError("Cannot re-index a deleted knowledge document.")

            updated = await uow.knowledge.update_document_status(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
                status=KnowledgeDocumentStatus.UPLOADED,
                error_message=None,
            )
            await uow.outbox.enqueue(
                tenant_id=ctx.tenant_id,
                event_type="knowledge.reindex_requested",
                aggregate_type="knowledge_document",
                aggregate_id=updated.id,
                payload={"document_id": str(updated.id), "force_reindex": True},
                available_at=now,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="knowledge_document.reindex_requested",
                resource_type="knowledge_document",
                resource_id=str(updated.id),
                details={},
                occurred_at=now,
            )

        if self._task_dispatcher is not None:
            self._task_dispatcher.enqueue_ingest(
                tenant_id=ctx.tenant_id,
                document_id=updated.id,
                force_reindex=True,
            )
        return updated

    async def delete_document(self, ctx: TenantContext, *, document_id: UUID) -> KnowledgeDocument:
        """Delete document chunks from pgvector, mark document deleted, and purge object storage."""
        now = utc_now()
        async with self._uow_factory() as uow:
            doc = await uow.knowledge.get_document(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
            )
            if doc is None:
                raise ResourceNotFoundError("Knowledge document not found.")
            if doc.status == KnowledgeDocumentStatus.DELETED:
                return doc

            removed_chunks = await uow.knowledge.delete_chunks_for_document(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
            )
            deleted_doc = await uow.knowledge.mark_deleted(
                tenant_id=ctx.tenant_id,
                document_id=document_id,
                deleted_at=now,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="knowledge_document.deleted",
                resource_type="knowledge_document",
                resource_id=str(deleted_doc.id),
                details={"removed_chunks": removed_chunks},
                occurred_at=now,
            )

        if self._storage is not None:
            await self._storage.delete_bytes(tenant_id=ctx.tenant_id, key=deleted_doc.storage_key)

        return deleted_doc
