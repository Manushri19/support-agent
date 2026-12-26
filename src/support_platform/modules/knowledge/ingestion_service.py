"""Asynchronous, retry-safe knowledge ingestion orchestrator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import structlog
from pydantic import JsonValue

from support_platform.core.domain.enums import KnowledgeDocumentStatus
from support_platform.core.ports.channels import AttachmentStoragePort
from support_platform.core.ports.knowledge import (
    DocumentChunker,
    DocumentParser,
    EmbeddingProvider,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import DomainValidationError, ResourceNotFoundError
from support_platform.shared.types import ActorType, utc_now

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class IngestionOutcome:
    document_id: UUID
    status: KnowledgeDocumentStatus
    chunk_count: int
    skipped: bool = False


class KnowledgeIngestionService:
    """Orchestrates parsing, chunking, embedding dimension checks, and atomic indexing."""

    def __init__(
        self,
        uow_factory: Callable[[], UnitOfWork],
        *,
        storage: AttachmentStoragePort,
        parser: DocumentParser,
        chunker: DocumentChunker,
        embedding_provider: EmbeddingProvider,
        expected_index_dimension: int = 384,
    ) -> None:
        self._uow_factory = uow_factory
        self._storage = storage
        self._parser = parser
        self._chunker = chunker
        self._embedding_provider = embedding_provider
        self._expected_index_dimension = expected_index_dimension

    async def ingest_document(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
        force_reindex: bool = False,
    ) -> IngestionOutcome:
        """Execute retry-safe ingestion for a single tenant-scoped knowledge document."""
        model_info = self._embedding_provider.model_info

        async with self._uow_factory() as uow:
            doc = await uow.knowledge.get_document(
                tenant_id=tenant_id,
                document_id=document_id,
            )
            if doc is None:
                raise ResourceNotFoundError("Knowledge document not found in tenant scope.")
            if doc.status == KnowledgeDocumentStatus.DELETED:
                return IngestionOutcome(
                    document_id=doc.id,
                    status=KnowledgeDocumentStatus.DELETED,
                    chunk_count=0,
                    skipped=True,
                )
            if (
                not force_reindex
                and doc.status == KnowledgeDocumentStatus.INDEXED
                and doc.embedding_model == model_info.model_name
                and doc.embedding_dimension == model_info.dimension
                and doc.embedding_version == model_info.version
            ):
                return IngestionOutcome(
                    document_id=doc.id,
                    status=KnowledgeDocumentStatus.INDEXED,
                    chunk_count=doc.chunk_count,
                    skipped=True,
                )

            existing_dim = await uow.knowledge.get_indexed_embedding_dimension(tenant_id=tenant_id)
            if model_info.dimension != self._expected_index_dimension or (
                existing_dim is not None and existing_dim != model_info.dimension
            ):
                err = (
                    f"Incompatible embedding dimension {model_info.dimension} "
                    f"(expected index dimension={self._expected_index_dimension}, "
                    f"existing={existing_dim})."
                )
                await uow.knowledge.update_document_status(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    status=KnowledgeDocumentStatus.FAILED,
                    error_message=err,
                )
                raise DomainValidationError(err)

            await uow.knowledge.update_document_status(
                tenant_id=tenant_id,
                document_id=document_id,
                status=KnowledgeDocumentStatus.PROCESSING,
                error_message=None,
            )

        try:
            raw_bytes = await self._storage.get_bytes(
                tenant_id=tenant_id,
                key=doc.storage_key,
            )
            parsed = self._parser.parse(
                filename=doc.filename,
                mime_type=doc.mime_type,
                content_bytes=raw_bytes,
            )
            candidates = self._chunker.chunk(parsed)
            if not candidates:
                raise DomainValidationError("Chunker produced zero chunks for document.")

            vectors = await self._embedding_provider.embed_documents(
                [c.content for c in candidates]
            )
            if len(vectors) != len(candidates):
                raise DomainValidationError(
                    f"Embedding count {len(vectors)} does not match chunk count {len(candidates)}."
                )
            for vec in vectors:
                if len(vec) != self._expected_index_dimension or len(vec) != model_info.dimension:
                    raise DomainValidationError(
                        f"Vector dimension {len(vec)} violates index dimension "
                        f"{self._expected_index_dimension}."
                    )

            chunk_rows: list[tuple[int, str, int, list[float] | None, dict[str, JsonValue]]] = []
            for candidate, vector in zip(candidates, vectors, strict=True):
                enriched_meta: dict[str, JsonValue] = dict(candidate.metadata)
                enriched_meta["document_title"] = doc.title
                enriched_meta["filename"] = doc.filename
                enriched_meta["document_type"] = doc.document_type
                enriched_meta["access_scope"] = str(doc.access_scope)
                if doc.source_uri is not None:
                    enriched_meta["source_uri"] = doc.source_uri
                enriched_meta["document_version"] = doc.version
                enriched_meta["embedding_model"] = model_info.model_name
                enriched_meta["embedding_dimension"] = model_info.dimension
                enriched_meta["embedding_version"] = model_info.version
                chunk_rows.append(
                    (
                        candidate.chunk_index,
                        candidate.content,
                        candidate.token_count,
                        vector,
                        enriched_meta,
                    )
                )

            now = utc_now()
            async with self._uow_factory() as uow:
                latest_doc = await uow.knowledge.get_document(
                    tenant_id=tenant_id,
                    document_id=document_id,
                )
                if latest_doc is None or latest_doc.status == KnowledgeDocumentStatus.DELETED:
                    return IngestionOutcome(
                        document_id=document_id,
                        status=KnowledgeDocumentStatus.DELETED,
                        chunk_count=0,
                        skipped=True,
                    )

                await uow.knowledge.delete_chunks_for_document(
                    tenant_id=tenant_id,
                    document_id=document_id,
                )
                created_chunks = await uow.knowledge.add_chunks(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    chunks=chunk_rows,
                    embedding_model=model_info.model_name,
                    embedding_dimension=model_info.dimension,
                    embedding_version=model_info.version,
                )
                await uow.knowledge.update_document_status(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    status=KnowledgeDocumentStatus.INDEXED,
                    error_message=None,
                    chunk_count=len(created_chunks),
                    embedding_model=model_info.model_name,
                    embedding_dimension=model_info.dimension,
                    embedding_version=model_info.version,
                )
                if latest_doc.parent_document_id is not None:
                    await uow.knowledge.delete_chunks_for_document(
                        tenant_id=tenant_id,
                        document_id=latest_doc.parent_document_id,
                    )
                await uow.audit_events.append(
                    tenant_id=tenant_id,
                    actor_type=ActorType.SYSTEM,
                    actor_id="knowledge-ingestion-worker",
                    event_type="knowledge_document.indexed",
                    resource_type="knowledge_document",
                    resource_id=str(document_id),
                    details={
                        "chunk_count": len(created_chunks),
                        "embedding_model": model_info.model_name,
                        "embedding_dimension": model_info.dimension,
                        "embedding_version": model_info.version,
                    },
                    occurred_at=now,
                )

            logger.info(
                "knowledge_document_indexed",
                tenant_id=str(tenant_id),
                document_id=str(document_id),
                chunk_count=len(created_chunks),
                embedding_model=model_info.model_name,
            )
            return IngestionOutcome(
                document_id=document_id,
                status=KnowledgeDocumentStatus.INDEXED,
                chunk_count=len(created_chunks),
            )
        except Exception as exc:
            async with self._uow_factory() as uow:
                latest = await uow.knowledge.get_document(
                    tenant_id=tenant_id,
                    document_id=document_id,
                )
                if latest is not None and latest.status != KnowledgeDocumentStatus.DELETED:
                    await uow.knowledge.update_document_status(
                        tenant_id=tenant_id,
                        document_id=document_id,
                        status=KnowledgeDocumentStatus.FAILED,
                        error_message=str(exc)[:1024],
                    )
                    await uow.audit_events.append(
                        tenant_id=tenant_id,
                        actor_type=ActorType.SYSTEM,
                        actor_id="knowledge-ingestion-worker",
                        event_type="knowledge_document.ingestion_failed",
                        resource_type="knowledge_document",
                        resource_id=str(document_id),
                        details={"error_type": type(exc).__name__},
                        occurred_at=utc_now(),
                    )
            raise
