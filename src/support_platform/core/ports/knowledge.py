"""Knowledge parsing, chunking, embedding, ingestion, and task-dispatch ports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

from pydantic import JsonValue

from support_platform.core.domain.contracts import (
    DocumentIngestCommand,
    RetrievalQuery,
    RetrievalResult,
)
from support_platform.shared.types import TenantContext


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """Structural unit extracted from a knowledge document."""

    text: str
    section_type: str = "paragraph"
    headings: list[str] = field(default_factory=list)
    page_number: int | None = None
    is_table: bool = False
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Result returned by a DocumentParser implementation."""

    sections: list[ParsedSection]
    parser_name: str
    page_count: int | None = None


@dataclass(frozen=True, slots=True)
class ChunkCandidate:
    """Chunk produced by a DocumentChunker prior to embedding."""

    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EmbeddingModelInfo:
    """Identifies the embedding model configuration recorded on indexed documents and chunks."""

    model_name: str
    dimension: int
    version: str


@runtime_checkable
class DocumentParser(Protocol):
    """Parses raw PDF, DOCX, TXT, Markdown, or HTML bytes into structural sections."""

    def parse(self, *, filename: str, mime_type: str, content_bytes: bytes) -> ParsedDocument: ...


@runtime_checkable
class DocumentChunker(Protocol):
    """Splits a ParsedDocument into structure-aware chunks with overlap."""

    def chunk(self, parsed: ParsedDocument) -> list[ChunkCandidate]: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Provider-agnostic vector embedding generator."""

    @property
    def dimensions(self) -> int: ...

    @property
    def model_info(self) -> EmbeddingModelInfo: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class IngestionTaskDispatcher(Protocol):
    """Dispatches asynchronous document ingestion tasks (e.g. via Celery)."""

    def enqueue_ingest(
        self, *, tenant_id: UUID, document_id: UUID, force_reindex: bool = False
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """Candidate passage passed to an optional Reranker implementation."""

    chunk_id: UUID
    document_id: UUID
    content: str
    document_title: str
    initial_score: float
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Scored candidate returned by an optional Reranker."""

    chunk_id: UUID
    score: float
    rank: int


@runtime_checkable
class Reranker(Protocol):
    """Optional post-fusion reranker interface (cross-encoder, API, or lexical)."""

    @property
    def name(self) -> str: ...

    async def rerank(
        self,
        *,
        query_text: str,
        candidates: list[RerankCandidate],
        top_n: int,
    ) -> list[RerankResult]: ...


@runtime_checkable
class KnowledgeIngestor(Protocol):
    """Extracts, chunks, embeds, and indexes a tenant knowledge document."""

    async def ingest(self, command: DocumentIngestCommand) -> int: ...


@runtime_checkable
class KnowledgeRetriever(Protocol):
    """Tenant-scoped hybrid knowledge retriever."""

    async def retrieve(
        self,
        ctx: TenantContext,
        query: RetrievalQuery | str,
    ) -> RetrievalResult: ...
