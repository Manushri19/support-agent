"""Channel-agnostic hybrid Knowledge Retrieval Service with Reciprocal Rank Fusion."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import structlog
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from support_platform.core.domain.contracts import (
    RetrievalDiagnostics,
    RetrievalQuery,
    RetrievalResult,
    RetrievalTiming,
    RetrievedChunk,
    RetrievedDocumentRef,
)
from support_platform.core.domain.entities import KnowledgeSearchHit
from support_platform.core.domain.enums import KnowledgeAccessScope, RetrievalMethod
from support_platform.core.ports.knowledge import (
    EmbeddingProvider,
    RerankCandidate,
    Reranker,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import (
    DomainValidationError,
    ExternalTransientError,
    RateLimitExceededError,
    TenantAccessDeniedError,
)
from support_platform.shared.types import TenantContext

logger = structlog.get_logger(__name__)


class KnowledgeRetrievalConfig(BaseModel):
    """Configurable retrieval, RRF fusion, threshold, and reranking settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_top_k: int = Field(default=6, ge=1, le=50)
    max_top_k: int = Field(default=20, ge=1, le=50)
    default_vector_candidate_limit: int = Field(default=25, ge=1, le=200)
    default_fts_candidate_limit: int = Field(default=25, ge=1, le=200)
    max_candidate_limit: int = Field(default=100, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    vector_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    fts_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    default_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    default_min_vector_similarity: float = Field(default=0.25, ge=0.0, le=1.0)
    rerank_candidate_limit: int = Field(default=20, ge=1, le=100)
    reranker_fail_open: bool = True
    embedding_fail_open: bool = False
    strict_embedding_model_match: bool = False


@dataclass(slots=True)
class _FusedCandidate:
    hit: KnowledgeSearchHit
    vector_score: float | None = None
    fts_score: float | None = None
    vector_rank: int | None = None
    fts_rank: int | None = None
    rrf_score: float = 0.0
    normalized_rrf_score: float = 0.0
    rerank_score: float | None = None
    reranked: bool = False

    @property
    def retrieval_method(self) -> RetrievalMethod:
        if self.vector_rank is not None and self.fts_rank is not None:
            return RetrievalMethod.HYBRID
        if self.vector_rank is not None:
            return RetrievalMethod.VECTOR
        return RetrievalMethod.FULL_TEXT


def _extract_pages(metadata: dict[str, JsonValue]) -> tuple[int | None, list[int]]:
    pages: list[int] = []
    raw_pages = metadata.get("page_numbers")
    if isinstance(raw_pages, list):
        for item in raw_pages:
            if isinstance(item, int) and not isinstance(item, bool):
                pages.append(item)
    raw_single = metadata.get("page_number")
    if isinstance(raw_single, int) and not isinstance(raw_single, bool) and raw_single not in pages:
        pages.insert(0, raw_single)
    return (pages[0] if pages else None), pages


def _extract_heading_and_section(
    metadata: dict[str, JsonValue],
) -> tuple[str | None, list[str], str | None]:
    headings: list[str] = []
    raw_headings = metadata.get("headings")
    if isinstance(raw_headings, list):
        for item in raw_headings:
            if isinstance(item, str) and item.strip():
                headings.append(item.strip())

    raw_heading = metadata.get("heading")
    heading: str | None = (
        raw_heading.strip()
        if isinstance(raw_heading, str) and raw_heading.strip()
        else (" > ".join(headings) if headings else None)
    )

    raw_section = metadata.get("section")
    section: str | None = None
    if isinstance(raw_section, str) and raw_section.strip():
        section = raw_section.strip()
    elif heading is not None:
        section = heading
    else:
        raw_types = metadata.get("section_types")
        if isinstance(raw_types, list):
            for st in raw_types:
                if isinstance(st, str) and st.strip():
                    section = st.strip()
                    break

    return heading, headings, section


def _fuse_reciprocal_rank(
    *,
    vector_hits: list[KnowledgeSearchHit],
    fts_hits: list[KnowledgeSearchHit],
    rrf_k: int,
    vector_weight: float,
    fts_weight: float,
) -> list[_FusedCandidate]:
    merged: dict[UUID, _FusedCandidate] = {}

    for hit in vector_hits:
        cid = hit.chunk.id
        entry = merged.get(cid)
        if entry is None:
            entry = _FusedCandidate(hit=hit)
            merged[cid] = entry
        entry.vector_score = hit.similarity_score
        entry.vector_rank = hit.rank
        entry.rrf_score += vector_weight / (rrf_k + hit.rank)

    for hit in fts_hits:
        cid = hit.chunk.id
        entry = merged.get(cid)
        if entry is None:
            entry = _FusedCandidate(hit=hit)
            merged[cid] = entry
        entry.fts_score = hit.similarity_score
        entry.fts_rank = hit.rank
        entry.rrf_score += fts_weight / (rrf_k + hit.rank)

    max_possible_rrf = (vector_weight + fts_weight) / (rrf_k + 1)
    candidates = list(merged.values())
    for cand in candidates:
        if max_possible_rrf > 0.0:
            cand.normalized_rrf_score = max(0.0, min(1.0, cand.rrf_score / max_possible_rrf))
        else:
            cand.normalized_rrf_score = 0.0

    candidates.sort(
        key=lambda c: (
            -c.rrf_score,
            -(c.vector_score or 0.0),
            -(c.fts_score or 0.0),
            c.hit.chunk.chunk_index,
        )
    )
    return candidates


class KnowledgeRetrievalService:
    """Reusable hybrid KnowledgeRetriever combining pgvector + PostgreSQL FTS via RRF."""

    def __init__(
        self,
        uow_factory: Callable[[], UnitOfWork],
        *,
        embedding_provider: EmbeddingProvider,
        reranker: Reranker | None = None,
        config: KnowledgeRetrievalConfig | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._embedding_provider = embedding_provider
        self._reranker = reranker
        self._config = config or KnowledgeRetrievalConfig()

    async def retrieve(
        self,
        ctx: TenantContext,
        query: RetrievalQuery | str,
    ) -> RetrievalResult:
        """Execute tenant-scoped hybrid retrieval and return structured passages + diagnostics."""
        total_start = time.perf_counter()

        normalized_query = RetrievalQuery(query_text=query) if isinstance(query, str) else query
        if normalized_query.tenant_id is not None and normalized_query.tenant_id != ctx.tenant_id:
            raise TenantAccessDeniedError(
                "RetrievalQuery tenant_id does not match authenticated TenantContext."
            )

        query_text = normalized_query.query_text.strip()
        if not query_text:
            raise DomainValidationError("Retrieval query text cannot be empty.")

        access_scopes: list[KnowledgeAccessScope] = list(
            dict.fromkeys(normalized_query.access_scopes)
        )
        if not access_scopes:
            raise DomainValidationError("At least one access_scope must be provided.")

        document_types: list[str] = [
            dt.strip() for dt in dict.fromkeys(normalized_query.document_types) if dt.strip()
        ]

        cfg = self._config
        effective_top_k = min(normalized_query.top_k or cfg.default_top_k, cfg.max_top_k)
        effective_vector_limit = min(
            normalized_query.vector_candidate_limit
            or max(cfg.default_vector_candidate_limit, effective_top_k * 3),
            cfg.max_candidate_limit,
        )
        effective_fts_limit = min(
            normalized_query.fts_candidate_limit
            or max(cfg.default_fts_candidate_limit, effective_top_k * 3),
            cfg.max_candidate_limit,
        )
        min_score = (
            normalized_query.min_score
            if normalized_query.min_score is not None
            else cfg.default_min_score
        )
        min_vec_sim = (
            normalized_query.min_vector_similarity
            if normalized_query.min_vector_similarity is not None
            else cfg.default_min_vector_similarity
        )

        model_info = self._embedding_provider.model_info

        # 1. Generate query embedding via configured replaceable EmbeddingProvider
        embed_start = time.perf_counter()
        query_embedding: list[float] | None = None
        if cfg.vector_weight > 0.0:
            try:
                vec = await self._embedding_provider.embed_query(query_text)
                if len(vec) != model_info.dimension:
                    raise DomainValidationError(
                        f"Query embedding dimension {len(vec)} does not match configured "
                        f"{model_info.dimension}."
                    )
                query_embedding = vec
            except (ExternalTransientError, RateLimitExceededError):
                if not cfg.embedding_fail_open:
                    raise
                logger.warning(
                    "knowledge_retrieval_embedding_fallback_to_fts",
                    tenant_id=str(ctx.tenant_id),
                    embedding_model=model_info.model_name,
                )
        embedding_ms = (time.perf_counter() - embed_start) * 1000.0

        # 2. Query PostgreSQL/pgvector vector similarity + PostgreSQL full-text search
        vector_hits: list[KnowledgeSearchHit] = []
        fts_hits: list[KnowledgeSearchHit] = []
        vector_ms = 0.0
        fts_ms = 0.0
        metadata_filters = normalized_query.metadata_filters or None

        async with self._uow_factory() as uow:
            if query_embedding is not None and cfg.vector_weight > 0.0:
                vec_start = time.perf_counter()
                vector_hits = await uow.knowledge.vector_search(
                    tenant_id=ctx.tenant_id,
                    query_embedding=query_embedding,
                    limit=effective_vector_limit,
                    access_scopes=access_scopes,
                    document_types=document_types or None,
                    min_similarity=min_vec_sim,
                    embedding_model=model_info.model_name,
                    strict_embedding_model_match=cfg.strict_embedding_model_match,
                    metadata_filters=metadata_filters,
                )
                vector_ms = (time.perf_counter() - vec_start) * 1000.0

            if cfg.fts_weight > 0.0:
                fts_start = time.perf_counter()
                fts_hits = await uow.knowledge.full_text_search(
                    tenant_id=ctx.tenant_id,
                    query_text=query_text,
                    limit=effective_fts_limit,
                    access_scopes=access_scopes,
                    document_types=document_types or None,
                    metadata_filters=metadata_filters,
                )
                fts_ms = (time.perf_counter() - fts_start) * 1000.0

        # 3. Combine with Reciprocal Rank Fusion
        fusion_start = time.perf_counter()
        fused = _fuse_reciprocal_rank(
            vector_hits=vector_hits,
            fts_hits=fts_hits,
            rrf_k=cfg.rrf_k,
            vector_weight=cfg.vector_weight,
            fts_weight=cfg.fts_weight,
        )
        fusion_ms = (time.perf_counter() - fusion_start) * 1000.0

        # 4. Optional Reranking
        rerank_ms = 0.0
        reranker_used = False
        reranker_name: str | None = None
        reranker_fallback = False

        if self._reranker is not None and normalized_query.use_reranker and fused:
            reranker_name = self._reranker.name
            rerank_pool_size = min(
                len(fused),
                max(effective_top_k, cfg.rerank_candidate_limit),
            )
            rerank_pool = fused[:rerank_pool_size]
            rerank_candidates = [
                RerankCandidate(
                    chunk_id=item.hit.chunk.id,
                    document_id=item.hit.document.id,
                    content=item.hit.chunk.content,
                    document_title=item.hit.document.title,
                    initial_score=item.normalized_rrf_score,
                    metadata=dict(item.hit.chunk.metadata),
                )
                for item in rerank_pool
            ]
            rerank_start = time.perf_counter()
            try:
                reranked = await self._reranker.rerank(
                    query_text=query_text,
                    candidates=rerank_candidates,
                    top_n=rerank_pool_size,
                )
                rerank_map = {r.chunk_id: max(0.0, min(1.0, r.score)) for r in reranked}
                for item in rerank_pool:
                    if item.hit.chunk.id in rerank_map:
                        item.rerank_score = rerank_map[item.hit.chunk.id]
                        item.reranked = True
                rerank_pool.sort(
                    key=lambda c: (
                        -(c.rerank_score if c.rerank_score is not None else -1.0),
                        -c.rrf_score,
                        c.hit.chunk.chunk_index,
                    )
                )
                fused = rerank_pool + fused[rerank_pool_size:]
                reranker_used = True
            except (ExternalTransientError, RateLimitExceededError):
                if not cfg.reranker_fail_open:
                    raise
                reranker_fallback = True
                logger.warning(
                    "knowledge_retrieval_reranker_fallback",
                    tenant_id=str(ctx.tenant_id),
                    reranker_name=reranker_name,
                )
            finally:
                rerank_ms = (time.perf_counter() - rerank_start) * 1000.0

        # 5. Build structured passages with complete provenance & apply score threshold + top_k
        retrieved_chunks: list[RetrievedChunk] = []
        for item in fused:
            final_score = (
                item.rerank_score
                if item.reranked and item.rerank_score is not None
                else item.normalized_rrf_score
            )
            if final_score < min_score:
                continue

            doc = item.hit.document
            chunk = item.hit.chunk
            meta = dict(chunk.metadata)
            page_number, page_numbers = _extract_pages(meta)
            heading, headings, section = _extract_heading_and_section(meta)

            retrieved_chunks.append(
                RetrievedChunk(
                    tenant_id=ctx.tenant_id,
                    document_id=doc.id,
                    chunk_id=chunk.id,
                    chunk_index=chunk.chunk_index,
                    document_title=doc.title,
                    source_uri=doc.source_uri,
                    source_document=RetrievedDocumentRef(
                        document_id=doc.id,
                        title=doc.title,
                        filename=doc.filename,
                        document_type=doc.document_type,
                        access_scope=doc.access_scope,
                        source_type=doc.source_type,
                        source_uri=doc.source_uri,
                        version=doc.version,
                    ),
                    content=chunk.content,
                    token_count=chunk.token_count,
                    page_number=page_number,
                    page_numbers=page_numbers,
                    heading=heading,
                    headings=headings,
                    section=section,
                    retrieval_method=item.retrieval_method,
                    score=final_score,
                    rrf_score=item.rrf_score,
                    vector_score=item.vector_score,
                    fts_score=item.fts_score,
                    rerank_score=item.rerank_score,
                    vector_rank=item.vector_rank,
                    fts_rank=item.fts_rank,
                    reranked=item.reranked,
                    source_metadata=meta,
                )
            )
            if len(retrieved_chunks) >= effective_top_k:
                break

        total_ms = (time.perf_counter() - total_start) * 1000.0
        diagnostics = RetrievalDiagnostics(
            query_text_length=len(query_text),
            effective_top_k=effective_top_k,
            effective_vector_limit=effective_vector_limit,
            effective_fts_limit=effective_fts_limit,
            embedding_model=model_info.model_name,
            embedding_dimension=model_info.dimension,
            embedding_version=model_info.version,
            vector_candidates_count=len(vector_hits),
            full_text_candidates_count=len(fts_hits),
            fused_candidates_count=len(fused),
            returned_count=len(retrieved_chunks),
            rrf_k=cfg.rrf_k,
            vector_weight=cfg.vector_weight,
            fts_weight=cfg.fts_weight,
            reranker_used=reranker_used,
            reranker_name=reranker_name,
            reranker_fallback=reranker_fallback,
            applied_document_types=document_types,
            applied_access_scopes=access_scopes,
            has_relevant_evidence=len(retrieved_chunks) > 0,
            timing=RetrievalTiming(
                embedding_ms=round(embedding_ms, 3),
                vector_search_ms=round(vector_ms, 3),
                full_text_search_ms=round(fts_ms, 3),
                fusion_ms=round(fusion_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

        logger.info(
            "knowledge_retrieval_completed",
            tenant_id=str(ctx.tenant_id),
            query_length=len(query_text),
            vector_candidates=len(vector_hits),
            fts_candidates=len(fts_hits),
            returned_count=len(retrieved_chunks),
            embedding_model=model_info.model_name,
            reranker_used=reranker_used,
            total_ms=diagnostics.timing.total_ms,
        )

        return RetrievalResult(
            tenant_id=ctx.tenant_id,
            query_text=query_text,
            chunks=retrieved_chunks,
            diagnostics=diagnostics,
        )
