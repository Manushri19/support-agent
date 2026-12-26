"""KnowledgeDocument and DocumentChunk SQLAlchemy repositories with hybrid search."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from pydantic import JsonValue
from sqlalchemy import Float, bindparam, delete, func, literal, literal_column, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.knowledge import (
    DocumentChunkModel,
    KnowledgeDocumentModel,
)
from support_platform.core.domain.entities import (
    DocumentChunk,
    KnowledgeDocument,
    KnowledgeSearchHit,
)
from support_platform.core.domain.enums import KnowledgeAccessScope, KnowledgeDocumentStatus
from support_platform.shared.errors import IdempotencyConflictError, ResourceNotFoundError

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")

_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def _to_chunk(row: DocumentChunkModel) -> DocumentChunk:
    return DocumentChunk(
        id=row.id,
        tenant_id=row.tenant_id,
        document_id=row.document_id,
        chunk_index=row.chunk_index,
        content=row.content,
        token_count=row.token_count,
        embedding=row.embedding,
        embedding_model=row.embedding_model,
        embedding_dimension=row.embedding_dimension,
        embedding_version=row.embedding_version,
        metadata=row.metadata_json,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _extract_tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_PATTERN.findall(text)]


def _normalize_lexeme(token: str) -> str | None:
    lowered = token.lower()
    if lowered in _ENGLISH_STOPWORDS:
        return None
    if len(lowered) > 4 and lowered.endswith("ies"):
        return lowered[:-3] + "y"
    if len(lowered) > 5 and lowered.endswith("ing"):
        return lowered[:-3]
    if len(lowered) > 4 and lowered.endswith("ed"):
        return lowered[:-2]
    if len(lowered) > 4 and lowered.endswith("es"):
        return lowered[:-2]
    if len(lowered) > 3 and lowered.endswith("s") and not lowered.endswith("ss"):
        return lowered[:-1]
    return lowered


def _extract_lexemes(text: str) -> list[str]:
    lexemes: list[str] = []
    for tok in _extract_tokens(text):
        norm = _normalize_lexeme(tok)
        if norm:
            lexemes.append(norm)
    return lexemes


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(0.0, min(1.0, sim))


def _matches_metadata_filters(metadata: dict[str, Any], filters: dict[str, str] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key not in metadata:
            return False
        actual = metadata[key]
        if isinstance(actual, list):
            if expected not in [str(item) for item in actual]:
                return False
        elif str(actual) != expected:
            return False
    return True


class SqlAlchemyKnowledgeRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    def _is_postgresql(self) -> bool:
        bind = self._session.get_bind()
        return bind.dialect.name == "postgresql"

    async def create_document(
        self,
        *,
        tenant_id: UUID,
        filename: str,
        title: str,
        source_type: str,
        source_uri: str | None,
        mime_type: str,
        storage_key: str,
        content_hash: str,
        document_type: str = "general",
        access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC,
        status: KnowledgeDocumentStatus = KnowledgeDocumentStatus.UPLOADED,
        version: int = 1,
        parent_document_id: UUID | None = None,
    ) -> KnowledgeDocument:
        row = KnowledgeDocumentModel(
            tenant_id=tenant_id,
            filename=filename,
            title=title,
            source_type=source_type,
            source_uri=source_uri,
            document_type=document_type,
            access_scope=access_scope,
            mime_type=mime_type,
            storage_key=storage_key,
            content_hash=content_hash,
            status=status,
            version=version,
            parent_document_id=parent_document_id,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                "Knowledge document hash and version already exist for tenant."
            ) from exc
        return KnowledgeDocument.model_validate(row)

    async def get_document(self, *, tenant_id: UUID, document_id: UUID) -> KnowledgeDocument | None:
        stmt = select(KnowledgeDocumentModel).where(
            KnowledgeDocumentModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.id == document_id,
        )
        row = await self._session.scalar(stmt)
        return KnowledgeDocument.model_validate(row) if row is not None else None

    async def find_active_by_hash(
        self, *, tenant_id: UUID, content_hash: str
    ) -> KnowledgeDocument | None:
        stmt = (
            select(KnowledgeDocumentModel)
            .where(
                KnowledgeDocumentModel.tenant_id == tenant_id,
                KnowledgeDocumentModel.content_hash == content_hash,
                KnowledgeDocumentModel.status != KnowledgeDocumentStatus.DELETED,
            )
            .order_by(KnowledgeDocumentModel.version.desc())
            .limit(1)
        )
        row = await self._session.scalar(stmt)
        return KnowledgeDocument.model_validate(row) if row is not None else None

    async def get_max_version_for_hash(self, *, tenant_id: UUID, content_hash: str) -> int:
        stmt = select(func.max(KnowledgeDocumentModel.version)).where(
            KnowledgeDocumentModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.content_hash == content_hash,
        )
        result: int | None = await self._session.scalar(stmt)
        return result or 0

    async def list_documents(
        self,
        *,
        tenant_id: UUID,
        include_deleted: bool = False,
        status: KnowledgeDocumentStatus | None = None,
        document_type: str | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> list[KnowledgeDocument]:
        stmt = select(KnowledgeDocumentModel).where(KnowledgeDocumentModel.tenant_id == tenant_id)
        if status is not None:
            stmt = stmt.where(KnowledgeDocumentModel.status == status)
        elif not include_deleted:
            stmt = stmt.where(KnowledgeDocumentModel.status != KnowledgeDocumentStatus.DELETED)
        if document_type is not None:
            stmt = stmt.where(KnowledgeDocumentModel.document_type == document_type)
        if access_scope is not None:
            stmt = stmt.where(KnowledgeDocumentModel.access_scope == access_scope)
        stmt = stmt.order_by(KnowledgeDocumentModel.created_at.desc())
        rows = (await self._session.scalars(stmt)).all()
        return [KnowledgeDocument.model_validate(r) for r in rows]

    async def update_document_status(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
        status: KnowledgeDocumentStatus,
        error_message: str | None = None,
        chunk_count: int | None = None,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        embedding_version: str | None = None,
    ) -> KnowledgeDocument:
        stmt = select(KnowledgeDocumentModel).where(
            KnowledgeDocumentModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.id == document_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Knowledge document not found in tenant scope.")
        row.status = status
        row.error_message = error_message
        if chunk_count is not None:
            row.chunk_count = chunk_count
        if embedding_model is not None:
            row.embedding_model = embedding_model
        if embedding_dimension is not None:
            row.embedding_dimension = embedding_dimension
        if embedding_version is not None:
            row.embedding_version = embedding_version
        await self._session.flush()
        return KnowledgeDocument.model_validate(row)

    async def mark_deleted(
        self, *, tenant_id: UUID, document_id: UUID, deleted_at: datetime
    ) -> KnowledgeDocument:
        stmt = select(KnowledgeDocumentModel).where(
            KnowledgeDocumentModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.id == document_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Knowledge document not found in tenant scope.")
        row.status = KnowledgeDocumentStatus.DELETED
        row.deleted_at = deleted_at
        row.chunk_count = 0
        await self._session.flush()
        return KnowledgeDocument.model_validate(row)

    async def add_chunks(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
        chunks: list[tuple[int, str, int, list[float] | None, dict[str, JsonValue]]],
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        embedding_version: str | None = None,
    ) -> list[DocumentChunk]:
        rows: list[DocumentChunkModel] = []
        for idx, content, token_count, embedding, metadata in chunks:
            row = DocumentChunkModel(
                tenant_id=tenant_id,
                document_id=document_id,
                chunk_index=idx,
                content=content,
                token_count=token_count,
                embedding=embedding,
                embedding_model=embedding_model,
                embedding_dimension=embedding_dimension,
                embedding_version=embedding_version,
                metadata_json=dict(metadata),
            )
            self._session.add(row)
            rows.append(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError("Duplicate chunk index for knowledge document.") from exc
        return [_to_chunk(r) for r in rows]

    async def delete_chunks_for_document(self, *, tenant_id: UUID, document_id: UUID) -> int:
        stmt = delete(DocumentChunkModel).where(
            DocumentChunkModel.tenant_id == tenant_id,
            DocumentChunkModel.document_id == document_id,
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return int(result.rowcount or 0)  # type: ignore[attr-defined]

    async def get_indexed_embedding_dimension(self, *, tenant_id: UUID) -> int | None:
        stmt = (
            select(DocumentChunkModel.embedding_dimension)
            .where(
                DocumentChunkModel.tenant_id == tenant_id,
                DocumentChunkModel.embedding_dimension.is_not(None),
            )
            .limit(1)
        )
        result: int | None = await self._session.scalar(stmt)
        return result

    async def list_chunks(self, *, tenant_id: UUID, document_id: UUID) -> list[DocumentChunk]:
        stmt = (
            select(DocumentChunkModel)
            .where(
                DocumentChunkModel.tenant_id == tenant_id,
                DocumentChunkModel.document_id == document_id,
            )
            .order_by(DocumentChunkModel.chunk_index.asc())
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_chunk(r) for r in rows]

    def _base_retrieval_stmt(
        self,
        *,
        tenant_id: UUID,
        access_scopes: Sequence[KnowledgeAccessScope],
        document_types: Sequence[str] | None,
    ) -> Any:
        return (
            select(DocumentChunkModel, KnowledgeDocumentModel)
            .join(
                KnowledgeDocumentModel,
                KnowledgeDocumentModel.id == DocumentChunkModel.document_id,
            )
            .where(
                DocumentChunkModel.tenant_id == tenant_id,
                KnowledgeDocumentModel.tenant_id == tenant_id,
                KnowledgeDocumentModel.status == KnowledgeDocumentStatus.INDEXED,
                KnowledgeDocumentModel.deleted_at.is_(None),
                KnowledgeDocumentModel.access_scope.in_(list(access_scopes)),
                *(
                    [KnowledgeDocumentModel.document_type.in_(list(document_types))]
                    if document_types
                    else []
                ),
            )
        )

    async def vector_search(
        self,
        *,
        tenant_id: UUID,
        query_embedding: list[float],
        limit: int,
        access_scopes: Sequence[KnowledgeAccessScope],
        document_types: Sequence[str] | None = None,
        min_similarity: float = 0.0,
        embedding_model: str | None = None,
        strict_embedding_model_match: bool = False,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[KnowledgeSearchHit]:
        if not access_scopes or limit <= 0 or not query_embedding:
            return []

        dim = len(query_embedding)
        stmt = self._base_retrieval_stmt(
            tenant_id=tenant_id,
            access_scopes=access_scopes,
            document_types=document_types,
        ).where(
            DocumentChunkModel.embedding.is_not(None),
            or_(
                DocumentChunkModel.embedding_dimension == dim,
                DocumentChunkModel.embedding_dimension.is_(None),
            ),
        )
        if embedding_model is not None:
            if strict_embedding_model_match:
                stmt = stmt.where(DocumentChunkModel.embedding_model == embedding_model)
            else:
                stmt = stmt.where(
                    or_(
                        DocumentChunkModel.embedding_model == embedding_model,
                        DocumentChunkModel.embedding_model.is_(None),
                    )
                )

        if self._is_postgresql():
            if metadata_filters:
                for key, val in metadata_filters.items():
                    stmt = stmt.where(
                        or_(
                            DocumentChunkModel.metadata_json.contains({key: val}),
                            DocumentChunkModel.metadata_json.contains({key: [val]}),
                        )
                    )
            query_vec_param = bindparam("query_vec", value=query_embedding, type_=Vector(dim))
            distance_expr = DocumentChunkModel.embedding.op("<=>", return_type=Float())(
                query_vec_param
            )
            similarity_expr = (literal(1.0, Float()) - distance_expr).label("similarity")
            pg_stmt = stmt.add_columns(similarity_expr)
            if min_similarity > 0.0:
                min_sim_param = bindparam("min_similarity", value=min_similarity, type_=Float())
                pg_stmt = pg_stmt.where(similarity_expr >= min_sim_param)
            pg_stmt = pg_stmt.order_by(distance_expr.asc(), DocumentChunkModel.chunk_index.asc())
            pg_stmt = pg_stmt.limit(limit)
            rows = (await self._session.execute(pg_stmt)).all()
            return [
                KnowledgeSearchHit(
                    chunk=_to_chunk(chunk_row),
                    document=KnowledgeDocument.model_validate(doc_row),
                    similarity_score=max(0.0, min(1.0, float(sim))),
                    rank=idx + 1,
                )
                for idx, (chunk_row, doc_row, sim) in enumerate(rows)
            ]

        # SQLite / non-PostgreSQL dialect fallback over tenant- & status-filtered rows
        candidate_rows = (await self._session.execute(stmt)).all()
        scored: list[tuple[float, DocumentChunkModel, KnowledgeDocumentModel]] = []
        for chunk_row, doc_row in candidate_rows:
            if not _matches_metadata_filters(chunk_row.metadata_json, metadata_filters):
                continue
            vec = chunk_row.embedding
            if vec is None or len(vec) != dim:
                continue
            sim = _cosine_similarity(query_embedding, vec)
            if sim >= min_similarity:
                scored.append((sim, chunk_row, doc_row))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_index))
        return [
            KnowledgeSearchHit(
                chunk=_to_chunk(chunk_row),
                document=KnowledgeDocument.model_validate(doc_row),
                similarity_score=sim,
                rank=idx + 1,
            )
            for idx, (sim, chunk_row, doc_row) in enumerate(scored[:limit])
        ]

    async def full_text_search(
        self,
        *,
        tenant_id: UUID,
        query_text: str,
        limit: int,
        access_scopes: Sequence[KnowledgeAccessScope],
        document_types: Sequence[str] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[KnowledgeSearchHit]:
        if not access_scopes or limit <= 0:
            return []

        raw_tokens = _extract_tokens(query_text)
        if not raw_tokens:
            return []

        stmt = self._base_retrieval_stmt(
            tenant_id=tenant_id,
            access_scopes=access_scopes,
            document_types=document_types,
        )

        if self._is_postgresql():
            if metadata_filters:
                for key, val in metadata_filters.items():
                    stmt = stmt.where(
                        or_(
                            DocumentChunkModel.metadata_json.contains({key: val}),
                            DocumentChunkModel.metadata_json.contains({key: [val]}),
                        )
                    )
            or_query = " | ".join(raw_tokens)
            ts_query = func.to_tsquery("english", or_query)
            tsv_col: Any = literal_column("document_chunks.content_tsv")
            rank_expr = func.ts_rank_cd(tsv_col, ts_query).label("fts_score")
            pg_stmt = (
                stmt.add_columns(rank_expr)
                .where(tsv_col.op("@@")(ts_query), rank_expr > 0)
                .order_by(rank_expr.desc(), DocumentChunkModel.chunk_index.asc())
                .limit(limit)
            )
            rows = (await self._session.execute(pg_stmt)).all()
            return [
                KnowledgeSearchHit(
                    chunk=_to_chunk(chunk_row),
                    document=KnowledgeDocument.model_validate(doc_row),
                    similarity_score=max(0.0, float(score)),
                    rank=idx + 1,
                )
                for idx, (chunk_row, doc_row, score) in enumerate(rows)
            ]

        # SQLite / non-PostgreSQL BM25-style lexical search over tenant- & status-filtered rows
        query_lexemes = _extract_lexemes(query_text)
        if not query_lexemes:
            return []
        unique_query_terms = list(dict.fromkeys(query_lexemes))
        raw_lower_query = " ".join(raw_tokens)

        candidate_rows = (await self._session.execute(stmt)).all()
        filtered_docs: list[tuple[DocumentChunkModel, KnowledgeDocumentModel, list[str]]] = []
        df: Counter[str] = Counter()
        for chunk_row, doc_row in candidate_rows:
            if not _matches_metadata_filters(chunk_row.metadata_json, metadata_filters):
                continue
            doc_lexemes = _extract_lexemes(chunk_row.content)
            filtered_docs.append((chunk_row, doc_row, doc_lexemes))
            for term in set(doc_lexemes):
                df[term] += 1

        if not filtered_docs:
            return []

        num_docs = len(filtered_docs)
        avg_dl = sum(len(item[2]) for item in filtered_docs) / max(1, num_docs)
        k1 = 1.5
        b = 0.75

        scored: list[tuple[float, DocumentChunkModel, KnowledgeDocumentModel]] = []
        for chunk_row, doc_row, doc_lexemes in filtered_docs:
            if not doc_lexemes:
                continue
            tf_counts = Counter(doc_lexemes)
            dl = len(doc_lexemes)
            bm25 = 0.0
            for term in unique_query_terms:
                tf = tf_counts.get(term, 0)
                if tf == 0:
                    continue
                doc_freq = df.get(term, 0)
                idf = math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                bm25 += idf * ((tf * (k1 + 1.0)) / denom)
            if bm25 > 0.0:
                normalized_content = " ".join(_extract_tokens(chunk_row.content))
                if len(raw_tokens) > 1 and raw_lower_query in normalized_content:
                    bm25 *= 1.25
                scored.append((bm25, chunk_row, doc_row))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_index))
        return [
            KnowledgeSearchHit(
                chunk=_to_chunk(chunk_row),
                document=KnowledgeDocument.model_validate(doc_row),
                similarity_score=score,
                rank=idx + 1,
            )
            for idx, (score, chunk_row, doc_row) in enumerate(scored[:limit])
        ]
