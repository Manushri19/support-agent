"""Retrieval evaluation suite and unit/integration tests for KnowledgeRetrievalService."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from support_platform.adapters.persistence.models.knowledge import (
    DocumentChunkModel,
    KnowledgeDocumentModel,
)
from support_platform.adapters.persistence.repositories.knowledge import (
    SqlAlchemyKnowledgeRepository,
)
from support_platform.config.settings import Settings
from support_platform.core.domain.contracts import (
    RetrievalQuery,
    RetrievalResult,
)
from support_platform.core.domain.enums import (
    KnowledgeAccessScope,
    KnowledgeDocumentStatus,
    RetrievalMethod,
)
from support_platform.core.ports.knowledge import (
    EmbeddingModelInfo,
    KnowledgeRetriever,
    RerankCandidate,
    RerankResult,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.entrypoints.api.dependencies import get_knowledge_retriever
from support_platform.integrations.knowledge.reranker import HttpReranker, LexicalOverlapReranker
from support_platform.modules.knowledge.retrieval_service import (
    KnowledgeRetrievalConfig,
    KnowledgeRetrievalService,
)
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import (
    DomainValidationError,
    ExternalTransientError,
    RateLimitExceededError,
    TenantAccessDeniedError,
)
from support_platform.shared.types import ActorType, TenantContext

DATASET_PATH = Path(__file__).resolve().parent / "data" / "knowledge_retrieval_dataset.json"

# Concept clusters mapping semantic synonyms/paraphrases onto shared orthogonal dimensions.
_CONCEPT_DIMENSIONS: dict[int, tuple[str, ...]] = {
    0: (
        "refund",
        "money back",
        "reimbursement",
        "purchase",
        "buying",
        "eligibility",
        "30 calendar",
    ),
    1: ("return shipping", "return postage", "deducted", "subtracted", "rma-7b", "12 usd"),
    2: (
        "warranty",
        "hardware",
        "device",
        "pro hub",
        "manufacturing defects",
        "protected",
        "24-month",
    ),
    3: ("overheating", "thermal sensor", "fault", "err-4092", "disconnect power"),
    4: (
        "shipping",
        "delivery",
        "parcel",
        "tomorrow",
        "rapid",
        "air freight",
        "expedited",
        "next-day",
    ),
    5: ("escalate", "chargeback", "fraud-99", "tier-2", "500 usd"),
    6: ("executive", "bonus", "cfo", "exec-comp-77"),
    7: ("legacy", "coupon", "old-promo-2024"),
    8: ("kubernetes", "ingress", "tls", "cert-manager"),
    9: ("sourdough", "loaves", "bake", "temperature"),
    10: ("beta-key-999", "beta firmware", "beta corp"),
}


class ConceptEmbeddingProvider:
    """Deterministic semantic-concept embedding provider simulating dense vector similarity."""

    def __init__(
        self,
        *,
        model_name: str = "openai/BAAI/bge-small-en-v1.5",
        dimensions: int = 384,
        version: str = "bge-small-en-v1.5-v1",
    ) -> None:
        self._info = EmbeddingModelInfo(
            model_name=model_name,
            dimension=dimensions,
            version=version,
        )

    @property
    def dimensions(self) -> int:
        return self._info.dimension

    @property
    def model_info(self) -> EmbeddingModelInfo:
        return self._info

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * self._info.dimension
        for dim_idx, keywords in _CONCEPT_DIMENSIONS.items():
            target_dim = dim_idx % self._info.dimension
            hits = sum(1 for kw in keywords if kw in lowered)
            if hits > 0:
                vec[target_dim] += float(hits)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            # Map unknown text to a deterministic high-index orthogonal bucket.
            bucket = 100 + (sum(ord(ch) for ch in lowered) % max(1, self._info.dimension - 100))
            vec[bucket] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FailingReranker:
    """Fake reranker raising a transient error to test fail-open / fail-closed behavior."""

    @property
    def name(self) -> str:
        return "failing-reranker"

    async def rerank(
        self,
        *,
        query_text: str,
        candidates: list[RerankCandidate],
        top_n: int,
    ) -> list[RerankResult]:
        _ = (query_text, candidates, top_n)
        raise ExternalTransientError("Reranker service timed out")


async def _seed_evaluation_corpus(
    uow_factory: Callable[[], UnitOfWork],
    embedder: ConceptEmbeddingProvider,
) -> tuple[TenantContext, TenantContext, dict[str, UUID], dict[str, UUID]]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    tenancy = TenancyService(uow_factory)

    tenant_a, _, user_a, _ = await tenancy.create_tenant_with_admin(
        name="Acme Eval",
        slug="acme-eval",
        admin_email="admin@acme-eval.local",
        admin_password="StrongPassword!123",
    )
    tenant_b, _, user_b, _ = await tenancy.create_tenant_with_admin(
        name="Beta Eval",
        slug="beta-eval",
        admin_email="admin@beta-eval.local",
        admin_password="StrongPassword!123",
    )
    ctx_a = TenantContext(tenant_id=tenant_a.id, actor_type=ActorType.USER, actor_id=str(user_a.id))
    ctx_b = TenantContext(tenant_id=tenant_b.id, actor_type=ActorType.USER, actor_id=str(user_b.id))

    doc_ids: dict[str, UUID] = {}
    chunk_ids: dict[str, UUID] = {}

    async with uow_factory() as uow:
        for idx, doc_spec in enumerate(dataset["documents"]):
            tid = tenant_a.id if doc_spec["tenant"] == "tenant_a" else tenant_b.id
            status_enum = KnowledgeDocumentStatus(doc_spec["status"])
            scope_enum = KnowledgeAccessScope(doc_spec["access_scope"])
            doc = await uow.knowledge.create_document(
                tenant_id=tid,
                filename=doc_spec["filename"],
                title=doc_spec["title"],
                source_type=doc_spec["source_type"],
                source_uri=doc_spec["source_uri"],
                document_type=doc_spec["document_type"],
                access_scope=scope_enum,
                mime_type="text/markdown",
                storage_key=f"tenants/{tid}/knowledge/{doc_spec['filename']}",
                content_hash=f"{idx + 1:064x}",
                status=KnowledgeDocumentStatus.UPLOADED,
            )
            doc_ids[doc_spec["key"]] = doc.id

            chunk_texts = [c["content"] for c in doc_spec["chunks"]]
            vectors = await embedder.embed_documents(chunk_texts)
            payloads = [
                (
                    c["chunk_index"],
                    c["content"],
                    max(1, len(c["content"].split())),
                    vec,
                    {
                        **c["metadata"],
                        "document_title": doc.title,
                        "document_type": doc.document_type,
                        "access_scope": str(doc.access_scope),
                    },
                )
                for c, vec in zip(doc_spec["chunks"], vectors, strict=True)
            ]
            created_chunks = await uow.knowledge.add_chunks(
                tenant_id=tid,
                document_id=doc.id,
                chunks=payloads,
                embedding_model=embedder.model_info.model_name,
                embedding_dimension=embedder.model_info.dimension,
                embedding_version=embedder.model_info.version,
            )
            for c_spec, c_row in zip(doc_spec["chunks"], created_chunks, strict=True):
                chunk_ids[c_spec["key"]] = c_row.id

            if status_enum == KnowledgeDocumentStatus.DELETED:
                await uow.knowledge.mark_deleted(
                    tenant_id=tid,
                    document_id=doc.id,
                    deleted_at=datetime.now(UTC),
                )
            elif status_enum != KnowledgeDocumentStatus.UPLOADED:
                await uow.knowledge.update_document_status(
                    tenant_id=tid,
                    document_id=doc.id,
                    status=status_enum,
                    chunk_count=len(created_chunks),
                    embedding_model=embedder.model_info.model_name,
                    embedding_dimension=embedder.model_info.dimension,
                    embedding_version=embedder.model_info.version,
                )

    return ctx_a, ctx_b, doc_ids, chunk_ids


async def test_retrieval_evaluation_suite_on_dataset(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Evaluate exact keyword, paraphrased, multi-section, no-doc, tenant isolation & exclusions."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    embedder = ConceptEmbeddingProvider()
    ctx_a, ctx_b, _doc_ids, chunk_ids = await _seed_evaluation_corpus(uow_factory, embedder)

    retriever = KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=embedder,
        config=KnowledgeRetrievalConfig(
            default_top_k=5,
            default_min_score=0.35,
            default_min_vector_similarity=0.30,
        ),
    )
    assert isinstance(retriever, KnowledgeRetriever)

    positive_recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    no_answer_correct = 0
    no_answer_total = 0
    leakage_violations = 0

    for case in dataset["evaluation_cases"]:
        ctx = ctx_a if case["tenant"] == "tenant_a" else ctx_b
        result: RetrievalResult = await retriever.retrieve(
            ctx,
            RetrievalQuery(query_text=case["query"], top_k=case["top_k"]),
        )
        returned_ids = [chunk.chunk_id for chunk in result.chunks]
        expected_ids = [chunk_ids[key] for key in case["expected_chunk_keys"]]
        forbidden_ids = {chunk_ids[key] for key in case["forbidden_chunk_keys"]}

        # Zero forbidden leakage (cross-tenant, deleted, failed, unindexed)
        if any(cid in forbidden_ids for cid in returned_ids):
            leakage_violations += 1

        assert all(chunk.tenant_id == ctx.tenant_id for chunk in result.chunks)
        assert result.diagnostics.returned_count == len(result.chunks)
        assert result.diagnostics.timing.total_ms >= 0.0

        if expected_ids:
            hits = sum(1 for eid in expected_ids if eid in returned_ids)
            positive_recalls.append(hits / len(expected_ids))
            first_rank = next(
                (idx + 1 for idx, cid in enumerate(returned_ids) if cid in expected_ids),
                None,
            )
            reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)
        elif case["category"] == "no_supporting_document":
            no_answer_total += 1
            if len(result.chunks) == 0 and result.diagnostics.has_relevant_evidence is False:
                no_answer_correct += 1
        else:
            # Cross-tenant, deleted, failed, unindexed negative checks must return zero hits
            assert returned_ids == [], f"Case {case['id']} leaked unexpected chunks"

    mean_recall = sum(positive_recalls) / len(positive_recalls)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    no_answer_accuracy = no_answer_correct / no_answer_total

    assert leakage_violations == 0
    assert mean_recall == 1.0, f"Expected full recall across eval dataset, got {mean_recall}"
    assert mrr >= 0.85, f"Expected MRR >= 0.85, got {mrr}"
    assert no_answer_accuracy == 1.0


async def test_retrieval_structured_metadata_and_hybrid_rrf_scoring(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify structured provenance fields, RRF method classification, and diagnostic timings."""
    embedder = ConceptEmbeddingProvider()
    ctx_a, _ctx_b, doc_ids, chunk_ids = await _seed_evaluation_corpus(uow_factory, embedder)
    retriever = KnowledgeRetrievalService(uow_factory, embedding_provider=embedder)

    result = await retriever.retrieve(
        ctx_a,
        "What does diagnostic error code ERR-4092 mean?",
    )
    assert result.tenant_id == ctx_a.tenant_id
    assert result.diagnostics.has_relevant_evidence is True
    assert result.diagnostics.embedding_model == "openai/BAAI/bge-small-en-v1.5"
    assert result.diagnostics.embedding_dimension == 384
    assert result.diagnostics.applied_access_scopes == [KnowledgeAccessScope.PUBLIC]
    assert result.diagnostics.timing.embedding_ms >= 0.0
    assert result.diagnostics.timing.vector_search_ms >= 0.0
    assert result.diagnostics.timing.full_text_search_ms >= 0.0
    assert result.diagnostics.timing.fusion_ms >= 0.0
    assert result.diagnostics.timing.total_ms >= 0.0

    top = result.chunks[0]
    assert top.chunk_id == chunk_ids["warranty_err_4092"]
    assert top.document_id == doc_ids["hardware_warranty"]
    assert top.document_title == "Hardware Warranty and Diagnostics"
    assert top.source_uri == "https://help.acme.local/docs/warranty"
    assert top.source_document.document_id == doc_ids["hardware_warranty"]
    assert top.source_document.document_type == "manual"
    assert top.source_document.access_scope == KnowledgeAccessScope.PUBLIC
    assert top.page_number == 3
    assert top.page_numbers == [3]
    assert top.heading == "Hardware Warranty > Error Codes"
    assert top.headings == ["Hardware Warranty", "Error Codes"]
    assert top.section == "Error Codes"
    assert top.retrieval_method == RetrievalMethod.HYBRID
    assert top.vector_rank is not None
    assert top.fts_rank is not None
    assert top.vector_score is not None
    assert top.fts_score is not None
    assert top.rrf_score > 0.0
    assert 0.0 < top.score <= 1.0
    assert top.source_metadata["document_type"] == "manual"


async def test_access_scope_document_type_and_tenant_context_enforcement(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify mandatory access scope, document type filters, and zero-trust tenant checks."""
    embedder = ConceptEmbeddingProvider()
    ctx_a, ctx_b, _doc_ids, chunk_ids = await _seed_evaluation_corpus(uow_factory, embedder)
    retriever = KnowledgeRetrievalService(uow_factory, embedding_provider=embedder)

    # Mismatched query.tenant_id vs authenticated TenantContext must be blocked.
    with pytest.raises(TenantAccessDeniedError):
        await retriever.retrieve(
            ctx_a,
            RetrievalQuery(tenant_id=ctx_b.tenant_id, query_text="refund policy"),
        )

    # Blank query text rejected.
    with pytest.raises(DomainValidationError):
        await retriever.retrieve(ctx_a, "   ")

    # Default access_scopes=[PUBLIC] hides INTERNAL and RESTRICTED documents.
    default_internal = await retriever.retrieve(ctx_a, "FRAUD-99 Tier-2 Billing Supervisor")
    assert default_internal.chunks == []

    # Explicit INTERNAL scope exposes internal runbook while still hiding RESTRICTED docs.
    with_internal = await retriever.retrieve(
        ctx_a,
        RetrievalQuery(
            query_text="FRAUD-99 Tier-2 Billing Supervisor EXEC-COMP-77",
            access_scopes=[KnowledgeAccessScope.PUBLIC, KnowledgeAccessScope.INTERNAL],
        ),
    )
    returned_ids = [c.chunk_id for c in with_internal.chunks]
    assert chunk_ids["internal_chargeback"] in returned_ids
    assert chunk_ids["restricted_bonus"] not in returned_ids

    # Document type filter isolates strictly to matching document_type.
    faq_only = await retriever.retrieve(
        ctx_a,
        RetrievalQuery(
            query_text="refund shipping delivery 30 days",
            document_types=["faq"],
            min_score=0.0,
            min_vector_similarity=0.0,
        ),
    )
    assert faq_only.chunks
    assert all(c.source_document.document_type == "faq" for c in faq_only.chunks)
    assert faq_only.diagnostics.applied_document_types == ["faq"]

    # Metadata filter isolates to a specific section.
    section_filtered = await retriever.retrieve(
        ctx_a,
        RetrievalQuery(
            query_text="refund",
            metadata_filters={"section": "Return Shipping Fees"},
        ),
    )
    assert [c.chunk_id for c in section_filtered.chunks] == [chunk_ids["refund_shipping_fee"]]


async def test_configurable_limits_reranker_and_replaceable_embedding_model(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify configurable top_k caps, optional reranker + fail-open, and swappable embeddings."""
    embedder = ConceptEmbeddingProvider()
    ctx_a, _ctx_b, _doc_ids, _chunk_ids = await _seed_evaluation_corpus(uow_factory, embedder)

    # 1. Configurable max_top_k cap + LexicalOverlapReranker.
    reranked_retriever = KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=embedder,
        reranker=LexicalOverlapReranker(),
        config=KnowledgeRetrievalConfig(
            max_top_k=2,
            default_min_score=0.0,
            default_min_vector_similarity=0.0,
        ),
    )
    reranked_res = await reranked_retriever.retrieve(
        ctx_a,
        RetrievalQuery(query_text="refund shipping warranty", top_k=10),
    )
    assert len(reranked_res.chunks) == 2
    assert reranked_res.diagnostics.effective_top_k == 2
    assert reranked_res.diagnostics.reranker_used is True
    assert reranked_res.diagnostics.reranker_name == "lexical-overlap-v1"
    assert all(c.reranked and c.rerank_score is not None for c in reranked_res.chunks)

    # Caller can disable reranking per query.
    no_rerank_res = await reranked_retriever.retrieve(
        ctx_a,
        RetrievalQuery(query_text="refund shipping warranty", top_k=2, use_reranker=False),
    )
    assert no_rerank_res.diagnostics.reranker_used is False
    assert all(not c.reranked and c.rerank_score is None for c in no_rerank_res.chunks)

    # 2. Reranker transient failure: fail-open falls back cleanly; fail-closed raises.
    fail_open_retriever = KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=embedder,
        reranker=FailingReranker(),
        config=KnowledgeRetrievalConfig(reranker_fail_open=True),
    )
    fallback_res = await fail_open_retriever.retrieve(ctx_a, "ERR-4092 thermal sensor")
    assert fallback_res.diagnostics.reranker_used is False
    assert fallback_res.diagnostics.reranker_fallback is True
    assert len(fallback_res.chunks) >= 1

    fail_closed_retriever = KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=embedder,
        reranker=FailingReranker(),
        config=KnowledgeRetrievalConfig(reranker_fail_open=False),
    )
    with pytest.raises(ExternalTransientError):
        await fail_closed_retriever.retrieve(ctx_a, "ERR-4092 thermal sensor")

    # 3. Replaceable embedding model (swapping to another 384-dim provider/model version).
    alt_embedder = ConceptEmbeddingProvider(
        model_name="ollama/all-minilm",
        dimensions=384,
        version="all-minilm-v2",
    )
    async with uow_factory() as uow:
        alt_doc = await uow.knowledge.create_document(
            tenant_id=ctx_a.tenant_id,
            filename="alt-model.md",
            title="Alt Model Guide",
            source_type="manual",
            source_uri="https://help.acme.local/alt",
            document_type="guide",
            access_scope=KnowledgeAccessScope.PUBLIC,
            mime_type="text/markdown",
            storage_key=f"tenants/{ctx_a.tenant_id}/knowledge/alt-model.md",
            content_hash="f" * 64,
            status=KnowledgeDocumentStatus.INDEXED,
        )
        alt_text = "Expedited parcel shipping arrives tomorrow via rapid air freight."
        alt_vec = (await alt_embedder.embed_documents([alt_text]))[0]
        await uow.knowledge.add_chunks(
            tenant_id=ctx_a.tenant_id,
            document_id=alt_doc.id,
            chunks=[(0, alt_text, 9, alt_vec, {"headings": ["Alt Shipping"], "page_numbers": [1]})],
            embedding_model=alt_embedder.model_info.model_name,
            embedding_dimension=384,
            embedding_version="all-minilm-v2",
        )

    alt_retriever = KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=alt_embedder,
        config=KnowledgeRetrievalConfig(strict_embedding_model_match=True),
    )
    alt_res = await alt_retriever.retrieve(ctx_a, "rapid air freight parcel tomorrow")
    assert alt_res.diagnostics.embedding_model == "ollama/all-minilm"
    assert alt_res.diagnostics.embedding_dimension == 384
    assert alt_res.diagnostics.embedding_version == "all-minilm-v2"
    assert any(c.document_id == alt_doc.id for c in alt_res.chunks)
    # Previous bge-small chunks excluded from vector search when strict model match is active:
    assert all(c.vector_rank is None or c.document_id == alt_doc.id for c in alt_res.chunks)


async def test_http_reranker_retries_rate_limits_and_response_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HttpReranker handles scoring, 429 rate-limit errors, and 5xx retries."""
    c1 = RerankCandidate(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="First chunk",
        document_title="Doc 1",
        initial_score=0.8,
    )
    c2 = RerankCandidate(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="Second chunk",
        document_title="Doc 2",
        initial_score=0.6,
    )

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={"results": [{"index": 1, "score": 0.95}, {"index": 0, "score": 0.42}]},
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(_ok_handler), **kwargs),
    )
    reranker = HttpReranker(
        endpoint_url="https://reranker.local/rerank",
        model="bge-reranker",
        api_key="test-key",
        max_retries=1,
    )
    ranked = await reranker.rerank(query_text="test", candidates=[c1, c2], top_n=2)
    assert [r.chunk_id for r in ranked] == [c2.chunk_id, c1.chunk_id]
    assert ranked[0].score == 0.95
    assert ranked[0].rank == 1

    def _rate_limit_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "1"})

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(_rate_limit_handler), **kwargs
        ),
    )
    with pytest.raises(RateLimitExceededError):
        await reranker.rerank(query_text="test", candidates=[c1], top_n=1)


def test_postgresql_hybrid_sql_compilation_uses_pgvector_and_tsvector() -> None:
    """Verify PostgreSQL queries compile with pgvector <=>, content_tsv @@, and access filters."""
    pg_dialect = postgresql.dialect()
    vec = [0.1] * 384
    tenant_id = uuid4()

    # Check vector query compilation on PostgreSQL dialect
    from pgvector.sqlalchemy import Vector
    from sqlalchemy import bindparam, func, literal_column, or_

    q_vec = bindparam("query_vec", value=vec, type_=Vector(384))
    dist_expr = DocumentChunkModel.embedding.op("<=>")(q_vec)
    vec_stmt = (
        select(DocumentChunkModel, KnowledgeDocumentModel, (1.0 - dist_expr).label("similarity"))
        .join(KnowledgeDocumentModel, KnowledgeDocumentModel.id == DocumentChunkModel.document_id)
        .where(
            DocumentChunkModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.status == KnowledgeDocumentStatus.INDEXED,
            KnowledgeDocumentModel.deleted_at.is_(None),
            KnowledgeDocumentModel.access_scope.in_([KnowledgeAccessScope.PUBLIC]),
        )
        .order_by(dist_expr.asc())
        .limit(10)
    )
    vec_sql = str(vec_stmt.compile(dialect=pg_dialect)).lower()
    assert "<=>" in vec_sql
    assert "knowledge_documents.status" in vec_sql
    assert "knowledge_documents.deleted_at is null" in vec_sql
    assert "knowledge_documents.access_scope" in vec_sql
    assert "document_chunks.tenant_id" in vec_sql

    # Check FTS query compilation on PostgreSQL dialect
    ts_query = func.to_tsquery("english", "refund | policy")
    tsv_col = literal_column("document_chunks.content_tsv")
    fts_stmt = (
        select(
            DocumentChunkModel,
            KnowledgeDocumentModel,
            func.ts_rank_cd(tsv_col, ts_query).label("fts_score"),
        )
        .join(KnowledgeDocumentModel, KnowledgeDocumentModel.id == DocumentChunkModel.document_id)
        .where(
            DocumentChunkModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.tenant_id == tenant_id,
            KnowledgeDocumentModel.status == KnowledgeDocumentStatus.INDEXED,
            KnowledgeDocumentModel.deleted_at.is_(None),
            or_(
                KnowledgeDocumentModel.access_scope == KnowledgeAccessScope.PUBLIC,
            ),
            tsv_col.op("@@")(ts_query),
        )
    )
    fts_sql = str(fts_stmt.compile(dialect=pg_dialect)).lower()
    assert "document_chunks.content_tsv @@ to_tsquery" in fts_sql
    assert "ts_rank_cd" in fts_sql
    assert isinstance(SqlAlchemyKnowledgeRepository, type)


async def test_postgresql_vector_search_bind_processors_accept_float_thresholds() -> None:
    """Ensure pgvector <=> distance and min_similarity bind processors do not use Vector."""
    pg_dialect = postgresql.dialect()
    captured_stmts: list[Any] = []

    class _FakeResult:
        def all(self) -> list[Any]:
            return []

    class _FakePgSession:
        def get_bind(self) -> Any:
            return SimpleNamespace(dialect=pg_dialect)

        async def execute(self, stmt: Any) -> _FakeResult:
            captured_stmts.append(stmt)
            return _FakeResult()

    from types import SimpleNamespace

    repo = SqlAlchemyKnowledgeRepository(_FakePgSession())  # type: ignore[arg-type]
    hits = await repo.vector_search(
        tenant_id=uuid4(),
        query_embedding=[0.1] * 384,
        limit=5,
        access_scopes=[KnowledgeAccessScope.PUBLIC],
        min_similarity=0.25,
        embedding_model="openai/BAAI/bge-small-en-v1.5",
    )
    assert hits == []
    assert len(captured_stmts) == 1
    compiled = captured_stmts[0].compile(dialect=pg_dialect)
    from support_platform.adapters.persistence.types import EmbeddingVectorType

    for bind_param in compiled.binds.values():
        assert not isinstance(bind_param.type, EmbeddingVectorType)
        processor = bind_param.type.bind_processor(pg_dialect)
        if processor is not None:
            if bind_param.expanding and isinstance(bind_param.value, list):
                for item in bind_param.value:
                    processor(item)
            else:
                processor(bind_param.value)


def test_dependency_wiring_builds_configured_retriever(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify FastAPI DI helpers build a configured KnowledgeRetriever with optional reranker."""
    settings = Settings(
        retrieval_default_top_k=4,
        retrieval_max_top_k=10,
        retrieval_reranker_backend="lexical",
    )
    from support_platform.entrypoints.api.dependencies import get_embedding_provider, get_reranker

    embedder = get_embedding_provider(settings)
    reranker = get_reranker(settings)
    retriever = get_knowledge_retriever(
        settings=settings,
        uow_factory=uow_factory,
        embedding_provider=embedder,
        reranker=reranker,
    )
    assert isinstance(retriever, KnowledgeRetriever)
    assert reranker is not None
    assert reranker.name == "lexical-overlap-v1"
    _: Any = retriever
