"""Celery application and retry-safe, idempotent background worker tasks.

Configured with ``task_acks_late=True``, ``task_reject_on_worker_lost=True``, and
``worker_prefetch_multiplier=1`` for at-least-once delivery semantics; every task
relies on atomic DB claiming and unique constraints for idempotent execution.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any, Literal, cast
from uuid import UUID

from celery import Celery

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.langgraph_checkpointer import PostgresCheckpointerManager
from support_platform.adapters.persistence.unit_of_work import SqlAlchemyUnitOfWork
from support_platform.adapters.secrets.resolver import EnvAndCipherCredentialResolver
from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.adapters.storage.minio import MinioObjectStorage
from support_platform.config.settings import Settings, get_settings
from support_platform.core.domain.enums import ChannelType, OutboundDeliveryStatus
from support_platform.core.ports.channels import AttachmentStoragePort, ChannelAdapter
from support_platform.core.ports.knowledge import Reranker
from support_platform.integrations.email.adapter import EmailChannelAdapter
from support_platform.integrations.knowledge.chunker import StructureAwareChunker
from support_platform.integrations.knowledge.docling_parser import DoclingDocumentParser
from support_platform.integrations.knowledge.litellm_embeddings import LiteLLMEmbeddingProvider
from support_platform.integrations.knowledge.reranker import HttpReranker, LexicalOverlapReranker
from support_platform.integrations.llm.litellm_provider import LiteLLMProvider
from support_platform.modules.agent.nodes import AgentNodeConfig
from support_platform.modules.agent.orchestrator import SupportAgentOrchestrator
from support_platform.modules.delivery.service import OutboundDeliveryService
from support_platform.modules.knowledge.ingestion_service import (
    IngestionOutcome,
    KnowledgeIngestionService,
)
from support_platform.modules.knowledge.retrieval_service import (
    KnowledgeRetrievalConfig,
    KnowledgeRetrievalService,
)
from support_platform.shared.errors import ExternalTransientError, RateLimitExceededError
from support_platform.shared.logging import configure_logging
from support_platform.shared.security import SecretCipher
from support_platform.shared.types import ActorType, TenantContext


def _run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    if sys.platform == "win32":
        return asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(coro)


def _build_cipher(settings: Settings) -> SecretCipher | None:
    key_value = settings.credentials_encryption_key.get_secret_value()
    if key_value.startswith("dev-only"):
        return None
    return SecretCipher(key_value)


def _build_reranker(settings: Settings) -> Reranker | None:
    backend = settings.retrieval_reranker_backend.strip().lower()
    if backend == "lexical":
        return LexicalOverlapReranker()
    if backend == "http" and settings.retrieval_reranker_api_base:
        api_key = (
            settings.retrieval_reranker_api_key.get_secret_value()
            if settings.retrieval_reranker_api_key is not None
            else None
        )
        return HttpReranker(
            endpoint_url=settings.retrieval_reranker_api_base,
            model=settings.retrieval_reranker_model,
            api_key=api_key,
            timeout_seconds=settings.retrieval_reranker_timeout_seconds,
        )
    return None


def _build_delivery_service(
    settings: Settings, db_manager: DatabaseManager
) -> OutboundDeliveryService:
    adapters: dict[ChannelType, ChannelAdapter] = {
        ChannelType.EMAIL: EmailChannelAdapter(
            imap_timeout_seconds=settings.email_imap_timeout_seconds,
            smtp_timeout_seconds=settings.email_smtp_timeout_seconds,
        )
    }
    return OutboundDeliveryService(
        lambda: SqlAlchemyUnitOfWork(db_manager.session_factory),
        adapters=adapters,
        attachment_storage=build_storage_from_settings(settings),
        credential_resolver=EnvAndCipherCredentialResolver(cipher=_build_cipher(settings)),
    )


def _build_orchestrator(
    settings: Settings,
    db_manager: DatabaseManager,
    cp_manager: PostgresCheckpointerManager | None,
) -> SupportAgentOrchestrator:
    def uow_factory() -> SqlAlchemyUnitOfWork:
        return SqlAlchemyUnitOfWork(db_manager.session_factory)

    emb_api_key = (
        settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key is not None
        else None
    )
    embedding_provider = LiteLLMEmbeddingProvider(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        version=settings.embedding_version,
        api_base=settings.embedding_api_base,
        api_key=emb_api_key,
        timeout_seconds=settings.embedding_timeout_seconds,
        batch_size=settings.embedding_batch_size,
    )
    retriever = KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=embedding_provider,
        reranker=_build_reranker(settings),
        config=KnowledgeRetrievalConfig(
            default_top_k=settings.retrieval_default_top_k,
            max_top_k=settings.retrieval_max_top_k,
            default_vector_candidate_limit=settings.retrieval_vector_candidate_limit,
            default_fts_candidate_limit=settings.retrieval_fts_candidate_limit,
            max_candidate_limit=settings.retrieval_max_candidate_limit,
            rrf_k=settings.retrieval_rrf_k,
            vector_weight=settings.retrieval_vector_weight,
            fts_weight=settings.retrieval_fts_weight,
            default_min_score=settings.retrieval_min_score,
            default_min_vector_similarity=settings.retrieval_min_vector_similarity,
            rerank_candidate_limit=settings.retrieval_rerank_candidate_limit,
            reranker_fail_open=settings.retrieval_reranker_fail_open,
            strict_embedding_model_match=settings.retrieval_strict_embedding_model_match,
        ),
    )
    llm_api_key = (
        settings.llm_api_key.get_secret_value() if settings.llm_api_key is not None else None
    )
    raw_mode = settings.llm_response_format_mode.strip().lower()
    mode = raw_mode if raw_mode in ("auto", "json_schema", "json_object", "prompt") else "auto"
    llm_provider = LiteLLMProvider(
        model=settings.llm_model,
        api_base=settings.llm_api_base,
        api_key=llm_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        response_format_mode=cast(Literal["auto", "json_schema", "json_object", "prompt"], mode),
    )
    return SupportAgentOrchestrator(
        uow_factory=uow_factory,
        llm_provider=llm_provider,
        knowledge_retriever=retriever,
        checkpointer=cp_manager.checkpointer if cp_manager is not None else None,
        node_config=AgentNodeConfig(
            evidence_min_score=settings.agent_evidence_min_score,
            min_confidence=settings.agent_min_confidence,
            max_history_messages=settings.agent_max_history_messages,
            retrieval_top_k=settings.retrieval_default_top_k,
            llm_temperature=settings.llm_temperature,
            llm_max_tokens=settings.llm_max_tokens,
        ),
    )


def build_storage_from_settings(settings: Settings) -> AttachmentStoragePort:
    if settings.storage_backend.lower() == "minio":
        return MinioObjectStorage(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key.get_secret_value(),
            bucket=settings.minio_bucket,
            secure=settings.minio_secure,
        )
    return LocalAttachmentStorage(settings.storage_local_root)


def create_celery_app(settings: Settings | None = None) -> Celery:
    resolved = settings or get_settings()
    app = Celery(
        "support_platform",
        broker=resolved.celery_broker_url,
        backend=resolved.celery_result_backend,
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        timezone="UTC",
        enable_utc=True,
    )
    return app


celery_app = create_celery_app()


async def _run_ingestion_async(
    *,
    settings: Settings,
    tenant_id: UUID,
    document_id: UUID,
    force_reindex: bool,
) -> IngestionOutcome:
    db_manager = DatabaseManager(settings.database_url)
    try:
        api_key = (
            settings.embedding_api_key.get_secret_value()
            if settings.embedding_api_key is not None
            else None
        )
        service = KnowledgeIngestionService(
            lambda: SqlAlchemyUnitOfWork(db_manager.session_factory),
            storage=build_storage_from_settings(settings),
            parser=DoclingDocumentParser(),
            chunker=StructureAwareChunker(
                chunk_size=settings.knowledge_chunk_size,
                chunk_overlap=settings.knowledge_chunk_overlap,
            ),
            embedding_provider=LiteLLMEmbeddingProvider(
                model=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
                version=settings.embedding_version,
                api_base=settings.embedding_api_base,
                api_key=api_key,
                timeout_seconds=settings.embedding_timeout_seconds,
                batch_size=settings.embedding_batch_size,
            ),
            expected_index_dimension=settings.embedding_dimensions,
        )
        return await service.ingest_document(
            tenant_id=tenant_id,
            document_id=document_id,
            force_reindex=force_reindex,
        )
    finally:
        await db_manager.dispose()


async def _run_outbound_delivery_async(
    *,
    settings: Settings,
    tenant_id: UUID,
    delivery_id: UUID,
    ignore_retry_window: bool = True,
) -> dict[str, object]:
    db_manager = DatabaseManager(settings.database_url)
    try:
        service = _build_delivery_service(settings, db_manager)
        ctx = TenantContext(
            tenant_id=tenant_id,
            actor_type=ActorType.SYSTEM,
            actor_id="celery-outbound-delivery",
        )
        delivery = await service.dispatch_delivery(
            ctx,
            delivery_id=delivery_id,
            ignore_retry_window=ignore_retry_window,
        )
        if delivery.status == OutboundDeliveryStatus.SENDING:
            raise ExternalTransientError("Outbound delivery is currently leased by another worker.")
        if delivery.status == OutboundDeliveryStatus.FAILED and delivery.next_retry_at is not None:
            raise ExternalTransientError(
                delivery.last_error or "Retryable outbound delivery failure."
            )
        return {
            "delivery_id": str(delivery.id),
            "status": str(delivery.status),
            "attempt_count": delivery.attempt_count,
            "provider_message_id": delivery.provider_message_id,
        }
    finally:
        await db_manager.dispose()


async def _run_triage_async(
    *,
    settings: Settings,
    tenant_id: UUID,
    conversation_id: UUID,
    incoming_message_id: UUID,
) -> dict[str, object]:
    db_manager = DatabaseManager(settings.database_url)
    cp_manager: PostgresCheckpointerManager | None = None
    try:
        if settings.database_url.startswith("postgresql"):
            cp_manager = PostgresCheckpointerManager(
                settings.database_url,
                min_size=settings.langgraph_checkpointer_pool_min_size,
                max_size=settings.langgraph_checkpointer_pool_max_size,
                strict_msgpack=settings.langgraph_strict_msgpack,
                auto_setup=False,
            )
            await cp_manager.open()
        orchestrator = _build_orchestrator(settings, db_manager, cp_manager)
        ctx = TenantContext(
            tenant_id=tenant_id,
            actor_type=ActorType.SYSTEM,
            actor_id="celery-agent-triage",
        )
        outcome = await orchestrator.run_for_message(
            ctx,
            conversation_id=conversation_id,
            incoming_message_id=incoming_message_id,
            force_rerun=False,
        )
        return {
            "agent_run_id": str(outcome.agent_run_id),
            "response_draft_id": (
                str(outcome.response_draft_id) if outcome.response_draft_id else None
            ),
            "reused_existing": outcome.reused_existing,
            "decision_status": str(outcome.response.decision_status),
        }
    finally:
        if cp_manager is not None:
            await cp_manager.close()
        await db_manager.dispose()


async def _run_outbox_relay_async(*, settings: Settings, limit: int = 50) -> dict[str, int]:
    db_manager = DatabaseManager(settings.database_url)
    cp_manager: PostgresCheckpointerManager | None = None
    try:
        if settings.database_url.startswith("postgresql"):
            cp_manager = PostgresCheckpointerManager(
                settings.database_url,
                min_size=settings.langgraph_checkpointer_pool_min_size,
                max_size=settings.langgraph_checkpointer_pool_max_size,
                strict_msgpack=settings.langgraph_strict_msgpack,
                auto_setup=False,
            )
            await cp_manager.open()
        orchestrator = _build_orchestrator(settings, db_manager, cp_manager)
        delivery_service = _build_delivery_service(settings, db_manager)
        triaged = await orchestrator.process_pending_triage_events(limit=limit)
        deliveries = await delivery_service.process_pending_delivery_outbox(limit=limit)
        retried = await delivery_service.dispatch_pending_deliveries(limit=limit)
        return {
            "triaged": triaged,
            "dispatched": len(deliveries),
            "retried": len(retried),
        }
    finally:
        if cp_manager is not None:
            await cp_manager.close()
        await db_manager.dispose()


@celery_app.task(  # type: ignore[untyped-decorator]
    name="knowledge.ingest_document",
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(ExternalTransientError, RateLimitExceededError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def ingest_knowledge_document_task(
    *,
    tenant_id: str,
    document_id: str,
    force_reindex: bool = False,
) -> dict[str, object]:
    """Celery task executing retry-safe document parsing, chunking, and pgvector indexing."""
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    outcome = _run_async(
        _run_ingestion_async(
            settings=settings,
            tenant_id=UUID(tenant_id),
            document_id=UUID(document_id),
            force_reindex=force_reindex,
        )
    )
    return {
        "document_id": str(outcome.document_id),
        "status": str(outcome.status),
        "chunk_count": outcome.chunk_count,
        "skipped": outcome.skipped,
    }


@celery_app.task(  # type: ignore[untyped-decorator]
    name="delivery.dispatch_outbound",
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(ExternalTransientError, RateLimitExceededError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=5,
)
def dispatch_outbound_delivery_task(
    *,
    tenant_id: str,
    delivery_id: str,
) -> dict[str, object]:
    """Idempotent late-ack Celery task for at-least-once outbound delivery dispatch."""
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    return _run_async(
        _run_outbound_delivery_async(
            settings=settings,
            tenant_id=UUID(tenant_id),
            delivery_id=UUID(delivery_id),
        )
    )


@celery_app.task(  # type: ignore[untyped-decorator]
    name="agent.triage_message",
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(ExternalTransientError, RateLimitExceededError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def triage_inbound_message_task(
    *,
    tenant_id: str,
    conversation_id: str,
    incoming_message_id: str,
) -> dict[str, object]:
    """Idempotent late-ack Celery task for at-least-once AI support triage."""
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    return _run_async(
        _run_triage_async(
            settings=settings,
            tenant_id=UUID(tenant_id),
            conversation_id=UUID(conversation_id),
            incoming_message_id=UUID(incoming_message_id),
        )
    )


@celery_app.task(  # type: ignore[untyped-decorator]
    name="outbox.relay_pending",
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(ExternalTransientError, RateLimitExceededError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def relay_pending_outbox_task(*, limit: int = 50) -> dict[str, int]:
    """Idempotent late-ack Celery task relaying pending triage and delivery outbox events."""
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    return _run_async(_run_outbox_relay_async(settings=settings, limit=limit))
