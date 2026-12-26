"""Independently executable background worker for IMAP polling, AI triage, and outbound retries."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
from typing import Literal, cast

import structlog

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.langgraph_checkpointer import PostgresCheckpointerManager
from support_platform.adapters.persistence.unit_of_work import SqlAlchemyUnitOfWork
from support_platform.adapters.secrets.resolver import EnvAndCipherCredentialResolver
from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.config.settings import Settings, get_settings
from support_platform.core.domain.enums import ChannelType
from support_platform.core.ports.channels import ChannelAdapter
from support_platform.core.ports.knowledge import Reranker
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.integrations.email.adapter import EmailChannelAdapter
from support_platform.integrations.knowledge.litellm_embeddings import LiteLLMEmbeddingProvider
from support_platform.integrations.knowledge.reranker import HttpReranker, LexicalOverlapReranker
from support_platform.integrations.llm.litellm_provider import LiteLLMProvider
from support_platform.modules.agent.nodes import AgentNodeConfig
from support_platform.modules.agent.orchestrator import SupportAgentOrchestrator
from support_platform.modules.channels.sync_service import ChannelSyncService
from support_platform.modules.delivery.service import OutboundDeliveryService
from support_platform.modules.knowledge.retrieval_service import (
    KnowledgeRetrievalConfig,
    KnowledgeRetrievalService,
)
from support_platform.shared.logging import configure_logging
from support_platform.shared.security import SecretCipher

logger = structlog.get_logger(__name__)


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


async def run_worker_loop(settings: Settings, *, stop_event: asyncio.Event | None = None) -> None:
    """Poll active mailboxes, run LangGraph AI triage, and dispatch approved deliveries."""
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    db_manager = DatabaseManager(settings.database_url)
    cp_manager: PostgresCheckpointerManager | None = None
    if settings.database_url.startswith("postgresql"):
        cp_manager = PostgresCheckpointerManager(
            settings.database_url,
            min_size=settings.langgraph_checkpointer_pool_min_size,
            max_size=settings.langgraph_checkpointer_pool_max_size,
            strict_msgpack=settings.langgraph_strict_msgpack,
            auto_setup=False,
        )
        await cp_manager.open()

    cipher: SecretCipher | None = None
    key_value = settings.credentials_encryption_key.get_secret_value()
    if not key_value.startswith("dev-only"):
        cipher = SecretCipher(key_value)

    adapters: dict[ChannelType, ChannelAdapter] = {
        ChannelType.EMAIL: EmailChannelAdapter(
            imap_timeout_seconds=settings.email_imap_timeout_seconds,
            smtp_timeout_seconds=settings.email_smtp_timeout_seconds,
        )
    }
    storage = LocalAttachmentStorage(settings.storage_local_root)
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    def uow_factory() -> UnitOfWork:
        return SqlAlchemyUnitOfWork(db_manager.session_factory)

    sync_service = ChannelSyncService(
        uow_factory,
        adapters=adapters,
        attachment_storage=storage,
        credential_resolver=resolver,
    )
    delivery_service = OutboundDeliveryService(
        uow_factory,
        adapters=adapters,
        attachment_storage=storage,
        credential_resolver=resolver,
    )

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
    orchestrator = SupportAgentOrchestrator(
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

    shutdown = stop_event or asyncio.Event()
    logger.info(
        "support_worker_started",
        poll_interval_seconds=settings.email_poll_interval_seconds,
        llm_model=settings.llm_model,
    )
    try:
        while not shutdown.is_set():
            await sync_service.sync_all_active_email_accounts(
                batch_limit=settings.email_sync_batch_limit
            )
            await orchestrator.process_pending_triage_events(limit=settings.email_sync_batch_limit)
            await delivery_service.process_pending_delivery_outbox(
                limit=settings.email_sync_batch_limit
            )
            await delivery_service.dispatch_pending_deliveries(
                limit=settings.email_sync_batch_limit
            )
            try:
                await asyncio.wait_for(
                    shutdown.wait(), timeout=settings.email_poll_interval_seconds
                )
            except TimeoutError:
                continue
    finally:
        if cp_manager is not None:
            await cp_manager.close()
        await db_manager.dispose()
        logger.info("support_worker_stopped")


def main() -> int:
    settings = get_settings()
    stop_event = asyncio.Event()

    async def _runner() -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                asyncio.get_running_loop().add_signal_handler(sig, stop_event.set)
        await run_worker_loop(settings, stop_event=stop_event)

    if sys.platform == "win32":
        asyncio.run(_runner(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(_runner())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
