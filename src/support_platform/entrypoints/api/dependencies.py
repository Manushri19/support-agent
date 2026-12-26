"""Centralized FastAPI database, authentication, CSRF, and RBAC dependencies."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any, Literal, cast

from fastapi import Depends, Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.langgraph_checkpointer import PostgresCheckpointerManager
from support_platform.adapters.persistence.unit_of_work import SqlAlchemyUnitOfWork
from support_platform.adapters.queue.celery_dispatcher import CeleryIngestionDispatcher
from support_platform.adapters.secrets.resolver import EnvAndCipherCredentialResolver
from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.adapters.storage.minio import MinioObjectStorage
from support_platform.config.settings import Settings
from support_platform.core.domain.entities import AuthenticatedPrincipal
from support_platform.core.domain.enums import ChannelType, MembershipRole
from support_platform.core.ports.channels import AttachmentStoragePort
from support_platform.core.ports.knowledge import (
    EmbeddingProvider,
    IngestionTaskDispatcher,
    KnowledgeRetriever,
    Reranker,
)
from support_platform.core.ports.llm import LLMProvider
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.integrations.email.adapter import EmailChannelAdapter
from support_platform.integrations.knowledge.litellm_embeddings import LiteLLMEmbeddingProvider
from support_platform.integrations.knowledge.reranker import HttpReranker, LexicalOverlapReranker
from support_platform.integrations.llm.litellm_provider import LiteLLMProvider
from support_platform.modules.agent.nodes import AgentNodeConfig
from support_platform.modules.agent.orchestrator import SupportAgentOrchestrator
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.modules.approvals.service import ApprovalService
from support_platform.modules.auth.service import AuthPolicyConfig, AuthService
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.delivery.service import OutboundDeliveryService
from support_platform.modules.knowledge.retrieval_service import (
    KnowledgeRetrievalConfig,
    KnowledgeRetrievalService,
)
from support_platform.modules.knowledge.service import KnowledgeService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import AuthenticationError, AuthorizationError
from support_platform.shared.security import SecretCipher, constant_time_compare, hash_token
from support_platform.shared.types import ActorType, TenantContext

_SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def get_settings_dep(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_db_manager(request: Request) -> DatabaseManager:
    """Return the application-scoped DatabaseManager initialized during lifespan."""
    manager: DatabaseManager = request.app.state.db_manager
    return manager


async def get_db_session(
    db_manager: DatabaseManager = Depends(get_db_manager),  # noqa: B008
) -> AsyncIterator[AsyncSession]:
    """Provide an async SQLAlchemy session per request."""
    async with db_manager.session() as session:
        yield session


def get_uow_factory(
    db_manager: DatabaseManager = Depends(get_db_manager),  # noqa: B008
) -> Callable[[], UnitOfWork]:
    """Return a UnitOfWork factory bound to the centralized session factory."""

    def _factory() -> UnitOfWork:
        return SqlAlchemyUnitOfWork(db_manager.session_factory)

    return _factory


def get_tenancy_service(
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> TenancyService:
    return TenancyService(uow_factory)


def get_conversation_service(
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> ConversationService:
    return ConversationService(uow_factory)


def get_attachment_storage(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
) -> AttachmentStoragePort:
    if settings.storage_backend.lower() == "minio":
        return MinioObjectStorage(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key.get_secret_value(),
            bucket=settings.minio_bucket,
            secure=settings.minio_secure,
        )
    return LocalAttachmentStorage(settings.storage_local_root)


def get_ingestion_dispatcher(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
) -> IngestionTaskDispatcher:
    from support_platform.entrypoints.celery_app import create_celery_app

    return CeleryIngestionDispatcher(create_celery_app(settings))


def get_knowledge_service(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
    storage: AttachmentStoragePort = Depends(get_attachment_storage),  # noqa: B008
    dispatcher: IngestionTaskDispatcher = Depends(get_ingestion_dispatcher),  # noqa: B008
) -> KnowledgeService:
    return KnowledgeService(
        uow_factory,
        storage=storage,
        task_dispatcher=dispatcher,
        max_file_bytes=settings.knowledge_max_file_bytes,
    )


def get_embedding_provider(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
) -> EmbeddingProvider:
    api_key = (
        settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key is not None
        else None
    )
    return LiteLLMEmbeddingProvider(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        version=settings.embedding_version,
        api_base=settings.embedding_api_base,
        api_key=api_key,
        timeout_seconds=settings.embedding_timeout_seconds,
        batch_size=settings.embedding_batch_size,
    )


def get_reranker(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
) -> Reranker | None:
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


def get_knowledge_retriever(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),  # noqa: B008
    reranker: Reranker | None = Depends(get_reranker),  # noqa: B008
) -> KnowledgeRetriever:
    config = KnowledgeRetrievalConfig(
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
    )
    return KnowledgeRetrievalService(
        uow_factory,
        embedding_provider=embedding_provider,
        reranker=reranker,
        config=config,
    )


def get_agent_workflow_service(
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> AgentWorkflowService:
    return AgentWorkflowService(uow_factory)


def get_approval_service(
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> ApprovalService:
    return ApprovalService(uow_factory)


def get_llm_provider(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
) -> LLMProvider:
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key is not None else None
    raw_mode = settings.llm_response_format_mode.strip().lower()
    mode = raw_mode if raw_mode in ("auto", "json_schema", "json_object", "prompt") else "auto"
    return LiteLLMProvider(
        model=settings.llm_model,
        api_base=settings.llm_api_base,
        api_key=api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        response_format_mode=cast(Literal["auto", "json_schema", "json_object", "prompt"], mode),
    )


async def get_optional_checkpointer(
    request: Request,
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
) -> BaseCheckpointSaver[Any] | None:
    """Lazily open a PostgreSQL LangGraph checkpointer when running against PostgreSQL."""
    if not settings.database_url.startswith("postgresql"):
        return None
    manager = getattr(request.app.state, "checkpointer_manager", None)
    if manager is None:
        manager = PostgresCheckpointerManager(
            settings.database_url,
            min_size=settings.langgraph_checkpointer_pool_min_size,
            max_size=settings.langgraph_checkpointer_pool_max_size,
            strict_msgpack=settings.langgraph_strict_msgpack,
            auto_setup=False,
        )
        await manager.open()
        request.app.state.checkpointer_manager = manager
    saver: BaseCheckpointSaver[Any] = manager.checkpointer
    return saver


def get_support_agent_orchestrator(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
    llm_provider: LLMProvider = Depends(get_llm_provider),  # noqa: B008
    knowledge_retriever: KnowledgeRetriever = Depends(get_knowledge_retriever),  # noqa: B008
    workflow_service: AgentWorkflowService = Depends(get_agent_workflow_service),  # noqa: B008
    checkpointer: BaseCheckpointSaver[Any] | None = Depends(get_optional_checkpointer),  # noqa: B008
) -> SupportAgentOrchestrator:
    node_config = AgentNodeConfig(
        evidence_min_score=settings.agent_evidence_min_score,
        min_confidence=settings.agent_min_confidence,
        max_history_messages=settings.agent_max_history_messages,
        retrieval_top_k=settings.retrieval_default_top_k,
        llm_temperature=settings.llm_temperature,
        llm_max_tokens=settings.llm_max_tokens,
    )
    return SupportAgentOrchestrator(
        uow_factory=uow_factory,
        llm_provider=llm_provider,
        knowledge_retriever=knowledge_retriever,
        checkpointer=checkpointer,
        workflow_service=workflow_service,
        node_config=node_config,
    )


def get_outbound_delivery_service(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> OutboundDeliveryService:
    cipher: SecretCipher | None = None
    key_value = settings.credentials_encryption_key.get_secret_value()
    if not key_value.startswith("dev-only"):
        cipher = SecretCipher(key_value)
    return OutboundDeliveryService(
        uow_factory,
        adapters={
            ChannelType.EMAIL: EmailChannelAdapter(
                imap_timeout_seconds=settings.email_imap_timeout_seconds,
                smtp_timeout_seconds=settings.email_smtp_timeout_seconds,
            )
        },
        attachment_storage=LocalAttachmentStorage(settings.storage_local_root),
        credential_resolver=EnvAndCipherCredentialResolver(cipher=cipher),
    )


def get_auth_service(
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> AuthService:
    policy = AuthPolicyConfig(
        session_ttl_minutes=settings.session_ttl_minutes,
        invitation_ttl_hours=settings.invitation_ttl_hours,
        max_failed_attempts=settings.auth_max_failed_attempts,
        lockout_seconds=settings.auth_lockout_seconds,
        ip_rate_limit_max=settings.auth_ip_rate_limit_max,
        ip_rate_limit_window_seconds=settings.auth_ip_rate_limit_window_seconds,
    )
    return AuthService(uow_factory, policy=policy)


async def get_current_principal(
    request: Request,
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> AuthenticatedPrincipal:
    """Authenticate session cookie, enforce active membership, and validate CSRF on mutations."""
    raw_session = request.cookies.get(settings.session_cookie_name)
    if not raw_session:
        raise AuthenticationError("Authentication required.")

    principal = await auth_service.authenticate_session(raw_session)

    if request.method.upper() not in _SAFE_HTTP_METHODS:
        csrf_cookie = request.cookies.get(settings.csrf_cookie_name)
        csrf_header = request.headers.get(settings.csrf_header_name)
        if not csrf_cookie or not csrf_header:
            raise AuthorizationError("CSRF token missing.")
        if not constant_time_compare(csrf_cookie, csrf_header):
            raise AuthorizationError("CSRF token mismatch.")
        if not constant_time_compare(hash_token(csrf_header), principal.csrf_token_hash):
            raise AuthorizationError("CSRF token invalid for session.")

    return principal


def get_tenant_context(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),  # noqa: B008
) -> TenantContext:
    """Derive TenantContext exclusively from the server-verified authenticated session."""
    return TenantContext(
        tenant_id=principal.tenant_id,
        actor_type=ActorType.USER,
        actor_id=str(principal.user_id),
    )


def require_roles(
    *allowed_roles: MembershipRole,
) -> Callable[[AuthenticatedPrincipal], AuthenticatedPrincipal]:
    """Dependency enforcing role-based access control for the authenticated tenant membership."""

    def _checker(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),  # noqa: B008
    ) -> AuthenticatedPrincipal:
        if principal.role not in allowed_roles:
            raise AuthorizationError("Insufficient permissions for this resource.")
        return principal

    return _checker
