"""Operator CLI for initial-admin bootstrap, knowledge query checks, and email triage checks."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.langgraph_checkpointer import PostgresCheckpointerManager
from support_platform.adapters.persistence.unit_of_work import SqlAlchemyUnitOfWork
from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.config.settings import Settings, get_settings
from support_platform.core.domain.contracts import (
    CustomerIdentity,
    DeliveryMetadata,
    MessageTimestamps,
    NormalizedMessage,
    Participant,
    RetrievalQuery,
    ThreadingMetadata,
)
from support_platform.core.domain.entities import Membership, Tenant, User
from support_platform.core.domain.enums import (
    AccountStatus,
    ChannelType,
    DeliveryStatus,
    KnowledgeAccessScope,
    MessageDirection,
    MessageType,
    ParticipantRole,
)
from support_platform.core.ports.channels import ChannelAccountCredentials, RawInboundPayload
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.integrations.email.adapter import EmailChannelAdapter
from support_platform.integrations.knowledge.litellm_embeddings import LiteLLMEmbeddingProvider
from support_platform.integrations.llm.litellm_provider import LiteLLMProvider
from support_platform.modules.agent.nodes import AgentNodeConfig
from support_platform.modules.agent.orchestrator import SupportAgentOrchestrator
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.knowledge.retrieval_service import (
    KnowledgeRetrievalConfig,
    KnowledgeRetrievalService,
)
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import ResourceNotFoundError
from support_platform.shared.types import ActorType, TenantContext, utc_now


async def bootstrap_initial_admin(
    *,
    database_url: str,
    tenant_name: str,
    tenant_slug: str,
    admin_email: str,
    admin_password: str,
    admin_full_name: str | None = None,
) -> tuple[Tenant, User, Membership]:
    """Provision an initial tenant and tenant_admin user via CLI/operator bootstrap."""
    db_manager = DatabaseManager(database_url)
    try:
        tenancy = TenancyService(lambda: SqlAlchemyUnitOfWork(db_manager.session_factory))
        tenant, _settings, user, membership = await tenancy.create_tenant_with_admin(
            name=tenant_name,
            slug=tenant_slug,
            admin_email=admin_email,
            admin_password=admin_password,
            admin_full_name=admin_full_name,
        )
        return tenant, user, membership
    finally:
        await db_manager.dispose()


def _build_retriever(settings: Settings, db_manager: DatabaseManager) -> KnowledgeRetrievalService:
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
    return KnowledgeRetrievalService(
        lambda: SqlAlchemyUnitOfWork(db_manager.session_factory),
        embedding_provider=embedding_provider,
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


async def run_query_knowledge(
    *,
    settings: Settings,
    tenant_slug: str,
    query_text: str,
    top_k: int,
) -> dict[str, Any]:
    """Run a tenant-scoped hybrid knowledge retrieval query and return JSON output."""
    db_manager = DatabaseManager(settings.database_url)
    try:
        async with SqlAlchemyUnitOfWork(db_manager.session_factory) as uow:
            tenant = await uow.tenants.get_by_slug(tenant_slug.strip().lower())
            if tenant is None:
                raise ResourceNotFoundError(f"Tenant slug '{tenant_slug}' not found.")

        ctx = TenantContext(tenant_id=tenant.id, actor_type=ActorType.SYSTEM, actor_id="cli")
        retriever = _build_retriever(settings, db_manager)
        result = await retriever.retrieve(
            ctx,
            RetrievalQuery(
                tenant_id=tenant.id,
                query_text=query_text,
                top_k=top_k,
                access_scopes=[KnowledgeAccessScope.PUBLIC],
            ),
        )
        return {
            "tenant_id": str(result.tenant_id),
            "tenant_slug": tenant.slug,
            "query_text": result.query_text,
            "has_relevant_evidence": result.diagnostics.has_relevant_evidence,
            "passages": [
                {
                    "document_id": str(c.document_id),
                    "chunk_id": str(c.chunk_id),
                    "document_title": c.document_title,
                    "filename": c.source_document.filename,
                    "score": round(c.score, 4),
                    "retrieval_method": str(c.retrieval_method),
                    "heading": c.heading,
                    "page_number": c.page_number,
                    "content": c.content,
                }
                for c in result.chunks
            ],
            "diagnostics": result.diagnostics.model_dump(mode="json"),
        }
    finally:
        await db_manager.dispose()


async def run_triage_email(
    *,
    settings: Settings,
    tenant_slug: str,
    sender: str | None,
    subject: str | None,
    body: str | None,
    eml_file: str | None,
) -> dict[str, Any]:
    """Ingest an incoming email (or raw .eml) as NormalizedMessage and run the LangGraph agent."""
    db_manager = DatabaseManager(settings.database_url)
    cp_manager: PostgresCheckpointerManager | None = None
    try:

        def uow_factory() -> UnitOfWork:
            return SqlAlchemyUnitOfWork(db_manager.session_factory)

        async with uow_factory() as uow:
            tenant = await uow.tenants.get_by_slug(tenant_slug.strip().lower())
            if tenant is None:
                raise ResourceNotFoundError(f"Tenant slug '{tenant_slug}' not found.")
            accounts = await uow.channel_accounts.list_by_tenant(
                tenant.id, channel=ChannelType.EMAIL
            )
            active_account = next((a for a in accounts if a.status == AccountStatus.ACTIVE), None)
            if active_account is None:
                active_account = await uow.channel_accounts.create(
                    tenant_id=tenant.id,
                    channel=ChannelType.EMAIL,
                    display_name=f"{tenant.name} Support",
                    external_account_ref=f"support@{tenant.slug}.local",
                )

        ctx = TenantContext(tenant_id=tenant.id, actor_type=ActorType.SYSTEM, actor_id="cli")
        now = utc_now()

        if eml_file:
            raw_bytes = await asyncio.to_thread(Path(eml_file).read_bytes)
            adapter = EmailChannelAdapter()
            creds = ChannelAccountCredentials(
                channel_account_id=active_account.id,
                tenant_id=tenant.id,
                provider="cli",
                configuration_reference="cli://local",
                secret_payload={},
            )
            storage = LocalAttachmentStorage(settings.storage_local_root)
            parsed_msgs = await adapter.normalize_inbound(
                RawInboundPayload(
                    channel=ChannelType.EMAIL,
                    channel_account_id=active_account.id,
                    tenant_id=tenant.id,
                    headers={},
                    body=raw_bytes,
                    received_at=now,
                ),
                creds,
                storage,
            )
            if not parsed_msgs:
                raise ResourceNotFoundError("No usable email message parsed from .eml file.")
            norm_msg = parsed_msgs[0]
        else:
            if not sender or not body:
                raise ValueError("Provide either --eml-file or both --sender and --body.")
            ext_id = f"<cli-{uuid4()}@{tenant.slug}.local>"
            norm_msg = NormalizedMessage(
                tenant_id=tenant.id,
                channel=ChannelType.EMAIL,
                channel_account_id=active_account.id,
                external_message_id=ext_id,
                direction=MessageDirection.INBOUND,
                message_type=MessageType.TEXT,
                customer_identity=CustomerIdentity(
                    channel=ChannelType.EMAIL,
                    external_identity=sender.strip().lower(),
                    display_name=None,
                    is_verified=False,
                ),
                sender=Participant(
                    role=ParticipantRole.CUSTOMER,
                    identifier=sender.strip().lower(),
                    display_name=None,
                ),
                recipients=[
                    Participant(
                        role=ParticipantRole.SYSTEM,
                        identifier=active_account.external_account_ref,
                        display_name=active_account.display_name,
                    )
                ],
                text_content=body,
                timestamps=MessageTimestamps(occurred_at=now, received_at=now, ingested_at=now),
                threading=ThreadingMetadata(
                    thread_key=f"cli-thread-{uuid4()}",
                    root_external_message_id=ext_id,
                    topic=subject,
                ),
                delivery=DeliveryMetadata(status=DeliveryStatus.RECEIVED),
            )

        conv_service = ConversationService(uow_factory)
        _cust, conv, persisted_msg, _atts = await conv_service.ingest_normalized_message(
            ctx, norm_msg
        )

        if settings.database_url.startswith("postgresql"):
            cp_manager = PostgresCheckpointerManager(
                settings.database_url,
                min_size=settings.langgraph_checkpointer_pool_min_size,
                max_size=settings.langgraph_checkpointer_pool_max_size,
                strict_msgpack=settings.langgraph_strict_msgpack,
                auto_setup=False,
            )
            await cp_manager.open()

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
            response_format_mode=cast(
                Literal["auto", "json_schema", "json_object", "prompt"], mode
            ),
        )
        orchestrator = SupportAgentOrchestrator(
            uow_factory=uow_factory,
            llm_provider=llm_provider,
            knowledge_retriever=_build_retriever(settings, db_manager),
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
        outcome = await orchestrator.run_for_message(
            ctx,
            conversation_id=conv.id,
            incoming_message_id=persisted_msg.id,
            normalized_message=norm_msg,
        )
        return {
            "tenant_id": str(tenant.id),
            "conversation_id": str(conv.id),
            "incoming_message_id": str(persisted_msg.id),
            "agent_run_id": str(outcome.agent_run_id),
            "response_draft_id": (
                str(outcome.response_draft_id) if outcome.response_draft_id else None
            ),
            "thread_id": outcome.thread_id,
            "prompt_version": outcome.prompt_version,
            "response": outcome.response.model_dump(mode="json"),
        }
    finally:
        if cp_manager is not None:
            await cp_manager.close()
        await db_manager.dispose()


def _run_async(coro: Any) -> Any:
    if sys.platform == "win32":
        return asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(coro)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support-platform")
    subparsers = parser.add_subparsers(dest="command", required=True)

    boot = subparsers.add_parser(
        "bootstrap-admin",
        help="Provision an initial tenant and tenant_admin account.",
    )
    boot.add_argument("--tenant-name", required=True)
    boot.add_argument("--tenant-slug", required=True)
    boot.add_argument("--email", required=True)
    boot.add_argument("--full-name", default=None)
    boot.add_argument(
        "--password-env",
        default="BOOTSTRAP_ADMIN_PASSWORD",
        help=(
            "Environment variable containing the initial admin password (or prompt interactively)."
        ),
    )

    q_cmd = subparsers.add_parser(
        "query-knowledge",
        help="Run a tenant-scoped hybrid knowledge retrieval test query.",
    )
    q_cmd.add_argument("--tenant-slug", required=True)
    q_cmd.add_argument("--query", required=True)
    q_cmd.add_argument("--top-k", type=int, default=6)

    t_cmd = subparsers.add_parser(
        "triage-email",
        help="Feed an incoming email (or .eml file) to the LangGraph AI support agent.",
    )
    t_cmd.add_argument("--tenant-slug", required=True)
    t_cmd.add_argument("--sender", default=None)
    t_cmd.add_argument("--subject", default=None)
    t_cmd.add_argument("--body", default=None)
    t_cmd.add_argument("--eml-file", default=None)

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "bootstrap-admin":
        password = os.environ.get(args.password_env)
        if not password:
            password = getpass.getpass("Initial tenant_admin password: ")
        tenant, user, membership = _run_async(
            bootstrap_initial_admin(
                database_url=settings.database_url,
                tenant_name=args.tenant_name,
                tenant_slug=args.tenant_slug,
                admin_email=args.email,
                admin_password=password,
                admin_full_name=args.full_name,
            )
        )
        sys.stdout.write(
            f"Provisioned tenant={tenant.slug} ({tenant.id}) "
            f"admin_user={user.id} role={membership.role}\n"
        )
        return 0

    if args.command == "query-knowledge":
        payload = _run_async(
            run_query_knowledge(
                settings=settings,
                tenant_slug=args.tenant_slug,
                query_text=args.query,
                top_k=args.top_k,
            )
        )
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    if args.command == "triage-email":
        payload = _run_async(
            run_triage_email(
                settings=settings,
                tenant_slug=args.tenant_slug,
                sender=args.sender,
                subject=args.subject,
                body=args.body,
                eml_file=args.eml_file,
            )
        )
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
