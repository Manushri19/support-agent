"""Tests verifying strict tenant isolation across repositories and services."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from support_platform.core.domain.contracts import AgentResponse, KnowledgeSourceRef
from support_platform.core.domain.enums import AgentDecisionStatus, ConversationPriority
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.knowledge.service import KnowledgeService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import ResourceNotFoundError, TenantAccessDeniedError
from support_platform.shared.types import ActorType, TenantContext
from tests.helpers import make_inbound_email_message


async def test_cross_tenant_data_isolation_across_all_modules(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Tenant B must never see or mutate Tenant A conversations, messages, knowledge, or drafts."""
    tenancy = TenancyService(uow_factory)
    conversations = ConversationService(uow_factory)
    knowledge = KnowledgeService(uow_factory)
    agent_workflow = AgentWorkflowService(uow_factory)

    tenant_a, _, user_a, _ = await tenancy.create_tenant_with_admin(
        name="Alpha",
        slug="alpha",
        admin_email="alpha@test.local",
        admin_password="AlphaPassword!1",
    )
    tenant_b, _, user_b, _ = await tenancy.create_tenant_with_admin(
        name="Beta",
        slug="beta",
        admin_email="beta@test.local",
        admin_password="BetaPassword!1",
    )

    ctx_a = TenantContext(tenant_id=tenant_a.id, actor_type=ActorType.USER, actor_id=str(user_a.id))
    ctx_b = TenantContext(tenant_id=tenant_b.id, actor_type=ActorType.USER, actor_id=str(user_b.id))

    ch_a, _ = await tenancy.register_email_account(
        ctx_a,
        display_name="Alpha Mail",
        provider="ses",
        email_address="help@alpha.local",
        configuration_reference="vault://alpha/email",
    )

    # Mismatched TenantContext vs message.tenant_id is immediately blocked.
    msg_a = make_inbound_email_message(
        tenant_id=tenant_a.id,
        channel_account_id=ch_a.id,
        external_message_id="<alpha-1@alpha.local>",
        sender_email="customer@alpha.local",
        thread_key="alpha-thread-1",
    )
    with pytest.raises(TenantAccessDeniedError):
        await conversations.ingest_normalized_message(ctx_b, msg_a)

    customer_a, conv_a, persisted_msg_a, _ = await conversations.ingest_normalized_message(
        ctx_a, msg_a
    )
    doc_a = await knowledge.register_document(
        ctx_a,
        filename="secret.txt",
        title="Alpha Secret SOP",
        source_type="upload",
        source_uri=None,
        mime_type="text/plain",
        storage_key=f"tenants/{tenant_a.id}/knowledge/secret.txt",
        content_hash="b" * 64,
    )
    _, chunks_a = await knowledge.store_indexed_chunks(
        ctx_a,
        document_id=doc_a.id,
        chunks=[(0, "Alpha internal rule", 4, None, {})],
    )

    run_a, draft_a = await agent_workflow.record_agent_outcome(
        ctx_a,
        conversation_id=conv_a.id,
        trigger_message_id=persisted_msg_a.id,
        model_provider="openai",
        model_name="gpt-4.1",
        prompt_version="v1",
        response=AgentResponse(
            response_subject="Re: Help",
            response_body="Alpha grounded response",
            referenced_knowledge_sources=[
                KnowledgeSourceRef(
                    citation_index=1,
                    document_id=doc_a.id,
                    chunk_id=chunks_a[0].id,
                    document_title="Alpha Secret SOP",
                    excerpt="Alpha internal rule",
                    relevance_score=0.9,
                )
            ],
            intent="faq",
            category="general",
            priority=ConversationPriority.NORMAL,
            decision_status=AgentDecisionStatus.DRAFT_READY,
            confidence_score=0.9,
        ),
    )
    assert draft_a is not None

    # Tenant B inbox and email accounts are empty.
    assert await conversations.list_inbox(ctx_b) == []
    assert len(await conversations.list_inbox(ctx_a)) == 1
    assert await tenancy.list_email_accounts(ctx_b) == []

    # Repository lookups scoped to Tenant B return None / empty for Tenant A IDs.
    async with uow_factory() as uow:
        assert (
            await uow.customers.get_by_id(tenant_id=tenant_b.id, customer_id=customer_a.id) is None
        )
        assert (
            await uow.conversations.get_by_id(tenant_id=tenant_b.id, conversation_id=conv_a.id)
            is None
        )
        assert (
            await uow.messages.list_by_conversation(
                tenant_id=tenant_b.id, conversation_id=conv_a.id
            )
            == []
        )
        assert await uow.knowledge.get_document(tenant_id=tenant_b.id, document_id=doc_a.id) is None
        assert await uow.knowledge.list_chunks(tenant_id=tenant_b.id, document_id=doc_a.id) == []
        assert await uow.agent_runs.get_by_id(tenant_id=tenant_b.id, agent_run_id=run_a.id) is None
        assert (
            await uow.response_drafts.get_by_id(tenant_id=tenant_b.id, draft_id=draft_a.id) is None
        )
        assert [
            e.event_type for e in await uow.audit_events.list_by_tenant(tenant_id=tenant_b.id)
        ] == ["tenant.provisioned"]

    # Tenant B cannot approve Tenant A's draft.
    with pytest.raises(ResourceNotFoundError):
        await agent_workflow.approve_draft(
            ctx_b,
            draft_id=draft_a.id,
            reviewer_user_id=user_b.id,
        )
