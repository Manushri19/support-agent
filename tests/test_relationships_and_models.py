"""Tests for SQLAlchemy ORM relationships, cascading rules, and credential protection."""

from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.models import (
    AgentRunModel,
    ChannelAccountModel,
    ConversationModel,
    CustomerModel,
    KnowledgeDocumentModel,
    MessageModel,
    TenantModel,
)
from support_platform.core.domain.contracts import AgentResponse, KnowledgeSourceRef
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    ChannelType,
    ConversationPriority,
    ResponseDraftStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.knowledge.service import KnowledgeService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import DomainValidationError
from support_platform.shared.security import (
    SecretCipher,
    validate_configuration_reference,
    verify_password,
)
from support_platform.shared.types import ActorType, TenantContext
from tests.helpers import make_inbound_email_message


async def test_orm_relationships_across_core_entities(
    db_manager: DatabaseManager,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify relationships across Tenant, Membership, EmailAccount, Conversation, and Agent."""
    tenancy = TenancyService(uow_factory)
    conversations = ConversationService(uow_factory)
    knowledge = KnowledgeService(uow_factory)
    agent_workflow = AgentWorkflowService(uow_factory)

    tenant, settings, user, membership = await tenancy.create_tenant_with_admin(
        name="Acme Support",
        slug="acme-support",
        admin_email="admin@acme.test",
        admin_password="StrongPassword!123",
        admin_full_name="Acme Admin",
    )
    assert settings.auto_send_enabled is False
    assert user.password_hash != "StrongPassword!123"
    assert verify_password("StrongPassword!123", user.password_hash)

    ctx = TenantContext(tenant_id=tenant.id, actor_type=ActorType.USER, actor_id=str(user.id))
    channel_acc, email_acc = await tenancy.register_email_account(
        ctx,
        display_name="Acme Helpdesk",
        provider="ses",
        email_address="support@acme.test",
        configuration_reference="aws-sm://prod/acme/email-config",
    )
    assert email_acc.channel_account_id == channel_acc.id

    inbound_msg = make_inbound_email_message(
        tenant_id=tenant.id,
        channel_account_id=channel_acc.id,
        external_message_id="<msg-100@mail.acme.test>",
        sender_email="alice@customer.test",
        thread_key="thread-refund-100",
        with_attachment=True,
    )
    _customer, conversation, msg, attachments = await conversations.ingest_normalized_message(
        ctx, inbound_msg
    )
    assert len(attachments) == 1

    doc = await knowledge.register_document(
        ctx,
        filename="refund-policy.md",
        title="Refund Policy",
        source_type="upload",
        source_uri="https://docs.acme.test/refunds",
        mime_type="text/markdown",
        storage_key=f"tenants/{tenant.id}/knowledge/refund-policy.md",
        content_hash="a" * 64,
    )
    _, chunks = await knowledge.store_indexed_chunks(
        ctx,
        document_id=doc.id,
        chunks=[(0, "Refunds are issued within 30 days.", 8, [0.01] * 384, {"section": "1"})],
    )

    agent_response = AgentResponse(
        response_subject="Re: Refund request",
        response_body="Per our refund policy, refunds are issued within 30 days.",
        referenced_knowledge_sources=[
            KnowledgeSourceRef(
                citation_index=1,
                document_id=doc.id,
                chunk_id=chunks[0].id,
                document_title="Refund Policy",
                source_uri="https://docs.acme.test/refunds",
                excerpt="Refunds are issued within 30 days.",
                relevance_score=0.92,
            )
        ],
        intent="refund_request",
        category="billing",
        priority=ConversationPriority.NORMAL,
        decision_status=AgentDecisionStatus.DRAFT_READY,
        requires_human_approval=True,
        confidence_score=0.94,
    )
    run, draft = await agent_workflow.record_agent_outcome(
        ctx,
        conversation_id=conversation.id,
        trigger_message_id=msg.id,
        model_provider="openai",
        model_name="gpt-4.1",
        prompt_version="v1",
        response=agent_response,
    )
    assert draft is not None
    assert draft.status == ResponseDraftStatus.PENDING_APPROVAL
    assert draft.requires_human_approval is True

    # Verify SQLAlchemy relationships eagerly load cleanly.
    async with db_manager.session() as session:
        t_row = await session.scalar(
            select(TenantModel)
            .where(TenantModel.id == tenant.id)
            .options(
                selectinload(TenantModel.settings),
                selectinload(TenantModel.memberships),
                selectinload(TenantModel.channel_accounts).selectinload(
                    ChannelAccountModel.email_account
                ),
                selectinload(TenantModel.customers).selectinload(CustomerModel.identities),
            )
        )
        assert t_row is not None
        assert t_row.settings is not None
        assert len(t_row.memberships) == 1
        assert t_row.memberships[0].id == membership.id
        assert t_row.channel_accounts[0].email_account is not None
        assert len(t_row.customers) == 1
        assert t_row.customers[0].identities[0].channel == ChannelType.EMAIL

        c_row = await session.scalar(
            select(ConversationModel)
            .where(ConversationModel.id == conversation.id)
            .options(
                selectinload(ConversationModel.messages).selectinload(MessageModel.attachments),
                selectinload(ConversationModel.agent_runs).selectinload(AgentRunModel.drafts),
                selectinload(ConversationModel.response_drafts),
            )
        )
        assert c_row is not None
        assert c_row.messages[0].attachments[0].id == attachments[0].id
        assert c_row.agent_runs[0].id == run.id
        assert c_row.agent_runs[0].drafts[0].id == draft.id
        assert c_row.response_drafts[0].id == draft.id

        k_row = await session.scalar(
            select(KnowledgeDocumentModel)
            .where(KnowledgeDocumentModel.id == doc.id)
            .options(selectinload(KnowledgeDocumentModel.chunks))
        )
        assert k_row is not None
        assert len(k_row.chunks) == 1
        assert k_row.chunks[0].token_count == 8

    # Verify inbox filters (status, priority, assigned_user_id) and thread continuation.
    reply_msg = make_inbound_email_message(
        tenant_id=tenant.id,
        channel_account_id=channel_acc.id,
        external_message_id="<msg-101@mail.acme.test>",
        sender_email="alice@customer.test",
        thread_key="thread-refund-100",
    )
    _, resumed_conv, _, _ = await conversations.ingest_normalized_message(ctx, reply_msg)
    assert resumed_conv.id == conversation.id

    pending_ai = await conversations.list_inbox(
        ctx,
        status=resumed_conv.status,
        priority=ConversationPriority.NORMAL,
    )
    assert [c.id for c in pending_ai] == [conversation.id]
    assert await conversations.list_inbox(ctx, assigned_user_id=user.id) == []


def test_credential_and_password_protection_helpers() -> None:
    """Verify plaintext secrets are rejected for configuration_reference and cipher works."""
    with pytest.raises(DomainValidationError):
        validate_configuration_reference("sk-live-plaintext-secret")

    assert validate_configuration_reference("vault://secret/data/tenant1/email") == (
        "vault://secret/data/tenant1/email"
    )

    cipher = SecretCipher(Fernet.generate_key())
    encrypted = cipher.encrypt("smtp-app-password-xyz")
    assert "smtp-app-password-xyz" not in encrypted
    assert cipher.decrypt(encrypted) == "smtp-app-password-xyz"
    assert uuid4() != uuid4()
