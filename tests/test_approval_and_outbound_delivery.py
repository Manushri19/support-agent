"""Integration tests for draft approval, editing, rejection, SMTP delivery, and audit."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import timedelta
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formatdate
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import select, update

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.models.channels import OutboundDeliveryModel
from support_platform.adapters.persistence.models.events import OutboxEventModel
from support_platform.adapters.secrets.resolver import EnvAndCipherCredentialResolver
from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.config.settings import Settings
from support_platform.core.domain.contracts import AgentResponse, KnowledgeSourceRef
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    AgentRunStatus,
    ChannelType,
    ConversationPriority,
    ConversationStatus,
    DeliveryStatus,
    MembershipRole,
    MessageDirection,
    OutboundDeliveryStatus,
    ResponseDraftStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.entrypoints.api.app import create_app
from support_platform.entrypoints.celery_app import (
    _run_outbound_delivery_async,
    celery_app,
    dispatch_outbound_delivery_task,
    ingest_knowledge_document_task,
    relay_pending_outbox_task,
    triage_inbound_message_task,
)
from support_platform.integrations.email.adapter import EmailChannelAdapter
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.modules.approvals.service import ApprovalService
from support_platform.modules.auth.service import AuthService
from support_platform.modules.channels.sync_service import ChannelSyncService
from support_platform.modules.delivery.service import OutboundDeliveryService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import (
    AuthorizationError,
    DomainValidationError,
    ExternalTransientError,
    IdempotencyConflictError,
)
from support_platform.shared.security import SecretCipher
from support_platform.shared.types import ActorType, TenantContext, utc_now
from tests.fakes.mail_servers import FakeImapMailboxState, FakeImapServer, FakeSmtpServer


def _raw_inbound_email(*, message_id: str, subject: str, body: str) -> bytes:
    msg = EmailMessage()
    msg["From"] = "Alice Customer <alice@customer.test>"
    msg["To"] = "support@acme-approval.test"
    msg["Subject"] = subject
    msg["Message-ID"] = message_id
    msg["Date"] = formatdate(usegmt=True)
    msg.set_content(body)
    return msg.as_bytes()


async def _seed_tenant_with_agent_and_email(
    uow_factory: Callable[[], UnitOfWork],
    *,
    slug: str,
    cipher: SecretCipher,
    imap_port: int,
    smtp_port: int,
) -> tuple[UUID, UUID, UUID, UUID, UUID]:
    """Create tenant, tenant_admin, support_agent, and encrypted email account."""
    tenancy = TenancyService(uow_factory)
    tenant, _settings, admin_user, _m1 = await tenancy.create_tenant_with_admin(
        name=f"Org {slug}",
        slug=slug,
        admin_email=f"admin@{slug}.test",
        admin_password="AdminPassword!123",
    )
    admin_ctx = TenantContext(
        tenant_id=tenant.id,
        actor_type=ActorType.USER,
        actor_id=str(admin_user.id),
    )

    auth = AuthService(uow_factory)
    _inv, raw_token = await auth.create_invitation(
        admin_ctx,
        email=f"agent@{slug}.test",
        role=MembershipRole.SUPPORT_AGENT,
        invited_by_user_id=admin_user.id,
    )
    agent_user, _m2 = await auth.accept_invitation(
        raw_token=raw_token,
        password="AgentPassword!123",
        full_name="Support Agent",
    )

    creds_json = json.dumps(
        {
            "email_address": "support@acme-approval.test",
            "display_name": "Acme Support",
            "imap_host": "127.0.0.1",
            "imap_port": str(imap_port),
            "imap_username": "support@acme-approval.test",
            "imap_password": "imap-password",
            "imap_use_ssl": "false",
            "smtp_host": "127.0.0.1",
            "smtp_port": str(smtp_port),
            "smtp_username": "support@acme-approval.test",
            "smtp_password": "smtp-password",
            "smtp_use_ssl": "false",
            "smtp_use_starttls": "false",
        }
    )
    encrypted_ref = f"kms-enc://{cipher.encrypt(creds_json)}"
    channel_acc, email_acc = await tenancy.register_email_account(
        admin_ctx,
        display_name="Acme Support",
        provider="imap_smtp",
        email_address="support@acme-approval.test",
        configuration_reference=encrypted_ref,
    )
    return tenant.id, admin_user.id, agent_user.id, channel_acc.id, email_acc.id


async def _create_ai_draft(
    uow_factory: Callable[[], UnitOfWork],
    *,
    tenant_id: UUID,
    conversation_id: UUID,
    message_id: UUID,
    subject: str = "Re: Refund eligibility",
    body: str = "Original AI draft: refunds are available within 30 days.",
) -> UUID:
    agent_wf = AgentWorkflowService(uow_factory)
    agent_ctx = TenantContext(
        tenant_id=tenant_id,
        actor_type=ActorType.AGENT,
        actor_id="support-agent-graph",
    )
    doc_id = UUID("11111111-1111-1111-1111-111111111111")
    chunk_id = UUID("22222222-2222-2222-2222-222222222222")
    _run, draft = await agent_wf.record_agent_outcome(
        agent_ctx,
        conversation_id=conversation_id,
        trigger_message_id=message_id,
        model_provider="openai",
        model_name="ggml-org/LFM3-Omni-2B-GGUF:Q8_0",
        prompt_version="support-agent-v1.0.0",
        response=AgentResponse(
            response_subject=subject,
            response_body=body,
            referenced_knowledge_sources=[
                KnowledgeSourceRef(
                    citation_index=1,
                    document_id=doc_id,
                    chunk_id=chunk_id,
                    document_title="Refund Policy",
                    excerpt="Refunds are available within 30 days.",
                    relevance_score=0.95,
                )
            ],
            intent="refund_request",
            category="returns",
            priority=ConversationPriority.NORMAL,
            decision_status=AgentDecisionStatus.DRAFT_READY,
            requires_human_approval=True,
            confidence_score=0.93,
            decision_summary="Grounded draft created.",
        ),
    )
    assert draft is not None
    return draft.id


async def test_approval_edit_approve_send_threading_duplicate_and_audit_history(
    migrated_db_url: str,
    tmp_path: Path,
    db_manager: DatabaseManager,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify edit (preserving original draft), approve, send, outbox, threading, and audit."""
    fernet_key = Fernet.generate_key()
    cipher = SecretCipher(fernet_key)
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=400)
    imap_state.add_message(
        1,
        _raw_inbound_email(
            message_id="<inbound-approval-1@customer.test>",
            subject="Refund eligibility",
            body="Can I get a refund for my order from 10 days ago?",
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        (
            tenant_id,
            _admin_id,
            agent_id,
            _ch_id,
            email_acc_id,
        ) = await _seed_tenant_with_agent_and_email(
            uow_factory,
            slug="approval-org",
            cipher=cipher,
            imap_port=imap_srv.port,
            smtp_port=smtp_srv.port,
        )
        adapter = EmailChannelAdapter()
        sync_service = ChannelSyncService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        await sync_service.sync_email_account(tenant_id=tenant_id, email_account_id=email_acc_id)

        async with uow_factory() as uow:
            convs = await uow.conversations.list_inbox(tenant_id=tenant_id)
            conv = convs[0]
            msgs = await uow.messages.list_by_conversation(
                tenant_id=tenant_id, conversation_id=conv.id
            )
            inbound_msg = msgs[0]

        draft_id = await _create_ai_draft(
            uow_factory,
            tenant_id=tenant_id,
            conversation_id=conv.id,
            message_id=inbound_msg.id,
        )

        # AI agent cannot bypass ApprovalService
        approval_svc = ApprovalService(uow_factory)
        with pytest.raises(AuthorizationError):
            await approval_svc.approve_draft(
                TenantContext(tenant_id=tenant_id, actor_type=ActorType.AGENT, actor_id="ai"),
                draft_id=draft_id,
                reviewer_user_id=agent_id,
            )
        with pytest.raises(AuthorizationError):
            await approval_svc.send_draft(
                TenantContext(tenant_id=tenant_id, actor_type=ActorType.AGENT, actor_id="ai"),
                draft_id=draft_id,
                sender_user_id=agent_id,
            )

        app = create_app(
            Settings(
                database_url=migrated_db_url,
                log_format="console",
                cookie_secure=True,
            )
        )
        delivery_service = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )

        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with (
                AsyncClient(transport=transport, base_url="https://testserver") as agent_client,
                AsyncClient(transport=transport, base_url="https://testserver") as admin_client,
            ):
                # Login as support_agent
                assert (
                    await agent_client.post(
                        "/api/v1/auth/login",
                        json={"email": "agent@approval-org.test", "password": "AgentPassword!123"},
                    )
                ).status_code == 200
                agent_csrf = agent_client.cookies.get("sp_csrf") or ""

                # Login as tenant_admin
                assert (
                    await admin_client.post(
                        "/api/v1/auth/login",
                        json={"email": "admin@approval-org.test", "password": "AdminPassword!123"},
                    )
                ).status_code == 200
                admin_csrf = admin_client.cookies.get("sp_csrf") or ""

                # RBAC: support_agent cannot modify tenant auto_send settings (403); admin can
                assert (
                    await agent_client.patch(
                        "/api/v1/config/settings",
                        json={"auto_send_enabled": True},
                        headers={"X-CSRF-Token": agent_csrf},
                    )
                ).status_code == 403
                settings_get = await admin_client.get("/api/v1/config/settings")
                assert settings_get.status_code == 200
                assert settings_get.json()["auto_send_enabled"] is False

                settings_patch = await admin_client.patch(
                    "/api/v1/config/settings",
                    json={"auto_send_enabled": True, "auto_send_min_confidence": 0.95},
                    headers={"X-CSRF-Token": admin_csrf},
                )
                assert settings_patch.status_code == 200
                assert settings_patch.json()["auto_send_enabled"] is True

                # Even with auto_send_enabled=True, AI drafts remain pending_approval
                extra_draft_id = await _create_ai_draft(
                    uow_factory,
                    tenant_id=tenant_id,
                    conversation_id=conv.id,
                    message_id=inbound_msg.id,
                )
                extra_draft_resp = await agent_client.get(f"/api/v1/drafts/{extra_draft_id}")
                assert extra_draft_resp.status_code == 200
                assert extra_draft_resp.json()["status"] == "pending_approval"

                # Unapproved draft cannot enter send queue (422)
                unapproved_send = await agent_client.post(
                    f"/api/v1/drafts/{draft_id}/send",
                    headers={"X-CSRF-Token": agent_csrf},
                )
                assert unapproved_send.status_code == 422

                # Agent views draft
                view_resp = await agent_client.get(f"/api/v1/drafts/{draft_id}")
                assert view_resp.status_code == 200
                assert view_resp.json()["status"] == "pending_approval"

                # Agent edits subject & body; original AI subject/body remain preserved verbatim
                edited_text = (
                    "Edited by human: your order from 10 days ago qualifies for a full refund."
                )
                edit_resp = await agent_client.patch(
                    f"/api/v1/drafts/{draft_id}",
                    json={
                        "edited_subject": "Re: Your 30-day Refund Request",
                        "edited_body": edited_text,
                    },
                    headers={"X-CSRF-Token": agent_csrf},
                )
                assert edit_resp.status_code == 200
                edited_data = edit_resp.json()
                assert edited_data["subject"] == "Re: Refund eligibility"
                assert (
                    edited_data["body"]
                    == "Original AI draft: refunds are available within 30 days."
                )
                assert edited_data["edited_subject"] == "Re: Your 30-day Refund Request"
                assert edited_data["edited_body"] == edited_text
                assert edited_data["effective_subject"] == "Re: Your 30-day Refund Request"

                # Agent approves draft (identity stored)
                approve_resp = await agent_client.post(
                    f"/api/v1/drafts/{draft_id}/approve",
                    json={},
                    headers={"X-CSRF-Token": agent_csrf},
                )
                assert approve_resp.status_code == 200
                assert approve_resp.json()["status"] == "approved"
                assert approve_resp.json()["reviewed_by_user_id"] == str(agent_id)

                # Agent sends approved draft -> queued + transactional outbox event created
                send_resp = await agent_client.post(
                    f"/api/v1/drafts/{draft_id}/send",
                    headers={"X-CSRF-Token": agent_csrf},
                )
                assert send_resp.status_code == 202
                send_data = send_resp.json()
                assert send_data["draft"]["status"] == "queued"
                delivery_id = send_data["delivery"]["id"]
                assert send_data["delivery"]["status"] == "queued"
                assert send_data["delivery"]["idempotency_key"] == f"draft:{draft_id}"

                # Duplicate send attempt before/after dispatch is blocked (409 Conflict)
                dup_before = await agent_client.post(
                    f"/api/v1/drafts/{draft_id}/send",
                    headers={"X-CSRF-Token": agent_csrf},
                )
                assert dup_before.status_code == 409

                # Conversation detail & deliveries reflect 'queued' before worker dispatch
                conv_queued = (await agent_client.get(f"/api/v1/conversations/{conv.id}")).json()
                assert conv_queued["latest_delivery_status"] == "queued"
                assert len(conv_queued["deliveries"]) == 1
                assert conv_queued["deliveries"][0]["status"] == "queued"

                # Verify transactional outbox event exists before worker runs
                async with db_manager.session() as session:
                    outbox_rows = (
                        await session.scalars(
                            select(OutboxEventModel).where(
                                OutboxEventModel.event_type == "delivery.dispatch_requested"
                            )
                        )
                    ).all()
                    assert len(outbox_rows) == 1

                # Worker processes outbox -> sends via EmailChannelAdapter -> updates draft/msg
                dispatched = await delivery_service.process_pending_delivery_outbox()
                assert len(dispatched) == 1
                assert dispatched[0].status == OutboundDeliveryStatus.SENT
                assert dispatched[0].provider_message_id is not None
                assert dispatched[0].provider_response_metadata["accepted"] is True
                assert dispatched[0].provider_response_metadata["provider_status_code"] == "250"
                assert len(smtp_srv.received) == 1

                # Verify preserved email threading + edited subject/body in sent MIME message
                parsed = BytesParser(policy=policy.default).parsebytes(
                    smtp_srv.received[0].raw_bytes
                )
                assert parsed["In-Reply-To"] == "<inbound-approval-1@customer.test>"
                assert "<inbound-approval-1@customer.test>" in parsed["References"]
                assert parsed["Subject"] == "Re: Your 30-day Refund Request"
                assert "Edited by human" in parsed.get_body(preferencelist=("plain",)).get_content()

                # Re-running dispatch_delivery or POST /send never sends again
                replay = await delivery_service.dispatch_delivery(
                    TenantContext(tenant_id=tenant_id, actor_type=ActorType.SYSTEM, actor_id="w"),
                    delivery_id=UUID(delivery_id),
                )
                assert replay.status == OutboundDeliveryStatus.SENT
                assert len(smtp_srv.received) == 1

                dup_after = await agent_client.post(
                    f"/api/v1/drafts/{draft_id}/send",
                    headers={"X-CSRF-Token": agent_csrf},
                )
                assert dup_after.status_code == 409

                # Draft status is now 'sent' and conversation APIs expose delivery_status='sent'
                final_draft = (await agent_client.get(f"/api/v1/drafts/{draft_id}")).json()
                assert final_draft["status"] == "sent"

                conv_detail = (await agent_client.get(f"/api/v1/conversations/{conv.id}")).json()
                assert conv_detail["latest_delivery_status"] == "sent"
                assert conv_detail["latest_delivery_error"] is None
                assert len(conv_detail["deliveries"]) == 1
                assert conv_detail["deliveries"][0]["status"] == "sent"
                outbound_api = [m for m in conv_detail["messages"] if m["direction"] == "outbound"]
                assert len(outbound_api) == 1
                assert outbound_api[0]["delivery_status"] == "sent"

                conv_msgs = (
                    await agent_client.get(f"/api/v1/conversations/{conv.id}/messages")
                ).json()
                assert [
                    m["delivery_status"] for m in conv_msgs if m["direction"] == "outbound"
                ] == ["sent"]
                conv_deliveries = (
                    await agent_client.get(f"/api/v1/conversations/{conv.id}/deliveries")
                ).json()
                assert len(conv_deliveries) == 1
                assert conv_deliveries[0]["status"] == "sent"

                async with uow_factory() as uow:
                    msgs_after = await uow.messages.list_by_conversation(
                        tenant_id=tenant_id, conversation_id=conv.id
                    )
                    outbound = [m for m in msgs_after if m.direction == MessageDirection.OUTBOUND]
                    assert len(outbound) == 1
                    assert outbound[0].delivery_status == DeliveryStatus.SENT

                # Audit history records every lifecycle transition
                audit_resp = await agent_client.get(
                    "/api/v1/audit-events",
                    params={"resource_type": "response_draft", "resource_id": str(draft_id)},
                )
                assert audit_resp.status_code == 200
                event_types = [e["event_type"] for e in audit_resp.json()]
                for expected in (
                    "response_draft.generated",
                    "response_draft.pending_approval",
                    "response_draft.edited",
                    "response_draft.approved",
                    "response_draft.queued",
                    "response_draft.sent",
                ):
                    assert expected in event_types


async def test_draft_rejection_prevents_sending_and_logs_audit(
    migrated_db_url: str,
    tmp_path: Path,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Rejecting a draft records reason/reviewer, opens conversation, blocks sending, and audits."""
    fernet_key = Fernet.generate_key()
    cipher = SecretCipher(fernet_key)
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=500)
    imap_state.add_message(
        1,
        _raw_inbound_email(
            message_id="<inbound-reject-1@customer.test>",
            subject="Account issue",
            body="Please reset my account.",
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        (
            tenant_id,
            _admin_id,
            agent_id,
            _ch_id,
            email_acc_id,
        ) = await _seed_tenant_with_agent_and_email(
            uow_factory,
            slug="reject-org",
            cipher=cipher,
            imap_port=imap_srv.port,
            smtp_port=smtp_srv.port,
        )
        sync_service = ChannelSyncService(
            uow_factory,
            adapters={ChannelType.EMAIL: EmailChannelAdapter()},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        await sync_service.sync_email_account(tenant_id=tenant_id, email_account_id=email_acc_id)

        async with uow_factory() as uow:
            conv = (await uow.conversations.list_inbox(tenant_id=tenant_id))[0]
            msg = (
                await uow.messages.list_by_conversation(
                    tenant_id=tenant_id, conversation_id=conv.id
                )
            )[0]

        draft_id = await _create_ai_draft(
            uow_factory,
            tenant_id=tenant_id,
            conversation_id=conv.id,
            message_id=msg.id,
        )

        app = create_app(
            Settings(database_url=migrated_db_url, log_format="console", cookie_secure=True)
        )
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="https://testserver") as client:
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "agent@reject-org.test", "password": "AgentPassword!123"},
                )
                csrf = client.cookies.get("sp_csrf") or ""

                reject_resp = await client.post(
                    f"/api/v1/drafts/{draft_id}/reject",
                    json={"rejection_reason": "Policy answer needs manual verification."},
                    headers={"X-CSRF-Token": csrf},
                )
                assert reject_resp.status_code == 200
                rej_data = reject_resp.json()
                assert rej_data["status"] == "rejected"
                assert rej_data["reviewed_by_user_id"] == str(agent_id)
                assert rej_data["rejection_reason"] == "Policy answer needs manual verification."

                # Rejected draft cannot be approved or sent
                assert (
                    await client.post(
                        f"/api/v1/drafts/{draft_id}/send",
                        headers={"X-CSRF-Token": csrf},
                    )
                ).status_code == 422

                async with uow_factory() as uow:
                    conv_after = await uow.conversations.get_by_id(
                        tenant_id=tenant_id, conversation_id=conv.id
                    )
                    assert conv_after is not None
                    assert conv_after.status == ConversationStatus.OPEN

                audit = await client.get(
                    "/api/v1/audit-events",
                    params={"resource_type": "response_draft", "resource_id": str(draft_id)},
                )
                assert "response_draft.rejected" in [e["event_type"] for e in audit.json()]
        assert len(smtp_srv.received) == 0


async def test_smtp_failure_dashboard_visibility_and_worker_retry(
    migrated_db_url: str,
    tmp_path: Path,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """SMTP failure sets delivery & draft to failed, surfaces in dashboard, and retries."""
    fernet_key = Fernet.generate_key()
    cipher = SecretCipher(fernet_key)
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=600)
    imap_state.add_message(
        1,
        _raw_inbound_email(
            message_id="<inbound-retry-1@customer.test>",
            subject="Retry test",
            body="Please confirm shipping.",
        ),
    )

    async with (
        FakeImapServer(imap_state) as imap_srv,
        FakeSmtpServer(error_code=451, error_message="Temporary mailbox busy") as smtp_srv,
    ):
        (
            tenant_id,
            _admin_id,
            agent_id,
            _ch_id,
            email_acc_id,
        ) = await _seed_tenant_with_agent_and_email(
            uow_factory,
            slug="retry-org",
            cipher=cipher,
            imap_port=imap_srv.port,
            smtp_port=smtp_srv.port,
        )
        adapter = EmailChannelAdapter(smtp_timeout_seconds=2)
        sync_service = ChannelSyncService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        await sync_service.sync_email_account(tenant_id=tenant_id, email_account_id=email_acc_id)

        async with uow_factory() as uow:
            conv = (await uow.conversations.list_inbox(tenant_id=tenant_id))[0]
            msg = (
                await uow.messages.list_by_conversation(
                    tenant_id=tenant_id, conversation_id=conv.id
                )
            )[0]

        draft_id = await _create_ai_draft(
            uow_factory,
            tenant_id=tenant_id,
            conversation_id=conv.id,
            message_id=msg.id,
            subject="Re: Retry test",
            body="Shipping takes 3-5 business days.",
        )

        # Approve and queue draft via ApprovalService
        approval_svc = ApprovalService(uow_factory)
        user_ctx = TenantContext(
            tenant_id=tenant_id, actor_type=ActorType.USER, actor_id=str(agent_id)
        )
        await approval_svc.approve_draft(user_ctx, draft_id=draft_id, reviewer_user_id=agent_id)
        _queued_draft, delivery = await approval_svc.send_draft(
            user_ctx, draft_id=draft_id, sender_user_id=agent_id
        )

        delivery_service = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )

        # Attempt 1 fails on SMTP 451 -> delivery & draft move to 'failed' with metadata
        first_pass = await delivery_service.process_pending_delivery_outbox()
        assert len(first_pass) == 1
        assert first_pass[0].status == OutboundDeliveryStatus.FAILED
        assert first_pass[0].attempt_count == 1
        assert first_pass[0].next_retry_at is not None
        assert first_pass[0].provider_response_metadata["accepted"] is False
        assert first_pass[0].provider_response_metadata["retryable"] is True

        # Dashboard API exposes failed deliveries and failed drafts
        app = create_app(
            Settings(database_url=migrated_db_url, log_format="console", cookie_secure=True)
        )
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="https://testserver") as client:
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "agent@retry-org.test", "password": "AgentPassword!123"},
                )
                failed_deliveries = (
                    await client.get("/api/v1/deliveries", params={"delivery_status": "failed"})
                ).json()
                assert len(failed_deliveries) == 1
                assert failed_deliveries[0]["id"] == str(delivery.id)
                assert failed_deliveries[0]["last_error"] is not None

                failed_drafts = (
                    await client.get("/api/v1/drafts", params={"draft_status": "failed"})
                ).json()
                assert len(failed_drafts) == 1
                assert failed_drafts[0]["id"] == str(draft_id)

                conv_failed = (await client.get(f"/api/v1/conversations/{conv.id}")).json()
                assert conv_failed["latest_delivery_status"] == "failed"
                assert conv_failed["latest_delivery_error"] is not None

        # Recover SMTP server and advance next_retry_at so worker retry picks it up
        smtp_srv.error_code = None
        smtp_srv.error_message = None
        async with uow_factory() as uow:
            await uow.outbound_deliveries.mark_failed(
                tenant_id=tenant_id,
                delivery_id=delivery.id,
                error_message=first_pass[0].last_error or "retry",
                next_retry_at=first_pass[0].created_at,
            )

        retried = await delivery_service.dispatch_pending_deliveries()
        assert len(retried) == 1
        assert retried[0].status == OutboundDeliveryStatus.SENT
        assert retried[0].attempt_count == 2
        assert len(smtp_srv.received) == 1

        async with uow_factory() as uow:
            draft_final = await uow.response_drafts.get_by_id(
                tenant_id=tenant_id, draft_id=draft_id
            )
            assert draft_final is not None
            assert draft_final.status == ResponseDraftStatus.SENT

        # Ensure DomainValidationError import is also exercised for unapproved queue attempt
        with pytest.raises(DomainValidationError):
            await delivery_service.queue_delivery(
                user_ctx,
                conversation_id=conv.id,
                idempotency_key="unapproved-check",
                response_draft_id=await _create_ai_draft(
                    uow_factory,
                    tenant_id=tenant_id,
                    conversation_id=conv.id,
                    message_id=msg.id,
                ),
            )


async def test_at_least_once_concurrent_delivery_stale_lease_and_db_guards(
    migrated_db_url: str,
    tmp_path: Path,
    db_manager: DatabaseManager,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify atomic DB claiming, outbox claiming, stale-lease recovery, and DB unique guards."""
    fernet_key = Fernet.generate_key()
    cipher = SecretCipher(fernet_key)
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=600)
    imap_state.add_message(
        1,
        _raw_inbound_email(
            message_id="<inbound-concurrency-1@customer.test>",
            subject="Concurrency check",
            body="Please check my delivery.",
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        (
            tenant_id,
            _admin_id,
            agent_id,
            ch_id,
            email_acc_id,
        ) = await _seed_tenant_with_agent_and_email(
            uow_factory,
            slug="concurrency-org",
            cipher=cipher,
            imap_port=imap_srv.port,
            smtp_port=smtp_srv.port,
        )
        sync_service = ChannelSyncService(
            uow_factory,
            adapters={ChannelType.EMAIL: EmailChannelAdapter()},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        await sync_service.sync_email_account(tenant_id=tenant_id, email_account_id=email_acc_id)

        async with uow_factory() as uow:
            conv = (await uow.conversations.list_inbox(tenant_id=tenant_id))[0]
            msg = (
                await uow.messages.list_by_conversation(
                    tenant_id=tenant_id, conversation_id=conv.id
                )
            )[0]

        draft_id = await _create_ai_draft(
            uow_factory,
            tenant_id=tenant_id,
            conversation_id=conv.id,
            message_id=msg.id,
        )

        # DB unique constraint guards: duplicate AgentRun idempotency_key & duplicate ResponseDraft
        async with uow_factory() as uow:
            runs = await uow.agent_runs.list_by_conversation(
                tenant_id=tenant_id, conversation_id=conv.id
            )
        with pytest.raises(IdempotencyConflictError):
            async with uow_factory() as uow:
                await uow.response_drafts.create(
                    tenant_id=tenant_id,
                    agent_run_id=runs[0].id,
                    conversation_id=conv.id,
                    subject="Dup draft",
                    body="Should violate uq_response_drafts_tenant_agent_run",
                )

        async with uow_factory() as uow:
            await uow.agent_runs.create(
                tenant_id=tenant_id,
                conversation_id=conv.id,
                trigger_message_id=msg.id,
                status=AgentRunStatus.RUNNING,
                model_provider="fake",
                model_name="fake",
                prompt_version="v1",
                started_at=utc_now(),
                idempotency_key=f"triage:{msg.id}",
            )
        with pytest.raises(IdempotencyConflictError):
            async with uow_factory() as uow:
                await uow.agent_runs.create(
                    tenant_id=tenant_id,
                    conversation_id=conv.id,
                    trigger_message_id=msg.id,
                    status=AgentRunStatus.RUNNING,
                    model_provider="fake",
                    model_name="fake",
                    prompt_version="v1",
                    started_at=utc_now(),
                    idempotency_key=f"triage:{msg.id}",
                )

        approvals = ApprovalService(uow_factory)
        agent_ctx = TenantContext(
            tenant_id=tenant_id, actor_type=ActorType.USER, actor_id=str(agent_id)
        )
        await approvals.approve_draft(agent_ctx, draft_id=draft_id, reviewer_user_id=agent_id)
        _queued_draft, delivery = await approvals.send_draft(
            agent_ctx, draft_id=draft_id, sender_user_id=agent_id
        )

        # DB unique partial index prevents duplicate OutboundDelivery for same response_draft_id
        with pytest.raises(IdempotencyConflictError):
            async with uow_factory() as uow:
                await uow.outbound_deliveries.create(
                    tenant_id=tenant_id,
                    conversation_id=conv.id,
                    message_id=None,
                    response_draft_id=draft_id,
                    channel=ChannelType.EMAIL,
                    channel_account_id=ch_id,
                    idempotency_key="different-key-same-draft",
                    subject="Dup",
                    body_text="Dup",
                )

        # Atomic outbox claim: concurrent workers cannot double-claim the same pending event
        async with uow_factory() as uow1:
            claimed_1 = await uow1.outbox.claim_pending_by_type(
                event_type="delivery.dispatch_requested",
                available_before=utc_now(),
            )
        async with uow_factory() as uow2:
            claimed_2 = await uow2.outbox.claim_pending_by_type(
                event_type="delivery.dispatch_requested",
                available_before=utc_now(),
            )
        assert len(claimed_1) == 1
        assert len(claimed_2) == 0

        # Concurrent dispatch_delivery calls send exactly once via atomic claim_for_sending
        delivery_service = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: EmailChannelAdapter()},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        sys_ctx = TenantContext(
            tenant_id=tenant_id, actor_type=ActorType.SYSTEM, actor_id="concurrent-worker"
        )
        r1, r2, r3 = await asyncio.gather(
            delivery_service.dispatch_delivery(sys_ctx, delivery_id=delivery.id),
            delivery_service.dispatch_delivery(sys_ctx, delivery_id=delivery.id),
            delivery_service.dispatch_delivery(sys_ctx, delivery_id=delivery.id),
        )
        assert len(smtp_srv.received) == 1
        assert any(r.status == OutboundDeliveryStatus.SENT for r in (r1, r2, r3))

        # Stale SENDING lease recovery: simulate crashed worker stuck in SENDING > lease timeout
        async with uow_factory() as uow:
            stale_delivery = await uow.outbound_deliveries.create(
                tenant_id=tenant_id,
                conversation_id=conv.id,
                message_id=None,
                response_draft_id=None,
                channel=ChannelType.EMAIL,
                channel_account_id=ch_id,
                idempotency_key=f"stale-lease-{uuid4()}",
                subject="Lease recovery",
                body_text="Recovered after worker crash.",
                status=OutboundDeliveryStatus.SENDING,
            )
        async with db_manager.session() as session:
            await session.execute(
                update(OutboundDeliveryModel)
                .where(OutboundDeliveryModel.id == stale_delivery.id)
                .values(updated_at=utc_now() - timedelta(minutes=10))
            )
            await session.commit()

        recovered = await delivery_service.dispatch_pending_deliveries()
        assert len(recovered) == 1
        assert recovered[0].id == stale_delivery.id
        assert recovered[0].status == OutboundDeliveryStatus.SENT
        assert len(smtp_srv.received) == 2


async def test_celery_late_ack_config_and_idempotent_delivery_task(
    migrated_db_url: str,
    tmp_path: Path,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify Celery late-ack / retry configuration and idempotent task execution."""
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True
    assert celery_app.conf.worker_prefetch_multiplier == 1

    for task_obj in (
        ingest_knowledge_document_task,
        dispatch_outbound_delivery_task,
        triage_inbound_message_task,
        relay_pending_outbox_task,
    ):
        assert task_obj.acks_late is True
        assert task_obj.reject_on_worker_lost is True
        assert ExternalTransientError in task_obj.autoretry_for

    fernet_key = Fernet.generate_key()
    cipher = SecretCipher(fernet_key)
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)
    imap_state = FakeImapMailboxState(uid_validity=700)
    imap_state.add_message(
        1,
        _raw_inbound_email(
            message_id="<inbound-celery-1@customer.test>",
            subject="Celery idempotency",
            body="Check late ack replay.",
        ),
    )

    async with (
        FakeImapServer(imap_state) as imap_srv,
        FakeSmtpServer(error_code=451, error_message="Temporary mailbox busy") as smtp_srv,
    ):
        (
            tenant_id,
            _admin_id,
            agent_id,
            _ch_id,
            email_acc_id,
        ) = await _seed_tenant_with_agent_and_email(
            uow_factory,
            slug="celery-org",
            cipher=cipher,
            imap_port=imap_srv.port,
            smtp_port=smtp_srv.port,
        )
        sync_service = ChannelSyncService(
            uow_factory,
            adapters={ChannelType.EMAIL: EmailChannelAdapter()},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        await sync_service.sync_email_account(tenant_id=tenant_id, email_account_id=email_acc_id)
        async with uow_factory() as uow:
            conv = (await uow.conversations.list_inbox(tenant_id=tenant_id))[0]
            msg = (
                await uow.messages.list_by_conversation(
                    tenant_id=tenant_id, conversation_id=conv.id
                )
            )[0]

        draft_id = await _create_ai_draft(
            uow_factory,
            tenant_id=tenant_id,
            conversation_id=conv.id,
            message_id=msg.id,
        )
        approvals = ApprovalService(uow_factory)
        agent_ctx = TenantContext(
            tenant_id=tenant_id, actor_type=ActorType.USER, actor_id=str(agent_id)
        )
        await approvals.approve_draft(agent_ctx, draft_id=draft_id, reviewer_user_id=agent_id)
        _d, delivery = await approvals.send_draft(
            agent_ctx, draft_id=draft_id, sender_user_id=agent_id
        )

        test_settings = Settings(
            database_url=migrated_db_url,
            log_format="console",
            credentials_encryption_key=SecretStr(fernet_key.decode("ascii")),
            storage_local_root=str(tmp_path / "storage"),
        )
        # Transient SMTP failure triggers ExternalTransientError for Celery autoretry + late ack
        with pytest.raises(ExternalTransientError):
            await _run_outbound_delivery_async(
                settings=test_settings,
                tenant_id=tenant_id,
                delivery_id=delivery.id,
            )

        # Recover SMTP and run twice (simulating late-ack redelivery) -> exactly 1 email sent
        smtp_srv.error_code = None
        smtp_srv.error_message = None
        first_run = await _run_outbound_delivery_async(
            settings=test_settings,
            tenant_id=tenant_id,
            delivery_id=delivery.id,
        )
        replay_run = await _run_outbound_delivery_async(
            settings=test_settings,
            tenant_id=tenant_id,
            delivery_id=delivery.id,
        )
        assert first_run["status"] == "sent"
        assert replay_run["status"] == "sent"
        assert len(smtp_srv.received) == 1
