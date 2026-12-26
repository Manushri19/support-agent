"""Integration tests for IMAP/SMTP email channel sync, MIME, threading, loops, and delivery."""

from __future__ import annotations

import json
from collections.abc import Callable
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formatdate
from pathlib import Path
from uuid import UUID, uuid4

from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.adapters.persistence.models.events import OutboxEventModel
from support_platform.adapters.secrets.resolver import EnvAndCipherCredentialResolver
from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.config.settings import Settings
from support_platform.core.domain.contracts import AttachmentRef
from support_platform.core.domain.enums import (
    ChannelType,
    ConversationStatus,
    MessageDirection,
    MessageType,
    OutboundDeliveryStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.entrypoints.api.app import create_app
from support_platform.integrations.email.adapter import EmailChannelAdapter
from support_platform.modules.channels.sync_service import ChannelSyncService
from support_platform.modules.delivery.service import OutboundDeliveryService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.security import SecretCipher
from support_platform.shared.types import ActorType, TenantContext
from tests.fakes.mail_servers import FakeImapMailboxState, FakeImapServer, FakeSmtpServer


def _build_raw_email(
    *,
    from_addr: str,
    to_addr: str,
    subject: str,
    body_text: str,
    message_id: str,
    cc_addr: str | None = None,
    in_reply_to: str | None = None,
    references: str | None = None,
    html_body: str | None = None,
    attachment: tuple[str, bytes, str] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addr
    if cc_addr:
        msg["Cc"] = cc_addr
    msg["Subject"] = subject
    msg["Message-ID"] = message_id
    msg["Date"] = formatdate(usegmt=True)
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    if references:
        msg["References"] = references
    for k, v in (extra_headers or {}).items():
        msg[k] = v

    msg.set_content(body_text)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    if attachment:
        filename, data, mime_type = attachment
        maintype, _, subtype = mime_type.partition("/")
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
    return msg.as_bytes()


def _build_dsn_report(*, from_addr: str, to_addr: str, message_id: str) -> bytes:
    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = "Undelivered Mail Returned to Sender"
    msg["Message-ID"] = message_id
    msg["Date"] = formatdate(usegmt=True)
    msg.set_content("Delivery has failed to these recipients.")
    msg.add_alternative("Action: failed\nStatus: 5.1.1\n", subtype="delivery-status")
    msg.replace_header("Content-Type", 'multipart/report; report-type="delivery-status"')
    return msg.as_bytes()


async def _setup_email_account(
    uow_factory: Callable[[], UnitOfWork],
    *,
    cipher: SecretCipher,
    imap_port: int,
    smtp_port: int,
) -> tuple[UUID, UUID, UUID]:
    tenancy = TenancyService(uow_factory)
    tenant, _, user, _ = await tenancy.create_tenant_with_admin(
        name="Email Org",
        slug="email-org",
        admin_email="admin@emailorg.test",
        admin_password="AdminPassword!123",
    )
    ctx = TenantContext(tenant_id=tenant.id, actor_type=ActorType.USER, actor_id=str(user.id))
    creds_json = json.dumps(
        {
            "email_address": "support@emailorg.test",
            "display_name": "Support Desk",
            "imap_host": "127.0.0.1",
            "imap_port": str(imap_port),
            "imap_username": "support@emailorg.test",
            "imap_password": "imap-password",
            "imap_use_ssl": "false",
            "smtp_host": "127.0.0.1",
            "smtp_port": str(smtp_port),
            "smtp_username": "support@emailorg.test",
            "smtp_password": "smtp-password",
            "smtp_use_ssl": "false",
            "smtp_use_starttls": "false",
        }
    )
    encrypted_ref = f"kms-enc://{cipher.encrypt(creds_json)}"
    channel_acc, email_acc = await tenancy.register_email_account(
        ctx,
        display_name="Support Email",
        provider="imap_smtp",
        email_address="support@emailorg.test",
        configuration_reference=encrypted_ref,
    )
    return tenant.id, channel_acc.id, email_acc.id


async def test_imap_incremental_uid_uidvalidity_mime_attachments_and_threading(
    tmp_path: Path,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify IMAP UID/UIDVALIDITY sync, reconnects, MIME attachments, dedupe, and threading."""
    cipher = SecretCipher(Fernet.generate_key())
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=100, drop_first_select=True)
    imap_state.add_message(
        1,
        _build_raw_email(
            from_addr="Alice Customer <alice@customer.test>",
            to_addr="support@emailorg.test",
            cc_addr="billing@emailorg.test",
            subject="Order #42 damaged",
            body_text="Hello, my order arrived damaged.",
            html_body="<p>Hello, my <b>order</b> arrived damaged.</p>",
            message_id="<cust-1@customer.test>",
            attachment=("invoice.pdf", b"%PDF-1.4-fake-invoice", "application/pdf"),
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        tenant_id, _channel_acc_id, email_acc_id = await _setup_email_account(
            uow_factory,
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

        # Poll 1: recovers from dropped first connection, ingests UID 1 + attachment.
        res1 = await sync_service.sync_email_account(
            tenant_id=tenant_id, email_account_id=email_acc_id
        )
        assert res1.ingested_count == 1
        assert res1.last_uid == 1

        # Poll 2: no new UIDs -> 0 ingested.
        res2 = await sync_service.sync_email_account(
            tenant_id=tenant_id, email_account_id=email_acc_id
        )
        assert res2.ingested_count == 0
        assert res2.last_uid == 1

        # Customer sends a threaded reply at UID 2 referencing <cust-1@customer.test>.
        imap_state.add_message(
            2,
            _build_raw_email(
                from_addr="Alice Customer <alice@customer.test>",
                to_addr="support@emailorg.test",
                subject="Re: Order #42 damaged",
                body_text="Here is an update on my order.",
                message_id="<cust-2@customer.test>",
                in_reply_to="<cust-1@customer.test>",
                references="<cust-1@customer.test>",
            ),
        )
        res3 = await sync_service.sync_email_account(
            tenant_id=tenant_id, email_account_id=email_acc_id
        )
        assert res3.ingested_count == 1
        assert res3.last_uid == 2

        # Simulate UIDVALIDITY change (mailbox reindexed) containing both old and new message.
        imap_state.uid_validity = 200
        bob_msg = EmailMessage()
        bob_msg["From"] = "Bob New <bob@customer.test>"
        bob_msg["To"] = "support@emailorg.test"
        bob_msg["Subject"] = "New separate question"
        bob_msg["Message-ID"] = "<bob-1@customer.test>"
        bob_msg["Date"] = formatdate(usegmt=True)
        bob_msg.set_content(
            "<html><body><script>evil()</script><p>Can I update shipping?</p></body></html>",
            subtype="html",
        )
        imap_state.messages = {
            1: imap_state.messages[1],
            2: bob_msg.as_bytes(),
        }

        res4 = await sync_service.sync_email_account(
            tenant_id=tenant_id, email_account_id=email_acc_id
        )
        assert res4.ingested_count == 1
        assert res4.duplicate_count == 1
        assert res4.last_uid == 2

    async with uow_factory() as uow:
        convs = await uow.conversations.list_inbox(tenant_id=tenant_id)
        assert len(convs) == 2
        alice_conv = next(c for c in convs if c.subject == "Order #42 damaged")
        alice_msgs = await uow.messages.list_by_conversation(
            tenant_id=tenant_id, conversation_id=alice_conv.id
        )
        assert len(alice_msgs) == 2
        attachments = await uow.messages.list_attachments(
            tenant_id=tenant_id, message_id=alice_msgs[0].id
        )
        assert len(attachments) == 1
        stored_bytes = await storage.get_bytes(tenant_id=tenant_id, key=attachments[0].storage_key)
        assert stored_bytes == b"%PDF-1.4-fake-invoice"

        bob_conv = next(c for c in convs if c.subject == "New separate question")
        bob_msgs = await uow.messages.list_by_conversation(
            tenant_id=tenant_id, conversation_id=bob_conv.id
        )
        assert "Can I update shipping?" in bob_msgs[0].content
        assert "evil()" not in bob_msgs[0].content


async def test_auto_reply_loop_and_noreply_prevention(
    tmp_path: Path,
    db_manager: DatabaseManager,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Auto-submitted, no-reply, and DSN bounce emails must never enqueue AI triage."""
    cipher = SecretCipher(Fernet.generate_key())
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=10)
    imap_state.add_message(
        1,
        _build_raw_email(
            from_addr="noreply@vendor.test",
            to_addr="support@emailorg.test",
            subject="Automated notification",
            body_text="Do not reply to this email.",
            message_id="<noreply-1@vendor.test>",
        ),
    )
    imap_state.add_message(
        2,
        _build_raw_email(
            from_addr="alice@customer.test",
            to_addr="support@emailorg.test",
            subject="Out of Office",
            body_text="I am out of office.",
            message_id="<ooo-2@customer.test>",
            extra_headers={"Auto-Submitted": "auto-replied", "Precedence": "bulk"},
        ),
    )
    imap_state.add_message(
        3,
        _build_dsn_report(
            from_addr="mailer-daemon@mx.test",
            to_addr="support@emailorg.test",
            message_id="<dsn-3@mx.test>",
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        tenant_id, _channel_acc_id, email_acc_id = await _setup_email_account(
            uow_factory,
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
        summary = await sync_service.sync_email_account(
            tenant_id=tenant_id, email_account_id=email_acc_id
        )
        assert summary.ingested_count == 3

    async with uow_factory() as uow:
        convs = await uow.conversations.list_inbox(tenant_id=tenant_id)
        assert len(convs) == 3
        assert all(c.status == ConversationStatus.OPEN for c in convs)
        for conv in convs:
            msgs = await uow.messages.list_by_conversation(
                tenant_id=tenant_id, conversation_id=conv.id
            )
            assert msgs[0].message_type == MessageType.SYSTEM_EVENT
            assert msgs[0].channel_attributes["auto_reply_suppressed"] is True

    async with db_manager.session() as session:
        triage_events = (
            await session.scalars(
                select(OutboxEventModel).where(
                    OutboxEventModel.event_type == "agent.triage_requested"
                )
            )
        ).all()
        assert triage_events == []


async def test_outbound_smtp_delivery_threading_attachments_idempotency_and_failures(
    tmp_path: Path,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify SMTP send with reply headers, HTML+attachments, idempotency, and failure states."""
    cipher = SecretCipher(Fernet.generate_key())
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=50)
    imap_state.add_message(
        1,
        _build_raw_email(
            from_addr="Alice <alice@customer.test>",
            to_addr="support@emailorg.test",
            subject="Need receipt",
            body_text="Please send my PDF receipt.",
            message_id="<orig-1@customer.test>",
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        tenant_id, _channel_acc_id, email_acc_id = await _setup_email_account(
            uow_factory,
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
            conv = (await uow.conversations.list_inbox(tenant_id=tenant_id))[0]

        ctx = TenantContext(tenant_id=tenant_id, actor_type=ActorType.USER, actor_id="agent-1")
        att_key = f"tenants/{tenant_id}/attachments/outbound/receipt.txt"
        await storage.put_bytes(
            tenant_id=tenant_id,
            key=att_key,
            data=b"Receipt #12345",
            mime_type="text/plain",
        )
        att_ref = AttachmentRef(
            attachment_id=uuid4(),
            filename="receipt.txt",
            mime_type="text/plain",
            size_bytes=14,
            storage_key=att_key,
            checksum_sha256="a" * 64,
        )

        delivery_service = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        queued = await delivery_service.queue_delivery(
            ctx,
            conversation_id=conv.id,
            idempotency_key="reply-1",
        )
        assert queued.status == OutboundDeliveryStatus.QUEUED

        sent = await delivery_service.dispatch_delivery(
            ctx,
            delivery_id=queued.id,
            body_text="Attached is your receipt.",
            body_html="<p>Attached is your <b>receipt</b>.</p>",
            attachments=[att_ref],
        )
        assert sent.status == OutboundDeliveryStatus.SENT
        assert sent.provider_message_id is not None
        assert len(smtp_srv.received) == 1

        # Verify SMTP payload headers, threading, HTML, and attachment.
        parsed_sent = BytesParser(policy=policy.default).parsebytes(smtp_srv.received[0].raw_bytes)
        assert parsed_sent["In-Reply-To"] == "<orig-1@customer.test>"
        assert "<orig-1@customer.test>" in parsed_sent["References"]
        assert parsed_sent["Subject"] == "Re: Need receipt"
        sent_attachments = list(parsed_sent.iter_attachments())
        assert len(sent_attachments) == 1
        assert sent_attachments[0].get_filename() == "receipt.txt"

        # Retry after SENT is idempotent (no duplicate SMTP email sent).
        replayed = await delivery_service.dispatch_delivery(
            ctx,
            delivery_id=queued.id,
            body_text="Attached is your receipt.",
        )
        assert replayed.id == sent.id
        assert len(smtp_srv.received) == 1

        async with uow_factory() as uow:
            msgs = await uow.messages.list_by_conversation(
                tenant_id=tenant_id, conversation_id=conv.id
            )
            outbound = [m for m in msgs if m.direction == MessageDirection.OUTBOUND]
            assert len(outbound) == 1
            assert outbound[0].external_id == sent.provider_message_id

    # Verify SMTP timeout and transient 4xx failure tracking.
    async with FakeSmtpServer(
        error_code=451, error_message="Temporary mailbox unavailable"
    ) as fail_srv:
        cipher2 = SecretCipher(Fernet.generate_key())
        resolver2 = EnvAndCipherCredentialResolver(cipher=cipher2)
        tenancy = TenancyService(uow_factory)
        t2, _, u2, _ = await tenancy.create_tenant_with_admin(
            name="Fail Org",
            slug="fail-org",
            admin_email="admin@fail.test",
            admin_password="Password!1234",
        )
        ctx2 = TenantContext(tenant_id=t2.id, actor_type=ActorType.USER, actor_id=str(u2.id))
        fail_creds = json.dumps(
            {
                "email_address": "support@fail.test",
                "smtp_host": "127.0.0.1",
                "smtp_port": str(fail_srv.port),
                "smtp_use_ssl": "false",
                "smtp_use_starttls": "false",
            }
        )
        ch2, _ = await tenancy.register_email_account(
            ctx2,
            display_name="Fail Mail",
            provider="imap_smtp",
            email_address="support@fail.test",
            configuration_reference=f"kms-enc://{cipher2.encrypt(fail_creds)}",
        )
        async with uow_factory() as uow:
            cust2 = await uow.customers.create(
                tenant_id=t2.id, email="user@fail.test", name="Fail User"
            )
            conv2 = await uow.conversations.create(
                tenant_id=t2.id,
                channel=ChannelType.EMAIL,
                channel_account_id=ch2.id,
                customer_id=cust2.id,
                subject="Timeout test",
                status=ConversationStatus.OPEN,
                priority="normal",  # type: ignore[arg-type]
                external_thread_key="t-fail",
                last_message_at=sent.created_at,
            )
        delivery_service2 = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: EmailChannelAdapter(smtp_timeout_seconds=1)},
            attachment_storage=storage,
            credential_resolver=resolver2,
        )
        q2 = await delivery_service2.queue_delivery(
            ctx2, conversation_id=conv2.id, idempotency_key="fail-1"
        )
        failed = await delivery_service2.dispatch_delivery(
            ctx2, delivery_id=q2.id, body_text="Trying to send"
        )
        assert failed.status == OutboundDeliveryStatus.FAILED
        assert failed.attempt_count == 1
        assert failed.next_retry_at is not None
        assert "451" in (failed.last_error or "") or "Temporary" in (failed.last_error or "")

    # Verify SMTP socket timeout handling marks delivery FAILED with retry scheduled.
    async with FakeSmtpServer(artificial_delay_seconds=2.5) as slow_srv:
        cipher3 = SecretCipher(Fernet.generate_key())
        resolver3 = EnvAndCipherCredentialResolver(cipher=cipher3)
        tenancy3 = TenancyService(uow_factory)
        t3, _, u3, _ = await tenancy3.create_tenant_with_admin(
            name="Slow Org",
            slug="slow-org",
            admin_email="admin@slow.test",
            admin_password="Password!1234",
        )
        ctx3 = TenantContext(tenant_id=t3.id, actor_type=ActorType.USER, actor_id=str(u3.id))
        slow_creds = json.dumps(
            {
                "email_address": "support@slow.test",
                "smtp_host": "127.0.0.1",
                "smtp_port": str(slow_srv.port),
                "smtp_use_ssl": "false",
                "smtp_use_starttls": "false",
            }
        )
        ch3, _ = await tenancy3.register_email_account(
            ctx3,
            display_name="Slow Mail",
            provider="imap_smtp",
            email_address="support@slow.test",
            configuration_reference=f"kms-enc://{cipher3.encrypt(slow_creds)}",
        )
        async with uow_factory() as uow:
            cust3 = await uow.customers.create(
                tenant_id=t3.id, email="user@slow.test", name="Slow User"
            )
            conv3 = await uow.conversations.create(
                tenant_id=t3.id,
                channel=ChannelType.EMAIL,
                channel_account_id=ch3.id,
                customer_id=cust3.id,
                subject="Slow SMTP test",
                status=ConversationStatus.OPEN,
                priority="normal",  # type: ignore[arg-type]
                external_thread_key="t-slow",
                last_message_at=sent.created_at,
            )
        delivery_service3 = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: EmailChannelAdapter(smtp_timeout_seconds=1)},
            attachment_storage=storage,
            credential_resolver=resolver3,
        )
        q3 = await delivery_service3.queue_delivery(
            ctx3, conversation_id=conv3.id, idempotency_key="slow-1"
        )
        timed_out = await delivery_service3.dispatch_delivery(
            ctx3, delivery_id=q3.id, body_text="Timeout check"
        )
        assert timed_out.status == OutboundDeliveryStatus.FAILED
        assert timed_out.next_retry_at is not None
        assert timed_out.last_error is not None


async def test_end_to_end_receive_two_threaded_emails_and_reply_via_api_and_worker(
    migrated_db_url: str,
    tmp_path: Path,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Receive 2 emails in one thread, inspect via API, queue reply via API, dispatch in worker."""
    cipher = SecretCipher(Fernet.generate_key())
    storage = LocalAttachmentStorage(tmp_path / "storage")
    resolver = EnvAndCipherCredentialResolver(cipher=cipher)

    imap_state = FakeImapMailboxState(uid_validity=777)
    imap_state.add_message(
        1,
        _build_raw_email(
            from_addr="Customer <cust@example.test>",
            to_addr="support@emailorg.test",
            subject="Broken widget",
            body_text="First email: my widget broke.",
            message_id="<thread-msg-1@example.test>",
        ),
    )
    imap_state.add_message(
        2,
        _build_raw_email(
            from_addr="Customer <cust@example.test>",
            to_addr="support@emailorg.test",
            subject="Re: Broken widget",
            body_text="Second email: here is my order number #99.",
            message_id="<thread-msg-2@example.test>",
            in_reply_to="<thread-msg-1@example.test>",
            references="<thread-msg-1@example.test>",
        ),
    )

    async with FakeImapServer(imap_state) as imap_srv, FakeSmtpServer() as smtp_srv:
        tenant_id, _ch_id, email_acc_id = await _setup_email_account(
            uow_factory,
            cipher=cipher,
            imap_port=imap_srv.port,
            smtp_port=smtp_srv.port,
        )
        tenancy = TenancyService(uow_factory)
        await tenancy.create_tenant_with_admin(
            name="Other Org",
            slug="other-org",
            admin_email="other@other.test",
            admin_password="OtherPassword!123",
        )

        adapter = EmailChannelAdapter()
        sync_service = ChannelSyncService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )
        delivery_service = OutboundDeliveryService(
            uow_factory,
            adapters={ChannelType.EMAIL: adapter},
            attachment_storage=storage,
            credential_resolver=resolver,
        )

        summary = await sync_service.sync_email_account(
            tenant_id=tenant_id, email_account_id=email_acc_id
        )
        assert summary.ingested_count == 2

        app = create_app(
            Settings(
                database_url=migrated_db_url,
                log_format="console",
                cookie_secure=True,
            )
        )
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with (
                AsyncClient(transport=transport, base_url="https://testserver") as client,
                AsyncClient(transport=transport, base_url="https://testserver") as other_client,
            ):
                login_resp = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "admin@emailorg.test", "password": "AdminPassword!123"},
                )
                assert login_resp.status_code == 200
                csrf = client.cookies.get("sp_csrf")
                assert csrf is not None

                convs_resp = await client.get("/api/v1/conversations")
                assert convs_resp.status_code == 200
                convs = convs_resp.json()
                assert len(convs) == 1
                conv_id = convs[0]["id"]

                msgs_resp = await client.get(f"/api/v1/conversations/{conv_id}/messages")
                assert msgs_resp.status_code == 200
                msgs = msgs_resp.json()
                assert len(msgs) == 2
                assert "First email" in msgs[0]["content"]
                assert "Second email" in msgs[1]["content"]

                reply_resp = await client.post(
                    f"/api/v1/conversations/{conv_id}/reply",
                    json={
                        "body_text": "Thanks for order #99, sending a replacement!",
                        "body_html": "<p>Thanks for order #99, sending a replacement!</p>",
                    },
                    headers={"X-CSRF-Token": csrf},
                )
                assert reply_resp.status_code == 202
                delivery_id = reply_resp.json()["id"]
                assert reply_resp.json()["status"] == "queued"

                # Worker dispatches queued reply over SMTP with threading headers.
                dispatched = await delivery_service.dispatch_pending_deliveries()
                assert len(dispatched) == 1
                assert dispatched[0].status == OutboundDeliveryStatus.SENT
                assert len(smtp_srv.received) == 1

                parsed_reply = BytesParser(policy=policy.default).parsebytes(
                    smtp_srv.received[0].raw_bytes
                )
                assert parsed_reply["In-Reply-To"] == "<thread-msg-2@example.test>"
                assert "<thread-msg-1@example.test>" in parsed_reply["References"]
                assert "<thread-msg-2@example.test>" in parsed_reply["References"]
                assert parsed_reply["Subject"] == "Re: Broken widget"

                status_resp = await client.get(f"/api/v1/deliveries/{delivery_id}")
                assert status_resp.status_code == 200
                assert status_resp.json()["status"] == "sent"

                msgs_after = (await client.get(f"/api/v1/conversations/{conv_id}/messages")).json()
                assert len(msgs_after) == 3
                assert msgs_after[2]["direction"] == "outbound"

                # Cross-tenant isolation check on reply & delivery endpoints.
                await other_client.post(
                    "/api/v1/auth/login",
                    json={"email": "other@other.test", "password": "OtherPassword!123"},
                )
                other_csrf = other_client.cookies.get("sp_csrf")
                assert other_csrf is not None
                assert (
                    await other_client.post(
                        f"/api/v1/conversations/{conv_id}/reply",
                        json={"body_text": "Cross-tenant hijack"},
                        headers={"X-CSRF-Token": other_csrf},
                    )
                ).status_code == 404
                assert (
                    await other_client.get(f"/api/v1/deliveries/{delivery_id}")
                ).status_code == 404
