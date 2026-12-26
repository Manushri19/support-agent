"""Channel-independent conversation, customer resolution, and message ingestion service."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from support_platform.core.domain.contracts import NormalizedMessage
from support_platform.core.domain.entities import (
    AttachmentRecord,
    Conversation,
    Customer,
    MessageRecord,
)
from support_platform.core.domain.enums import (
    ConversationPriority,
    ConversationStatus,
    MessageDirection,
    MessageType,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import DomainValidationError, TenantAccessDeniedError
from support_platform.shared.types import TenantContext, utc_now


class ConversationService:
    """Orchestrates customer resolution, conversation threading, and message persistence."""

    def __init__(self, uow_factory: Callable[[], UnitOfWork]) -> None:
        self._uow_factory = uow_factory

    async def ingest_normalized_message(
        self,
        ctx: TenantContext,
        message: NormalizedMessage,
    ) -> tuple[Customer, Conversation, MessageRecord, list[AttachmentRecord]]:
        """Atomically persist a channel-independent message, attachments, and outbox event."""
        if message.tenant_id != ctx.tenant_id:
            raise TenantAccessDeniedError("Message tenant_id does not match TenantContext.")

        now = utc_now()
        async with self._uow_factory() as uow:
            # 1. Resolve or create customer + channel identity within tenant scope.
            identity = await uow.customers.get_identity(
                tenant_id=ctx.tenant_id,
                channel=message.channel,
                external_identity=message.customer_identity.external_identity,
            )
            if identity is not None:
                customer = await uow.customers.get_by_id(
                    tenant_id=ctx.tenant_id,
                    customer_id=identity.customer_id,
                )
                if customer is None:
                    raise DomainValidationError("Orphaned customer identity detected.")
            else:
                customer_email = (
                    message.customer_identity.external_identity
                    if "@" in message.customer_identity.external_identity
                    else None
                )
                customer = (
                    await uow.customers.get_by_email(tenant_id=ctx.tenant_id, email=customer_email)
                    if customer_email
                    else None
                )
                if customer is None:
                    customer = await uow.customers.create(
                        tenant_id=ctx.tenant_id,
                        email=customer_email,
                        name=message.customer_identity.display_name,
                    )
                await uow.customers.link_identity(
                    tenant_id=ctx.tenant_id,
                    customer_id=customer.id,
                    channel=message.channel,
                    external_identity=message.customer_identity.external_identity,
                    display_name=message.customer_identity.display_name,
                    is_verified=message.customer_identity.is_verified,
                )

            # 2. Resolve existing conversation by ID, external threading IDs, or thread_key.
            conversation: Conversation | None = None
            if message.conversation_id is not None:
                conversation = await uow.conversations.get_by_id(
                    tenant_id=ctx.tenant_id,
                    conversation_id=message.conversation_id,
                )

            if conversation is None:
                candidate_ext_ids: list[str] = []
                if message.threading.parent_external_message_id:
                    candidate_ext_ids.append(message.threading.parent_external_message_id)
                if message.threading.root_external_message_id:
                    candidate_ext_ids.append(message.threading.root_external_message_id)
                raw_refs = message.delivery.channel_attributes.get("reference_ids")
                if isinstance(raw_refs, list):
                    candidate_ext_ids.extend(str(ref) for ref in raw_refs if isinstance(ref, str))
                matched_conv_id = await uow.messages.find_conversation_id_by_external_ids(
                    tenant_id=ctx.tenant_id,
                    channel=message.channel,
                    external_ids=candidate_ext_ids,
                )
                if matched_conv_id is not None:
                    conversation = await uow.conversations.get_by_id(
                        tenant_id=ctx.tenant_id,
                        conversation_id=matched_conv_id,
                    )

            if conversation is None and message.threading.thread_key:
                conversation = await uow.conversations.get_by_thread_key(
                    tenant_id=ctx.tenant_id,
                    channel=message.channel,
                    external_thread_key=message.threading.thread_key,
                )

            auto_reply_suppressed = message.message_type == MessageType.SYSTEM_EVENT or bool(
                message.delivery.channel_attributes.get("auto_reply_suppressed")
            )
            should_triage_ai = (
                message.direction == MessageDirection.INBOUND and not auto_reply_suppressed
            )

            if conversation is None:
                conversation = await uow.conversations.create(
                    tenant_id=ctx.tenant_id,
                    channel=message.channel,
                    channel_account_id=message.channel_account_id,
                    customer_id=customer.id,
                    subject=message.threading.topic,
                    status=ConversationStatus.PENDING_AI
                    if should_triage_ai
                    else ConversationStatus.OPEN,
                    priority=ConversationPriority.NORMAL,
                    external_thread_key=message.threading.thread_key,
                    last_message_at=message.timestamps.occurred_at,
                )
            else:
                next_status = ConversationStatus.PENDING_AI if should_triage_ai else None
                conversation = await uow.conversations.update_activity(
                    tenant_id=ctx.tenant_id,
                    conversation_id=conversation.id,
                    last_message_at=message.timestamps.occurred_at,
                    status=next_status,
                )

            # 3. Persist message (unique partial index prevents duplicate inbound external_id).
            persisted_message = await uow.messages.create(
                tenant_id=ctx.tenant_id,
                conversation_id=conversation.id,
                channel=message.channel,
                direction=message.direction,
                message_type=message.message_type,
                content=message.text_content,
                external_id=message.external_message_id,
                sender_role=message.sender.role,
                sender_identifier=message.sender.identifier,
                sender_display_name=message.sender.display_name,
                recipients=[r.model_dump(mode="json") for r in message.recipients],
                thread_key=message.threading.thread_key,
                parent_external_id=message.threading.parent_external_message_id,
                root_external_id=message.threading.root_external_message_id,
                delivery_status=message.delivery.status,
                channel_attributes=dict(message.delivery.channel_attributes),
                occurred_at=message.timestamps.occurred_at,
                received_at=message.timestamps.received_at,
            )

            # 4. Persist attachment metadata references.
            attachments: list[AttachmentRecord] = []
            for att in message.attachments:
                attachments.append(
                    await uow.messages.add_attachment(
                        tenant_id=ctx.tenant_id,
                        message_id=persisted_message.id,
                        filename=att.filename,
                        mime_type=att.mime_type,
                        size_bytes=att.size_bytes,
                        storage_key=att.storage_key,
                        checksum_sha256=att.checksum_sha256,
                        external_media_id=att.external_media_id,
                    )
                )

            # 5. Enqueue outbox event for async AI triage only when not auto-reply suppressed.
            if should_triage_ai:
                await uow.outbox.enqueue(
                    tenant_id=ctx.tenant_id,
                    event_type="agent.triage_requested",
                    aggregate_type="conversation",
                    aggregate_id=conversation.id,
                    payload={
                        "conversation_id": str(conversation.id),
                        "message_id": str(persisted_message.id),
                        "channel": str(message.channel),
                    },
                    available_at=now,
                )

            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="message.ingested",
                resource_type="message",
                resource_id=str(persisted_message.id),
                details={
                    "conversation_id": str(conversation.id),
                    "channel": str(message.channel),
                    "direction": str(message.direction),
                },
                occurred_at=now,
            )
            return customer, conversation, persisted_message, attachments

    async def list_inbox(
        self,
        ctx: TenantContext,
        *,
        status: ConversationStatus | None = None,
        priority: ConversationPriority | None = None,
        assigned_user_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        async with self._uow_factory() as uow:
            return await uow.conversations.list_inbox(
                tenant_id=ctx.tenant_id,
                status=status,
                priority=priority,
                assigned_user_id=assigned_user_id,
                limit=limit,
                offset=offset,
            )
