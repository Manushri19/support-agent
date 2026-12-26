"""Channel-independent outbound delivery queuing, dispatch, retries, and status tracking."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from uuid import UUID

import structlog
from pydantic import JsonValue

from support_platform.core.domain.contracts import (
    AttachmentRef,
    OutboundDispatchCommand,
    OutboundDispatchResult,
    Participant,
    ThreadingMetadata,
)
from support_platform.core.domain.entities import OutboundDelivery
from support_platform.core.domain.enums import (
    ChannelType,
    ConversationStatus,
    DeliveryStatus,
    MessageDirection,
    MessageType,
    OutboundDeliveryStatus,
    ParticipantRole,
    ResponseDraftStatus,
)
from support_platform.core.ports.channels import (
    AttachmentStoragePort,
    ChannelAdapter,
    CredentialResolverPort,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import DomainValidationError, ResourceNotFoundError
from support_platform.shared.types import ActorType, TenantContext, utc_now

logger = structlog.get_logger(__name__)

_DISPATCHABLE_DRAFT_STATUSES = frozenset(
    {
        ResponseDraftStatus.APPROVED,
        ResponseDraftStatus.EDITED_AND_APPROVED,
        ResponseDraftStatus.QUEUED,
        ResponseDraftStatus.SENDING,
        ResponseDraftStatus.FAILED,
    }
)


class OutboundDeliveryService:
    """Queues, dispatches, retries, and tracks outbound messages across channels."""

    def __init__(
        self,
        uow_factory: Callable[[], UnitOfWork],
        *,
        adapters: dict[ChannelType, ChannelAdapter],
        attachment_storage: AttachmentStoragePort,
        credential_resolver: CredentialResolverPort,
        max_attempts: int = 5,
    ) -> None:
        self._uow_factory = uow_factory
        self._adapters = adapters
        self._attachment_storage = attachment_storage
        self._credential_resolver = credential_resolver
        self._max_attempts = max_attempts

    async def list_deliveries(
        self,
        ctx: TenantContext,
        *,
        status: OutboundDeliveryStatus | None = None,
        conversation_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[OutboundDelivery]:
        """List outbound deliveries and failures scoped strictly to the tenant."""
        async with self._uow_factory() as uow:
            return await uow.outbound_deliveries.list_by_tenant(
                tenant_id=ctx.tenant_id,
                status=status,
                conversation_id=conversation_id,
                limit=limit,
                offset=offset,
            )

    async def queue_delivery(
        self,
        ctx: TenantContext,
        *,
        conversation_id: UUID,
        idempotency_key: str,
        body_text: str = "",
        body_html: str | None = None,
        subject: str | None = None,
        response_draft_id: UUID | None = None,
    ) -> OutboundDelivery:
        """Persist a queued OutboundDelivery record idempotently."""
        async with self._uow_factory() as uow:
            existing = await uow.outbound_deliveries.get_by_idempotency_key(
                tenant_id=ctx.tenant_id,
                idempotency_key=idempotency_key,
            )
            if existing is not None:
                return existing

            conv = await uow.conversations.get_by_id(
                tenant_id=ctx.tenant_id,
                conversation_id=conversation_id,
            )
            if conv is None:
                raise ResourceNotFoundError("Conversation not found in tenant scope.")

            if response_draft_id is not None:
                draft = await uow.response_drafts.get_by_id(
                    tenant_id=ctx.tenant_id,
                    draft_id=response_draft_id,
                )
                if draft is None:
                    raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
                if draft.status not in _DISPATCHABLE_DRAFT_STATUSES:
                    raise DomainValidationError(
                        "Only approved response drafts can enter the outbound send queue."
                    )

            delivery = await uow.outbound_deliveries.create(
                tenant_id=ctx.tenant_id,
                conversation_id=conv.id,
                message_id=None,
                response_draft_id=response_draft_id,
                channel=conv.channel,
                channel_account_id=conv.channel_account_id,
                idempotency_key=idempotency_key,
                subject=subject,
                body_text=body_text,
                body_html=body_html,
                status=OutboundDeliveryStatus.QUEUED,
            )
            await uow.outbox.enqueue(
                tenant_id=ctx.tenant_id,
                event_type="delivery.dispatch_requested",
                aggregate_type="outbound_delivery",
                aggregate_id=delivery.id,
                payload={"delivery_id": str(delivery.id)},
                available_at=utc_now(),
            )
            return delivery

    async def dispatch_delivery(
        self,
        ctx: TenantContext,
        *,
        delivery_id: UUID,
        body_text: str | None = None,
        body_html: str | None = None,
        subject: str | None = None,
        attachments: list[AttachmentRef] | None = None,
        stale_after_seconds: int = 120,
        ignore_retry_window: bool = False,
    ) -> OutboundDelivery:
        """Execute outbound send (queued -> sending -> sent | failed) with atomic claim."""
        now = utc_now()
        async with self._uow_factory() as uow:
            delivery = await uow.outbound_deliveries.claim_for_sending(
                tenant_id=ctx.tenant_id,
                delivery_id=delivery_id,
                now=now,
                stale_after_seconds=stale_after_seconds,
                ignore_retry_window=ignore_retry_window,
            )
            if delivery is None:
                existing = await uow.outbound_deliveries.get_by_id(
                    tenant_id=ctx.tenant_id,
                    delivery_id=delivery_id,
                )
                if existing is None:
                    raise ResourceNotFoundError("Outbound delivery not found in tenant scope.")
                # Already SENT, held by another active worker lease (SENDING), or waiting backoff.
                return existing

            if delivery.response_draft_id is not None:
                draft = await uow.response_drafts.get_by_id(
                    tenant_id=ctx.tenant_id,
                    draft_id=delivery.response_draft_id,
                )
                if draft is None:
                    raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
                if draft.status in (ResponseDraftStatus.SENT, ResponseDraftStatus.DISPATCHED):
                    return delivery
                if draft.status not in _DISPATCHABLE_DRAFT_STATUSES:
                    raise DomainValidationError(
                        f"Cannot dispatch draft in unapproved status '{draft.status}'."
                    )

            conv = await uow.conversations.get_by_id(
                tenant_id=ctx.tenant_id,
                conversation_id=delivery.conversation_id,
            )
            if conv is None:
                raise ResourceNotFoundError("Conversation not found in tenant scope.")

            customer = await uow.customers.get_by_id(
                tenant_id=ctx.tenant_id,
                customer_id=conv.customer_id,
            )
            if customer is None or not customer.email:
                raise DomainValidationError("Customer destination address missing.")

            history = await uow.messages.list_by_conversation(
                tenant_id=ctx.tenant_id,
                conversation_id=conv.id,
            )
            email_accounts = await uow.email_accounts.list_by_tenant(ctx.tenant_id)
            matching_account = next(
                (a for a in email_accounts if a.channel_account_id == conv.channel_account_id),
                None,
            )
            if matching_account is None:
                raise ResourceNotFoundError(
                    "EmailAccount not found for conversation channel account."
                )

            if delivery.response_draft_id is not None:
                await uow.response_drafts.update_status(
                    tenant_id=ctx.tenant_id,
                    draft_id=delivery.response_draft_id,
                    status=ResponseDraftStatus.SENDING,
                )

        effective_body_text = body_text if body_text is not None else delivery.body_text
        effective_body_html = body_html if body_html is not None else delivery.body_html
        effective_subject = subject if subject is not None else delivery.subject

        last_inbound = next(
            (m for m in reversed(history) if m.direction == MessageDirection.INBOUND),
            None,
        )
        threading = ThreadingMetadata(
            thread_key=conv.external_thread_key,
            parent_external_message_id=last_inbound.external_id if last_inbound else None,
            root_external_message_id=(
                last_inbound.root_external_id or last_inbound.external_id if last_inbound else None
            ),
            topic=effective_subject or conv.subject,
        )

        creds = await self._credential_resolver.resolve(
            tenant_id=ctx.tenant_id,
            channel_account_id=matching_account.channel_account_id,
            provider=matching_account.provider,
            configuration_reference=matching_account.configuration_reference,
        )

        adapter = self._adapters[delivery.channel]
        command = OutboundDispatchCommand(
            tenant_id=ctx.tenant_id,
            delivery_id=delivery.id,
            idempotency_key=delivery.idempotency_key,
            channel=delivery.channel,
            channel_account_id=delivery.channel_account_id,
            conversation_id=conv.id,
            recipient=Participant(
                role=ParticipantRole.CUSTOMER,
                identifier=customer.email,
                display_name=customer.name,
                customer_id=customer.id,
            ),
            subject=effective_subject or conv.subject,
            body_text=effective_body_text,
            body_html=effective_body_html,
            attachments=attachments or [],
            threading=threading,
        )

        try:
            result = await adapter.send_outbound(command, creds, self._attachment_storage)
        except Exception as exc:
            result = OutboundDispatchResult(
                accepted=False,
                delivery_status=DeliveryStatus.FAILED_RETRYABLE,
                retryable=True,
                error_message=str(exc)[:1000] or type(exc).__name__,
            )

        provider_metadata: dict[str, JsonValue] = {
            "accepted": result.accepted,
            "external_message_id": result.external_message_id,
            "delivery_status": str(result.delivery_status),
            "provider_status_code": result.provider_status_code,
            "retryable": result.retryable,
            "retry_after_seconds": result.retry_after_seconds,
            "error_message": result.error_message,
        }

        async with self._uow_factory() as uow:
            latest = await uow.outbound_deliveries.get_by_id(
                tenant_id=ctx.tenant_id,
                delivery_id=delivery.id,
            )
            if latest is not None and latest.status == OutboundDeliveryStatus.SENT:
                return latest
            if result.accepted:
                sent_at = utc_now()
                if delivery.message_id is not None:
                    outbound_msg = await uow.messages.update_delivery_status(
                        tenant_id=ctx.tenant_id,
                        message_id=delivery.message_id,
                        delivery_status=DeliveryStatus.SENT,
                        external_id=result.external_message_id,
                    )
                else:
                    sender_role = (
                        ParticipantRole.AI_ASSISTANT
                        if delivery.response_draft_id is not None
                        else ParticipantRole.HUMAN_AGENT
                    )
                    outbound_msg = await uow.messages.create(
                        tenant_id=ctx.tenant_id,
                        conversation_id=conv.id,
                        channel=delivery.channel,
                        direction=MessageDirection.OUTBOUND,
                        message_type=MessageType.TEXT,
                        content=effective_body_text,
                        external_id=result.external_message_id,
                        sender_role=sender_role,
                        sender_identifier=matching_account.email_address,
                        sender_display_name=None,
                        recipients=[command.recipient.model_dump(mode="json")],
                        thread_key=conv.external_thread_key,
                        parent_external_id=threading.parent_external_message_id,
                        root_external_id=threading.root_external_message_id,
                        delivery_status=DeliveryStatus.SENT,
                        channel_attributes={},
                        occurred_at=now,
                        received_at=now,
                    )
                updated = await uow.outbound_deliveries.mark_sent(
                    tenant_id=ctx.tenant_id,
                    delivery_id=delivery.id,
                    provider_message_id=result.external_message_id,
                    sent_at=sent_at,
                    message_id=outbound_msg.id,
                    provider_response_metadata=provider_metadata,
                )
                if delivery.response_draft_id is not None:
                    await uow.response_drafts.update_status(
                        tenant_id=ctx.tenant_id,
                        draft_id=delivery.response_draft_id,
                        status=ResponseDraftStatus.SENT,
                    )
                    await uow.audit_events.append(
                        tenant_id=ctx.tenant_id,
                        actor_type=ctx.actor_type,
                        actor_id=ctx.actor_id,
                        event_type="response_draft.sent",
                        resource_type="response_draft",
                        resource_id=str(delivery.response_draft_id),
                        details={
                            "delivery_id": str(updated.id),
                            "message_id": str(outbound_msg.id),
                            "provider_message_id": result.external_message_id,
                        },
                        occurred_at=sent_at,
                    )
                await uow.conversations.update_activity(
                    tenant_id=ctx.tenant_id,
                    conversation_id=conv.id,
                    last_message_at=now,
                    status=ConversationStatus.WAITING_CUSTOMER,
                )
                await uow.audit_events.append(
                    tenant_id=ctx.tenant_id,
                    actor_type=ctx.actor_type,
                    actor_id=ctx.actor_id,
                    event_type="outbound_delivery.sent",
                    resource_type="outbound_delivery",
                    resource_id=str(updated.id),
                    details={
                        "channel": str(delivery.channel),
                        "provider_status_code": result.provider_status_code,
                        "provider_message_id": result.external_message_id,
                    },
                    occurred_at=sent_at,
                )
                return updated

            retry_delay = (
                result.retry_after_seconds
                if result.retry_after_seconds is not None
                else min(300, 15 * (2 ** max(0, delivery.attempt_count - 1)))
            )
            next_retry_at = (
                utc_now() + timedelta(seconds=retry_delay)
                if result.retryable and delivery.attempt_count < self._max_attempts
                else None
            )
            failed = await uow.outbound_deliveries.mark_failed(
                tenant_id=ctx.tenant_id,
                delivery_id=delivery.id,
                error_message=result.error_message or "Outbound delivery failed.",
                next_retry_at=next_retry_at,
                provider_response_metadata=provider_metadata,
            )
            if delivery.message_id is not None:
                await uow.messages.update_delivery_status(
                    tenant_id=ctx.tenant_id,
                    message_id=delivery.message_id,
                    delivery_status=(
                        DeliveryStatus.FAILED_RETRYABLE
                        if next_retry_at is not None
                        else DeliveryStatus.FAILED_PERMANENT
                    ),
                )
            failed_at = utc_now()
            if delivery.response_draft_id is not None:
                await uow.response_drafts.update_status(
                    tenant_id=ctx.tenant_id,
                    draft_id=delivery.response_draft_id,
                    status=ResponseDraftStatus.FAILED,
                )
                await uow.audit_events.append(
                    tenant_id=ctx.tenant_id,
                    actor_type=ctx.actor_type,
                    actor_id=ctx.actor_id,
                    event_type="response_draft.failed",
                    resource_type="response_draft",
                    resource_id=str(delivery.response_draft_id),
                    details={
                        "delivery_id": str(failed.id),
                        "attempt": delivery.attempt_count,
                        "retryable": result.retryable,
                        "error_message": (result.error_message or "")[:200],
                    },
                    occurred_at=failed_at,
                )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="outbound_delivery.failed",
                resource_type="outbound_delivery",
                resource_id=str(failed.id),
                details={
                    "retryable": result.retryable,
                    "attempt": delivery.attempt_count,
                    "provider_status_code": result.provider_status_code,
                    "will_retry": next_retry_at is not None,
                },
                occurred_at=failed_at,
            )
            return failed

    async def process_pending_delivery_outbox(self, *, limit: int = 50) -> list[OutboundDelivery]:
        """Relay `delivery.dispatch_requested` outbox events through dispatch_delivery."""
        now = utc_now()
        async with self._uow_factory() as uow:
            events = await uow.outbox.claim_pending_by_type(
                event_type="delivery.dispatch_requested",
                available_before=now,
                limit=limit,
            )

        processed: list[OutboundDelivery] = []
        for event in events:
            raw_delivery_id = event.payload.get("delivery_id")
            if not isinstance(raw_delivery_id, str):
                async with self._uow_factory() as uow:
                    await uow.outbox.mark_failed(
                        event_id=event.id,
                        last_error="Malformed delivery.dispatch_requested payload.",
                        next_available_at=None,
                    )
                continue

            ctx = TenantContext(
                tenant_id=event.tenant_id,
                actor_type=ActorType.SYSTEM,
                actor_id="outbound-delivery-worker",
            )
            try:
                delivery_result = await self.dispatch_delivery(
                    ctx, delivery_id=UUID(raw_delivery_id)
                )
                processed.append(delivery_result)
                async with self._uow_factory() as uow:
                    if delivery_result.status == OutboundDeliveryStatus.SENT:
                        await uow.outbox.mark_dispatched(
                            event_id=event.id,
                            processed_at=utc_now(),
                        )
                    elif delivery_result.status == OutboundDeliveryStatus.SENDING:
                        await uow.outbox.mark_failed(
                            event_id=event.id,
                            last_error="Delivery currently held by active worker lease.",
                            next_available_at=utc_now() + timedelta(seconds=30),
                        )
                    else:
                        await uow.outbox.mark_failed(
                            event_id=event.id,
                            last_error=delivery_result.last_error or "Delivery failed.",
                            next_available_at=delivery_result.next_retry_at,
                        )
            except Exception as exc:
                async with self._uow_factory() as uow:
                    await uow.outbox.mark_failed(
                        event_id=event.id,
                        last_error=str(exc),
                        next_available_at=None,
                    )
                logger.warning(
                    "outbound_delivery_outbox_error",
                    tenant_id=str(event.tenant_id),
                    outbox_event_id=str(event.id),
                    error=str(exc),
                )
        return processed

    async def dispatch_pending_deliveries(self, *, limit: int = 50) -> list[OutboundDelivery]:
        """Background worker pass dispatching queued and retry-eligible outbound deliveries."""
        now = utc_now()
        async with self._uow_factory() as uow:
            pending = await uow.outbound_deliveries.list_pending(now=now, limit=limit)

        processed: list[OutboundDelivery] = []
        for delivery in pending:
            ctx = TenantContext(
                tenant_id=delivery.tenant_id,
                actor_type=ActorType.SYSTEM,
                actor_id="outbound-delivery-worker",
            )
            try:
                result = await self.dispatch_delivery(ctx, delivery_id=delivery.id)
                processed.append(result)
            except Exception as exc:
                logger.warning(
                    "outbound_delivery_worker_error",
                    tenant_id=str(delivery.tenant_id),
                    delivery_id=str(delivery.id),
                    error=str(exc),
                )
        return processed
