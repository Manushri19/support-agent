"""Human-in-the-loop draft viewing, editing, approval, rejection, and outbound send queueing."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from support_platform.core.domain.entities import OutboundDelivery, ResponseDraft
from support_platform.core.domain.enums import (
    ConversationStatus,
    OutboundDeliveryStatus,
    ResponseDraftStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import (
    AuthorizationError,
    DomainValidationError,
    IdempotencyConflictError,
    ResourceNotFoundError,
)
from support_platform.shared.types import ActorType, TenantContext, utc_now

_EDITABLE_STATUSES = frozenset(
    {
        ResponseDraftStatus.GENERATED,
        ResponseDraftStatus.PENDING_APPROVAL,
    }
)
_APPROVABLE_STATUSES = frozenset(
    {
        ResponseDraftStatus.GENERATED,
        ResponseDraftStatus.PENDING_APPROVAL,
    }
)
_REJECTABLE_STATUSES = frozenset(
    {
        ResponseDraftStatus.GENERATED,
        ResponseDraftStatus.PENDING_APPROVAL,
        ResponseDraftStatus.APPROVED,
        ResponseDraftStatus.EDITED_AND_APPROVED,
    }
)
_SENDABLE_STATUSES = frozenset(
    {
        ResponseDraftStatus.APPROVED,
        ResponseDraftStatus.EDITED_AND_APPROVED,
    }
)
_ALREADY_QUEUED_OR_SENT_STATUSES = frozenset(
    {
        ResponseDraftStatus.QUEUED,
        ResponseDraftStatus.SENDING,
        ResponseDraftStatus.SENT,
        ResponseDraftStatus.DISPATCHED,
    }
)


def _require_human_actor(ctx: TenantContext) -> None:
    if ctx.actor_type != ActorType.USER or not ctx.actor_id:
        raise AuthorizationError(
            "AI agents and system actors cannot bypass human response draft approval."
        )


class ApprovalService:
    """Enforces human approval, draft editing with original preservation, and send gating."""

    def __init__(self, uow_factory: Callable[[], UnitOfWork]) -> None:
        self._uow_factory = uow_factory

    async def list_drafts(
        self,
        ctx: TenantContext,
        *,
        status: ResponseDraftStatus | None = None,
        conversation_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ResponseDraft]:
        """List response drafts strictly within the authenticated tenant scope."""
        async with self._uow_factory() as uow:
            return await uow.response_drafts.list_by_tenant(
                tenant_id=ctx.tenant_id,
                status=status,
                conversation_id=conversation_id,
                limit=limit,
                offset=offset,
            )

    async def get_draft(self, ctx: TenantContext, *, draft_id: UUID) -> ResponseDraft:
        """Fetch a single response draft strictly within the authenticated tenant scope."""
        async with self._uow_factory() as uow:
            draft = await uow.response_drafts.get_by_id(tenant_id=ctx.tenant_id, draft_id=draft_id)
        if draft is None:
            raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
        return draft

    async def edit_draft(
        self,
        ctx: TenantContext,
        *,
        draft_id: UUID,
        editor_user_id: UUID,
        edited_subject: str | None = None,
        edited_body: str | None = None,
        set_subject: bool = False,
        set_body: bool = False,
    ) -> ResponseDraft:
        """Edit draft subject/body while preserving the original AI-generated draft verbatim."""
        _require_human_actor(ctx)
        if not set_subject and not set_body:
            raise DomainValidationError(
                "At least one of edited_subject or edited_body is required."
            )
        if set_body and (edited_body is None or not edited_body.strip()):
            raise DomainValidationError("edited_body cannot be empty.")

        clean_subject = edited_subject.strip() if edited_subject is not None else None
        clean_body = edited_body if edited_body is not None else None
        now = utc_now()

        async with self._uow_factory() as uow:
            existing = await uow.response_drafts.get_by_id(
                tenant_id=ctx.tenant_id, draft_id=draft_id
            )
            if existing is None:
                raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
            if existing.status not in _EDITABLE_STATUSES:
                raise DomainValidationError(
                    f"Cannot edit ResponseDraft in status '{existing.status}'."
                )

            updated = await uow.response_drafts.update_edits(
                tenant_id=ctx.tenant_id,
                draft_id=draft_id,
                edited_subject=clean_subject,
                edited_body=clean_body,
                set_subject=set_subject,
                set_body=set_body,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(editor_user_id),
                event_type="response_draft.edited",
                resource_type="response_draft",
                resource_id=str(updated.id),
                details={
                    "conversation_id": str(updated.conversation_id),
                    "subject_edited": set_subject,
                    "body_edited": set_body,
                    "status": str(updated.status),
                },
                occurred_at=now,
            )
            return updated

    async def approve_draft(
        self,
        ctx: TenantContext,
        *,
        draft_id: UUID,
        reviewer_user_id: UUID,
        edited_subject: str | None = None,
        edited_body: str | None = None,
    ) -> ResponseDraft:
        """Approve a pending draft (optionally applying edits) without queueing send."""
        _require_human_actor(ctx)
        if edited_body is not None and not edited_body.strip():
            raise DomainValidationError("edited_body cannot be empty.")

        clean_subject = edited_subject.strip() if edited_subject is not None else None
        now = utc_now()

        async with self._uow_factory() as uow:
            existing = await uow.response_drafts.get_by_id(
                tenant_id=ctx.tenant_id, draft_id=draft_id
            )
            if existing is None:
                raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
            if existing.status not in _APPROVABLE_STATUSES:
                raise DomainValidationError("ResponseDraft is not awaiting approval.")

            updated = await uow.response_drafts.update_review(
                tenant_id=ctx.tenant_id,
                draft_id=draft_id,
                status=ResponseDraftStatus.APPROVED,
                reviewed_by_user_id=reviewer_user_id,
                edited_body=edited_body,
                rejection_reason=None,
                reviewed_at=now,
                edited_subject=clean_subject,
                set_edited_subject=edited_subject is not None,
                set_edited_body=edited_body is not None,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(reviewer_user_id),
                event_type="response_draft.approved",
                resource_type="response_draft",
                resource_id=str(updated.id),
                details={
                    "conversation_id": str(updated.conversation_id),
                    "edited_subject": edited_subject is not None
                    or existing.edited_subject is not None,
                    "edited_body": edited_body is not None or existing.edited_body is not None,
                    "reviewer_user_id": str(reviewer_user_id),
                },
                occurred_at=now,
            )
            return updated

    async def reject_draft(
        self,
        ctx: TenantContext,
        *,
        draft_id: UUID,
        reviewer_user_id: UUID,
        rejection_reason: str,
    ) -> ResponseDraft:
        """Reject a draft with reason and return conversation to open human handling."""
        _require_human_actor(ctx)
        cleaned_reason = rejection_reason.strip()
        if not cleaned_reason:
            raise DomainValidationError("rejection_reason is required when rejecting a draft.")

        now = utc_now()
        async with self._uow_factory() as uow:
            existing = await uow.response_drafts.get_by_id(
                tenant_id=ctx.tenant_id, draft_id=draft_id
            )
            if existing is None:
                raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
            if existing.status not in _REJECTABLE_STATUSES:
                raise DomainValidationError(
                    f"Cannot reject ResponseDraft in status '{existing.status}'."
                )

            updated = await uow.response_drafts.update_review(
                tenant_id=ctx.tenant_id,
                draft_id=draft_id,
                status=ResponseDraftStatus.REJECTED,
                reviewed_by_user_id=reviewer_user_id,
                edited_body=existing.edited_body,
                rejection_reason=cleaned_reason[:1000],
                reviewed_at=now,
                edited_subject=existing.edited_subject,
            )
            await uow.conversations.update_activity(
                tenant_id=ctx.tenant_id,
                conversation_id=updated.conversation_id,
                last_message_at=now,
                status=ConversationStatus.OPEN,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(reviewer_user_id),
                event_type="response_draft.rejected",
                resource_type="response_draft",
                resource_id=str(updated.id),
                details={
                    "conversation_id": str(updated.conversation_id),
                    "rejection_reason": cleaned_reason[:200],
                    "reviewer_user_id": str(reviewer_user_id),
                },
                occurred_at=now,
            )
            return updated

    async def send_draft(
        self,
        ctx: TenantContext,
        *,
        draft_id: UUID,
        sender_user_id: UUID,
    ) -> tuple[ResponseDraft, OutboundDelivery]:
        """Queue an approved draft for transactional outbox outbound delivery."""
        _require_human_actor(ctx)
        now = utc_now()
        async with self._uow_factory() as uow:
            existing = await uow.response_drafts.get_by_id(
                tenant_id=ctx.tenant_id, draft_id=draft_id
            )
            if existing is None:
                raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
            if existing.status in _ALREADY_QUEUED_OR_SENT_STATUSES:
                raise IdempotencyConflictError(
                    f"ResponseDraft '{draft_id}' has already been queued or sent."
                )
            if existing.status not in _SENDABLE_STATUSES:
                raise DomainValidationError(
                    "Only approved response drafts can enter the outbound send queue."
                )

            idempotency_key = f"draft:{existing.id}"
            existing_delivery = await uow.outbound_deliveries.get_by_idempotency_key(
                tenant_id=ctx.tenant_id,
                idempotency_key=idempotency_key,
            )
            if existing_delivery is not None:
                raise IdempotencyConflictError(
                    f"OutboundDelivery already exists for ResponseDraft '{draft_id}'."
                )

            conv = await uow.conversations.get_by_id(
                tenant_id=ctx.tenant_id,
                conversation_id=existing.conversation_id,
            )
            if conv is None:
                raise ResourceNotFoundError("Conversation not found in tenant scope.")

            queued_draft = await uow.response_drafts.update_status(
                tenant_id=ctx.tenant_id,
                draft_id=existing.id,
                status=ResponseDraftStatus.QUEUED,
            )
            delivery = await uow.outbound_deliveries.create(
                tenant_id=ctx.tenant_id,
                conversation_id=conv.id,
                message_id=None,
                response_draft_id=queued_draft.id,
                channel=conv.channel,
                channel_account_id=conv.channel_account_id,
                idempotency_key=idempotency_key,
                subject=queued_draft.effective_subject,
                body_text=queued_draft.effective_body,
                status=OutboundDeliveryStatus.QUEUED,
            )
            await uow.outbox.enqueue(
                tenant_id=ctx.tenant_id,
                event_type="delivery.dispatch_requested",
                aggregate_type="outbound_delivery",
                aggregate_id=delivery.id,
                payload={
                    "draft_id": str(queued_draft.id),
                    "delivery_id": str(delivery.id),
                    "conversation_id": str(conv.id),
                },
                available_at=now,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(sender_user_id),
                event_type="response_draft.queued",
                resource_type="response_draft",
                resource_id=str(queued_draft.id),
                details={
                    "delivery_id": str(delivery.id),
                    "idempotency_key": idempotency_key,
                    "conversation_id": str(conv.id),
                    "sender_user_id": str(sender_user_id),
                },
                occurred_at=now,
            )
            return queued_draft, delivery
