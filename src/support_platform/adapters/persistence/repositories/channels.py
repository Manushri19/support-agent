"""ChannelAccount and EmailAccount SQLAlchemy repositories."""

from __future__ import annotations

from datetime import datetime, timedelta
from uuid import UUID

from pydantic import JsonValue
from sqlalchemy import asc, desc, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.channels import (
    ChannelAccountModel,
    ChannelSyncCursorModel,
    EmailAccountModel,
    OutboundDeliveryModel,
)
from support_platform.core.domain.entities import (
    ChannelAccount,
    ChannelSyncCursor,
    EmailAccount,
    OutboundDelivery,
)
from support_platform.core.domain.enums import (
    AccountStatus,
    ChannelType,
    OutboundDeliveryStatus,
)
from support_platform.shared.errors import IdempotencyConflictError, ResourceNotFoundError


class SqlAlchemyChannelAccountRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        channel: ChannelType,
        display_name: str,
        external_account_ref: str,
        status: AccountStatus = AccountStatus.ACTIVE,
    ) -> ChannelAccount:
        row = ChannelAccountModel(
            tenant_id=tenant_id,
            channel=channel,
            display_name=display_name,
            external_account_ref=external_account_ref.strip().lower(),
            status=status,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                "Channel account external reference is already registered."
            ) from exc
        return ChannelAccount.model_validate(row)

    async def get_by_id(self, *, tenant_id: UUID, account_id: UUID) -> ChannelAccount | None:
        stmt = select(ChannelAccountModel).where(
            ChannelAccountModel.tenant_id == tenant_id,
            ChannelAccountModel.id == account_id,
        )
        row = await self._session.scalar(stmt)
        return ChannelAccount.model_validate(row) if row is not None else None

    async def list_by_tenant(
        self, tenant_id: UUID, *, channel: ChannelType | None = None
    ) -> list[ChannelAccount]:
        stmt = select(ChannelAccountModel).where(ChannelAccountModel.tenant_id == tenant_id)
        if channel is not None:
            stmt = stmt.where(ChannelAccountModel.channel == channel)
        rows = (await self._session.scalars(stmt)).all()
        return [ChannelAccount.model_validate(r) for r in rows]

    async def get_by_external_ref(
        self, *, channel: ChannelType, external_account_ref: str
    ) -> ChannelAccount | None:
        stmt = select(ChannelAccountModel).where(
            ChannelAccountModel.channel == channel,
            ChannelAccountModel.external_account_ref == external_account_ref.strip().lower(),
        )
        row = await self._session.scalar(stmt)
        return ChannelAccount.model_validate(row) if row is not None else None


class SqlAlchemyEmailAccountRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        channel_account_id: UUID,
        provider: str,
        email_address: str,
        configuration_reference: str,
        status: AccountStatus = AccountStatus.ACTIVE,
    ) -> EmailAccount:
        row = EmailAccountModel(
            tenant_id=tenant_id,
            channel_account_id=channel_account_id,
            provider=provider,
            email_address=email_address.strip().lower(),
            configuration_reference=configuration_reference,
            status=status,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                "Email account already exists for this tenant or channel account."
            ) from exc
        return EmailAccount.model_validate(row)

    async def get_by_id(self, *, tenant_id: UUID, email_account_id: UUID) -> EmailAccount | None:
        stmt = select(EmailAccountModel).where(
            EmailAccountModel.tenant_id == tenant_id,
            EmailAccountModel.id == email_account_id,
        )
        row = await self._session.scalar(stmt)
        return EmailAccount.model_validate(row) if row is not None else None

    async def list_by_tenant(self, tenant_id: UUID) -> list[EmailAccount]:
        stmt = select(EmailAccountModel).where(EmailAccountModel.tenant_id == tenant_id)
        rows = (await self._session.scalars(stmt)).all()
        return [EmailAccount.model_validate(r) for r in rows]

    async def list_active(self) -> list[EmailAccount]:
        stmt = select(EmailAccountModel).where(EmailAccountModel.status == AccountStatus.ACTIVE)
        rows = (await self._session.scalars(stmt)).all()
        return [EmailAccount.model_validate(r) for r in rows]


class SqlAlchemyChannelSyncCursorRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_or_create(
        self,
        *,
        tenant_id: UUID,
        channel_account_id: UUID,
        channel: ChannelType,
        mailbox_name: str = "INBOX",
    ) -> ChannelSyncCursor:
        stmt = select(ChannelSyncCursorModel).where(
            ChannelSyncCursorModel.tenant_id == tenant_id,
            ChannelSyncCursorModel.channel_account_id == channel_account_id,
            ChannelSyncCursorModel.mailbox_name == mailbox_name,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            row = ChannelSyncCursorModel(
                tenant_id=tenant_id,
                channel_account_id=channel_account_id,
                channel=channel,
                mailbox_name=mailbox_name,
                last_uid=0,
            )
            self._session.add(row)
            await self._session.flush()
        return ChannelSyncCursor.model_validate(row)

    async def update_cursor(
        self,
        *,
        tenant_id: UUID,
        cursor_id: UUID,
        uid_validity: int | None,
        last_uid: int,
        cursor_token: str | None,
        last_synced_at: datetime,
        last_error: str | None = None,
    ) -> ChannelSyncCursor:
        stmt = select(ChannelSyncCursorModel).where(
            ChannelSyncCursorModel.tenant_id == tenant_id,
            ChannelSyncCursorModel.id == cursor_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Sync cursor not found in tenant scope.")
        row.uid_validity = uid_validity
        row.last_uid = last_uid
        row.cursor_token = cursor_token
        row.last_synced_at = last_synced_at
        row.last_error = last_error
        await self._session.flush()
        return ChannelSyncCursor.model_validate(row)


def _to_outbound_delivery(row: OutboundDeliveryModel) -> OutboundDelivery:
    return OutboundDelivery(
        id=row.id,
        tenant_id=row.tenant_id,
        conversation_id=row.conversation_id,
        message_id=row.message_id,
        response_draft_id=row.response_draft_id,
        channel=row.channel,
        channel_account_id=row.channel_account_id,
        idempotency_key=row.idempotency_key,
        subject=row.subject,
        body_text=row.body_text,
        body_html=row.body_html,
        status=row.status,
        attempt_count=row.attempt_count,
        next_retry_at=row.next_retry_at,
        provider_message_id=row.provider_message_id,
        provider_response_metadata=row.provider_response_metadata_json,
        last_error=row.last_error,
        sent_at=row.sent_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class SqlAlchemyOutboundDeliveryRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        conversation_id: UUID,
        message_id: UUID | None,
        response_draft_id: UUID | None,
        channel: ChannelType,
        channel_account_id: UUID,
        idempotency_key: str,
        subject: str | None = None,
        body_text: str = "",
        body_html: str | None = None,
        status: OutboundDeliveryStatus = OutboundDeliveryStatus.QUEUED,
    ) -> OutboundDelivery:
        row = OutboundDeliveryModel(
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            message_id=message_id,
            response_draft_id=response_draft_id,
            channel=channel,
            channel_account_id=channel_account_id,
            idempotency_key=idempotency_key,
            subject=subject,
            body_text=body_text,
            body_html=body_html,
            status=status,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                f"Outbound delivery with idempotency_key '{idempotency_key}' already exists."
            ) from exc
        return _to_outbound_delivery(row)

    async def get_by_id(self, *, tenant_id: UUID, delivery_id: UUID) -> OutboundDelivery | None:
        stmt = select(OutboundDeliveryModel).where(
            OutboundDeliveryModel.tenant_id == tenant_id,
            OutboundDeliveryModel.id == delivery_id,
        )
        row = await self._session.scalar(stmt)
        return _to_outbound_delivery(row) if row is not None else None

    async def get_by_idempotency_key(
        self, *, tenant_id: UUID, idempotency_key: str
    ) -> OutboundDelivery | None:
        stmt = select(OutboundDeliveryModel).where(
            OutboundDeliveryModel.tenant_id == tenant_id,
            OutboundDeliveryModel.idempotency_key == idempotency_key,
        )
        row = await self._session.scalar(stmt)
        return _to_outbound_delivery(row) if row is not None else None

    async def claim_for_sending(
        self,
        *,
        tenant_id: UUID,
        delivery_id: UUID,
        now: datetime,
        stale_after_seconds: int = 120,
        ignore_retry_window: bool = False,
    ) -> OutboundDelivery | None:
        """Atomically transition queued/due-retry/stale-sending delivery to SENDING."""
        stale_before = now - timedelta(seconds=stale_after_seconds)
        failed_condition = (
            OutboundDeliveryModel.status == OutboundDeliveryStatus.FAILED
        ) & OutboundDeliveryModel.next_retry_at.is_not(None)
        if not ignore_retry_window:
            failed_condition = failed_condition & (OutboundDeliveryModel.next_retry_at <= now)

        claim_stmt = (
            update(OutboundDeliveryModel)
            .where(
                OutboundDeliveryModel.tenant_id == tenant_id,
                OutboundDeliveryModel.id == delivery_id,
                or_(
                    OutboundDeliveryModel.status == OutboundDeliveryStatus.QUEUED,
                    failed_condition,
                    (
                        (OutboundDeliveryModel.status == OutboundDeliveryStatus.SENDING)
                        & (OutboundDeliveryModel.updated_at <= stale_before)
                    ),
                ),
            )
            .values(
                status=OutboundDeliveryStatus.SENDING,
                attempt_count=OutboundDeliveryModel.attempt_count + 1,
                updated_at=now,
            )
            .returning(OutboundDeliveryModel.id)
        )
        claimed_id = await self._session.scalar(claim_stmt)
        if claimed_id is None:
            return None
        row = await self._session.scalar(
            select(OutboundDeliveryModel).where(
                OutboundDeliveryModel.tenant_id == tenant_id,
                OutboundDeliveryModel.id == delivery_id,
            )
        )
        if row is None:
            return None
        await self._session.refresh(row)
        return _to_outbound_delivery(row)

    async def mark_sending(self, *, tenant_id: UUID, delivery_id: UUID) -> OutboundDelivery:
        stmt = select(OutboundDeliveryModel).where(
            OutboundDeliveryModel.tenant_id == tenant_id,
            OutboundDeliveryModel.id == delivery_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Outbound delivery not found in tenant scope.")
        row.status = OutboundDeliveryStatus.SENDING
        row.attempt_count += 1
        await self._session.flush()
        return _to_outbound_delivery(row)

    async def mark_sent(
        self,
        *,
        tenant_id: UUID,
        delivery_id: UUID,
        provider_message_id: str | None,
        sent_at: datetime,
        message_id: UUID | None = None,
        provider_response_metadata: dict[str, JsonValue] | None = None,
    ) -> OutboundDelivery:
        stmt = select(OutboundDeliveryModel).where(
            OutboundDeliveryModel.tenant_id == tenant_id,
            OutboundDeliveryModel.id == delivery_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Outbound delivery not found in tenant scope.")
        if row.status == OutboundDeliveryStatus.SENT:
            return _to_outbound_delivery(row)
        row.status = OutboundDeliveryStatus.SENT
        row.provider_message_id = provider_message_id
        if message_id is not None:
            row.message_id = message_id
        if provider_response_metadata is not None:
            row.provider_response_metadata_json = dict(provider_response_metadata)
        row.sent_at = sent_at
        row.last_error = None
        row.next_retry_at = None
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                f"Outbound delivery '{delivery_id}' conflicts with an existing sent message."
            ) from exc
        return _to_outbound_delivery(row)

    async def mark_failed(
        self,
        *,
        tenant_id: UUID,
        delivery_id: UUID,
        error_message: str,
        next_retry_at: datetime | None = None,
        provider_response_metadata: dict[str, JsonValue] | None = None,
    ) -> OutboundDelivery:
        stmt = select(OutboundDeliveryModel).where(
            OutboundDeliveryModel.tenant_id == tenant_id,
            OutboundDeliveryModel.id == delivery_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Outbound delivery not found in tenant scope.")
        row.status = OutboundDeliveryStatus.FAILED
        row.last_error = error_message[:1024]
        row.next_retry_at = next_retry_at
        if provider_response_metadata is not None:
            row.provider_response_metadata_json = dict(provider_response_metadata)
        await self._session.flush()
        return _to_outbound_delivery(row)

    async def list_by_tenant(
        self,
        *,
        tenant_id: UUID,
        status: OutboundDeliveryStatus | None = None,
        conversation_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[OutboundDelivery]:
        stmt = select(OutboundDeliveryModel).where(OutboundDeliveryModel.tenant_id == tenant_id)
        if status is not None:
            stmt = stmt.where(OutboundDeliveryModel.status == status)
        if conversation_id is not None:
            stmt = stmt.where(OutboundDeliveryModel.conversation_id == conversation_id)
        stmt = stmt.order_by(desc(OutboundDeliveryModel.created_at)).limit(limit).offset(offset)
        rows = (await self._session.scalars(stmt)).all()
        return [_to_outbound_delivery(r) for r in rows]

    async def list_pending(
        self,
        *,
        now: datetime,
        limit: int = 50,
        stale_after_seconds: int = 120,
    ) -> list[OutboundDelivery]:
        stale_before = now - timedelta(seconds=stale_after_seconds)
        stmt = (
            select(OutboundDeliveryModel)
            .where(
                or_(
                    OutboundDeliveryModel.status == OutboundDeliveryStatus.QUEUED,
                    (
                        (OutboundDeliveryModel.status == OutboundDeliveryStatus.FAILED)
                        & OutboundDeliveryModel.next_retry_at.is_not(None)
                        & (OutboundDeliveryModel.next_retry_at <= now)
                    ),
                    (
                        (OutboundDeliveryModel.status == OutboundDeliveryStatus.SENDING)
                        & (OutboundDeliveryModel.updated_at <= stale_before)
                    ),
                )
            )
            .order_by(asc(OutboundDeliveryModel.created_at))
            .limit(limit)
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_outbound_delivery(r) for r in rows]
