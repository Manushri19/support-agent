"""Conversation, Message, and Attachment SQLAlchemy repositories."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import JsonValue
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.conversations import (
    AttachmentModel,
    ConversationModel,
    MessageModel,
)
from support_platform.core.domain.entities import (
    AttachmentRecord,
    Conversation,
    MessageRecord,
)
from support_platform.core.domain.enums import (
    AttachmentScanStatus,
    ChannelType,
    ConversationPriority,
    ConversationStatus,
    DeliveryStatus,
    MessageDirection,
    MessageType,
    ParticipantRole,
)
from support_platform.shared.errors import (
    DuplicateExternalMessageError,
    ResourceNotFoundError,
)


def _to_message(row: MessageModel) -> MessageRecord:
    return MessageRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        conversation_id=row.conversation_id,
        channel=row.channel,
        direction=row.direction,
        message_type=row.message_type,
        content=row.content,
        external_id=row.external_id,
        sender_role=row.sender_role,
        sender_identifier=row.sender_identifier,
        sender_display_name=row.sender_display_name,
        recipients=row.recipients_json,
        thread_key=row.thread_key,
        parent_external_id=row.parent_external_id,
        root_external_id=row.root_external_id,
        delivery_status=row.delivery_status,
        channel_attributes=row.channel_attributes_json,
        occurred_at=row.occurred_at,
        received_at=row.received_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_attachment(row: AttachmentModel) -> AttachmentRecord:
    return AttachmentRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        message_id=row.message_id,
        filename=row.filename,
        mime_type=row.mime_type,
        size_bytes=row.size_bytes,
        storage_key=row.storage_key,
        checksum_sha256=row.checksum_sha256,
        external_media_id=row.external_media_id,
        scan_status=row.scan_status,
        metadata=row.metadata_json,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class SqlAlchemyConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        channel: ChannelType,
        channel_account_id: UUID,
        customer_id: UUID,
        subject: str | None,
        status: ConversationStatus,
        priority: ConversationPriority,
        external_thread_key: str | None,
        last_message_at: datetime,
        assigned_user_id: UUID | None = None,
    ) -> Conversation:
        row = ConversationModel(
            tenant_id=tenant_id,
            channel=channel,
            channel_account_id=channel_account_id,
            customer_id=customer_id,
            assigned_user_id=assigned_user_id,
            subject=subject,
            status=status,
            priority=priority,
            external_thread_key=external_thread_key,
            last_message_at=last_message_at,
        )
        self._session.add(row)
        await self._session.flush()
        return Conversation.model_validate(row)

    async def get_by_id(self, *, tenant_id: UUID, conversation_id: UUID) -> Conversation | None:
        stmt = select(ConversationModel).where(
            ConversationModel.tenant_id == tenant_id,
            ConversationModel.id == conversation_id,
        )
        row = await self._session.scalar(stmt)
        return Conversation.model_validate(row) if row is not None else None

    async def get_by_thread_key(
        self, *, tenant_id: UUID, channel: ChannelType, external_thread_key: str
    ) -> Conversation | None:
        stmt = select(ConversationModel).where(
            ConversationModel.tenant_id == tenant_id,
            ConversationModel.channel == channel,
            ConversationModel.external_thread_key == external_thread_key,
        )
        row = await self._session.scalar(stmt)
        return Conversation.model_validate(row) if row is not None else None

    async def list_inbox(
        self,
        *,
        tenant_id: UUID,
        status: ConversationStatus | None = None,
        priority: ConversationPriority | None = None,
        assigned_user_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        stmt = select(ConversationModel).where(ConversationModel.tenant_id == tenant_id)
        if status is not None:
            stmt = stmt.where(ConversationModel.status == status)
        if priority is not None:
            stmt = stmt.where(ConversationModel.priority == priority)
        if assigned_user_id is not None:
            stmt = stmt.where(ConversationModel.assigned_user_id == assigned_user_id)
        stmt = stmt.order_by(desc(ConversationModel.updated_at)).limit(limit).offset(offset)
        rows = (await self._session.scalars(stmt)).all()
        return [Conversation.model_validate(r) for r in rows]

    async def update_activity(
        self,
        *,
        tenant_id: UUID,
        conversation_id: UUID,
        last_message_at: datetime,
        status: ConversationStatus | None = None,
        assigned_user_id: UUID | None = None,
    ) -> Conversation:
        stmt = select(ConversationModel).where(
            ConversationModel.tenant_id == tenant_id,
            ConversationModel.id == conversation_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Conversation not found in tenant scope.")
        row.last_message_at = last_message_at
        if status is not None:
            row.status = status
        if assigned_user_id is not None:
            row.assigned_user_id = assigned_user_id
        await self._session.flush()
        return Conversation.model_validate(row)


class SqlAlchemyMessageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        conversation_id: UUID,
        channel: ChannelType,
        direction: MessageDirection,
        message_type: MessageType,
        content: str,
        external_id: str | None,
        sender_role: ParticipantRole,
        sender_identifier: str,
        sender_display_name: str | None,
        recipients: list[dict[str, JsonValue]],
        thread_key: str | None,
        parent_external_id: str | None,
        root_external_id: str | None,
        delivery_status: DeliveryStatus,
        channel_attributes: dict[str, JsonValue] | None,
        occurred_at: datetime,
        received_at: datetime,
    ) -> MessageRecord:
        row = MessageModel(
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            channel=channel,
            direction=direction,
            message_type=message_type,
            content=content,
            external_id=external_id,
            sender_role=sender_role,
            sender_identifier=sender_identifier,
            sender_display_name=sender_display_name,
            recipients_json=list(recipients),
            thread_key=thread_key,
            parent_external_id=parent_external_id,
            root_external_id=root_external_id,
            delivery_status=delivery_status,
            channel_attributes_json=dict(channel_attributes) if channel_attributes else {},
            occurred_at=occurred_at,
            received_at=received_at,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise DuplicateExternalMessageError(
                f"Duplicate inbound external message ID '{external_id}' for channel '{channel}'."
            ) from exc
        return _to_message(row)

    async def get_by_id(self, *, tenant_id: UUID, message_id: UUID) -> MessageRecord | None:
        stmt = select(MessageModel).where(
            MessageModel.tenant_id == tenant_id,
            MessageModel.id == message_id,
        )
        row = await self._session.scalar(stmt)
        return _to_message(row) if row is not None else None

    async def get_inbound_by_external_id(
        self, *, tenant_id: UUID, channel: ChannelType, external_id: str
    ) -> MessageRecord | None:
        stmt = select(MessageModel).where(
            MessageModel.tenant_id == tenant_id,
            MessageModel.channel == channel,
            MessageModel.direction == MessageDirection.INBOUND,
            MessageModel.external_id == external_id,
        )
        row = await self._session.scalar(stmt)
        return _to_message(row) if row is not None else None

    async def find_conversation_id_by_external_ids(
        self, *, tenant_id: UUID, channel: ChannelType, external_ids: list[str]
    ) -> UUID | None:
        cleaned = [eid for eid in external_ids if eid]
        if not cleaned:
            return None
        stmt = (
            select(MessageModel.conversation_id)
            .where(
                MessageModel.tenant_id == tenant_id,
                MessageModel.channel == channel,
                MessageModel.external_id.in_(cleaned),
            )
            .limit(1)
        )
        result: UUID | None = await self._session.scalar(stmt)
        return result

    async def list_by_conversation(
        self, *, tenant_id: UUID, conversation_id: UUID
    ) -> list[MessageRecord]:
        stmt = (
            select(MessageModel)
            .where(
                MessageModel.tenant_id == tenant_id,
                MessageModel.conversation_id == conversation_id,
            )
            .order_by(MessageModel.occurred_at.asc())
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_message(r) for r in rows]

    async def add_attachment(
        self,
        *,
        tenant_id: UUID,
        message_id: UUID,
        filename: str,
        mime_type: str,
        size_bytes: int,
        storage_key: str,
        checksum_sha256: str,
        external_media_id: str | None = None,
        scan_status: AttachmentScanStatus = AttachmentScanStatus.PENDING,
        metadata: dict[str, JsonValue] | None = None,
    ) -> AttachmentRecord:
        row = AttachmentModel(
            tenant_id=tenant_id,
            message_id=message_id,
            filename=filename,
            mime_type=mime_type,
            size_bytes=size_bytes,
            storage_key=storage_key,
            checksum_sha256=checksum_sha256,
            external_media_id=external_media_id,
            scan_status=scan_status,
            metadata_json=dict(metadata) if metadata else {},
        )
        self._session.add(row)
        await self._session.flush()
        return _to_attachment(row)

    async def list_attachments(
        self, *, tenant_id: UUID, message_id: UUID
    ) -> list[AttachmentRecord]:
        stmt = select(AttachmentModel).where(
            AttachmentModel.tenant_id == tenant_id,
            AttachmentModel.message_id == message_id,
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_attachment(r) for r in rows]

    async def update_delivery_status(
        self,
        *,
        tenant_id: UUID,
        message_id: UUID,
        delivery_status: DeliveryStatus,
        external_id: str | None = None,
    ) -> MessageRecord:
        stmt = select(MessageModel).where(
            MessageModel.tenant_id == tenant_id,
            MessageModel.id == message_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Message not found in tenant scope.")
        row.delivery_status = delivery_status
        if external_id is not None:
            row.external_id = external_id
        await self._session.flush()
        return _to_message(row)
