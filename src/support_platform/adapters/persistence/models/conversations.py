"""Channel-agnostic Conversation, Message, and Attachment SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    default_json_dict,
    default_json_list,
    str_enum_type,
)
from support_platform.adapters.persistence.types import JSONBType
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

if TYPE_CHECKING:
    from support_platform.adapters.persistence.models.agent import AgentRunModel, ResponseDraftModel
    from support_platform.adapters.persistence.models.customers import CustomerModel


class ConversationModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Channel-agnostic customer support conversation thread."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_tenant_status_updated", "tenant_id", "status", "updated_at"),
        Index(
            "ix_conversations_tenant_assigned_status",
            "tenant_id",
            "assigned_user_id",
            "status",
            "updated_at",
        ),
        Index("ix_conversations_tenant_priority_status", "tenant_id", "priority", "status"),
        Index(
            "ix_conversations_tenant_channel_thread",
            "tenant_id",
            "channel",
            "external_thread_key",
        ),
        Index("ix_conversations_tenant_last_message", "tenant_id", "last_message_at"),
    )

    channel: Mapped[ChannelType] = mapped_column(
        str_enum_type(ChannelType, constraint_name="conversation_channel"),
        nullable=False,
    )
    channel_account_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("channel_accounts.id", ondelete="RESTRICT"),
        nullable=False,
    )
    customer_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
    )
    assigned_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    subject: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[ConversationStatus] = mapped_column(
        str_enum_type(ConversationStatus, constraint_name="conversation_status"),
        nullable=False,
        default=ConversationStatus.OPEN,
    )
    priority: Mapped[ConversationPriority] = mapped_column(
        str_enum_type(ConversationPriority, constraint_name="conversation_priority"),
        nullable=False,
        default=ConversationPriority.NORMAL,
    )
    external_thread_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    last_message_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    customer: Mapped[CustomerModel] = relationship(back_populates="conversations")
    messages: Mapped[list[MessageModel]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageModel.occurred_at",
    )
    agent_runs: Mapped[list[AgentRunModel]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )
    response_drafts: Mapped[list[ResponseDraftModel]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )


class MessageModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Channel-agnostic message with structured threading and delivery columns."""

    __tablename__ = "messages"
    __table_args__ = (
        Index(
            "uq_messages_tenant_channel_inbound_external_id",
            "tenant_id",
            "channel",
            "external_id",
            unique=True,
            postgresql_where=text("direction = 'inbound' AND external_id IS NOT NULL"),
            sqlite_where=text("direction = 'inbound' AND external_id IS NOT NULL"),
        ),
        Index(
            "ix_messages_tenant_conversation_occurred",
            "tenant_id",
            "conversation_id",
            "occurred_at",
        ),
        Index("ix_messages_tenant_channel_thread_key", "tenant_id", "channel", "thread_key"),
    )

    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel: Mapped[ChannelType] = mapped_column(
        str_enum_type(ChannelType, constraint_name="message_channel"),
        nullable=False,
    )
    direction: Mapped[MessageDirection] = mapped_column(
        str_enum_type(MessageDirection, constraint_name="message_direction"),
        nullable=False,
    )
    message_type: Mapped[MessageType] = mapped_column(
        str_enum_type(MessageType, constraint_name="message_type"),
        nullable=False,
        default=MessageType.TEXT,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    external_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    sender_role: Mapped[ParticipantRole] = mapped_column(
        str_enum_type(ParticipantRole, constraint_name="message_sender_role"),
        nullable=False,
    )
    sender_identifier: Mapped[str] = mapped_column(String(512), nullable=False)
    sender_display_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    recipients_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_list,
    )
    thread_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    parent_external_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    root_external_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    delivery_status: Mapped[DeliveryStatus] = mapped_column(
        str_enum_type(DeliveryStatus, constraint_name="message_delivery_status"),
        nullable=False,
        default=DeliveryStatus.RECEIVED,
    )
    channel_attributes_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    conversation: Mapped[ConversationModel] = relationship(back_populates="messages")
    attachments: Mapped[list[AttachmentModel]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
    )


class AttachmentModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Attachment metadata pointing to object storage (binary bytes never stored in DB)."""

    __tablename__ = "attachments"
    __table_args__ = (Index("ix_attachments_tenant_message", "tenant_id", "message_id"),)

    message_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    checksum_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    external_media_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    scan_status: Mapped[AttachmentScanStatus] = mapped_column(
        str_enum_type(AttachmentScanStatus, constraint_name="attachment_scan_status"),
        nullable=False,
        default=AttachmentScanStatus.PENDING,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )

    message: Mapped[MessageModel] = relationship(back_populates="attachments")
