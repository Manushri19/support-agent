"""ChannelAccount and EmailAccount SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    default_json_dict,
    str_enum_type,
)
from support_platform.adapters.persistence.types import JSONBType
from support_platform.core.domain.enums import (
    AccountStatus,
    ChannelType,
    OutboundDeliveryStatus,
)

if TYPE_CHECKING:
    from support_platform.adapters.persistence.models.tenancy import TenantModel


class ChannelAccountModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Channel-agnostic account binding used for inbound tenant resolution."""

    __tablename__ = "channel_accounts"
    __table_args__ = (
        UniqueConstraint(
            "channel",
            "external_account_ref",
            name="uq_channel_accounts_channel_external_ref",
        ),
        Index("ix_channel_accounts_tenant_channel", "tenant_id", "channel"),
    )

    channel: Mapped[ChannelType] = mapped_column(
        str_enum_type(ChannelType, constraint_name="channel_account_channel"),
        nullable=False,
    )
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    external_account_ref: Mapped[str] = mapped_column(String(320), nullable=False)
    status: Mapped[AccountStatus] = mapped_column(
        str_enum_type(AccountStatus, constraint_name="channel_account_status"),
        nullable=False,
        default=AccountStatus.ACTIVE,
    )

    tenant: Mapped[TenantModel] = relationship(back_populates="channel_accounts")
    email_account: Mapped[EmailAccountModel | None] = relationship(
        back_populates="channel_account",
        uselist=False,
        cascade="all, delete-orphan",
    )


class EmailAccountModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Email-specific provider configuration reference (no plaintext secrets)."""

    __tablename__ = "email_accounts"
    __table_args__ = (
        UniqueConstraint("channel_account_id", name="uq_email_accounts_channel_account_id"),
        UniqueConstraint("tenant_id", "email_address", name="uq_email_accounts_tenant_email"),
        Index("ix_email_accounts_tenant_provider", "tenant_id", "provider"),
    )

    channel_account_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("channel_accounts.id", ondelete="CASCADE"),
        nullable=False,
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    email_address: Mapped[str] = mapped_column(String(320), nullable=False)
    configuration_reference: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[AccountStatus] = mapped_column(
        str_enum_type(AccountStatus, constraint_name="email_account_status"),
        nullable=False,
        default=AccountStatus.ACTIVE,
    )

    tenant: Mapped[TenantModel] = relationship(back_populates="email_accounts")
    channel_account: Mapped[ChannelAccountModel] = relationship(back_populates="email_account")


class ChannelSyncCursorModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Persisted incremental sync cursor (UID/UIDVALIDITY for IMAP, opaque cursor otherwise)."""

    __tablename__ = "channel_sync_cursors"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "channel_account_id",
            "mailbox_name",
            name="uq_channel_sync_cursors_account_mailbox",
        ),
        Index("ix_channel_sync_cursors_tenant_channel", "tenant_id", "channel"),
    )

    channel_account_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("channel_accounts.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel: Mapped[ChannelType] = mapped_column(
        str_enum_type(ChannelType, constraint_name="sync_cursor_channel"),
        nullable=False,
    )
    mailbox_name: Mapped[str] = mapped_column(String(255), nullable=False, default="INBOX")
    uid_validity: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    last_uid: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    cursor_token: Mapped[str | None] = mapped_column(String(512), nullable=True)
    last_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)


class OutboundDeliveryModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Tracks outbound delivery lifecycle (queued -> sending -> sent | failed)."""

    __tablename__ = "outbound_deliveries"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "idempotency_key",
            name="uq_outbound_deliveries_tenant_idempotency_key",
        ),
        Index(
            "uq_outbound_deliveries_tenant_response_draft",
            "tenant_id",
            "response_draft_id",
            unique=True,
            postgresql_where=text("response_draft_id IS NOT NULL"),
            sqlite_where=text("response_draft_id IS NOT NULL"),
        ),
        Index(
            "uq_outbound_deliveries_tenant_message_id",
            "tenant_id",
            "message_id",
            unique=True,
            postgresql_where=text("message_id IS NOT NULL"),
            sqlite_where=text("message_id IS NOT NULL"),
        ),
        Index("ix_outbound_deliveries_status_retry", "status", "next_retry_at"),
        Index("ix_outbound_deliveries_tenant_conversation", "tenant_id", "conversation_id"),
    )

    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    response_draft_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("response_drafts.id", ondelete="SET NULL"),
        nullable=True,
    )
    channel: Mapped[ChannelType] = mapped_column(
        str_enum_type(ChannelType, constraint_name="outbound_delivery_channel"),
        nullable=False,
    )
    channel_account_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("channel_accounts.id", ondelete="RESTRICT"),
        nullable=False,
    )
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    subject: Mapped[str | None] = mapped_column(String(300), nullable=True)
    body_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    body_html: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[OutboundDeliveryStatus] = mapped_column(
        str_enum_type(OutboundDeliveryStatus, constraint_name="outbound_delivery_status"),
        nullable=False,
        default=OutboundDeliveryStatus.QUEUED,
    )
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    provider_message_id: Mapped[str | None] = mapped_column(String(512), nullable=True)
    provider_response_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
