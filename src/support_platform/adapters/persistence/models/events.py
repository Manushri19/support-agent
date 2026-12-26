"""AuditEvent and transactional OutboxEvent SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import DateTime, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    default_json_dict,
    str_enum_type,
)
from support_platform.adapters.persistence.types import JSONBType
from support_platform.core.domain.enums import OutboxProcessingStatus
from support_platform.shared.types import ActorType, utc_now


class AuditEventModel(UUIDPrimaryKeyMixin, TenantScopedMixin, Base):
    """Append-only tenant-scoped audit trail."""

    __tablename__ = "audit_events"
    __table_args__ = (
        Index("ix_audit_events_tenant_occurred", "tenant_id", "occurred_at"),
        Index("ix_audit_events_tenant_event_type", "tenant_id", "event_type", "occurred_at"),
    )

    actor_type: Mapped[ActorType] = mapped_column(
        str_enum_type(ActorType, constraint_name="audit_actor_type"),
        nullable=False,
    )
    actor_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    event_type: Mapped[str] = mapped_column(String(128), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(128), nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )


class OutboxEventModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Transactional outbox table written atomically with domain state mutations."""

    __tablename__ = "outbox_events"
    __table_args__ = (
        Index("ix_outbox_events_status_available", "processing_status", "available_at"),
        Index(
            "ix_outbox_events_tenant_status",
            "tenant_id",
            "processing_status",
            "created_at",
        ),
    )

    event_type: Mapped[str] = mapped_column(String(128), nullable=False)
    aggregate_type: Mapped[str] = mapped_column(String(64), nullable=False)
    aggregate_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )
    processing_status: Mapped[OutboxProcessingStatus] = mapped_column(
        str_enum_type(OutboxProcessingStatus, constraint_name="outbox_processing_status"),
        nullable=False,
        default=OutboxProcessingStatus.PENDING,
    )
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
