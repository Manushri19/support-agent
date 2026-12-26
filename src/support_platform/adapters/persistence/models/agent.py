"""AgentRun and ResponseDraft SQLAlchemy ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    default_json_list,
    str_enum_type,
)
from support_platform.adapters.persistence.types import JSONBType
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    AgentRunStatus,
    ConversationPriority,
    ResponseDraftStatus,
)

if TYPE_CHECKING:
    from support_platform.adapters.persistence.models.conversations import ConversationModel


class AgentRunModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Immutable audit record of an AI agent triage/generation execution."""

    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("ix_agent_runs_tenant_conversation", "tenant_id", "conversation_id", "created_at"),
        Index("ix_agent_runs_tenant_status", "tenant_id", "status"),
        Index(
            "uq_agent_runs_tenant_idempotency_key",
            "tenant_id",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
            sqlite_where=text("idempotency_key IS NOT NULL"),
        ),
    )

    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    trigger_message_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[AgentRunStatus] = mapped_column(
        str_enum_type(AgentRunStatus, constraint_name="agent_run_status"),
        nullable=False,
        default=AgentRunStatus.QUEUED,
    )
    model_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    intent: Mapped[str | None] = mapped_column(String(128), nullable=True)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    priority: Mapped[ConversationPriority | None] = mapped_column(
        str_enum_type(ConversationPriority, constraint_name="agent_run_priority"),
        nullable=True,
    )
    decision_status: Mapped[AgentDecisionStatus | None] = mapped_column(
        str_enum_type(AgentDecisionStatus, constraint_name="agent_run_decision_status"),
        nullable=True,
    )
    escalation_reason: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    referenced_sources_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_list,
    )
    tool_calls_audit_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_list,
    )
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(256), nullable=True)

    conversation: Mapped[ConversationModel] = relationship(back_populates="agent_runs")
    drafts: Mapped[list[ResponseDraftModel]] = relationship(
        back_populates="agent_run",
        cascade="all, delete-orphan",
    )


class ResponseDraftModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Outbound AI response draft gated by human approval by default."""

    __tablename__ = "response_drafts"
    __table_args__ = (
        Index(
            "uq_response_drafts_tenant_agent_run",
            "tenant_id",
            "agent_run_id",
            unique=True,
        ),
        Index("ix_response_drafts_tenant_status", "tenant_id", "status", "created_at"),
        Index("ix_response_drafts_tenant_conversation", "tenant_id", "conversation_id"),
    )

    agent_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    subject: Mapped[str | None] = mapped_column(String(300), nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[ResponseDraftStatus] = mapped_column(
        str_enum_type(ResponseDraftStatus, constraint_name="response_draft_status"),
        nullable=False,
        default=ResponseDraftStatus.PENDING_APPROVAL,
    )
    requires_human_approval: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    reviewed_by_user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    edited_subject: Mapped[str | None] = mapped_column(String(300), nullable=True)
    edited_body: Mapped[str | None] = mapped_column(Text, nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    agent_run: Mapped[AgentRunModel] = relationship(back_populates="drafts")
    conversation: Mapped[ConversationModel] = relationship(back_populates="response_drafts")
