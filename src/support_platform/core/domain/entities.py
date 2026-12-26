"""Pure domain entities decoupled from persistence ORM models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from support_platform.core.domain.enums import (
    AccountStatus,
    AgentDecisionStatus,
    AgentRunStatus,
    AttachmentScanStatus,
    ChannelType,
    ConversationPriority,
    ConversationStatus,
    DeliveryStatus,
    KnowledgeAccessScope,
    KnowledgeDocumentStatus,
    MembershipRole,
    MembershipStatus,
    MessageDirection,
    MessageType,
    OutboundDeliveryStatus,
    OutboxProcessingStatus,
    ParticipantRole,
    ResponseDraftStatus,
    TenantStatus,
    UserStatus,
)
from support_platform.shared.types import ActorType


class DomainEntity(BaseModel):
    """Base configuration for domain entity DTOs."""

    model_config = ConfigDict(from_attributes=True, frozen=True)


class Tenant(DomainEntity):
    id: UUID
    name: str
    slug: str
    status: TenantStatus
    created_at: datetime
    updated_at: datetime


class TenantSettings(DomainEntity):
    id: UUID
    tenant_id: UUID
    auto_send_enabled: bool = False
    auto_send_min_confidence: float = 0.90
    escalation_email: str | None = None
    default_locale: str = "en"
    retention_days: int = 365
    created_at: datetime
    updated_at: datetime


class User(DomainEntity):
    id: UUID
    email: str
    password_hash: str
    full_name: str | None = None
    status: UserStatus
    created_at: datetime
    updated_at: datetime


class Membership(DomainEntity):
    id: UUID
    tenant_id: UUID
    user_id: UUID
    role: MembershipRole
    status: MembershipStatus
    created_at: datetime
    updated_at: datetime


class ChannelAccount(DomainEntity):
    id: UUID
    tenant_id: UUID
    channel: ChannelType
    display_name: str
    external_account_ref: str
    status: AccountStatus
    created_at: datetime
    updated_at: datetime


class EmailAccount(DomainEntity):
    id: UUID
    tenant_id: UUID
    channel_account_id: UUID
    provider: str
    email_address: str
    configuration_reference: str
    status: AccountStatus
    created_at: datetime
    updated_at: datetime


class Customer(DomainEntity):
    id: UUID
    tenant_id: UUID
    email: str | None = None
    name: str | None = None
    locale: str = "en"
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class CustomerIdentityRecord(DomainEntity):
    id: UUID
    tenant_id: UUID
    customer_id: UUID
    channel: ChannelType
    external_identity: str
    display_name: str | None = None
    is_verified: bool = False
    created_at: datetime
    updated_at: datetime


class Conversation(DomainEntity):
    id: UUID
    tenant_id: UUID
    channel: ChannelType
    channel_account_id: UUID
    customer_id: UUID
    assigned_user_id: UUID | None = None
    subject: str | None = None
    status: ConversationStatus
    priority: ConversationPriority
    external_thread_key: str | None = None
    last_message_at: datetime
    created_at: datetime
    updated_at: datetime


class MessageRecord(DomainEntity):
    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    channel: ChannelType
    direction: MessageDirection
    message_type: MessageType
    content: str
    external_id: str | None = None
    sender_role: ParticipantRole
    sender_identifier: str
    sender_display_name: str | None = None
    recipients: list[dict[str, JsonValue]] = Field(default_factory=list)
    thread_key: str | None = None
    parent_external_id: str | None = None
    root_external_id: str | None = None
    delivery_status: DeliveryStatus
    channel_attributes: dict[str, JsonValue] = Field(default_factory=dict)
    occurred_at: datetime
    received_at: datetime
    created_at: datetime
    updated_at: datetime


class AttachmentRecord(DomainEntity):
    id: UUID
    tenant_id: UUID
    message_id: UUID
    filename: str
    mime_type: str
    size_bytes: int
    storage_key: str
    checksum_sha256: str
    external_media_id: str | None = None
    scan_status: AttachmentScanStatus
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class KnowledgeDocument(DomainEntity):
    id: UUID
    tenant_id: UUID
    filename: str
    title: str
    source_type: str
    source_uri: str | None = None
    document_type: str = "general"
    access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC
    mime_type: str
    storage_key: str
    content_hash: str
    status: KnowledgeDocumentStatus
    version: int
    parent_document_id: UUID | None = None
    chunk_count: int = 0
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    embedding_version: str | None = None
    error_message: str | None = None
    deleted_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class DocumentChunk(DomainEntity):
    id: UUID
    tenant_id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    token_count: int
    embedding: list[float] | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    embedding_version: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class KnowledgeSearchHit(DomainEntity):
    """Raw scored chunk + document pair returned by vector or full-text search."""

    chunk: DocumentChunk
    document: KnowledgeDocument
    similarity_score: float = Field(ge=0.0)
    rank: int = Field(ge=1)


class AgentRun(DomainEntity):
    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    trigger_message_id: UUID
    status: AgentRunStatus
    model_provider: str
    model_name: str
    prompt_version: str
    intent: str | None = None
    category: str | None = None
    priority: ConversationPriority | None = None
    decision_status: AgentDecisionStatus | None = None
    escalation_reason: str | None = None
    confidence_score: float | None = None
    referenced_sources: list[dict[str, JsonValue]] = Field(default_factory=list)
    tool_calls_audit: list[dict[str, JsonValue]] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int | None = None
    error_message: str | None = None
    started_at: datetime
    completed_at: datetime | None = None
    idempotency_key: str | None = None
    created_at: datetime
    updated_at: datetime


class ResponseDraft(DomainEntity):
    id: UUID
    tenant_id: UUID
    agent_run_id: UUID
    conversation_id: UUID
    subject: str | None = None
    body: str
    status: ResponseDraftStatus
    requires_human_approval: bool = True
    reviewed_by_user_id: UUID | None = None
    edited_subject: str | None = None
    edited_body: str | None = None
    rejection_reason: str | None = None
    reviewed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @property
    def effective_subject(self) -> str | None:
        return self.edited_subject if self.edited_subject is not None else self.subject

    @property
    def effective_body(self) -> str:
        return self.edited_body if self.edited_body is not None else self.body


class AuditEvent(DomainEntity):
    id: UUID
    tenant_id: UUID
    actor_type: ActorType
    actor_id: str | None = None
    event_type: str
    resource_type: str
    resource_id: str
    details: dict[str, JsonValue] = Field(default_factory=dict)
    occurred_at: datetime
    created_at: datetime


class OutboxEvent(DomainEntity):
    id: UUID
    tenant_id: UUID
    event_type: str
    aggregate_type: str
    aggregate_id: UUID
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    processing_status: OutboxProcessingStatus
    attempt_count: int = 0
    available_at: datetime
    processed_at: datetime | None = None
    last_error: str | None = None
    created_at: datetime
    updated_at: datetime


class AuthSession(DomainEntity):
    id: UUID
    tenant_id: UUID
    user_id: UUID
    token_hash: str
    csrf_token_hash: str
    expires_at: datetime
    revoked_at: datetime | None = None
    last_seen_at: datetime
    ip_address_hash: str | None = None
    user_agent: str | None = None
    created_at: datetime
    updated_at: datetime


class UserInvitation(DomainEntity):
    id: UUID
    tenant_id: UUID
    email: str
    role: MembershipRole
    token_hash: str
    invited_by_user_id: UUID
    expires_at: datetime
    accepted_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class AuthRateLimit(DomainEntity):
    id: UUID
    scope: str
    identifier_hash: str
    failed_count: int
    window_started_at: datetime
    locked_until: datetime | None = None
    updated_at: datetime


class AuthenticatedPrincipal(BaseModel):
    """Server-verified authenticated session identity derived exclusively from session store."""

    model_config = ConfigDict(frozen=True)

    session_id: UUID
    user_id: UUID
    email: str
    full_name: str | None = None
    tenant_id: UUID
    role: MembershipRole
    csrf_token_hash: str


class ChannelSyncCursor(DomainEntity):
    id: UUID
    tenant_id: UUID
    channel_account_id: UUID
    channel: ChannelType
    mailbox_name: str
    uid_validity: int | None = None
    last_uid: int = 0
    cursor_token: str | None = None
    last_synced_at: datetime | None = None
    last_error: str | None = None
    created_at: datetime
    updated_at: datetime


class OutboundDelivery(DomainEntity):
    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    message_id: UUID | None = None
    response_draft_id: UUID | None = None
    channel: ChannelType
    channel_account_id: UUID
    idempotency_key: str
    subject: str | None = None
    body_text: str = ""
    body_html: str | None = None
    status: OutboundDeliveryStatus
    attempt_count: int = 0
    next_retry_at: datetime | None = None
    provider_message_id: str | None = None
    provider_response_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    last_error: str | None = None
    sent_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
