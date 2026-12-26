"""Channel-independent message, agent, channel-capability, and knowledge contracts."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    ChannelType,
    ConversationPriority,
    DeliveryStatus,
    KnowledgeAccessScope,
    MessageDirection,
    MessageType,
    ParticipantRole,
    RetrievalMethod,
)


class ChannelCapabilities(BaseModel):
    """Declares what a channel supports without leaking channel-specific rules into core."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    channel: ChannelType
    supports_subject: bool
    supports_rich_text: bool
    supports_attachments: bool
    max_attachment_bytes: int | None = None
    max_message_chars: int | None = None
    supports_threading: bool
    supports_delivery_receipts: bool
    has_reply_window: bool = False


class CustomerIdentity(BaseModel):
    """Channel-independent customer identity descriptor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_id: UUID | None = None
    channel: ChannelType
    external_identity: str = Field(min_length=1, max_length=512)
    display_name: str | None = Field(default=None, max_length=256)
    is_verified: bool = False


class Participant(BaseModel):
    """Normalized message sender or recipient."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: ParticipantRole
    identifier: str = Field(min_length=1, max_length=512)
    display_name: str | None = Field(default=None, max_length=256)
    internal_user_id: UUID | None = None
    customer_id: UUID | None = None


class AttachmentRef(BaseModel):
    """Reference to an attachment stored in object storage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attachment_id: UUID
    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=128)
    size_bytes: int = Field(ge=0)
    storage_key: str = Field(min_length=1, max_length=1024)
    checksum_sha256: str = Field(min_length=64, max_length=64)
    external_media_id: str | None = Field(default=None, max_length=512)


class MessageTimestamps(BaseModel):
    """Normalized lifecycle timestamps for a message."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    occurred_at: datetime
    received_at: datetime
    ingested_at: datetime


class ThreadingMetadata(BaseModel):
    """Channel-agnostic conversation threading metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    thread_key: str | None = Field(default=None, max_length=512)
    parent_external_message_id: str | None = Field(default=None, max_length=512)
    root_external_message_id: str | None = Field(default=None, max_length=512)
    topic: str | None = Field(default=None, max_length=512)


class DeliveryMetadata(BaseModel):
    """Channel-agnostic delivery tracking metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DeliveryStatus
    idempotency_key: str | None = Field(default=None, max_length=256)
    attempt_count: int = Field(default=0, ge=0)
    provider_status_code: str | None = Field(default=None, max_length=128)
    provider_error: str | None = Field(default=None, max_length=1024)
    delivered_at: datetime | None = None
    channel_attributes: dict[str, JsonValue] = Field(default_factory=dict)


class NormalizedMessage(BaseModel):
    """Canonical channel-independent message contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID | None = None
    tenant_id: UUID
    channel: ChannelType
    channel_account_id: UUID
    external_message_id: str | None = Field(default=None, max_length=512)
    conversation_id: UUID | None = None
    direction: MessageDirection
    message_type: MessageType
    customer_identity: CustomerIdentity
    sender: Participant
    recipients: list[Participant] = Field(min_length=1)
    text_content: str = ""
    attachments: list[AttachmentRef] = Field(default_factory=list)
    timestamps: MessageTimestamps
    threading: ThreadingMetadata = Field(default_factory=ThreadingMetadata)
    delivery: DeliveryMetadata

    @property
    def primary_recipient(self) -> Participant:
        """Return the primary recipient participant."""
        return self.recipients[0]


class OutboundDispatchCommand(BaseModel):
    """Command sent by delivery service to a channel adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    delivery_id: UUID
    idempotency_key: str = Field(min_length=1, max_length=256)
    channel: ChannelType
    channel_account_id: UUID
    conversation_id: UUID
    recipient: Participant
    cc_recipients: list[Participant] = Field(default_factory=list)
    subject: str | None = None
    body_text: str
    body_html: str | None = None
    attachments: list[AttachmentRef] = Field(default_factory=list)
    threading: ThreadingMetadata | None = None
    channel_context: dict[str, str] = Field(default_factory=dict)


class OutboundDispatchResult(BaseModel):
    """Result returned by a channel adapter after outbound delivery attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted: bool
    external_message_id: str | None = None
    delivery_status: DeliveryStatus
    provider_status_code: str | None = None
    retryable: bool = False
    retry_after_seconds: int | None = None
    error_message: str | None = None


class KnowledgeSourceRef(BaseModel):
    """Grounded citation referencing a tenant knowledge chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_index: int = Field(ge=1)
    document_id: UUID
    chunk_id: UUID
    document_title: str = Field(min_length=1, max_length=256)
    source_uri: str | None = None
    excerpt: str = Field(min_length=1, max_length=1000)
    relevance_score: float = Field(ge=0.0, le=1.0)


class AgentInput(BaseModel):
    """Channel-independent context passed to an AI agent run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    conversation_id: UUID
    trigger_message_id: UUID
    channel: ChannelType
    channel_capabilities: ChannelCapabilities
    customer_id: UUID
    customer_display_name: str | None = None
    conversation_topic: str | None = None
    recent_messages: list[NormalizedMessage] = Field(min_length=1)
    tenant_tone_instructions: str | None = None
    language_hint: str | None = None


class AgentResponse(BaseModel):
    """Structured output contract produced by the AI support agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    response_subject: str | None = Field(default=None, max_length=300)
    response_body: str = ""
    referenced_knowledge_sources: list[KnowledgeSourceRef] = Field(default_factory=list)
    intent: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=128)
    priority: ConversationPriority
    decision_status: AgentDecisionStatus
    escalation_reason: str | None = Field(default=None, max_length=1000)
    requires_human_approval: bool = True
    confidence_score: float = Field(ge=0.0, le=1.0)
    decision_summary: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def validate_grounding_and_escalation(self) -> AgentResponse:
        """Enforce escalation reason and approval safety invariants."""
        if self.decision_status == AgentDecisionStatus.ESCALATED:
            if not self.escalation_reason or not self.escalation_reason.strip():
                raise ValueError("escalation_reason is required when decision_status is escalated.")
            if not self.requires_human_approval:
                raise ValueError("requires_human_approval must be True when escalated.")
        return self


class DocumentIngestCommand(BaseModel):
    """Command to extract, chunk, and embed a knowledge document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    document_id: UUID
    storage_key: str = Field(min_length=1, max_length=1024)
    mime_type: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=256)
    source_uri: str | None = None
    document_type: str = Field(default="general", min_length=1, max_length=64)
    access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC
    content_hash: str = Field(min_length=64, max_length=64)


class RetrievalQuery(BaseModel):
    """Tenant-scoped hybrid knowledge retrieval request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID | None = None
    query_text: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    vector_candidate_limit: int | None = Field(default=None, ge=1, le=200)
    fts_candidate_limit: int | None = Field(default=None, ge=1, le=200)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    min_vector_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    document_types: list[str] = Field(default_factory=list)
    access_scopes: list[KnowledgeAccessScope] = Field(
        default_factory=lambda: [KnowledgeAccessScope.PUBLIC],
        min_length=1,
    )
    use_reranker: bool = True
    metadata_filters: dict[str, str] = Field(default_factory=dict)


class RetrievedDocumentRef(BaseModel):
    """Source document descriptor attached to each retrieved knowledge passage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID
    title: str
    filename: str
    document_type: str
    access_scope: KnowledgeAccessScope
    source_type: str
    source_uri: str | None = None
    version: int = Field(default=1, ge=1)


class RetrievedChunk(BaseModel):
    """Tenant-scoped retrieved knowledge chunk with provenance and ranking metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    document_id: UUID
    chunk_id: UUID
    chunk_index: int = Field(ge=0)
    document_title: str
    source_uri: str | None = None
    source_document: RetrievedDocumentRef
    content: str
    token_count: int = Field(ge=0)
    page_number: int | None = None
    page_numbers: list[int] = Field(default_factory=list)
    heading: str | None = None
    headings: list[str] = Field(default_factory=list)
    section: str | None = None
    retrieval_method: RetrievalMethod
    score: float = Field(ge=0.0, le=1.0)
    rrf_score: float = Field(ge=0.0)
    vector_score: float | None = Field(default=None, ge=0.0, le=1.0)
    fts_score: float | None = Field(default=None, ge=0.0)
    rerank_score: float | None = Field(default=None, ge=0.0, le=1.0)
    vector_rank: int | None = Field(default=None, ge=1)
    fts_rank: int | None = Field(default=None, ge=1)
    reranked: bool = False
    source_metadata: dict[str, JsonValue] = Field(default_factory=dict)


class RetrievalTiming(BaseModel):
    """Stage-by-stage timing breakdown (milliseconds) for hybrid retrieval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding_ms: float = Field(ge=0.0)
    vector_search_ms: float = Field(ge=0.0)
    full_text_search_ms: float = Field(ge=0.0)
    fusion_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(ge=0.0)


class RetrievalDiagnostics(BaseModel):
    """Diagnostic and observability metadata returned alongside retrieved passages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_text_length: int = Field(ge=0)
    effective_top_k: int = Field(ge=1)
    effective_vector_limit: int = Field(ge=1)
    effective_fts_limit: int = Field(ge=1)
    embedding_model: str
    embedding_dimension: int = Field(ge=1)
    embedding_version: str
    vector_candidates_count: int = Field(ge=0)
    full_text_candidates_count: int = Field(ge=0)
    fused_candidates_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    rrf_k: int = Field(ge=1)
    vector_weight: float = Field(ge=0.0)
    fts_weight: float = Field(ge=0.0)
    reranker_used: bool = False
    reranker_name: str | None = None
    reranker_fallback: bool = False
    applied_document_types: list[str] = Field(default_factory=list)
    applied_access_scopes: list[KnowledgeAccessScope] = Field(default_factory=list)
    has_relevant_evidence: bool = False
    timing: RetrievalTiming


class RetrievalResult(BaseModel):
    """Structured hybrid retrieval output with ranked passages and diagnostic metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    query_text: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    diagnostics: RetrievalDiagnostics
