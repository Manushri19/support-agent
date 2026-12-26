"""Domain status, channel, role, and workflow enumerations."""

from __future__ import annotations

from enum import StrEnum


class TenantStatus(StrEnum):
    ACTIVE = "active"
    SUSPENDED = "suspended"


class UserStatus(StrEnum):
    ACTIVE = "active"
    INVITED = "invited"
    DISABLED = "disabled"


class MembershipRole(StrEnum):
    TENANT_ADMIN = "tenant_admin"
    SUPPORT_AGENT = "support_agent"


class MembershipStatus(StrEnum):
    ACTIVE = "active"
    REVOKED = "revoked"


class ChannelType(StrEnum):
    EMAIL = "email"
    WHATSAPP = "whatsapp"
    INSTAGRAM = "instagram"
    AMAZON_MESSAGING = "amazon_messaging"
    TELEPHONY = "telephony"


class AccountStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    ERROR = "error"
    DISABLED = "disabled"


class ConversationStatus(StrEnum):
    OPEN = "open"
    PENDING_AI = "pending_ai"
    PENDING_APPROVAL = "pending_approval"
    WAITING_CUSTOMER = "waiting_customer"
    ESCALATED = "escalated"
    RESOLVED = "resolved"
    CLOSED = "closed"


class ConversationPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class MessageDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"
    INTERNAL_NOTE = "internal_note"


class MessageType(StrEnum):
    TEXT = "text"
    RICH_TEXT = "rich_text"
    MEDIA = "media"
    TEMPLATE = "template"
    VOICE_TRANSCRIPT = "voice_transcript"
    SYSTEM_EVENT = "system_event"


class ParticipantRole(StrEnum):
    CUSTOMER = "customer"
    HUMAN_AGENT = "human_agent"
    AI_ASSISTANT = "ai_assistant"
    SYSTEM = "system"


class DeliveryStatus(StrEnum):
    RECEIVED = "received"
    PENDING_DISPATCH = "pending_dispatch"
    SENT = "sent"
    DELIVERED = "delivered"
    READ = "read"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_PERMANENT = "failed_permanent"


class AttachmentScanStatus(StrEnum):
    PENDING = "pending"
    CLEAN = "clean"
    INFECTED = "infected"
    FAILED = "failed"


class KnowledgeDocumentStatus(StrEnum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


class KnowledgeAccessScope(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"


class RetrievalMethod(StrEnum):
    VECTOR = "vector"
    FULL_TEXT = "full_text"
    HYBRID = "hybrid"


class AgentRunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    FAILED = "failed"


class AgentDecisionStatus(StrEnum):
    DRAFT_READY = "draft_ready"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    ESCALATED = "escalated"
    NO_ACTION_NEEDED = "no_action_needed"


class ResponseDraftStatus(StrEnum):
    GENERATED = "generated"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    EDITED_AND_APPROVED = "edited_and_approved"
    REJECTED = "rejected"
    AUTO_APPROVED = "auto_approved"
    QUEUED = "queued"
    SENDING = "sending"
    SENT = "sent"
    DISPATCHED = "dispatched"
    FAILED = "failed"


class OutboxProcessingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    DISPATCHED = "dispatched"
    FAILED = "failed"
    DEAD_LETTERED = "dead_lettered"


class OutboundDeliveryStatus(StrEnum):
    QUEUED = "queued"
    SENDING = "sending"
    SENT = "sent"
    FAILED = "failed"
