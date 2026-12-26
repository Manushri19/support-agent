"""Repository and UnitOfWork protocol ports for all core domain entities."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, Self, runtime_checkable
from uuid import UUID

from pydantic import JsonValue

from support_platform.core.domain.entities import (
    AgentRun,
    AttachmentRecord,
    AuditEvent,
    AuthRateLimit,
    AuthSession,
    ChannelAccount,
    ChannelSyncCursor,
    Conversation,
    Customer,
    CustomerIdentityRecord,
    DocumentChunk,
    EmailAccount,
    KnowledgeDocument,
    KnowledgeSearchHit,
    Membership,
    MessageRecord,
    OutboundDelivery,
    OutboxEvent,
    ResponseDraft,
    Tenant,
    TenantSettings,
    User,
    UserInvitation,
)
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
    ParticipantRole,
    ResponseDraftStatus,
    TenantStatus,
    UserStatus,
)
from support_platform.shared.types import ActorType


@runtime_checkable
class TenantRepository(Protocol):
    async def create(self, *, name: str, slug: str, status: TenantStatus) -> Tenant: ...
    async def get_by_id(self, tenant_id: UUID) -> Tenant | None: ...
    async def get_by_slug(self, slug: str) -> Tenant | None: ...
    async def create_default_settings(
        self,
        *,
        tenant_id: UUID,
        auto_send_enabled: bool = False,
        escalation_email: str | None = None,
    ) -> TenantSettings: ...
    async def get_settings(self, tenant_id: UUID) -> TenantSettings | None: ...
    async def update_settings(
        self,
        *,
        tenant_id: UUID,
        auto_send_enabled: bool | None = None,
        auto_send_min_confidence: float | None = None,
        escalation_email: str | None = None,
        default_locale: str | None = None,
    ) -> TenantSettings: ...


@runtime_checkable
class UserRepository(Protocol):
    async def create(
        self,
        *,
        email: str,
        password_hash: str,
        full_name: str | None,
        status: UserStatus,
    ) -> User: ...
    async def get_by_id(self, user_id: UUID) -> User | None: ...
    async def get_by_email(self, email: str) -> User | None: ...


@runtime_checkable
class MembershipRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        role: MembershipRole,
        status: MembershipStatus = MembershipStatus.ACTIVE,
    ) -> Membership: ...
    async def get_for_user(self, *, tenant_id: UUID, user_id: UUID) -> Membership | None: ...
    async def list_for_user(self, user_id: UUID) -> list[Membership]: ...
    async def list_by_tenant(self, tenant_id: UUID) -> list[Membership]: ...
    async def revoke(self, *, tenant_id: UUID, user_id: UUID) -> Membership: ...


@runtime_checkable
class ChannelAccountRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        channel: ChannelType,
        display_name: str,
        external_account_ref: str,
        status: AccountStatus = AccountStatus.ACTIVE,
    ) -> ChannelAccount: ...
    async def get_by_id(self, *, tenant_id: UUID, account_id: UUID) -> ChannelAccount | None: ...
    async def list_by_tenant(
        self, tenant_id: UUID, *, channel: ChannelType | None = None
    ) -> list[ChannelAccount]: ...
    async def get_by_external_ref(
        self, *, channel: ChannelType, external_account_ref: str
    ) -> ChannelAccount | None: ...


@runtime_checkable
class EmailAccountRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        channel_account_id: UUID,
        provider: str,
        email_address: str,
        configuration_reference: str,
        status: AccountStatus = AccountStatus.ACTIVE,
    ) -> EmailAccount: ...
    async def get_by_id(
        self, *, tenant_id: UUID, email_account_id: UUID
    ) -> EmailAccount | None: ...
    async def list_by_tenant(self, tenant_id: UUID) -> list[EmailAccount]: ...
    async def list_active(self) -> list[EmailAccount]: ...


@runtime_checkable
class CustomerRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        email: str | None,
        name: str | None,
        locale: str = "en",
        metadata: dict[str, JsonValue] | None = None,
    ) -> Customer: ...
    async def get_by_id(self, *, tenant_id: UUID, customer_id: UUID) -> Customer | None: ...
    async def get_by_email(self, *, tenant_id: UUID, email: str) -> Customer | None: ...
    async def link_identity(
        self,
        *,
        tenant_id: UUID,
        customer_id: UUID,
        channel: ChannelType,
        external_identity: str,
        display_name: str | None = None,
        is_verified: bool = False,
    ) -> CustomerIdentityRecord: ...
    async def get_identity(
        self, *, tenant_id: UUID, channel: ChannelType, external_identity: str
    ) -> CustomerIdentityRecord | None: ...


@runtime_checkable
class ConversationRepository(Protocol):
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
    ) -> Conversation: ...
    async def get_by_id(self, *, tenant_id: UUID, conversation_id: UUID) -> Conversation | None: ...
    async def get_by_thread_key(
        self, *, tenant_id: UUID, channel: ChannelType, external_thread_key: str
    ) -> Conversation | None: ...
    async def list_inbox(
        self,
        *,
        tenant_id: UUID,
        status: ConversationStatus | None = None,
        priority: ConversationPriority | None = None,
        assigned_user_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]: ...
    async def update_activity(
        self,
        *,
        tenant_id: UUID,
        conversation_id: UUID,
        last_message_at: datetime,
        status: ConversationStatus | None = None,
        assigned_user_id: UUID | None = None,
    ) -> Conversation: ...


@runtime_checkable
class MessageRepository(Protocol):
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
    ) -> MessageRecord: ...
    async def get_by_id(self, *, tenant_id: UUID, message_id: UUID) -> MessageRecord | None: ...
    async def get_inbound_by_external_id(
        self, *, tenant_id: UUID, channel: ChannelType, external_id: str
    ) -> MessageRecord | None: ...
    async def find_conversation_id_by_external_ids(
        self, *, tenant_id: UUID, channel: ChannelType, external_ids: list[str]
    ) -> UUID | None: ...
    async def list_by_conversation(
        self, *, tenant_id: UUID, conversation_id: UUID
    ) -> list[MessageRecord]: ...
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
    ) -> AttachmentRecord: ...
    async def update_delivery_status(
        self,
        *,
        tenant_id: UUID,
        message_id: UUID,
        delivery_status: DeliveryStatus,
        external_id: str | None = None,
    ) -> MessageRecord: ...
    async def list_attachments(
        self, *, tenant_id: UUID, message_id: UUID
    ) -> list[AttachmentRecord]: ...


@runtime_checkable
class KnowledgeRepository(Protocol):
    async def create_document(
        self,
        *,
        tenant_id: UUID,
        filename: str,
        title: str,
        source_type: str,
        source_uri: str | None,
        mime_type: str,
        storage_key: str,
        content_hash: str,
        document_type: str = "general",
        access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC,
        status: KnowledgeDocumentStatus = KnowledgeDocumentStatus.UPLOADED,
        version: int = 1,
        parent_document_id: UUID | None = None,
    ) -> KnowledgeDocument: ...
    async def get_document(
        self, *, tenant_id: UUID, document_id: UUID
    ) -> KnowledgeDocument | None: ...
    async def find_active_by_hash(
        self, *, tenant_id: UUID, content_hash: str
    ) -> KnowledgeDocument | None: ...
    async def get_max_version_for_hash(self, *, tenant_id: UUID, content_hash: str) -> int: ...
    async def list_documents(
        self,
        *,
        tenant_id: UUID,
        include_deleted: bool = False,
        status: KnowledgeDocumentStatus | None = None,
        document_type: str | None = None,
        access_scope: KnowledgeAccessScope | None = None,
    ) -> list[KnowledgeDocument]: ...
    async def update_document_status(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
        status: KnowledgeDocumentStatus,
        error_message: str | None = None,
        chunk_count: int | None = None,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        embedding_version: str | None = None,
    ) -> KnowledgeDocument: ...
    async def mark_deleted(
        self, *, tenant_id: UUID, document_id: UUID, deleted_at: datetime
    ) -> KnowledgeDocument: ...
    async def add_chunks(
        self,
        *,
        tenant_id: UUID,
        document_id: UUID,
        chunks: list[tuple[int, str, int, list[float] | None, dict[str, JsonValue]]],
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        embedding_version: str | None = None,
    ) -> list[DocumentChunk]: ...
    async def delete_chunks_for_document(self, *, tenant_id: UUID, document_id: UUID) -> int: ...
    async def get_indexed_embedding_dimension(self, *, tenant_id: UUID) -> int | None: ...
    async def list_chunks(self, *, tenant_id: UUID, document_id: UUID) -> list[DocumentChunk]: ...
    async def vector_search(
        self,
        *,
        tenant_id: UUID,
        query_embedding: list[float],
        limit: int,
        access_scopes: Sequence[KnowledgeAccessScope],
        document_types: Sequence[str] | None = None,
        min_similarity: float = 0.0,
        embedding_model: str | None = None,
        strict_embedding_model_match: bool = False,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[KnowledgeSearchHit]: ...
    async def full_text_search(
        self,
        *,
        tenant_id: UUID,
        query_text: str,
        limit: int,
        access_scopes: Sequence[KnowledgeAccessScope],
        document_types: Sequence[str] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[KnowledgeSearchHit]: ...


@runtime_checkable
class AgentRunRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        conversation_id: UUID,
        trigger_message_id: UUID,
        status: AgentRunStatus,
        model_provider: str,
        model_name: str,
        prompt_version: str,
        started_at: datetime,
        agent_run_id: UUID | None = None,
        idempotency_key: str | None = None,
    ) -> AgentRun: ...
    async def complete(
        self,
        *,
        tenant_id: UUID,
        agent_run_id: UUID,
        status: AgentRunStatus,
        intent: str | None,
        category: str | None,
        priority: ConversationPriority | None,
        decision_status: AgentDecisionStatus | None,
        escalation_reason: str | None,
        confidence_score: float | None,
        referenced_sources: list[dict[str, JsonValue]],
        tool_calls_audit: list[dict[str, JsonValue]],
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        completed_at: datetime,
        error_message: str | None = None,
    ) -> AgentRun: ...
    async def get_by_id(self, *, tenant_id: UUID, agent_run_id: UUID) -> AgentRun | None: ...
    async def get_by_trigger_message(
        self, *, tenant_id: UUID, trigger_message_id: UUID
    ) -> AgentRun | None: ...
    async def list_by_conversation(
        self, *, tenant_id: UUID, conversation_id: UUID
    ) -> list[AgentRun]: ...


@runtime_checkable
class ResponseDraftRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        agent_run_id: UUID,
        conversation_id: UUID,
        subject: str | None,
        body: str,
        status: ResponseDraftStatus = ResponseDraftStatus.PENDING_APPROVAL,
        requires_human_approval: bool = True,
    ) -> ResponseDraft: ...
    async def get_by_id(self, *, tenant_id: UUID, draft_id: UUID) -> ResponseDraft | None: ...
    async def list_by_conversation(
        self, *, tenant_id: UUID, conversation_id: UUID
    ) -> list[ResponseDraft]: ...
    async def list_by_tenant(
        self,
        *,
        tenant_id: UUID,
        status: ResponseDraftStatus | None = None,
        conversation_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ResponseDraft]: ...
    async def update_edits(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        edited_subject: str | None = None,
        edited_body: str | None = None,
        set_subject: bool = False,
        set_body: bool = False,
    ) -> ResponseDraft: ...
    async def update_status(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        status: ResponseDraftStatus,
    ) -> ResponseDraft: ...
    async def update_review(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        status: ResponseDraftStatus,
        reviewed_by_user_id: UUID | None,
        edited_body: str | None,
        rejection_reason: str | None,
        reviewed_at: datetime,
        edited_subject: str | None = None,
        set_edited_subject: bool = False,
        set_edited_body: bool = False,
    ) -> ResponseDraft: ...


@runtime_checkable
class AuditEventRepository(Protocol):
    async def append(
        self,
        *,
        tenant_id: UUID,
        actor_type: ActorType,
        actor_id: str | None,
        event_type: str,
        resource_type: str,
        resource_id: str,
        details: dict[str, JsonValue] | None,
        occurred_at: datetime,
    ) -> AuditEvent: ...
    async def list_by_tenant(
        self,
        *,
        tenant_id: UUID,
        resource_type: str | None = None,
        resource_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]: ...


@runtime_checkable
class OutboxRepository(Protocol):
    async def enqueue(
        self,
        *,
        tenant_id: UUID,
        event_type: str,
        aggregate_type: str,
        aggregate_id: UUID,
        payload: dict[str, JsonValue],
        available_at: datetime,
    ) -> OutboxEvent: ...
    async def list_pending(self, *, limit: int = 50) -> list[OutboxEvent]: ...
    async def list_pending_by_type(
        self, *, event_type: str, available_before: datetime, limit: int = 50
    ) -> list[OutboxEvent]: ...
    async def claim_pending_by_type(
        self,
        *,
        event_type: str,
        available_before: datetime,
        limit: int = 50,
        lease_seconds: int = 120,
    ) -> list[OutboxEvent]: ...
    async def mark_dispatched(self, *, event_id: UUID, processed_at: datetime) -> OutboxEvent: ...
    async def mark_failed(
        self,
        *,
        event_id: UUID,
        last_error: str,
        next_available_at: datetime | None = None,
    ) -> OutboxEvent: ...


@runtime_checkable
class AuthSessionRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        token_hash: str,
        csrf_token_hash: str,
        expires_at: datetime,
        last_seen_at: datetime,
        ip_address_hash: str | None = None,
        user_agent: str | None = None,
    ) -> AuthSession: ...
    async def get_active_by_token_hash(
        self, *, token_hash: str, now: datetime
    ) -> AuthSession | None: ...
    async def touch(self, *, session_id: UUID, now: datetime) -> None: ...
    async def revoke_by_id(self, *, session_id: UUID, revoked_at: datetime) -> bool: ...
    async def revoke_all_for_user(
        self, *, tenant_id: UUID, user_id: UUID, revoked_at: datetime
    ) -> int: ...


@runtime_checkable
class UserInvitationRepository(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        email: str,
        role: MembershipRole,
        token_hash: str,
        invited_by_user_id: UUID,
        expires_at: datetime,
    ) -> UserInvitation: ...
    async def get_by_token_hash(self, *, token_hash: str) -> UserInvitation | None: ...
    async def mark_accepted(
        self, *, invitation_id: UUID, accepted_at: datetime
    ) -> UserInvitation: ...
    async def revoke(
        self, *, tenant_id: UUID, invitation_id: UUID, revoked_at: datetime
    ) -> UserInvitation: ...
    async def list_by_tenant(self, tenant_id: UUID) -> list[UserInvitation]: ...


@runtime_checkable
class AuthRateLimitRepository(Protocol):
    async def get(self, *, scope: str, identifier_hash: str) -> AuthRateLimit | None: ...
    async def record_attempt(
        self,
        *,
        scope: str,
        identifier_hash: str,
        now: datetime,
        window_seconds: int,
        max_attempts: int,
        lockout_seconds: int,
    ) -> AuthRateLimit: ...
    async def reset(self, *, scope: str, identifier_hash: str) -> None: ...


@runtime_checkable
class ChannelSyncCursorRepository(Protocol):
    async def get_or_create(
        self,
        *,
        tenant_id: UUID,
        channel_account_id: UUID,
        channel: ChannelType,
        mailbox_name: str = "INBOX",
    ) -> ChannelSyncCursor: ...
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
    ) -> ChannelSyncCursor: ...


@runtime_checkable
class OutboundDeliveryRepository(Protocol):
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
    ) -> OutboundDelivery: ...
    async def get_by_id(self, *, tenant_id: UUID, delivery_id: UUID) -> OutboundDelivery | None: ...
    async def get_by_idempotency_key(
        self, *, tenant_id: UUID, idempotency_key: str
    ) -> OutboundDelivery | None: ...
    async def claim_for_sending(
        self,
        *,
        tenant_id: UUID,
        delivery_id: UUID,
        now: datetime,
        stale_after_seconds: int = 120,
        ignore_retry_window: bool = False,
    ) -> OutboundDelivery | None: ...
    async def mark_sending(self, *, tenant_id: UUID, delivery_id: UUID) -> OutboundDelivery: ...
    async def mark_sent(
        self,
        *,
        tenant_id: UUID,
        delivery_id: UUID,
        provider_message_id: str | None,
        sent_at: datetime,
        message_id: UUID | None = None,
        provider_response_metadata: dict[str, JsonValue] | None = None,
    ) -> OutboundDelivery: ...
    async def mark_failed(
        self,
        *,
        tenant_id: UUID,
        delivery_id: UUID,
        error_message: str,
        next_retry_at: datetime | None = None,
        provider_response_metadata: dict[str, JsonValue] | None = None,
    ) -> OutboundDelivery: ...
    async def list_by_tenant(
        self,
        *,
        tenant_id: UUID,
        status: OutboundDeliveryStatus | None = None,
        conversation_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[OutboundDelivery]: ...
    async def list_pending(
        self,
        *,
        now: datetime,
        limit: int = 50,
        stale_after_seconds: int = 120,
    ) -> list[OutboundDelivery]: ...


@runtime_checkable
class UnitOfWork(Protocol):
    """Transactional unit-of-work port spanning all core repositories."""

    tenants: TenantRepository
    users: UserRepository
    memberships: MembershipRepository
    auth_sessions: AuthSessionRepository
    invitations: UserInvitationRepository
    auth_rate_limits: AuthRateLimitRepository
    channel_accounts: ChannelAccountRepository
    email_accounts: EmailAccountRepository
    sync_cursors: ChannelSyncCursorRepository
    outbound_deliveries: OutboundDeliveryRepository
    customers: CustomerRepository
    conversations: ConversationRepository
    messages: MessageRepository
    knowledge: KnowledgeRepository
    agent_runs: AgentRunRepository
    response_drafts: ResponseDraftRepository
    audit_events: AuditEventRepository
    outbox: OutboxRepository

    async def __aenter__(self) -> Self: ...
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None: ...
    async def commit(self) -> None: ...
    async def rollback(self) -> None: ...
