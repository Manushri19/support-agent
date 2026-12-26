"""Support operations routes: customers, conversations, messages, and draft approvals."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from support_platform.core.domain.contracts import (
    AgentResponse,
    CustomerIdentity,
    DeliveryMetadata,
    MessageTimestamps,
    NormalizedMessage,
    Participant,
    RetrievalDiagnostics,
    RetrievalQuery,
    ThreadingMetadata,
)
from support_platform.core.domain.entities import (
    AuthenticatedPrincipal,
    MessageRecord,
    OutboundDelivery,
    ResponseDraft,
)
from support_platform.core.domain.enums import (
    AccountStatus,
    AgentDecisionStatus,
    AgentRunStatus,
    ChannelType,
    ConversationPriority,
    ConversationStatus,
    DeliveryStatus,
    KnowledgeAccessScope,
    MembershipRole,
    MessageDirection,
    MessageType,
    OutboundDeliveryStatus,
    ParticipantRole,
    ResponseDraftStatus,
)
from support_platform.core.ports.knowledge import KnowledgeRetriever
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.entrypoints.api.dependencies import (
    get_approval_service,
    get_conversation_service,
    get_knowledge_retriever,
    get_outbound_delivery_service,
    get_support_agent_orchestrator,
    get_tenant_context,
    get_uow_factory,
    require_roles,
)
from support_platform.modules.agent.orchestrator import SupportAgentOrchestrator
from support_platform.modules.approvals.service import ApprovalService
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.delivery.service import OutboundDeliveryService
from support_platform.shared.errors import DomainValidationError, ResourceNotFoundError
from support_platform.shared.types import ActorType, TenantContext, utc_now

router = APIRouter(prefix="/api/v1", tags=["support"])

_require_support_staff = require_roles(
    MembershipRole.TENANT_ADMIN,
    MembershipRole.SUPPORT_AGENT,
)


class CustomerSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    email: str | None
    name: str | None
    locale: str


class ConversationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    channel: ChannelType
    customer_id: UUID
    subject: str | None
    status: ConversationStatus
    priority: ConversationPriority
    last_message_at: datetime


class MessageSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    direction: MessageDirection
    sender_role: ParticipantRole
    sender_identifier: str
    external_id: str | None = None
    delivery_status: DeliveryStatus
    content: str
    occurred_at: datetime


class EditDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edited_subject: str | None = Field(default=None, max_length=300)
    edited_body: str | None = Field(default=None, min_length=1, max_length=20000)


class ApproveDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edited_subject: str | None = Field(default=None, max_length=300)
    edited_body: str | None = Field(default=None, min_length=1, max_length=20000)


class RejectDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rejection_reason: str = Field(min_length=1, max_length=1000)


class ResponseDraftSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    status: ResponseDraftStatus
    reviewed_by_user_id: UUID | None
    edited_subject: str | None = None
    edited_body: str | None = None
    rejection_reason: str | None = None
    reviewed_at: datetime | None = None


class ReplyConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body_text: str = Field(min_length=1, max_length=50000)
    body_html: str | None = Field(default=None, max_length=100000)
    subject: str | None = Field(default=None, max_length=300)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)


class OutboundDeliverySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    response_draft_id: UUID | None = None
    channel: ChannelType
    status: OutboundDeliveryStatus
    idempotency_key: str
    subject: str | None = None
    attempt_count: int
    next_retry_at: datetime | None = None
    provider_message_id: str | None
    provider_response_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    last_error: str | None
    sent_at: datetime | None


class KnowledgeRetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_text: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    document_types: list[str] = Field(default_factory=list)
    use_reranker: bool = True


class RetrievedPassageSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: UUID
    chunk_id: UUID
    chunk_index: int
    document_title: str
    filename: str
    document_type: str
    access_scope: KnowledgeAccessScope
    source_uri: str | None
    content: str
    score: float
    retrieval_method: str
    heading: str | None
    page_number: int | None


class KnowledgeRetrieveResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    query_text: str
    has_relevant_evidence: bool
    passages: list[RetrievedPassageSummary]
    diagnostics: RetrievalDiagnostics


class InboundMessageTriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: ChannelType = ChannelType.EMAIL
    sender_identifier: str = Field(min_length=1, max_length=512)
    sender_display_name: str | None = Field(default=None, max_length=256)
    subject: str | None = Field(default=None, max_length=512)
    text_content: str = Field(min_length=1, max_length=50000)
    external_message_id: str | None = Field(default=None, max_length=512)
    thread_key: str | None = Field(default=None, max_length=512)
    run_agent: bool = True


class TriageConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: UUID | None = None
    force_rerun: bool = False


class AgentTriageResultResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    conversation_id: UUID
    message_id: UUID
    agent_run_id: UUID | None = None
    response_draft_id: UUID | None = None
    thread_id: str | None = None
    prompt_version: str | None = None
    reused_existing: bool = False
    response: AgentResponse | None = None


class AgentRunSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    trigger_message_id: UUID
    status: AgentRunStatus
    model_provider: str
    model_name: str
    prompt_version: str
    intent: str | None
    category: str | None
    priority: ConversationPriority | None
    decision_status: AgentDecisionStatus | None
    escalation_reason: str | None
    confidence_score: float | None
    referenced_sources: list[dict[str, JsonValue]]
    created_at: datetime
    completed_at: datetime | None


class ResponseDraftDetail(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    agent_run_id: UUID
    conversation_id: UUID
    subject: str | None
    body: str
    edited_subject: str | None = None
    edited_body: str | None = None
    effective_subject: str | None = None
    effective_body: str = ""
    status: ResponseDraftStatus
    requires_human_approval: bool
    reviewed_by_user_id: UUID | None
    rejection_reason: str | None = None
    reviewed_at: datetime | None = None
    created_at: datetime


class SendDraftResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    draft: ResponseDraftDetail
    delivery: OutboundDeliverySummary


class AuditEventSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    actor_type: ActorType
    actor_id: str | None
    event_type: str
    resource_type: str
    resource_id: str
    details: dict[str, JsonValue]
    occurred_at: datetime


class ConversationDetail(ConversationSummary):
    model_config = ConfigDict(frozen=True)

    latest_delivery_status: OutboundDeliveryStatus | None = None
    latest_delivery_error: str | None = None
    messages: list[MessageSummary] = Field(default_factory=list)
    drafts: list[ResponseDraftDetail] = Field(default_factory=list)
    deliveries: list[OutboundDeliverySummary] = Field(default_factory=list)


def _to_message_summary(m: MessageRecord) -> MessageSummary:
    return MessageSummary(
        id=m.id,
        tenant_id=m.tenant_id,
        conversation_id=m.conversation_id,
        direction=m.direction,
        sender_role=m.sender_role,
        sender_identifier=m.sender_identifier,
        external_id=m.external_id,
        delivery_status=m.delivery_status,
        content=m.content,
        occurred_at=m.occurred_at,
    )


def _to_delivery_summary(d: OutboundDelivery) -> OutboundDeliverySummary:
    return OutboundDeliverySummary(
        id=d.id,
        tenant_id=d.tenant_id,
        conversation_id=d.conversation_id,
        response_draft_id=d.response_draft_id,
        channel=d.channel,
        status=d.status,
        idempotency_key=d.idempotency_key,
        subject=d.subject,
        attempt_count=d.attempt_count,
        next_retry_at=d.next_retry_at,
        provider_message_id=d.provider_message_id,
        provider_response_metadata=d.provider_response_metadata,
        last_error=d.last_error,
        sent_at=d.sent_at,
    )


def _to_draft_detail(d: ResponseDraft) -> ResponseDraftDetail:
    return ResponseDraftDetail(
        id=d.id,
        tenant_id=d.tenant_id,
        agent_run_id=d.agent_run_id,
        conversation_id=d.conversation_id,
        subject=d.subject,
        body=d.body,
        edited_subject=d.edited_subject,
        edited_body=d.edited_body,
        effective_subject=d.effective_subject,
        effective_body=d.effective_body,
        status=d.status,
        requires_human_approval=d.requires_human_approval,
        reviewed_by_user_id=d.reviewed_by_user_id,
        rejection_reason=d.rejection_reason,
        reviewed_at=d.reviewed_at,
        created_at=d.created_at,
    )


@router.get("/customers/{customer_id}", response_model=CustomerSummary)
async def get_customer(
    customer_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> CustomerSummary:
    """Fetch a customer strictly within the authenticated tenant scope."""
    async with uow_factory() as uow:
        customer = await uow.customers.get_by_id(tenant_id=ctx.tenant_id, customer_id=customer_id)
    if customer is None:
        raise ResourceNotFoundError("Customer not found.")
    return CustomerSummary(
        id=customer.id,
        tenant_id=customer.tenant_id,
        email=customer.email,
        name=customer.name,
        locale=customer.locale,
    )


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    status: ConversationStatus | None = None,
    priority: ConversationPriority | None = None,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    conversation_service: ConversationService = Depends(get_conversation_service),  # noqa: B008
) -> list[ConversationSummary]:
    """List inbox conversations strictly scoped to the authenticated tenant."""
    conversations = await conversation_service.list_inbox(
        ctx,
        status=status,
        priority=priority,
    )
    return [
        ConversationSummary(
            id=c.id,
            tenant_id=c.tenant_id,
            channel=c.channel,
            customer_id=c.customer_id,
            subject=c.subject,
            status=c.status,
            priority=c.priority,
            last_message_at=c.last_message_at,
        )
        for c in conversations
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> ConversationDetail:
    """Fetch a conversation with messages, drafts, and outbound delivery statuses."""
    async with uow_factory() as uow:
        conv = await uow.conversations.get_by_id(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        if conv is None:
            raise ResourceNotFoundError("Conversation not found.")
        messages = await uow.messages.list_by_conversation(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        drafts = await uow.response_drafts.list_by_conversation(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        deliveries = await uow.outbound_deliveries.list_by_tenant(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
    latest_delivery = deliveries[0] if deliveries else None
    return ConversationDetail(
        id=conv.id,
        tenant_id=conv.tenant_id,
        channel=conv.channel,
        customer_id=conv.customer_id,
        subject=conv.subject,
        status=conv.status,
        priority=conv.priority,
        last_message_at=conv.last_message_at,
        latest_delivery_status=latest_delivery.status if latest_delivery else None,
        latest_delivery_error=latest_delivery.last_error if latest_delivery else None,
        messages=[_to_message_summary(m) for m in messages],
        drafts=[_to_draft_detail(d) for d in drafts],
        deliveries=[_to_delivery_summary(d) for d in deliveries],
    )


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageSummary])
async def list_conversation_messages(
    conversation_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> list[MessageSummary]:
    """List messages for a conversation strictly within the authenticated tenant scope."""
    async with uow_factory() as uow:
        conv = await uow.conversations.get_by_id(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        if conv is None:
            raise ResourceNotFoundError("Conversation not found.")
        messages = await uow.messages.list_by_conversation(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
    return [_to_message_summary(m) for m in messages]


@router.get(
    "/conversations/{conversation_id}/deliveries",
    response_model=list[OutboundDeliverySummary],
)
async def list_conversation_deliveries(
    conversation_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> list[OutboundDeliverySummary]:
    """List outbound deliveries and delivery statuses for a conversation in tenant scope."""
    async with uow_factory() as uow:
        conv = await uow.conversations.get_by_id(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        if conv is None:
            raise ResourceNotFoundError("Conversation not found.")
        deliveries = await uow.outbound_deliveries.list_by_tenant(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
    return [_to_delivery_summary(d) for d in deliveries]


@router.get("/drafts", response_model=list[ResponseDraftDetail])
async def list_drafts(
    draft_status: ResponseDraftStatus | None = None,
    conversation_id: UUID | None = None,
    limit: int = 50,
    offset: int = 0,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> list[ResponseDraftDetail]:
    """List response drafts strictly within the authenticated tenant scope."""
    drafts = await approval_service.list_drafts(
        ctx,
        status=draft_status,
        conversation_id=conversation_id,
        limit=limit,
        offset=offset,
    )
    return [_to_draft_detail(d) for d in drafts]


@router.get("/drafts/{draft_id}", response_model=ResponseDraftDetail)
async def get_draft(
    draft_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> ResponseDraftDetail:
    """View a single AI response draft (preserving original and edited values)."""
    draft = await approval_service.get_draft(ctx, draft_id=draft_id)
    return _to_draft_detail(draft)


@router.patch("/drafts/{draft_id}", response_model=ResponseDraftDetail)
async def edit_draft(
    draft_id: UUID,
    payload: EditDraftRequest,
    principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> ResponseDraftDetail:
    """Edit draft subject and/or body while preserving the original AI-generated draft."""
    fields_set = payload.model_fields_set
    draft = await approval_service.edit_draft(
        ctx,
        draft_id=draft_id,
        editor_user_id=principal.user_id,
        edited_subject=payload.edited_subject,
        edited_body=payload.edited_body,
        set_subject="edited_subject" in fields_set,
        set_body="edited_body" in fields_set,
    )
    return _to_draft_detail(draft)


@router.post("/drafts/{draft_id}/approve", response_model=ResponseDraftSummary)
async def approve_draft(
    draft_id: UUID,
    payload: ApproveDraftRequest,
    principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> ResponseDraftSummary:
    """Approve (with optional subject/body edits) an AI response draft in tenant scope."""
    draft = await approval_service.approve_draft(
        ctx,
        draft_id=draft_id,
        reviewer_user_id=principal.user_id,
        edited_subject=payload.edited_subject,
        edited_body=payload.edited_body,
    )
    return ResponseDraftSummary(
        id=draft.id,
        tenant_id=draft.tenant_id,
        conversation_id=draft.conversation_id,
        status=draft.status,
        reviewed_by_user_id=draft.reviewed_by_user_id,
        edited_subject=draft.edited_subject,
        edited_body=draft.edited_body,
        rejection_reason=draft.rejection_reason,
        reviewed_at=draft.reviewed_at,
    )


@router.post("/drafts/{draft_id}/reject", response_model=ResponseDraftSummary)
async def reject_draft(
    draft_id: UUID,
    payload: RejectDraftRequest,
    principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> ResponseDraftSummary:
    """Reject a response draft with reason and record the reviewing human agent."""
    draft = await approval_service.reject_draft(
        ctx,
        draft_id=draft_id,
        reviewer_user_id=principal.user_id,
        rejection_reason=payload.rejection_reason,
    )
    return ResponseDraftSummary(
        id=draft.id,
        tenant_id=draft.tenant_id,
        conversation_id=draft.conversation_id,
        status=draft.status,
        reviewed_by_user_id=draft.reviewed_by_user_id,
        edited_subject=draft.edited_subject,
        edited_body=draft.edited_body,
        rejection_reason=draft.rejection_reason,
        reviewed_at=draft.reviewed_at,
    )


@router.post(
    "/drafts/{draft_id}/send",
    response_model=SendDraftResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def send_approved_draft(
    draft_id: UUID,
    principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    approval_service: ApprovalService = Depends(get_approval_service),  # noqa: B008
) -> SendDraftResponse:
    """Queue an approved draft into the transactional outbox for outbound email delivery."""
    draft, delivery = await approval_service.send_draft(
        ctx,
        draft_id=draft_id,
        sender_user_id=principal.user_id,
    )
    return SendDraftResponse(
        draft=_to_draft_detail(draft),
        delivery=_to_delivery_summary(delivery),
    )


@router.post(
    "/conversations/{conversation_id}/reply",
    response_model=OutboundDeliverySummary,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reply_to_conversation(
    conversation_id: UUID,
    payload: ReplyConversationRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    delivery_service: OutboundDeliveryService = Depends(get_outbound_delivery_service),  # noqa: B008
) -> OutboundDeliverySummary:
    """Queue a threaded outbound reply without blocking the HTTP request on SMTP."""
    idempotency_key = payload.idempotency_key or f"reply:{conversation_id}:{uuid4()}"
    delivery = await delivery_service.queue_delivery(
        ctx,
        conversation_id=conversation_id,
        idempotency_key=idempotency_key,
        body_text=payload.body_text,
        body_html=payload.body_html,
        subject=payload.subject,
    )
    return _to_delivery_summary(delivery)


@router.get("/deliveries", response_model=list[OutboundDeliverySummary])
async def list_deliveries(
    delivery_status: OutboundDeliveryStatus | None = None,
    conversation_id: UUID | None = None,
    limit: int = 50,
    offset: int = 0,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    delivery_service: OutboundDeliveryService = Depends(get_outbound_delivery_service),  # noqa: B008
) -> list[OutboundDeliverySummary]:
    """List outbound deliveries (including failed deliveries and errors) for the dashboard."""
    deliveries = await delivery_service.list_deliveries(
        ctx,
        status=delivery_status,
        conversation_id=conversation_id,
        limit=limit,
        offset=offset,
    )
    return [_to_delivery_summary(d) for d in deliveries]


@router.get("/deliveries/{delivery_id}", response_model=OutboundDeliverySummary)
async def get_delivery_status(
    delivery_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> OutboundDeliverySummary:
    """Inspect outbound delivery status strictly within the authenticated tenant scope."""
    async with uow_factory() as uow:
        delivery = await uow.outbound_deliveries.get_by_id(
            tenant_id=ctx.tenant_id,
            delivery_id=delivery_id,
        )
    if delivery is None:
        raise ResourceNotFoundError("Outbound delivery not found.")
    return _to_delivery_summary(delivery)


@router.get("/audit-events", response_model=list[AuditEventSummary])
async def list_audit_events(
    resource_type: str | None = None,
    resource_id: str | None = None,
    limit: int = 100,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> list[AuditEventSummary]:
    """List tenant-scoped audit log entries for approvals, edits, and outbound deliveries."""
    async with uow_factory() as uow:
        events = await uow.audit_events.list_by_tenant(
            tenant_id=ctx.tenant_id,
            resource_type=resource_type,
            resource_id=resource_id,
            limit=limit,
        )
    return [
        AuditEventSummary(
            id=e.id,
            tenant_id=e.tenant_id,
            actor_type=e.actor_type,
            actor_id=e.actor_id,
            event_type=e.event_type,
            resource_type=e.resource_type,
            resource_id=e.resource_id,
            details=e.details,
            occurred_at=e.occurred_at,
        )
        for e in events
    ]


@router.post("/knowledge/retrieve", response_model=KnowledgeRetrieveResponse)
async def retrieve_knowledge(
    payload: KnowledgeRetrieveRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    retriever: KnowledgeRetriever = Depends(get_knowledge_retriever),  # noqa: B008
) -> KnowledgeRetrieveResponse:
    """Query tenant-scoped hybrid knowledge retrieval (zero cross-tenant leakage)."""
    result = await retriever.retrieve(
        ctx,
        RetrievalQuery(
            tenant_id=ctx.tenant_id,
            query_text=payload.query_text,
            top_k=payload.top_k,
            min_score=payload.min_score,
            document_types=payload.document_types,
            access_scopes=[KnowledgeAccessScope.PUBLIC],
            use_reranker=payload.use_reranker,
        ),
    )
    return KnowledgeRetrieveResponse(
        tenant_id=result.tenant_id,
        query_text=result.query_text,
        has_relevant_evidence=result.diagnostics.has_relevant_evidence,
        passages=[
            RetrievedPassageSummary(
                document_id=c.document_id,
                chunk_id=c.chunk_id,
                chunk_index=c.chunk_index,
                document_title=c.document_title,
                filename=c.source_document.filename,
                document_type=c.source_document.document_type,
                access_scope=c.source_document.access_scope,
                source_uri=c.source_uri,
                content=c.content,
                score=c.score,
                retrieval_method=str(c.retrieval_method),
                heading=c.heading,
                page_number=c.page_number,
            )
            for c in result.chunks
        ],
        diagnostics=result.diagnostics,
    )


@router.post(
    "/conversations/inbound",
    response_model=AgentTriageResultResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_and_triage_inbound_message(
    payload: InboundMessageTriageRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
    conversation_service: ConversationService = Depends(get_conversation_service),  # noqa: B008
    orchestrator: SupportAgentOrchestrator = Depends(get_support_agent_orchestrator),  # noqa: B008
) -> AgentTriageResultResponse:
    """Ingest a channel-agnostic inbound message and optionally run the AI support agent."""
    async with uow_factory() as uow:
        accounts = await uow.channel_accounts.list_by_tenant(ctx.tenant_id, channel=payload.channel)
    active_account = next((a for a in accounts if a.status == AccountStatus.ACTIVE), None)
    if active_account is None:
        raise ResourceNotFoundError(
            f"No active {payload.channel} channel account configured for tenant."
        )

    now = utc_now()
    ext_id = payload.external_message_id or f"api-{uuid4()}"
    thread_key = payload.thread_key or f"api-thread-{uuid4()}"
    normalized_msg = NormalizedMessage(
        tenant_id=ctx.tenant_id,
        channel=payload.channel,
        channel_account_id=active_account.id,
        external_message_id=ext_id,
        direction=MessageDirection.INBOUND,
        message_type=MessageType.TEXT,
        customer_identity=CustomerIdentity(
            channel=payload.channel,
            external_identity=payload.sender_identifier.strip().lower(),
            display_name=payload.sender_display_name,
            is_verified=False,
        ),
        sender=Participant(
            role=ParticipantRole.CUSTOMER,
            identifier=payload.sender_identifier.strip().lower(),
            display_name=payload.sender_display_name,
        ),
        recipients=[
            Participant(
                role=ParticipantRole.SYSTEM,
                identifier=active_account.external_account_ref,
                display_name=active_account.display_name,
            )
        ],
        text_content=payload.text_content,
        timestamps=MessageTimestamps(occurred_at=now, received_at=now, ingested_at=now),
        threading=ThreadingMetadata(
            thread_key=thread_key,
            root_external_message_id=ext_id,
            topic=payload.subject,
        ),
        delivery=DeliveryMetadata(status=DeliveryStatus.RECEIVED),
    )

    _customer, conv, persisted_msg, _atts = await conversation_service.ingest_normalized_message(
        ctx, normalized_msg
    )

    if not payload.run_agent:
        return AgentTriageResultResponse(
            tenant_id=ctx.tenant_id,
            conversation_id=conv.id,
            message_id=persisted_msg.id,
        )

    outcome = await orchestrator.run_for_message(
        ctx,
        conversation_id=conv.id,
        incoming_message_id=persisted_msg.id,
        normalized_message=normalized_msg,
    )
    return AgentTriageResultResponse(
        tenant_id=ctx.tenant_id,
        conversation_id=conv.id,
        message_id=persisted_msg.id,
        agent_run_id=outcome.agent_run_id,
        response_draft_id=outcome.response_draft_id,
        thread_id=outcome.thread_id,
        prompt_version=outcome.prompt_version,
        reused_existing=outcome.reused_existing,
        response=outcome.response,
    )


@router.post("/conversations/{conversation_id}/triage", response_model=AgentTriageResultResponse)
async def triage_conversation(
    conversation_id: UUID,
    payload: TriageConversationRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
    orchestrator: SupportAgentOrchestrator = Depends(get_support_agent_orchestrator),  # noqa: B008
) -> AgentTriageResultResponse:
    """Run the LangGraph support agent on an existing conversation's inbound message."""
    async with uow_factory() as uow:
        conv = await uow.conversations.get_by_id(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        if conv is None:
            raise ResourceNotFoundError("Conversation not found.")
        messages = await uow.messages.list_by_conversation(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )

    target_message_id = payload.message_id
    if target_message_id is None:
        inbound = next(
            (m for m in reversed(messages) if m.direction == MessageDirection.INBOUND),
            None,
        )
        if inbound is None:
            raise DomainValidationError("Conversation has no inbound message to triage.")
        target_message_id = inbound.id

    outcome = await orchestrator.run_for_message(
        ctx,
        conversation_id=conversation_id,
        incoming_message_id=target_message_id,
        force_rerun=payload.force_rerun,
    )
    return AgentTriageResultResponse(
        tenant_id=ctx.tenant_id,
        conversation_id=conversation_id,
        message_id=target_message_id,
        agent_run_id=outcome.agent_run_id,
        response_draft_id=outcome.response_draft_id,
        thread_id=outcome.thread_id,
        prompt_version=outcome.prompt_version,
        reused_existing=outcome.reused_existing,
        response=outcome.response,
    )


@router.get("/conversations/{conversation_id}/agent-runs", response_model=list[AgentRunSummary])
async def list_conversation_agent_runs(
    conversation_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> list[AgentRunSummary]:
    """List AI agent runs for a conversation strictly within tenant scope."""
    async with uow_factory() as uow:
        conv = await uow.conversations.get_by_id(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        if conv is None:
            raise ResourceNotFoundError("Conversation not found.")
        runs = await uow.agent_runs.list_by_conversation(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
    return [
        AgentRunSummary(
            id=r.id,
            tenant_id=r.tenant_id,
            conversation_id=r.conversation_id,
            trigger_message_id=r.trigger_message_id,
            status=r.status,
            model_provider=r.model_provider,
            model_name=r.model_name,
            prompt_version=r.prompt_version,
            intent=r.intent,
            category=r.category,
            priority=r.priority,
            decision_status=r.decision_status,
            escalation_reason=r.escalation_reason,
            confidence_score=r.confidence_score,
            referenced_sources=r.referenced_sources,
            created_at=r.created_at,
            completed_at=r.completed_at,
        )
        for r in runs
    ]


@router.get("/conversations/{conversation_id}/drafts", response_model=list[ResponseDraftDetail])
async def list_conversation_drafts(
    conversation_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_support_staff),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    uow_factory: Callable[[], UnitOfWork] = Depends(get_uow_factory),  # noqa: B008
) -> list[ResponseDraftDetail]:
    """List AI response drafts for a conversation strictly within tenant scope."""
    async with uow_factory() as uow:
        conv = await uow.conversations.get_by_id(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
        if conv is None:
            raise ResourceNotFoundError("Conversation not found.")
        drafts = await uow.response_drafts.list_by_conversation(
            tenant_id=ctx.tenant_id, conversation_id=conversation_id
        )
    return [_to_draft_detail(d) for d in drafts]
