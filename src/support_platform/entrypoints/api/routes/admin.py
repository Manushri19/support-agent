"""Tenant-admin routes: user invitations, membership management, config, and knowledge."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from support_platform.core.domain.entities import AuthenticatedPrincipal, KnowledgeDocument
from support_platform.core.domain.enums import (
    AccountStatus,
    KnowledgeAccessScope,
    KnowledgeDocumentStatus,
    MembershipRole,
    MembershipStatus,
)
from support_platform.entrypoints.api.dependencies import (
    get_auth_service,
    get_knowledge_service,
    get_tenancy_service,
    get_tenant_context,
    require_roles,
)
from support_platform.modules.auth.service import AuthService
from support_platform.modules.knowledge.service import KnowledgeService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.types import TenantContext

router = APIRouter(prefix="/api/v1", tags=["tenant-admin"])

_require_tenant_admin = require_roles(MembershipRole.TENANT_ADMIN)


class CreateInvitationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    role: MembershipRole = MembershipRole.SUPPORT_AGENT


class InvitationCreatedResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    invitation_id: UUID
    tenant_id: UUID
    email: str
    role: MembershipRole
    expires_at: datetime
    invite_token: str


class MembershipResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    user_id: UUID
    role: MembershipRole
    status: MembershipStatus


class CreateEmailAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(min_length=1, max_length=255)
    provider: str = Field(min_length=1, max_length=64)
    email_address: str = Field(min_length=3, max_length=320)
    configuration_reference: str = Field(min_length=6, max_length=4096)


class EmailAccountSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    provider: str
    email_address: str
    status: AccountStatus


class RegisterKnowledgeDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    title: str = Field(min_length=1, max_length=256)
    source_type: str = Field(default="upload", min_length=1, max_length=64)
    source_uri: str | None = Field(default=None, max_length=1024)
    document_type: str = Field(default="general", min_length=1, max_length=64)
    access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC
    mime_type: str = Field(min_length=1, max_length=128)
    storage_key: str = Field(min_length=1, max_length=1024)
    content_hash: str = Field(min_length=64, max_length=64)


class KnowledgeDocumentSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    filename: str
    title: str
    document_type: str = "general"
    access_scope: KnowledgeAccessScope = KnowledgeAccessScope.PUBLIC
    mime_type: str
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


class DocumentChunkSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    token_count: int
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    embedding_version: str | None = None
    metadata: dict[str, JsonValue]


def _to_document_summary(doc: KnowledgeDocument) -> KnowledgeDocumentSummary:
    return KnowledgeDocumentSummary(
        id=doc.id,
        tenant_id=doc.tenant_id,
        filename=doc.filename,
        title=doc.title,
        document_type=doc.document_type,
        access_scope=doc.access_scope,
        mime_type=doc.mime_type,
        content_hash=doc.content_hash,
        status=doc.status,
        version=doc.version,
        parent_document_id=doc.parent_document_id,
        chunk_count=doc.chunk_count,
        embedding_model=doc.embedding_model,
        embedding_dimension=doc.embedding_dimension,
        embedding_version=doc.embedding_version,
        error_message=doc.error_message,
        deleted_at=doc.deleted_at,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post(
    "/users/invitations",
    response_model=InvitationCreatedResponse,
    status_code=status.HTTP_201_CREATED,
)
async def invite_user(
    payload: CreateInvitationRequest,
    principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> InvitationCreatedResponse:
    """Invite a new user into the admin's tenant (tenant_admin only)."""
    invitation, raw_token = await auth_service.create_invitation(
        ctx,
        email=payload.email,
        role=payload.role,
        invited_by_user_id=principal.user_id,
    )
    return InvitationCreatedResponse(
        invitation_id=invitation.id,
        tenant_id=invitation.tenant_id,
        email=invitation.email,
        role=invitation.role,
        expires_at=invitation.expires_at,
        invite_token=raw_token,
    )


@router.get("/users", response_model=list[MembershipResponse])
async def list_tenant_users(
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> list[MembershipResponse]:
    """List memberships scoped exclusively to the authenticated admin's tenant."""
    memberships = await auth_service.list_tenant_memberships(ctx)
    return [
        MembershipResponse(
            id=m.id,
            tenant_id=m.tenant_id,
            user_id=m.user_id,
            role=m.role,
            status=m.status,
        )
        for m in memberships
    ]


@router.post("/users/{user_id}/revoke")
async def revoke_user_access(
    user_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> dict[str, int]:
    """Revoke a tenant member's access and invalidate all their active sessions."""
    revoked = await auth_service.revoke_member_access(ctx, target_user_id=user_id)
    return {"revoked_sessions": revoked}


@router.post(
    "/config/email-accounts",
    response_model=EmailAccountSummary,
    status_code=status.HTTP_201_CREATED,
)
async def create_email_account(
    payload: CreateEmailAccountRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    tenancy_service: TenancyService = Depends(get_tenancy_service),  # noqa: B008
) -> EmailAccountSummary:
    """Register a tenant email account configuration reference (tenant_admin only)."""
    _, account = await tenancy_service.register_email_account(
        ctx,
        display_name=payload.display_name,
        provider=payload.provider,
        email_address=payload.email_address,
        configuration_reference=payload.configuration_reference,
    )
    return EmailAccountSummary(
        id=account.id,
        tenant_id=account.tenant_id,
        provider=account.provider,
        email_address=account.email_address,
        status=account.status,
    )


@router.get("/config/email-accounts", response_model=list[EmailAccountSummary])
async def list_email_accounts(
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    tenancy_service: TenancyService = Depends(get_tenancy_service),  # noqa: B008
) -> list[EmailAccountSummary]:
    """List email accounts configured for the authenticated tenant (tenant_admin only)."""
    accounts = await tenancy_service.list_email_accounts(ctx)
    return [
        EmailAccountSummary(
            id=a.id,
            tenant_id=a.tenant_id,
            provider=a.provider,
            email_address=a.email_address,
            status=a.status,
        )
        for a in accounts
    ]


@router.post(
    "/knowledge/documents/upload",
    response_model=KnowledgeDocumentSummary,
    status_code=status.HTTP_201_CREATED,
)
async def upload_knowledge_document(
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    source_uri: Annotated[str | None, Form()] = None,
    document_type: Annotated[str, Form()] = "general",
    access_scope: Annotated[KnowledgeAccessScope, Form()] = KnowledgeAccessScope.PUBLIC,
    replaces_document_id: Annotated[UUID | None, Form()] = None,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> KnowledgeDocumentSummary:
    """Upload a PDF, DOCX, TXT, Markdown, or HTML file to MinIO and queue async ingestion."""
    content_bytes = await file.read()
    doc = await knowledge_service.upload_document(
        ctx,
        filename=file.filename or "document.txt",
        content_type=file.content_type,
        content_bytes=content_bytes,
        title=title,
        source_uri=source_uri,
        document_type=document_type,
        access_scope=access_scope,
        replaces_document_id=replaces_document_id,
    )
    return _to_document_summary(doc)


@router.post(
    "/knowledge/documents",
    response_model=KnowledgeDocumentSummary,
    status_code=status.HTTP_201_CREATED,
)
async def register_knowledge_document(
    payload: RegisterKnowledgeDocumentRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> KnowledgeDocumentSummary:
    """Register a tenant knowledge document for indexing (tenant_admin only)."""
    doc = await knowledge_service.register_document(
        ctx,
        filename=payload.filename,
        title=payload.title,
        source_type=payload.source_type,
        source_uri=payload.source_uri,
        document_type=payload.document_type,
        access_scope=payload.access_scope,
        mime_type=payload.mime_type,
        storage_key=payload.storage_key,
        content_hash=payload.content_hash,
    )
    return _to_document_summary(doc)


@router.get("/knowledge/documents", response_model=list[KnowledgeDocumentSummary])
async def list_knowledge_documents(
    include_deleted: bool = False,
    doc_status: KnowledgeDocumentStatus | None = None,
    document_type: str | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> list[KnowledgeDocumentSummary]:
    """List knowledge documents scoped to the authenticated admin's tenant."""
    docs = await knowledge_service.list_documents(
        ctx,
        include_deleted=include_deleted,
        status=doc_status,
        document_type=document_type,
        access_scope=access_scope,
    )
    return [_to_document_summary(d) for d in docs]


@router.get("/knowledge/documents/{document_id}", response_model=KnowledgeDocumentSummary)
async def get_knowledge_document(
    document_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> KnowledgeDocumentSummary:
    """Fetch a single knowledge document strictly within the authenticated tenant."""
    doc = await knowledge_service.get_document(ctx, document_id=document_id)
    return _to_document_summary(doc)


@router.get("/knowledge/documents/{document_id}/chunks", response_model=list[DocumentChunkSummary])
async def list_knowledge_document_chunks(
    document_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> list[DocumentChunkSummary]:
    """Inspect indexed chunks and structural metadata for a tenant knowledge document."""
    chunks = await knowledge_service.list_document_chunks(ctx, document_id=document_id)
    return [
        DocumentChunkSummary(
            id=c.id,
            tenant_id=c.tenant_id,
            document_id=c.document_id,
            chunk_index=c.chunk_index,
            content=c.content,
            token_count=c.token_count,
            embedding_model=c.embedding_model,
            embedding_dimension=c.embedding_dimension,
            embedding_version=c.embedding_version,
            metadata=c.metadata,
        )
        for c in chunks
    ]


@router.post(
    "/knowledge/documents/{document_id}/reindex",
    response_model=KnowledgeDocumentSummary,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reindex_knowledge_document(
    document_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> KnowledgeDocumentSummary:
    """Trigger asynchronous re-indexing for an existing tenant knowledge document."""
    doc = await knowledge_service.request_reindex(ctx, document_id=document_id)
    return _to_document_summary(doc)


@router.delete("/knowledge/documents/{document_id}", response_model=KnowledgeDocumentSummary)
async def delete_knowledge_document(
    document_id: UUID,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),  # noqa: B008
) -> KnowledgeDocumentSummary:
    """Delete a knowledge document, purge its chunks from pgvector, and remove stored file."""
    doc = await knowledge_service.delete_document(ctx, document_id=document_id)
    return _to_document_summary(doc)


class TenantSettingsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    auto_send_enabled: bool
    auto_send_min_confidence: float
    escalation_email: str | None
    default_locale: str
    retention_days: int


class UpdateTenantSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_send_enabled: bool | None = None
    auto_send_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    escalation_email: str | None = Field(default=None, max_length=320)
    default_locale: str | None = Field(default=None, min_length=2, max_length=16)


@router.get("/config/settings", response_model=TenantSettingsResponse)
async def get_tenant_settings(
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    tenancy_service: TenancyService = Depends(get_tenancy_service),  # noqa: B008
) -> TenantSettingsResponse:
    """Read tenant-level automation and safety settings (tenant_admin only)."""
    settings = await tenancy_service.get_settings(ctx)
    return TenantSettingsResponse(
        id=settings.id,
        tenant_id=settings.tenant_id,
        auto_send_enabled=settings.auto_send_enabled,
        auto_send_min_confidence=settings.auto_send_min_confidence,
        escalation_email=settings.escalation_email,
        default_locale=settings.default_locale,
        retention_days=settings.retention_days,
    )


@router.patch("/config/settings", response_model=TenantSettingsResponse)
async def update_tenant_settings(
    payload: UpdateTenantSettingsRequest,
    _principal: AuthenticatedPrincipal = Depends(_require_tenant_admin),  # noqa: B008
    ctx: TenantContext = Depends(get_tenant_context),  # noqa: B008
    tenancy_service: TenancyService = Depends(get_tenancy_service),  # noqa: B008
) -> TenantSettingsResponse:
    """Configure tenant-level auto-send settings (disabled by default; tenant_admin only)."""
    settings = await tenancy_service.update_settings(
        ctx,
        auto_send_enabled=payload.auto_send_enabled,
        auto_send_min_confidence=payload.auto_send_min_confidence,
        escalation_email=payload.escalation_email,
        default_locale=payload.default_locale,
    )
    return TenantSettingsResponse(
        id=settings.id,
        tenant_id=settings.tenant_id,
        auto_send_enabled=settings.auto_send_enabled,
        auto_send_min_confidence=settings.auto_send_min_confidence,
        escalation_email=settings.escalation_email,
        default_locale=settings.default_locale,
        retention_days=settings.retention_days,
    )
