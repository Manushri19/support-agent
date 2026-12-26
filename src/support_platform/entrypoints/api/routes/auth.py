"""Authentication, session cookie lifecycle, and invitation-acceptance API routes."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, cast
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from support_platform.config.settings import Settings
from support_platform.core.domain.entities import AuthenticatedPrincipal
from support_platform.core.domain.enums import MembershipRole
from support_platform.entrypoints.api.dependencies import (
    get_auth_service,
    get_current_principal,
    get_settings_dep,
)
from support_platform.modules.auth.service import AuthService

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)
    tenant_slug: str | None = Field(default=None, min_length=1, max_length=128)


class AuthUserResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: UUID
    email: str
    full_name: str | None
    tenant_id: UUID
    role: MembershipRole


class AcceptInvitationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=16, max_length=512)
    password: str = Field(min_length=8, max_length=256)
    full_name: str | None = Field(default=None, max_length=255)


class AcceptInvitationResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: UUID
    email: str
    tenant_id: UUID
    role: MembershipRole


class LogoutResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str


class LogoutAllResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    revoked_sessions: int


def _set_auth_cookies(
    response: Response,
    *,
    settings: Settings,
    raw_session_token: str,
    raw_csrf_token: str,
    expires_at: datetime,
) -> None:
    samesite = cast(Literal["lax", "strict", "none"], settings.cookie_samesite.lower())
    max_age = settings.session_ttl_minutes * 60
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_session_token,
        max_age=max_age,
        expires=expires_at,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=samesite,
    )
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=raw_csrf_token,
        max_age=max_age,
        expires=expires_at,
        path="/",
        secure=settings.cookie_secure,
        httponly=False,
        samesite=samesite,
    )


def _clear_auth_cookies(response: Response, *, settings: Settings) -> None:
    samesite = cast(Literal["lax", "strict", "none"], settings.cookie_samesite.lower())
    response.delete_cookie(
        key=settings.session_cookie_name,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=samesite,
    )
    response.delete_cookie(
        key=settings.csrf_cookie_name,
        path="/",
        secure=settings.cookie_secure,
        httponly=False,
        samesite=samesite,
    )


@router.post("/login", response_model=AuthUserResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> AuthUserResponse:
    """Authenticate credentials and issue HttpOnly/SameSite/Secure session + CSRF cookies."""
    client_ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")
    result = await auth_service.login(
        email=payload.email,
        password=payload.password,
        tenant_slug=payload.tenant_slug,
        client_ip=client_ip,
        user_agent=user_agent,
    )
    _set_auth_cookies(
        response,
        settings=settings,
        raw_session_token=result.raw_session_token,
        raw_csrf_token=result.raw_csrf_token,
        expires_at=result.expires_at,
    )
    return AuthUserResponse(
        user_id=result.principal.user_id,
        email=result.principal.email,
        full_name=result.principal.full_name,
        tenant_id=result.principal.tenant_id,
        role=result.principal.role,
    )


@router.post("/logout", response_model=LogoutResponse)
async def logout(
    response: Response,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),  # noqa: B008
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> LogoutResponse:
    """Revoke the active server-side session and clear auth cookies."""
    await auth_service.logout(principal)
    _clear_auth_cookies(response, settings=settings)
    return LogoutResponse(status="logged_out")


@router.post("/logout-all", response_model=LogoutAllResponse)
async def logout_all(
    response: Response,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),  # noqa: B008
    settings: Settings = Depends(get_settings_dep),  # noqa: B008
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> LogoutAllResponse:
    """Revoke all active sessions for the current user in the tenant."""
    revoked = await auth_service.logout_all(principal)
    _clear_auth_cookies(response, settings=settings)
    return LogoutAllResponse(revoked_sessions=revoked)


@router.get("/me", response_model=AuthUserResponse)
async def get_me(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),  # noqa: B008
) -> AuthUserResponse:
    """Return safe authenticated user profile and server-derived tenant/role."""
    return AuthUserResponse(
        user_id=principal.user_id,
        email=principal.email,
        full_name=principal.full_name,
        tenant_id=principal.tenant_id,
        role=principal.role,
    )


@router.post(
    "/invitations/accept",
    response_model=AcceptInvitationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def accept_invitation(
    payload: AcceptInvitationRequest,
    auth_service: AuthService = Depends(get_auth_service),  # noqa: B008
) -> AcceptInvitationResponse:
    """Complete invitation-only account registration (no public signup exists)."""
    user, membership = await auth_service.accept_invitation(
        raw_token=payload.token,
        password=payload.password,
        full_name=payload.full_name,
    )
    return AcceptInvitationResponse(
        user_id=user.id,
        email=user.email,
        tenant_id=membership.tenant_id,
        role=membership.role,
    )
