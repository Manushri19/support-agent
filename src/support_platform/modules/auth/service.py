"""Secure authentication, opaque session lifecycle, lockout protection, and invitations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

from support_platform.core.domain.entities import (
    AuthenticatedPrincipal,
    Membership,
    User,
    UserInvitation,
)
from support_platform.core.domain.enums import (
    MembershipRole,
    MembershipStatus,
    TenantStatus,
    UserStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import (
    AuthenticationError,
    DomainValidationError,
    RateLimitExceededError,
    ResourceNotFoundError,
)
from support_platform.shared.security import (
    generate_opaque_token,
    hash_password,
    hash_token,
    verify_password,
)
from support_platform.shared.types import ActorType, TenantContext, utc_now

_DUMMY_ARGON2_HASH = hash_password("dummy-timing-equalizer-password-never-used")


@dataclass(frozen=True, slots=True)
class AuthPolicyConfig:
    session_ttl_minutes: int = 480
    invitation_ttl_hours: int = 72
    max_failed_attempts: int = 5
    lockout_seconds: int = 900
    ip_rate_limit_max: int = 20
    ip_rate_limit_window_seconds: int = 60


@dataclass(frozen=True, slots=True)
class LoginResult:
    principal: AuthenticatedPrincipal
    raw_session_token: str
    raw_csrf_token: str
    expires_at: datetime


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=utc_now().tzinfo)
    return dt


class AuthService:
    """Manages session-based auth, login rate limiting, and invitation-only onboarding."""

    def __init__(
        self,
        uow_factory: Callable[[], UnitOfWork],
        *,
        policy: AuthPolicyConfig | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._policy = policy or AuthPolicyConfig()

    async def _check_rate_limits(
        self,
        uow: UnitOfWork,
        *,
        email_hash: str,
        ip_hash: str | None,
        now: datetime,
    ) -> None:
        if ip_hash is not None:
            ip_state = await uow.auth_rate_limits.get(scope="ip", identifier_hash=ip_hash)
            if ip_state is not None and ip_state.locked_until is not None:
                locked_until = _ensure_utc(ip_state.locked_until)
                if locked_until > now:
                    retry_after = max(1, int((locked_until - now).total_seconds()))
                    raise RateLimitExceededError(
                        "Too many login attempts. Please try again later.",
                        retry_after_seconds=retry_after,
                    )

        email_state = await uow.auth_rate_limits.get(scope="email", identifier_hash=email_hash)
        if email_state is not None and email_state.locked_until is not None:
            locked_until = _ensure_utc(email_state.locked_until)
            if locked_until > now:
                retry_after = max(1, int((locked_until - now).total_seconds()))
                raise RateLimitExceededError(
                    "Account temporarily locked due to repeated failed logins.",
                    retry_after_seconds=retry_after,
                )

    async def _record_failure(
        self,
        *,
        email_hash: str,
        ip_hash: str | None,
        now: datetime,
    ) -> None:
        async with self._uow_factory() as uow:
            await uow.auth_rate_limits.record_attempt(
                scope="email",
                identifier_hash=email_hash,
                now=now,
                window_seconds=self._policy.lockout_seconds,
                max_attempts=self._policy.max_failed_attempts,
                lockout_seconds=self._policy.lockout_seconds,
            )
            if ip_hash is not None:
                await uow.auth_rate_limits.record_attempt(
                    scope="ip",
                    identifier_hash=ip_hash,
                    now=now,
                    window_seconds=self._policy.ip_rate_limit_window_seconds,
                    max_attempts=self._policy.ip_rate_limit_max,
                    lockout_seconds=self._policy.ip_rate_limit_window_seconds,
                )

    async def login(
        self,
        *,
        email: str,
        password: str,
        tenant_slug: str | None = None,
        client_ip: str | None = None,
        user_agent: str | None = None,
    ) -> LoginResult:
        """Authenticate user credentials, enforce lockout/rate limits, and issue session."""
        normalized_email = email.strip().lower()
        email_hash = hash_token(normalized_email)
        ip_hash = hash_token(client_ip) if client_ip else None
        now = utc_now()

        # Check rate limit / lockout before touching password verification.
        async with self._uow_factory() as uow:
            await self._check_rate_limits(uow, email_hash=email_hash, ip_hash=ip_hash, now=now)
            user = await uow.users.get_by_email(normalized_email)

        if user is None or user.status != UserStatus.ACTIVE:
            verify_password(password, _DUMMY_ARGON2_HASH)
            await self._record_failure(email_hash=email_hash, ip_hash=ip_hash, now=now)
            raise AuthenticationError("Invalid email or password.")

        if not verify_password(password, user.password_hash):
            await self._record_failure(email_hash=email_hash, ip_hash=ip_hash, now=now)
            raise AuthenticationError("Invalid email or password.")

        async with self._uow_factory() as uow:
            all_memberships = await uow.memberships.list_for_user(user.id)
            active_memberships = [m for m in all_memberships if m.status == MembershipStatus.ACTIVE]
            if not active_memberships:
                raise AuthenticationError("Invalid email or password.")

            selected_membership: Membership | None = None
            if tenant_slug is not None:
                tenant = await uow.tenants.get_by_slug(tenant_slug.strip().lower())
                if tenant is None or tenant.status != TenantStatus.ACTIVE:
                    raise AuthenticationError("Invalid email or password.")
                for membership in active_memberships:
                    if membership.tenant_id == tenant.id:
                        selected_membership = membership
                        break
                if selected_membership is None:
                    raise AuthenticationError("Invalid email or password.")
            elif len(active_memberships) == 1:
                selected_membership = active_memberships[0]
                tenant = await uow.tenants.get_by_id(selected_membership.tenant_id)
                if tenant is None or tenant.status != TenantStatus.ACTIVE:
                    raise AuthenticationError("Tenant is not active.")
            else:
                raise DomainValidationError(
                    "Multiple active tenant memberships exist; provide tenant_slug."
                )

            # Clear failed attempt counter on successful login.
            await uow.auth_rate_limits.reset(scope="email", identifier_hash=email_hash)

            raw_session_token = generate_opaque_token(32)
            raw_csrf_token = generate_opaque_token(32)
            expires_at = now + timedelta(minutes=self._policy.session_ttl_minutes)

            session = await uow.auth_sessions.create(
                tenant_id=selected_membership.tenant_id,
                user_id=user.id,
                token_hash=hash_token(raw_session_token),
                csrf_token_hash=hash_token(raw_csrf_token),
                expires_at=expires_at,
                last_seen_at=now,
                ip_address_hash=ip_hash,
                user_agent=user_agent,
            )

            await uow.audit_events.append(
                tenant_id=selected_membership.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(user.id),
                event_type="auth.login_succeeded",
                resource_type="auth_session",
                resource_id=str(session.id),
                details={"role": str(selected_membership.role)},
                occurred_at=now,
            )

            principal = AuthenticatedPrincipal(
                session_id=session.id,
                user_id=user.id,
                email=user.email,
                full_name=user.full_name,
                tenant_id=selected_membership.tenant_id,
                role=selected_membership.role,
                csrf_token_hash=session.csrf_token_hash,
            )
            return LoginResult(
                principal=principal,
                raw_session_token=raw_session_token,
                raw_csrf_token=raw_csrf_token,
                expires_at=expires_at,
            )

    async def authenticate_session(self, raw_session_token: str) -> AuthenticatedPrincipal:
        """Validate an opaque session cookie and derive server-side TenantContext."""
        if not raw_session_token:
            raise AuthenticationError("Authentication required.")
        now = utc_now()
        token_hash = hash_token(raw_session_token)

        async with self._uow_factory() as uow:
            session = await uow.auth_sessions.get_active_by_token_hash(
                token_hash=token_hash, now=now
            )
            if session is None:
                raise AuthenticationError("Invalid or expired session.")

            user = await uow.users.get_by_id(session.user_id)
            if user is None or user.status != UserStatus.ACTIVE:
                raise AuthenticationError("User account is inactive.")

            tenant = await uow.tenants.get_by_id(session.tenant_id)
            if tenant is None or tenant.status != TenantStatus.ACTIVE:
                raise AuthenticationError("Tenant is inactive.")

            membership = await uow.memberships.get_for_user(
                tenant_id=session.tenant_id,
                user_id=session.user_id,
            )
            if membership is None or membership.status != MembershipStatus.ACTIVE:
                raise AuthenticationError("Tenant membership is inactive or revoked.")

            await uow.auth_sessions.touch(session_id=session.id, now=now)

            return AuthenticatedPrincipal(
                session_id=session.id,
                user_id=user.id,
                email=user.email,
                full_name=user.full_name,
                tenant_id=session.tenant_id,
                role=membership.role,
                csrf_token_hash=session.csrf_token_hash,
            )

    async def logout(self, principal: AuthenticatedPrincipal) -> None:
        """Revoke the current session immediately."""
        now = utc_now()
        async with self._uow_factory() as uow:
            await uow.auth_sessions.revoke_by_id(session_id=principal.session_id, revoked_at=now)
            await uow.audit_events.append(
                tenant_id=principal.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(principal.user_id),
                event_type="auth.logout",
                resource_type="auth_session",
                resource_id=str(principal.session_id),
                details={},
                occurred_at=now,
            )

    async def logout_all(self, principal: AuthenticatedPrincipal) -> int:
        """Revoke all active sessions for the authenticated user within their tenant."""
        now = utc_now()
        async with self._uow_factory() as uow:
            revoked_count = await uow.auth_sessions.revoke_all_for_user(
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                revoked_at=now,
            )
            await uow.audit_events.append(
                tenant_id=principal.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(principal.user_id),
                event_type="auth.logout_all",
                resource_type="user",
                resource_id=str(principal.user_id),
                details={"revoked_count": revoked_count},
                occurred_at=now,
            )
            return revoked_count

    async def create_invitation(
        self,
        ctx: TenantContext,
        *,
        email: str,
        role: MembershipRole,
        invited_by_user_id: UUID,
    ) -> tuple[UserInvitation, str]:
        """Create a tenant-scoped invitation token (returned once; only hash stored)."""
        normalized_email = email.strip().lower()
        if "@" not in normalized_email:
            raise DomainValidationError("Invalid email address.")
        now = utc_now()
        raw_token = generate_opaque_token(32)
        expires_at = now + timedelta(hours=self._policy.invitation_ttl_hours)

        async with self._uow_factory() as uow:
            invitation = await uow.invitations.create(
                tenant_id=ctx.tenant_id,
                email=normalized_email,
                role=role,
                token_hash=hash_token(raw_token),
                invited_by_user_id=invited_by_user_id,
                expires_at=expires_at,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="user.invited",
                resource_type="user_invitation",
                resource_id=str(invitation.id),
                details={"role": str(role)},
                occurred_at=now,
            )
            return invitation, raw_token

    async def accept_invitation(
        self,
        *,
        raw_token: str,
        password: str,
        full_name: str | None = None,
    ) -> tuple[User, Membership]:
        """Accept an invitation token, hash password with Argon2id, and activate membership."""
        now = utc_now()
        token_hash = hash_token(raw_token)
        password_hash = hash_password(password)

        async with self._uow_factory() as uow:
            invitation = await uow.invitations.get_by_token_hash(token_hash=token_hash)
            if invitation is None:
                raise AuthenticationError("Invalid invitation token.")
            if invitation.revoked_at is not None or invitation.accepted_at is not None:
                raise AuthenticationError("Invitation has already been used or revoked.")
            if _ensure_utc(invitation.expires_at) <= now:
                raise AuthenticationError("Invitation token has expired.")

            tenant = await uow.tenants.get_by_id(invitation.tenant_id)
            if tenant is None or tenant.status != TenantStatus.ACTIVE:
                raise AuthenticationError("Tenant is not active.")

            existing_user = await uow.users.get_by_email(invitation.email)
            if existing_user is None:
                user = await uow.users.create(
                    email=invitation.email,
                    password_hash=password_hash,
                    full_name=full_name,
                    status=UserStatus.ACTIVE,
                )
            else:
                user = existing_user

            existing_membership = await uow.memberships.get_for_user(
                tenant_id=invitation.tenant_id,
                user_id=user.id,
            )
            if existing_membership is not None:
                raise DomainValidationError("User is already a member of this tenant.")

            membership = await uow.memberships.create(
                tenant_id=invitation.tenant_id,
                user_id=user.id,
                role=invitation.role,
                status=MembershipStatus.ACTIVE,
            )
            await uow.invitations.mark_accepted(invitation_id=invitation.id, accepted_at=now)
            await uow.audit_events.append(
                tenant_id=invitation.tenant_id,
                actor_type=ActorType.USER,
                actor_id=str(user.id),
                event_type="user.invitation_accepted",
                resource_type="membership",
                resource_id=str(membership.id),
                details={"role": str(membership.role)},
                occurred_at=now,
            )
            return user, membership

    async def revoke_member_access(
        self,
        ctx: TenantContext,
        *,
        target_user_id: UUID,
    ) -> int:
        """Revoke a user's membership and all active sessions in this tenant."""
        now = utc_now()
        async with self._uow_factory() as uow:
            membership = await uow.memberships.get_for_user(
                tenant_id=ctx.tenant_id,
                user_id=target_user_id,
            )
            if membership is None:
                raise ResourceNotFoundError("Membership not found in tenant scope.")
            await uow.memberships.revoke(tenant_id=ctx.tenant_id, user_id=target_user_id)
            revoked_sessions = await uow.auth_sessions.revoke_all_for_user(
                tenant_id=ctx.tenant_id,
                user_id=target_user_id,
                revoked_at=now,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="user.access_revoked",
                resource_type="user",
                resource_id=str(target_user_id),
                details={"revoked_sessions": revoked_sessions},
                occurred_at=now,
            )
            return revoked_sessions

    async def list_tenant_memberships(self, ctx: TenantContext) -> list[Membership]:
        async with self._uow_factory() as uow:
            return await uow.memberships.list_by_tenant(ctx.tenant_id)
