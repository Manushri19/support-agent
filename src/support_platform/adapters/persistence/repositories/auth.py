"""SQLAlchemy repositories for AuthSession, UserInvitation, and AuthRateLimit."""

from __future__ import annotations

from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.auth import (
    AuthRateLimitModel,
    AuthSessionModel,
    UserInvitationModel,
)
from support_platform.core.domain.entities import AuthRateLimit, AuthSession, UserInvitation
from support_platform.core.domain.enums import MembershipRole
from support_platform.shared.errors import IdempotencyConflictError, ResourceNotFoundError


class SqlAlchemyAuthSessionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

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
    ) -> AuthSession:
        row = AuthSessionModel(
            tenant_id=tenant_id,
            user_id=user_id,
            token_hash=token_hash,
            csrf_token_hash=csrf_token_hash,
            expires_at=expires_at,
            last_seen_at=last_seen_at,
            ip_address_hash=ip_address_hash,
            user_agent=user_agent[:512] if user_agent else None,
        )
        self._session.add(row)
        await self._session.flush()
        return AuthSession.model_validate(row)

    async def get_active_by_token_hash(
        self, *, token_hash: str, now: datetime
    ) -> AuthSession | None:
        stmt = select(AuthSessionModel).where(
            AuthSessionModel.token_hash == token_hash,
            AuthSessionModel.revoked_at.is_(None),
            AuthSessionModel.expires_at > now,
        )
        row = await self._session.scalar(stmt)
        return AuthSession.model_validate(row) if row is not None else None

    async def touch(self, *, session_id: UUID, now: datetime) -> None:
        stmt = (
            update(AuthSessionModel)
            .where(AuthSessionModel.id == session_id)
            .values(last_seen_at=now)
        )
        await self._session.execute(stmt)

    async def revoke_by_id(self, *, session_id: UUID, revoked_at: datetime) -> bool:
        row = await self._session.get(AuthSessionModel, session_id)
        if row is None or row.revoked_at is not None:
            return False
        row.revoked_at = revoked_at
        await self._session.flush()
        return True

    async def revoke_all_for_user(
        self, *, tenant_id: UUID, user_id: UUID, revoked_at: datetime
    ) -> int:
        stmt = select(AuthSessionModel).where(
            AuthSessionModel.tenant_id == tenant_id,
            AuthSessionModel.user_id == user_id,
            AuthSessionModel.revoked_at.is_(None),
        )
        rows = (await self._session.scalars(stmt)).all()
        for row in rows:
            row.revoked_at = revoked_at
        await self._session.flush()
        return len(rows)


class SqlAlchemyUserInvitationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        email: str,
        role: MembershipRole,
        token_hash: str,
        invited_by_user_id: UUID,
        expires_at: datetime,
    ) -> UserInvitation:
        row = UserInvitationModel(
            tenant_id=tenant_id,
            email=email.strip().lower(),
            role=role,
            token_hash=token_hash,
            invited_by_user_id=invited_by_user_id,
            expires_at=expires_at,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError("Invitation token conflict.") from exc
        return UserInvitation.model_validate(row)

    async def get_by_token_hash(self, *, token_hash: str) -> UserInvitation | None:
        stmt = select(UserInvitationModel).where(UserInvitationModel.token_hash == token_hash)
        row = await self._session.scalar(stmt)
        return UserInvitation.model_validate(row) if row is not None else None

    async def mark_accepted(self, *, invitation_id: UUID, accepted_at: datetime) -> UserInvitation:
        row = await self._session.get(UserInvitationModel, invitation_id)
        if row is None:
            raise ResourceNotFoundError("Invitation not found.")
        row.accepted_at = accepted_at
        await self._session.flush()
        return UserInvitation.model_validate(row)

    async def revoke(
        self, *, tenant_id: UUID, invitation_id: UUID, revoked_at: datetime
    ) -> UserInvitation:
        stmt = select(UserInvitationModel).where(
            UserInvitationModel.tenant_id == tenant_id,
            UserInvitationModel.id == invitation_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("Invitation not found in tenant scope.")
        row.revoked_at = revoked_at
        await self._session.flush()
        return UserInvitation.model_validate(row)

    async def list_by_tenant(self, tenant_id: UUID) -> list[UserInvitation]:
        stmt = (
            select(UserInvitationModel)
            .where(UserInvitationModel.tenant_id == tenant_id)
            .order_by(UserInvitationModel.created_at.desc())
        )
        rows = (await self._session.scalars(stmt)).all()
        return [UserInvitation.model_validate(r) for r in rows]


class SqlAlchemyAuthRateLimitRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, *, scope: str, identifier_hash: str) -> AuthRateLimit | None:
        stmt = select(AuthRateLimitModel).where(
            AuthRateLimitModel.scope == scope,
            AuthRateLimitModel.identifier_hash == identifier_hash,
        )
        row = await self._session.scalar(stmt)
        return AuthRateLimit.model_validate(row) if row is not None else None

    async def record_attempt(
        self,
        *,
        scope: str,
        identifier_hash: str,
        now: datetime,
        window_seconds: int,
        max_attempts: int,
        lockout_seconds: int,
    ) -> AuthRateLimit:
        stmt = select(AuthRateLimitModel).where(
            AuthRateLimitModel.scope == scope,
            AuthRateLimitModel.identifier_hash == identifier_hash,
        )
        row = await self._session.scalar(stmt)
        window_delta = timedelta(seconds=window_seconds)

        if row is None:
            new_count = 1
            locked_until = (
                now + timedelta(seconds=lockout_seconds) if new_count >= max_attempts else None
            )
            row = AuthRateLimitModel(
                scope=scope,
                identifier_hash=identifier_hash,
                failed_count=new_count,
                window_started_at=now,
                locked_until=locked_until,
                updated_at=now,
            )
            self._session.add(row)
        else:
            window_started = row.window_started_at
            if window_started.tzinfo is None:
                window_started = window_started.replace(tzinfo=now.tzinfo)
            if now - window_started > window_delta and (
                row.locked_until is None
                or (
                    row.locked_until.replace(tzinfo=now.tzinfo)
                    if row.locked_until.tzinfo is None
                    else row.locked_until
                )
                <= now
            ):
                row.failed_count = 1
                row.window_started_at = now
                row.locked_until = None
            else:
                row.failed_count += 1
            if row.failed_count >= max_attempts:
                row.locked_until = now + timedelta(seconds=lockout_seconds)
            row.updated_at = now

        await self._session.flush()
        return AuthRateLimit.model_validate(row)

    async def reset(self, *, scope: str, identifier_hash: str) -> None:
        stmt = select(AuthRateLimitModel).where(
            AuthRateLimitModel.scope == scope,
            AuthRateLimitModel.identifier_hash == identifier_hash,
        )
        row = await self._session.scalar(stmt)
        if row is not None:
            await self._session.delete(row)
            await self._session.flush()
