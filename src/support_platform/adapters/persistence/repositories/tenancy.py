"""Tenant, User, and Membership SQLAlchemy repositories."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.tenancy import (
    MembershipModel,
    TenantModel,
    TenantSettingsModel,
    UserModel,
)
from support_platform.core.domain.entities import Membership, Tenant, TenantSettings, User
from support_platform.core.domain.enums import (
    MembershipRole,
    MembershipStatus,
    TenantStatus,
    UserStatus,
)
from support_platform.shared.errors import IdempotencyConflictError


class SqlAlchemyTenantRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, *, name: str, slug: str, status: TenantStatus) -> Tenant:
        row = TenantModel(name=name, slug=slug, status=status)
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(f"Tenant slug '{slug}' already exists.") from exc
        return Tenant.model_validate(row)

    async def get_by_id(self, tenant_id: UUID) -> Tenant | None:
        row = await self._session.get(TenantModel, tenant_id)
        return Tenant.model_validate(row) if row is not None else None

    async def get_by_slug(self, slug: str) -> Tenant | None:
        stmt = select(TenantModel).where(TenantModel.slug == slug)
        row = await self._session.scalar(stmt)
        return Tenant.model_validate(row) if row is not None else None

    async def create_default_settings(
        self,
        *,
        tenant_id: UUID,
        auto_send_enabled: bool = False,
        escalation_email: str | None = None,
    ) -> TenantSettings:
        row = TenantSettingsModel(
            tenant_id=tenant_id,
            auto_send_enabled=auto_send_enabled,
            escalation_email=escalation_email,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError("Tenant settings already exist.") from exc
        return TenantSettings.model_validate(row)

    async def get_settings(self, tenant_id: UUID) -> TenantSettings | None:
        stmt = select(TenantSettingsModel).where(TenantSettingsModel.tenant_id == tenant_id)
        row = await self._session.scalar(stmt)
        return TenantSettings.model_validate(row) if row is not None else None

    async def update_settings(
        self,
        *,
        tenant_id: UUID,
        auto_send_enabled: bool | None = None,
        auto_send_min_confidence: float | None = None,
        escalation_email: str | None = None,
        default_locale: str | None = None,
    ) -> TenantSettings:
        stmt = select(TenantSettingsModel).where(TenantSettingsModel.tenant_id == tenant_id)
        row = await self._session.scalar(stmt)
        if row is None:
            row = TenantSettingsModel(tenant_id=tenant_id)
            self._session.add(row)
        if auto_send_enabled is not None:
            row.auto_send_enabled = auto_send_enabled
        if auto_send_min_confidence is not None:
            row.auto_send_min_confidence = auto_send_min_confidence
        if escalation_email is not None:
            row.escalation_email = escalation_email.strip() or None
        if default_locale is not None:
            row.default_locale = default_locale.strip()
        await self._session.flush()
        return TenantSettings.model_validate(row)


class SqlAlchemyUserRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        email: str,
        password_hash: str,
        full_name: str | None,
        status: UserStatus,
    ) -> User:
        normalized_email = email.strip().lower()
        row = UserModel(
            email=normalized_email,
            password_hash=password_hash,
            full_name=full_name,
            status=status,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError("User with this email already exists.") from exc
        return User.model_validate(row)

    async def get_by_id(self, user_id: UUID) -> User | None:
        row = await self._session.get(UserModel, user_id)
        return User.model_validate(row) if row is not None else None

    async def get_by_email(self, email: str) -> User | None:
        stmt = select(UserModel).where(UserModel.email == email.strip().lower())
        row = await self._session.scalar(stmt)
        return User.model_validate(row) if row is not None else None


class SqlAlchemyMembershipRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        role: MembershipRole,
        status: MembershipStatus = MembershipStatus.ACTIVE,
    ) -> Membership:
        row = MembershipModel(
            tenant_id=tenant_id,
            user_id=user_id,
            role=role,
            status=status,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                "User already holds a membership in this tenant."
            ) from exc
        return Membership.model_validate(row)

    async def get_for_user(self, *, tenant_id: UUID, user_id: UUID) -> Membership | None:
        stmt = select(MembershipModel).where(
            MembershipModel.tenant_id == tenant_id,
            MembershipModel.user_id == user_id,
        )
        row = await self._session.scalar(stmt)
        return Membership.model_validate(row) if row is not None else None

    async def list_for_user(self, user_id: UUID) -> list[Membership]:
        stmt = select(MembershipModel).where(MembershipModel.user_id == user_id)
        rows = (await self._session.scalars(stmt)).all()
        return [Membership.model_validate(r) for r in rows]

    async def list_by_tenant(self, tenant_id: UUID) -> list[Membership]:
        stmt = select(MembershipModel).where(MembershipModel.tenant_id == tenant_id)
        rows = (await self._session.scalars(stmt)).all()
        return [Membership.model_validate(r) for r in rows]

    async def revoke(self, *, tenant_id: UUID, user_id: UUID) -> Membership:
        stmt = select(MembershipModel).where(
            MembershipModel.tenant_id == tenant_id,
            MembershipModel.user_id == user_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            from support_platform.shared.errors import ResourceNotFoundError

            raise ResourceNotFoundError("Membership not found in tenant scope.")
        row.status = MembershipStatus.REVOKED
        await self._session.flush()
        return Membership.model_validate(row)
