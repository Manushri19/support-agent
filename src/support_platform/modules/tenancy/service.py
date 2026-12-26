"""Tenancy, user onboarding, membership, and email account registration services."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from support_platform.core.domain.entities import (
    ChannelAccount,
    EmailAccount,
    Membership,
    Tenant,
    TenantSettings,
    User,
)
from support_platform.core.domain.enums import (
    AccountStatus,
    ChannelType,
    MembershipRole,
    MembershipStatus,
    TenantStatus,
    UserStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.shared.errors import DomainValidationError, ResourceNotFoundError
from support_platform.shared.security import hash_password, validate_configuration_reference
from support_platform.shared.types import ActorType, TenantContext, utc_now


class TenancyService:
    """Manages tenants, settings, users, memberships, and channel account references."""

    def __init__(self, uow_factory: Callable[[], UnitOfWork]) -> None:
        self._uow_factory = uow_factory

    async def create_tenant_with_admin(
        self,
        *,
        name: str,
        slug: str,
        admin_email: str,
        admin_password: str,
        admin_full_name: str | None = None,
        escalation_email: str | None = None,
    ) -> tuple[Tenant, TenantSettings, User, Membership]:
        """Atomically create a tenant, safe default settings, initial admin user, and membership."""
        password_hash = hash_password(admin_password)
        now = utc_now()

        async with self._uow_factory() as uow:
            tenant = await uow.tenants.create(
                name=name.strip(),
                slug=slug.strip().lower(),
                status=TenantStatus.ACTIVE,
            )
            settings = await uow.tenants.create_default_settings(
                tenant_id=tenant.id,
                auto_send_enabled=False,
                escalation_email=escalation_email,
            )
            existing_user = await uow.users.get_by_email(admin_email)
            if existing_user is None:
                user = await uow.users.create(
                    email=admin_email,
                    password_hash=password_hash,
                    full_name=admin_full_name,
                    status=UserStatus.ACTIVE,
                )
            else:
                user = existing_user

            membership = await uow.memberships.create(
                tenant_id=tenant.id,
                user_id=user.id,
                role=MembershipRole.TENANT_ADMIN,
                status=MembershipStatus.ACTIVE,
            )
            await uow.audit_events.append(
                tenant_id=tenant.id,
                actor_type=ActorType.SYSTEM,
                actor_id=str(user.id),
                event_type="tenant.provisioned",
                resource_type="tenant",
                resource_id=str(tenant.id),
                details={"slug": tenant.slug, "auto_send_enabled": settings.auto_send_enabled},
                occurred_at=now,
            )
            return tenant, settings, user, membership

    async def register_email_account(
        self,
        ctx: TenantContext,
        *,
        display_name: str,
        provider: str,
        email_address: str,
        configuration_reference: str,
    ) -> tuple[ChannelAccount, EmailAccount]:
        """Register a tenant-scoped email account using a validated secret reference URI."""
        validated_ref = validate_configuration_reference(configuration_reference)
        normalized_email = email_address.strip().lower()
        if "@" not in normalized_email:
            raise DomainValidationError("Invalid email_address format.")

        now = utc_now()
        async with self._uow_factory() as uow:
            tenant = await uow.tenants.get_by_id(ctx.tenant_id)
            if tenant is None:
                raise ResourceNotFoundError("Tenant not found.")

            channel_account = await uow.channel_accounts.create(
                tenant_id=ctx.tenant_id,
                channel=ChannelType.EMAIL,
                display_name=display_name.strip(),
                external_account_ref=normalized_email,
                status=AccountStatus.ACTIVE,
            )
            email_account = await uow.email_accounts.create(
                tenant_id=ctx.tenant_id,
                channel_account_id=channel_account.id,
                provider=provider.strip().lower(),
                email_address=normalized_email,
                configuration_reference=validated_ref,
                status=AccountStatus.ACTIVE,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="email_account.registered",
                resource_type="email_account",
                resource_id=str(email_account.id),
                details={"provider": email_account.provider},
                occurred_at=now,
            )
            return channel_account, email_account

    async def list_email_accounts(self, ctx: TenantContext) -> list[EmailAccount]:
        async with self._uow_factory() as uow:
            return await uow.email_accounts.list_by_tenant(ctx.tenant_id)

    async def get_membership(self, ctx: TenantContext, *, user_id: UUID) -> Membership | None:
        async with self._uow_factory() as uow:
            return await uow.memberships.get_for_user(tenant_id=ctx.tenant_id, user_id=user_id)

    async def get_settings(self, ctx: TenantContext) -> TenantSettings:
        """Fetch tenant automation/safety settings within the authenticated tenant scope."""
        async with self._uow_factory() as uow:
            settings = await uow.tenants.get_settings(ctx.tenant_id)
        if settings is None:
            raise ResourceNotFoundError("TenantSettings not found.")
        return settings

    async def update_settings(
        self,
        ctx: TenantContext,
        *,
        auto_send_enabled: bool | None = None,
        auto_send_min_confidence: float | None = None,
        escalation_email: str | None = None,
        default_locale: str | None = None,
    ) -> TenantSettings:
        """Update tenant automation settings and record an audit event."""
        if auto_send_min_confidence is not None and not (0.0 <= auto_send_min_confidence <= 1.0):
            raise DomainValidationError("auto_send_min_confidence must be between 0.0 and 1.0.")
        now = utc_now()
        async with self._uow_factory() as uow:
            updated = await uow.tenants.update_settings(
                tenant_id=ctx.tenant_id,
                auto_send_enabled=auto_send_enabled,
                auto_send_min_confidence=auto_send_min_confidence,
                escalation_email=escalation_email,
                default_locale=default_locale,
            )
            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="tenant_settings.updated",
                resource_type="tenant_settings",
                resource_id=str(updated.id),
                details={
                    "auto_send_enabled": updated.auto_send_enabled,
                    "auto_send_min_confidence": updated.auto_send_min_confidence,
                    "default_locale": updated.default_locale,
                },
                occurred_at=now,
            )
            return updated
