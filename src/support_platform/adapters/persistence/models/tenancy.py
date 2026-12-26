"""Tenancy, settings, user, and membership SQLAlchemy ORM models."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import Boolean, Float, ForeignKey, Index, Integer, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    str_enum_type,
)
from support_platform.core.domain.enums import (
    MembershipRole,
    MembershipStatus,
    TenantStatus,
    UserStatus,
)

if TYPE_CHECKING:
    from support_platform.adapters.persistence.models.channels import (
        ChannelAccountModel,
        EmailAccountModel,
    )
    from support_platform.adapters.persistence.models.customers import CustomerModel


class TenantModel(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Root multi-tenant isolation entity."""

    __tablename__ = "tenants"

    name: Mapped[str] = mapped_column(String(255), nullable=False)
    slug: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    status: Mapped[TenantStatus] = mapped_column(
        str_enum_type(TenantStatus, constraint_name="tenant_status"),
        nullable=False,
        default=TenantStatus.ACTIVE,
    )

    settings: Mapped[TenantSettingsModel | None] = relationship(
        back_populates="tenant",
        uselist=False,
        cascade="all, delete-orphan",
    )
    memberships: Mapped[list[MembershipModel]] = relationship(
        back_populates="tenant",
        cascade="all, delete-orphan",
    )
    channel_accounts: Mapped[list[ChannelAccountModel]] = relationship(
        back_populates="tenant",
        cascade="all, delete-orphan",
    )
    email_accounts: Mapped[list[EmailAccountModel]] = relationship(
        back_populates="tenant",
        cascade="all, delete-orphan",
    )
    customers: Mapped[list[CustomerModel]] = relationship(
        back_populates="tenant",
        cascade="all, delete-orphan",
    )


class TenantSettingsModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Per-tenant AI automation and safety settings (auto_send disabled by default)."""

    __tablename__ = "tenant_settings"
    __table_args__ = (UniqueConstraint("tenant_id", name="uq_tenant_settings_tenant_id"),)

    auto_send_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    auto_send_min_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.90)
    escalation_email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    default_locale: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    retention_days: Mapped[int] = mapped_column(Integer, nullable=False, default=365)

    tenant: Mapped[TenantModel] = relationship(back_populates="settings")


class UserModel(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Platform human user identity (scoped to tenants via Membership)."""

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[UserStatus] = mapped_column(
        str_enum_type(UserStatus, constraint_name="user_status"),
        nullable=False,
        default=UserStatus.ACTIVE,
    )

    memberships: Mapped[list[MembershipModel]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )


class MembershipModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Maps users to tenants with a role."""

    __tablename__ = "memberships"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", name="uq_memberships_tenant_user"),
        Index("ix_memberships_user_id", "user_id"),
    )

    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[MembershipRole] = mapped_column(
        str_enum_type(MembershipRole, constraint_name="membership_role"),
        nullable=False,
        default=MembershipRole.SUPPORT_AGENT,
    )
    status: Mapped[MembershipStatus] = mapped_column(
        str_enum_type(MembershipStatus, constraint_name="membership_status"),
        nullable=False,
        default=MembershipStatus.ACTIVE,
    )

    tenant: Mapped[TenantModel] = relationship(back_populates="memberships")
    user: Mapped[UserModel] = relationship(back_populates="memberships")
