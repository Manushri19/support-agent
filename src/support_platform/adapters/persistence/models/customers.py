"""Customer and cross-channel CustomerIdentity SQLAlchemy ORM models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import Boolean, ForeignKey, Index, String, UniqueConstraint, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from support_platform.adapters.persistence.base import (
    Base,
    TenantScopedMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    default_json_dict,
    str_enum_type,
)
from support_platform.adapters.persistence.types import JSONBType
from support_platform.core.domain.enums import ChannelType

if TYPE_CHECKING:
    from support_platform.adapters.persistence.models.conversations import ConversationModel
    from support_platform.adapters.persistence.models.tenancy import TenantModel


class CustomerModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Tenant-scoped customer profile unified across channels."""

    __tablename__ = "customers"
    __table_args__ = (
        Index(
            "uq_customers_tenant_email",
            "tenant_id",
            "email",
            unique=True,
            postgresql_where=text("email IS NOT NULL"),
            sqlite_where=text("email IS NOT NULL"),
        ),
        Index("ix_customers_tenant_created", "tenant_id", "created_at"),
    )

    email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    locale: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBType(),
        nullable=False,
        default=default_json_dict,
    )

    tenant: Mapped[TenantModel] = relationship(back_populates="customers")
    identities: Mapped[list[CustomerIdentityModel]] = relationship(
        back_populates="customer",
        cascade="all, delete-orphan",
    )
    conversations: Mapped[list[ConversationModel]] = relationship(
        back_populates="customer",
        cascade="all, delete-orphan",
    )


class CustomerIdentityModel(UUIDPrimaryKeyMixin, TenantScopedMixin, TimestampMixin, Base):
    """Channel-specific customer handle/ID linked to a Customer."""

    __tablename__ = "customer_identities"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "channel",
            "external_identity",
            name="uq_customer_identities_tenant_channel_ext",
        ),
        Index("ix_customer_identities_tenant_customer", "tenant_id", "customer_id"),
    )

    customer_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel: Mapped[ChannelType] = mapped_column(
        str_enum_type(ChannelType, constraint_name="customer_identity_channel"),
        nullable=False,
    )
    external_identity: Mapped[str] = mapped_column(String(512), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    customer: Mapped[CustomerModel] = relationship(back_populates="identities")
