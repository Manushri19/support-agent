"""Customer and CustomerIdentity SQLAlchemy repositories."""

from __future__ import annotations

from uuid import UUID

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.customers import (
    CustomerIdentityModel,
    CustomerModel,
)
from support_platform.core.domain.entities import Customer, CustomerIdentityRecord
from support_platform.core.domain.enums import ChannelType
from support_platform.shared.errors import IdempotencyConflictError


def _to_customer(row: CustomerModel) -> Customer:
    return Customer(
        id=row.id,
        tenant_id=row.tenant_id,
        email=row.email,
        name=row.name,
        locale=row.locale,
        metadata=row.metadata_json,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class SqlAlchemyCustomerRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        email: str | None,
        name: str | None,
        locale: str = "en",
        metadata: dict[str, JsonValue] | None = None,
    ) -> Customer:
        normalized_email = email.strip().lower() if email else None
        row = CustomerModel(
            tenant_id=tenant_id,
            email=normalized_email,
            name=name,
            locale=locale,
            metadata_json=dict(metadata) if metadata else {},
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError("Customer email already exists for tenant.") from exc
        return _to_customer(row)

    async def get_by_id(self, *, tenant_id: UUID, customer_id: UUID) -> Customer | None:
        stmt = select(CustomerModel).where(
            CustomerModel.tenant_id == tenant_id,
            CustomerModel.id == customer_id,
        )
        row = await self._session.scalar(stmt)
        return _to_customer(row) if row is not None else None

    async def get_by_email(self, *, tenant_id: UUID, email: str) -> Customer | None:
        stmt = select(CustomerModel).where(
            CustomerModel.tenant_id == tenant_id,
            CustomerModel.email == email.strip().lower(),
        )
        row = await self._session.scalar(stmt)
        return _to_customer(row) if row is not None else None

    async def link_identity(
        self,
        *,
        tenant_id: UUID,
        customer_id: UUID,
        channel: ChannelType,
        external_identity: str,
        display_name: str | None = None,
        is_verified: bool = False,
    ) -> CustomerIdentityRecord:
        row = CustomerIdentityModel(
            tenant_id=tenant_id,
            customer_id=customer_id,
            channel=channel,
            external_identity=external_identity.strip().lower(),
            display_name=display_name,
            is_verified=is_verified,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                "Customer identity already linked for this tenant and channel."
            ) from exc
        return CustomerIdentityRecord.model_validate(row)

    async def get_identity(
        self, *, tenant_id: UUID, channel: ChannelType, external_identity: str
    ) -> CustomerIdentityRecord | None:
        stmt = select(CustomerIdentityModel).where(
            CustomerIdentityModel.tenant_id == tenant_id,
            CustomerIdentityModel.channel == channel,
            CustomerIdentityModel.external_identity == external_identity.strip().lower(),
        )
        row = await self._session.scalar(stmt)
        return CustomerIdentityRecord.model_validate(row) if row is not None else None
