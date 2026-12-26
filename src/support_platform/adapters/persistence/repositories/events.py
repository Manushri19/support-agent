"""AuditEvent and OutboxEvent SQLAlchemy repositories."""

from __future__ import annotations

from datetime import datetime, timedelta
from uuid import UUID

from pydantic import JsonValue
from sqlalchemy import desc, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.events import (
    AuditEventModel,
    OutboxEventModel,
)
from support_platform.core.domain.entities import AuditEvent, OutboxEvent
from support_platform.core.domain.enums import OutboxProcessingStatus
from support_platform.shared.errors import ResourceNotFoundError
from support_platform.shared.types import ActorType


def _to_audit(row: AuditEventModel) -> AuditEvent:
    return AuditEvent(
        id=row.id,
        tenant_id=row.tenant_id,
        actor_type=row.actor_type,
        actor_id=row.actor_id,
        event_type=row.event_type,
        resource_type=row.resource_type,
        resource_id=row.resource_id,
        details=row.details_json,
        occurred_at=row.occurred_at,
        created_at=row.created_at,
    )


def _to_outbox(row: OutboxEventModel) -> OutboxEvent:
    return OutboxEvent(
        id=row.id,
        tenant_id=row.tenant_id,
        event_type=row.event_type,
        aggregate_type=row.aggregate_type,
        aggregate_id=row.aggregate_id,
        payload=row.payload_json,
        processing_status=row.processing_status,
        attempt_count=row.attempt_count,
        available_at=row.available_at,
        processed_at=row.processed_at,
        last_error=row.last_error,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class SqlAlchemyAuditEventRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def append(
        self,
        *,
        tenant_id: UUID,
        actor_type: ActorType,
        actor_id: str | None,
        event_type: str,
        resource_type: str,
        resource_id: str,
        details: dict[str, JsonValue] | None,
        occurred_at: datetime,
    ) -> AuditEvent:
        row = AuditEventModel(
            tenant_id=tenant_id,
            actor_type=actor_type,
            actor_id=actor_id,
            event_type=event_type,
            resource_type=resource_type,
            resource_id=resource_id,
            details_json=dict(details) if details else {},
            occurred_at=occurred_at,
        )
        self._session.add(row)
        await self._session.flush()
        return _to_audit(row)

    async def list_by_tenant(
        self,
        *,
        tenant_id: UUID,
        resource_type: str | None = None,
        resource_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        stmt = select(AuditEventModel).where(AuditEventModel.tenant_id == tenant_id)
        if resource_type is not None:
            stmt = stmt.where(AuditEventModel.resource_type == resource_type)
        if resource_id is not None:
            stmt = stmt.where(AuditEventModel.resource_id == resource_id)
        stmt = stmt.order_by(desc(AuditEventModel.occurred_at)).limit(limit)
        rows = (await self._session.scalars(stmt)).all()
        return [_to_audit(r) for r in rows]


class SqlAlchemyOutboxRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def enqueue(
        self,
        *,
        tenant_id: UUID,
        event_type: str,
        aggregate_type: str,
        aggregate_id: UUID,
        payload: dict[str, JsonValue],
        available_at: datetime,
    ) -> OutboxEvent:
        row = OutboxEventModel(
            tenant_id=tenant_id,
            event_type=event_type,
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            payload_json=dict(payload),
            processing_status=OutboxProcessingStatus.PENDING,
            available_at=available_at,
        )
        self._session.add(row)
        await self._session.flush()
        return _to_outbox(row)

    async def list_pending(self, *, limit: int = 50) -> list[OutboxEvent]:
        stmt = (
            select(OutboxEventModel)
            .where(OutboxEventModel.processing_status == OutboxProcessingStatus.PENDING)
            .order_by(OutboxEventModel.available_at.asc())
            .limit(limit)
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_outbox(r) for r in rows]

    async def list_pending_by_type(
        self, *, event_type: str, available_before: datetime, limit: int = 50
    ) -> list[OutboxEvent]:
        stmt = (
            select(OutboxEventModel)
            .where(
                OutboxEventModel.processing_status == OutboxProcessingStatus.PENDING,
                OutboxEventModel.event_type == event_type,
                OutboxEventModel.available_at <= available_before,
            )
            .order_by(OutboxEventModel.available_at.asc())
            .limit(limit)
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_outbox(r) for r in rows]

    async def claim_pending_by_type(
        self,
        *,
        event_type: str,
        available_before: datetime,
        limit: int = 50,
        lease_seconds: int = 120,
    ) -> list[OutboxEvent]:
        """Atomically claim due outbox events (including expired processing leases)."""
        stale_before = available_before - timedelta(seconds=lease_seconds)
        stmt = (
            select(OutboxEventModel)
            .where(
                OutboxEventModel.event_type == event_type,
                or_(
                    (OutboxEventModel.processing_status == OutboxProcessingStatus.PENDING)
                    & (OutboxEventModel.available_at <= available_before),
                    (OutboxEventModel.processing_status == OutboxProcessingStatus.PROCESSING)
                    & (OutboxEventModel.updated_at <= stale_before),
                ),
            )
            .order_by(OutboxEventModel.available_at.asc())
            .limit(limit)
        )
        if self._session.bind is not None and self._session.bind.dialect.name != "sqlite":
            stmt = stmt.with_for_update(skip_locked=True)
        rows = (await self._session.scalars(stmt)).all()
        for row in rows:
            row.processing_status = OutboxProcessingStatus.PROCESSING
            row.updated_at = available_before
        await self._session.flush()
        return [_to_outbox(r) for r in rows]

    async def mark_dispatched(self, *, event_id: UUID, processed_at: datetime) -> OutboxEvent:
        row = await self._session.get(OutboxEventModel, event_id)
        if row is None:
            raise ResourceNotFoundError("OutboxEvent not found.")
        row.processing_status = OutboxProcessingStatus.DISPATCHED
        row.processed_at = processed_at
        await self._session.flush()
        return _to_outbox(row)

    async def mark_failed(
        self,
        *,
        event_id: UUID,
        last_error: str,
        next_available_at: datetime | None = None,
    ) -> OutboxEvent:
        row = await self._session.get(OutboxEventModel, event_id)
        if row is None:
            raise ResourceNotFoundError("OutboxEvent not found.")
        row.attempt_count += 1
        row.last_error = last_error[:2000]
        if next_available_at is not None:
            row.processing_status = OutboxProcessingStatus.PENDING
            row.available_at = next_available_at
        else:
            row.processing_status = OutboxProcessingStatus.FAILED
        await self._session.flush()
        return _to_outbox(row)
