"""Shared domain-neutral types and server-derived context."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class ActorType(StrEnum):
    """Actor categories recorded in audit logs."""

    USER = "user"
    SYSTEM = "system"
    AGENT = "agent"


@dataclass(frozen=True, slots=True)
class TenantContext:
    """Server-derived tenant execution context; never accepted directly from clients."""

    tenant_id: UUID
    actor_type: ActorType
    actor_id: str | None = None
