"""Authorized, tenant-scoped agent tool execution context and tool port."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel

from support_platform.shared.types import ActorType, TenantContext


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Server-constructed execution scope injected into every agent tool call."""

    tenant_id: UUID
    conversation_id: UUID
    agent_run_id: UUID
    actor_type: ActorType = ActorType.AGENT
    actor_id: str = "support-agent"

    def to_tenant_context(self) -> TenantContext:
        """Convert into a standard TenantContext for peer service calls."""
        return TenantContext(
            tenant_id=self.tenant_id,
            actor_type=self.actor_type,
            actor_id=self.actor_id,
        )


@runtime_checkable
class AgentTool[ArgsT: BaseModel, ResultT](Protocol):
    """Authorized, tenant-scoped business tool exposed to the support agent."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def args_schema(self) -> type[ArgsT]: ...

    async def execute(self, ctx: ToolExecutionContext, args: ArgsT) -> ResultT:
        """Execute the tool strictly within the server-derived ToolExecutionContext."""
        ...


@dataclass(frozen=True, slots=True)
class ToolAuditRecord:
    """Immutable audit entry recorded for each authorized tool invocation."""

    tool_name: str
    agent_run_id: str
    tenant_id: str
    conversation_id: str
    status: str
    duration_ms: int
    summary: dict[str, Any]
