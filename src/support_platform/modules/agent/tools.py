"""Authorized, strictly tenant-scoped business tools exposed to the support agent."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from support_platform.core.domain.contracts import (
    AgentResponse,
    RetrievalQuery,
    RetrievalResult,
)
from support_platform.core.domain.enums import KnowledgeAccessScope
from support_platform.core.ports.agent import AgentTool, ToolAuditRecord, ToolExecutionContext
from support_platform.core.ports.knowledge import KnowledgeRetriever
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.agent.policies import (
    detect_prompt_injection,
    sanitize_untrusted_text,
)
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.shared.errors import ResourceNotFoundError, TenantAccessDeniedError


class LoadConversationContextArgs(BaseModel):
    """Pydantic-validated arguments for LoadConversationContextTool (never includes tenant_id)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_limit: int = Field(default=10, ge=1, le=50)


class ConversationContextPayload(BaseModel):
    """Channel-agnostic sanitized conversation context returned to the agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: UUID
    channel: str
    subject: str | None
    status: str
    priority: str
    customer_id: UUID
    customer_name: str | None
    customer_locale: str
    auto_send_enabled: bool
    auto_send_min_confidence: float
    recent_messages: list[dict[str, Any]]
    incoming_message_attachments: list[dict[str, Any]]


class SearchKnowledgeBaseArgs(BaseModel):
    """Pydantic-validated arguments for SearchKnowledgeBaseTool (never includes tenant_id)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_text: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    document_types: list[str] = Field(default_factory=list)


class PersistAgentDraftArgs(BaseModel):
    """Pydantic-validated arguments for PersistAgentDraftTool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trigger_message_id: UUID
    model_provider: str = Field(min_length=1, max_length=64)
    model_name: str = Field(min_length=1, max_length=128)
    prompt_version: str = Field(min_length=1, max_length=64)
    response: AgentResponse
    idempotency_key: str | None = Field(default=None, max_length=256)
    tool_calls_audit: list[dict[str, JsonValue]] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)


class PersistAgentDraftResult(BaseModel):
    """IDs and persisted statuses returned by PersistAgentDraftTool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_run_id: UUID
    response_draft_id: UUID | None
    run_status: str
    decision_status: str


class LoadConversationContextTool:
    """Authorized read-only tool loading tenant-scoped conversation history and settings."""

    name = "load_conversation_context"
    description = "Load sanitized conversation history, customer metadata, and tenant settings."
    args_schema = LoadConversationContextArgs

    def __init__(self, uow_factory: Callable[[], UnitOfWork]) -> None:
        self._uow_factory = uow_factory

    async def execute(
        self, ctx: ToolExecutionContext, args: LoadConversationContextArgs
    ) -> ConversationContextPayload:
        async with self._uow_factory() as uow:
            conv = await uow.conversations.get_by_id(
                tenant_id=ctx.tenant_id,
                conversation_id=ctx.conversation_id,
            )
            if conv is None:
                raise ResourceNotFoundError("Conversation not found in authenticated tenant scope.")
            if conv.tenant_id != ctx.tenant_id:
                raise TenantAccessDeniedError("Conversation tenant mismatch.")

            customer = await uow.customers.get_by_id(
                tenant_id=ctx.tenant_id,
                customer_id=conv.customer_id,
            )
            settings = await uow.tenants.get_settings(ctx.tenant_id)
            messages = await uow.messages.list_by_conversation(
                tenant_id=ctx.tenant_id,
                conversation_id=conv.id,
            )
            limited_messages = messages[-args.message_limit :]
            attachments_payload: list[dict[str, Any]] = []
            if limited_messages:
                latest_msg = limited_messages[-1]
                attachments = await uow.messages.list_attachments(
                    tenant_id=ctx.tenant_id,
                    message_id=latest_msg.id,
                )
                for att in attachments:
                    attachments_payload.append(
                        {
                            "attachment_id": str(att.id),
                            "filename": sanitize_untrusted_text(att.filename),
                            "mime_type": att.mime_type,
                            "size_bytes": att.size_bytes,
                            "scan_status": str(att.scan_status),
                            "injection_flags": detect_prompt_injection(att.filename),
                        }
                    )

        sanitized_messages = [
            {
                "message_id": str(msg.id),
                "direction": str(msg.direction),
                "sender_role": str(msg.sender_role),
                "message_type": str(msg.message_type),
                "content": sanitize_untrusted_text(msg.content)[:4000],
                "occurred_at": msg.occurred_at.isoformat(),
            }
            for msg in limited_messages
        ]

        return ConversationContextPayload(
            conversation_id=conv.id,
            channel=str(conv.channel),
            subject=sanitize_untrusted_text(conv.subject) if conv.subject else None,
            status=str(conv.status),
            priority=str(conv.priority),
            customer_id=conv.customer_id,
            customer_name=customer.name if customer else None,
            customer_locale=customer.locale if customer else "en",
            auto_send_enabled=settings.auto_send_enabled if settings else False,
            auto_send_min_confidence=settings.auto_send_min_confidence if settings else 0.90,
            recent_messages=sanitized_messages,
            incoming_message_attachments=attachments_payload,
        )


class SearchKnowledgeBaseTool:
    """Authorized read-only tool wrapping KnowledgeRetriever strictly in tenant scope."""

    name = "search_knowledge_base"
    description = "Search tenant-scoped indexed knowledge passages using hybrid retrieval."
    args_schema = SearchKnowledgeBaseArgs

    def __init__(self, retriever: KnowledgeRetriever) -> None:
        self._retriever = retriever

    async def execute(
        self, ctx: ToolExecutionContext, args: SearchKnowledgeBaseArgs
    ) -> RetrievalResult:
        query = RetrievalQuery(
            tenant_id=ctx.tenant_id,
            query_text=args.query_text,
            top_k=args.top_k,
            document_types=args.document_types,
            access_scopes=[KnowledgeAccessScope.PUBLIC],
            use_reranker=True,
        )
        return await self._retriever.retrieve(ctx.to_tenant_context(), query)


class PersistAgentDraftTool:
    """Authorized persistence tool delegating to AgentWorkflowService without raw DB access."""

    name = "persist_agent_draft"
    description = "Persist completed AgentRun, ResponseDraft (approval-gated), and AuditEvent."
    args_schema = PersistAgentDraftArgs

    def __init__(self, workflow_service: AgentWorkflowService) -> None:
        self._workflow_service = workflow_service

    async def execute(
        self, ctx: ToolExecutionContext, args: PersistAgentDraftArgs
    ) -> PersistAgentDraftResult:
        run, draft = await self._workflow_service.record_agent_outcome(
            ctx.to_tenant_context(),
            agent_run_id=ctx.agent_run_id,
            conversation_id=ctx.conversation_id,
            trigger_message_id=args.trigger_message_id,
            model_provider=args.model_provider,
            model_name=args.model_name,
            prompt_version=args.prompt_version,
            response=args.response,
            idempotency_key=args.idempotency_key,
            tool_calls_audit=args.tool_calls_audit,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            latency_ms=args.latency_ms,
        )
        return PersistAgentDraftResult(
            agent_run_id=run.id,
            response_draft_id=draft.id if draft is not None else None,
            run_status=str(run.status),
            decision_status=str(args.response.decision_status),
        )


class AgentToolRegistry:
    """Explicit allowlist registry of authorized, tenant-scoped tools."""

    def __init__(self, tools: list[AgentTool[Any, Any]]) -> None:
        self._tools: dict[str, AgentTool[Any, Any]] = {tool.name: tool for tool in tools}

    def list_tool_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def get(self, name: str) -> AgentTool[Any, Any]:
        tool = self._tools.get(name)
        if tool is None:
            raise ResourceNotFoundError(f"Tool '{name}' is not authorized in AgentToolRegistry.")
        return tool

    async def invoke(
        self,
        *,
        name: str,
        ctx: ToolExecutionContext,
        raw_args: dict[str, Any] | BaseModel,
    ) -> tuple[Any, ToolAuditRecord]:
        """Validate arguments against tool schema, execute in ToolExecutionContext, and audit."""
        tool = self.get(name)
        validated_args = (
            raw_args
            if isinstance(raw_args, tool.args_schema)
            else tool.args_schema.model_validate(raw_args)
        )
        start = time.perf_counter()
        try:
            result = await tool.execute(ctx, validated_args)
            duration_ms = int((time.perf_counter() - start) * 1000.0)
            audit = ToolAuditRecord(
                tool_name=name,
                agent_run_id=str(ctx.agent_run_id),
                tenant_id=str(ctx.tenant_id),
                conversation_id=str(ctx.conversation_id),
                status="ok",
                duration_ms=duration_ms,
                summary={"args_keys": sorted(validated_args.model_dump().keys())},
            )
            return result, audit
        except Exception as exc:
            duration_ms = int((time.perf_counter() - start) * 1000.0)
            audit = ToolAuditRecord(
                tool_name=name,
                agent_run_id=str(ctx.agent_run_id),
                tenant_id=str(ctx.tenant_id),
                conversation_id=str(ctx.conversation_id),
                status="error",
                duration_ms=duration_ms,
                summary={"error_type": type(exc).__name__},
            )
            raise
