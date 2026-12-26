"""High-level orchestrator running the LangGraph AI support agent for normalized messages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID, uuid4

import structlog
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from support_platform.core.domain.contracts import (
    AgentResponse,
    ChannelCapabilities,
    KnowledgeSourceRef,
    NormalizedMessage,
)
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    AgentRunStatus,
    ConversationPriority,
)
from support_platform.core.ports.knowledge import KnowledgeRetriever
from support_platform.core.ports.llm import LLMProvider
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.agent.graph import (
    build_support_agent_graph,
    make_conversation_thread_id,
)
from support_platform.modules.agent.nodes import AgentNodeConfig, SupportAgentNodes
from support_platform.modules.agent.prompts import get_prompt_version_tag
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.modules.agent.state import AgentGraphState
from support_platform.modules.agent.tools import (
    AgentToolRegistry,
    LoadConversationContextTool,
    PersistAgentDraftTool,
    SearchKnowledgeBaseTool,
)
from support_platform.shared.errors import IdempotencyConflictError, TenantAccessDeniedError
from support_platform.shared.types import ActorType, TenantContext, utc_now

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AgentExecutionResult:
    """Result returned after executing or reusing an explicit AI support agent run."""

    agent_run_id: UUID
    response_draft_id: UUID | None
    thread_id: str
    prompt_version: str
    response: AgentResponse
    reused_existing: bool = False


class SupportAgentOrchestrator:
    """Coordinates explicit agent runs, LangGraph checkpointing, tools, and draft persistence."""

    def __init__(
        self,
        *,
        uow_factory: Callable[[], UnitOfWork],
        llm_provider: LLMProvider,
        knowledge_retriever: KnowledgeRetriever,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        workflow_service: AgentWorkflowService | None = None,
        node_config: AgentNodeConfig | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._llm = llm_provider
        self._checkpointer = checkpointer
        self._workflow_service = workflow_service or AgentWorkflowService(uow_factory)
        self._node_config = node_config or AgentNodeConfig()

        self._tool_registry = AgentToolRegistry(
            [
                LoadConversationContextTool(uow_factory),
                SearchKnowledgeBaseTool(knowledge_retriever),
                PersistAgentDraftTool(self._workflow_service),
            ]
        )
        self._nodes = SupportAgentNodes(
            uow_factory=uow_factory,
            llm_provider=llm_provider,
            tool_registry=self._tool_registry,
            config=self._node_config,
        )
        self._graph = build_support_agent_graph(self._nodes, checkpointer=checkpointer)

    @property
    def tool_registry(self) -> AgentToolRegistry:
        return self._tool_registry

    async def get_conversation_checkpoint_state(
        self,
        ctx: TenantContext,
        *,
        conversation_id: UUID,
    ) -> dict[str, Any] | None:
        """Inspect persisted LangGraph state for a tenant-scoped conversation thread."""
        if self._checkpointer is None:
            return None
        thread_id = make_conversation_thread_id(
            tenant_id=ctx.tenant_id,
            conversation_id=conversation_id,
        )
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        snapshot = await self._graph.aget_state(config)
        if not snapshot or not snapshot.values:
            return None
        values = dict(snapshot.values)
        if values.get("tenant_id") and UUID(str(values["tenant_id"])) != ctx.tenant_id:
            raise TenantAccessDeniedError("Checkpoint tenant_id mismatch.")
        return values

    async def run_for_message(
        self,
        ctx: TenantContext,
        *,
        conversation_id: UUID,
        incoming_message_id: UUID,
        normalized_message: NormalizedMessage | None = None,
        channel_capabilities: ChannelCapabilities | None = None,
        force_rerun: bool = False,
    ) -> AgentExecutionResult:
        """Execute an explicit LangGraph agent run for a normalized incoming message."""
        if normalized_message is not None and normalized_message.tenant_id != ctx.tenant_id:
            raise TenantAccessDeniedError(
                "NormalizedMessage tenant_id does not match authenticated TenantContext."
            )

        thread_id = make_conversation_thread_id(
            tenant_id=ctx.tenant_id,
            conversation_id=conversation_id,
        )

        # Idempotent guard: avoid duplicating runs/drafts for the same trigger message.
        if not force_rerun:
            async with self._uow_factory() as uow:
                existing_run = await uow.agent_runs.get_by_trigger_message(
                    tenant_id=ctx.tenant_id,
                    trigger_message_id=incoming_message_id,
                )
                existing_draft_id: UUID | None = None
                if existing_run is not None:
                    conv_drafts = await uow.response_drafts.list_by_conversation(
                        tenant_id=ctx.tenant_id,
                        conversation_id=conversation_id,
                    )
                    matched_draft = next(
                        (d for d in conv_drafts if d.agent_run_id == existing_run.id),
                        None,
                    )
                    existing_draft_id = matched_draft.id if matched_draft is not None else None
            if existing_run is not None and existing_run.status in (
                AgentRunStatus.COMPLETED,
                AgentRunStatus.ESCALATED,
            ):
                existing_refs = [
                    KnowledgeSourceRef.model_validate(src)
                    for src in existing_run.referenced_sources
                ]
                reused_response = AgentResponse(
                    response_subject=None,
                    response_body="",
                    referenced_knowledge_sources=existing_refs,
                    intent=existing_run.intent or "unknown",
                    category=existing_run.category or "general",
                    priority=existing_run.priority or ConversationPriority.NORMAL,
                    decision_status=existing_run.decision_status or AgentDecisionStatus.ESCALATED,
                    escalation_reason=existing_run.escalation_reason,
                    requires_human_approval=True,
                    confidence_score=existing_run.confidence_score or 0.0,
                    decision_summary="Reused existing completed agent run.",
                )
                return AgentExecutionResult(
                    agent_run_id=existing_run.id,
                    response_draft_id=existing_draft_id,
                    thread_id=thread_id,
                    prompt_version=existing_run.prompt_version,
                    response=reused_response,
                    reused_existing=True,
                )

        agent_run_id = uuid4()
        run_idempotency_key = (
            f"triage:{incoming_message_id}:rerun:{agent_run_id}"
            if force_rerun
            else f"triage:{incoming_message_id}"
        )
        prompt_version = get_prompt_version_tag()

        initial_state: AgentGraphState = {
            "tenant_id": str(ctx.tenant_id),
            "conversation_id": str(conversation_id),
            "incoming_message_id": str(incoming_message_id),
            "agent_run_id": str(agent_run_id),
            "agent_run_idempotency_key": run_idempotency_key,
            "prompt_version": prompt_version,
            "normalized_message": (
                normalized_message.model_dump(mode="json")
                if normalized_message is not None
                else None
            ),
            "channel_capabilities": (
                channel_capabilities.model_dump(mode="json")
                if channel_capabilities is not None
                else None
            ),
            "injection_signals": [],
            "relevant_conversation_context": {},
            "classified_intent": "general_inquiry",
            "category": "general",
            "intent_confidence": 0.0,
            "requires_knowledge_retrieval": True,
            "priority": str(ConversationPriority.NORMAL),
            "urgency_reason": "",
            "retrieval_query": "",
            "retrieved_evidence": [],
            "retrieval_diagnostics": None,
            "evidence_sufficient": False,
            "evidence_contradictory": False,
            "evidence_evaluation_notes": None,
            "evidence_escalation_reason": None,
            "generated_response": None,
            "source_references": [],
            "policy_violations": [],
            "decision_status": str(AgentDecisionStatus.ESCALATED),
            "escalation_reason": None,
            "approval_requirement": True,
            "confidence_score": 0.0,
            "internal_decision_summary": "",
            "tool_calls_audit": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": 0,
            "llm_error_message": None,
            "persisted_agent_run_id": None,
            "persisted_draft_id": None,
        }

        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "metadata": {
                "agent_run_id": str(agent_run_id),
                "tenant_id": str(ctx.tenant_id),
                "conversation_id": str(conversation_id),
                "incoming_message_id": str(incoming_message_id),
                "prompt_version": prompt_version,
            },
        }

        try:
            final_state = await self._graph.ainvoke(initial_state, config=config)
        except IdempotencyConflictError:
            async with self._uow_factory() as uow:
                existing_run = await uow.agent_runs.get_by_trigger_message(
                    tenant_id=ctx.tenant_id,
                    trigger_message_id=incoming_message_id,
                )
                if existing_run is None:
                    raise
                conv_drafts = await uow.response_drafts.list_by_conversation(
                    tenant_id=ctx.tenant_id,
                    conversation_id=conversation_id,
                )
                matched_draft = next(
                    (d for d in conv_drafts if d.agent_run_id == existing_run.id),
                    None,
                )
            existing_refs = [
                KnowledgeSourceRef.model_validate(src) for src in existing_run.referenced_sources
            ]
            reused_response = AgentResponse(
                response_subject=matched_draft.subject if matched_draft else None,
                response_body=matched_draft.body if matched_draft else "",
                referenced_knowledge_sources=existing_refs,
                intent=existing_run.intent or "unknown",
                category=existing_run.category or "general",
                priority=existing_run.priority or ConversationPriority.NORMAL,
                decision_status=existing_run.decision_status or AgentDecisionStatus.ESCALATED,
                escalation_reason=existing_run.escalation_reason,
                requires_human_approval=True,
                confidence_score=existing_run.confidence_score or 0.0,
                decision_summary="Reused existing agent run after concurrent idempotency conflict.",
            )
            return AgentExecutionResult(
                agent_run_id=existing_run.id,
                response_draft_id=matched_draft.id if matched_draft else None,
                thread_id=thread_id,
                prompt_version=existing_run.prompt_version,
                response=reused_response,
                reused_existing=True,
            )

        raw_draft = final_state.get("generated_response") or {}
        refs = [
            KnowledgeSourceRef.model_validate(ref)
            for ref in (final_state.get("source_references") or [])
        ]
        response = AgentResponse(
            response_subject=raw_draft.get("response_subject"),
            response_body=str(raw_draft.get("response_body") or ""),
            referenced_knowledge_sources=refs,
            intent=str(final_state["classified_intent"]),
            category=str(final_state["category"]),
            priority=ConversationPriority(final_state["priority"]),
            decision_status=AgentDecisionStatus(final_state["decision_status"]),
            escalation_reason=final_state.get("escalation_reason"),
            requires_human_approval=bool(final_state.get("approval_requirement", True)),
            confidence_score=float(final_state.get("confidence_score", 0.0)),
            decision_summary=str(final_state.get("internal_decision_summary") or ""),
        )

        persisted_run_id = (
            UUID(str(final_state["persisted_agent_run_id"]))
            if final_state.get("persisted_agent_run_id")
            else agent_run_id
        )
        persisted_draft_id = (
            UUID(str(final_state["persisted_draft_id"]))
            if final_state.get("persisted_draft_id")
            else None
        )

        logger.info(
            "support_agent_run_completed",
            tenant_id=str(ctx.tenant_id),
            conversation_id=str(conversation_id),
            incoming_message_id=str(incoming_message_id),
            agent_run_id=str(persisted_run_id),
            thread_id=thread_id,
            decision_status=str(response.decision_status),
            requires_human_approval=response.requires_human_approval,
            source_count=len(response.referenced_knowledge_sources),
            prompt_version=prompt_version,
        )

        return AgentExecutionResult(
            agent_run_id=persisted_run_id,
            response_draft_id=persisted_draft_id,
            thread_id=thread_id,
            prompt_version=prompt_version,
            response=response,
            reused_existing=False,
        )

    async def process_pending_triage_events(self, *, limit: int = 20) -> int:
        """Process pending `agent.triage_requested` outbox events idempotently."""
        now = utc_now()
        async with self._uow_factory() as uow:
            events = await uow.outbox.claim_pending_by_type(
                event_type="agent.triage_requested",
                available_before=now,
                limit=limit,
            )

        processed = 0
        for event in events:
            raw_conv = event.payload.get("conversation_id")
            raw_msg = event.payload.get("message_id")
            if not isinstance(raw_conv, str) or not isinstance(raw_msg, str):
                async with self._uow_factory() as uow:
                    await uow.outbox.mark_failed(
                        event_id=event.id,
                        last_error="Malformed agent.triage_requested payload.",
                        next_available_at=None,
                    )
                continue

            ctx = TenantContext(
                tenant_id=event.tenant_id,
                actor_type=ActorType.SYSTEM,
                actor_id="agent-triage-worker",
            )
            try:
                await self.run_for_message(
                    ctx,
                    conversation_id=UUID(raw_conv),
                    incoming_message_id=UUID(raw_msg),
                )
                async with self._uow_factory() as uow:
                    await uow.outbox.mark_dispatched(
                        event_id=event.id,
                        processed_at=utc_now(),
                    )
                processed += 1
            except Exception as exc:
                next_retry = (
                    utc_now() + timedelta(seconds=min(300, 15 * (2**event.attempt_count)))
                    if event.attempt_count < 3
                    else None
                )
                async with self._uow_factory() as uow:
                    await uow.outbox.mark_failed(
                        event_id=event.id,
                        last_error=str(exc),
                        next_available_at=next_retry,
                    )
                logger.warning(
                    "agent_triage_outbox_failed",
                    tenant_id=str(event.tenant_id),
                    outbox_event_id=str(event.id),
                    attempt=event.attempt_count + 1,
                    error_type=type(exc).__name__,
                )
        return processed
