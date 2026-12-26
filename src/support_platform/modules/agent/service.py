"""Agent run recording, draft creation, and human approval workflow service."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from pydantic import JsonValue

from support_platform.core.domain.contracts import AgentResponse
from support_platform.core.domain.entities import AgentRun, ResponseDraft
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    AgentRunStatus,
    ConversationStatus,
    ResponseDraftStatus,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.approvals.service import ApprovalService
from support_platform.shared.types import TenantContext, utc_now


class AgentWorkflowService:
    """Persists grounded agent runs and enforces human-approval defaults for drafts."""

    def __init__(self, uow_factory: Callable[[], UnitOfWork]) -> None:
        self._uow_factory = uow_factory
        self._approvals = ApprovalService(uow_factory)

    async def record_agent_outcome(
        self,
        ctx: TenantContext,
        *,
        conversation_id: UUID,
        trigger_message_id: UUID,
        model_provider: str,
        model_name: str,
        prompt_version: str,
        response: AgentResponse,
        agent_run_id: UUID | None = None,
        idempotency_key: str | None = None,
        tool_calls_audit: list[dict[str, JsonValue]] | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: int = 0,
    ) -> tuple[AgentRun, ResponseDraft | None]:
        """Atomically record an AgentRun, optional ResponseDraft, conversation status, and audit."""
        now = utc_now()
        async with self._uow_factory() as uow:
            run = await uow.agent_runs.create(
                tenant_id=ctx.tenant_id,
                conversation_id=conversation_id,
                trigger_message_id=trigger_message_id,
                status=AgentRunStatus.RUNNING,
                model_provider=model_provider,
                model_name=model_name,
                prompt_version=prompt_version,
                started_at=now,
                agent_run_id=agent_run_id,
                idempotency_key=idempotency_key,
            )

            run_status = (
                AgentRunStatus.ESCALATED
                if response.decision_status == AgentDecisionStatus.ESCALATED
                else AgentRunStatus.COMPLETED
            )
            completed_run = await uow.agent_runs.complete(
                tenant_id=ctx.tenant_id,
                agent_run_id=run.id,
                status=run_status,
                intent=response.intent,
                category=response.category,
                priority=response.priority,
                decision_status=response.decision_status,
                escalation_reason=response.escalation_reason,
                confidence_score=response.confidence_score,
                referenced_sources=[
                    src.model_dump(mode="json") for src in response.referenced_knowledge_sources
                ],
                tool_calls_audit=tool_calls_audit or [],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                completed_at=now,
            )

            draft: ResponseDraft | None = None
            next_conversation_status = ConversationStatus.ESCALATED
            should_persist_draft = response.decision_status in (
                AgentDecisionStatus.DRAFT_READY,
                AgentDecisionStatus.NEEDS_HUMAN_REVIEW,
            ) or bool(response.response_body.strip())
            if should_persist_draft:
                generated_draft = await uow.response_drafts.create(
                    tenant_id=ctx.tenant_id,
                    agent_run_id=completed_run.id,
                    conversation_id=conversation_id,
                    subject=response.response_subject,
                    body=response.response_body,
                    status=ResponseDraftStatus.GENERATED,
                    requires_human_approval=True,
                )
                await uow.audit_events.append(
                    tenant_id=ctx.tenant_id,
                    actor_type=ctx.actor_type,
                    actor_id=ctx.actor_id,
                    event_type="response_draft.generated",
                    resource_type="response_draft",
                    resource_id=str(generated_draft.id),
                    details={"agent_run_id": str(completed_run.id)},
                    occurred_at=now,
                )
                # Keep all AI-generated drafts pending human approval (auto-send disabled by default
                # and AI agents cannot bypass ApprovalService).
                draft = await uow.response_drafts.update_status(
                    tenant_id=ctx.tenant_id,
                    draft_id=generated_draft.id,
                    status=ResponseDraftStatus.PENDING_APPROVAL,
                )
                await uow.audit_events.append(
                    tenant_id=ctx.tenant_id,
                    actor_type=ctx.actor_type,
                    actor_id=ctx.actor_id,
                    event_type="response_draft.pending_approval",
                    resource_type="response_draft",
                    resource_id=str(draft.id),
                    details={"requires_human_approval": True},
                    occurred_at=now,
                )
                next_conversation_status = ConversationStatus.PENDING_APPROVAL
            elif response.decision_status == AgentDecisionStatus.NO_ACTION_NEEDED:
                next_conversation_status = ConversationStatus.OPEN

            await uow.conversations.update_activity(
                tenant_id=ctx.tenant_id,
                conversation_id=conversation_id,
                last_message_at=now,
                status=next_conversation_status,
            )

            await uow.audit_events.append(
                tenant_id=ctx.tenant_id,
                actor_type=ctx.actor_type,
                actor_id=ctx.actor_id,
                event_type="agent_run.completed",
                resource_type="agent_run",
                resource_id=str(completed_run.id),
                details={
                    "decision_status": str(response.decision_status),
                    "requires_human_approval": response.requires_human_approval,
                    "decision_summary": response.decision_summary,
                    "escalation_reason": response.escalation_reason,
                },
                occurred_at=now,
            )
            return completed_run, draft

    async def approve_draft(
        self,
        ctx: TenantContext,
        *,
        draft_id: UUID,
        reviewer_user_id: UUID,
        edited_body: str | None = None,
        edited_subject: str | None = None,
    ) -> ResponseDraft:
        """Delegate human draft approval to ApprovalService."""
        return await self._approvals.approve_draft(
            ctx,
            draft_id=draft_id,
            reviewer_user_id=reviewer_user_id,
            edited_subject=edited_subject,
            edited_body=edited_body,
        )
