"""AgentRun and ResponseDraft SQLAlchemy repositories."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from support_platform.adapters.persistence.models.agent import AgentRunModel, ResponseDraftModel
from support_platform.core.domain.entities import AgentRun, ResponseDraft
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    AgentRunStatus,
    ConversationPriority,
    ResponseDraftStatus,
)
from support_platform.shared.errors import IdempotencyConflictError, ResourceNotFoundError


def _to_agent_run(row: AgentRunModel) -> AgentRun:
    return AgentRun(
        id=row.id,
        tenant_id=row.tenant_id,
        conversation_id=row.conversation_id,
        trigger_message_id=row.trigger_message_id,
        status=row.status,
        model_provider=row.model_provider,
        model_name=row.model_name,
        prompt_version=row.prompt_version,
        intent=row.intent,
        category=row.category,
        priority=row.priority,
        decision_status=row.decision_status,
        escalation_reason=row.escalation_reason,
        confidence_score=row.confidence_score,
        referenced_sources=row.referenced_sources_json,
        tool_calls_audit=row.tool_calls_audit_json,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        latency_ms=row.latency_ms,
        error_message=row.error_message,
        started_at=row.started_at,
        completed_at=row.completed_at,
        idempotency_key=row.idempotency_key,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class SqlAlchemyAgentRunRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        conversation_id: UUID,
        trigger_message_id: UUID,
        status: AgentRunStatus,
        model_provider: str,
        model_name: str,
        prompt_version: str,
        started_at: datetime,
        agent_run_id: UUID | None = None,
        idempotency_key: str | None = None,
    ) -> AgentRun:
        row = AgentRunModel(
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            trigger_message_id=trigger_message_id,
            status=status,
            model_provider=model_provider,
            model_name=model_name,
            prompt_version=prompt_version,
            started_at=started_at,
            idempotency_key=idempotency_key,
        )
        if agent_run_id is not None:
            row.id = agent_run_id
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                f"AgentRun with idempotency_key '{idempotency_key}' already exists."
            ) from exc
        return _to_agent_run(row)

    async def complete(
        self,
        *,
        tenant_id: UUID,
        agent_run_id: UUID,
        status: AgentRunStatus,
        intent: str | None,
        category: str | None,
        priority: ConversationPriority | None,
        decision_status: AgentDecisionStatus | None,
        escalation_reason: str | None,
        confidence_score: float | None,
        referenced_sources: list[dict[str, JsonValue]],
        tool_calls_audit: list[dict[str, JsonValue]],
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        completed_at: datetime,
        error_message: str | None = None,
    ) -> AgentRun:
        stmt = select(AgentRunModel).where(
            AgentRunModel.tenant_id == tenant_id,
            AgentRunModel.id == agent_run_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("AgentRun not found in tenant scope.")
        row.status = status
        row.intent = intent
        row.category = category
        row.priority = priority
        row.decision_status = decision_status
        row.escalation_reason = escalation_reason
        row.confidence_score = confidence_score
        row.referenced_sources_json = list(referenced_sources)
        row.tool_calls_audit_json = list(tool_calls_audit)
        row.input_tokens = input_tokens
        row.output_tokens = output_tokens
        row.latency_ms = latency_ms
        row.completed_at = completed_at
        row.error_message = error_message
        await self._session.flush()
        return _to_agent_run(row)

    async def get_by_id(self, *, tenant_id: UUID, agent_run_id: UUID) -> AgentRun | None:
        stmt = select(AgentRunModel).where(
            AgentRunModel.tenant_id == tenant_id,
            AgentRunModel.id == agent_run_id,
        )
        row = await self._session.scalar(stmt)
        return _to_agent_run(row) if row is not None else None

    async def get_by_trigger_message(
        self, *, tenant_id: UUID, trigger_message_id: UUID
    ) -> AgentRun | None:
        stmt = (
            select(AgentRunModel)
            .where(
                AgentRunModel.tenant_id == tenant_id,
                AgentRunModel.trigger_message_id == trigger_message_id,
            )
            .order_by(AgentRunModel.created_at.desc())
            .limit(1)
        )
        row = await self._session.scalar(stmt)
        return _to_agent_run(row) if row is not None else None

    async def list_by_conversation(
        self, *, tenant_id: UUID, conversation_id: UUID
    ) -> list[AgentRun]:
        stmt = (
            select(AgentRunModel)
            .where(
                AgentRunModel.tenant_id == tenant_id,
                AgentRunModel.conversation_id == conversation_id,
            )
            .order_by(AgentRunModel.created_at.desc())
        )
        rows = (await self._session.scalars(stmt)).all()
        return [_to_agent_run(r) for r in rows]


class SqlAlchemyResponseDraftRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        agent_run_id: UUID,
        conversation_id: UUID,
        subject: str | None,
        body: str,
        status: ResponseDraftStatus = ResponseDraftStatus.PENDING_APPROVAL,
        requires_human_approval: bool = True,
    ) -> ResponseDraft:
        row = ResponseDraftModel(
            tenant_id=tenant_id,
            agent_run_id=agent_run_id,
            conversation_id=conversation_id,
            subject=subject,
            body=body,
            status=status,
            requires_human_approval=requires_human_approval,
        )
        self._session.add(row)
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise IdempotencyConflictError(
                f"ResponseDraft already exists for AgentRun '{agent_run_id}'."
            ) from exc
        return ResponseDraft.model_validate(row)

    async def get_by_id(self, *, tenant_id: UUID, draft_id: UUID) -> ResponseDraft | None:
        stmt = select(ResponseDraftModel).where(
            ResponseDraftModel.tenant_id == tenant_id,
            ResponseDraftModel.id == draft_id,
        )
        row = await self._session.scalar(stmt)
        return ResponseDraft.model_validate(row) if row is not None else None

    async def list_by_conversation(
        self, *, tenant_id: UUID, conversation_id: UUID
    ) -> list[ResponseDraft]:
        stmt = (
            select(ResponseDraftModel)
            .where(
                ResponseDraftModel.tenant_id == tenant_id,
                ResponseDraftModel.conversation_id == conversation_id,
            )
            .order_by(ResponseDraftModel.created_at.desc())
        )
        rows = (await self._session.scalars(stmt)).all()
        return [ResponseDraft.model_validate(r) for r in rows]

    async def list_by_tenant(
        self,
        *,
        tenant_id: UUID,
        status: ResponseDraftStatus | None = None,
        conversation_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ResponseDraft]:
        stmt = select(ResponseDraftModel).where(ResponseDraftModel.tenant_id == tenant_id)
        if status is not None:
            stmt = stmt.where(ResponseDraftModel.status == status)
        if conversation_id is not None:
            stmt = stmt.where(ResponseDraftModel.conversation_id == conversation_id)
        stmt = stmt.order_by(ResponseDraftModel.created_at.desc()).limit(limit).offset(offset)
        rows = (await self._session.scalars(stmt)).all()
        return [ResponseDraft.model_validate(r) for r in rows]

    async def update_edits(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        edited_subject: str | None = None,
        edited_body: str | None = None,
        set_subject: bool = False,
        set_body: bool = False,
    ) -> ResponseDraft:
        stmt = select(ResponseDraftModel).where(
            ResponseDraftModel.tenant_id == tenant_id,
            ResponseDraftModel.id == draft_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
        if set_subject:
            row.edited_subject = edited_subject
        if set_body:
            row.edited_body = edited_body
        await self._session.flush()
        return ResponseDraft.model_validate(row)

    async def update_status(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        status: ResponseDraftStatus,
    ) -> ResponseDraft:
        stmt = select(ResponseDraftModel).where(
            ResponseDraftModel.tenant_id == tenant_id,
            ResponseDraftModel.id == draft_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
        row.status = status
        await self._session.flush()
        return ResponseDraft.model_validate(row)

    async def update_review(
        self,
        *,
        tenant_id: UUID,
        draft_id: UUID,
        status: ResponseDraftStatus,
        reviewed_by_user_id: UUID | None,
        edited_body: str | None,
        rejection_reason: str | None,
        reviewed_at: datetime,
        edited_subject: str | None = None,
        set_edited_subject: bool = False,
        set_edited_body: bool = False,
    ) -> ResponseDraft:
        stmt = select(ResponseDraftModel).where(
            ResponseDraftModel.tenant_id == tenant_id,
            ResponseDraftModel.id == draft_id,
        )
        row = await self._session.scalar(stmt)
        if row is None:
            raise ResourceNotFoundError("ResponseDraft not found in tenant scope.")
        row.status = status
        row.reviewed_by_user_id = reviewed_by_user_id
        if set_edited_subject or edited_subject is not None:
            row.edited_subject = edited_subject
        if set_edited_body or edited_body is not None:
            row.edited_body = edited_body
        row.rejection_reason = rejection_reason
        row.reviewed_at = reviewed_at
        await self._session.flush()
        return ResponseDraft.model_validate(row)
