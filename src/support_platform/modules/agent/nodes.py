"""LangGraph node implementations for the 10-stage grounded AI support workflow."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import structlog

from support_platform.core.domain.contracts import (
    AgentResponse,
    ChannelCapabilities,
    KnowledgeSourceRef,
    NormalizedMessage,
    RetrievalDiagnostics,
    RetrievalResult,
)
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    ChannelType,
    ConversationPriority,
)
from support_platform.core.ports.agent import ToolAuditRecord, ToolExecutionContext
from support_platform.core.ports.llm import LLMMessage, LLMProvider
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.agent.policies import (
    PolicyValidationResult,
    apply_priority_floor,
    decide_escalation,
    detect_prompt_injection,
    evaluate_evidence_gate,
    sanitize_untrusted_text,
    serialize_retrieved_chunk,
    validate_response_policy,
)
from support_platform.modules.agent.prompts import get_prompt_template, wrap_untrusted_block
from support_platform.modules.agent.schemas import (
    EvidenceSufficiencyOutput,
    GeneratedSupportDraftOutput,
    IntentClassificationOutput,
    PriorityDeterminationOutput,
)
from support_platform.modules.agent.state import AgentGraphState
from support_platform.modules.agent.tools import (
    AgentToolRegistry,
    ConversationContextPayload,
    PersistAgentDraftResult,
)
from support_platform.shared.errors import PlatformError, ResourceNotFoundError
from support_platform.shared.types import ActorType

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AgentNodeConfig:
    """Runtime thresholds and limits injected into LangGraph nodes."""

    evidence_min_score: float = 0.35
    min_confidence: float = 0.65
    max_history_messages: int = 10
    retrieval_top_k: int = 6
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1200


def _tool_ctx_from_state(state: AgentGraphState) -> ToolExecutionContext:
    return ToolExecutionContext(
        tenant_id=UUID(state["tenant_id"]),
        conversation_id=UUID(state["conversation_id"]),
        agent_run_id=UUID(state["agent_run_id"]),
        actor_type=ActorType.AGENT,
        actor_id=f"agent-run:{state['agent_run_id']}",
    )


def _append_audit(existing: list[dict[str, Any]], record: ToolAuditRecord) -> list[dict[str, Any]]:
    return [
        *existing,
        {
            "tool_name": record.tool_name,
            "agent_run_id": record.agent_run_id,
            "tenant_id": record.tenant_id,
            "conversation_id": record.conversation_id,
            "status": record.status,
            "duration_ms": record.duration_ms,
            "summary": record.summary,
        },
    ]


def _default_capabilities(channel: ChannelType) -> ChannelCapabilities:
    return ChannelCapabilities(
        channel=channel,
        supports_subject=(channel == ChannelType.EMAIL),
        supports_rich_text=(channel == ChannelType.EMAIL),
        supports_attachments=True,
        supports_threading=True,
        supports_delivery_receipts=True,
        has_reply_window=(channel in (ChannelType.WHATSAPP, ChannelType.INSTAGRAM)),
    )


class SupportAgentNodes:
    """Collection of the 10 LangGraph nodes decoupled from channel and DB drivers."""

    def __init__(
        self,
        *,
        uow_factory: Callable[[], UnitOfWork],
        llm_provider: LLMProvider,
        tool_registry: AgentToolRegistry,
        config: AgentNodeConfig | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._llm = llm_provider
        self._tools = tool_registry
        self._config = config or AgentNodeConfig()

    async def normalize_input_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 1: Normalize channel-independent message payload and scan for injections."""
        tenant_id = UUID(state["tenant_id"])
        message_id = UUID(state["incoming_message_id"])

        raw_msg = state.get("normalized_message")
        raw_caps = state.get("channel_capabilities")

        if raw_msg is not None:
            normalized = NormalizedMessage.model_validate(raw_msg)
            channel = normalized.channel
            topic = normalized.threading.topic
            text_content = normalized.text_content
            sender_role = str(normalized.sender.role)
            attachment_names = [att.filename for att in normalized.attachments]
            attachment_count = len(normalized.attachments)
        else:
            async with self._uow_factory() as uow:
                record = await uow.messages.get_by_id(tenant_id=tenant_id, message_id=message_id)
                if record is None:
                    raise ResourceNotFoundError("Incoming message not found in tenant scope.")
                conv = await uow.conversations.get_by_id(
                    tenant_id=tenant_id, conversation_id=record.conversation_id
                )
                attachments = await uow.messages.list_attachments(
                    tenant_id=tenant_id, message_id=record.id
                )
            channel = record.channel
            topic = conv.subject if conv is not None else None
            text_content = record.content
            sender_role = str(record.sender_role)
            attachment_names = [att.filename for att in attachments]
            attachment_count = len(attachments)

        clean_text = sanitize_untrusted_text(text_content)
        clean_topic = sanitize_untrusted_text(topic) if topic else None
        injection_signals = detect_prompt_injection(clean_text)
        if clean_topic:
            for sig in detect_prompt_injection(clean_topic):
                if sig not in injection_signals:
                    injection_signals.append(sig)
        for fname in attachment_names:
            for sig in detect_prompt_injection(fname):
                marker = f"attachment:{sig}"
                if marker not in injection_signals:
                    injection_signals.append(marker)

        caps = (
            ChannelCapabilities.model_validate(raw_caps)
            if raw_caps is not None
            else _default_capabilities(channel)
        )

        normalized_payload = {
            "message_id": str(message_id),
            "channel": str(channel),
            "sender_role": sender_role,
            "topic": clean_topic,
            "text_content": clean_text,
            "attachment_count": attachment_count,
            "attachment_filenames": [sanitize_untrusted_text(n) for n in attachment_names],
        }

        return {
            "normalized_message": normalized_payload,
            "channel_capabilities": caps.model_dump(mode="json"),
            "injection_signals": injection_signals,
            "relevant_conversation_context": {},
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

    async def classify_intent_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 2: Classify customer intent and category using structured LLM output."""
        if state.get("injection_signals"):
            return {
                "classified_intent": "security_prompt_injection",
                "category": "security",
                "intent_confidence": 1.0,
                "requires_knowledge_retrieval": False,
            }

        msg = state["normalized_message"] or {}
        template = get_prompt_template("intent_classification")
        raw_topic = str(msg.get("topic") or "")
        raw_text = str(msg.get("text_content") or "")
        user_content = (
            f"Channel: {msg.get('channel', 'unknown')}\n"
            f"{wrap_untrusted_block('untrusted_topic', raw_topic)}\n"
            f"{wrap_untrusted_block('untrusted_customer_message', raw_text)}"
        )

        try:
            result = await self._llm.generate_structured(
                messages=[
                    LLMMessage(role="system", content=template.system_prompt),
                    LLMMessage(role="user", content=user_content),
                ],
                response_model=IntentClassificationOutput,
                temperature=self._config.llm_temperature,
                max_tokens=min(400, self._config.llm_max_tokens),
                idempotency_key=f"{state['agent_run_id']}:intent",
            )
        except PlatformError as exc:
            logger.warning(
                "agent_intent_classification_failed",
                tenant_id=state["tenant_id"],
                agent_run_id=state["agent_run_id"],
                error_type=type(exc).__name__,
            )
            return {
                "classified_intent": "triage_error",
                "category": "general",
                "intent_confidence": 0.0,
                "requires_knowledge_retrieval": False,
                "llm_error_message": exc.message,
            }

        parsed = result.parsed
        return {
            "classified_intent": parsed.intent,
            "category": parsed.category,
            "intent_confidence": parsed.confidence,
            "requires_knowledge_retrieval": parsed.requires_knowledge_retrieval,
            "input_tokens": state["input_tokens"] + result.usage.input_tokens,
            "output_tokens": state["output_tokens"] + result.usage.output_tokens,
            "latency_ms": state["latency_ms"] + result.usage.latency_ms,
        }

    async def determine_priority_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 3: Determine conversation urgency/priority with deterministic safety floors."""
        msg = state["normalized_message"] or {}
        text = str(msg.get("text_content") or "")
        topic = str(msg.get("topic") or "") or None

        if state.get("injection_signals"):
            return {
                "priority": str(ConversationPriority.HIGH),
                "urgency_reason": "Prompt injection markers detected in untrusted input.",
            }

        if state.get("llm_error_message"):
            floor_priority, floor_reason = apply_priority_floor(
                text=text,
                topic=topic,
                llm_priority=ConversationPriority.HIGH,
            )
            return {
                "priority": str(floor_priority),
                "urgency_reason": floor_reason or "Escalated due to upstream LLM failure.",
            }

        template = get_prompt_template("priority_determination")
        user_content = (
            f"Intent: {state['classified_intent']}\n"
            f"Category: {state['category']}\n"
            f"{wrap_untrusted_block('untrusted_topic', topic or '')}\n"
            f"{wrap_untrusted_block('untrusted_customer_message', text)}"
        )

        try:
            result = await self._llm.generate_structured(
                messages=[
                    LLMMessage(role="system", content=template.system_prompt),
                    LLMMessage(role="user", content=user_content),
                ],
                response_model=PriorityDeterminationOutput,
                temperature=self._config.llm_temperature,
                max_tokens=min(300, self._config.llm_max_tokens),
                idempotency_key=f"{state['agent_run_id']}:priority",
            )
        except PlatformError as exc:
            logger.warning(
                "agent_priority_determination_failed",
                tenant_id=state["tenant_id"],
                agent_run_id=state["agent_run_id"],
                error_type=type(exc).__name__,
            )
            floor_priority, _ = apply_priority_floor(
                text=text,
                topic=topic,
                llm_priority=ConversationPriority.HIGH,
            )
            return {
                "priority": str(floor_priority),
                "urgency_reason": "Priority defaulted to high after LLM failure.",
                "llm_error_message": exc.message,
            }

        final_priority, floor_reason = apply_priority_floor(
            text=text,
            topic=topic,
            llm_priority=result.parsed.priority,
        )
        return {
            "priority": str(final_priority),
            "urgency_reason": floor_reason or result.parsed.urgency_reason,
            "input_tokens": state["input_tokens"] + result.usage.input_tokens,
            "output_tokens": state["output_tokens"] + result.usage.output_tokens,
            "latency_ms": state["latency_ms"] + result.usage.latency_ms,
        }

    async def load_conversation_context_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 4: Load tenant-scoped conversation history and settings via authorized tool."""
        tool_ctx = _tool_ctx_from_state(state)
        payload, audit = await self._tools.invoke(
            name="load_conversation_context",
            ctx=tool_ctx,
            raw_args={"message_limit": self._config.max_history_messages},
        )
        context_payload: ConversationContextPayload = payload

        # Also inspect recent attachment metadata for any injection markers.
        injection_signals = list(state.get("injection_signals") or [])
        for att in context_payload.incoming_message_attachments:
            for flag in att.get("injection_flags", []):
                marker = f"attachment:{flag}"
                if marker not in injection_signals:
                    injection_signals.append(marker)

        return {
            "relevant_conversation_context": context_payload.model_dump(mode="json"),
            "injection_signals": injection_signals,
            "tool_calls_audit": _append_audit(state["tool_calls_audit"], audit),
        }

    async def retrieve_knowledge_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 5: Retrieve grounded tenant knowledge passages via SearchKnowledgeBaseTool."""
        if (
            state.get("injection_signals")
            or state.get("llm_error_message")
            or not state.get("requires_knowledge_retrieval", True)
        ):
            return {
                "retrieval_query": "",
                "retrieved_evidence": [],
                "retrieval_diagnostics": None,
            }

        msg = state["normalized_message"] or {}
        topic = str(msg.get("topic") or "").strip()
        text = str(msg.get("text_content") or "").strip()
        combined_query = f"{topic}: {text}" if topic else text
        query_text = combined_query[:2000] or "general support inquiry"

        tool_ctx = _tool_ctx_from_state(state)
        try:
            raw_result, audit = await self._tools.invoke(
                name="search_knowledge_base",
                ctx=tool_ctx,
                raw_args={
                    "query_text": query_text,
                    "top_k": self._config.retrieval_top_k,
                },
            )
        except PlatformError as exc:
            logger.warning(
                "agent_knowledge_retrieval_failed",
                tenant_id=state["tenant_id"],
                agent_run_id=state["agent_run_id"],
                error_type=type(exc).__name__,
            )
            return {
                "retrieval_query": query_text,
                "retrieved_evidence": [],
                "retrieval_diagnostics": None,
                "evidence_escalation_reason": (
                    f"knowledge_retrieval_unavailable:{exc.message[:200]}"
                ),
            }

        retrieval_result: RetrievalResult = raw_result
        serialized_chunks = [serialize_retrieved_chunk(c) for c in retrieval_result.chunks]

        return {
            "retrieval_query": query_text,
            "retrieved_evidence": serialized_chunks,
            "retrieval_diagnostics": retrieval_result.diagnostics.model_dump(mode="json"),
            "tool_calls_audit": _append_audit(state["tool_calls_audit"], audit),
        }

    async def evaluate_evidence_sufficiency_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 6: Verify retrieved evidence sufficiency and check for contradictions."""
        if state.get("evidence_escalation_reason"):
            return {
                "evidence_sufficient": False,
                "evidence_contradictory": False,
                "evidence_evaluation_notes": state["evidence_escalation_reason"],
            }

        if state.get("llm_error_message"):
            err_snippet = (state["llm_error_message"] or "")[:200]
            return {
                "evidence_sufficient": False,
                "evidence_contradictory": False,
                "evidence_evaluation_notes": "Upstream LLM failure prevented evaluation.",
                "evidence_escalation_reason": f"llm_provider_failure:{err_snippet}",
            }

        msg = state["normalized_message"] or {}
        text = str(msg.get("text_content") or "")
        attachment_count = int(msg.get("attachment_count") or 0)
        chunks = state.get("retrieved_evidence") or []
        raw_diag = state.get("retrieval_diagnostics")
        diagnostics = RetrievalDiagnostics.model_validate(raw_diag) if raw_diag else None

        # Check if all retrieved chunks were tainted by indirect prompt injection.
        tainted_chunks = [c for c in chunks if c.get("injection_flags")]
        if tainted_chunks and all(not str(c.get("content") or "").strip() for c in tainted_chunks):
            return {
                "evidence_sufficient": False,
                "evidence_contradictory": False,
                "evidence_evaluation_notes": (
                    "Retrieved evidence contained adversarial instructions."
                ),
                "evidence_escalation_reason": "security_prompt_injection_in_knowledge",
            }

        injection_signals = list(state.get("injection_signals") or [])
        requires_kb = bool(state.get("requires_knowledge_retrieval", True))

        # Run LLM evidence evaluation only when deterministic pre-checks pass & KB is needed.
        llm_eval: EvidenceSufficiencyOutput | None = None
        added_in = 0
        added_out = 0
        added_ms = 0

        should_call_llm = (
            not injection_signals
            and requires_kb
            and len(chunks) > 0
            and (diagnostics is None or diagnostics.has_relevant_evidence)
            and max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
            >= self._config.evidence_min_score
        )
        if should_call_llm:
            template = get_prompt_template("evidence_sufficiency")
            passages_text = "\n\n".join(
                f"[{idx}] Title: {c['document_title']} (score={c['score']:.3f})\n{c['content']}"
                for idx, c in enumerate(chunks, start=1)
            )
            user_content = (
                f"Intent: {state['classified_intent']} | Category: {state['category']}\n"
                f"Valid passage indices: 1 to {len(chunks)} (list only matching indices).\n"
                f"{wrap_untrusted_block('untrusted_customer_message', text)}\n"
                f"{wrap_untrusted_block('retrieved_knowledge_evidence', passages_text)}"
            )
            try:
                result = await self._llm.generate_structured(
                    messages=[
                        LLMMessage(role="system", content=template.system_prompt),
                        LLMMessage(role="user", content=user_content),
                    ],
                    response_model=EvidenceSufficiencyOutput,
                    temperature=self._config.llm_temperature,
                    max_tokens=min(800, self._config.llm_max_tokens),
                    idempotency_key=f"{state['agent_run_id']}:evidence",
                )
                llm_eval = result.parsed
                added_in = result.usage.input_tokens
                added_out = result.usage.output_tokens
                added_ms = result.usage.latency_ms
            except PlatformError as exc:
                logger.warning(
                    "agent_evidence_evaluation_failed",
                    tenant_id=state["tenant_id"],
                    agent_run_id=state["agent_run_id"],
                    error_type=type(exc).__name__,
                )
                return {
                    "evidence_sufficient": False,
                    "evidence_contradictory": False,
                    "evidence_evaluation_notes": exc.message,
                    "evidence_escalation_reason": f"llm_provider_failure:{exc.message[:200]}",
                    "llm_error_message": exc.message,
                }

        verdict = evaluate_evidence_gate(
            intent=state["classified_intent"],
            requires_knowledge_retrieval=requires_kb,
            chunks=chunks,
            diagnostics=diagnostics,
            llm_eval=llm_eval,
            min_score=self._config.evidence_min_score,
            injection_signals=injection_signals,
            attachment_count=attachment_count,
            message_text=text,
        )

        return {
            "evidence_sufficient": verdict.is_sufficient,
            "evidence_contradictory": verdict.has_contradictions,
            "evidence_evaluation_notes": verdict.notes,
            "evidence_escalation_reason": verdict.escalation_reason,
            "input_tokens": state["input_tokens"] + added_in,
            "output_tokens": state["output_tokens"] + added_out,
            "latency_ms": state["latency_ms"] + added_ms,
        }

    async def generate_response_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 7: Generate grounded structured support draft from retrieved evidence."""
        msg = state["normalized_message"] or {}
        caps = ChannelCapabilities.model_validate(
            state["channel_capabilities"] or _default_capabilities(ChannelType.EMAIL).model_dump()
        )
        ctx_payload = state.get("relevant_conversation_context") or {}
        chunks = state.get("retrieved_evidence") or []

        passages_text = (
            "\n\n".join(
                f"[{idx}] Title: {c['document_title']} | DocID: {c['document_id']}\n{c['content']}"
                for idx, c in enumerate(chunks, start=1)
            )
            if chunks
            else "(No KB passages required for conversational acknowledgement.)"
        )

        history_lines = [
            f"- {m.get('sender_role', 'unknown')}: {str(m.get('content', ''))[:500]}"
            for m in (ctx_payload.get("recent_messages") or [])
        ]
        history_text = "\n".join(history_lines)

        template = get_prompt_template("response_generation")
        raw_topic = str(msg.get("topic") or "")
        raw_text = str(msg.get("text_content") or "")
        valid_range = f"1 to {len(chunks)}" if chunks else "none"
        user_content = (
            f"Channel: {caps.channel} | supports_subject={caps.supports_subject} "
            f"| max_message_chars={caps.max_message_chars}\n"
            f"Customer Locale: {ctx_payload.get('customer_locale', 'en')}\n"
            f"Intent: {state['classified_intent']} | Category: {state['category']} "
            f"| Priority: {state['priority']}\n"
            f"Valid citation indices: {valid_range}\n"
            f"{wrap_untrusted_block('untrusted_conversation_history', history_text)}\n"
            f"{wrap_untrusted_block('untrusted_topic', raw_topic)}\n"
            f"{wrap_untrusted_block('untrusted_customer_message', raw_text)}\n"
            f"{wrap_untrusted_block('retrieved_knowledge_evidence', passages_text)}"
        )

        try:
            result = await self._llm.generate_structured(
                messages=[
                    LLMMessage(role="system", content=template.system_prompt),
                    LLMMessage(role="user", content=user_content),
                ],
                response_model=GeneratedSupportDraftOutput,
                temperature=self._config.llm_temperature,
                max_tokens=self._config.llm_max_tokens,
                idempotency_key=f"{state['agent_run_id']}:generate",
            )
        except PlatformError as exc:
            logger.warning(
                "agent_response_generation_failed",
                tenant_id=state["tenant_id"],
                agent_run_id=state["agent_run_id"],
                error_type=type(exc).__name__,
            )
            return {
                "generated_response": None,
                "llm_error_message": exc.message,
            }

        return {
            "generated_response": result.parsed.model_dump(mode="json"),
            "confidence_score": result.parsed.confidence_score,
            "internal_decision_summary": result.parsed.internal_decision_summary,
            "input_tokens": state["input_tokens"] + result.usage.input_tokens,
            "output_tokens": state["output_tokens"] + result.usage.output_tokens,
            "latency_ms": state["latency_ms"] + result.usage.latency_ms,
        }

    async def validate_response_policy_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 8: Enforce grounding citations, trace-leak checks, channel rules, and approval."""
        raw_draft = state.get("generated_response")
        if raw_draft is None:
            return {
                "policy_violations": ["no_generated_draft"],
                "source_references": [],
                "approval_requirement": True,
            }

        draft = GeneratedSupportDraftOutput.model_validate(raw_draft)
        caps = ChannelCapabilities.model_validate(
            state["channel_capabilities"] or _default_capabilities(ChannelType.EMAIL).model_dump()
        )
        ctx_payload = state.get("relevant_conversation_context") or {}
        auto_send_enabled = bool(ctx_payload.get("auto_send_enabled", False))

        policy_result = validate_response_policy(
            draft=draft,
            retrieved_chunks=state.get("retrieved_evidence") or [],
            intent=state["classified_intent"],
            requires_knowledge_retrieval=bool(state.get("requires_knowledge_retrieval", True)),
            capabilities=caps,
            auto_send_enabled=auto_send_enabled,
            min_confidence=self._config.min_confidence,
        )

        updated_draft = {
            **draft.model_dump(mode="json"),
            "response_subject": policy_result.sanitized_subject,
            "response_body": policy_result.sanitized_body,
        }

        return {
            "generated_response": updated_draft,
            "source_references": [
                ref.model_dump(mode="json") for ref in policy_result.source_references
            ],
            "policy_violations": policy_result.violations,
            "approval_requirement": policy_result.requires_human_approval,
        }

    async def decide_escalation_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 9: Make deterministic escalation vs draft-ready decision."""
        raw_draft = state.get("generated_response")
        policy_result: PolicyValidationResult | None = None
        llm_escalation_reason: str | None = None
        if raw_draft is not None:
            draft = GeneratedSupportDraftOutput.model_validate(raw_draft)
            llm_escalation_reason = draft.escalation_reason
            refs = [
                KnowledgeSourceRef.model_validate(r) for r in (state.get("source_references") or [])
            ]
            violations = list(state.get("policy_violations") or [])
            policy_result = PolicyValidationResult(
                passed=len(violations) == 0,
                violations=violations,
                source_references=refs,
                sanitized_subject=draft.response_subject,
                sanitized_body=draft.response_body,
                requires_human_approval=bool(state.get("approval_requirement", True)),
            )

        decision_status, escalation_reason, requires_approval = decide_escalation(
            evidence_sufficient=bool(state.get("evidence_sufficient", False)),
            evidence_escalation_reason=state.get("evidence_escalation_reason"),
            policy_result=policy_result,
            llm_error_message=state.get("llm_error_message"),
            llm_escalation_reason=llm_escalation_reason,
            confidence_score=float(state.get("confidence_score", 0.0)),
            min_confidence=self._config.min_confidence,
        )

        internal_summary = (state.get("internal_decision_summary") or "").strip()
        if not internal_summary:
            notes = state.get("evidence_evaluation_notes") or ""
            internal_summary = (
                f"Decision={decision_status}; intent={state.get('classified_intent', 'unknown')}; "
                f"priority={state.get('priority', 'normal')}; "
                f"reason={escalation_reason or 'grounded_draft_ready'}."
            )
            if notes:
                internal_summary = f"{internal_summary} Notes: {notes}"
        internal_summary = internal_summary[:1000]

        sanitized_draft = dict(raw_draft) if raw_draft is not None else {}
        if decision_status == AgentDecisionStatus.ESCALATED:
            sanitized_draft["response_subject"] = None
            sanitized_draft["response_body"] = ""

        return {
            "generated_response": sanitized_draft,
            "decision_status": str(decision_status),
            "escalation_reason": escalation_reason,
            "approval_requirement": requires_approval,
            "internal_decision_summary": internal_summary,
        }

    async def persist_draft_node(self, state: AgentGraphState) -> dict[str, Any]:
        """Node 10: Atomically persist AgentRun, optional ResponseDraft, and AuditEvent via tool."""
        raw_draft = state.get("generated_response") or {}
        refs = [
            KnowledgeSourceRef.model_validate(ref) for ref in (state.get("source_references") or [])
        ]
        decision_status = AgentDecisionStatus(state["decision_status"])
        priority = ConversationPriority(state["priority"])

        response_contract = AgentResponse(
            response_subject=raw_draft.get("response_subject"),
            response_body=str(raw_draft.get("response_body") or ""),
            referenced_knowledge_sources=refs,
            intent=state["classified_intent"],
            category=state["category"],
            priority=priority,
            decision_status=decision_status,
            escalation_reason=state.get("escalation_reason"),
            requires_human_approval=bool(state.get("approval_requirement", True)),
            confidence_score=float(state.get("confidence_score", 0.0)),
            decision_summary=state.get("internal_decision_summary") or "",
        )

        # Ensure audit payload is strictly JSON-compatible
        audit_entries = json.loads(json.dumps(state.get("tool_calls_audit") or []))
        tool_ctx = _tool_ctx_from_state(state)
        raw_persist_result, persist_audit = await self._tools.invoke(
            name="persist_agent_draft",
            ctx=tool_ctx,
            raw_args={
                "trigger_message_id": state["incoming_message_id"],
                "model_provider": self._llm.provider_name,
                "model_name": self._llm.model_name,
                "prompt_version": state["prompt_version"],
                "response": response_contract,
                "idempotency_key": state.get("agent_run_idempotency_key"),
                "tool_calls_audit": audit_entries,
                "input_tokens": int(state.get("input_tokens", 0)),
                "output_tokens": int(state.get("output_tokens", 0)),
                "latency_ms": int(state.get("latency_ms", 0)),
            },
        )
        persisted: PersistAgentDraftResult = raw_persist_result
        return {
            "persisted_agent_run_id": str(persisted.agent_run_id),
            "persisted_draft_id": (
                str(persisted.response_draft_id)
                if persisted.response_draft_id is not None
                else None
            ),
            "tool_calls_audit": _append_audit(state["tool_calls_audit"], persist_audit),
        }
