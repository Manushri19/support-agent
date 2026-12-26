"""Typed LangGraph state definition for the multi-tenant AI support agent."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentGraphState(TypedDict):
    """Explicitly typed, JSON/msgpack-serializable LangGraph state for support triage."""

    tenant_id: str
    conversation_id: str
    incoming_message_id: str
    agent_run_id: str
    agent_run_idempotency_key: str | None
    prompt_version: str

    # Normalized, channel-agnostic input
    normalized_message: dict[str, Any] | None
    channel_capabilities: dict[str, Any] | None
    injection_signals: list[str]

    # Loaded tenant-scoped context
    relevant_conversation_context: dict[str, Any]

    # Triage classification
    classified_intent: str
    category: str
    intent_confidence: float
    requires_knowledge_retrieval: bool
    priority: str
    urgency_reason: str

    # Retrieval & grounding evaluation
    retrieval_query: str
    retrieved_evidence: list[dict[str, Any]]
    retrieval_diagnostics: dict[str, Any] | None
    evidence_sufficient: bool
    evidence_contradictory: bool
    evidence_evaluation_notes: str | None
    evidence_escalation_reason: str | None

    # Generation, policy validation & escalation decision
    generated_response: dict[str, Any] | None
    source_references: list[dict[str, Any]]
    policy_violations: list[str]
    decision_status: str
    escalation_reason: str | None
    approval_requirement: bool
    confidence_score: float
    internal_decision_summary: str

    # Telemetry, audit & persistence
    tool_calls_audit: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    latency_ms: int
    llm_error_message: str | None
    persisted_agent_run_id: str | None
    persisted_draft_id: str | None
