"""LangGraph StateGraph construction and conversation-scoped thread ID helpers."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from support_platform.modules.agent.nodes import SupportAgentNodes
from support_platform.modules.agent.state import AgentGraphState


def make_conversation_thread_id(*, tenant_id: UUID, conversation_id: UUID) -> str:
    """Build a deterministic, tenant-isolated LangGraph thread_id for a conversation."""
    return f"tenant:{tenant_id}:conversation:{conversation_id}"


def _route_after_evidence(state: AgentGraphState) -> str:
    """Skip LLM response generation when evidence is insufficient or an error occurred."""
    if state.get("llm_error_message"):
        return "escalation_decision"
    if state.get("evidence_sufficient"):
        return "response_generation"
    return "escalation_decision"


def _route_after_generation(state: AgentGraphState) -> str:
    """Bypass draft policy check and escalate immediately if LLM generation failed."""
    if state.get("llm_error_message") or state.get("generated_response") is None:
        return "escalation_decision"
    return "response_policy_validation"


def build_support_agent_graph(
    nodes: SupportAgentNodes,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgentGraphState, Any, AgentGraphState, AgentGraphState]:
    """Compile the 10-node grounded AI customer support StateGraph."""
    workflow: StateGraph[AgentGraphState, Any, AgentGraphState, AgentGraphState] = StateGraph(
        AgentGraphState
    )

    workflow.add_node("input_normalization", nodes.normalize_input_node)
    workflow.add_node("intent_classification", nodes.classify_intent_node)
    workflow.add_node("priority_determination", nodes.determine_priority_node)
    workflow.add_node("conversation_context_loading", nodes.load_conversation_context_node)
    workflow.add_node("knowledge_retrieval", nodes.retrieve_knowledge_node)
    workflow.add_node("evidence_sufficiency_evaluation", nodes.evaluate_evidence_sufficiency_node)
    workflow.add_node("response_generation", nodes.generate_response_node)
    workflow.add_node("response_policy_validation", nodes.validate_response_policy_node)
    workflow.add_node("escalation_decision", nodes.decide_escalation_node)
    workflow.add_node("draft_persistence", nodes.persist_draft_node)

    workflow.add_edge(START, "input_normalization")
    workflow.add_edge("input_normalization", "intent_classification")
    workflow.add_edge("intent_classification", "priority_determination")
    workflow.add_edge("priority_determination", "conversation_context_loading")
    workflow.add_edge("conversation_context_loading", "knowledge_retrieval")
    workflow.add_edge("knowledge_retrieval", "evidence_sufficiency_evaluation")

    workflow.add_conditional_edges(
        "evidence_sufficiency_evaluation",
        _route_after_evidence,
        {
            "response_generation": "response_generation",
            "escalation_decision": "escalation_decision",
        },
    )
    workflow.add_conditional_edges(
        "response_generation",
        _route_after_generation,
        {
            "response_policy_validation": "response_policy_validation",
            "escalation_decision": "escalation_decision",
        },
    )
    workflow.add_edge("response_policy_validation", "escalation_decision")
    workflow.add_edge("escalation_decision", "draft_persistence")
    workflow.add_edge("draft_persistence", END)

    return workflow.compile(checkpointer=checkpointer)
