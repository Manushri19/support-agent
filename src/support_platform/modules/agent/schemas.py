"""Pydantic structured output schemas for each LLM-powered stage of the support agent."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from support_platform.core.domain.enums import ConversationPriority


class IntentClassificationOutput(BaseModel):
    """Structured intent and category classification emitted by the intent node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=128)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_knowledge_retrieval: bool = True
    summary: str = Field(min_length=1, max_length=300)


class PriorityDeterminationOutput(BaseModel):
    """Structured urgency and priority assessment emitted by the priority node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    priority: ConversationPriority
    urgency_reason: str = Field(min_length=1, max_length=300)


class EvidenceSufficiencyOutput(BaseModel):
    """Structured grounding and contradiction evaluation over retrieved passages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_sufficient: bool
    has_contradictions: bool = False
    contradiction_details: str | None = Field(default=None, max_length=500)
    missing_information: str | None = Field(default=None, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_chunk_indices: list[int] = Field(
        default_factory=list,
        max_length=10,
        description="1-based indices of supporting passages from retrieved evidence (max 10).",
    )
    evaluation_summary: str = Field(min_length=1, max_length=500)


class GeneratedSupportDraftOutput(BaseModel):
    """Structured draft response and internal decision summary emitted by generation node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    response_subject: str | None = Field(default=None, max_length=300)
    response_body: str = Field(default="", max_length=20000)
    cited_chunk_indices: list[int] = Field(
        default_factory=list,
        max_length=10,
        description="1-based indices of cited passages from retrieved evidence (max 10).",
    )
    can_answer: bool
    escalation_reason: str | None = Field(default=None, max_length=1000)
    confidence_score: float = Field(ge=0.0, le=1.0)
    internal_decision_summary: str = Field(min_length=1, max_length=1000)
