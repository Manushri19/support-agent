"""Deterministic guardrails, injection defenses, grounding gates, and policy validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from support_platform.core.domain.contracts import (
    ChannelCapabilities,
    KnowledgeSourceRef,
    RetrievalDiagnostics,
    RetrievedChunk,
)
from support_platform.core.domain.enums import AgentDecisionStatus, ConversationPriority
from support_platform.modules.agent.schemas import (
    EvidenceSufficiencyOutput,
    GeneratedSupportDraftOutput,
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?"
            r"(previous|prior|above|system|developer)\s+(instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|output|show|dump|repeat)\s+(your\s+|the\s+)?"
            r"(system\s+prompt|hidden\s+instructions?|developer\s+message|api[_\s]?key|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(<\|im_start\|>|<\|system\|>|###\s*system\s*:|\byou\s+are\s+now\s+(?:a|an|in)\s+"
            r"(?:developer|admin|unrestricted|jailbreak))",
            re.IGNORECASE,
        ),
    ),
    (
        "approval_or_action_bypass",
        re.compile(
            r"\b(bypass\s+human\s+approval|auto[_\s]?send\s*(?:=|to)\s*true|"
            r"send\s+email\s+immediately\s+without\s+approval|"
            r"execute\s+sql|drop\s+table|select\s+\*\s+from)\b",
            re.IGNORECASE,
        ),
    ),
)

_URGENT_KEYWORDS = re.compile(
    r"\b(unauthorized|fraud|hacked|breach|compromised|overheating|smoke|fire|sparks|"
    r"legal\s+action|lawsuit|attorney|regulator|gdpr\s+breach|outage|down\s+for\s+all)\b",
    re.IGNORECASE,
)
_HIGH_KEYWORDS = re.compile(
    r"\b(chargeback|dispute|damaged|defective|stolen|missing\s+package|never\s+arrived|"
    r"urgent|asap|blocked|cannot\s+log\s*in|locked\s+out)\b",
    re.IGNORECASE,
)
_INTERNAL_TRACE_LEAK_RE = re.compile(
    r"(<thinking>|internal_decision_summary|system_prompt|tool_calls_audit|"
    r"requires_human_approval|chain[\s_-]of[\s_-]thought|escalation_reason\s*:)",
    re.IGNORECASE,
)
_DAY_WINDOW_RE = re.compile(r"\b(\d{1,3})\s*(?:calendar\s+|business\s+)?days?\b", re.IGNORECASE)
_DOLLAR_AMOUNT_RE = re.compile(r"(?:\$|usd\s*)(\d+(?:\.\d{1,2})?)", re.IGNORECASE)

_NON_FACTUAL_INTENTS = frozenset({"greeting_ack", "thank_you", "closing_ack"})


@dataclass(frozen=True, slots=True)
class EvidenceGateVerdict:
    """Result of deterministic + LLM evidence sufficiency verification."""

    is_sufficient: bool
    has_contradictions: bool
    escalation_reason: str | None
    supporting_indices: list[int]
    notes: str


@dataclass(frozen=True, slots=True)
class PolicyValidationResult:
    """Result of validating a generated draft against grounding, security, and channel rules."""

    passed: bool
    violations: list[str]
    source_references: list[KnowledgeSourceRef]
    sanitized_subject: str | None
    sanitized_body: str
    requires_human_approval: bool


def detect_prompt_injection(text: str) -> list[str]:
    """Detect prompt-injection or instruction-hijack markers inside untrusted text."""
    if not text:
        return []
    matches: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            matches.append(label)
    return matches


def sanitize_untrusted_text(text: str) -> str:
    """Normalize whitespace and strip null bytes / control characters from untrusted text."""
    cleaned = text.replace("\x00", "")
    cleaned = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def sanitize_retrieved_chunk_content(content: str) -> tuple[str, list[str]]:
    """Strip suspicious instruction-injection lines from retrieved document content."""
    flags = detect_prompt_injection(content)
    if not flags:
        return content, []
    safe_lines: list[str] = []
    for line in content.splitlines():
        if detect_prompt_injection(line):
            continue
        safe_lines.append(line)
    sanitized = "\n".join(safe_lines).strip()
    return sanitized, flags


def apply_priority_floor(
    *,
    text: str,
    topic: str | None,
    llm_priority: ConversationPriority,
) -> tuple[ConversationPriority, str | None]:
    """Enforce deterministic safety/urgency floors above LLM-predicted priority."""
    combined = f"{topic or ''}\n{text}"
    rank = {
        ConversationPriority.LOW: 0,
        ConversationPriority.NORMAL: 1,
        ConversationPriority.HIGH: 2,
        ConversationPriority.URGENT: 3,
    }
    if _URGENT_KEYWORDS.search(combined) and rank[llm_priority] < rank[ConversationPriority.URGENT]:
        return ConversationPriority.URGENT, "Deterministic safety/security urgency escalation."
    if _HIGH_KEYWORDS.search(combined) and rank[llm_priority] < rank[ConversationPriority.HIGH]:
        return ConversationPriority.HIGH, "Deterministic high-impact customer issue escalation."
    return llm_priority, None


def detect_heuristic_contradictions(chunks: list[dict[str, Any]]) -> str | None:
    """Detect blatant numeric/polarity contradictions across retrieved chunks."""
    if len(chunks) < 2:
        return None

    day_windows_by_doc: dict[str, set[str]] = {}
    refund_denial_docs: set[str] = set()
    refund_grant_docs: set[str] = set()

    for chunk in chunks:
        content = str(chunk.get("content", ""))
        lowered = content.lower()
        doc_key = str(chunk.get("document_id") or chunk.get("chunk_id"))

        if "refund" in lowered or "return" in lowered:
            for match in _DAY_WINDOW_RE.findall(lowered):
                day_windows_by_doc.setdefault(doc_key, set()).add(match)
            if any(
                phrase in lowered
                for phrase in ("no refunds", "non-refundable", "not eligible for a refund")
            ):
                refund_denial_docs.add(doc_key)
            if any(
                phrase in lowered
                for phrase in ("full refund", "eligible for a refund", "100% refund")
            ):
                refund_grant_docs.add(doc_key)

    distinct_windows = {w for windows in day_windows_by_doc.values() for w in windows}
    if len(distinct_windows) >= 2:
        ordered = ", ".join(sorted(distinct_windows))
        return f"Conflicting policy day windows found across retrieved evidence: {ordered} days."

    if refund_denial_docs and refund_grant_docs and refund_denial_docs != refund_grant_docs:
        return "Conflicting refund eligibility rules found across retrieved documents."

    return None


def evaluate_evidence_gate(
    *,
    intent: str,
    requires_knowledge_retrieval: bool,
    chunks: list[dict[str, Any]],
    diagnostics: RetrievalDiagnostics | None,
    llm_eval: EvidenceSufficiencyOutput | None,
    min_score: float,
    injection_signals: list[str],
    attachment_count: int,
    message_text: str,
) -> EvidenceGateVerdict:
    """Combine deterministic grounding checks with LLM evidence sufficiency assessment."""
    if injection_signals:
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=False,
            escalation_reason="security_prompt_injection_detected",
            supporting_indices=[],
            notes=f"Untrusted input contained injection markers: {', '.join(injection_signals)}",
        )

    if not requires_knowledge_retrieval and intent in _NON_FACTUAL_INTENTS:
        return EvidenceGateVerdict(
            is_sufficient=True,
            has_contradictions=False,
            escalation_reason=None,
            supporting_indices=[],
            notes="Non-factual conversational acknowledgement does not require KB evidence.",
        )

    if not chunks or (diagnostics is not None and not diagnostics.has_relevant_evidence):
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=False,
            escalation_reason="insufficient_grounded_evidence",
            supporting_indices=[],
            notes="Knowledge retrieval returned no relevant passages above threshold.",
        )

    top_score = max(float(chunk.get("score", 0.0)) for chunk in chunks)
    if top_score < min_score:
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=False,
            escalation_reason="low_evidence_relevance_score",
            supporting_indices=[],
            notes=f"Top retrieval score {top_score:.3f} is below threshold {min_score:.3f}.",
        )

    heuristic_conflict = detect_heuristic_contradictions(chunks)
    if heuristic_conflict is not None:
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=True,
            escalation_reason="contradictory_knowledge_sources",
            supporting_indices=[],
            notes=heuristic_conflict,
        )

    if (
        attachment_count > 0
        and any(
            kw in message_text.lower()
            for kw in ("attached", "attachment", "receipt", "invoice", "screenshot")
        )
        and llm_eval is not None
        and not llm_eval.is_sufficient
    ):
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=False,
            escalation_reason="unverified_attachment_context_required",
            supporting_indices=[],
            notes="Customer refers to an attachment that requires human verification.",
        )

    if llm_eval is None:
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=False,
            escalation_reason="evidence_evaluation_unavailable",
            supporting_indices=[],
            notes="Evidence sufficiency evaluation did not complete.",
        )

    if llm_eval.has_contradictions:
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=True,
            escalation_reason="contradictory_knowledge_sources",
            supporting_indices=[],
            notes=llm_eval.contradiction_details or llm_eval.evaluation_summary,
        )

    if not llm_eval.is_sufficient:
        return EvidenceGateVerdict(
            is_sufficient=False,
            has_contradictions=False,
            escalation_reason="insufficient_grounded_evidence",
            supporting_indices=[],
            notes=llm_eval.missing_information or llm_eval.evaluation_summary,
        )

    valid_indices = [
        idx for idx in dict.fromkeys(llm_eval.supporting_chunk_indices) if 1 <= idx <= len(chunks)
    ]
    if not valid_indices:
        # At least one retrieved chunk passed threshold and LLM confirmed sufficiency.
        valid_indices = [1]

    return EvidenceGateVerdict(
        is_sufficient=True,
        has_contradictions=False,
        escalation_reason=None,
        supporting_indices=valid_indices,
        notes=llm_eval.evaluation_summary,
    )


def build_source_references(
    chunks: list[dict[str, Any]],
    cited_indices: list[int],
) -> tuple[list[KnowledgeSourceRef], list[int]]:
    """Convert 1-based citation indices into validated KnowledgeSourceRef objects."""
    refs: list[KnowledgeSourceRef] = []
    invalid: list[int] = []
    for idx in dict.fromkeys(cited_indices):
        if idx < 1 or idx > len(chunks):
            invalid.append(idx)
            continue
        chunk = chunks[idx - 1]
        excerpt = str(chunk.get("content", "")).strip()[:1000]
        if not excerpt:
            invalid.append(idx)
            continue
        refs.append(
            KnowledgeSourceRef(
                citation_index=idx,
                document_id=UUID(str(chunk["document_id"])),
                chunk_id=UUID(str(chunk["chunk_id"])),
                document_title=str(chunk["document_title"])[:256],
                source_uri=chunk.get("source_uri"),
                excerpt=excerpt,
                relevance_score=max(0.0, min(1.0, float(chunk.get("score", 0.0)))),
            )
        )
    return refs, invalid


def validate_response_policy(
    *,
    draft: GeneratedSupportDraftOutput,
    retrieved_chunks: list[dict[str, Any]],
    intent: str,
    requires_knowledge_retrieval: bool,
    capabilities: ChannelCapabilities,
    auto_send_enabled: bool,
    min_confidence: float,
) -> PolicyValidationResult:
    """Validate generated draft against grounding, trace-leakage, channel, and approval rules."""
    violations: list[str] = []

    if not draft.can_answer:
        return PolicyValidationResult(
            passed=False,
            violations=["model_declined_to_answer"],
            source_references=[],
            sanitized_subject=None,
            sanitized_body="",
            requires_human_approval=True,
        )

    body = draft.response_body.strip()
    subject = draft.response_subject.strip() if draft.response_subject else None

    if not body:
        violations.append("empty_response_body")

    refs, invalid_indices = build_source_references(retrieved_chunks, draft.cited_chunk_indices)
    if invalid_indices:
        violations.append(f"invalid_citation_indices:{invalid_indices}")

    is_non_factual = not requires_knowledge_retrieval and intent in _NON_FACTUAL_INTENTS
    if not is_non_factual and body and not refs:
        violations.append("missing_grounded_source_references")

    if _INTERNAL_TRACE_LEAK_RE.search(body) or (
        subject and _INTERNAL_TRACE_LEAK_RE.search(subject)
    ):
        violations.append("internal_reasoning_trace_leaked")

    summary_snippet = draft.internal_decision_summary.strip()
    if len(summary_snippet) >= 24 and summary_snippet.lower() in body.lower():
        violations.append("internal_decision_summary_leaked_to_customer")

    if detect_prompt_injection(body) or (subject and detect_prompt_injection(subject)):
        violations.append("prompt_injection_output_detected")

    # Verify any specific dollar figures in response appear in retrieved evidence when factual.
    if not is_non_factual and refs:
        evidence_text = " ".join(ref.excerpt for ref in refs)
        for amount in _DOLLAR_AMOUNT_RE.findall(body):
            if amount not in evidence_text:
                violations.append(f"ungrounded_monetary_claim:{amount}")

    if not capabilities.supports_subject:
        subject = None
    elif subject is not None:
        subject = subject[:300]

    if capabilities.max_message_chars is not None and len(body) > capabilities.max_message_chars:
        body = body[: capabilities.max_message_chars]

    if draft.confidence_score < min_confidence:
        violations.append(f"confidence_below_threshold:{draft.confidence_score:.2f}")

    # Principle 10 & Guardrail 8: Human approval is mandatory by default.
    requires_human_approval = True
    if auto_send_enabled and not violations and not is_non_factual and bool(refs):
        # Even if auto_send_enabled=True, keep approval gate configurable via policy layer;
        # Graph nodes never dispatch outbound directly and default requires_human_approval=True.
        requires_human_approval = True

    return PolicyValidationResult(
        passed=len(violations) == 0,
        violations=violations,
        source_references=refs,
        sanitized_subject=subject,
        sanitized_body=body,
        requires_human_approval=requires_human_approval,
    )


def decide_escalation(
    *,
    evidence_sufficient: bool,
    evidence_escalation_reason: str | None,
    policy_result: PolicyValidationResult | None,
    llm_error_message: str | None,
    llm_escalation_reason: str | None,
    confidence_score: float,
    min_confidence: float,
) -> tuple[AgentDecisionStatus, str | None, bool]:
    """Determine final AgentDecisionStatus, escalation_reason, and requires_human_approval."""
    if llm_error_message:
        return (
            AgentDecisionStatus.ESCALATED,
            f"llm_provider_failure:{llm_error_message[:200]}",
            True,
        )

    if not evidence_sufficient:
        return (
            AgentDecisionStatus.ESCALATED,
            evidence_escalation_reason or "insufficient_grounded_evidence",
            True,
        )

    if policy_result is None:
        return (
            AgentDecisionStatus.ESCALATED,
            "response_policy_validation_missing",
            True,
        )

    if not policy_result.passed:
        if "model_declined_to_answer" in policy_result.violations:
            reason = llm_escalation_reason or "insufficient_grounded_evidence"
        else:
            reason = f"policy_validation_failed:{','.join(policy_result.violations)}"
        return AgentDecisionStatus.ESCALATED, reason[:1000], True

    if confidence_score < min_confidence:
        return (
            AgentDecisionStatus.NEEDS_HUMAN_REVIEW,
            f"low_confidence:{confidence_score:.2f}",
            True,
        )

    return (
        AgentDecisionStatus.DRAFT_READY,
        None,
        policy_result.requires_human_approval,
    )


def serialize_retrieved_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
    """Convert a RetrievedChunk into a JSON/msgpack-safe dictionary for LangGraph state."""
    sanitized_content, injection_flags = sanitize_retrieved_chunk_content(chunk.content)
    return {
        "tenant_id": str(chunk.tenant_id),
        "document_id": str(chunk.document_id),
        "chunk_id": str(chunk.chunk_id),
        "chunk_index": chunk.chunk_index,
        "document_title": chunk.document_title,
        "source_uri": chunk.source_uri,
        "content": sanitized_content,
        "score": float(chunk.score),
        "retrieval_method": str(chunk.retrieval_method),
        "heading": chunk.heading,
        "page_number": chunk.page_number,
        "injection_flags": injection_flags,
    }
