# ADR-0006: Grounded Agent Tooling, Escalation Gate, and Human-Approval Default

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
Autonomous support agents that query databases directly or send unverified responses can leak cross-tenant data, hallucinate refund/SLA policies, or send inappropriate replies to customers.

## Decision
1. **No Direct DB Access for LLMs:** The agent never receives SQL/ORM capabilities or dynamic query builders. It interacts solely with an explicit `AgentToolRegistry` where each tool validates arguments with Pydantic and injects `tenant_id` from a server-controlled `ToolExecutionContext`.
2. **Mandatory Evidence Grounding:** `AgentResponse` requires `referenced_knowledge_sources` (`document_id`, `chunk_id`, `excerpt`, `relevance_score`). If retrieval returns insufficient or conflicting evidence, a deterministic grounding gate forces `decision_status = "escalated"` with an explicit `escalation_reason`.
3. **Human Approval Default:** `TenantSettings.auto_send_enabled` defaults to `False`, and `AgentResponse.requires_human_approval` defaults to `True`. Outbound dispatch requires an `ApprovalDecision` (`approved` or `edited_and_approved`) from an authenticated human user unless the tenant explicitly enables and configures an `auto_send` policy (subject to confidence, grounding, and intent allowlist checks).

## Consequences
- **Positive:** Strong protection against hallucinations, unauthorized data access, and unreviewed customer communications.
- **Positive:** Complete auditability: every AI draft stores its prompt version, tool calls, retrieved chunks, and human reviewer decision.
- **Negative / Trade-off:** Requires human agents in the loop by default until a tenant builds confidence in specific low-risk intents.
