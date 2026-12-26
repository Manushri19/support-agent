# Multi-Tenant, Multi-Channel AI Support Platform — Architecture Specification

**Status:** Proposed Blueprint (Pre-Implementation)  
**Target Release:** Phase 1 (Email Channel) with Multi-Channel Extensibility  
**Architecture Style:** Modular Monolith with Independently Executable Background Workers  

---

## 1. Architectural Overview & Core Principles

This platform is a self-hosted, multi-tenant, multi-channel AI customer support system. Phase 1 supports **Email** end-to-end while establishing strict domain boundaries so future channels (**WhatsApp**, **Instagram DM**, **Amazon Buyer-Seller Messaging**, **Telephony/Voice**) plug in as isolated channel adapters without modifying core conversation, knowledge, or AI agent logic.

### Non-Negotiable Architectural Invariants

1. **Modular Monolith + Separate Workers:** One deployable codebase with strict internal module boundaries. HTTP/webhook ingestion runs separately from background workers (`api` and `worker` entrypoints) using a shared PostgreSQL database and transactional outbox / job queue.
2. **Strict Dependency Inversion:** Domain and application layers depend only on Python `Protocol` / ABC interfaces and Pydantic data contracts—never on email libraries, LLM SDKs, SQLAlchemy ORM models, or storage SDKs.
3. **Universal Tenant Scoping:** Every customer, channel account, conversation, message, draft, approval, knowledge document, chunk, and audit record is scoped by `tenant_id`.
4. **Zero Frontend Trust for Tenant Identity:** `TenantContext` is always derived server-side from verified authentication credentials (API JWT / session / API key) or verified inbound channel endpoint mappings. Client-supplied `tenant_id` values are never trusted.
5. **No Implicit DDL:** All schema changes use SQLAlchemy 2.0 models and versioned Alembic migrations against PostgreSQL. `create_all()` is strictly forbidden at application startup.
6. **Grounded AI & Human-in-the-Loop Default:** LLM agents have zero direct database access; they invoke only explicitly authorized, tenant-scoped tools. Responses must cite retrieved knowledge sources or escalate when evidence is missing/unreliable. Outbound AI replies require human approval by default (`auto_send_enabled = False`).
7. **Resilience & Idempotency:** All external I/O (channel ingress/egress, LLM calls, embedding generation, object storage) enforces explicit timeouts, bounded retries with jitter, rate-limit handling, and idempotency keys.
8. **Secure & Observable by Default:** Secrets live only in environment/secret stores (never committed), per-tenant channel credentials are encrypted at rest, and structured logs redact secrets and unnecessary PII.

---

## 2. Module Boundaries and Dependencies

### 2.1 High-Level Package Layout

```text
src/support_platform/
├── shared/                      # Cross-cutting primitives (types, TenantContext, errors, clock, logging, security)
├── core/                        # Pure domain models, value objects, ports (Protocols), domain events
│   ├── domain/                  # Tenant, Customer, Conversation, Message, Knowledge, Agent, Approval, Delivery
│   └── ports/                   # ChannelAdapter, LLMProvider, KnowledgeRetriever, StoragePort, UnitOfWork, OutboxPort
├── modules/                     # Application use cases & module-scoped orchestration (vertical slices)
│   ├── tenancy/                 # Tenant lifecycle, settings, user auth, RBAC, tenant-scoped credential management
│   ├── customers/               # Customer resolution & cross-channel identity linking
│   ├── conversations/           # Threading, conversation lifecycle, message timeline, SLA/priority state
│   ├── knowledge/               # Document ingestion, chunking, embedding orchestration, hybrid retrieval
│   ├── agent/                   # Grounded RAG agent, authorized business tool registry, escalation & grading
│   ├── approvals/               # Human review queue, edit/approve/reject workflows, auto-send policy evaluator
│   ├── delivery/                # Outbound dispatch state machine, rate-limit & retry coordination
│   └── audit/                   # Immutable audit log for approvals, escalations, policy changes, tool calls
├── adapters/                    # Concrete infrastructure implementations of core ports
│   ├── persistence/             # SQLAlchemy 2 ORM models, repositories, pgvector store, Alembic env & migrations
│   ├── channels/                # Channel-specific protocol implementations (strictly isolated per channel)
│   │   ├── registry.py          # Maps ChannelType -> ChannelAdapter + ChannelCapabilities
│   │   └── email/               # Phase 1: MIME parser/builder, IMAP/SMTP or ESP webhook/API, thread header mapping
│   ├── llm/                     # Provider adapters (OpenAI, Anthropic, Gemini, OpenAI-compatible self-hosted)
│   ├── embeddings/              # Embedding provider adapters
│   ├── storage/                 # Attachment & raw document object storage (S3-compatible / local encrypted FS)
│   ├── queue/                   # Background job runner & PostgreSQL transactional outbox relay
│   └── secrets/                 # Envelope encryption / KMS-backed cipher for tenant channel credentials
├── entrypoints/                 # Runtime composition roots
│   ├── api/                     # FastAPI app: auth routes, agent inbox API, knowledge API, channel webhooks, health
│   └── worker/                  # Background worker process: outbox relay, ingestion, agent triage, outbound delivery
└── config/                      # Startup-validated pydantic-settings configuration & DI container wiring
```

### 2.2 Dependency Rules & Import Constraints

```mermaid
flowchart TB
    Entrypoints["entrypoints (api, worker)"] --> Modules["modules (application use cases)"]
    Entrypoints --> Adapters["adapters (persistence, channels, llm, storage, queue)"]
    Modules --> Core["core (domain entities, contracts, ports)"]
    Adapters --> Core
    Modules --> Shared["shared (TenantContext, errors, logging)"]
    Adapters --> Shared
    Core --> Shared
```

**Strict Boundary Rules (to be enforced in CI via `import-linter`):**

| Source Layer | May Import | MUST NOT Import |
| :--- | :--- | :--- |
| `shared` | Python stdlib, `pydantic`, `structlog` | `core`, `modules`, `adapters`, `entrypoints`, `sqlalchemy`, `fastapi` |
| `core` | `shared`, `pydantic` (contracts/value objects) | `modules`, `adapters`, `entrypoints`, `sqlalchemy`, `fastapi`, email/LLM/storage SDKs |
| `modules/*` | `core`, `shared`, own module internals, explicit public service interfaces of peer modules | `adapters.*`, `entrypoints.*`, concrete ORM models, other modules' internal repositories |
| `adapters/channels/email` | `core`, `shared`, email libraries (`email`, `bleach`/`nh3`, `httpx`, `aiosmtplib`) | `modules.*`, `adapters/channels/<other>`, `entrypoints.*` |
| `adapters/persistence` | `core`, `shared`, `sqlalchemy`, `pgvector` | `modules.*`, `entrypoints.*`, `adapters/channels.*`, `adapters/llm.*` |
| `entrypoints/*` | `config`, `modules`, `adapters`, `core`, `shared`, `fastapi` | Direct business logic bypassing `modules` |

### 2.3 Email Isolation Guarantee

Email-specific concepts **never** cross the `ChannelAdapter` boundary into `core` or `modules`:
- **Forbidden in `core/` and `modules/`:** `Message-ID`, `In-Reply-To`, `References`, `MIME`, `multipart/alternative`, `RFC 5322`, `SMTP`, `IMAP`, `DKIM`, `SPF`, `CC/BCC` semantics as business rules, raw HTML email templates, or email-quoted-reply markers (`On ... wrote:`).
- **Handled exclusively inside `adapters/channels/email/`:**
  - Parsing MIME payloads, stripping HTML safely, removing quoted reply chains and email signatures to produce clean `text_content`.
  - Mapping RFC 5322 headers (`Message-ID`, `In-Reply-To`, `References`) to channel-agnostic `ThreadingMetadata` (`thread_key`, `parent_external_message_id`, `root_external_message_id`).
  - Translating `AgentResponse.response_subject` + `response_body` into outbound MIME / HTML+text email payloads with proper `In-Reply-To`/`References` headers looked up from channel-scoped `channel_attributes` or delivery records.
  - Verifying inbound email provider webhook signatures (or polling IMAP securely) and mapping provider bounces/DSNs into normalized `DeliveryStatusEvent`s.

---

## 3. Core Domain Entities and Their Relationships

All domain entities (except `Tenant` itself) carry `tenant_id: UUID` and enforce tenant-scoped uniqueness and foreign keys.

### 3.1 Entity-Relationship Diagram

```mermaid
erDiagram
    TENANT ||--o{ USER : has
    TENANT ||--o{ TENANT_SETTING : configures
    TENANT ||--o{ CHANNEL_ACCOUNT : owns
    TENANT ||--o{ CUSTOMER : owns
    TENANT ||--o{ CONVERSATION : owns
    TENANT ||--o{ KNOWLEDGE_DOCUMENT : owns
    TENANT ||--o{ AUDIT_EVENT : records

    CUSTOMER ||--o{ CUSTOMER_IDENTITY : has
    CHANNEL_ACCOUNT ||--o{ CONVERSATION : receives_on
    CUSTOMER ||--o{ CONVERSATION : participates_in

    CONVERSATION ||--o{ MESSAGE : contains
    MESSAGE ||--o{ ATTACHMENT : includes
    CONVERSATION ||--o{ AGENT_RUN : triggers
    AGENT_RUN ||--o{ APPROVAL_DECISION : reviewed_by
    APPROVAL_DECISION ||--o{ OUTBOUND_DELIVERY : authorizes
    MESSAGE ||--o| OUTBOUND_DELIVERY : sends_via

    KNOWLEDGE_DOCUMENT ||--o{ KNOWLEDGE_CHUNK : splits_into
```

### 3.2 Entity Definitions

| Entity | Key Attributes | Tenant Scoping & Invariants |
| :--- | :--- | :--- |
| **`Tenant`** | `id`, `slug`, `name`, `status` (`active`, `suspended`), `created_at` | Root isolation boundary. |
| **`TenantSettings`** | `tenant_id` (PK/FK), `auto_send_enabled` (**default `False`**), `auto_send_min_confidence`, `auto_send_allowed_intents`, `escalation_email`, `default_locale`, `retention_days` | 1:1 with `Tenant`. Safe defaults enforced at schema and domain level. |
| **`User`** | `id`, `tenant_id`, `email`, `hashed_password` / `oidc_sub`, `role` (`admin`, `supervisor`, `agent`), `is_active` | Unique `(tenant_id, email)` or global email with explicit tenant memberships. |
| **`ChannelAccount`** | `id`, `tenant_id`, `channel` (`email`, ...), `display_name`, `external_account_ref` (e.g., support address), `encrypted_credentials`, `routing_config`, `status` | Unique `(channel, external_account_ref)` for deterministic inbound webhook/mailbox -> `tenant_id` resolution. |
| **`Customer`** | `id`, `tenant_id`, `display_name`, `primary_email`, `locale`, `metadata`, `created_at` | Scoped to `tenant_id`. One customer can have multiple channel identities. |
| **`CustomerIdentity`** | `id`, `tenant_id`, `customer_id`, `channel`, `external_identity` (normalized address/handle/ID), `display_name`, `is_verified` | Unique `(tenant_id, channel, external_identity)`. Enables future WhatsApp/IG/email unification under one `Customer`. |
| **`Conversation`** | `id`, `tenant_id`, `channel`, `channel_account_id`, `customer_id`, `subject`, `status` (`open`, `pending_ai`, `pending_approval`, `waiting_customer`, `escalated`, `resolved`, `closed`), `priority`, `assigned_user_id`, `external_thread_key`, `last_message_at` | Indexed by `(tenant_id, status, last_message_at)` and `(tenant_id, channel, external_thread_key)`. |
| **`Message`** | `id`, `tenant_id`, `conversation_id`, `channel`, `external_message_id`, `direction` (`inbound`, `outbound`, `internal`), `message_type`, `sender_json`, `recipient_json`, `text_content`, `threading_metadata_json`, `delivery_metadata_json`, `occurred_at`, `received_at` | Unique `(tenant_id, channel, external_message_id)` when `external_message_id` is non-null (inbound deduplication). |
| **`Attachment`** | `id`, `tenant_id`, `message_id`, `filename`, `mime_type`, `size_bytes`, `storage_key`, `checksum_sha256`, `scan_status` | Binary bytes never stored in DB; stored in `StoragePort` under tenant-prefixed key. |
| **`KnowledgeDocument`** | `id`, `tenant_id`, `title`, `source_type` (`upload`, `url`, `manual`), `source_uri`, `content_hash`, `version`, `status` (`pending`, `indexed`, `failed`, `archived`), `metadata` | Deduplicated per `(tenant_id, source_uri, content_hash)`. |
| **`KnowledgeChunk`** | `id`, `tenant_id`, `document_id`, `chunk_index`, `content`, `token_count`, `embedding` (`vector(N)`), `tsv` (`tsvector`), `metadata` | Always filtered by `tenant_id` in both vector and full-text queries. |
| **`AgentRun`** | `id`, `tenant_id`, `conversation_id`, `trigger_message_id`, `status`, `response_json` (`AgentResponse`), `tool_calls_audit`, `model_provider`, `model_name`, `prompt_version`, `token_usage`, `latency_ms` | Immutable record of AI reasoning, citations, and decision outcome. |
| **`ApprovalDecision`** | `id`, `tenant_id`, `agent_run_id`, `conversation_id`, `decision` (`pending`, `approved`, `edited_and_approved`, `rejected`, `auto_approved`), `reviewer_user_id`, `edited_subject`, `edited_body`, `rejection_reason`, `decided_at` | Enforces human-in-the-loop gate before any outbound AI message is dispatched. |
| **`OutboundDelivery`** | `id`, `tenant_id`, `conversation_id`, `message_id`, `channel`, `channel_account_id`, `idempotency_key`, `status` (`queued`, `sending`, `sent`, `delivered`, `failed_retryable`, `dead_lettered`), `attempt_count`, `next_retry_at`, `provider_message_id`, `last_error` | Unique `(tenant_id, idempotency_key)`. Ensures at-most-once logical send with retry safety. |
| **`OutboxEvent`** | `id`, `tenant_id`, `event_type`, `aggregate_id`, `payload_json`, `status` (`pending`, `dispatched`, `failed`), `created_at`, `dispatched_at` | Written in the same DB transaction as domain state changes. |
| **`AuditEvent`** | `id`, `tenant_id`, `actor_type` (`user`, `system`, `agent`), `actor_id`, `action`, `resource_type`, `resource_id`, `details_json`, `occurred_at` | Append-only audit log without raw secrets or unnecessary PII. |

---

## 4. Channel Adapter Interfaces

Every communication channel implements a common `ChannelAdapter` port registered in `ChannelRegistry`. Core services query `ChannelCapabilities` to adapt behavior without channel-specific conditionals (`if channel == "email"` is forbidden in `core/` and `modules/`).

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ChannelType(StrEnum):
    EMAIL = "email"
    # Reserved for future phases (no Phase 1 implementations):
    WHATSAPP = "whatsapp"
    INSTAGRAM = "instagram"
    AMAZON_MESSAGING = "amazon_messaging"
    TELEPHONY = "telephony"


class ChannelCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    channel: ChannelType
    supports_subject: bool
    supports_rich_text: bool
    supports_attachments: bool
    max_attachment_bytes: int | None = None
    max_message_chars: int | None = None
    supports_threading: bool
    supports_delivery_receipts: bool
    has_reply_window: bool = False  # e.g., 24h window for WhatsApp/Instagram


@dataclass(frozen=True)
class RawInboundPayload:
    """Opaque transport payload delivered by webhook or polling worker."""
    channel: ChannelType
    channel_account_id: UUID
    tenant_id: UUID
    headers: dict[str, str]
    body: bytes
    received_at_iso: str


class OutboundDispatchCommand(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    delivery_id: UUID
    idempotency_key: str
    channel: ChannelType
    channel_account_id: UUID
    conversation_id: UUID
    recipient: Participant
    subject: str | None = None
    body_text: str
    attachments: list[AttachmentRef] = Field(default_factory=list)
    threading: ThreadingMetadata | None = None
    channel_context: dict[str, str] = Field(default_factory=dict)


class OutboundDispatchResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted: bool
    external_message_id: str | None = None
    delivery_status: DeliveryStatus
    provider_status_code: str | None = None
    retryable: bool = False
    retry_after_seconds: int | None = None
    error_message: str | None = None


@runtime_checkable
class ChannelAdapter(Protocol):
    """Port implemented once per communication channel inside adapters/channels/<channel>/."""

    @property
    def capabilities(self) -> ChannelCapabilities: ...

    async def verify_inbound_authenticity(
        self,
        headers: dict[str, str],
        raw_body: bytes,
        account_credentials: ChannelAccountCredentials,
    ) -> bool:
        """Verify webhook HMAC/signature or provider token before accepting payload."""
        ...

    async def parse_inbound(
        self,
        payload: RawInboundPayload,
        account_credentials: ChannelAccountCredentials,
        attachment_storage: AttachmentStoragePort,
    ) -> list[NormalizedMessage]:
        """Convert provider-specific inbound payload(s) into channel-independent NormalizedMessage(s)."""
        ...

    async def send_outbound(
        self,
        command: OutboundDispatchCommand,
        account_credentials: ChannelAccountCredentials,
        attachment_storage: AttachmentStoragePort,
    ) -> OutboundDispatchResult:
        """Format and deliver an approved message through the external channel provider."""
        ...

    async def parse_delivery_status(
        self,
        payload: RawInboundPayload,
        account_credentials: ChannelAccountCredentials,
    ) -> list[DeliveryStatusEvent]:
        """Translate provider delivery/bounce/read receipts into normalized status updates."""
        ...
```

### Channel Account Resolution (Inbound)
Inbound webhooks or pollers **never** rely on a client-supplied `tenant_id` query parameter or header. Instead:
1. For webhooks: route includes a non-guessable `channel_account_id` or provider endpoint lookup (e.g., recipient email address / WhatsApp phone number ID / IG page ID) matched in `ChannelAccount` to resolve `(tenant_id, channel_account_id)` server-side.
2. `verify_inbound_authenticity()` runs using that `ChannelAccount`'s decrypted secret *before* any domain persistence or task queueing.

---

## 5. Normalized Message Data Contract

The channel-independent `NormalizedMessage` contract is the single message representation used by `core`, `conversations`, `agent`, `approvals`, and `delivery`.

```python
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class MessageDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"
    INTERNAL_NOTE = "internal_note"


class MessageType(StrEnum):
    TEXT = "text"
    RICH_TEXT = "rich_text"
    MEDIA = "media"
    TEMPLATE = "template"
    VOICE_TRANSCRIPT = "voice_transcript"
    SYSTEM_EVENT = "system_event"


class ParticipantRole(StrEnum):
    CUSTOMER = "customer"
    HUMAN_AGENT = "human_agent"
    AI_ASSISTANT = "ai_assistant"
    SYSTEM = "system"


class DeliveryStatus(StrEnum):
    RECEIVED = "received"
    PENDING_DISPATCH = "pending_dispatch"
    SENT = "sent"
    DELIVERED = "delivered"
    READ = "read"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_PERMANENT = "failed_permanent"


class CustomerIdentity(BaseModel):
    """Channel-independent customer identity descriptor."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_id: UUID | None = None          # Populated once resolved/created by customers module
    channel: ChannelType
    external_identity: str = Field(min_length=1, max_length=512)  # Normalized handle/address/phone/PSID
    display_name: str | None = Field(default=None, max_length=256)
    is_verified: bool = False


class Participant(BaseModel):
    """Normalized sender or recipient."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: ParticipantRole
    identifier: str = Field(min_length=1, max_length=512)  # Normalized address/ID (no raw header formatting)
    display_name: str | None = Field(default=None, max_length=256)
    internal_user_id: UUID | None = None
    customer_id: UUID | None = None


class AttachmentRef(BaseModel):
    """Reference to an attachment stored in AttachmentStoragePort."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    attachment_id: UUID
    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=128)
    size_bytes: int = Field(ge=0)
    storage_key: str = Field(min_length=1, max_length=1024)
    checksum_sha256: str = Field(min_length=64, max_length=64)
    external_media_id: str | None = None


class MessageTimestamps(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    occurred_at: datetime      # Timestamp reported by channel/sender
    received_at: datetime      # Timestamp ingress endpoint/poller received payload
    ingested_at: datetime      # Timestamp persisted in platform database


class ThreadingMetadata(BaseModel):
    """Channel-agnostic conversation threading metadata."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    thread_key: str | None = Field(default=None, max_length=512)
    parent_external_message_id: str | None = Field(default=None, max_length=512)
    root_external_message_id: str | None = Field(default=None, max_length=512)
    topic: str | None = Field(default=None, max_length=512)  # Normalized subject/topic when channel provides one


class DeliveryMetadata(BaseModel):
    """Channel-agnostic delivery tracking metadata."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DeliveryStatus
    idempotency_key: str | None = Field(default=None, max_length=256)
    attempt_count: int = Field(default=0, ge=0)
    provider_status_code: str | None = Field(default=None, max_length=128)
    provider_error: str | None = Field(default=None, max_length=1024)
    delivered_at: datetime | None = None
    channel_attributes: dict[str, JsonValue] = Field(default_factory=dict)  # Opaque adapter-owned diagnostic data


class NormalizedMessage(BaseModel):
    """Canonical, channel-independent message contract."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID | None = None                      # Assigned upon persistence
    tenant_id: UUID
    channel: ChannelType
    channel_account_id: UUID
    external_message_id: str | None = Field(default=None, max_length=512)
    conversation_id: UUID | None = None         # Assigned by conversation threading service
    direction: MessageDirection
    message_type: MessageType
    customer_identity: CustomerIdentity
    sender: Participant
    recipients: list[Participant] = Field(min_length=1)
    text_content: str = ""
    attachments: list[AttachmentRef] = Field(default_factory=list)
    timestamps: MessageTimestamps
    threading: ThreadingMetadata = Field(default_factory=ThreadingMetadata)
    delivery: DeliveryMetadata
```

> **Note on `recipients`:** Having `recipients: list[Participant]` (with `min_length=1`) cleanly supports single-recipient channels (WhatsApp, DM, telephony) as well as multi-recipient email threads without baking `To`/`Cc`/`Bcc` concepts into the core domain. A convenience helper property `primary_recipient` returns `recipients[0]`.

---

## 6. Agent Input and Output Contracts

### 6.1 Grounding, Tool Safety, and Policy Rules
- The Agent module operates strictly on `AgentInput` + registered `AgentTool`s.
- Every tool receives a server-constructed `ToolExecutionContext(tenant_id, conversation_id, agent_run_id)` outside LLM control; the LLM cannot pass or override `tenant_id`.
- If retrieved evidence does not sufficiently support an answer (`grounded=False`, low score, conflicting facts, or sensitive intent), the agent **must** return `decision_status="escalated"` or `"needs_human_review"` with `escalation_reason` populated rather than inventing an answer.
- `requires_human_approval` defaults to `True`. Outbound auto-send is evaluated separately by `ApprovalPolicyService` only when `TenantSettings.auto_send_enabled` is explicitly `True` and all policy guardrails pass.

### 6.2 Contracts

```python
from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AgentPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class AgentDecisionStatus(StrEnum):
    DRAFT_READY = "draft_ready"                 # Grounded draft ready for human approval (or policy eval)
    NEEDS_HUMAN_REVIEW = "needs_human_review"   # Partial draft or low-confidence; requires human edit/decision
    ESCALATED = "escalated"                     # Missing evidence, policy trigger, or high risk; escalate to human
    NO_ACTION_NEEDED = "no_action_needed"       # E.g., auto-ack / thank-you where no reply is warranted


class KnowledgeSourceRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_index: int = Field(ge=1)
    document_id: UUID
    chunk_id: UUID
    document_title: str = Field(min_length=1, max_length=256)
    source_uri: str | None = None
    excerpt: str = Field(min_length=1, max_length=1000)
    relevance_score: float = Field(ge=0.0, le=1.0)


class AgentInput(BaseModel):
    """Channel-independent input assembled by the application layer for an AgentRun."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    conversation_id: UUID
    trigger_message_id: UUID
    channel: ChannelType
    channel_capabilities: ChannelCapabilities
    customer_id: UUID
    customer_display_name: str | None = None
    conversation_topic: str | None = None
    recent_messages: list[NormalizedMessage] = Field(min_length=1)
    tenant_tone_instructions: str | None = None
    language_hint: str | None = None


class AgentResponse(BaseModel):
    """Structured output contract produced by the AI support agent."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    response_subject: str | None = Field(default=None, max_length=300)
    response_body: str = Field(default="")
    referenced_knowledge_sources: list[KnowledgeSourceRef] = Field(default_factory=list)
    intent: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=128)
    priority: AgentPriority
    decision_status: AgentDecisionStatus
    escalation_reason: str | None = Field(default=None, max_length=1000)
    requires_human_approval: bool = True
    confidence_score: float = Field(ge=0.0, le=1.0)
```

### 6.3 Validation Invariants on `AgentResponse`
1. If `decision_status == AgentDecisionStatus.ESCALATED`, `escalation_reason` **must** be non-empty and `requires_human_approval` **must** be `True`.
2. If `decision_status == AgentDecisionStatus.DRAFT_READY` and `response_body` is non-empty, `referenced_knowledge_sources` **must** be non-empty unless `intent` is explicitly classified as a non-factual conversational acknowledgement (e.g. `greeting` / `closing_ack` configured in policy). If factual evidence is missing, a post-generation verifier downgrades `decision_status` to `ESCALATED` with `escalation_reason="insufficient_grounded_evidence"`.
3. `response_subject` is populated when `channel_capabilities.supports_subject` is `True` (or as a short topic summary for agent UI), and safely ignored by adapters where `supports_subject=False`.

---

## 7. Knowledge Ingestion and Retrieval Interfaces

Knowledge ingestion and retrieval are strictly tenant-scoped and decoupled from specific chunkers, embedding models, or vector stores.

### 7.1 Ingestion Pipeline
1. **Upload / Register (`KnowledgeDocument`)**: API validates file type/size, stores raw artifact in `StoragePort` under `tenants/{tenant_id}/knowledge/{document_id}/`, computes `content_hash` (SHA-256), and writes an `OutboxEvent("knowledge.ingest_requested")`.
2. **Async Worker Processing**:
   - **Extract & Normalize**: Parse PDF/Markdown/HTML/TXT into structured text sections (preserving headings/page numbers in chunk metadata).
   - **Chunk**: Deterministic, overlapping semantic/recursive chunking (`chunk_size`, `overlap`).
   - **Embed**: Batch calls to `EmbeddingProvider` with timeouts, rate-limit backoff, and retries.
   - **Atomic Index Swap**: Inside a single DB transaction, write new `KnowledgeChunk` rows tagged with `tenant_id` and `document_id`, archive previous chunks if re-indexing, and set `KnowledgeDocument.status = "indexed"`.

### 7.2 Interfaces

```python
from typing import Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentIngestCommand(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    document_id: UUID
    storage_key: str
    mime_type: str
    title: str
    source_uri: str | None = None
    content_hash: str


class RetrievalQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID | None = None               # Validated against server-derived TenantContext
    query_text: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    vector_candidate_limit: int | None = Field(default=None, ge=1, le=200)
    fts_candidate_limit: int | None = Field(default=None, ge=1, le=200)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    min_vector_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    document_types: list[str] = Field(default_factory=list)
    access_scopes: list[KnowledgeAccessScope] = Field(
        default_factory=lambda: [KnowledgeAccessScope.PUBLIC],
        min_length=1,
    )
    use_reranker: bool = True
    metadata_filters: dict[str, str] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: UUID
    document_id: UUID
    chunk_id: UUID
    chunk_index: int
    document_title: str
    source_uri: str | None = None
    source_document: RetrievedDocumentRef
    content: str
    token_count: int
    page_number: int | None = None
    page_numbers: list[int] = Field(default_factory=list)
    heading: str | None = None
    headings: list[str] = Field(default_factory=list)
    section: str | None = None
    retrieval_method: RetrievalMethod
    score: float = Field(ge=0.0, le=1.0)
    rrf_score: float = Field(ge=0.0)
    vector_score: float | None = None
    fts_score: float | None = None
    rerank_score: float | None = None
    vector_rank: int | None = None
    fts_rank: int | None = None
    reranked: bool = False
    source_metadata: dict[str, JsonValue] = Field(default_factory=dict)


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    async def rerank(
        self,
        *,
        query_text: str,
        candidates: list[RerankCandidate],
        top_n: int,
    ) -> list[RerankResult]: ...


@runtime_checkable
class KnowledgeIngestor(Protocol):
    async def ingest(self, command: DocumentIngestCommand) -> int:
        """Extract, chunk, embed, and persist chunks; returns indexed chunk count."""
        ...


@runtime_checkable
class KnowledgeRetriever(Protocol):
    async def retrieve(
        self,
        ctx: TenantContext,
        query: RetrievalQuery | str,
    ) -> RetrievalResult:
        """Hybrid vector + lexical search strictly scoped to ctx.tenant_id."""
        ...
```

### 7.3 Hybrid Retrieval Strategy (PostgreSQL + `pgvector`)
- Combines dense vector cosine similarity (`pgvector` HNSW index) with PostgreSQL full-text search (`content_tsv` generated `tsvector` + `GIN` index), fused via Reciprocal Rank Fusion (RRF), with optional post-fusion `Reranker` support and stage-by-stage timing/diagnostic metadata.
- Every SQL query includes `WHERE tenant_id = :tenant_id AND status = 'indexed' AND deleted_at IS NULL AND access_scope IN (...)` (paired with composite indexes / RLS) so cross-tenant vector leakage and deleted/failed/non-indexed document leakage are impossible.

---

## 8. Authentication and Tenant Isolation Strategy

### 8.1 Authentication & Identity Context
- **Human Users (Dashboard / Review Inbox / Admin API):**
  - Password hashing via `argon2id` (`argon2-cffi` / `pwdlib`), short-lived JWT access tokens + rotating opaque refresh tokens (stored hashed in DB), or OIDC SSO integration.
  - `AuthenticatedPrincipal(user_id, tenant_id, role)` is extracted exclusively from the verified JWT/session on the server.
  - Endpoints **never** accept `tenant_id` in query strings, path params, or JSON bodies to determine scope. If an endpoint exposes `/tenants/current`, it resolves strictly from `AuthenticatedPrincipal.tenant_id`.
- **Inbound Channel Ingress (Webhooks / Pollers):**
  - Each `ChannelAccount` has a unique inbound routing identifier (e.g., webhook `channel_account_id` path token or destination address/phone ID) and a per-account encrypted signing secret.
  - Server resolves `tenant_id` from `ChannelAccount`, verifies the provider signature, and constructs `TenantContext(tenant_id=account.tenant_id, source="channel_ingress")`.

### 8.2 Defense-in-Depth Tenant Isolation

| Layer | Enforcement Mechanism |
| :--- | :--- |
| **1. API / Ingress Boundary** | FastAPI dependencies construct `TenantContext` solely from verified auth or verified `ChannelAccount`. No client `tenant_id` input accepted. |
| **2. Application / Service Layer** | Every service method and `AgentTool` accepts `TenantContext` explicitly via dependency injection. |
| **3. Repository Layer** | Every repository query requires `tenant_id: UUID` and filters all `SELECT`/`UPDATE`/`DELETE` statements by `tenant_id`. |
| **4. PostgreSQL RLS (Defense-in-Depth)** | Application DB role sets `SET LOCAL app.current_tenant_id = '<uuid>'` per transaction; PostgreSQL Row-Level Security policies enforce `tenant_id = current_setting('app.current_tenant_id')::uuid` on tenant-owned tables (with explicit bypass only for authenticated system/ingress bootstrap queries). |
| **5. Storage Layer** | Object keys are prefixed `tenants/{tenant_id}/...`; attachment download endpoints verify both `Attachment.tenant_id == principal.tenant_id` and key prefix. |

### 8.3 Secret Management & Credential Encryption
- Application-level secrets (DB URL, Redis URL, LLM API keys, JWT signing key, master KEK) are loaded at startup via `pydantic-settings` and validated before accepting traffic; `.env.example` documents every variable.
- Per-tenant channel credentials (e.g. SMTP/IMAP credentials, ESP API keys, future WhatsApp/Meta tokens) are encrypted at rest using authenticated symmetric encryption (AES-256-GCM / Fernet via `SecretCipherPort`) with key ID metadata for rotation.

---

## 9. Background Task Processing and Outbound Delivery

### 9.1 Process Topology

```mermaid
flowchart LR
    Webhook["API / Webhook Process"] -->|TX: save Message + OutboxEvent| PG[(PostgreSQL)]
    Poller["Channel Poller / Outbox Relay"] -->|Poll pending OutboxEvents| PG
    Poller -->|Enqueue job ID| Queue[(Redis / Broker)]
    Worker["Background Worker Process(es)"] -->|Fetch state & lock| PG
    Worker -->|Retrieve chunks| PG
    Worker -->|Invoke LLM| LLM["LLM Provider"]
    Worker -->|Dispatch approved msg| Channel["Channel Adapter (Email/...)"]
    Worker -->|Update status & Outbox| PG
```

### 9.2 Transactional Outbox Pattern
To prevent lost jobs or phantom jobs when DB commits succeed/fail:
1. Any state change requiring async work (e.g. `InboundMessage` persisted, `KnowledgeDocument` uploaded, `ApprovalDecision` approved) writes an `OutboxEvent` row in the **exact same PostgreSQL transaction**.
2. A lightweight outbox relay (using `SELECT ... FOR UPDATE SKIP LOCKED`) publishes pending `OutboxEvent`s to the worker queue (e.g., Taskiq/Dramatiq over Redis) with job IDs for deduplication.
3. Background workers are **idempotent**: before running an `AgentRun` or `OutboundDelivery`, the worker checks current DB state (`INSERT ... ON CONFLICT DO NOTHING` or row status transition `queued -> sending`).

### 9.3 Asynchronous Workflows
1. **Inbound Processing Pipeline (`inbound.process`)**:
   - Webhook/poller validates signature -> parses `NormalizedMessage` -> persists `Customer`/`CustomerIdentity`, `Conversation`, `Message` (idempotent on `(tenant_id, channel, external_message_id)`) + `OutboxEvent("agent.triage_requested")` -> returns `202 Accepted` fast.
2. **AI Triage & Draft Pipeline (`agent.triage`)**:
   - Worker loads conversation window -> invokes `AgentService` (hybrid RAG retrieval + authorized tools + structured `AgentResponse` generation + grounding check) -> persists `AgentRun` + creates `ApprovalDecision(decision="pending")` (or evaluates `ApprovalPolicyService` if `auto_send_enabled=True`).
   - If auto-approved by policy, writes `OutboundDelivery(status="queued")` + `OutboxEvent("delivery.dispatch_requested")` in the same transaction.
3. **Human Review Flow (`POST /api/v1/approvals/{id}/approve`)**:
   - Authenticated `agent`/`supervisor`/`admin` approves or edits+approves -> updates `ApprovalDecision`, creates outbound `Message` + `OutboundDelivery(status="queued")` + `OutboxEvent("delivery.dispatch_requested")` atomically.
4. **Outbound Delivery Worker (`delivery.dispatch`)**:
   - Acquires delivery row (`status IN ('queued', 'failed_retryable')`), checks per-tenant/channel rate limiter, calls `ChannelAdapter.send_outbound(command)` with `idempotency_key`.
   - On success: sets `status = 'sent'`, stores `external_message_id`.
   - On retryable failure (network timeout, HTTP 429/5xx): increments `attempt_count`, computes exponential backoff with jitter (respecting `Retry-After`), sets `next_retry_at`, re-schedules.
   - On permanent failure (4xx invalid recipient, exhausted max attempts): sets `status = 'dead_lettered'`, records `AuditEvent`, alerts supervisor/UI.

---

## 10. Error Handling and Observability Conventions

### 10.1 Typed Error Hierarchy

| Base Exception (`shared.errors`) | Retryable? | HTTP Mapping | Typical Cause |
| :--- | :--- | :--- | :--- |
| `DomainValidationError` | No | `422` | Invalid state transition, contract invariant violation |
| `AuthenticationError` | No | `401` | Invalid/expired JWT, bad webhook signature |
| `AuthorizationError` / `TenantAccessDeniedError` | No | `403` | Cross-tenant access attempt, insufficient role |
| `ResourceNotFoundError` | No | `404` | Missing resource within tenant scope |
| `IdempotencyConflictError` | No | `409` | Duplicate operation already completed/in-flight |
| `RateLimitExceededError` | Yes (with delay) | `429` | Upstream provider or tenant quota exceeded |
| `ExternalTransientError` | Yes | `502`/`503` | Provider timeout, 5xx, temporary SMTP/LLM outage |
| `ExternalPermanentError` | No | `502` | Hard bounce, invalid channel credentials, malformed recipient |

### 10.2 External Resilience Defaults
- **Timeouts:** Every HTTP/SMTP/IMAP/LLM/embedding client must configure explicit `connect` and `read` timeouts (e.g., `5s` connect, `30s` LLM read, `15s` channel API).
- **Retries:** Bounded retries (e.g. max 5 attempts for delivery, 3 for LLM/embedding) with exponential backoff + full jitter. Never retry non-idempotent operations without an `idempotency_key`.
- **Circuit Breaking / Isolation:** Provider failures for one `ChannelAccount` or `tenant_id` must not starve other tenants' worker queues (per-tenant/per-channel rate-limit buckets + `SKIP LOCKED` fair scheduling).

### 10.3 Structured Logging, PII Redaction & Telemetry
- **Structured JSON Logging (`structlog`)**: Every log line emits `timestamp`, `level`, `event`, `service` (`api`/`worker`), `correlation_id`, `trace_id`, `tenant_id`, and `conversation_id`/`job_id` when in scope.
- **Mandatory Redaction Processor**: A centralized log processor strips/masks keys matching `password`, `token`, `secret`, `api_key`, `authorization`, `cookie`, `credential`, and suppresses raw email bodies, attachments, and full customer contact details at `INFO`/`WARNING`/`ERROR` levels (logging only opaque IDs and lengths/hashes).
- **Metrics & Health**:
  - `/health/live` (process alive) and `/health/ready` (PostgreSQL + Redis connectivity check).
  - Prometheus/OpenTelemetry metrics: `inbound_messages_total{channel,status}`, `agent_runs_total{decision_status}`, `agent_latency_seconds`, `outbound_delivery_total{channel,status}`, `outbox_backlog_count`, `knowledge_chunks_indexed_total`.

---

## 11. Extensibility Review: Future Communication Channels

The Phase 1 blueprint was stress-tested against four future channel families to verify zero core/agent leakage:

| Future Channel | Channel-Specific Concerns (Inside `adapters/channels/<name>/`) | How Core Contracts Accommodate It |
| :--- | :--- | :--- |
| **WhatsApp** (Cloud API / Twilio) | Meta webhook `X-Hub-Signature-256`, template messages (HSM), 24-hour customer-care session window, media ID download, read/delivered webhooks | `ChannelCapabilities.has_reply_window=True`, `supports_subject=False`; templates map to `MessageType.TEMPLATE`; media downloaded to `AttachmentStoragePort` as `AttachmentRef`; `context.id` maps to `ThreadingMetadata.parent_external_message_id`; status webhooks feed `parse_delivery_status()`. |
| **Instagram DM** (Meta Graph API) | Page/IG-scoped user IDs (IGSID), story reply / mention attachments, strict messaging window, webhook echo suppression | `CustomerIdentity.external_identity` stores IGSID; story/post references map to `AttachmentRef` or `text_content` summary; webhook echo messages filtered inside adapter; zero changes to `Conversation` or `AgentResponse`. |
| **Amazon Messaging** (SP-API Buyer-Seller) | LWA OAuth token refresh, order-scoped threading, strict allowed attachment MIME/size, SP-API burst/rate limits | `ChannelAccount` stores encrypted LWA credentials; `Conversation.external_thread_key` holds normalized Amazon thread/order thread key; `ChannelCapabilities.max_attachment_bytes` enforces limits before dispatch; `OutboundDispatchResult.retry_after_seconds` handles SP-API `x-amzn-RateLimit-Limit` throttling. |
| **Telephony / Voice** (Twilio / Connect / SIP) | Audio stream / STT transcription, TTS/SSML formatting, call lifecycle (`ringing`, `in-progress`, `completed`), low-latency turn constraints | STT transcripts arrive as `NormalizedMessage(message_type=MessageType.VOICE_TRANSCRIPT)`; `ChannelCapabilities.supports_attachments=False`, `supports_subject=False`; `AgentResponse.response_body` is converted to TTS/SSML by telephony adapter; call-end events close/summarize conversation cleanly. |

**Architectural Check Result:** No email-specific fields exist in `NormalizedMessage`, `AgentInput`, `AgentResponse`, `Conversation`, or `Customer`. Adding a new channel requires implementing one `ChannelAdapter` package and registering it in `ChannelRegistry`, plus an enum value in `ChannelType`.

---

## 12. Proposed Implementation Order & Architectural Risks

### 12.1 Proposed Implementation Order (Phased)

1. **Phase 0 — Project Foundation & Tooling**
   - Initialize `pyproject.toml` + `uv.lock` with pinned stable versions (`fastapi`, `pydantic>=2`, `pydantic-settings`, `sqlalchemy>=2`, `alembic`, `psycopg[binary]`, `pgvector`, `structlog`, `pytest`, `ruff`, `mypy`, `import-linter`).
   - Create `.env.example`, startup configuration validation, structured logging + PII/secret redaction, typed error hierarchy, and health endpoints.
2. **Phase 1A — Core Domain Contracts & Persistence Schema**
   - Implement `core/domain/` and `core/ports/` contracts (`NormalizedMessage`, `AgentResponse`, `ChannelAdapter`, `KnowledgeRetriever`, etc.).
   - Implement SQLAlchemy 2 async models, `UnitOfWork`, repositories, initial Alembic migration (including `pgvector` extension, indexes, and optional RLS setup), and PostgreSQL integration tests.
3. **Phase 1B — Tenancy, Authentication & Security**
   - Implement `tenancy` module: `Tenant`, `TenantSettings`, `User`, JWT/password auth, RBAC, `TenantContext` extraction, `SecretCipherPort` for `ChannelAccount` credentials, and cross-tenant isolation test suite.
4. **Phase 1C — Knowledge Ingestion & Hybrid Retrieval**
   - Implement `AttachmentStoragePort` (local FS + S3-compatible), `EmbeddingProvider`, document extraction/chunking pipeline, `OutboxEvent` worker job, and hybrid `pgvector` + `tsvector` RRF `KnowledgeRetriever` with tenant-scoping tests.
5. **Phase 1D — Email Channel Adapter & Inbound Pipeline**
   - Implement `adapters/channels/email/` (MIME parsing, HTML sanitization, reply/signature stripping, RFC 5322 threading mapper, inbound webhook/IMAP ingestion + SMTP/ESP outbound sender) strictly isolated behind `ChannelAdapter`.
   - Implement `customers` resolution + `conversations` threading/timeline + idempotent `inbound.process` worker.
6. **Phase 1E — Grounded AI Agent & Human Approval Workflow**
   - Implement `adapters/llm/` provider adapter, `AgentTool` registry (strictly tenant-scoped, read-only knowledge/customer tools), `AgentService` with citation & grounding verification + escalation fallback.
   - Implement `approvals` module (human-approval default queue, edit/approve/reject APIs, disabled-by-default `auto_send_enabled` policy evaluator) and `audit` logging.
7. **Phase 1F — Outbound Delivery Worker & End-to-End Verification**
   - Implement `delivery.dispatch` worker with rate limiting, exponential backoff + jitter, idempotency keys, bounce/delivery status webhook handling, dead-letter handling, and full end-to-end integration tests.

### 12.2 Architectural Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **1. Email threading fragility across providers** (missing/malformed `In-Reply-To`/`References`, subject prefix variations `Re:`/`Aw:`/`Fwd:`) | Duplicate conversations or broken threads | Encapsulate multi-signal thread matching inside `adapters/channels/email/` (header match -> normalized subject + participant fallback within time window) so core only consumes `ThreadingMetadata.thread_key`. |
| **2. Cross-tenant data leakage** (buggy query missing `WHERE tenant_id = ...`, shared cache, or vector search leak) | Critical security breach | Mandatory `TenantContext` parameter on all services/repos + PostgreSQL Row-Level Security (RLS) defense-in-depth + automated multi-tenant isolation test suite in CI. |
| **3. AI hallucination or ungrounded claims** | Incorrect support promises, compliance/legal exposure | Strict `AgentResponse` schema requiring `referenced_knowledge_sources`, programmatic post-generation grounding check, automatic escalation on missing/low-score evidence, and `requires_human_approval=True` default. |
| **4. Dual-write inconsistency** (DB commit succeeds, Redis enqueue fails or vice versa) | Lost inbound emails or stuck outbound deliveries | PostgreSQL **Transactional Outbox** written in the same ACID transaction as domain updates + `SKIP LOCKED` relay + idempotent worker execution. |
| **5. Dependency leakage into core domain** (email or SQLAlchemy types imported into `core/` or `modules/agent/`) | Painful refactor when adding WhatsApp/IG/Telephony | Enforce import boundaries automatically in CI with `import-linter` contracts from Phase 0 onward. |
| **6. Python 3.14 ecosystem wheel compatibility** (local runtime detected as Python 3.14.0; some native ML/DB/crypto wheels may lag on newest minor versions) | Build/install failures in dev or Docker | Verify wheel support for `psycopg`, `pydantic-core`, `cryptography`, `argon2-cffi`, and target a pinned stable Python base image (e.g., Python 3.12 or 3.13 in containers, or 3.14 once all pinned dependencies verify cleanly). |
