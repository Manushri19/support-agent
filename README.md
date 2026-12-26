# Multi-Tenant, Multi-Channel AI Customer Support Platform

Self-hosted multi-tenant, multi-channel AI support platform with RAG, LangGraph, and human approval.

Phase 1 implements **Email (IMAP/SMTP)** end-to-end while isolating channel specifics behind a strict `ChannelAdapter` boundary so future channels (**WhatsApp**, **Instagram DM**, **Amazon Buyer-Seller Messaging**, **Telephony**) can plug in without changing core domain, RAG, agent, approval, or delivery logic.

---

## Key Capabilities

- **Strict Multi-Tenant Isolation:** Every customer, channel account, conversation, message, document, chunk, agent run, draft, delivery, outbox event, and audit entry is scoped by `tenant_id`. Tenant context is derived server-side from verified HTTP session cookies (`sp_session` + CSRF token) or inbound channel account mappings—never from client-supplied IDs.
- **Modular Monolith + Independent Workers:** Single codebase with enforced layer boundaries (`import-linter`), running an HTTP API (`uvicorn`), a polling/outbox worker (`support_platform.entrypoints.worker`), and Celery workers (`support_platform.entrypoints.celery_app`).
- **Hybrid Knowledge RAG Pipeline:** Document upload to MinIO/local storage, parsing via **Docling** (PDF, DOCX, HTML, Markdown, TXT), structure-aware chunking, **LiteLLM** embeddings (`pgvector` HNSW cosine similarity + PostgreSQL `tsvector` GIN full-text search combined via Reciprocal Rank Fusion and optional reranking).
- **10-Node LangGraph Support Agent:** Consumes channel-independent `NormalizedMessage` contracts, uses PostgreSQL-backed `AsyncPostgresSaver` checkpointing, blocks prompt-injection attempts, cites retrieved passages, and escalates automatically when evidence is missing, contradictory, or low-confidence.
- **Human-in-the-Loop Approval & Safe Delivery:** Auto-send is disabled by default (`auto_send_enabled = False`) and AI agents cannot bypass `ApprovalService`. Staff can edit subject/body (preserving the original AI draft), approve, reject, and trigger outbound sends.
- **At-Least-Once Reliability & Idempotency:** Transactional outbox (`outbox_events` with `FOR UPDATE SKIP LOCKED` + lease recovery), atomic conditional delivery claiming (`claim_for_sending` with stale-lease recovery), Celery `task_acks_late=True` with exponential backoff, and database-level partial unique indexes preventing duplicate runs, drafts, or sends.

---

## Architecture

### System & Layer Boundaries

`import-linter` enforces four strict dependency contracts across layers (`core`, `shared`, `modules`, `integrations`):

```mermaid
flowchart TB
    subgraph Entrypoints["Entrypoints (Composition Roots)"]
        API["FastAPI API Server (uvicorn)"]
        Worker["Polling & Outbox Worker (worker.py)"]
        Celery["Celery Workers (celery_app.py)"]
        CLI["Operator CLI (cli.py)"]
    end

    subgraph Modules["Application Modules (Use Cases & Orchestration)"]
        Auth["auth & tenancy"]
        Conv["conversations"]
        Know["knowledge (ingestion & retrieval)"]
        Agent["agent (10-node LangGraph)"]
        Appr["approvals"]
        Deliv["delivery"]
    end

    subgraph Core["Core Domain (Pure Python & Protocols)"]
        Entities["Domain Entities & NormalizedMessage / AgentResponse"]
        Ports["Ports: UnitOfWork, ChannelAdapter, LLMProvider, KnowledgeRetriever"]
    end

    subgraph Adapters["Infrastructure & Integrations"]
        PG["PostgreSQL 16 + pgvector + Alembic + LangGraph Checkpointer"]
        Email["EmailChannelAdapter (IMAP / SMTP / MIME)"]
        LLM["LiteLLMProvider & Embeddings (llama.cpp / TEI / OpenAI-compatible)"]
        Obj["MinIO / Local Storage & Fernet SecretCipher"]
        Broker["Redis Celery Broker"]
    end

    API --> Modules
    Worker --> Modules
    Celery --> Modules
    CLI --> Modules

    Modules --> Core
    Adapters --> Core

    API --> Adapters
    Worker --> Adapters
    Celery --> Adapters
```

### End-to-End Message, Agent, Approval & Delivery Flow

```mermaid
sequenceDiagram
    autonumber
    participant Cust as Customer Email
    participant IMAP as EmailChannelAdapter (IMAP)
    participant DB as PostgreSQL + Outbox
    participant LG as LangGraph Agent (10 Nodes)
    participant Staff as Human Support Agent (API)
    participant SMTP as EmailChannelAdapter (SMTP)

    Cust->>IMAP: Inbound email (RFC 5322)
    IMAP->>DB: Parse MIME into NormalizedMessage, Conversation, and Message
    DB-->>DB: Atomic OutboxEvent ("agent.triage_requested")
    DB->>LG: Worker claims outbox event & resumes thread checkpointer
    LG->>DB: Search tenant-scoped hybrid RAG (pgvector + FTS + RRF)
    alt Grounded evidence sufficient
        LG->>DB: Persist AgentRun + ResponseDraft ("pending_approval")
    else Missing / contradictory / injection / LLM failure
        LG->>DB: Persist AgentRun ("escalated") & Conversation ("escalated")
    end
    Staff->>DB: PATCH /api/v1/drafts/{id} (edits saved, AI draft preserved)
    Staff->>DB: POST /api/v1/drafts/{id}/approve (reviewer identity audited)
    Staff->>DB: POST /api/v1/drafts/{id}/send creates OutboundDelivery + OutboxEvent ("queued")
    DB->>SMTP: Worker atomically claims delivery ("sending") & sends threaded MIME reply
    SMTP->>Cust: Reply with In-Reply-To & References headers
    DB-->>DB: Mark delivery & draft "sent", create outbound Message, record AuditEvent
    Staff->>DB: GET /api/v1/conversations/{id} (sees latest_delivery_status & message status)
```

### 10-Node LangGraph Support Agent Pipeline

```mermaid
flowchart LR
    N1["1. Normalize Input & Injection Scan"] --> N2["2. Classify Intent"]
    N2 --> N3["3. Determine Priority"]
    N3 --> N4["4. Load Conversation Context"]
    N4 --> N5["5. Retrieve Hybrid Knowledge"]
    N5 --> N6["6. Evaluate Evidence Sufficiency"]
    N6 -->|Sufficient| N7["7. Generate Structured Draft"]
    N6 -->|Insufficient / Contradictory| N9["9. Escalation Decision"]
    N7 --> N8["8. Validate Response Policy"]
    N8 --> N9
    N9 --> N10["10. Persist AgentRun & Draft"]
```

### Draft & Outbound Delivery Lifecycle

```mermaid
stateDiagram-v2
    [*] --> generated: AI creates draft
    generated --> pending_approval: Automatic approval gate
    pending_approval --> approved: Human approves (optional edits)
    pending_approval --> rejected: Human rejects with reason
    approved --> queued: Human calls POST /send (OutboxEvent created)
    queued --> sending: Worker atomic claim_for_sending
    sending --> sent: Provider accepted (MessageRecord created)
    sending --> failed: Provider error / timeout
    failed --> sending: Worker retry after next_retry_at (or stale lease recovery)
```

### Core Data Model

```mermaid
erDiagram
    TENANT ||--o{ TENANT_SETTING : configures
    TENANT ||--o{ MEMBERSHIP : grants
    TENANT ||--o{ CHANNEL_ACCOUNT : owns
    TENANT ||--o{ CUSTOMER : owns
    TENANT ||--o{ CONVERSATION : owns
    TENANT ||--o{ KNOWLEDGE_DOCUMENT : owns
    TENANT ||--o{ OUTBOX_EVENT : enqueues
    TENANT ||--o{ AUDIT_EVENT : logs

    CUSTOMER ||--o{ CUSTOMER_IDENTITY : links
    CHANNEL_ACCOUNT ||--o{ CONVERSATION : routes_to
    CONVERSATION ||--o{ MESSAGE : contains
    CONVERSATION ||--o{ AGENT_RUN : executes
    AGENT_RUN ||--o| RESPONSE_DRAFT : produces
    RESPONSE_DRAFT ||--o| OUTBOUND_DELIVERY : dispatches
    OUTBOUND_DELIVERY ||--o| MESSAGE : records
    KNOWLEDGE_DOCUMENT ||--o{ DOCUMENT_CHUNK : chunks
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **API & Validation** | FastAPI `0.133`, Pydantic `2.12`, `pydantic-settings` `2.13`, Uvicorn `0.41` |
| **Database & Migrations** | PostgreSQL 16 + `pgvector` (`0.4`), SQLAlchemy `2.0` (async `psycopg` `3.3`), Alembic `1.18` |
| **AI & RAG** | LangGraph `1.3`, `langgraph-checkpoint-postgres` `3.3`, LiteLLM `1.95`, Docling `2.95`, HuggingFace TEI embeddings |
| **Background Execution** | Async polling worker, PostgreSQL transactional outbox, Celery `5.7` (`task_acks_late=True`) + Redis `8.2` |
| **Security & Storage** | Argon2id (`argon2-cffi`), Fernet (`cryptography`), HttpOnly session + CSRF cookies, MinIO / local FS |
| **Observability & Quality** | `structlog` (secret-redacting JSON logs), `pytest`, `ruff`, `mypy --strict`, `import-linter` |

---

## Repository Layout

```text
├── src/support_platform/
│   ├── config/              # Startup-validated Settings (pydantic-settings)
│   ├── shared/              # TenantContext, ActorType, errors, Argon2id/Fernet, structlog
│   ├── core/
│   │   ├── domain/          # StrEnums, entities, NormalizedMessage, AgentResponse, ChannelAdapter contracts
│   │   └── ports/           # Repository, UnitOfWork, Channel, Knowledge, LLM, and AgentTool protocols
│   ├── modules/             # Business use cases (tenancy, auth, channels, conversations, knowledge, agent, approvals, delivery)
│   ├── integrations/        # Email IMAP/SMTP/MIME adapter, Docling parser/chunker, LiteLLM & embeddings/reranker
│   ├── adapters/            # SQLAlchemy models/repos, Alembic migrations (0001-0012), Postgres checkpointer, Celery, MinIO/local, cipher resolver
│   └── entrypoints/         # FastAPI app/routes, worker loop, Celery app/tasks, operator CLI
├── tests/                   # Unit & integration tests (isolated fake IMAP/SMTP servers, SQLite & PostgreSQL DDL/live checks)
├── docs/
│   ├── adr/                 # Architecture Decision Records (ADR-0001 through ADR-0007)
│   └── architecture/        # Detailed architecture specification
├── docker-compose.yml       # Local PostgreSQL (pgvector), Redis, MinIO, TEI embeddings, Mailpit, GreenMail
├── pyproject.toml           # Dependencies, ruff, mypy strict, pytest, and import-linter contracts
└── .env.example             # Documented environment variable template
```

---

## API Overview

| Group | Key Endpoints |
| :--- | :--- |
| **Health** | `GET /health/live`, `GET /health/ready` |
| **Auth** | `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`, `POST /api/v1/auth/logout-all`, `GET /api/v1/auth/me`, `POST /api/v1/auth/invitations/accept` |
| **Admin & Config** | `POST /api/v1/users/invitations`, `GET /api/v1/users`, `POST /api/v1/users/{id}/revoke`, `POST/GET /api/v1/config/email-accounts`, `GET/PATCH /api/v1/config/settings` |
| **Knowledge RAG** | `POST /api/v1/knowledge/documents/upload`, `GET/DELETE /api/v1/knowledge/documents/{id}`, `GET /api/v1/knowledge/documents/{id}/chunks`, `POST /api/v1/knowledge/documents/{id}/reindex`, `POST /api/v1/knowledge/retrieve` |
| **Conversations & Triage** | `GET /api/v1/conversations`, `GET /api/v1/conversations/{id}`, `GET /api/v1/conversations/{id}/messages`, `GET /api/v1/conversations/{id}/deliveries`, `GET /api/v1/conversations/{id}/drafts`, `GET /api/v1/conversations/{id}/agent-runs`, `POST /api/v1/conversations/inbound`, `POST /api/v1/conversations/{id}/triage`, `POST /api/v1/conversations/{id}/reply` |
| **Approvals, Deliveries & Audit** | `GET /api/v1/drafts`, `GET /api/v1/drafts/{id}`, `PATCH /api/v1/drafts/{id}`, `POST /api/v1/drafts/{id}/approve`, `POST /api/v1/drafts/{id}/reject`, `POST /api/v1/drafts/{id}/send`, `GET /api/v1/deliveries`, `GET /api/v1/deliveries/{id}`, `GET /api/v1/audit-events` |

---

## Setup & Running Locally

### Prerequisites

- **Python** `>=3.12,<3.15` and [`uv`](https://docs.astral.sh/uv/)
- **Docker** & **Docker Compose**
- An OpenAI-compatible LLM endpoint (e.g., local `llama.cpp` server on `http://localhost:9931/v1`)

### 1. Configure Environment & Start Backing Services

```powershell
# Copy the template and set strong random CREDENTIALS_ENCRYPTION_KEY and JWT_SECRET_KEY
Copy-Item .env.example .env

# Start PostgreSQL (pgvector), Redis, MinIO, TEI Embeddings (8081), GreenMail (3143/3025), Mailpit (1025/8025)
docker compose up -d postgres redis minio embeddings greenmail

# Install pinned dependencies and apply Alembic migrations (0001 -> 0012)
uv sync
uv run alembic upgrade head
```

### 2. Bootstrap an Initial Tenant Admin

Registration is invitation-only. Provision the first `tenant_admin` via CLI:

```powershell
$env:BOOTSTRAP_ADMIN_PASSWORD = "ReplaceWithStrongAdminPassword!"
uv run python -m support_platform.entrypoints.cli bootstrap-admin `
  --tenant-name "Acme Support" `
  --tenant-slug "acme" `
  --email "admin@acme.local"
```

### 3. Start the Processes

Run each in its own terminal:

- **API Server:**
  ```powershell
  # On Windows, pass --loop asyncio:SelectorEventLoop so async psycopg works without ProactorEventLoop errors
  uv run uvicorn support_platform.entrypoints.api.app:app --host 127.0.0.1 --port 8000 --loop asyncio:SelectorEventLoop
  ```
  *(On Linux/macOS: `uv run uvicorn support_platform.entrypoints.api.app:app --host 127.0.0.1 --port 8000`)*

- **Celery Worker** (document ingestion & late-ack background tasks):
  ```powershell
  # --pool=solo is required on Windows
  uv run celery -A support_platform.entrypoints.celery_app:celery_app worker --loglevel=info --pool=solo
  ```

- **Polling & Outbox Worker** (IMAP sync, LangGraph triage, and outbound SMTP delivery/retries):
  ```powershell
  uv run python -m support_platform.entrypoints.worker
  ```

---

## Verification & Quality Checks

```powershell
# Run automated test suite (SQLite + offline PostgreSQL DDL checks)
uv run pytest -v

# Optional: include live PostgreSQL LangGraph checkpointer tests
$env:TEST_DATABASE_URL = "postgresql+psycopg://support:support@localhost:5432/support_platform"
uv run pytest -v

# Static analysis & architecture boundary checks
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run lint-imports
```

---

## Documentation

- [Architecture Specification](docs/architecture/architecture-specification.md)
- [ADR-0001: Modular Monolith with Separate Workers](docs/adr/0001-modular-monolith-with-separate-workers.md)
- [ADR-0002: PostgreSQL, SQLAlchemy 2.0, Alembic, and pgvector](docs/adr/0002-postgresql-sqlalchemy2-alembic-and-pgvector.md)
- [ADR-0003: Channel-Agnostic Core and Adapter Isolation](docs/adr/0003-channel-agnostic-core-and-adapter-isolation.md)
- [ADR-0004: Multi-Layer Tenant Isolation and Zero-Trust Auth Context](docs/adr/0004-tenant-isolation-and-auth-context.md)
- [ADR-0005: Transactional Outbox and Idempotent Delivery](docs/adr/0005-transactional-outbox-and-idempotent-delivery.md)
- [ADR-0006: Grounded Agent Tools and Human-Approval Default](docs/adr/0006-grounded-agent-tools-and-human-approval-default.md)
- [ADR-0007: LLM Provider Abstraction and Structured Outputs](docs/adr/0007-llm-provider-abstraction-and-structured-outputs.md)
