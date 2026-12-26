# ADR-0001: Modular Monolith with Independently Executable Background Workers

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
We are building a self-hosted, multi-tenant, multi-channel AI support platform. Self-hosted deployments must remain operationally simple (minimal moving parts, straightforward upgrades, single primary database), while still separating latency-sensitive HTTP/webhook ingress from long-running or retry-heavy workloads (email polling, document chunking/embedding, LLM inference, and outbound delivery).

## Decision
We will build a **modular monolith** in Python with strict internal module boundaries, deployed as **independently executable processes** from one codebase:
1. **`api` entrypoint (FastAPI):** Serves authenticated UI/API endpoints, health probes, and fast-acknowledging channel webhooks.
2. **`worker` entrypoint(s):** Executes asynchronous jobs (outbox relay, knowledge ingestion, AI agent triage, outbound delivery, scheduled channel polling).

Internal modules (`tenancy`, `customers`, `conversations`, `knowledge`, `agent`, `approvals`, `delivery`, `audit`) communicate through explicit in-process interfaces or transactional outbox events rather than network RPCs. Boundary rules are enforced automatically in CI using `import-linter`.

## Consequences
- **Positive:** Single repository, atomic ACID transactions across modules, simple self-hosted deployment (API + Worker + PostgreSQL + Redis), no distributed-systems serialization overhead between domain services.
- **Positive:** Workers scale horizontally and can be restarted or isolated without affecting HTTP webhook ingestion.
- **Negative / Trade-off:** Requires discipline to avoid cross-module ORM coupling; mitigated via `core/` port interfaces and `import-linter` CI checks.
