# ADR-0005: Transactional Outbox and Idempotent External Delivery

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
External I/O (channel webhooks, SMTP/ESP sends, LLM requests, embedding APIs) frequently experience transient timeouts, rate limits (HTTP 429), and duplicate webhook deliveries. Publishing directly to Redis after a DB commit risks dual-write inconsistencies (committed state with lost job, or queued job for rolled-back state).

## Decision
1. **Transactional Outbox:** Whenever a domain state change requires background execution (`agent.triage_requested`, `knowledge.ingest_requested`, `delivery.dispatch_requested`), an `OutboxEvent` row is inserted in the **same PostgreSQL transaction** as the domain mutation.
2. **Idempotent Ingestion:** Inbound messages are deduplicated via unique constraint `(tenant_id, channel, external_message_id)`.
3. **Idempotent Outbound Delivery:** Every `OutboundDelivery` carries a deterministic `idempotency_key` (`(tenant_id, idempotency_key)` unique constraint) forwarded to external providers when supported, guarded by atomic state transitions (`queued -> sending -> sent`).
4. **Bounded Retries & DLQ:** Transient failures retry with exponential backoff + jitter (respecting `Retry-After`); permanent or exhausted failures move to `dead_lettered` with an `AuditEvent` and operator visibility.

## Consequences
- **Positive:** Zero lost jobs on broker blips or app crashes; safe at-least-once worker execution without duplicate outbound customer replies.
- **Negative / Trade-off:** Adds an `outbox_events` table and a lightweight relay loop (`SELECT ... FOR UPDATE SKIP LOCKED`), adding ~50–200ms dispatch latency, which is negligible for async support workflows.
