# ADR-0004: Multi-Layer Tenant Isolation and Zero-Trust Client Identity

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
In a multi-tenant support platform containing customer PII, private knowledge documents, and channel credentials, a single cross-tenant read or write is a critical security failure. Client applications can be tampered with, and developers can accidentally omit a `WHERE tenant_id = ...` clause.

## Decision
1. **Zero Client Trust:** Authenticated API routes derive `TenantContext` strictly from server-verified authentication tokens (`AuthenticatedPrincipal.tenant_id`). Request schemas must never accept `tenant_id` as an authority parameter.
2. **Inbound Channel Derivation:** Webhook and poller ingress resolves `tenant_id` strictly from server-side `ChannelAccount` records after verifying provider webhook signatures (`verify_inbound_authenticity`).
3. **Explicit Service & Repo Scoping:** Every service method, repository method, storage key (`tenants/{tenant_id}/...`), and `AgentTool` execution context requires an explicit `TenantContext` / `tenant_id`.
4. **PostgreSQL RLS Defense-in-Depth:** Every tenant-owned table enforces a `tenant_id` foreign key, composite tenant-prefixed unique constraints, and PostgreSQL Row-Level Security bound to `SET LOCAL app.current_tenant_id`.

## Consequences
- **Positive:** Defense-in-depth protects against both API parameter tampering and accidental missing `WHERE` clauses in application queries.
- **Positive:** Automated cross-tenant isolation tests can verify enforcement at both the API and repository/DB layers.
- **Negative / Trade-off:** Migration scripts and background worker contexts must explicitly set transaction tenant context (`SET LOCAL`) when running tenant-scoped work.
