# ADR-0002: PostgreSQL, SQLAlchemy 2.0, Alembic, and `pgvector` for Persistence & Hybrid Retrieval

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
The platform requires ACID transactions (transactional outbox, idempotent message ingestion, approval state transitions), strong multi-tenant isolation, versioned schema evolution, and hybrid semantic + keyword retrieval for grounded AI responses—all within a self-hostable footprint.

## Decision
1. **Primary Database:** **PostgreSQL 16+** with the **`pgvector`** extension for dense vector similarity search alongside native **`tsvector` + GIN** full-text search.
2. **ORM & Migrations:** **SQLAlchemy 2.0** (async engine via `psycopg` v3) and **Alembic** for all schema changes. Automatic schema creation (`Base.metadata.create_all()`) is explicitly prohibited.
3. **Abstraction Boundary:** Knowledge retrieval sits behind the `KnowledgeRetriever` protocol in `core/ports/`, allowing future migration to an external vector engine (e.g., Qdrant) for ultra-large tenants without changing `modules/knowledge` or `modules/agent`.

## Consequences
- **Positive:** One database handles transactional state, outbox events, relational metadata, full-text search, and vector similarity—allowing atomic updates and zero sync lag between `KnowledgeDocument` status and searchable chunks.
- **Positive:** Native PostgreSQL Row-Level Security (RLS) provides defense-in-depth tenant isolation across both relational and vector rows.
- **Negative / Trade-off:** Very large knowledge bases (>10M chunks) on a single PostgreSQL node may eventually require partitioning or an external vector store behind `KnowledgeRetriever`.
