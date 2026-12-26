# ADR-0007: Provider-Agnostic LLM Gateway and Structured Output Contracts

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
LLM providers, pricing, latency, and self-hosting requirements evolve rapidly. Self-hosted users may run OpenAI-compatible local models (vLLM/Ollama), Anthropic Claude, OpenAI, or Google Gemini. Coupling agent orchestration to a single vendor SDK would create lock-in and hinder testing.

## Decision
1. **Port Abstraction:** Define `LLMProvider` and `EmbeddingProvider` protocols in `core/ports/` accepting provider-independent prompt messages, tool schemas, and a target Pydantic output schema (`AgentResponse`), returning validated structured outputs plus token/latency telemetry.
2. **Adapter Implementations:** Implement vendor SDKs inside `adapters/llm/` and `adapters/embeddings/` with unified timeout, retry, rate-limit, and secret-redacting logging behavior.
3. **Deterministic Testing:** Tests for `modules/agent/` use deterministic fake `LLMProvider` implementations asserting grounding rules, tool-call tenant scoping, and escalation fallbacks without hitting live external APIs.

## Consequences
- **Positive:** Switching or A/B testing models/providers requires only configuration changes, not domain rewrites.
- **Positive:** Reliable CI unit/integration tests with zero external LLM dependency or flakiness.
- **Negative / Trade-off:** Structured output and tool-calling capabilities must conform to a lowest-common-denominator adapter interface (JSON Schema + Pydantic validation + repair/retry on malformed output).
