# ADR-0003: Channel-Agnostic Core Domain and Strict Adapter Isolation

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
Phase 1 ships with Email only, while future phases must add WhatsApp, Instagram DM, Amazon Buyer-Seller Messaging, and Telephony. Email has idiosyncratic protocols (MIME, RFC 5322 `Message-ID`/`In-Reply-To`/`References`, HTML quoting, SMTP/IMAP, SPF/DKIM). If these concepts leak into `conversations`, `agent`, or `approvals`, adding non-email channels will require invasive rewrites.

## Decision
1. **Canonical Contract:** All core modules operate exclusively on `NormalizedMessage`, `CustomerIdentity`, `ThreadingMetadata`, `DeliveryMetadata`, and `ChannelCapabilities`.
2. **Protocol Boundary:** Every channel lives under `adapters/channels/<channel_name>/` and implements `ChannelAdapter`.
3. **Forbidden Leakage:** `core/` and `modules/` may never import email libraries, inspect MIME headers, or branch on `channel == "email"`. Any channel-specific adaptation (e.g., checking `supports_subject` or `max_message_chars`) uses `ChannelCapabilities`.
4. **Opaque Diagnostics:** Provider-specific metadata needed only for troubleshooting or reply-header reconstruction may be stored in `DeliveryMetadata.channel_attributes` and read only by the owning channel adapter.

## Consequences
- **Positive:** Adding WhatsApp, Instagram, Amazon Messaging, or Telephony requires implementing a single `ChannelAdapter` package and registering it in `ChannelRegistry`.
- **Positive:** Agent prompts, RAG retrieval, approval queues, and audit logs remain 100% consistent across channels.
- **Negative / Trade-off:** Email adapter must handle RFC 5322 threading heuristics and MIME/HTML sanitization internally, slightly increasing adapter complexity in exchange for a clean core.
