"""Tests for FastAPI health/readiness endpoints, domain contracts, and log redaction."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from support_platform.config.settings import Settings
from support_platform.core.domain.contracts import AgentResponse
from support_platform.core.domain.enums import AgentDecisionStatus, ConversationPriority
from support_platform.entrypoints.api.app import create_app
from support_platform.shared.logging import redact_sensitive_fields


async def test_health_live_and_ready_endpoints(migrated_db_url: str) -> None:
    """Verify /health/live and /health/ready respond accurately based on database connectivity."""
    settings = Settings(database_url=migrated_db_url, log_format="console")
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            live_resp = await client.get("/health/live")
            assert live_resp.status_code == 200
            assert live_resp.json() == {"status": "ok"}

            ready_resp = await client.get("/health/ready")
            assert ready_resp.status_code == 200
            assert ready_resp.json() == {"status": "ready", "database": "ok"}

            # Simulate DB outage by disposing the pool and checking 503 readiness response.
            await app.state.db_manager.dispose()
            # Force invalid URL manager check by swapping ping to unreachable target
            bad_settings = Settings(
                database_url="postgresql+psycopg://bad:bad@127.0.0.1:1/nonexistent?connect_timeout=1",
                log_format="console",
            )
            bad_app = create_app(bad_settings)
            async with bad_app.router.lifespan_context(bad_app):
                bad_transport = ASGITransport(app=bad_app)
                async with AsyncClient(
                    transport=bad_transport, base_url="http://test"
                ) as bad_client:
                    not_ready = await bad_client.get("/health/ready")
                    assert not_ready.status_code == 503
                    assert not_ready.json() == {"status": "not_ready", "database": "unavailable"}


def test_agent_response_escalation_invariants() -> None:
    """Escalated AgentResponse must require escalation_reason and requires_human_approval=True."""
    with pytest.raises(ValidationError):
        AgentResponse(
            response_subject="Re: Issue",
            response_body="",
            intent="billing",
            category="refund",
            priority=ConversationPriority.HIGH,
            decision_status=AgentDecisionStatus.ESCALATED,
            escalation_reason=None,
            requires_human_approval=True,
            confidence_score=0.2,
        )

    with pytest.raises(ValidationError):
        AgentResponse(
            response_subject="Re: Issue",
            response_body="",
            intent="billing",
            category="refund",
            priority=ConversationPriority.HIGH,
            decision_status=AgentDecisionStatus.ESCALATED,
            escalation_reason="Missing refund policy evidence",
            requires_human_approval=False,
            confidence_score=0.2,
        )


def test_structured_logging_redacts_secrets() -> None:
    """Verify secret keys are masked in structured log dictionaries."""
    event = {
        "event": "auth_attempt",
        "password": "super-secret-password",
        "nested": {"api_key": "sk-1234", "safe_id": "abc"},
    }
    redacted = redact_sensitive_fields(None, "info", event)
    assert redacted["password"] == "[REDACTED]"
    assert redacted["nested"]["api_key"] == "[REDACTED]"
    assert redacted["nested"]["safe_id"] == "abc"
