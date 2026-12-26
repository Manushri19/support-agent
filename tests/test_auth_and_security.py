"""Integration tests for authentication, cookies, CSRF, lockout, RBAC, and tenant isolation."""

from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

from httpx import ASGITransport, AsyncClient

from support_platform.config.settings import Settings
from support_platform.core.domain.contracts import AgentResponse, KnowledgeSourceRef
from support_platform.core.domain.enums import (
    AgentDecisionStatus,
    ConversationPriority,
    MembershipRole,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.entrypoints.api.app import create_app
from support_platform.entrypoints.cli import bootstrap_initial_admin
from support_platform.modules.agent.service import AgentWorkflowService
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.knowledge.service import KnowledgeService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.types import ActorType, TenantContext
from tests.helpers import make_inbound_email_message


def _make_settings(db_url: str, *, max_failed: int = 5) -> Settings:
    return Settings(
        database_url=db_url,
        log_format="console",
        cookie_secure=True,
        cookie_samesite="lax",
        auth_max_failed_attempts=max_failed,
        auth_lockout_seconds=300,
    )


async def test_bootstrap_login_cookies_csrf_logout_and_revocation(migrated_db_url: str) -> None:
    """Verify initial-admin bootstrap, Secure/HttpOnly/SameSite cookies, CSRF, and logout."""
    tenant, admin_user, membership = await bootstrap_initial_admin(
        database_url=migrated_db_url,
        tenant_name="Secure Corp",
        tenant_slug="secure-corp",
        admin_email="admin@secure.local",
        admin_password="AdminPassword!123",
        admin_full_name="Initial Admin",
    )
    assert membership.role == MembershipRole.TENANT_ADMIN
    assert admin_user.password_hash.startswith("$argon2id$")

    app = create_app(_make_settings(migrated_db_url))
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        # Use https:// base_url so httpx sends Secure=True cookies realistically.
        async with AsyncClient(transport=transport, base_url="https://testserver") as client:
            # No public signup endpoint exists.
            signup_resp = await client.post(
                "/api/v1/auth/signup",
                json={"email": "attacker@evil.local", "password": "Password!123"},
            )
            assert signup_resp.status_code == 404

            # Unauthenticated access is rejected.
            assert (await client.get("/api/v1/auth/me")).status_code == 401

            # Login issues Secure, HttpOnly, SameSite session cookie + CSRF cookie.
            login_resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "admin@secure.local", "password": "AdminPassword!123"},
            )
            assert login_resp.status_code == 200
            body = login_resp.json()
            assert body["tenant_id"] == str(tenant.id)
            assert body["role"] == "tenant_admin"
            assert "password_hash" not in body
            assert "token_hash" not in body

            set_cookies = login_resp.headers.get_list("set-cookie")
            session_cookie_header = next(c for c in set_cookies if c.startswith("sp_session="))
            assert "HttpOnly" in session_cookie_header
            assert "Secure" in session_cookie_header
            assert "SameSite=lax" in session_cookie_header.replace("SameSite=Lax", "SameSite=lax")

            csrf_token = client.cookies.get("sp_csrf")
            saved_session_cookie = client.cookies.get("sp_session")
            assert csrf_token is not None
            assert saved_session_cookie is not None

            # Authenticated GET works with cookie.
            me_resp = await client.get("/api/v1/auth/me")
            assert me_resp.status_code == 200
            assert me_resp.json()["email"] == "admin@secure.local"

            # Mutation without CSRF header fails with 403.
            no_csrf = await client.post(
                "/api/v1/users/invitations",
                json={"email": "agent@secure.local", "role": "support_agent"},
            )
            assert no_csrf.status_code == 403

            # Mutation with wrong CSRF header fails with 403.
            bad_csrf = await client.post(
                "/api/v1/users/invitations",
                json={"email": "agent@secure.local", "role": "support_agent"},
                headers={"X-CSRF-Token": "wrong-csrf-token"},
            )
            assert bad_csrf.status_code == 403

            # Logout with valid CSRF revokes session server-side.
            logout_resp = await client.post(
                "/api/v1/auth/logout",
                headers={"X-CSRF-Token": csrf_token},
            )
            assert logout_resp.status_code == 200

            # Replaying old session cookie after logout must fail with 401.
            client.cookies.set("sp_session", saved_session_cookie)
            assert (await client.get("/api/v1/auth/me")).status_code == 401


async def test_invitation_only_rbac_and_admin_session_revocation(migrated_db_url: str) -> None:
    """Verify tenant_admin vs support_agent RBAC and immediate access/session revocation."""
    await bootstrap_initial_admin(
        database_url=migrated_db_url,
        tenant_name="RBAC Org",
        tenant_slug="rbac-org",
        admin_email="admin@rbac.local",
        admin_password="AdminPassword!123",
    )

    app = create_app(_make_settings(migrated_db_url))
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with (
            AsyncClient(transport=transport, base_url="https://testserver") as admin_client,
            AsyncClient(transport=transport, base_url="https://testserver") as agent_client,
        ):
            await admin_client.post(
                "/api/v1/auth/login",
                json={"email": "admin@rbac.local", "password": "AdminPassword!123"},
            )
            admin_csrf = admin_client.cookies.get("sp_csrf")
            assert admin_csrf is not None

            # Admin invites a support_agent.
            inv_resp = await admin_client.post(
                "/api/v1/users/invitations",
                json={"email": "agent@rbac.local", "role": "support_agent"},
                headers={"X-CSRF-Token": admin_csrf},
            )
            assert inv_resp.status_code == 201
            invite_token = inv_resp.json()["invite_token"]

            # Invitee accepts invitation.
            accept_resp = await agent_client.post(
                "/api/v1/auth/invitations/accept",
                json={
                    "token": invite_token,
                    "password": "AgentPassword!123",
                    "full_name": "Support Agent",
                },
            )
            assert accept_resp.status_code == 201
            agent_user_id = accept_resp.json()["user_id"]

            # Reusing accepted invitation token fails.
            reuse_resp = await agent_client.post(
                "/api/v1/auth/invitations/accept",
                json={"token": invite_token, "password": "AgentPassword!123"},
            )
            assert reuse_resp.status_code == 401

            # Agent logs in.
            login_agent = await agent_client.post(
                "/api/v1/auth/login",
                json={"email": "agent@rbac.local", "password": "AgentPassword!123"},
            )
            assert login_agent.status_code == 200
            agent_csrf = agent_client.cookies.get("sp_csrf")
            assert agent_csrf is not None

            # Agent can view conversations, but CANNOT manage users, config, or knowledge.
            assert (await agent_client.get("/api/v1/conversations")).status_code == 200
            assert (await agent_client.get("/api/v1/users")).status_code == 403
            assert (
                await agent_client.post(
                    "/api/v1/config/email-accounts",
                    json={
                        "display_name": "Mail",
                        "provider": "ses",
                        "email_address": "help@rbac.local",
                        "configuration_reference": "vault://rbac/email",
                    },
                    headers={"X-CSRF-Token": agent_csrf},
                )
            ).status_code == 403
            assert (
                await agent_client.post(
                    "/api/v1/knowledge/documents",
                    json={
                        "filename": "doc.md",
                        "title": "Doc",
                        "mime_type": "text/markdown",
                        "storage_key": "tenants/x/doc.md",
                        "content_hash": "a" * 64,
                    },
                    headers={"X-CSRF-Token": agent_csrf},
                )
            ).status_code == 403

            # Admin revokes the agent's access -> agent's existing session immediately fails.
            revoke_resp = await admin_client.post(
                f"/api/v1/users/{agent_user_id}/revoke",
                headers={"X-CSRF-Token": admin_csrf},
            )
            assert revoke_resp.status_code == 200
            assert revoke_resp.json()["revoked_sessions"] == 1
            assert (await agent_client.get("/api/v1/conversations")).status_code == 401


async def test_login_rate_limiting_and_account_lockout(migrated_db_url: str) -> None:
    """Verify repeated failed logins lock the account and return 429 Retry-After."""
    await bootstrap_initial_admin(
        database_url=migrated_db_url,
        tenant_name="Lockout Corp",
        tenant_slug="lockout-corp",
        admin_email="admin@lockout.local",
        admin_password="CorrectPassword!123",
    )

    app = create_app(_make_settings(migrated_db_url, max_failed=3))
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="https://testserver") as client:
            for _ in range(3):
                bad = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "admin@lockout.local", "password": "WrongPassword"},
                )
                assert bad.status_code == 401

            # 4th attempt is locked out even with the correct password.
            locked = await client.post(
                "/api/v1/auth/login",
                json={"email": "admin@lockout.local", "password": "CorrectPassword!123"},
            )
            assert locked.status_code == 429
            assert int(locked.headers["Retry-After"]) > 0


async def test_cross_tenant_api_isolation_even_with_known_record_ids(
    migrated_db_url: str,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Tenant A user knowing Tenant B record IDs cannot read or mutate Tenant B resources."""
    tenancy = TenancyService(uow_factory)
    conversations = ConversationService(uow_factory)
    knowledge = KnowledgeService(uow_factory)
    agent_workflow = AgentWorkflowService(uow_factory)

    tenant_a, _, _, _ = await tenancy.create_tenant_with_admin(
        name="Tenant A",
        slug="tenant-a",
        admin_email="admin@a.local",
        admin_password="PasswordA!123",
    )
    tenant_b, _, user_b, _ = await tenancy.create_tenant_with_admin(
        name="Tenant B",
        slug="tenant-b",
        admin_email="admin@b.local",
        admin_password="PasswordB!123",
    )

    ctx_b = TenantContext(tenant_id=tenant_b.id, actor_type=ActorType.USER, actor_id=str(user_b.id))
    ch_b, _ = await tenancy.register_email_account(
        ctx_b,
        display_name="B Mail",
        provider="ses",
        email_address="help@b.local",
        configuration_reference="vault://b/email",
    )
    customer_b, conv_b, msg_b, _ = await conversations.ingest_normalized_message(
        ctx_b,
        make_inbound_email_message(
            tenant_id=tenant_b.id,
            channel_account_id=ch_b.id,
            external_message_id="<b-msg-1@b.local>",
            sender_email="vip@customer-b.local",
            thread_key="b-thread-1",
        ),
    )
    doc_b = await knowledge.register_document(
        ctx_b,
        filename="b-secret.md",
        title="B Secret",
        source_type="upload",
        source_uri=None,
        mime_type="text/markdown",
        storage_key=f"tenants/{tenant_b.id}/knowledge/b-secret.md",
        content_hash="d" * 64,
    )
    _, chunks_b = await knowledge.store_indexed_chunks(
        ctx_b,
        document_id=doc_b.id,
        chunks=[(0, "Tenant B private policy", 5, None, {})],
    )
    _, draft_b = await agent_workflow.record_agent_outcome(
        ctx_b,
        conversation_id=conv_b.id,
        trigger_message_id=msg_b.id,
        model_provider="openai",
        model_name="gpt-4.1",
        prompt_version="v1",
        response=AgentResponse(
            response_subject="Re: B",
            response_body="Tenant B reply",
            referenced_knowledge_sources=[
                KnowledgeSourceRef(
                    citation_index=1,
                    document_id=doc_b.id,
                    chunk_id=chunks_b[0].id,
                    document_title="B Secret",
                    excerpt="Tenant B private policy",
                    relevance_score=0.95,
                )
            ],
            intent="faq",
            category="general",
            priority=ConversationPriority.NORMAL,
            decision_status=AgentDecisionStatus.DRAFT_READY,
            confidence_score=0.95,
        ),
    )
    assert draft_b is not None

    app = create_app(_make_settings(migrated_db_url))
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="https://testserver") as client_a:
            login_a = await client_a.post(
                "/api/v1/auth/login",
                json={"email": "admin@a.local", "password": "PasswordA!123"},
            )
            assert login_a.status_code == 200
            assert login_a.json()["tenant_id"] == str(tenant_a.id)
            csrf_a = client_a.cookies.get("sp_csrf")
            assert csrf_a is not None

            # Tenant-spoofing fields in request payloads are rejected.
            spoof_resp = await client_a.post(
                "/api/v1/users/invitations",
                json={
                    "email": "x@b.local",
                    "role": "support_agent",
                    "tenant_id": str(tenant_b.id),
                },
                headers={"X-CSRF-Token": csrf_a},
            )
            assert spoof_resp.status_code == 422

            # Direct access to Tenant B's known UUIDs returns 404 (and list endpoints omit them).
            assert (await client_a.get(f"/api/v1/customers/{customer_b.id}")).status_code == 404
            assert (await client_a.get(f"/api/v1/conversations/{conv_b.id}")).status_code == 404
            assert (
                await client_a.get(f"/api/v1/conversations/{conv_b.id}/messages")
            ).status_code == 404
            assert (
                await client_a.get(f"/api/v1/knowledge/documents/{doc_b.id}")
            ).status_code == 404
            assert (
                await client_a.post(
                    f"/api/v1/drafts/{draft_b.id}/approve",
                    json={},
                    headers={"X-CSRF-Token": csrf_a},
                )
            ).status_code == 404
            assert (await client_a.get("/api/v1/conversations")).json() == []
            assert (await client_a.get("/api/v1/knowledge/documents")).json() == []
            assert uuid4() != tenant_b.id
