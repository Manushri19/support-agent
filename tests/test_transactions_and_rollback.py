"""Tests verifying atomic transaction rollback on errors inside UnitOfWork."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from tests.helpers import make_inbound_email_message

from support_platform.core.domain.enums import TenantStatus
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import DuplicateExternalMessageError
from support_platform.shared.types import ActorType, TenantContext


async def test_unit_of_work_rolls_back_all_writes_on_exception(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """When an exception occurs mid-UnitOfWork, earlier flushed inserts must be rolled back."""
    with pytest.raises(RuntimeError, match="simulated failure"):
        async with uow_factory() as uow:
            await uow.tenants.create(
                name="Rolled Back Tenant",
                slug="rolled-back-tenant",
                status=TenantStatus.ACTIVE,
            )
            raise RuntimeError("simulated failure")

    async with uow_factory() as uow:
        assert await uow.tenants.get_by_slug("rolled-back-tenant") is None


async def test_duplicate_message_error_rolls_back_new_customer_and_conversation(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """When message insert fails on duplicate external_id, customer/conversation roll back."""
    tenancy = TenancyService(uow_factory)
    conversations = ConversationService(uow_factory)

    tenant, _, user, _ = await tenancy.create_tenant_with_admin(
        name="Rollback Corp",
        slug="rollback-corp",
        admin_email="admin@rollback.test",
        admin_password="Password!1234",
    )
    ctx = TenantContext(tenant_id=tenant.id, actor_type=ActorType.USER, actor_id=str(user.id))
    ch, _ = await tenancy.register_email_account(
        ctx,
        display_name="Rollback Mail",
        provider="ses",
        email_address="help@rollback.test",
        configuration_reference="vault://rollback/email",
    )

    first_msg = make_inbound_email_message(
        tenant_id=tenant.id,
        channel_account_id=ch.id,
        external_message_id="<dup-rollback@mail.test>",
        sender_email="first@customer.test",
        thread_key="thread-first",
    )
    await conversations.ingest_normalized_message(ctx, first_msg)

    # Attempt to ingest a NEW customer + NEW thread_key carrying the duplicate external_message_id.
    conflicting_msg = make_inbound_email_message(
        tenant_id=tenant.id,
        channel_account_id=ch.id,
        external_message_id="<dup-rollback@mail.test>",
        sender_email="second-never-saved@customer.test",
        thread_key="thread-never-saved",
    )
    with pytest.raises(DuplicateExternalMessageError):
        await conversations.ingest_normalized_message(ctx, conflicting_msg)

    async with uow_factory() as uow:
        assert (
            await uow.customers.get_by_email(
                tenant_id=tenant.id, email="second-never-saved@customer.test"
            )
            is None
        )
        assert (
            await uow.conversations.get_by_thread_key(
                tenant_id=tenant.id,
                channel=conflicting_msg.channel,
                external_thread_key="thread-never-saved",
            )
            is None
        )
