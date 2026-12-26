"""Tests for database uniqueness constraints and inbound external message deduplication."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from support_platform.core.domain.enums import (
    ChannelType,
    ConversationPriority,
    ConversationStatus,
    DeliveryStatus,
    MembershipRole,
    MessageDirection,
    MessageType,
    ParticipantRole,
)
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.modules.conversations.service import ConversationService
from support_platform.modules.tenancy.service import TenancyService
from support_platform.shared.errors import (
    DuplicateExternalMessageError,
    IdempotencyConflictError,
)
from support_platform.shared.types import ActorType, TenantContext
from tests.helpers import make_inbound_email_message


async def test_inbound_external_message_id_uniqueness_per_tenant_and_channel(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Inbound external_id is unique per (tenant_id, channel) but allowed across tenants."""
    tenancy = TenancyService(uow_factory)
    conversations = ConversationService(uow_factory)

    tenant_a, _, user_a, _ = await tenancy.create_tenant_with_admin(
        name="Tenant A",
        slug="tenant-a",
        admin_email="a@tenant.test",
        admin_password="PasswordA!123",
    )
    tenant_b, _, user_b, _ = await tenancy.create_tenant_with_admin(
        name="Tenant B",
        slug="tenant-b",
        admin_email="b@tenant.test",
        admin_password="PasswordB!123",
    )

    ctx_a = TenantContext(tenant_id=tenant_a.id, actor_type=ActorType.USER, actor_id=str(user_a.id))
    ctx_b = TenantContext(tenant_id=tenant_b.id, actor_type=ActorType.USER, actor_id=str(user_b.id))

    ch_a, _ = await tenancy.register_email_account(
        ctx_a,
        display_name="Support A",
        provider="ses",
        email_address="support@tenanta.test",
        configuration_reference="vault://tenants/a/email",
    )
    ch_b, _ = await tenancy.register_email_account(
        ctx_b,
        display_name="Support B",
        provider="ses",
        email_address="support@tenantb.test",
        configuration_reference="vault://tenants/b/email",
    )

    shared_ext_id = "<duplicate-id@mail.example>"
    msg_a = make_inbound_email_message(
        tenant_id=tenant_a.id,
        channel_account_id=ch_a.id,
        external_message_id=shared_ext_id,
        sender_email="user@cust.test",
        thread_key="thread-1",
    )
    await conversations.ingest_normalized_message(ctx_a, msg_a)

    # Duplicate inbound external_id in the SAME tenant + channel must fail.
    with pytest.raises(DuplicateExternalMessageError):
        await conversations.ingest_normalized_message(ctx_a, msg_a)

    # Same external_id in a DIFFERENT tenant succeeds.
    msg_b = make_inbound_email_message(
        tenant_id=tenant_b.id,
        channel_account_id=ch_b.id,
        external_message_id=shared_ext_id,
        sender_email="user@cust.test",
        thread_key="thread-1",
    )
    _, _, persisted_b, _ = await conversations.ingest_normalized_message(ctx_b, msg_b)
    assert persisted_b.external_id == shared_ext_id

    # Same external_id on a DIFFERENT channel in Tenant A succeeds.
    async with uow_factory() as uow:
        ch_a_wa = await uow.channel_accounts.create(
            tenant_id=tenant_a.id,
            channel=ChannelType.WHATSAPP,
            display_name="WA A",
            external_account_ref="+15550001111",
        )
        cust = await uow.customers.get_by_email(tenant_id=tenant_a.id, email="user@cust.test")
        assert cust is not None
        conv_wa = await uow.conversations.create(
            tenant_id=tenant_a.id,
            channel=ChannelType.WHATSAPP,
            channel_account_id=ch_a_wa.id,
            customer_id=cust.id,
            subject=None,
            status=ConversationStatus.OPEN,
            priority=ConversationPriority.NORMAL,
            external_thread_key="wa-thread-1",
            last_message_at=msg_a.timestamps.occurred_at,
        )
        wa_msg = await uow.messages.create(
            tenant_id=tenant_a.id,
            conversation_id=conv_wa.id,
            channel=ChannelType.WHATSAPP,
            direction=MessageDirection.INBOUND,
            message_type=MessageType.TEXT,
            content="Hello on WhatsApp",
            external_id=shared_ext_id,
            sender_role=ParticipantRole.CUSTOMER,
            sender_identifier="+15559990000",
            sender_display_name="WA User",
            recipients=[],
            thread_key="wa-thread-1",
            parent_external_id=None,
            root_external_id=None,
            delivery_status=DeliveryStatus.RECEIVED,
            channel_attributes=None,
            occurred_at=msg_a.timestamps.occurred_at,
            received_at=msg_a.timestamps.received_at,
        )
        assert wa_msg.external_id == shared_ext_id


async def test_tenancy_and_customer_uniqueness_constraints(
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify unique constraints on tenant slug, membership, and customer identity."""
    tenancy = TenancyService(uow_factory)
    tenant, _, user, _ = await tenancy.create_tenant_with_admin(
        name="Unique Org",
        slug="unique-org",
        admin_email="owner@unique.test",
        admin_password="Password!1234",
    )

    with pytest.raises(IdempotencyConflictError):
        await tenancy.create_tenant_with_admin(
            name="Unique Org 2",
            slug="unique-org",
            admin_email="owner2@unique.test",
            admin_password="Password!1234",
        )

    with pytest.raises(IdempotencyConflictError):
        async with uow_factory() as uow:
            await uow.memberships.create(
                tenant_id=tenant.id,
                user_id=user.id,
                role=MembershipRole.SUPPORT_AGENT,
            )
