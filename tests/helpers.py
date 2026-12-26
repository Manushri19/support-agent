"""Shared test builders for channel-independent NormalizedMessage payloads."""

from __future__ import annotations

from uuid import UUID, uuid4

from support_platform.core.domain.contracts import (
    AttachmentRef,
    CustomerIdentity,
    DeliveryMetadata,
    MessageTimestamps,
    NormalizedMessage,
    Participant,
    ThreadingMetadata,
)
from support_platform.core.domain.enums import (
    ChannelType,
    DeliveryStatus,
    MessageDirection,
    MessageType,
    ParticipantRole,
)
from support_platform.shared.types import utc_now


def make_inbound_email_message(
    *,
    tenant_id: UUID,
    channel_account_id: UUID,
    external_message_id: str,
    sender_email: str,
    thread_key: str,
    with_attachment: bool = False,
) -> NormalizedMessage:
    now = utc_now()
    attachments = (
        [
            AttachmentRef(
                attachment_id=uuid4(),
                filename="receipt.pdf",
                mime_type="application/pdf",
                size_bytes=2048,
                storage_key=f"tenants/{tenant_id}/attachments/receipt.pdf",
                checksum_sha256="c" * 64,
            )
        ]
        if with_attachment
        else []
    )
    return NormalizedMessage(
        tenant_id=tenant_id,
        channel=ChannelType.EMAIL,
        channel_account_id=channel_account_id,
        external_message_id=external_message_id,
        direction=MessageDirection.INBOUND,
        message_type=MessageType.TEXT,
        customer_identity=CustomerIdentity(
            channel=ChannelType.EMAIL,
            external_identity=sender_email,
            display_name="Customer",
            is_verified=True,
        ),
        sender=Participant(
            role=ParticipantRole.CUSTOMER,
            identifier=sender_email,
            display_name="Customer",
        ),
        recipients=[
            Participant(
                role=ParticipantRole.SYSTEM,
                identifier="support@acme.test",
                display_name="Support",
            )
        ],
        text_content="Please help with my refund.",
        attachments=attachments,
        timestamps=MessageTimestamps(occurred_at=now, received_at=now, ingested_at=now),
        threading=ThreadingMetadata(
            thread_key=thread_key,
            parent_external_message_id=None,
            root_external_message_id=external_message_id,
            topic="Refund request",
        ),
        delivery=DeliveryMetadata(status=DeliveryStatus.RECEIVED),
    )
