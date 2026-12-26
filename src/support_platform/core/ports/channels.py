"""Channel adapter, sync cursor, credential resolver, and storage port interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable
from uuid import UUID

from support_platform.core.domain.contracts import (
    ChannelCapabilities,
    NormalizedMessage,
    OutboundDispatchCommand,
    OutboundDispatchResult,
)
from support_platform.core.domain.enums import ChannelType, DeliveryStatus


@dataclass(frozen=True, slots=True)
class RawInboundPayload:
    """Opaque transport payload delivered by a webhook or channel poller."""

    channel: ChannelType
    channel_account_id: UUID
    tenant_id: UUID
    headers: dict[str, str]
    body: bytes
    received_at: datetime


@dataclass(frozen=True, slots=True)
class ChannelAccountCredentials:
    """Decrypted runtime credentials handed to a channel adapter."""

    channel_account_id: UUID
    tenant_id: UUID
    provider: str
    configuration_reference: str
    secret_payload: dict[str, str]


@dataclass(frozen=True, slots=True)
class SyncCursorState:
    """Channel-agnostic cursor snapshot passed to and returned from `sync_inbound`."""

    mailbox_name: str = "INBOX"
    uid_validity: int | None = None
    last_uid: int = 0
    cursor_token: str | None = None


@dataclass(frozen=True, slots=True)
class InboundSyncResult:
    """Result of an incremental inbound channel synchronization run."""

    messages: list[NormalizedMessage] = field(default_factory=list)
    next_cursor: SyncCursorState = field(default_factory=SyncCursorState)
    skipped_count: int = 0


@dataclass(frozen=True, slots=True)
class DeliveryStatusEvent:
    """Normalized delivery receipt / bounce update emitted by a channel adapter."""

    tenant_id: UUID
    channel: ChannelType
    external_message_id: str
    status: DeliveryStatus
    occurred_at: datetime
    provider_status_code: str | None = None
    error_message: str | None = None


@runtime_checkable
class AttachmentStoragePort(Protocol):
    """Port for storing and retrieving binary attachments and knowledge documents."""

    async def put_bytes(self, *, tenant_id: UUID, key: str, data: bytes, mime_type: str) -> str:
        """Persist bytes under a tenant-scoped key and return storage key."""
        ...

    async def get_bytes(self, *, tenant_id: UUID, key: str) -> bytes:
        """Fetch bytes scoped to the given tenant."""
        ...

    async def delete_bytes(self, *, tenant_id: UUID, key: str) -> None:
        """Delete stored object scoped to the given tenant (idempotent if missing)."""
        ...


@runtime_checkable
class CredentialResolverPort(Protocol):
    """Resolves a configuration_reference URI into runtime ChannelAccountCredentials."""

    async def resolve(
        self,
        *,
        tenant_id: UUID,
        channel_account_id: UUID,
        provider: str,
        configuration_reference: str,
    ) -> ChannelAccountCredentials: ...


@runtime_checkable
class ChannelAdapter(Protocol):
    """Channel-independent port for inbound sync, normalization, delivery, and status tracking."""

    @property
    def capabilities(self) -> ChannelCapabilities: ...

    async def verify_inbound_authenticity(
        self,
        headers: dict[str, str],
        raw_body: bytes,
        account_credentials: ChannelAccountCredentials,
    ) -> bool: ...

    async def sync_inbound(
        self,
        account_credentials: ChannelAccountCredentials,
        cursor: SyncCursorState,
        attachment_storage: AttachmentStoragePort,
        *,
        batch_limit: int = 50,
    ) -> InboundSyncResult:
        """Incrementally pull and normalize new inbound messages using cursor state."""
        ...

    async def normalize_inbound(
        self,
        payload: RawInboundPayload,
        account_credentials: ChannelAccountCredentials,
        attachment_storage: AttachmentStoragePort,
    ) -> list[NormalizedMessage]:
        """Normalize a raw inbound transport payload into NormalizedMessage(s)."""
        ...

    async def send_outbound(
        self,
        command: OutboundDispatchCommand,
        account_credentials: ChannelAccountCredentials,
        attachment_storage: AttachmentStoragePort,
    ) -> OutboundDispatchResult:
        """Format and deliver an outbound message through the channel."""
        ...

    async def track_delivery_status(
        self,
        *,
        external_message_id: str,
        account_credentials: ChannelAccountCredentials,
        payload: RawInboundPayload | None = None,
    ) -> DeliveryStatusEvent | None:
        """Inspect a provider status webhook or query provider delivery status."""
        ...
