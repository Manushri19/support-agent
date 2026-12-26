"""IMAP/SMTP implementation of the channel-independent ChannelAdapter port."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from support_platform.core.domain.contracts import (
    ChannelCapabilities,
    NormalizedMessage,
    OutboundDispatchCommand,
    OutboundDispatchResult,
)
from support_platform.core.domain.enums import ChannelType, DeliveryStatus
from support_platform.core.ports.channels import (
    AttachmentStoragePort,
    ChannelAccountCredentials,
    DeliveryStatusEvent,
    InboundSyncResult,
    RawInboundPayload,
    SyncCursorState,
)
from support_platform.integrations.email.imap_client import (
    ImapConfig,
    ImapMailboxClient,
    StdlibImapClient,
)
from support_platform.integrations.email.mime_builder import build_outbound_email_message
from support_platform.integrations.email.mime_parser import parse_mime_to_normalized_message
from support_platform.integrations.email.smtp_client import (
    SmtpConfig,
    SmtpTransport,
    StdlibSmtpClient,
)
from support_platform.shared.errors import DomainValidationError

_EMAIL_CAPABILITIES = ChannelCapabilities(
    channel=ChannelType.EMAIL,
    supports_subject=True,
    supports_rich_text=True,
    supports_attachments=True,
    max_attachment_bytes=25 * 1024 * 1024,
    max_message_chars=None,
    supports_threading=True,
    supports_delivery_receipts=True,
    has_reply_window=False,
)


def _as_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class EmailChannelAdapter:
    """Email channel adapter backed by IMAP (inbound sync) and SMTP (outbound delivery)."""

    def __init__(
        self,
        *,
        imap_client: ImapMailboxClient | None = None,
        smtp_client: SmtpTransport | None = None,
        imap_timeout_seconds: int = 20,
        smtp_timeout_seconds: int = 20,
    ) -> None:
        self._imap_client: ImapMailboxClient = imap_client or StdlibImapClient()
        self._smtp_client: SmtpTransport = smtp_client or StdlibSmtpClient()
        self._imap_timeout_seconds = imap_timeout_seconds
        self._smtp_timeout_seconds = smtp_timeout_seconds

    @property
    def capabilities(self) -> ChannelCapabilities:
        return _EMAIL_CAPABILITIES

    async def verify_inbound_authenticity(
        self,
        headers: dict[str, str],
        raw_body: bytes,
        account_credentials: ChannelAccountCredentials,
    ) -> bool:
        _ = (headers, raw_body, account_credentials)
        return True

    async def sync_inbound(
        self,
        account_credentials: ChannelAccountCredentials,
        cursor: SyncCursorState,
        attachment_storage: AttachmentStoragePort,
        *,
        batch_limit: int = 50,
    ) -> InboundSyncResult:
        secret = account_credentials.secret_payload
        imap_host = secret.get("imap_host")
        username = secret.get("imap_username") or secret.get("username")
        password = secret.get("imap_password") or secret.get("password")
        if not imap_host or not username or not password:
            raise DomainValidationError("Missing IMAP host, username, or password in credentials.")

        config = ImapConfig(
            host=imap_host,
            port=int(secret.get("imap_port", "993")),
            username=username,
            password=password,
            use_ssl=_as_bool(secret.get("imap_use_ssl"), default=True),
            mailbox=cursor.mailbox_name or secret.get("imap_mailbox", "INBOX"),
            timeout_seconds=self._imap_timeout_seconds,
        )

        batch = await self._imap_client.fetch_since_uid(
            config,
            uid_validity=cursor.uid_validity,
            last_uid=cursor.last_uid,
            batch_limit=batch_limit,
        )

        own_email = secret.get("email_address")
        now = datetime.now(UTC)
        normalized_messages: list[NormalizedMessage] = []
        skipped_count = 0

        for raw_item in batch.messages:
            try:
                msg = await parse_mime_to_normalized_message(
                    raw_bytes=raw_item.raw_bytes,
                    tenant_id=account_credentials.tenant_id,
                    channel_account_id=account_credentials.channel_account_id,
                    own_account_email=own_email,
                    received_at=now,
                    attachment_storage=attachment_storage,
                    imap_uid=raw_item.uid,
                )
                normalized_messages.append(msg)
            except DomainValidationError:
                skipped_count += 1

        next_cursor = SyncCursorState(
            mailbox_name=config.mailbox,
            uid_validity=batch.uid_validity,
            last_uid=batch.highest_uid,
            cursor_token=cursor.cursor_token,
        )
        return InboundSyncResult(
            messages=normalized_messages,
            next_cursor=next_cursor,
            skipped_count=skipped_count,
        )

    async def normalize_inbound(
        self,
        payload: RawInboundPayload,
        account_credentials: ChannelAccountCredentials,
        attachment_storage: AttachmentStoragePort,
    ) -> list[NormalizedMessage]:
        own_email = account_credentials.secret_payload.get("email_address")
        msg = await parse_mime_to_normalized_message(
            raw_bytes=payload.body,
            tenant_id=payload.tenant_id,
            channel_account_id=payload.channel_account_id,
            own_account_email=own_email,
            received_at=payload.received_at,
            attachment_storage=attachment_storage,
        )
        return [msg]

    async def send_outbound(
        self,
        command: OutboundDispatchCommand,
        account_credentials: ChannelAccountCredentials,
        attachment_storage: AttachmentStoragePort,
    ) -> OutboundDispatchResult:
        secret = account_credentials.secret_payload
        smtp_host = secret.get("smtp_host")
        from_email = secret.get("email_address") or secret.get("smtp_username")
        if not smtp_host or not from_email:
            raise DomainValidationError("Missing SMTP host or from email address in credentials.")

        config = SmtpConfig(
            host=smtp_host,
            port=int(secret.get("smtp_port", "587")),
            username=secret.get("smtp_username") or secret.get("username"),
            password=secret.get("smtp_password") or secret.get("password"),
            use_ssl=_as_bool(secret.get("smtp_use_ssl"), default=False),
            use_starttls=_as_bool(secret.get("smtp_use_starttls"), default=True),
            timeout_seconds=self._smtp_timeout_seconds,
        )
        email_msg, generated_message_id = await build_outbound_email_message(
            command=command,
            from_email=from_email,
            from_name=secret.get("display_name"),
            attachment_storage=attachment_storage,
        )
        send_result = await self._smtp_client.send(config, email_msg)

        if send_result.accepted:
            return OutboundDispatchResult(
                accepted=True,
                external_message_id=generated_message_id,
                delivery_status=DeliveryStatus.SENT,
                provider_status_code=send_result.status_code,
            )

        return OutboundDispatchResult(
            accepted=False,
            external_message_id=None,
            delivery_status=(
                DeliveryStatus.FAILED_RETRYABLE
                if send_result.retryable
                else DeliveryStatus.FAILED_PERMANENT
            ),
            provider_status_code=send_result.status_code,
            retryable=send_result.retryable,
            error_message=send_result.error_message,
        )

    async def track_delivery_status(
        self,
        *,
        external_message_id: str,
        account_credentials: ChannelAccountCredentials,
        payload: RawInboundPayload | None = None,
    ) -> DeliveryStatusEvent | None:
        if payload is None:
            return None
        parsed = await self.normalize_inbound(
            payload,
            account_credentials,
            attachment_storage=_NoopAttachmentStorage(),
        )
        if not parsed:
            return None
        msg = parsed[0]
        if msg.delivery.channel_attributes.get("suppression_reason") == "delivery_status_report":
            return DeliveryStatusEvent(
                tenant_id=payload.tenant_id,
                channel=ChannelType.EMAIL,
                external_message_id=external_message_id,
                status=DeliveryStatus.FAILED_PERMANENT,
                occurred_at=msg.timestamps.occurred_at,
                error_message="Delivery status bounce report received.",
            )
        return None


class _NoopAttachmentStorage:
    async def put_bytes(self, *, tenant_id: UUID, key: str, data: bytes, mime_type: str) -> str:
        _ = (tenant_id, data, mime_type)
        return key

    async def get_bytes(self, *, tenant_id: UUID, key: str) -> bytes:
        _ = (tenant_id, key)
        return b""

    async def delete_bytes(self, *, tenant_id: UUID, key: str) -> None:
        _ = (tenant_id, key)
