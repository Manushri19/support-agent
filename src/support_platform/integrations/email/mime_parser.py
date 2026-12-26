"""Safe RFC 822 / MIME parsing, HTML-to-text sanitization, and attachment extraction."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import PurePosixPath
from uuid import UUID, uuid4

from pydantic import JsonValue

from support_platform.core.domain.contracts import (
    AttachmentRef,
    CustomerIdentity,
    DeliveryMetadata,
    MessageTimestamps,
    NormalizedMessage,
    Participant,
)
from support_platform.core.domain.enums import (
    ChannelType,
    DeliveryStatus,
    MessageDirection,
    MessageType,
    ParticipantRole,
)
from support_platform.core.ports.channels import AttachmentStoragePort
from support_platform.integrations.email.auto_reply_guard import evaluate_auto_reply_suppression
from support_platform.integrations.email.threading import (
    build_threading_metadata,
    normalize_message_id,
    parse_references,
)
from support_platform.shared.errors import DomainValidationError

_MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024
_FILENAME_SAFE_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


class _HtmlToTextParser(HTMLParser):
    """Safely extracts readable text from HTML parts while skipping script/style tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lowered = tag.lower()
        if lowered in ("script", "style"):
            self._skip_depth += 1
        elif lowered in ("br", "p", "div", "li", "tr"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif lowered in ("p", "div", "li"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def html_to_plain_text(html_body: str) -> str:
    """Convert an HTML email body to sanitized plain text."""
    parser = _HtmlToTextParser()
    parser.feed(html_body)
    parser.close()
    return parser.get_text()


def _sanitize_filename(raw_name: str | None) -> str:
    base = PurePosixPath((raw_name or "attachment.bin").replace("\\", "/")).name
    cleaned = _FILENAME_SAFE_PATTERN.sub("_", base).strip("._")
    return cleaned[:255] or "attachment.bin"


def _parse_addresses(header_values: list[str]) -> list[tuple[str | None, str]]:
    parsed: list[tuple[str | None, str]] = []
    for display_name, address in getaddresses(header_values):
        cleaned_addr = address.strip().lower()
        if cleaned_addr and "@" in cleaned_addr:
            cleaned_name = display_name.strip() or None
            parsed.append((cleaned_name, cleaned_addr))
    return parsed


def _parse_email_timestamp(raw_date: str | None, fallback: datetime) -> datetime:
    if not raw_date:
        return fallback
    try:
        dt = parsedate_to_datetime(raw_date)
    except (TypeError, ValueError):
        return fallback
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


async def parse_mime_to_normalized_message(
    *,
    raw_bytes: bytes,
    tenant_id: UUID,
    channel_account_id: UUID,
    own_account_email: str | None,
    received_at: datetime,
    attachment_storage: AttachmentStoragePort,
    imap_uid: int | None = None,
) -> NormalizedMessage:
    """Parse raw RFC 822 bytes into a channel-independent NormalizedMessage."""
    parsed_msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    if not isinstance(parsed_msg, EmailMessage):
        raise DomainValidationError("Parsed email is not a valid MIME EmailMessage.")

    from_addrs = _parse_addresses(parsed_msg.get_all("From", []))
    if not from_addrs:
        raise DomainValidationError("Inbound email missing valid From address.")
    sender_name, sender_email = from_addrs[0]

    to_addrs = _parse_addresses(parsed_msg.get_all("To", []))
    cc_addrs = _parse_addresses(parsed_msg.get_all("Cc", []))

    recipients: list[Participant] = [
        Participant(
            role=ParticipantRole.SYSTEM,
            identifier=addr,
            display_name=name,
        )
        for name, addr in (to_addrs + cc_addrs)
    ]
    if not recipients:
        recipients.append(
            Participant(
                role=ParticipantRole.SYSTEM,
                identifier=own_account_email or "support@localhost",
            )
        )

    subject = parsed_msg.get("Subject")
    raw_message_id = parsed_msg.get("Message-ID")
    external_message_id = normalize_message_id(raw_message_id)
    in_reply_to = parsed_msg.get("In-Reply-To")
    references = parse_references(parsed_msg.get("References"))

    threading = build_threading_metadata(
        message_id=external_message_id,
        in_reply_to=in_reply_to,
        references=references,
        subject=subject,
        sender_email=sender_email,
    )

    text_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[AttachmentRef] = []

    for part in parsed_msg.walk():
        if part.is_multipart():
            continue
        disposition = (part.get_content_disposition() or "").lower()
        content_type = part.get_content_type().lower()
        filename = part.get_filename()

        if disposition == "attachment" or (
            filename is not None and content_type not in ("text/plain", "text/html")
        ):
            payload_bytes = part.get_payload(decode=True)
            if not isinstance(payload_bytes, bytes):
                continue
            if len(payload_bytes) > _MAX_ATTACHMENT_BYTES:
                raise DomainValidationError("Email attachment exceeds 25 MB limit.")
            att_id = uuid4()
            safe_name = _sanitize_filename(filename)
            checksum = hashlib.sha256(payload_bytes).hexdigest()
            storage_key = f"tenants/{tenant_id}/attachments/email/{att_id}/{safe_name}"
            stored_key = await attachment_storage.put_bytes(
                tenant_id=tenant_id,
                key=storage_key,
                data=payload_bytes,
                mime_type=content_type,
            )
            attachments.append(
                AttachmentRef(
                    attachment_id=att_id,
                    filename=safe_name,
                    mime_type=content_type,
                    size_bytes=len(payload_bytes),
                    storage_key=stored_key,
                    checksum_sha256=checksum,
                    external_media_id=part.get("Content-ID"),
                )
            )
            continue

        if content_type == "text/plain":
            content = part.get_content()
            if isinstance(content, str):
                text_parts.append(content.strip())
        elif content_type == "text/html":
            content = part.get_content()
            if isinstance(content, str):
                html_parts.append(content.strip())

    plain_body = "\n\n".join(p for p in text_parts if p)
    html_body = "\n\n".join(p for p in html_parts if p)
    if not plain_body and html_body:
        plain_body = html_to_plain_text(html_body)

    suppression = evaluate_auto_reply_suppression(
        parsed_msg,
        sender_email=sender_email,
        own_account_email=own_account_email,
    )

    occurred_at = _parse_email_timestamp(parsed_msg.get("Date"), fallback=received_at)

    channel_attributes: dict[str, JsonValue] = {
        "raw_subject": subject or "",
        "to_addresses": [addr for _, addr in to_addrs],
        "cc_addresses": [addr for _, addr in cc_addrs],
        "reference_ids": list(references),
        "has_html_body": bool(html_body),
        "auto_reply_suppressed": suppression.suppressed,
    }
    if html_body:
        channel_attributes["html_body"] = html_body
    if suppression.reason:
        channel_attributes["suppression_reason"] = suppression.reason
    if imap_uid is not None:
        channel_attributes["imap_uid"] = imap_uid

    message_type = MessageType.SYSTEM_EVENT if suppression.suppressed else MessageType.TEXT

    return NormalizedMessage(
        tenant_id=tenant_id,
        channel=ChannelType.EMAIL,
        channel_account_id=channel_account_id,
        external_message_id=external_message_id,
        direction=MessageDirection.INBOUND,
        message_type=message_type,
        customer_identity=CustomerIdentity(
            channel=ChannelType.EMAIL,
            external_identity=sender_email,
            display_name=sender_name,
            is_verified=False,
        ),
        sender=Participant(
            role=ParticipantRole.CUSTOMER,
            identifier=sender_email,
            display_name=sender_name,
        ),
        recipients=recipients,
        text_content=plain_body,
        attachments=attachments,
        timestamps=MessageTimestamps(
            occurred_at=occurred_at,
            received_at=received_at,
            ingested_at=received_at,
        ),
        threading=threading,
        delivery=DeliveryMetadata(
            status=DeliveryStatus.RECEIVED,
            channel_attributes=channel_attributes,
        ),
    )
