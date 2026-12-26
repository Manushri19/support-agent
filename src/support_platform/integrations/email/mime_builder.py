"""Builds outbound RFC 5322 EmailMessages with reply threading, HTML, and attachments."""

from __future__ import annotations

from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid

from support_platform.core.domain.contracts import OutboundDispatchCommand
from support_platform.core.ports.channels import AttachmentStoragePort
from support_platform.integrations.email.threading import normalize_message_id


async def build_outbound_email_message(
    *,
    command: OutboundDispatchCommand,
    from_email: str,
    from_name: str | None,
    attachment_storage: AttachmentStoragePort,
) -> tuple[EmailMessage, str]:
    """Build an RFC 5322 EmailMessage and return `(message, generated_message_id)`."""
    msg = EmailMessage()
    domain = from_email.split("@", 1)[1] if "@" in from_email else "localhost"
    message_id = make_msgid(domain=domain)

    msg["Message-ID"] = message_id
    msg["Date"] = formatdate(usegmt=True)
    msg["From"] = formataddr((from_name or "", from_email)) if from_name else from_email

    to_header = (
        formataddr((command.recipient.display_name or "", command.recipient.identifier))
        if command.recipient.display_name
        else command.recipient.identifier
    )
    msg["To"] = to_header

    if command.cc_recipients:
        msg["Cc"] = ", ".join(
            formataddr((p.display_name or "", p.identifier)) if p.display_name else p.identifier
            for p in command.cc_recipients
        )

    subject = (
        command.subject
        or (command.threading.topic if command.threading else None)
        or "Support Update"
    )
    if (
        command.threading
        and command.threading.parent_external_message_id
        and not subject.lower().startswith("re:")
    ):
        subject = f"Re: {subject}"
    msg["Subject"] = subject

    if command.threading:
        parent_id = normalize_message_id(command.threading.parent_external_message_id)
        root_id = normalize_message_id(command.threading.root_external_message_id)
        if parent_id:
            msg["In-Reply-To"] = parent_id
        refs = [r for r in (root_id, parent_id) if r]
        dedup_refs = list(dict.fromkeys(refs))
        if dedup_refs:
            msg["References"] = " ".join(dedup_refs)

    msg.set_content(command.body_text)
    if command.body_html:
        msg.add_alternative(command.body_html, subtype="html")

    for att in command.attachments:
        data = await attachment_storage.get_bytes(tenant_id=command.tenant_id, key=att.storage_key)
        maintype, _, subtype = att.mime_type.partition("/")
        msg.add_attachment(
            data,
            maintype=maintype or "application",
            subtype=subtype or "octet-stream",
            filename=att.filename,
        )

    return msg, message_id.lower()
