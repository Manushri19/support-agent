"""RFC 5322 email threading header normalization mapped to channel-agnostic ThreadingMetadata."""

from __future__ import annotations

import hashlib
import re

from support_platform.core.domain.contracts import ThreadingMetadata

_MSG_ID_PATTERN = re.compile(r"<[^<>\s]+>")
_SUBJECT_PREFIX_PATTERN = re.compile(r"^\s*((re|fwd|fw|aw|sv|vs)\s*:\s*)+", re.IGNORECASE)


def normalize_message_id(raw_id: str | None) -> str | None:
    """Normalize an RFC 5322 Message-ID / In-Reply-To token into canonical `<id>` form."""
    if not raw_id:
        return None
    match = _MSG_ID_PATTERN.search(raw_id.strip())
    if match:
        return match.group(0).lower()
    cleaned = raw_id.strip().lower()
    if not cleaned:
        return None
    return f"<{cleaned.strip('<>')}>"


def parse_references(raw_references: str | None) -> list[str]:
    """Extract ordered, normalized Message-IDs from an RFC 5322 References header."""
    if not raw_references:
        return []
    matches = _MSG_ID_PATTERN.findall(raw_references)
    if matches:
        return [m.lower() for m in matches]
    return [
        norm
        for token in raw_references.split()
        if (norm := normalize_message_id(token)) is not None
    ]


def normalize_subject(raw_subject: str | None) -> str | None:
    """Strip common reply/forward prefixes for display and fallback thread grouping."""
    if not raw_subject:
        return None
    cleaned = _SUBJECT_PREFIX_PATTERN.sub("", raw_subject).strip()
    return cleaned or raw_subject.strip() or None


def build_threading_metadata(
    *,
    message_id: str | None,
    in_reply_to: str | None,
    references: list[str],
    subject: str | None,
    sender_email: str,
) -> ThreadingMetadata:
    """Map email-specific headers into channel-agnostic ThreadingMetadata."""
    norm_reply_to = normalize_message_id(in_reply_to)
    parent_id = norm_reply_to or (references[-1] if references else None)
    root_id = references[0] if references else (norm_reply_to or normalize_message_id(message_id))
    topic = normalize_subject(subject)

    if root_id:
        thread_key = f"email-root:{root_id}"
    elif topic:
        digest = hashlib.sha256(f"{sender_email.lower()}:{topic.lower()}".encode()).hexdigest()[:24]
        thread_key = f"email-subj:{digest}"
    else:
        thread_key = f"email-msg:{normalize_message_id(message_id) or 'unthreaded'}"

    return ThreadingMetadata(
        thread_key=thread_key,
        parent_external_message_id=parent_id,
        root_external_message_id=root_id,
        topic=topic,
    )
