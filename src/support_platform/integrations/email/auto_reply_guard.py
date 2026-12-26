"""Auto-reply, bounce/DSN, no-reply address, and self-loop protection for email."""

from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage

_NO_REPLY_LOCAL_PARTS: tuple[str, ...] = (
    "noreply",
    "no-reply",
    "no_reply",
    "donotreply",
    "do-not-reply",
    "do_not_reply",
    "mailer-daemon",
    "postmaster",
    "bounce",
    "bounces",
    "notifications",
)

_SUPPRESSED_PRECEDENCE = frozenset({"bulk", "junk", "list", "auto_reply"})


@dataclass(frozen=True, slots=True)
class AutoReplyDecision:
    """Indicates whether an inbound email must not trigger automated AI responses."""

    suppressed: bool
    reason: str | None = None


def evaluate_auto_reply_suppression(
    msg: EmailMessage,
    *,
    sender_email: str,
    own_account_email: str | None = None,
) -> AutoReplyDecision:
    """Detect delivery reports, no-reply senders, and auto-reply headers to prevent loops."""
    normalized_sender = sender_email.strip().lower()
    if own_account_email and normalized_sender == own_account_email.strip().lower():
        return AutoReplyDecision(suppressed=True, reason="self_sender_loop")

    content_type = msg.get_content_type().lower()
    if content_type == "multipart/report":
        return AutoReplyDecision(suppressed=True, reason="delivery_status_report")
    if msg.get_content_subtype().lower() == "delivery-status":
        return AutoReplyDecision(suppressed=True, reason="delivery_status_report")

    auto_submitted = (msg.get("Auto-Submitted") or "").strip().lower()
    if auto_submitted and auto_submitted != "no":
        return AutoReplyDecision(suppressed=True, reason=f"auto_submitted:{auto_submitted}")

    precedence = (msg.get("Precedence") or "").strip().lower()
    if precedence in _SUPPRESSED_PRECEDENCE:
        return AutoReplyDecision(suppressed=True, reason=f"precedence:{precedence}")

    for header_name in ("X-Autoreply", "X-Autorespond", "X-Auto-Response-Suppress"):
        header_val = (msg.get(header_name) or "").strip().lower()
        if header_val and header_val not in ("no", "false", "0"):
            return AutoReplyDecision(suppressed=True, reason=f"header:{header_name.lower()}")

    local_part = normalized_sender.split("@", 1)[0]
    if any(
        local_part == prefix or local_part.startswith(f"{prefix}+")
        for prefix in _NO_REPLY_LOCAL_PARTS
    ):
        return AutoReplyDecision(suppressed=True, reason=f"noreply_sender:{local_part}")

    return AutoReplyDecision(suppressed=False, reason=None)
