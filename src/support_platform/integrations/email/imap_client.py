"""IMAP mailbox client with UID/UIDVALIDITY incremental sync and reconnect resilience."""

from __future__ import annotations

import asyncio
import contextlib
import imaplib
import re
from dataclasses import dataclass
from typing import Protocol

from support_platform.shared.errors import ExternalTransientError

_UIDVALIDITY_RE = re.compile(rb"UIDVALIDITY\s+(\d+)")
_UID_RESPONSE_RE = re.compile(rb"UID\s+(\d+)")


@dataclass(frozen=True, slots=True)
class ImapConfig:
    host: str
    port: int
    username: str
    password: str
    use_ssl: bool = True
    mailbox: str = "INBOX"
    timeout_seconds: int = 20


@dataclass(frozen=True, slots=True)
class ImapRawMessage:
    uid: int
    raw_bytes: bytes


@dataclass(frozen=True, slots=True)
class ImapFetchBatch:
    uid_validity: int
    messages: list[ImapRawMessage]
    highest_uid: int


class ImapMailboxClient(Protocol):
    async def fetch_since_uid(
        self,
        config: ImapConfig,
        *,
        uid_validity: int | None,
        last_uid: int,
        batch_limit: int,
    ) -> ImapFetchBatch: ...


class StdlibImapClient:
    """Async wrapper over stdlib imaplib supporting reconnects and UID/UIDVALIDITY cursors."""

    async def fetch_since_uid(
        self,
        config: ImapConfig,
        *,
        uid_validity: int | None,
        last_uid: int,
        batch_limit: int,
    ) -> ImapFetchBatch:
        return await asyncio.to_thread(
            self._fetch_sync_with_reconnect,
            config,
            uid_validity,
            last_uid,
            batch_limit,
        )

    def _connect_and_login(self, config: ImapConfig) -> imaplib.IMAP4:
        client: imaplib.IMAP4 = (
            imaplib.IMAP4_SSL(config.host, config.port, timeout=config.timeout_seconds)
            if config.use_ssl
            else imaplib.IMAP4(config.host, config.port, timeout=config.timeout_seconds)
        )
        status, _ = client.login(config.username, config.password)
        if status != "OK":
            raise ExternalTransientError("IMAP login failed.")
        return client

    def _fetch_sync_with_reconnect(
        self,
        config: ImapConfig,
        uid_validity: int | None,
        last_uid: int,
        batch_limit: int,
    ) -> ImapFetchBatch:
        last_exc: Exception | None = None
        for attempt in range(2):
            client: imaplib.IMAP4 | None = None
            try:
                client = self._connect_and_login(config)
                return self._execute_uid_sync(
                    client,
                    mailbox=config.mailbox,
                    known_uid_validity=uid_validity,
                    last_uid=last_uid,
                    batch_limit=batch_limit,
                )
            except (imaplib.IMAP4.abort, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                raise ExternalTransientError(
                    f"IMAP synchronization failed after reconnect: {exc}"
                ) from exc
            except imaplib.IMAP4.error as exc:
                raise ExternalTransientError(f"IMAP protocol error: {exc}") from exc
            finally:
                if client is not None:
                    with contextlib.suppress(Exception):
                        client.logout()
        raise ExternalTransientError(f"IMAP synchronization failed: {last_exc}")

    def _execute_uid_sync(
        self,
        client: imaplib.IMAP4,
        *,
        mailbox: str,
        known_uid_validity: int | None,
        last_uid: int,
        batch_limit: int,
    ) -> ImapFetchBatch:
        status, _ = client.select(mailbox, readonly=True)
        if status != "OK":
            raise ExternalTransientError(f"Unable to select IMAP mailbox '{mailbox}'.")

        server_uid_validity = self._read_uid_validity(client)
        effective_last_uid = (
            0
            if known_uid_validity is None or known_uid_validity != server_uid_validity
            else last_uid
        )

        search_criteria = f"UID {effective_last_uid + 1}:*" if effective_last_uid > 0 else "ALL"
        search_status, search_data = client.uid("SEARCH", None, search_criteria)  # type: ignore[arg-type]
        if search_status != "OK":
            raise ExternalTransientError("IMAP UID SEARCH failed.")

        raw_uids = search_data[0].split() if search_data and search_data[0] else []
        candidate_uids = sorted(
            uid for token in raw_uids if (uid := int(token)) > effective_last_uid
        )[:batch_limit]

        fetched: list[ImapRawMessage] = []
        highest_uid = effective_last_uid
        for uid in candidate_uids:
            fetch_status, msg_data = client.uid("FETCH", str(uid), "(RFC822)")
            if fetch_status != "OK" or not msg_data:
                continue
            raw_bytes = self._extract_rfc822_bytes(msg_data)
            if raw_bytes is None:
                continue
            fetched.append(ImapRawMessage(uid=uid, raw_bytes=raw_bytes))
            highest_uid = max(highest_uid, uid)

        return ImapFetchBatch(
            uid_validity=server_uid_validity,
            messages=fetched,
            highest_uid=highest_uid,
        )

    @staticmethod
    def _read_uid_validity(client: imaplib.IMAP4) -> int:
        resp = client.response("UIDVALIDITY")
        if resp and resp[1] and resp[1][0]:
            val = resp[1][0]
            if isinstance(val, bytes):
                return int(val.decode("ascii"))
            return int(val)
        for item in client.untagged_responses.get("OK", []):
            if isinstance(item, bytes):
                match = _UIDVALIDITY_RE.search(item)
                if match:
                    return int(match.group(1))
        return 1

    @staticmethod
    def _extract_rfc822_bytes(msg_data: list[object]) -> bytes | None:
        for item in msg_data:
            if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                return item[1]
        return None
