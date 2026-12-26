"""In-process TCP Fake IMAP4rev1 and Fake SMTP servers for deterministic integration testing."""

from __future__ import annotations

import asyncio
import base64
import contextlib
from dataclasses import dataclass, field


@dataclass
class FakeImapMailboxState:
    uid_validity: int = 100
    messages: dict[int, bytes] = field(default_factory=dict)
    drop_first_select: bool = False
    _dropped_once: bool = False

    def add_message(self, uid: int, raw_bytes: bytes) -> None:
        self.messages[uid] = raw_bytes


class FakeImapServer:
    """Minimal asyncio TCP IMAP4rev1 server supporting UIDVALIDITY, UID SEARCH, and UID FETCH."""

    def __init__(self, state: FakeImapMailboxState) -> None:
        self.state = state
        self._server: asyncio.Server | None = None
        self.port: int = 0

    async def __aenter__(self) -> FakeImapServer:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self

    async def __aexit__(self, *_args: object) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            writer.write(b"* OK FakeIMAP ready\r\n")
            await writer.drain()
            while not reader.at_eof():
                line_bytes = await reader.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
                parts = line.split(" ", 2)
                if len(parts) < 2:
                    continue
                tag, cmd = parts[0], parts[1].upper()
                rest = parts[2] if len(parts) > 2 else ""

                if cmd == "CAPABILITY":
                    writer.write(b"* CAPABILITY IMAP4rev1 UIDPLUS\r\n")
                    writer.write(f"{tag} OK CAPABILITY completed\r\n".encode())
                elif cmd == "LOGIN":
                    writer.write(f"{tag} OK LOGIN completed\r\n".encode())
                elif cmd == "SELECT" or cmd == "EXAMINE":
                    if self.state.drop_first_select and not self.state._dropped_once:
                        self.state._dropped_once = True
                        writer.close()
                        await writer.wait_closed()
                        return
                    uids = sorted(self.state.messages.keys())
                    next_uid = (uids[-1] + 1) if uids else 1
                    writer.write(f"* {len(uids)} EXISTS\r\n".encode())
                    writer.write(
                        f"* OK [UIDVALIDITY {self.state.uid_validity}] UIDs valid\r\n".encode()
                    )
                    writer.write(f"* OK [UIDNEXT {next_uid}] Predicted next UID\r\n".encode())
                    writer.write(f"{tag} OK [READ-ONLY] SELECT completed\r\n".encode())
                elif cmd == "UID":
                    await self._handle_uid_cmd(tag, rest, writer)
                elif cmd == "LOGOUT":
                    writer.write(b"* BYE FakeIMAP logging out\r\n")
                    writer.write(f"{tag} OK LOGOUT completed\r\n".encode())
                    await writer.drain()
                    break
                else:
                    writer.write(f"{tag} OK {cmd} completed\r\n".encode())
                await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _handle_uid_cmd(self, tag: str, rest: str, writer: asyncio.StreamWriter) -> None:
        sub_parts = rest.split(" ", 1)
        sub_cmd = sub_parts[0].upper()
        arg = sub_parts[1] if len(sub_parts) > 1 else ""

        if sub_cmd == "SEARCH":
            uids = sorted(self.state.messages.keys())
            if "UID " in arg.upper():
                range_token = arg.split()[-1]
                start_str, _, _end_str = range_token.partition(":")
                start_uid = int(start_str)
                matched = [u for u in uids if u >= start_uid]
                if not matched and uids:
                    matched = [uids[-1]]
            else:
                matched = uids
            uid_list = " ".join(str(u) for u in matched)
            writer.write(f"* SEARCH {uid_list}\r\n".strip().encode() + b"\r\n")
            writer.write(f"{tag} OK UID SEARCH completed\r\n".encode())
        elif sub_cmd == "FETCH":
            uid_str = arg.split(" ", 1)[0]
            uid = int(uid_str)
            raw = self.state.messages.get(uid)
            if raw is None:
                writer.write(f"{tag} NO Message not found\r\n".encode())
                return
            writer.write(f"* {uid} FETCH (UID {uid} RFC822 {{{len(raw)}}}\r\n".encode())
            writer.write(raw)
            writer.write(b")\r\n")
            writer.write(f"{tag} OK UID FETCH completed\r\n".encode())
        else:
            writer.write(f"{tag} BAD Unsupported UID command\r\n".encode())


@dataclass
class ReceivedSmtpMessage:
    mail_from: str
    rcpt_tos: list[str]
    raw_bytes: bytes


class FakeSmtpServer:
    """Minimal asyncio TCP SMTP server supporting auth, fault injection, and timeout testing."""

    def __init__(
        self,
        *,
        error_code: int | None = None,
        error_message: str = "Simulated SMTP error",
        artificial_delay_seconds: float = 0.0,
    ) -> None:
        self.error_code = error_code
        self.error_message = error_message
        self.artificial_delay_seconds = artificial_delay_seconds
        self.received: list[ReceivedSmtpMessage] = []
        self._server: asyncio.Server | None = None
        self.port: int = 0

    async def __aenter__(self) -> FakeSmtpServer:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self

    async def __aexit__(self, *_args: object) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        mail_from = ""
        rcpt_tos: list[str] = []
        try:
            writer.write(b"220 fake-smtp.local ESMTP\r\n")
            await writer.drain()
            while not reader.at_eof():
                line_bytes = await reader.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
                upper = line.upper()

                if upper.startswith("EHLO") or upper.startswith("HELO"):
                    writer.write(b"250-fake-smtp.local\r\n250 AUTH PLAIN LOGIN\r\n")
                elif upper.startswith("AUTH PLAIN"):
                    if len(line.split(" ", 2)) == 2:
                        writer.write(b"334 \r\n")
                        await writer.drain()
                        await reader.readline()
                    writer.write(b"235 Authentication successful\r\n")
                elif upper.startswith("AUTH LOGIN"):
                    writer.write(f"334 {base64.b64encode(b'Username:').decode()}\r\n".encode())
                    await writer.drain()
                    await reader.readline()
                    writer.write(f"334 {base64.b64encode(b'Password:').decode()}\r\n".encode())
                    await writer.drain()
                    await reader.readline()
                    writer.write(b"235 Authentication successful\r\n")
                elif upper.startswith("MAIL FROM:"):
                    mail_from = line.split(":", 1)[1].strip()
                    writer.write(b"250 OK\r\n")
                elif upper.startswith("RCPT TO:"):
                    rcpt_tos.append(line.split(":", 1)[1].strip())
                    writer.write(b"250 OK\r\n")
                elif upper == "DATA":
                    if self.artificial_delay_seconds > 0:
                        await asyncio.sleep(self.artificial_delay_seconds)
                    if self.error_code is not None:
                        writer.write(f"{self.error_code} {self.error_message}\r\n".encode())
                        await writer.drain()
                        continue
                    writer.write(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                    await writer.drain()
                    data_chunks: list[bytes] = []
                    while True:
                        chunk = await reader.readline()
                        if not chunk or chunk in (b".\r\n", b".\n"):
                            break
                        if chunk.startswith(b".."):
                            chunk = chunk[1:]
                        data_chunks.append(chunk)
                    self.received.append(
                        ReceivedSmtpMessage(
                            mail_from=mail_from,
                            rcpt_tos=list(rcpt_tos),
                            raw_bytes=b"".join(data_chunks),
                        )
                    )
                    writer.write(b"250 Queued as fake-id\r\n")
                elif upper == "QUIT":
                    writer.write(b"221 Bye\r\n")
                    await writer.drain()
                    break
                else:
                    writer.write(b"250 OK\r\n")
                await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
