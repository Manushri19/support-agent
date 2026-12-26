"""SMTP outbound client with timeouts, TLS/STARTTLS, and error classification."""

from __future__ import annotations

import asyncio
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SmtpConfig:
    host: str
    port: int
    username: str | None = None
    password: str | None = None
    use_ssl: bool = False
    use_starttls: bool = True
    timeout_seconds: int = 20


@dataclass(frozen=True, slots=True)
class SmtpSendResult:
    accepted: bool
    retryable: bool
    status_code: str | None = None
    error_message: str | None = None


class SmtpTransport(Protocol):
    async def send(self, config: SmtpConfig, message: EmailMessage) -> SmtpSendResult: ...


class StdlibSmtpClient:
    """Async wrapper over stdlib smtplib with explicit timeouts and error classification."""

    async def send(self, config: SmtpConfig, message: EmailMessage) -> SmtpSendResult:
        return await asyncio.to_thread(self._send_sync, config, message)

    def _send_sync(self, config: SmtpConfig, message: EmailMessage) -> SmtpSendResult:
        try:
            smtp: smtplib.SMTP = (
                smtplib.SMTP_SSL(config.host, config.port, timeout=config.timeout_seconds)
                if config.use_ssl
                else smtplib.SMTP(config.host, config.port, timeout=config.timeout_seconds)
            )
            with smtp:
                if config.use_starttls and not config.use_ssl:
                    smtp.starttls()
                if config.username and config.password:
                    smtp.login(config.username, config.password)
                smtp.send_message(message)
            return SmtpSendResult(accepted=True, retryable=False, status_code="250")
        except smtplib.SMTPResponseException as exc:
            code = exc.smtp_code
            err_msg = (
                exc.smtp_error.decode("utf-8", errors="replace")
                if isinstance(exc.smtp_error, bytes)
                else str(exc.smtp_error)
            )
            is_retryable = 400 <= code < 500
            return SmtpSendResult(
                accepted=False,
                retryable=is_retryable,
                status_code=str(code),
                error_message=err_msg,
            )
        except (
            smtplib.SMTPServerDisconnected,
            smtplib.SMTPConnectError,
            TimeoutError,
            OSError,
        ) as exc:
            return SmtpSendResult(
                accepted=False,
                retryable=True,
                status_code=None,
                error_message=str(exc),
            )
        except smtplib.SMTPException as exc:
            return SmtpSendResult(
                accepted=False,
                retryable=False,
                status_code=None,
                error_message=str(exc),
            )
