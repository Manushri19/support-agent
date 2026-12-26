"""Typed exception hierarchy for domain, security, and external adapter failures."""

from __future__ import annotations


class PlatformError(Exception):
    """Base error for all platform exceptions."""

    retryable: bool = False

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DomainValidationError(PlatformError):
    """Raised when a domain invariant or contract rule is violated."""


class AuthenticationError(PlatformError):
    """Raised when credentials or webhook signatures fail verification."""


class AuthorizationError(PlatformError):
    """Raised when an authenticated principal lacks permission for an action."""


class TenantAccessDeniedError(AuthorizationError):
    """Raised on any cross-tenant access violation."""


class ResourceNotFoundError(PlatformError):
    """Raised when a requested resource does not exist within tenant scope."""


class IdempotencyConflictError(PlatformError):
    """Raised when a duplicate idempotent operation conflicts with existing state."""


class DuplicateExternalMessageError(IdempotencyConflictError):
    """Raised when an inbound external message ID already exists for tenant + channel."""


class RateLimitExceededError(PlatformError):
    """Raised when an upstream provider or internal rate limit is hit."""

    retryable = True

    def __init__(self, message: str, *, retry_after_seconds: int = 60) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ExternalTransientError(PlatformError):
    """Raised for transient upstream timeouts or 5xx responses."""

    retryable = True


class ExternalPermanentError(PlatformError):
    """Raised for permanent upstream rejections (e.g. invalid credentials or recipient)."""
