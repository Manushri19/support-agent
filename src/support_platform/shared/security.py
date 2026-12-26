"""Security helpers: Argon2id password hashing, secret cipher, and config ref validation."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken

from support_platform.shared.errors import DomainValidationError

_PASSWORD_HASHER = PasswordHasher()
_CONFIG_REF_PATTERN = re.compile(
    r"^(vault|aws-sm|gcp-sm|azure-kv|env|kms-enc)://[A-Za-z0-9._:/=-]+$"
)


def hash_password(plain_password: str) -> str:
    """Hash a user password using Argon2id; never store plaintext passwords."""
    if len(plain_password) < 8:
        raise DomainValidationError("Password must be at least 8 characters long.")
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return _PASSWORD_HASHER.verify(password_hash, plain_password)
    except VerifyMismatchError:
        return False


def generate_opaque_token(nbytes: int = 32) -> str:
    """Generate a cryptographically random URL-safe opaque token."""
    return secrets.token_urlsafe(nbytes)


def hash_token(raw_token: str) -> str:
    """Return a SHA-256 hex digest for storing session/invitation/CSRF tokens at rest."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def constant_time_compare(a: str, b: str) -> bool:
    """Constant-time string comparison for CSRF and token verification."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def validate_configuration_reference(reference: str) -> str:
    """Ensure external provider configuration references are vault/secret URIs, not raw secrets."""
    cleaned = reference.strip()
    if not _CONFIG_REF_PATTERN.match(cleaned):
        raise DomainValidationError(
            "configuration_reference must be a valid secret/config URI "
            "(e.g. 'vault://...', 'aws-sm://...', 'env://...', or 'kms-enc://...')."
        )
    return cleaned


class SecretCipher:
    """Authenticated symmetric encryption wrapper for sensitive tenant credentials."""

    def __init__(self, key: str | bytes) -> None:
        raw_key = key.encode("utf-8") if isinstance(key, str) else key
        try:
            self._fernet = Fernet(raw_key)
        except Exception as exc:
            raise DomainValidationError("Invalid Fernet encryption key.") from exc

    def encrypt(self, plaintext: str) -> str:
        """Encrypt sensitive text and return an ASCII ciphertext token."""
        if not plaintext:
            raise DomainValidationError("Cannot encrypt empty secret payload.")
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, ciphertext: str) -> str:
        """Decrypt a ciphertext token produced by `encrypt`."""
        try:
            return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except InvalidToken as exc:
            raise DomainValidationError("Encrypted secret could not be decrypted.") from exc
