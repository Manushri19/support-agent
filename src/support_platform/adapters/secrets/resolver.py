"""Resolves configuration_reference URIs into runtime ChannelAccountCredentials."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import UUID

from support_platform.core.ports.channels import ChannelAccountCredentials
from support_platform.shared.errors import DomainValidationError
from support_platform.shared.security import SecretCipher


def _read_env_or_dotenv(name: str, dotenv_path: Path = Path(".env")) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    if not dotenv_path.is_file():
        return None
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        if key.strip() != name:
            continue
        cleaned = val.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1]
        return cleaned or None
    return None


class EnvAndCipherCredentialResolver:
    """Resolves `env://<VAR_NAME>` or `kms-enc://<CIPHERTEXT>` JSON credential payloads."""

    def __init__(
        self,
        *,
        cipher: SecretCipher | None = None,
        dotenv_path: Path = Path(".env"),
    ) -> None:
        self._cipher = cipher
        self._dotenv_path = dotenv_path

    async def resolve(
        self,
        *,
        tenant_id: UUID,
        channel_account_id: UUID,
        provider: str,
        configuration_reference: str,
    ) -> ChannelAccountCredentials:
        if configuration_reference.startswith("env://"):
            env_name = configuration_reference.removeprefix("env://").strip()
            raw_json = _read_env_or_dotenv(env_name, self._dotenv_path)
            if not raw_json:
                raise DomainValidationError(
                    f"Environment variable '{env_name}' for email credentials is not set."
                )
        elif configuration_reference.startswith("kms-enc://"):
            if self._cipher is None:
                raise DomainValidationError("SecretCipher is required to decrypt kms-enc:// refs.")
            ciphertext = configuration_reference.removeprefix("kms-enc://").strip()
            raw_json = self._cipher.decrypt(ciphertext)
        else:
            raise DomainValidationError(
                f"Unsupported configuration_reference scheme in '{configuration_reference}'."
            )

        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise DomainValidationError("Resolved credential payload must be valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise DomainValidationError("Resolved credential payload must be a JSON object.")

        payload = {str(k): str(v) for k, v in parsed.items() if v is not None}
        return ChannelAccountCredentials(
            channel_account_id=channel_account_id,
            tenant_id=tenant_id,
            provider=provider,
            configuration_reference=configuration_reference,
            secret_payload=payload,
        )
