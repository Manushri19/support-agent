"""Local filesystem AttachmentStoragePort with strict tenant-prefix path isolation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID

from support_platform.shared.errors import DomainValidationError, ResourceNotFoundError


class LocalAttachmentStorage:
    """Stores tenant-scoped attachments and documents under a local root directory."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir).resolve()

    def _resolve_tenant_path(self, *, tenant_id: UUID, key: str) -> Path:
        normalized_key = key.lstrip("/\\").replace("\\", "/")
        expected_prefix = f"tenants/{tenant_id}/"
        if not normalized_key.startswith(expected_prefix):
            raise DomainValidationError("Storage key must be prefixed with tenant scope.")
        target = (self._root / normalized_key).resolve()
        tenant_root = (self._root / "tenants" / str(tenant_id)).resolve()
        if not target.is_relative_to(tenant_root):
            raise DomainValidationError("Invalid storage key path traversal attempt.")
        return target

    async def put_bytes(self, *, tenant_id: UUID, key: str, data: bytes, mime_type: str) -> str:
        _ = mime_type
        target = self._resolve_tenant_path(tenant_id=tenant_id, key=key)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)
        return key.lstrip("/\\").replace("\\", "/")

    async def get_bytes(self, *, tenant_id: UUID, key: str) -> bytes:
        target = self._resolve_tenant_path(tenant_id=tenant_id, key=key)

        def _read() -> bytes:
            if not target.is_file():
                raise ResourceNotFoundError(f"Stored attachment '{key}' not found.")
            return target.read_bytes()

        return await asyncio.to_thread(_read)

    async def delete_bytes(self, *, tenant_id: UUID, key: str) -> None:
        target = self._resolve_tenant_path(tenant_id=tenant_id, key=key)

        def _delete() -> None:
            if target.is_file():
                target.unlink()

        await asyncio.to_thread(_delete)
