"""MinIO (S3-compatible) object storage adapter with strict tenant-prefix isolation."""

from __future__ import annotations

import asyncio
from io import BytesIO
from uuid import UUID

from minio import Minio
from minio.error import S3Error

from support_platform.shared.errors import (
    DomainValidationError,
    ExternalTransientError,
    ResourceNotFoundError,
)


class MinioObjectStorage:
    """Stores, retrieves, and deletes tenant-scoped objects in MinIO."""

    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool = False,
    ) -> None:
        self._bucket = bucket
        self._client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )
        self._bucket_checked = False

    def _validate_tenant_key(self, *, tenant_id: UUID, key: str) -> str:
        normalized = key.lstrip("/\\").replace("\\", "/")
        expected_prefix = f"tenants/{tenant_id}/"
        if not normalized.startswith(expected_prefix) or ".." in normalized.split("/"):
            raise DomainValidationError("Storage key must be strictly scoped to tenant prefix.")
        return normalized

    def _ensure_bucket_sync(self) -> None:
        if self._bucket_checked:
            return
        if not self._client.bucket_exists(self._bucket):
            self._client.make_bucket(self._bucket)
        self._bucket_checked = True

    async def put_bytes(self, *, tenant_id: UUID, key: str, data: bytes, mime_type: str) -> str:
        object_key = self._validate_tenant_key(tenant_id=tenant_id, key=key)

        def _put() -> None:
            self._ensure_bucket_sync()
            self._client.put_object(
                bucket_name=self._bucket,
                object_name=object_key,
                data=BytesIO(data),
                length=len(data),
                content_type=mime_type,
            )

        try:
            await asyncio.to_thread(_put)
        except S3Error as exc:
            raise ExternalTransientError(f"MinIO put_object failed: {exc.code}") from exc
        return object_key

    async def get_bytes(self, *, tenant_id: UUID, key: str) -> bytes:
        object_key = self._validate_tenant_key(tenant_id=tenant_id, key=key)

        def _get() -> bytes:
            response = self._client.get_object(bucket_name=self._bucket, object_name=object_key)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()

        try:
            return await asyncio.to_thread(_get)
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchBucket"):
                raise ResourceNotFoundError(f"Object '{object_key}' not found in MinIO.") from exc
            raise ExternalTransientError(f"MinIO get_object failed: {exc.code}") from exc

    async def delete_bytes(self, *, tenant_id: UUID, key: str) -> None:
        object_key = self._validate_tenant_key(tenant_id=tenant_id, key=key)

        def _delete() -> None:
            self._client.remove_object(bucket_name=self._bucket, object_name=object_key)

        try:
            await asyncio.to_thread(_delete)
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchBucket"):
                return
            raise ExternalTransientError(f"MinIO remove_object failed: {exc.code}") from exc
