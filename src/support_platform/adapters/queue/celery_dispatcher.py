"""Celery task dispatcher adapter implementing IngestionTaskDispatcher."""

from __future__ import annotations

from uuid import UUID

from celery import Celery


class CeleryIngestionDispatcher:
    """Enqueues asynchronous knowledge ingestion tasks onto a Celery broker."""

    def __init__(self, celery_app: Celery) -> None:
        self._celery = celery_app

    def enqueue_ingest(
        self, *, tenant_id: UUID, document_id: UUID, force_reindex: bool = False
    ) -> str:
        async_result = self._celery.send_task(
            "knowledge.ingest_document",
            kwargs={
                "tenant_id": str(tenant_id),
                "document_id": str(document_id),
                "force_reindex": force_reindex,
            },
        )
        return str(async_result.id)
