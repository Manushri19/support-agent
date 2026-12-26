"""Tests for document upload, Docling parsing, chunking, embeddings, versioning, and deletion."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from docx import Document as DocxDocument
from httpx import ASGITransport, AsyncClient
from minio.error import S3Error

from support_platform.adapters.storage.local import LocalAttachmentStorage
from support_platform.adapters.storage.minio import MinioObjectStorage
from support_platform.config.settings import Settings
from support_platform.core.domain.enums import KnowledgeDocumentStatus
from support_platform.core.ports.channels import AttachmentStoragePort
from support_platform.core.ports.knowledge import EmbeddingModelInfo
from support_platform.core.ports.repositories import UnitOfWork
from support_platform.entrypoints.api.app import create_app
from support_platform.entrypoints.api.dependencies import (
    get_attachment_storage,
    get_ingestion_dispatcher,
)
from support_platform.entrypoints.cli import bootstrap_initial_admin
from support_platform.integrations.knowledge.chunker import StructureAwareChunker
from support_platform.integrations.knowledge.docling_parser import DoclingDocumentParser
from support_platform.modules.knowledge.ingestion_service import KnowledgeIngestionService
from support_platform.shared.errors import (
    DomainValidationError,
    ExternalTransientError,
    ResourceNotFoundError,
)


class RecordingTaskDispatcher:
    """In-memory IngestionTaskDispatcher recording enqueued jobs for async tests."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[UUID, UUID, bool]] = []

    def enqueue_ingest(
        self, *, tenant_id: UUID, document_id: UUID, force_reindex: bool = False
    ) -> str:
        self.enqueued.append((tenant_id, document_id, force_reindex))
        return f"task-{len(self.enqueued)}"


class DeterministicEmbeddingProvider:
    """Deterministic configurable embedding provider for pipeline tests."""

    def __init__(
        self,
        *,
        model_name: str = "openai/BAAI/bge-small-en-v1.5",
        dimensions: int = 384,
        version: str = "bge-small-en-v1.5-v1",
        fail_first_n: int = 0,
    ) -> None:
        self._info = EmbeddingModelInfo(
            model_name=model_name,
            dimension=dimensions,
            version=version,
        )
        self._fail_remaining = fail_first_n
        self.calls: int = 0

    @property
    def dimensions(self) -> int:
        return self._info.dimension

    @property
    def model_info(self) -> EmbeddingModelInfo:
        return self._info

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            raise ExternalTransientError("Temporary embedding API outage")
        return [[float((idx + 1) % 7) * 0.01] * self._info.dimension for idx, _ in enumerate(texts)]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


def _make_minimal_pdf(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def _make_docx_bytes(heading: str, paragraph: str) -> bytes:
    doc = DocxDocument()
    doc.add_heading(heading, level=1)
    doc.add_paragraph(paragraph)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "SLA"
    table.cell(1, 0).text = "Pro"
    table.cell(1, 1).text = "4 hours"
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_docling_parser_and_structure_aware_chunker_preserve_metadata() -> None:
    """Verify PDF, DOCX, TXT, Markdown, HTML parsing and structure-aware chunk metadata."""
    parser = DoclingDocumentParser()
    chunker = StructureAwareChunker(chunk_size=140, chunk_overlap=25)

    # Markdown with heading + table
    md_bytes = (
        b"# Refund Policy\n\n"
        b"Customers may request a full refund within 30 days of purchase.\n\n"
        b"| Plan | Window |\n|---|---|\n| Starter | 14 days |\n| Pro | 30 days |\n"
    )
    parsed_md = parser.parse(
        filename="policy.md", mime_type="text/markdown", content_bytes=md_bytes
    )
    md_chunks = chunker.chunk(parsed_md)
    assert len(md_chunks) >= 2
    assert any(c.metadata["headings"] == ["Refund Policy"] for c in md_chunks)
    assert any(c.metadata["has_table"] is True for c in md_chunks)

    # HTML
    html_bytes = (
        b"<html><body><h1>Billing FAQ</h1><p>Invoices are emailed monthly.</p></body></html>"
    )
    parsed_html = parser.parse(filename="faq.html", mime_type="text/html", content_bytes=html_bytes)
    html_chunks = chunker.chunk(parsed_html)
    assert any("Billing FAQ" in str(c.metadata["headings"]) for c in html_chunks)
    assert any("Invoices are emailed monthly." in c.content for c in html_chunks)

    # TXT
    txt_bytes = b"First paragraph of support guidelines.\n\n" + (b"Word " * 60)
    parsed_txt = parser.parse(filename="guide.txt", mime_type="text/plain", content_bytes=txt_bytes)
    txt_chunks = chunker.chunk(parsed_txt)
    assert len(txt_chunks) >= 2
    assert txt_chunks[0].metadata["chunk_overlap"] == 25

    # DOCX
    docx_bytes = _make_docx_bytes("Support Tiers", "Enterprise customers receive 24/7 coverage.")
    parsed_docx = parser.parse(
        filename="tiers.docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        content_bytes=docx_bytes,
    )
    docx_chunks = chunker.chunk(parsed_docx)
    assert any("Enterprise customers receive 24/7 coverage." in c.content for c in docx_chunks)
    assert any(c.metadata["has_table"] is True for c in docx_chunks)

    # PDF with page provenance
    pdf_bytes = _make_minimal_pdf("Warranty coverage lasts twenty four months.")
    parsed_pdf = parser.parse(
        filename="warranty.pdf", mime_type="application/pdf", content_bytes=pdf_bytes
    )
    pdf_chunks = chunker.chunk(parsed_pdf)
    assert len(pdf_chunks) >= 1
    assert any("Warranty" in c.content for c in pdf_chunks)
    assert any(1 in list(c.metadata["page_numbers"]) for c in pdf_chunks)  # type: ignore[union-attr]


def test_minio_object_storage_tenant_isolation_and_crud() -> None:
    """Verify MinioObjectStorage enforces tenant prefixes and calls MinIO put/get/remove."""

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def close(self) -> None:
            pass

        def release_conn(self) -> None:
            pass

    class _FakeMinioClient:
        def __init__(self) -> None:
            self.buckets: set[str] = set()
            self.objects: dict[tuple[str, str], bytes] = {}

        def bucket_exists(self, bucket: str) -> bool:
            return bucket in self.buckets

        def make_bucket(self, bucket: str) -> None:
            self.buckets.add(bucket)

        def put_object(
            self,
            *,
            bucket_name: str,
            object_name: str,
            data: BytesIO,
            length: int,
            content_type: str,
        ) -> None:
            _ = (length, content_type)
            self.objects[(bucket_name, object_name)] = data.read()

        def get_object(self, *, bucket_name: str, object_name: str) -> _FakeResp:
            if (bucket_name, object_name) not in self.objects:
                raise S3Error(
                    code="NoSuchKey",
                    message="Missing",
                    resource="",
                    request_id="",
                    host_id="",
                    response=None,  # type: ignore[arg-type]
                )
            return _FakeResp(self.objects[(bucket_name, object_name)])

        def remove_object(self, *, bucket_name: str, object_name: str) -> None:
            self.objects.pop((bucket_name, object_name), None)

    storage = MinioObjectStorage(
        endpoint="localhost:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
        bucket="support-platform",
        secure=False,
    )
    fake_client = _FakeMinioClient()
    storage._client = fake_client  # type: ignore[assignment]

    import asyncio

    t_a = uuid4()
    t_b = uuid4()
    key_a = f"tenants/{t_a}/knowledge/doc.md"

    async def _run() -> None:
        await storage.put_bytes(
            tenant_id=t_a, key=key_a, data=b"hello minio", mime_type="text/markdown"
        )
        assert await storage.get_bytes(tenant_id=t_a, key=key_a) == b"hello minio"
        with pytest.raises(DomainValidationError):
            await storage.get_bytes(tenant_id=t_b, key=key_a)
        with pytest.raises(DomainValidationError):
            await storage.put_bytes(
                tenant_id=t_a,
                key=f"tenants/{t_a}/../escape.md",
                data=b"bad",
                mime_type="text/plain",
            )
        await storage.delete_bytes(tenant_id=t_a, key=key_a)
        with pytest.raises(ResourceNotFoundError):
            await storage.get_bytes(tenant_id=t_a, key=key_a)

    asyncio.run(_run())


async def test_knowledge_pipeline_end_to_end(
    tmp_path: Path,
    migrated_db_url: str,
    uow_factory: Callable[[], UnitOfWork],
) -> None:
    """Verify upload, validation, duplicates, ingestion, reindex, versioning, delete, isolation."""
    tenant_a, _, _ = await bootstrap_initial_admin(
        database_url=migrated_db_url,
        tenant_name="Knowledge A",
        tenant_slug="know-a",
        admin_email="admin@know-a.local",
        admin_password="PasswordA!123",
    )
    _tenant_b, _, _ = await bootstrap_initial_admin(
        database_url=migrated_db_url,
        tenant_name="Knowledge B",
        tenant_slug="know-b",
        admin_email="admin@know-b.local",
        admin_password="PasswordB!123",
    )

    storage: AttachmentStoragePort = LocalAttachmentStorage(tmp_path / "minio-sim")
    dispatcher = RecordingTaskDispatcher()

    settings = Settings(
        database_url=migrated_db_url,
        log_format="console",
        cookie_secure=True,
        storage_backend="local",
        storage_local_root=str(tmp_path / "minio-sim"),
    )
    app = create_app(settings)
    app.dependency_overrides[get_attachment_storage] = lambda: storage
    app.dependency_overrides[get_ingestion_dispatcher] = lambda: dispatcher

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with (
            AsyncClient(transport=transport, base_url="https://testserver") as client_a,
            AsyncClient(transport=transport, base_url="https://testserver") as client_b,
        ):
            await client_a.post(
                "/api/v1/auth/login",
                json={"email": "admin@know-a.local", "password": "PasswordA!123"},
            )
            csrf_a = client_a.cookies.get("sp_csrf") or ""

            await client_b.post(
                "/api/v1/auth/login",
                json={"email": "admin@know-b.local", "password": "PasswordB!123"},
            )
            csrf_b = client_b.cookies.get("sp_csrf") or ""

            # 1. File validation: unsupported extension & empty file rejected (422).
            bad_ext = await client_a.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
                headers={"X-CSRF-Token": csrf_a},
            )
            assert bad_ext.status_code == 422

            empty_file = await client_a.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("empty.txt", b"", "text/plain")},
                headers={"X-CSRF-Token": csrf_a},
            )
            assert empty_file.status_code == 422

            # 2. Valid Markdown upload -> uploaded status + MinIO storage + enqueued task.
            doc_v1_bytes = (
                b"# Shipping SLA\n\nStandard shipping takes 3-5 business days.\n\n"
                b"## Expedited\n\nNext-day delivery is available.\n"
            )
            up_a = await client_a.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("shipping.md", doc_v1_bytes, "text/markdown")},
                data={"title": "Shipping Policy"},
                headers={"X-CSRF-Token": csrf_a},
            )
            assert up_a.status_code == 201
            doc_v1 = up_a.json()
            assert doc_v1["status"] == KnowledgeDocumentStatus.UPLOADED
            assert doc_v1["version"] == 1
            assert len(dispatcher.enqueued) == 1
            doc_v1_id = UUID(doc_v1["id"])

            # 3. Duplicate upload in same tenant -> 409 Conflict.
            dup_a = await client_a.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("shipping-copy.md", doc_v1_bytes, "text/markdown")},
                headers={"X-CSRF-Token": csrf_a},
            )
            assert dup_a.status_code == 409

            # Same content uploaded by Tenant B succeeds (tenant-isolated deduplication).
            up_b = await client_b.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("shipping.md", doc_v1_bytes, "text/markdown")},
                headers={"X-CSRF-Token": csrf_b},
            )
            assert up_b.status_code == 201

            # 4. Ingestion failure on transient embedding error -> failed, then retry succeeds.
            flaky_embedder = DeterministicEmbeddingProvider(
                model_name="openai/BAAI/bge-small-en-v1.5",
                dimensions=384,
                version="bge-small-en-v1.5-v1",
                fail_first_n=1,
            )
            ingestor = KnowledgeIngestionService(
                uow_factory,
                storage=storage,
                parser=DoclingDocumentParser(),
                chunker=StructureAwareChunker(chunk_size=120, chunk_overlap=20),
                embedding_provider=flaky_embedder,
                expected_index_dimension=384,
            )
            with pytest.raises(ExternalTransientError):
                await ingestor.ingest_document(tenant_id=tenant_a.id, document_id=doc_v1_id)

            failed_resp = await client_a.get(f"/api/v1/knowledge/documents/{doc_v1_id}")
            assert failed_resp.status_code == 200
            assert failed_resp.json()["status"] == KnowledgeDocumentStatus.FAILED
            assert "Temporary embedding API outage" in (failed_resp.json()["error_message"] or "")

            # Retry succeeds and indexes chunks with embedding model metadata.
            outcome = await ingestor.ingest_document(tenant_id=tenant_a.id, document_id=doc_v1_id)
            assert outcome.status == KnowledgeDocumentStatus.INDEXED
            assert outcome.chunk_count >= 1

            # Idempotent retry without force_reindex skips cleanly without duplicating chunks.
            skipped_outcome = await ingestor.ingest_document(
                tenant_id=tenant_a.id, document_id=doc_v1_id
            )
            assert skipped_outcome.skipped is True

            chunks_resp = await client_a.get(f"/api/v1/knowledge/documents/{doc_v1_id}/chunks")
            assert chunks_resp.status_code == 200
            chunks_data = chunks_resp.json()
            assert len(chunks_data) == outcome.chunk_count
            assert chunks_data[0]["embedding_model"] == "openai/BAAI/bge-small-en-v1.5"
            assert chunks_data[0]["embedding_dimension"] == 384
            assert chunks_data[0]["embedding_version"] == "bge-small-en-v1.5-v1"
            assert "headings" in chunks_data[0]["metadata"]

            # 5. Incompatible embedding dimension is blocked before writing into index.
            bad_dim_ingestor = KnowledgeIngestionService(
                uow_factory,
                storage=storage,
                parser=DoclingDocumentParser(),
                chunker=StructureAwareChunker(chunk_size=120, chunk_overlap=20),
                embedding_provider=DeterministicEmbeddingProvider(
                    model_name="other/small-768",
                    dimensions=768,
                    version="v1",
                ),
                expected_index_dimension=384,
            )
            with pytest.raises(DomainValidationError, match="Incompatible embedding dimension"):
                await bad_dim_ingestor.ingest_document(
                    tenant_id=tenant_a.id, document_id=doc_v1_id, force_reindex=True
                )

            # 6. Re-index endpoint + updated embedding version.
            reindex_resp = await client_a.post(
                f"/api/v1/knowledge/documents/{doc_v1_id}/reindex",
                headers={"X-CSRF-Token": csrf_a},
            )
            assert reindex_resp.status_code == 202
            assert reindex_resp.json()["status"] == KnowledgeDocumentStatus.UPLOADED

            v2_embed_ingestor = KnowledgeIngestionService(
                uow_factory,
                storage=storage,
                parser=DoclingDocumentParser(),
                chunker=StructureAwareChunker(chunk_size=120, chunk_overlap=20),
                embedding_provider=DeterministicEmbeddingProvider(
                    model_name="openai/BAAI/bge-small-en-v1.5",
                    dimensions=384,
                    version="bge-small-en-v1.5-v2",
                ),
                expected_index_dimension=384,
            )
            reindexed = await v2_embed_ingestor.ingest_document(
                tenant_id=tenant_a.id, document_id=doc_v1_id, force_reindex=True
            )
            assert reindexed.status == KnowledgeDocumentStatus.INDEXED
            doc_after_reindex = (
                await client_a.get(f"/api/v1/knowledge/documents/{doc_v1_id}")
            ).json()
            assert doc_after_reindex["embedding_version"] == "bge-small-en-v1.5-v2"

            # 7. Versioning: upload v2 replacing v1, ingest v2 -> cleans up v1 chunks!
            doc_v2_bytes = b"# Shipping SLA v2\n\nStandard shipping now takes 2-3 business days.\n"
            up_v2 = await client_a.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("shipping-v2.md", doc_v2_bytes, "text/markdown")},
                data={"title": "Shipping Policy v2", "replaces_document_id": str(doc_v1_id)},
                headers={"X-CSRF-Token": csrf_a},
            )
            assert up_v2.status_code == 201
            doc_v2 = up_v2.json()
            assert doc_v2["version"] == 2
            assert doc_v2["parent_document_id"] == str(doc_v1_id)
            doc_v2_id = UUID(doc_v2["id"])

            await v2_embed_ingestor.ingest_document(tenant_id=tenant_a.id, document_id=doc_v2_id)
            assert (
                await client_a.get(f"/api/v1/knowledge/documents/{doc_v1_id}/chunks")
            ).json() == []
            assert (
                len((await client_a.get(f"/api/v1/knowledge/documents/{doc_v2_id}/chunks")).json())
                >= 1
            )

            # 8. Cross-tenant isolation: Tenant B cannot access Tenant A docs or chunks.
            assert (
                await client_b.get(f"/api/v1/knowledge/documents/{doc_v2_id}")
            ).status_code == 404
            assert (
                await client_b.get(f"/api/v1/knowledge/documents/{doc_v2_id}/chunks")
            ).status_code == 404
            assert (
                await client_b.post(
                    f"/api/v1/knowledge/documents/{doc_v2_id}/reindex",
                    headers={"X-CSRF-Token": csrf_b},
                )
            ).status_code == 404
            assert (
                await client_b.delete(
                    f"/api/v1/knowledge/documents/{doc_v2_id}",
                    headers={"X-CSRF-Token": csrf_b},
                )
            ).status_code == 404

            # 9. Deletion propagation: DELETE marks deleted, purges chunks, removes object.
            async with uow_factory() as uow:
                doc_v2_record = await uow.knowledge.get_document(
                    tenant_id=tenant_a.id, document_id=doc_v2_id
                )
                assert doc_v2_record is not None
                v2_storage_key = doc_v2_record.storage_key

            del_resp = await client_a.delete(
                f"/api/v1/knowledge/documents/{doc_v2_id}",
                headers={"X-CSRF-Token": csrf_a},
            )
            assert del_resp.status_code == 200
            assert del_resp.json()["status"] == KnowledgeDocumentStatus.DELETED
            assert del_resp.json()["chunk_count"] == 0

            # Object removed from storage and chunks purged from DB.
            with pytest.raises(ResourceNotFoundError):
                await storage.get_bytes(tenant_id=tenant_a.id, key=v2_storage_key)

            # Default list excludes deleted unless include_deleted=true.
            listed_active = (await client_a.get("/api/v1/knowledge/documents")).json()
            assert all(d["id"] != str(doc_v2_id) for d in listed_active)
            listed_all = (
                await client_a.get("/api/v1/knowledge/documents?include_deleted=true")
            ).json()
            assert any(d["id"] == str(doc_v2_id) for d in listed_all)

            # Re-uploading deleted content succeeds with incremented version!
            reup_v2 = await client_a.post(
                "/api/v1/knowledge/documents/upload",
                files={"file": ("shipping-v2.md", doc_v2_bytes, "text/markdown")},
                headers={"X-CSRF-Token": csrf_a},
            )
            assert reup_v2.status_code == 201
            assert reup_v2.json()["version"] == 3
