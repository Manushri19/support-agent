"""Docling-based document parser supporting PDF, DOCX, TXT, Markdown, and HTML."""

from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath
from typing import Any

from pydantic import JsonValue

from support_platform.core.ports.knowledge import ParsedDocument, ParsedSection
from support_platform.shared.errors import DomainValidationError

_SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm"})


class DoclingDocumentParser:
    """Parses PDF, DOCX, Markdown, HTML (via Docling) and TXT into structural sections."""

    def __init__(self, *, converter: Any | None = None) -> None:
        self._converter = converter

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        return self._converter

    def parse(self, *, filename: str, mime_type: str, content_bytes: bytes) -> ParsedDocument:
        if not content_bytes:
            raise DomainValidationError("Document file is empty.")

        ext = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
        if ext not in _SUPPORTED_EXTENSIONS:
            raise DomainValidationError(
                f"Unsupported document format '{ext or mime_type}'. "
                "Supported formats: PDF, DOCX, TXT, Markdown, HTML."
            )

        if ext == ".txt":
            return self._parse_plain_text(content_bytes)

        return self._parse_with_docling(filename=filename, content_bytes=content_bytes)

    def _parse_plain_text(self, content_bytes: bytes) -> ParsedDocument:
        try:
            decoded = content_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DomainValidationError("TXT file must be valid UTF-8 text.") from exc

        blocks = [block.strip() for block in decoded.split("\n\n") if block.strip()]
        if not blocks and decoded.strip():
            blocks = [decoded.strip()]
        sections = [
            ParsedSection(text=block, section_type="paragraph", headings=[], page_number=None)
            for block in blocks
        ]
        if not sections:
            raise DomainValidationError("Document contains no extractable text.")
        return ParsedDocument(sections=sections, parser_name="text_utf8", page_count=None)

    def _parse_with_docling(self, *, filename: str, content_bytes: bytes) -> ParsedDocument:
        from docling.datamodel.base_models import DocumentStream
        from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
        from docling_core.types.doc.document import TableItem
        from docling_core.types.doc.labels import DocItemLabel

        converter = self._get_converter()
        stream = DocumentStream(name=filename, stream=BytesIO(content_bytes))
        try:
            result = converter.convert(stream)
        except Exception as exc:
            ext = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
            if ext == ".pdf":
                return self._parse_pdf_with_pypdfium(filename=filename, content_bytes=content_bytes)
            raise DomainValidationError(f"Docling failed to parse '{filename}': {exc}") from exc

        doc = result.document
        chunker = HierarchicalChunker()
        sections: list[ParsedSection] = []
        pages_seen: set[int] = set()

        for item_chunk in chunker.chunk(doc):
            headings = list(getattr(item_chunk.meta, "headings", None) or [])
            doc_items = list(getattr(item_chunk.meta, "doc_items", None) or [])

            page_number: int | None = None
            is_table = False
            table_markdown_parts: list[str] = []

            for doc_item in doc_items:
                label = getattr(doc_item, "label", None)
                if label == DocItemLabel.TABLE:
                    is_table = True
                    if isinstance(doc_item, TableItem):
                        md = doc_item.export_to_markdown(doc=doc)
                        if md and md.strip():
                            table_markdown_parts.append(md.strip())

                prov_list = getattr(doc_item, "prov", None) or []
                for prov in prov_list:
                    page_no = getattr(prov, "page_no", None)
                    if isinstance(page_no, int):
                        pages_seen.add(page_no)
                        if page_number is None:
                            page_number = page_no

            text = (
                "\n\n".join(table_markdown_parts)
                if is_table and table_markdown_parts
                else (item_chunk.text or "").strip()
            )
            if not text:
                continue

            metadata: dict[str, JsonValue] = {}
            if is_table:
                metadata["table_markdown"] = text

            sections.append(
                ParsedSection(
                    text=text,
                    section_type="table" if is_table else "paragraph",
                    headings=headings,
                    page_number=page_number,
                    is_table=is_table,
                    metadata=metadata,
                )
            )

        if not sections:
            raise DomainValidationError(f"No extractable content found in '{filename}'.")

        doc_pages = getattr(doc, "pages", None)
        page_count = len(doc_pages) if doc_pages else (max(pages_seen) if pages_seen else None)
        return ParsedDocument(sections=sections, parser_name="docling", page_count=page_count)

    def _parse_pdf_with_pypdfium(self, *, filename: str, content_bytes: bytes) -> ParsedDocument:
        """Offline PDF fallback extracting page-level text via pypdfium2."""
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(content_bytes)
        except Exception as exc:
            raise DomainValidationError(f"Failed to parse PDF '{filename}': {exc}") from exc

        sections: list[ParsedSection] = []
        try:
            page_count = len(pdf)
            for page_idx in range(page_count):
                page = pdf[page_idx]
                textpage = page.get_textpage()
                try:
                    page_text = (textpage.get_text_range() or "").strip()
                finally:
                    textpage.close()
                    page.close()
                if not page_text:
                    continue
                for block in [b.strip() for b in page_text.split("\n\n") if b.strip()]:
                    sections.append(
                        ParsedSection(
                            text=block,
                            section_type="paragraph",
                            headings=[],
                            page_number=page_idx + 1,
                        )
                    )
        finally:
            pdf.close()

        if not sections:
            raise DomainValidationError(f"No extractable text found in PDF '{filename}'.")
        return ParsedDocument(
            sections=sections,
            parser_name="docling_pypdfium_fallback",
            page_count=page_count,
        )
