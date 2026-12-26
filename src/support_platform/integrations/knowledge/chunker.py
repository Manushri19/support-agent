"""Structure-aware chunker preserving headings, tables, page provenance, and overlap."""

from __future__ import annotations

from pydantic import JsonValue

from support_platform.core.ports.knowledge import ChunkCandidate, ParsedDocument, ParsedSection
from support_platform.shared.errors import DomainValidationError


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


class StructureAwareChunker:
    """Combines/splits ParsedSections respecting headings, tables, chunk_size, and overlap."""

    def __init__(self, *, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size < 100:
            raise DomainValidationError("chunk_size must be at least 100 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise DomainValidationError("chunk_overlap must be >= 0 and < chunk_size.")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk(self, parsed: ParsedDocument) -> list[ChunkCandidate]:
        candidates: list[ChunkCandidate] = []
        buffer_sections: list[ParsedSection] = []
        buffer_headings: list[str] | None = None
        buffer_len = 0

        def _flush_buffer() -> None:
            nonlocal buffer_sections, buffer_headings, buffer_len
            if not buffer_sections:
                return
            combined_text = "\n\n".join(s.text for s in buffer_sections)
            heading_prefix = " > ".join(buffer_headings or [])
            full_text = f"{heading_prefix}\n\n{combined_text}" if heading_prefix else combined_text
            pages = sorted({s.page_number for s in buffer_sections if s.page_number is not None})
            section_types = list(dict.fromkeys(s.section_type for s in buffer_sections))
            has_table = any(s.is_table for s in buffer_sections)

            candidates.extend(
                self._emit_text_with_overlap(
                    start_index=len(candidates),
                    text=full_text,
                    headings=buffer_headings or [],
                    pages=pages,
                    has_table=has_table,
                    section_types=section_types,
                    parser_name=parsed.parser_name,
                    page_count=parsed.page_count,
                )
            )
            buffer_sections = []
            buffer_headings = None
            buffer_len = 0

        for section in parsed.sections:
            if section.is_table:
                _flush_buffer()
                heading_prefix = " > ".join(section.headings)
                table_text = (
                    f"{heading_prefix}\n\n{section.text}" if heading_prefix else section.text
                )
                pages = [section.page_number] if section.page_number is not None else []
                candidates.extend(
                    self._emit_table_chunks(
                        start_index=len(candidates),
                        table_text=table_text,
                        headings=section.headings,
                        pages=pages,
                        parser_name=parsed.parser_name,
                        page_count=parsed.page_count,
                    )
                )
                continue

            if buffer_headings is not None and section.headings != buffer_headings:
                _flush_buffer()

            projected = buffer_len + len(section.text) + (2 if buffer_sections else 0)
            if buffer_sections and projected > self._chunk_size:
                _flush_buffer()

            buffer_headings = list(section.headings)
            buffer_sections.append(section)
            buffer_len = sum(len(s.text) for s in buffer_sections) + 2 * (len(buffer_sections) - 1)

        _flush_buffer()
        return candidates

    def _emit_table_chunks(
        self,
        *,
        start_index: int,
        table_text: str,
        headings: list[str],
        pages: list[int],
        parser_name: str,
        page_count: int | None,
    ) -> list[ChunkCandidate]:
        if len(table_text) <= self._chunk_size:
            return [
                self._make_candidate(
                    index=start_index,
                    content=table_text,
                    headings=headings,
                    pages=pages,
                    has_table=True,
                    section_types=["table"],
                    parser_name=parser_name,
                    page_count=page_count,
                )
            ]

        lines = table_text.splitlines()
        header_lines = lines[:2] if len(lines) >= 2 and "|" in lines[1] else lines[:1]
        header_block = "\n".join(header_lines)
        body_lines = lines[len(header_lines) :]

        results: list[ChunkCandidate] = []
        current_lines = list(header_lines)
        for line in body_lines:
            candidate_block = "\n".join([*current_lines, line])
            if len(candidate_block) > self._chunk_size and len(current_lines) > len(header_lines):
                results.append(
                    self._make_candidate(
                        index=start_index + len(results),
                        content="\n".join(current_lines),
                        headings=headings,
                        pages=pages,
                        has_table=True,
                        section_types=["table"],
                        parser_name=parser_name,
                        page_count=page_count,
                    )
                )
                current_lines = [*header_lines, line]
            else:
                current_lines.append(line)

        if current_lines and "\n".join(current_lines) != header_block:
            results.append(
                self._make_candidate(
                    index=start_index + len(results),
                    content="\n".join(current_lines),
                    headings=headings,
                    pages=pages,
                    has_table=True,
                    section_types=["table"],
                    parser_name=parser_name,
                    page_count=page_count,
                )
            )
        return results

    def _emit_text_with_overlap(
        self,
        *,
        start_index: int,
        text: str,
        headings: list[str],
        pages: list[int],
        has_table: bool,
        section_types: list[str],
        parser_name: str,
        page_count: int | None,
    ) -> list[ChunkCandidate]:
        if len(text) <= self._chunk_size:
            return [
                self._make_candidate(
                    index=start_index,
                    content=text,
                    headings=headings,
                    pages=pages,
                    has_table=has_table,
                    section_types=section_types,
                    parser_name=parser_name,
                    page_count=page_count,
                )
            ]

        step = self._chunk_size - self._chunk_overlap
        results: list[ChunkCandidate] = []
        offset = 0
        while offset < len(text):
            end = min(len(text), offset + self._chunk_size)
            slice_text = text[offset:end].strip()
            if slice_text:
                results.append(
                    self._make_candidate(
                        index=start_index + len(results),
                        content=slice_text,
                        headings=headings,
                        pages=pages,
                        has_table=has_table,
                        section_types=section_types,
                        parser_name=parser_name,
                        page_count=page_count,
                    )
                )
            if end >= len(text):
                break
            offset += step
        return results

    def _make_candidate(
        self,
        *,
        index: int,
        content: str,
        headings: list[str],
        pages: list[int],
        has_table: bool,
        section_types: list[str],
        parser_name: str,
        page_count: int | None,
    ) -> ChunkCandidate:
        metadata: dict[str, JsonValue] = {
            "headings": list(headings),
            "page_numbers": list(pages),
            "has_table": has_table,
            "section_types": list(section_types),
            "parser": parser_name,
            "chunk_size": self._chunk_size,
            "chunk_overlap": self._chunk_overlap,
        }
        if page_count is not None:
            metadata["page_count"] = page_count
        return ChunkCandidate(
            chunk_index=index,
            content=content,
            token_count=_estimate_tokens(content),
            metadata=metadata,
        )
