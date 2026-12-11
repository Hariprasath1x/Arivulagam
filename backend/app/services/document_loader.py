"""Document validation and text extraction for PDF, DOCX, and TXT files."""

from __future__ import annotations

import hashlib
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Sequence

import docx
import fitz  # PyMuPDF
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.schemas.documents import (
    ExtractedDocument,
    ExtractedSegment,
    SupportedFormatInfo,
)

SUPPORTED_FORMATS: list[SupportedFormatInfo] = [
    SupportedFormatInfo(
        extension=".pdf",
        mime_types=["application/pdf"],
        description="Portable Document Format (text-based PDFs; OCR not supported)",
    ),
    SupportedFormatInfo(
        extension=".docx",
        mime_types=[
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ],
        description="Microsoft Word document (paragraphs and tables)",
    ),
    SupportedFormatInfo(
        extension=".txt",
        mime_types=["text/plain"],
        description="Plain text file (UTF-8 and common single-byte text encodings)",
    ),
]

SUPPORTED_EXTENSIONS = {fmt.extension for fmt in SUPPORTED_FORMATS}


class DocumentExtractionError(Exception):
    """Raised when a document fails validation or text extraction."""

    def __init__(
        self,
        message: str,
        *,
        filename: str | None = None,
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.filename = filename
        self.status_code = status_code


class DocumentLoader:
    """Validates and extracts normalized text segments from uploaded documents."""

    def __init__(
        self,
        *,
        max_file_size_bytes: int = 20 * 1024 * 1024,
        max_files_per_upload: int = 10,
    ) -> None:
        self.max_file_size_bytes = max_file_size_bytes
        self.max_files_per_upload = max_files_per_upload

    def load_batch(
        self, files: Sequence[tuple[str, bytes]]
    ) -> list[ExtractedDocument]:
        """Validate and extract all files in an upload batch.

        Fails fast on any invalid or unreadable document so no file is silently skipped.
        """
        if not files:
            raise DocumentExtractionError(
                "No files were provided in the upload request.",
                status_code=400,
            )

        if len(files) > self.max_files_per_upload:
            raise DocumentExtractionError(
                f"Too many files ({len(files)}). Maximum {self.max_files_per_upload} "
                "documents allowed per upload.",
                status_code=400,
            )

        return [self.load_document(filename, content) for filename, content in files]

    def load_document(self, filename: str, content: bytes) -> ExtractedDocument:
        """Validate and extract text from a single document."""
        clean_name = Path(filename).name.strip() if filename else ""
        if not clean_name:
            raise DocumentExtractionError("Uploaded file is missing a valid filename.")

        extension = Path(clean_name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise DocumentExtractionError(
                f"Unsupported file format '{extension or 'none'}' for '{clean_name}'. "
                f"Supported formats: {supported}.",
                filename=clean_name,
                status_code=415,
            )

        file_size = len(content)
        if file_size == 0:
            raise DocumentExtractionError(
                f"File '{clean_name}' is empty (0 bytes).",
                filename=clean_name,
                status_code=400,
            )

        if file_size > self.max_file_size_bytes:
            limit_mb = self.max_file_size_bytes / (1024 * 1024)
            raise DocumentExtractionError(
                f"File '{clean_name}' ({file_size / (1024 * 1024):.2f} MB) exceeds "
                f"the maximum allowed size of {limit_mb:.0f} MB.",
                filename=clean_name,
                status_code=413,
            )

        content_hash = hashlib.sha256(content).hexdigest()
        document_id = f"doc_{content_hash[:16]}"

        if extension == ".pdf":
            segments, page_count = self._extract_pdf(clean_name, content)
        elif extension == ".docx":
            segments, page_count = self._extract_docx(clean_name, content)
        else:
            segments, page_count = self._extract_txt(clean_name, content)

        combined_text = "\n\n".join(seg.text for seg in segments)
        character_count = len(combined_text)
        word_count = len(combined_text.split())

        return ExtractedDocument(
            document_id=document_id,
            filename=clean_name,
            format=extension.lstrip("."),
            file_size_bytes=file_size,
            content_hash=content_hash,
            segments=segments,
            page_count=page_count,
            character_count=character_count,
            word_count=word_count,
        )

    def _extract_pdf(
        self, filename: str, content: bytes
    ) -> tuple[list[ExtractedSegment], int]:
        if b"%PDF-" not in content[:1024]:
            raise DocumentExtractionError(
                f"File '{filename}' has a .pdf extension but is not a valid PDF document.",
                filename=filename,
            )

        try:
            doc = fitz.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise DocumentExtractionError(
                f"Failed to open PDF '{filename}': the file appears corrupted or unreadable.",
                filename=filename,
            ) from exc

        try:
            page_count = len(doc)
            if page_count == 0:
                raise DocumentExtractionError(
                    f"PDF '{filename}' contains zero pages.",
                    filename=filename,
                )

            segments: list[ExtractedSegment] = []
            for page_index in range(page_count):
                page = doc.load_page(page_index)
                raw_text = page.get_text("text") or ""
                cleaned_text = raw_text.strip()
                if cleaned_text:
                    segments.append(
                        ExtractedSegment(
                            text=cleaned_text,
                            page_number=page_index + 1,
                        )
                    )

            if not segments:
                raise DocumentExtractionError(
                    f"PDF '{filename}' has {page_count} page(s) but contains no extractable text. "
                    "Scanned-document OCR is not supported in this version.",
                    filename=filename,
                    status_code=422,
                )

            return segments, page_count
        finally:
            doc.close()

    def _extract_docx(
        self, filename: str, content: bytes
    ) -> tuple[list[ExtractedSegment], None]:
        buffer = BytesIO(content)
        if not zipfile.is_zipfile(buffer):
            raise DocumentExtractionError(
                f"File '{filename}' has a .docx extension but is not a valid DOCX archive.",
                filename=filename,
            )
        buffer.seek(0)

        try:
            document = docx.Document(buffer)
        except Exception as exc:
            raise DocumentExtractionError(
                f"Failed to parse DOCX '{filename}': the file may be corrupted.",
                filename=filename,
            ) from exc

        blocks: list[str] = []
        for child in document.element.body.iterchildren():
            if child.tag.endswith("}p"):
                paragraph_text = Paragraph(child, document).text.strip()
                if paragraph_text:
                    blocks.append(paragraph_text)
            elif child.tag.endswith("}tbl"):
                table_text = self._extract_docx_table(Table(child, document))
                if table_text:
                    blocks.append(table_text)

        full_text = "\n\n".join(blocks).strip()
        if not full_text:
            raise DocumentExtractionError(
                f"DOCX '{filename}' contains no extractable text.",
                filename=filename,
                status_code=422,
            )

        return [ExtractedSegment(text=full_text, page_number=None)], None

    @staticmethod
    def _extract_docx_table(table: Table) -> str:
        rows_text: list[str] = []
        for row in table.rows:
            seen_cells: set[int] = set()
            cell_values: list[str] = []
            for cell in row.cells:
                # Preserve merged cells once per row without duplicating content.
                tc_id = id(cell._tc)
                if tc_id in seen_cells:
                    continue
                seen_cells.add(tc_id)
                cleaned = " ".join(cell.text.split())
                if cleaned:
                    cell_values.append(cleaned)
            if cell_values:
                rows_text.append(" | ".join(cell_values))
        return "\n".join(rows_text)

    def _extract_txt(
        self, filename: str, content: bytes
    ) -> tuple[list[ExtractedSegment], None]:
        if b"\x00" in content:
            raise DocumentExtractionError(
                f"File '{filename}' contains binary null bytes and is not a valid plain-text file.",
                filename=filename,
            )

        decoded_text: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                candidate = content.decode(encoding)
                if self._looks_like_text(candidate):
                    decoded_text = candidate
                    break
            except UnicodeDecodeError:
                continue

        if decoded_text is None:
            raise DocumentExtractionError(
                f"Failed to decode TXT file '{filename}' with supported text encodings.",
                filename=filename,
            )

        normalized = decoded_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            raise DocumentExtractionError(
                f"TXT file '{filename}' is empty or contains only whitespace.",
                filename=filename,
            )

        return [ExtractedSegment(text=normalized, page_number=None)], None

    @staticmethod
    def _looks_like_text(text: str) -> bool:
        if not text:
            return True
        control_chars = sum(
            1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
        )
        return (control_chars / len(text)) < 0.05
