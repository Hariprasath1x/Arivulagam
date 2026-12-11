"""Shared pytest fixtures for synthetic document generation and fakes."""

from __future__ import annotations

from io import BytesIO
from typing import Callable

import docx
import fitz
import pytest


@pytest.fixture
def make_pdf_bytes() -> Callable[[list[str]], bytes]:
    """Build an in-memory PDF with one page per entry in `pages`."""

    def _build(pages: list[str]) -> bytes:
        doc = fitz.open()
        for page_text in pages:
            page = doc.new_page()
            if page_text:
                page.insert_text((72, 72), page_text)
        data = doc.tobytes()
        doc.close()
        return data

    return _build


@pytest.fixture
def make_docx_bytes() -> Callable[[list[str], list[list[str]] | None], bytes]:
    """Build an in-memory DOCX with optional paragraphs and a table."""

    def _build(
        paragraphs: list[str],
        table_rows: list[list[str]] | None = None,
    ) -> bytes:
        document = docx.Document()
        for text in paragraphs:
            document.add_paragraph(text)
        if table_rows:
            cols = max(len(r) for r in table_rows)
            table = document.add_table(rows=len(table_rows), cols=cols)
            for row_idx, row_values in enumerate(table_rows):
                for col_idx, val in enumerate(row_values):
                    table.cell(row_idx, col_idx).text = val
        buffer = BytesIO()
        document.save(buffer)
        return buffer.getvalue()

    return _build
