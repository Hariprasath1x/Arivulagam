"""Unit tests for DocumentLoader (PDF, DOCX, TXT validation and extraction)."""

from __future__ import annotations

import pytest

from app.services.document_loader import DocumentExtractionError, DocumentLoader


def test_load_valid_pdf_preserves_page_metadata(make_pdf_bytes) -> None:
    loader = DocumentLoader()
    pdf_bytes = make_pdf_bytes(
        [
            "Page one introduces Arivulagam architecture.",
            "",  # Empty page should be tolerated without failing
            "Page three covers vector retrieval.",
        ]
    )

    doc = loader.load_document("architecture.pdf", pdf_bytes)

    assert doc.filename == "architecture.pdf"
    assert doc.format == "pdf"
    assert doc.page_count == 3
    assert len(doc.segments) == 2
    assert doc.segments[0].page_number == 1
    assert "Arivulagam architecture" in doc.segments[0].text
    assert doc.segments[1].page_number == 3
    assert "vector retrieval" in doc.segments[1].text
    assert doc.word_count > 0
    assert doc.character_count > 0


def test_load_valid_docx_extracts_paragraphs_and_tables(make_docx_bytes) -> None:
    loader = DocumentLoader()
    docx_bytes = make_docx_bytes(
        paragraphs=["Project Overview", "Arivulagam supports local embeddings."],
        table_rows=[
            ["Component", "Technology"],
            ["Vector DB", "ChromaDB"],
            ["Embeddings", "nomic-embed-text"],
        ],
    )

    doc = loader.load_document("specs.docx", docx_bytes)

    assert doc.filename == "specs.docx"
    assert doc.format == "docx"
    assert doc.page_count is None
    assert len(doc.segments) == 1
    assert doc.segments[0].page_number is None
    text = doc.segments[0].text
    assert "Project Overview" in text
    assert "Component | Technology" in text
    assert "Vector DB | ChromaDB" in text


def test_load_valid_txt_utf8_and_cp1252() -> None:
    loader = DocumentLoader()

    utf8_doc = loader.load_document(
        "notes.txt", "\ufeffArivulagam supports UTF-8 café naïve.".encode("utf-8")
    )
    assert utf8_doc.format == "txt"
    assert utf8_doc.page_count is None
    assert utf8_doc.segments[0].page_number is None
    assert "café naïve" in utf8_doc.segments[0].text

    cp1252_doc = loader.load_document(
        "legacy.txt", "Smart quotes \x93hello\x94 in legacy text.".encode("latin-1")
    )
    assert "legacy text" in cp1252_doc.segments[0].text


def test_reject_empty_files(make_docx_bytes) -> None:
    loader = DocumentLoader()

    with pytest.raises(DocumentExtractionError, match="empty"):
        loader.load_document("empty.txt", b"")

    with pytest.raises(DocumentExtractionError, match="whitespace"):
        loader.load_document("spaces.txt", b"   \n\t  ")

    empty_docx = make_docx_bytes(paragraphs=[""], table_rows=None)
    with pytest.raises(DocumentExtractionError, match="no extractable text"):
        loader.load_document("empty.docx", empty_docx)


def test_reject_corrupted_and_scanned_pdf(make_pdf_bytes) -> None:
    loader = DocumentLoader()

    with pytest.raises(DocumentExtractionError, match="not a valid PDF"):
        loader.load_document("fake.pdf", b"not actually a pdf")

    with pytest.raises(DocumentExtractionError, match="corrupted"):
        loader.load_document("broken.pdf", b"%PDF-1.4\n%%%%corrupted-body-bytes")

    blank_pdf = make_pdf_bytes(["", "   "])
    with pytest.raises(DocumentExtractionError, match="OCR is not supported"):
        loader.load_document("scanned.pdf", blank_pdf)


def test_reject_unsupported_file_and_binary_txt() -> None:
    loader = DocumentLoader()

    with pytest.raises(DocumentExtractionError) as exc_info:
        loader.load_document("image.png", b"\x89PNG\r\n\x1a\n")
    assert exc_info.value.status_code == 415

    with pytest.raises(DocumentExtractionError, match="binary"):
        loader.load_document("binary.txt", b"hello\x00world")


def test_load_multiple_documents_and_enforce_limits(
    make_pdf_bytes, make_docx_bytes
) -> None:
    loader = DocumentLoader(max_file_size_bytes=1024 * 1024, max_files_per_upload=3)
    files = [
        ("one.pdf", make_pdf_bytes(["First document content."])),
        ("two.docx", make_docx_bytes(["Second document content."], None)),
        ("three.txt", b"Third document content."),
    ]

    docs = loader.load_batch(files)
    assert len(docs) == 3
    assert [d.format for d in docs] == ["pdf", "docx", "txt"]

    with pytest.raises(DocumentExtractionError, match="Too many files"):
        loader.load_batch(files + [("four.txt", b"Fourth document.")])

    # Batch fails fast if any single document is invalid (never silently skipped).
    with pytest.raises(DocumentExtractionError):
        loader.load_batch([("valid.txt", b"ok"), ("bad.exe", b"binary")])
