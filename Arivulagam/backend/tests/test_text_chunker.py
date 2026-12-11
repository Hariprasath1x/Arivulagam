"""Unit tests for TextChunker."""

from __future__ import annotations

from app.schemas.documents import ExtractedDocument, ExtractedSegment
from app.services.text_chunker import TextChunker


def _make_doc(
    *,
    doc_id: str = "doc_1234",
    filename: str = "sample.txt",
    fmt: str = "txt",
    segments: list[ExtractedSegment],
) -> ExtractedDocument:
    combined = "\n\n".join(s.text for s in segments)
    return ExtractedDocument(
        document_id=doc_id,
        filename=filename,
        format=fmt,
        file_size_bytes=len(combined.encode("utf-8")),
        content_hash="abcd" * 16,
        segments=segments,
        page_count=len(segments) if fmt == "pdf" else None,
        character_count=len(combined),
        word_count=len(combined.split()),
    )


def test_short_document_produces_single_chunk() -> None:
    chunker = TextChunker(chunk_size_tokens=700, chunk_overlap_tokens=100)
    doc = _make_doc(
        segments=[ExtractedSegment(text="Short passage about local RAG.", page_number=None)]
    )

    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].document_id == "doc_1234"
    assert chunks[0].filename == "sample.txt"
    assert chunks[0].page_number is None
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_id == "doc_1234_chunk_0000"
    assert chunks[0].text == "Short passage about local RAG."


def test_large_document_splits_with_token_limit_and_overlap() -> None:
    chunker = TextChunker(chunk_size_tokens=100, chunk_overlap_tokens=20)
    # ~400+ tokens across distinct numbered tokens so overlap is verifiable.
    words = [f"token{i:03d}" for i in range(250)]
    doc = _make_doc(segments=[ExtractedSegment(text=" ".join(words), page_number=None)])

    chunks = chunker.chunk_document(doc)

    assert len(chunks) > 2
    assert all(chunk.token_count <= 100 for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)

    # Verify overlap: words from the tail of chunk 0 appear at the start of chunk 1.
    tail_words = set(chunks[0].text.split()[-10:])
    head_words = set(chunks[1].text.split()[:25])
    assert tail_words & head_words


def test_metadata_and_pdf_page_references_preserved() -> None:
    chunker = TextChunker(chunk_size_tokens=700, chunk_overlap_tokens=100)
    doc = _make_doc(
        doc_id="doc_pdf01",
        filename="report.pdf",
        fmt="pdf",
        segments=[
            ExtractedSegment(text="Introduction on page one.", page_number=1),
            ExtractedSegment(text="Findings on page two.", page_number=2),
        ],
    )

    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_id == "doc_pdf01_chunk_0000"
    assert chunks[1].page_number == 2
    assert chunks[1].chunk_index == 1
    assert chunks[1].chunk_id == "doc_pdf01_chunk_0001"


def test_empty_segments_produce_no_chunks_and_ids_are_consistent() -> None:
    chunker = TextChunker(chunk_size_tokens=700, chunk_overlap_tokens=100)
    empty_doc = _make_doc(segments=[ExtractedSegment(text="   \n\t  ", page_number=None)])
    assert chunker.chunk_document(empty_doc) == []

    doc = _make_doc(
        doc_id="doc_consistent",
        segments=[ExtractedSegment(text="Consistent identifier test.", page_number=None)],
    )
    first_run = chunker.chunk_document(doc)
    second_run = chunker.chunk_document(doc)
    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]
