"""Unit tests for SessionVectorStore using ephemeral in-memory ChromaDB."""

from __future__ import annotations

from app.schemas.documents import ExtractedDocument, ExtractedSegment, TextChunk
from app.services.vector_store import SessionVectorStore


def _make_doc_and_chunks(
    *,
    doc_id: str,
    filename: str,
    fmt: str,
    texts: list[tuple[str, int | None]],
) -> tuple[ExtractedDocument, list[TextChunk], list[list[float]]]:
    combined = "\n\n".join(t for t, _ in texts)
    doc = ExtractedDocument(
        document_id=doc_id,
        filename=filename,
        format=fmt,
        file_size_bytes=len(combined),
        content_hash=doc_id.ljust(64, "0"),
        segments=[ExtractedSegment(text=t, page_number=p) for t, p in texts],
        page_count=len(texts) if fmt == "pdf" else None,
        character_count=len(combined),
        word_count=len(combined.split()),
    )
    chunks: list[TextChunk] = []
    embeddings: list[list[float]] = []
    for idx, (text, page) in enumerate(texts):
        chunks.append(
            TextChunk(
                chunk_id=f"{doc_id}_chunk_{idx:04d}",
                document_id=doc_id,
                filename=filename,
                page_number=page,
                chunk_index=idx,
                text=text,
                token_count=len(text.split()),
            )
        )
        # Distinct unit-ish vectors for simple cosine similarity tests.
        vec = [0.0, 0.0, 0.0, 0.0]
        vec[idx % 4] = 1.0
        embeddings.append(vec)
    return doc, chunks, embeddings


def test_index_multiple_documents_metadata_and_similarity_search() -> None:
    store = SessionVectorStore()

    pdf_doc, pdf_chunks, pdf_embs = _make_doc_and_chunks(
        doc_id="doc_pdf",
        filename="manual.pdf",
        fmt="pdf",
        texts=[("ChromaDB stores vector embeddings.", 1), ("FastAPI handles uploads.", 2)],
    )
    txt_doc, txt_chunks, txt_embs = _make_doc_and_chunks(
        doc_id="doc_txt",
        filename="readme.txt",
        fmt="txt",
        texts=[("Ollama serves nomic-embed-text locally.", None)],
    )

    res1 = store.index_document(pdf_doc, pdf_chunks, pdf_embs)
    res2 = store.index_document(txt_doc, txt_chunks, txt_embs)

    assert res1.indexing_status == "indexed"
    assert res1.chunk_count == 2
    assert res2.indexing_status == "indexed"
    assert res2.chunk_count == 1
    assert store.document_count() == 2
    assert store.chunk_count() == 3

    # Similarity search for vector [0.0, 1.0, 0.0, 0.0] should match page 2 of manual.pdf first.
    matches = store.query([0.0, 1.0, 0.0, 0.0], top_k=2)
    assert len(matches) == 2
    assert matches[0]["filename"] == "manual.pdf"
    assert matches[0]["page_number"] == 2
    assert matches[0]["text"] == "FastAPI handles uploads."

    # Verify TXT chunk preserves None page_number rather than inventing a page number.
    txt_matches = store.query([1.0, 0.0, 0.0, 0.0], top_k=3)
    txt_hit = next(m for m in txt_matches if m["document_id"] == "doc_txt")
    assert txt_hit["page_number"] is None


def test_duplicate_document_handling() -> None:
    store = SessionVectorStore()
    doc, chunks, embs = _make_doc_and_chunks(
        doc_id="doc_dup",
        filename="notes.txt",
        fmt="txt",
        texts=[("Unique notes content.", None)],
    )

    first = store.index_document(doc, chunks, embs)
    second = store.index_document(doc, chunks, embs)

    assert first.indexing_status == "indexed"
    assert second.indexing_status == "already_indexed"
    assert second.chunk_count == 0
    assert store.document_count() == 1
    assert store.chunk_count() == 1


def test_session_reset_removes_all_data() -> None:
    store = SessionVectorStore()
    doc, chunks, embs = _make_doc_and_chunks(
        doc_id="doc_reset",
        filename="guide.docx",
        fmt="docx",
        texts=[("Temporary session content.", None)],
    )
    store.index_document(doc, chunks, embs)
    assert store.document_count() == 1
    assert store.chunk_count() == 1

    cleared_docs, cleared_chunks = store.reset_session()

    assert cleared_docs == 1
    assert cleared_chunks == 1
    assert store.document_count() == 0
    assert store.chunk_count() == 0
    assert store.list_documents() == []
    assert store.query([1.0, 0.0, 0.0, 0.0], top_k=5) == []
