"""Unit tests for RetrievalService and relevance filtering."""

from __future__ import annotations

from typing import Sequence

import pytest

from app.schemas.documents import ExtractedDocument, ExtractedSegment, TextChunk
from app.services.embedding_service import EmbeddingConnectionError, EmbeddingProvider
from app.services.retriever import (
    RetrievalService,
    RetrievalStoreError,
    RetrievalValidationError,
)
from app.services.vector_store import SessionVectorStore, VectorStoreError


class _KeywordVectorEmbeddingProvider(EmbeddingProvider):
    """Deterministic unit-test embedder separating finance, tech, and cooking topics."""

    model_name = "nomic-embed-text"
    expected_dimensions = 3

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)

    @staticmethod
    def _encode(text: str) -> list[float]:
        lower = text.lower()
        if any(w in lower for w in ("revenue", "established", "budget", "2015")):
            return [1.0, 0.0, 0.0]
        if any(w in lower for w in ("python", "fastapi", "chromadb", "architecture")):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def _seed_store(store: SessionVectorStore, embedder: EmbeddingProvider) -> None:
    pdf_doc = ExtractedDocument(
        document_id="doc_pdf1",
        filename="company_handbook.pdf",
        format="pdf",
        file_size_bytes=200,
        content_hash="a" * 64,
        segments=[
            ExtractedSegment(
                text="Arivulagam was established in 2015.", page_number=2
            )
        ],
        page_count=3,
        character_count=36,
        word_count=5,
    )
    pdf_chunk = TextChunk(
        chunk_id="doc_pdf1_chunk_0000",
        document_id="doc_pdf1",
        filename="company_handbook.pdf",
        page_number=2,
        chunk_index=0,
        text="Arivulagam was established in 2015.",
        token_count=7,
    )
    store.index_document(pdf_doc, [pdf_chunk], embedder.embed_texts([pdf_chunk.text]))

    docx_doc = ExtractedDocument(
        document_id="doc_docx1",
        filename="tech_notes.docx",
        format="docx",
        file_size_bytes=200,
        content_hash="b" * 64,
        segments=[
            ExtractedSegment(
                text="FastAPI and ChromaDB power the local retrieval service.",
                page_number=None,
            )
        ],
        page_count=None,
        character_count=55,
        word_count=8,
    )
    docx_chunk = TextChunk(
        chunk_id="doc_docx1_chunk_0000",
        document_id="doc_docx1",
        filename="tech_notes.docx",
        page_number=None,
        chunk_index=0,
        text="FastAPI and ChromaDB power the local retrieval service.",
        token_count=10,
    )
    store.index_document(
        docx_doc, [docx_chunk], embedder.embed_texts([docx_chunk.text])
    )


def test_retrieve_relevant_passage_and_preserve_metadata() -> None:
    embedder = _KeywordVectorEmbeddingProvider()
    store = SessionVectorStore()
    _seed_store(store, embedder)
    retriever = RetrievalService(
        embedding_service=embedder, vector_store=store, top_k=5, max_cosine_distance=0.3
    )

    result = retriever.retrieve("When was Arivulagam established?")

    assert not result.empty_collection
    assert not result.insufficient_evidence
    assert result.filtered_count == 1
    chunk = result.chunks[0]
    assert chunk.filename == "company_handbook.pdf"
    assert chunk.page_number == 2
    assert chunk.chunk_id == "doc_pdf1_chunk_0000"
    assert chunk.distance < 0.01


def test_reject_irrelevant_passages_below_threshold() -> None:
    embedder = _KeywordVectorEmbeddingProvider()
    store = SessionVectorStore()
    _seed_store(store, embedder)
    retriever = RetrievalService(
        embedding_service=embedder, vector_store=store, top_k=5, max_cosine_distance=0.5
    )

    # Orthogonal cooking vector has cosine distance 1.0 > 0.50 threshold.
    result = retriever.retrieve("How do you bake a sourdough loaf?")

    assert not result.empty_collection
    assert result.insufficient_evidence
    assert result.raw_match_count == 2
    assert result.filtered_count == 0
    assert result.chunks == []


def test_retrieve_across_multiple_documents() -> None:
    embedder = _KeywordVectorEmbeddingProvider()
    store = SessionVectorStore()
    _seed_store(store, embedder)
    retriever = RetrievalService(
        embedding_service=embedder, vector_store=store, top_k=5, max_cosine_distance=1.5
    )

    result = retriever.retrieve("Tell me about ChromaDB architecture")

    assert not result.insufficient_evidence
    filenames = {c.filename for c in result.chunks}
    assert {"company_handbook.pdf", "tech_notes.docx"} <= filenames
    docx_hit = next(c for c in result.chunks if c.filename == "tech_notes.docx")
    assert docx_hit.page_number is None


def test_retrieve_handles_empty_collection_and_invalid_question() -> None:
    embedder = _KeywordVectorEmbeddingProvider()
    store = SessionVectorStore()
    retriever = RetrievalService(embedding_service=embedder, vector_store=store)

    with pytest.raises(RetrievalValidationError):
        retriever.retrieve("   ")

    empty_res = retriever.retrieve("Any question?")
    assert empty_res.empty_collection
    assert empty_res.insufficient_evidence
    assert empty_res.chunks == []


def test_retrieve_propagates_embedding_and_store_failures() -> None:
    class _FailingEmbedder(EmbeddingProvider):
        model_name = "nomic-embed-text"
        expected_dimensions = 3

        def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            raise EmbeddingConnectionError("Ollama down")

        def embed_query(self, query: str) -> list[float]:
            raise EmbeddingConnectionError("Ollama down")

    embedder = _KeywordVectorEmbeddingProvider()
    store = SessionVectorStore()
    _seed_store(store, embedder)

    failing_emb_retriever = RetrievalService(
        embedding_service=_FailingEmbedder(), vector_store=store
    )
    with pytest.raises(EmbeddingConnectionError):
        failing_emb_retriever.retrieve("When was Arivulagam established?")

    class _FailingStore(SessionVectorStore):
        def query(self, query_embedding: list[float], *, top_k: int = 5):
            raise VectorStoreError("ChromaDB failure")

    failing_store = _FailingStore()
    _seed_store(failing_store, embedder)
    failing_store_retriever = RetrievalService(
        embedding_service=embedder, vector_store=failing_store
    )
    with pytest.raises(RetrievalStoreError, match="ChromaDB failure"):
        failing_store_retriever.retrieve("When was Arivulagam established?")
