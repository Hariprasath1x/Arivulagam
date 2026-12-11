"""Unit tests for OllamaEmbeddingService (mocked Ollama client)."""

from __future__ import annotations

import httpx
import ollama
import pytest

from app.services.embedding_service import (
    EmbeddingConnectionError,
    EmbeddingModelError,
    EmbeddingValidationError,
    OllamaEmbeddingService,
)


class _FakeOllamaClient:
    def __init__(self, dims: int = 768) -> None:
        self.dims = dims
        self.calls: list[tuple[str, list[str]]] = []

    def embed(self, *, model: str, input: list[str]) -> dict:
        self.calls.append((model, list(input)))
        return {
            "model": model,
            "embeddings": [[0.1] * self.dims for _ in input],
        }


def test_embed_texts_and_query_success_with_batching() -> None:
    client = _FakeOllamaClient(dims=768)
    service = OllamaEmbeddingService(
        model_name="nomic-embed-text",
        expected_dimensions=768,
        batch_size=2,
        client=client,
    )

    vectors = service.embed_texts(["chunk 1", "chunk 2", "chunk 3"])
    assert len(vectors) == 3
    assert all(len(v) == 768 for v in vectors)
    # 3 texts with batch_size=2 -> 2 batched client calls
    assert len(client.calls) == 2
    assert client.calls[0][0] == "nomic-embed-text"

    query_vec = service.embed_query("search query")
    assert len(query_vec) == 768


def test_embed_rejects_dimension_mismatch() -> None:
    client = _FakeOllamaClient(dims=512)
    service = OllamaEmbeddingService(
        model_name="nomic-embed-text",
        expected_dimensions=768,
        client=client,
    )

    with pytest.raises(EmbeddingModelError, match="dimension mismatch"):
        service.embed_texts(["sample chunk"])


def test_embed_rejects_empty_inputs() -> None:
    client = _FakeOllamaClient()
    service = OllamaEmbeddingService(client=client)

    with pytest.raises(EmbeddingValidationError, match="empty input list"):
        service.embed_texts([])

    with pytest.raises(EmbeddingValidationError, match="empty or whitespace"):
        service.embed_texts(["valid", "   "])

    with pytest.raises(EmbeddingValidationError, match="cannot be empty"):
        service.embed_query("  ")


def test_embed_handles_ollama_unavailable() -> None:
    class _UnreachableClient:
        def embed(self, *, model: str, input: list[str]):
            raise httpx.ConnectError("Connection refused")

    service = OllamaEmbeddingService(client=_UnreachableClient())

    with pytest.raises(EmbeddingConnectionError, match="Could not connect to Ollama"):
        service.embed_texts(["hello"])


def test_embed_handles_model_unavailable() -> None:
    class _MissingModelClient:
        def embed(self, *, model: str, input: list[str]):
            raise ollama.ResponseError("model 'nomic-embed-text' not found", status_code=404)

    service = OllamaEmbeddingService(client=_MissingModelClient())

    with pytest.raises(EmbeddingModelError, match="not available in Ollama"):
        service.embed_texts(["hello"])
