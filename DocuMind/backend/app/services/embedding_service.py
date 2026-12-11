"""Embedding provider abstraction and Ollama nomic-embed-text integration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import httpx
import ollama


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when invalid or empty input is passed for embedding."""


class EmbeddingConnectionError(EmbeddingError):
    """Raised when the embedding service cannot be reached."""


class EmbeddingModelError(EmbeddingError):
    """Raised when the configured embedding model is missing or returns invalid vectors."""


class EmbeddingProvider(ABC):
    """Abstract interface for embedding providers to allow clean replacement."""

    model_name: str
    expected_dimensions: int | None

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a sequence of non-empty texts."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a single search query."""


class OllamaEmbeddingService(EmbeddingProvider):
    """Local embedding service powered by Ollama."""

    def __init__(
        self,
        *,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        expected_dimensions: int | None = 768,
        batch_size: int = 32,
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.model_name = model_name
        self.base_url = base_url
        self.expected_dimensions = expected_dimensions
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self._client = (
            client
            if client is not None
            else ollama.Client(host=base_url, timeout=timeout_seconds)
        )

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for document passages in bounded batches."""
        if not texts:
            raise EmbeddingValidationError("Cannot generate embeddings for an empty input list.")

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingValidationError(
                    f"Cannot embed empty or whitespace-only text at index {idx}."
                )
            cleaned_texts.append(text)

        all_embeddings: list[list[float]] = []
        for start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]
            batch_vectors = self._embed_batch(batch)
            all_embeddings.extend(batch_vectors)

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a user query using the same model."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingValidationError("Query text cannot be empty.")
        return self.embed_texts([query.strip()])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            response = self._client.embed(model=self.model_name, input=batch)
        except ollama.ResponseError as exc:
            detail = str(exc)
            if getattr(exc, "status_code", None) == 404 or "not found" in detail.lower():
                raise EmbeddingModelError(
                    f"Embedding model '{self.model_name}' is not available in Ollama. "
                    f"Pull it with `ollama pull {self.model_name}`."
                ) from exc
            raise EmbeddingModelError(
                f"Ollama failed while generating embeddings with '{self.model_name}': {detail}"
            ) from exc
        except (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.NetworkError,
            ConnectionError,
            TimeoutError,
            OSError,
        ) as exc:
            raise EmbeddingConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running (`ollama serve`)."
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Unexpected error during embedding generation: {exc}"
            ) from exc

        embeddings = self._extract_embeddings(response)
        if len(embeddings) != len(batch):
            raise EmbeddingModelError(
                f"Embedding count mismatch: sent {len(batch)} inputs, received {len(embeddings)} vectors."
            )

        validated: list[list[float]] = []
        for vector in embeddings:
            if not vector:
                raise EmbeddingModelError(
                    f"Model '{self.model_name}' returned an empty embedding vector."
                )
            dims = len(vector)
            if self.expected_dimensions is None:
                self.expected_dimensions = dims
            elif dims != self.expected_dimensions:
                raise EmbeddingModelError(
                    f"Embedding dimension mismatch for '{self.model_name}': "
                    f"expected {self.expected_dimensions}, got {dims}."
                )
            validated.append([float(v) for v in vector])

        return validated

    @staticmethod
    def _extract_embeddings(response: Any) -> list[list[float]]:
        if isinstance(response, dict):
            raw = response.get("embeddings")
        else:
            raw = getattr(response, "embeddings", None)
        if raw is None:
            raise EmbeddingModelError("Ollama embed response did not contain 'embeddings'.")
        return list(raw)
