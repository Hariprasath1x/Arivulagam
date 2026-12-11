"""Semantic retrieval and relevance filtering over the session vector store."""

from __future__ import annotations

from app.schemas.chat import RetrievalResult, RetrievedChunk
from app.services.embedding_service import EmbeddingProvider
from app.services.vector_store import SessionVectorStore, VectorStoreError


class RetrievalError(Exception):
    """Base exception for retrieval failures."""


class RetrievalValidationError(RetrievalError):
    """Raised when a retrieval query is invalid."""


class RetrievalStoreError(RetrievalError):
    """Raised when querying ChromaDB fails."""


class RetrievalService:
    """Retrieves and relevance-filters chunks from the active session store."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingProvider,
        vector_store: SessionVectorStore,
        top_k: int = 5,
        max_cosine_distance: float = 0.50,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if max_cosine_distance <= 0:
            raise ValueError("max_cosine_distance must be positive.")

        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self.top_k = top_k
        self.max_cosine_distance = max_cosine_distance

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        max_cosine_distance: float | None = None,
    ) -> RetrievalResult:
        """Embed a user question and return relevance-filtered evidence chunks."""
        cleaned_question = question.strip() if isinstance(question, str) else ""
        if not cleaned_question:
            raise RetrievalValidationError("Question cannot be empty.")

        if (
            self._vector_store.document_count() == 0
            or self._vector_store.chunk_count() == 0
        ):
            return RetrievalResult(
                chunks=[],
                raw_match_count=0,
                filtered_count=0,
                empty_collection=True,
                insufficient_evidence=True,
                reason="No documents are currently indexed in the active session.",
            )

        effective_top_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            max_cosine_distance
            if max_cosine_distance is not None
            else self.max_cosine_distance
        )

        # Let EmbeddingError subclasses propagate cleanly to the API layer.
        query_vector = self._embedding_service.embed_query(cleaned_question)

        try:
            raw_matches = self._vector_store.query(
                query_vector, top_k=effective_top_k
            )
        except VectorStoreError as exc:
            raise RetrievalStoreError(str(exc)) from exc
        except Exception as exc:
            raise RetrievalStoreError(
                f"Vector store query failed unexpectedly: {exc}"
            ) from exc

        filtered: list[RetrievedChunk] = []
        for match in raw_matches:
            text = (match.get("text") or "").strip()
            distance = match.get("distance")
            if not text or distance is None:
                continue
            if float(distance) > effective_threshold:
                continue

            filtered.append(
                RetrievedChunk(
                    chunk_id=str(match["chunk_id"]),
                    document_id=str(match.get("document_id") or ""),
                    filename=str(match.get("filename") or "unknown"),
                    page_number=match.get("page_number"),
                    chunk_index=int(match.get("chunk_index") or 0),
                    text=text,
                    distance=float(distance),
                )
            )

        filtered.sort(key=lambda item: item.distance)

        if not filtered:
            return RetrievalResult(
                chunks=[],
                raw_match_count=len(raw_matches),
                filtered_count=0,
                empty_collection=False,
                insufficient_evidence=True,
                reason=(
                    "No retrieved document passages met the relevance threshold "
                    f"(cosine distance <= {effective_threshold:.2f})."
                ),
            )

        return RetrievalResult(
            chunks=filtered,
            raw_match_count=len(raw_matches),
            filtered_count=len(filtered),
            empty_collection=False,
            insufficient_evidence=False,
        )
