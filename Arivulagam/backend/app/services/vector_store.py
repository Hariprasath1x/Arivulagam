"""Session-scoped in-memory ChromaDB vector store."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

import chromadb
from chromadb.api import ClientAPI

from app.schemas.documents import (
    ExtractedDocument,
    IngestedDocumentSummary,
    SessionDocumentInfo,
    TextChunk,
)


class VectorStoreError(Exception):
    """Raised when vector indexing or retrieval fails."""


class SessionVectorStore:
    """Ephemeral, session-scoped ChromaDB vector index for multi-document retrieval."""

    def __init__(
        self,
        *,
        client: ClientAPI | None = None,
        collection_name: str | None = None,
    ) -> None:
        self._lock = Lock()
        self._client: ClientAPI = client if client is not None else chromadb.EphemeralClient()
        self.collection_name = collection_name or f"arivulagam_session_{uuid4().hex[:12]}"
        self._collection = self._get_or_create_collection()
        self._documents: dict[str, SessionDocumentInfo] = {}

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def has_document(self, document_id: str) -> bool:
        """Return True if the document is already indexed in the current session."""
        with self._lock:
            return document_id in self._documents

    def index_document(
        self,
        document: ExtractedDocument,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> IngestedDocumentSummary:
        """Index a document's chunks and embeddings into the active session."""
        if not chunks:
            raise VectorStoreError(
                f"Cannot index document '{document.filename}' with zero chunks."
            )
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk/embedding count mismatch for '{document.filename}': "
                f"{len(chunks)} chunks vs {len(embeddings)} embeddings."
            )

        with self._lock:
            if document.document_id in self._documents:
                return IngestedDocumentSummary(
                    document_id=document.document_id,
                    filename=document.filename,
                    format=document.format,
                    file_size_bytes=document.file_size_bytes,
                    page_count=document.page_count,
                    character_count=document.character_count,
                    word_count=document.word_count,
                    chunk_count=0,
                    indexing_status="already_indexed",
                    message=(
                        f"'{document.filename}' is already indexed in the active session; "
                        "duplicate indexing skipped."
                    ),
                )

            ids = [chunk.chunk_id for chunk in chunks]
            documents_text = [chunk.text for chunk in chunks]
            metadatas = [self._build_chunk_metadata(chunk) for chunk in chunks]

            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents_text,
                metadatas=metadatas,
            )

            uploaded_at = datetime.now(timezone.utc).isoformat()
            self._documents[document.document_id] = SessionDocumentInfo(
                document_id=document.document_id,
                filename=document.filename,
                format=document.format,
                file_size_bytes=document.file_size_bytes,
                page_count=document.page_count,
                character_count=document.character_count,
                word_count=document.word_count,
                chunk_count=len(chunks),
                uploaded_at=uploaded_at,
            )

            return IngestedDocumentSummary(
                document_id=document.document_id,
                filename=document.filename,
                format=document.format,
                file_size_bytes=document.file_size_bytes,
                page_count=document.page_count,
                character_count=document.character_count,
                word_count=document.word_count,
                chunk_count=len(chunks),
                indexing_status="indexed",
                message=f"Indexed {len(chunks)} chunk(s) into session vector store.",
            )

    def list_documents(self) -> list[SessionDocumentInfo]:
        """Return metadata for all documents indexed in the active session."""
        with self._lock:
            return list(self._documents.values())

    def document_count(self) -> int:
        """Return the number of unique documents in the active session."""
        with self._lock:
            return len(self._documents)

    def chunk_count(self) -> int:
        """Return the number of indexed chunks in ChromaDB."""
        with self._lock:
            return self._collection.count()

    def query(
        self, query_embedding: list[float], *, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Run semantic similarity search against indexed session chunks."""
        if not query_embedding:
            raise VectorStoreError("Query embedding cannot be empty.")

        with self._lock:
            total_chunks = self._collection.count()
            if total_chunks == 0:
                return []

            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, total_chunks),
                include=["documents", "metadatas", "distances"],
            )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            meta = meta or {}
            page_number = meta.get("page_number") if meta.get("has_page_number") else None
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": meta.get("document_id"),
                    "filename": meta.get("filename"),
                    "page_number": page_number,
                    "chunk_index": meta.get("chunk_index"),
                    "token_count": meta.get("token_count"),
                    "distance": distance,
                    "text": text,
                }
            )
        return matches

    def reset_session(self) -> tuple[int, int]:
        """Clear all session metadata and delete/recreate the ChromaDB collection."""
        with self._lock:
            cleared_documents = len(self._documents)
            cleared_chunks = self._collection.count()

            try:
                self._client.delete_collection(name=self.collection_name)
            except Exception:
                pass

            self._collection = self._get_or_create_collection()
            self._documents.clear()
            return cleared_documents, cleared_chunks

    @staticmethod
    def _build_chunk_metadata(chunk: TextChunk) -> dict[str, str | int | bool]:
        metadata: dict[str, str | int | bool] = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "filename": chunk.filename,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "has_page_number": chunk.page_number is not None,
        }
        if chunk.page_number is not None:
            metadata["page_number"] = chunk.page_number
        return metadata
