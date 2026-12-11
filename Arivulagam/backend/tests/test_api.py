"""API integration tests for FastAPI endpoints."""

from __future__ import annotations

from typing import Sequence

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.embedding_service import (
    EmbeddingConnectionError,
    EmbeddingProvider,
)


class _DeterministicEmbeddingProvider(EmbeddingProvider):
    model_name = "nomic-embed-text"
    expected_dimensions = 4

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float((i % 4) + 1), 0.5, 0.25, 0.1] for i, _ in enumerate(texts)]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.5, 0.25, 0.1]


def test_health_endpoint() -> None:
    app = create_app(embedding_service=_DeterministicEmbeddingProvider())
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "Arivulagam"
    assert payload["embedding_model"] == "nomic-embed-text"
    assert payload["active_documents"] == 0


def test_multi_document_upload_listing_duplicate_and_reset(
    make_pdf_bytes, make_docx_bytes
) -> None:
    app = create_app(embedding_service=_DeterministicEmbeddingProvider())
    client = TestClient(app)

    pdf_bytes = make_pdf_bytes(["Secret internal PDF text on page one."])
    docx_bytes = make_docx_bytes(["Word document summary."], [["Col1", "Col2"], ["A", "B"]])
    txt_bytes = b"Plain text notes for Arivulagam."

    upload_resp = client.post(
        "/api/v1/documents/upload",
        files=[
            ("files", ("manual.pdf", pdf_bytes, "application/pdf")),
            (
                "files",
                (
                    "notes.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            ),
            ("files", ("notes.txt", txt_bytes, "text/plain")),
        ],
    )

    assert upload_resp.status_code == 200
    data = upload_resp.json()
    assert data["status"] == "success"
    assert data["total_files"] == 3
    assert len(data["indexed_documents"]) == 3
    assert all(d["indexing_status"] == "indexed" for d in data["indexed_documents"])
    # Ensure complete document contents are not echoed back in the API summary.
    assert "Secret internal PDF text" not in upload_resp.text

    # Re-uploading an identical file should skip duplicate indexing.
    dup_resp = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("notes.txt", txt_bytes, "text/plain"))],
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["indexed_documents"][0]["indexing_status"] == "already_indexed"

    # List documents reflects the 3 unique documents.
    list_resp = client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["document_count"] == 3
    assert list_data["total_chunks"] == 3

    # Session reset genuinely removes all documents and chunks.
    reset_resp = client.delete("/api/v1/documents/session")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["cleared_documents"] == 3
    assert reset_resp.json()["cleared_chunks"] == 3

    after_reset = client.get("/api/v1/documents").json()
    assert after_reset["document_count"] == 0
    assert after_reset["total_chunks"] == 0


def test_upload_validation_and_ingestion_errors() -> None:
    app = create_app(embedding_service=_DeterministicEmbeddingProvider())
    client = TestClient(app)

    # Unsupported file format
    resp_unsupported = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("data.csv", b"a,b,c\n1,2,3", "text/csv"))],
    )
    assert resp_unsupported.status_code == 415

    # Empty file
    resp_empty = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    assert resp_empty.status_code == 400

    # Corrupted PDF
    resp_corrupt = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("broken.pdf", b"%PDF-1.5\nbad", "application/pdf"))],
    )
    assert resp_corrupt.status_code == 400


def test_upload_returns_503_when_ollama_unreachable() -> None:
    class _DownProvider(EmbeddingProvider):
        model_name = "nomic-embed-text"
        expected_dimensions = 768

        def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            raise EmbeddingConnectionError("Ollama unreachable")

        def embed_query(self, query: str) -> list[float]:
            raise EmbeddingConnectionError("Ollama unreachable")

    app = create_app(embedding_service=_DownProvider())
    client = TestClient(app)

    resp = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("hello.txt", b"Valid text content.", "text/plain"))],
    )
    assert resp.status_code == 503
    assert client.get("/api/v1/documents").json()["document_count"] == 0
