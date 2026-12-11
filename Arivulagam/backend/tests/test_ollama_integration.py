"""Real integration test verifying Ollama nomic-embed-text + ChromaDB indexing."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.embedding_service import OllamaEmbeddingService


def _ollama_has_nomic() -> bool:
    try:
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
        if resp.status_code != 200:
            return False
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(name.startswith("nomic-embed-text") for name in models)
    except Exception:
        return False


@pytest.mark.skipif(
    not _ollama_has_nomic(),
    reason="Local Ollama service with nomic-embed-text is not available",
)
def test_real_ollama_embedding_and_chromadb_pipeline(make_pdf_bytes) -> None:
    embedding_service = OllamaEmbeddingService(
        model_name="nomic-embed-text",
        expected_dimensions=768,
    )
    app = create_app(embedding_service=embedding_service)
    client = TestClient(app)

    pdf_bytes = make_pdf_bytes(
        [
            "Arivulagam uses nomic-embed-text locally through Ollama to index PDF pages.",
            "ChromaDB runs in memory for session-scoped multi-document retrieval.",
        ]
    )
    txt_bytes = b"Solar panels convert sunlight directly into electrical energy."

    upload = client.post(
        "/api/v1/documents/upload",
        files=[
            ("files", ("arivulagam_guide.pdf", pdf_bytes, "application/pdf")),
            ("files", ("energy.txt", txt_bytes, "text/plain")),
        ],
    )

    assert upload.status_code == 200
    payload = upload.json()
    assert payload["total_files"] == 2
    assert all(item["indexing_status"] == "indexed" for item in payload["indexed_documents"])

    # Verify real semantic search ranks the relevant PDF page above the unrelated TXT file.
    query_vector = embedding_service.embed_query("How does Arivulagam store vectors?")
    assert len(query_vector) == 768

    matches = app.state.vector_store.query(query_vector, top_k=3)
    assert len(matches) == 3
    assert matches[0]["filename"] == "arivulagam_guide.pdf"
    assert matches[0]["page_number"] in (1, 2)

    reset = client.delete("/api/v1/documents/session")
    assert reset.status_code == 200
    assert app.state.vector_store.chunk_count() == 0
