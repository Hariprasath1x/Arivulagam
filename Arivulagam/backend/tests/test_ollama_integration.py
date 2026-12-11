"""Real integration test verifying Ollama nomic-embed-text + ChromaDB indexing."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.embedding_service import OllamaEmbeddingService
from app.services.generation_service import OllamaGenerationService


def _ollama_has_models(*prefixes: str) -> bool:
    try:
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
        if resp.status_code != 200:
            return False
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return all(any(name.startswith(p) for name in models) for p in prefixes)
    except Exception:
        return False


@pytest.mark.skipif(
    not _ollama_has_models("nomic-embed-text"),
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


@pytest.mark.skipif(
    not _ollama_has_models("nomic-embed-text", "qwen3.5:4b"),
    reason="Local Ollama service with nomic-embed-text and qwen3.5:4b is not available",
)
def test_real_end_to_end_rag_chat_with_qwen(make_pdf_bytes) -> None:
    app = create_app(
        embedding_service=OllamaEmbeddingService(
            model_name="nomic-embed-text",
            expected_dimensions=768,
        ),
        generation_service=OllamaGenerationService(
            model_name="qwen3.5:4b",
            temperature=0.0,
            timeout_seconds=90.0,
        ),
    )
    client = TestClient(app)

    pdf_bytes = make_pdf_bytes(
        [
            "Arivulagam Laboratories was established in 2018 in Coimbatore.",
            "The primary local generation model configured for Arivulagam is qwen3.5:4b.",
        ]
    )

    upload = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("company_facts.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload.status_code == 200

    # Supported question answered with real source citation.
    supported = client.post(
        "/api/v1/chat",
        json={"question": "When was Arivulagam Laboratories established?"},
    )
    assert supported.status_code == 200
    sup_data = supported.json()
    assert sup_data["abstained"] is False
    assert "2018" in sup_data["answer"]
    assert len(sup_data["sources"]) >= 1
    assert sup_data["sources"][0]["filename"] == "company_facts.pdf"
    assert sup_data["sources"][0]["page_number"] == 1

    # Unsupported question abstains cleanly.
    unsupported = client.post(
        "/api/v1/chat",
        json={"question": "What is the founder's personal phone number?"},
    )
    assert unsupported.status_code == 200
    unsup_data = unsupported.json()
    assert unsup_data["abstained"] is True
    assert unsup_data["sources"] == []

    # Session reset clears chat capability for subsequent queries.
    assert client.delete("/api/v1/documents/session").status_code == 200
    after_reset = client.post(
        "/api/v1/chat",
        json={"question": "When was Arivulagam Laboratories established?"},
    ).json()
    assert after_reset["abstained"] is True
    assert after_reset["status"] == "abstained_no_documents"
