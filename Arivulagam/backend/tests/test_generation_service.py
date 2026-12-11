"""Unit tests for OllamaGenerationService and citation validation."""

from __future__ import annotations

import json

import httpx
import ollama
import pytest

from app.schemas.chat import RetrievedChunk
from app.services.generation_service import (
    GenerationConnectionError,
    GenerationModelError,
    GenerationTimeoutError,
    OllamaGenerationService,
)


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="doc_a_chunk_0000",
            document_id="doc_a",
            filename="policy.pdf",
            page_number=4,
            chunk_index=0,
            text="The annual leave allowance is 22 days.",
            distance=0.18,
        ),
        RetrievedChunk(
            chunk_id="doc_b_chunk_0001",
            document_id="doc_b",
            filename="faq.docx",
            page_number=None,
            chunk_index=1,
            text="The annual leave allowance is 25 days for full-time staff.",
            distance=0.22,
        ),
    ]


class _QueuedFakeChatClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return {"message": {"content": next_item}}


def test_supported_question_maps_real_source_metadata() -> None:
    chunks = [_sample_chunks()[0]]
    client = _QueuedFakeChatClient(
        [
            json.dumps(
                {
                    "answer": "Employees receive 22 days of annual leave.",
                    "citation_ids": ["E1"],
                    "abstained": False,
                }
            )
        ]
    )
    service = OllamaGenerationService(client=client)

    result = service.generate_grounded_answer("What is the leave allowance?", chunks)

    assert not result.abstained
    assert result.status == "answered"
    assert len(result.sources) == 1
    assert result.sources[0].filename == "policy.pdf"
    assert result.sources[0].page_number == 4
    assert result.sources[0].chunk_id == "doc_a_chunk_0000"


def test_unsupported_and_ambiguous_evidence_abstain_cleanly() -> None:
    chunks = _sample_chunks()
    client = _QueuedFakeChatClient(
        [
            json.dumps(
                {
                    "answer": "The uploaded documents do not provide the founder's phone number.",
                    "citation_ids": [],
                    "abstained": True,
                }
            )
        ]
    )
    service = OllamaGenerationService(client=client)

    result = service.generate_grounded_answer(
        "What is the founder's personal phone number?", chunks
    )

    assert result.abstained
    assert result.status == "abstained_by_model"
    assert result.sources == []


def test_conflicting_evidence_cites_both_sources() -> None:
    chunks = _sample_chunks()
    client = _QueuedFakeChatClient(
        [
            json.dumps(
                {
                    "answer": (
                        "The documents conflict: policy.pdf states 22 days, whereas "
                        "faq.docx states 25 days for full-time staff."
                    ),
                    "citation_ids": ["E1", "E2"],
                    "abstained": False,
                }
            )
        ]
    )
    service = OllamaGenerationService(client=client)

    result = service.generate_grounded_answer("What is the annual leave?", chunks)

    assert not result.abstained
    assert [s.filename for s in result.sources] == ["policy.pdf", "faq.docx"]
    assert result.sources[0].page_number == 4
    assert result.sources[1].page_number is None


def test_invalid_citations_discarded_and_forces_abstention_when_none_valid() -> None:
    chunks = _sample_chunks()
    # Both initial response and retry cite non-existent IDs while claiming abstained=False.
    client = _QueuedFakeChatClient(
        [
            json.dumps(
                {
                    "answer": "Invented claim.",
                    "citation_ids": ["E99", "fake.pdf"],
                    "abstained": False,
                }
            ),
            json.dumps(
                {
                    "answer": "Still invented.",
                    "citation_ids": ["E42"],
                    "abstained": False,
                }
            ),
        ]
    )
    service = OllamaGenerationService(client=client)

    result = service.generate_grounded_answer("Some question?", chunks)

    assert result.abstained
    assert result.status == "abstained_unverified_citations"
    assert result.sources == []
    assert len(client.calls) == 2


def test_valid_and_invalid_mixed_citations_strip_invalid_ids() -> None:
    chunks = _sample_chunks()
    client = _QueuedFakeChatClient(
        [
            json.dumps(
                {
                    "answer": "Leave allowance is 22 days.",
                    "citation_ids": ["E1", "E999", "hallucinated.txt"],
                    "abstained": False,
                }
            )
        ]
    )
    service = OllamaGenerationService(client=client)

    result = service.generate_grounded_answer("Leave allowance?", chunks)

    assert not result.abstained
    assert [s.chunk_id for s in result.sources] == ["doc_a_chunk_0000"]


def test_malformed_and_empty_responses_retry_then_abstain() -> None:
    chunks = _sample_chunks()
    malformed_client = _QueuedFakeChatClient(["not valid json {", "still broken"])
    service = OllamaGenerationService(client=malformed_client)
    res_malformed = service.generate_grounded_answer("Question?", chunks)
    assert res_malformed.abstained
    assert res_malformed.status == "abstained_malformed_output"
    assert res_malformed.sources == []

    empty_client = _QueuedFakeChatClient(["", "   "])
    service_empty = OllamaGenerationService(client=empty_client)
    res_empty = service_empty.generate_grounded_answer("Question?", chunks)
    assert res_empty.abstained
    assert res_empty.status == "abstained_malformed_output"


def test_ollama_unavailable_model_missing_and_timeout() -> None:
    chunks = _sample_chunks()

    conn_service = OllamaGenerationService(
        client=_QueuedFakeChatClient([httpx.ConnectError("Connection refused")])
    )
    with pytest.raises(GenerationConnectionError, match="Could not connect"):
        conn_service.generate_grounded_answer("Question?", chunks)

    timeout_service = OllamaGenerationService(
        client=_QueuedFakeChatClient([httpx.ReadTimeout("Timed out")]),
        timeout_seconds=30.0,
    )
    with pytest.raises(GenerationTimeoutError, match="timed out"):
        timeout_service.generate_grounded_answer("Question?", chunks)

    missing_service = OllamaGenerationService(
        client=_QueuedFakeChatClient(
            [ollama.ResponseError("model 'qwen3.5:4b' not found", status_code=404)]
        )
    )
    with pytest.raises(GenerationModelError, match="not available in Ollama"):
        missing_service.generate_grounded_answer("Question?", chunks)
