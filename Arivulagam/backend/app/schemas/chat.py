"""Pydantic schemas for grounded retrieval and RAG chat endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class RetrievedChunk(BaseModel):
    """A retrieved document passage with source metadata and cosine distance."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    text: str
    distance: float


class RetrievalResult(BaseModel):
    """Outcome of querying the session vector index and applying relevance filtering."""

    chunks: list[RetrievedChunk]
    raw_match_count: int = Field(ge=0)
    filtered_count: int = Field(ge=0)
    empty_collection: bool = False
    insufficient_evidence: bool = False
    reason: str | None = None


class SourceCitation(BaseModel):
    """Authoritative source metadata mapped from a verified retrieved chunk."""

    filename: str
    page_number: int | None = None
    chunk_id: str
    document_id: str
    excerpt: str


class LLMGroundedPayload(BaseModel):
    """Structured JSON schema expected from the local generation model."""

    answer: str
    citation_ids: list[str] = Field(default_factory=list)
    abstained: bool


class GroundedGenerationResult(BaseModel):
    """Validated generation outcome with backend-verified source citations."""

    answer: str
    abstained: bool
    sources: list[SourceCitation] = Field(default_factory=list)
    status: str
    model: str


class ChatRequest(BaseModel):
    """Request payload for asking a question against uploaded session documents."""

    question: str = Field(..., min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace-only.")
        return cleaned


class ChatResponse(BaseModel):
    """Response payload returned by POST /api/v1/chat."""

    answer: str
    abstained: bool
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieval_count: int = Field(ge=0)
    model: str
    status: str
    message: str | None = None
