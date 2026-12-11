"""Pydantic schemas and domain models for document ingestion and indexing."""

from typing import Literal
from pydantic import BaseModel, Field


class SupportedFormatInfo(BaseModel):
    """Metadata describing a supported document format."""

    extension: str
    mime_types: list[str]
    description: str


class ExtractedSegment(BaseModel):
    """A single extracted text segment (e.g., one PDF page or full DOCX/TXT body)."""

    text: str
    page_number: int | None = None


class ExtractedDocument(BaseModel):
    """Normalized output from document extraction before chunking."""

    document_id: str
    filename: str
    format: str
    file_size_bytes: int
    content_hash: str
    segments: list[ExtractedSegment]
    page_count: int | None = None
    character_count: int
    word_count: int


class TextChunk(BaseModel):
    """A chunked passage ready for embedding and vector indexing."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    text: str
    token_count: int


class IngestedDocumentSummary(BaseModel):
    """Per-document ingestion summary returned by the upload API."""

    document_id: str
    filename: str
    format: str
    file_size_bytes: int
    page_count: int | None = None
    character_count: int
    word_count: int
    chunk_count: int
    indexing_status: Literal["indexed", "already_indexed"]
    message: str | None = None


class UploadDocumentsResponse(BaseModel):
    """Response payload for multi-document ingestion."""

    status: str = "success"
    total_files: int
    indexed_documents: list[IngestedDocumentSummary]
    supported_formats: list[SupportedFormatInfo]


class SessionDocumentInfo(BaseModel):
    """Summary metadata for a document stored in the active session."""

    document_id: str
    filename: str
    format: str
    file_size_bytes: int
    page_count: int | None = None
    character_count: int
    word_count: int
    chunk_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    """Response payload listing documents in the active session."""

    document_count: int
    total_chunks: int
    documents: list[SessionDocumentInfo]
    supported_formats: list[SupportedFormatInfo]


class SessionResetResponse(BaseModel):
    """Response payload after clearing the active session."""

    status: str = "cleared"
    cleared_documents: int = Field(ge=0)
    cleared_chunks: int = Field(ge=0)
    message: str


class HealthResponse(BaseModel):
    """Service health response."""

    status: str
    app_name: str
    version: str
    embedding_model: str
    generation_model: str
    active_documents: int
    active_chunks: int
