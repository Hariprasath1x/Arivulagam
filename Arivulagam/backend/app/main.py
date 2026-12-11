"""FastAPI application factory for Arivulagam."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, documents, health
from app.core.config import Settings, get_settings
from app.services.document_loader import DocumentLoader
from app.services.embedding_service import EmbeddingProvider, OllamaEmbeddingService
from app.services.generation_service import GenerationProvider, OllamaGenerationService
from app.services.retriever import RetrievalService
from app.services.text_chunker import TextChunker
from app.services.vector_store import SessionVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_app(
    *,
    settings: Settings | None = None,
    embedding_service: EmbeddingProvider | None = None,
    vector_store: SessionVectorStore | None = None,
    retrieval_service: RetrievalService | None = None,
    generation_service: GenerationProvider | None = None,
) -> FastAPI:
    """Create and configure the Arivulagam FastAPI application."""
    app_settings = settings or get_settings()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Multi-document ingestion, vector indexing, and grounded RAG chat for Arivulagam.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = app_settings
    app.state.document_loader = DocumentLoader(
        max_file_size_bytes=app_settings.max_file_size_bytes,
        max_files_per_upload=app_settings.max_files_per_upload,
    )
    app.state.text_chunker = TextChunker(
        chunk_size_tokens=app_settings.chunk_size_tokens,
        chunk_overlap_tokens=app_settings.chunk_overlap_tokens,
    )
    app.state.embedding_service = (
        embedding_service
        if embedding_service is not None
        else OllamaEmbeddingService(
            model_name=app_settings.ollama_embedding_model,
            base_url=app_settings.ollama_base_url,
            expected_dimensions=app_settings.ollama_embedding_dimensions,
            batch_size=app_settings.embedding_batch_size,
            timeout_seconds=app_settings.ollama_timeout_seconds,
        )
    )
    app.state.vector_store = (
        vector_store if vector_store is not None else SessionVectorStore()
    )
    app.state.retrieval_service = (
        retrieval_service
        if retrieval_service is not None
        else RetrievalService(
            embedding_service=app.state.embedding_service,
            vector_store=app.state.vector_store,
            top_k=app_settings.retrieval_top_k,
            max_cosine_distance=app_settings.retrieval_max_cosine_distance,
        )
    )
    app.state.generation_service = (
        generation_service
        if generation_service is not None
        else OllamaGenerationService(
            model_name=app_settings.ollama_generation_model,
            base_url=app_settings.ollama_base_url,
            temperature=app_settings.ollama_generation_temperature,
            timeout_seconds=app_settings.ollama_generation_timeout_seconds,
        )
    )

    app.include_router(health.router)
    app.include_router(documents.router, prefix=app_settings.api_v1_prefix)
    app.include_router(chat.router, prefix=app_settings.api_v1_prefix)

    return app


app = create_app()
