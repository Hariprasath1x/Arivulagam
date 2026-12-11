"""Document ingestion, listing, and session reset API routes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.schemas.documents import (
    DocumentListResponse,
    IngestedDocumentSummary,
    SessionResetResponse,
    UploadDocumentsResponse,
)
from app.services.document_loader import SUPPORTED_FORMATS, DocumentExtractionError
from app.services.embedding_service import (
    EmbeddingConnectionError,
    EmbeddingError,
    EmbeddingModelError,
    EmbeddingValidationError,
)
from app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=UploadDocumentsResponse)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
) -> UploadDocumentsResponse:
    """Validate, extract, chunk, embed, and index uploaded documents into the active session."""
    loader = request.app.state.document_loader
    chunker = request.app.state.text_chunker
    embedding_service = request.app.state.embedding_service
    vector_store = request.app.state.vector_store

    raw_files: list[tuple[str, bytes]] = []
    for upload in files:
        content = await upload.read()
        raw_files.append((upload.filename or "", content))

    try:
        extracted_docs = loader.load_batch(raw_files)
    except DocumentExtractionError as exc:
        logger.warning("Document validation/extraction failed for '%s': %s", exc.filename, exc.message)
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    # Identify new documents vs duplicates before generating embeddings.
    pending_indexing = []
    seen_in_batch: set[str] = set()
    summaries_by_index: dict[int, IngestedDocumentSummary] = {}

    for idx, doc in enumerate(extracted_docs):
        if doc.document_id in seen_in_batch or vector_store.has_document(doc.document_id):
            summaries_by_index[idx] = IngestedDocumentSummary(
                document_id=doc.document_id,
                filename=doc.filename,
                format=doc.format,
                file_size_bytes=doc.file_size_bytes,
                page_count=doc.page_count,
                character_count=doc.character_count,
                word_count=doc.word_count,
                chunk_count=0,
                indexing_status="already_indexed",
                message=(
                    f"'{doc.filename}' is already indexed in the active session; "
                    "duplicate indexing skipped."
                ),
            )
            continue

        seen_in_batch.add(doc.document_id)
        chunks = chunker.chunk_document(doc)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail=f"Document '{doc.filename}' produced no non-empty text chunks.",
            )
        pending_indexing.append((idx, doc, chunks))

    # Generate embeddings for all new chunks before mutating session state.
    all_new_chunks = [chunk for _, _, chunks in pending_indexing for chunk in chunks]
    embeddings_by_doc_idx: dict[int, list[list[float]]] = {}

    if all_new_chunks:
        try:
            all_vectors = embedding_service.embed_texts(
                [chunk.text for chunk in all_new_chunks]
            )
        except EmbeddingValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except EmbeddingConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except EmbeddingModelError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except EmbeddingError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        offset = 0
        for idx, _, chunks in pending_indexing:
            count = len(chunks)
            embeddings_by_doc_idx[idx] = all_vectors[offset : offset + count]
            offset += count

    try:
        for idx, doc, chunks in pending_indexing:
            summary = vector_store.index_document(
                doc, chunks, embeddings_by_doc_idx[idx]
            )
            summaries_by_index[idx] = summary
            logger.info(
                "Indexed document_id=%s filename='%s' chunks=%d",
                doc.document_id,
                doc.filename,
                summary.chunk_count,
            )
    except VectorStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    ordered_summaries = [summaries_by_index[i] for i in range(len(extracted_docs))]
    return UploadDocumentsResponse(
        status="success",
        total_files=len(ordered_summaries),
        indexed_documents=ordered_summaries,
        supported_formats=SUPPORTED_FORMATS,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(request: Request) -> DocumentListResponse:
    """List documents currently indexed in the active session."""
    vector_store = request.app.state.vector_store
    documents = vector_store.list_documents()
    return DocumentListResponse(
        document_count=len(documents),
        total_chunks=vector_store.chunk_count(),
        documents=documents,
        supported_formats=SUPPORTED_FORMATS,
    )


@router.delete("/session", response_model=SessionResetResponse)
def reset_session(request: Request) -> SessionResetResponse:
    """Remove all indexed documents and vectors from the active session."""
    vector_store = request.app.state.vector_store
    cleared_docs, cleared_chunks = vector_store.reset_session()
    logger.info(
        "Cleared session: documents=%d chunks=%d", cleared_docs, cleared_chunks
    )
    return SessionResetResponse(
        status="cleared",
        cleared_documents=cleared_docs,
        cleared_chunks=cleared_chunks,
        message="Active session documents and vector index have been cleared.",
    )
