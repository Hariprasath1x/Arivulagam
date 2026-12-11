"""Grounded RAG chat route."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.embedding_service import (
    EmbeddingConnectionError,
    EmbeddingError,
    EmbeddingModelError,
    EmbeddingValidationError,
)
from app.services.generation_service import (
    GenerationConnectionError,
    GenerationError,
    GenerationModelError,
    GenerationTimeoutError,
)
from app.services.retriever import (
    RetrievalError,
    RetrievalStoreError,
    RetrievalValidationError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def ask_question(request: Request, body: ChatRequest) -> ChatResponse:
    """Answer a question strictly using retrieved session document evidence."""
    retrieval_service = request.app.state.retrieval_service
    generation_service = request.app.state.generation_service

    try:
        retrieval = retrieval_service.retrieve(body.question)
    except (RetrievalValidationError, EmbeddingValidationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except EmbeddingModelError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (RetrievalStoreError, RetrievalError, EmbeddingError) as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail="Document retrieval failed.") from exc

    if retrieval.empty_collection:
        return ChatResponse(
            answer=(
                "No documents are currently uploaded in this session. "
                "Please upload PDF, DOCX, or TXT files before asking a question."
            ),
            abstained=True,
            sources=[],
            retrieval_count=0,
            model=generation_service.model_name,
            status="abstained_no_documents",
            message=retrieval.reason,
        )

    if retrieval.insufficient_evidence:
        return ChatResponse(
            answer=(
                "The uploaded documents do not provide enough relevant information "
                "to answer this question."
            ),
            abstained=True,
            sources=[],
            retrieval_count=0,
            model=generation_service.model_name,
            status="abstained_insufficient_evidence",
            message=retrieval.reason,
        )

    try:
        generation = generation_service.generate_grounded_answer(
            body.question, retrieval.chunks
        )
    except GenerationConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GenerationTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except GenerationModelError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except GenerationError as exc:
        logger.exception("Generation failed")
        raise HTTPException(
            status_code=500, detail="Local answer generation failed."
        ) from exc

    logger.info(
        "Chat completed status=%s abstained=%s retrieved=%d cited=%d",
        generation.status,
        generation.abstained,
        len(retrieval.chunks),
        len(generation.sources),
    )

    return ChatResponse(
        answer=generation.answer,
        abstained=generation.abstained,
        sources=generation.sources,
        retrieval_count=len(retrieval.chunks),
        model=generation.model,
        status=generation.status,
    )
