"""Health check route."""

from fastapi import APIRouter, Request

from app.schemas.documents import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return service health and current session summary."""
    settings = request.app.state.settings
    vector_store = request.app.state.vector_store
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        embedding_model=settings.ollama_embedding_model,
        generation_model=settings.ollama_generation_model,
        active_documents=vector_store.document_count(),
        active_chunks=vector_store.chunk_count(),
    )
