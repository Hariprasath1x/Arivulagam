"""Application configuration using Pydantic settings."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for Arivulagam backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Arivulagam"
    app_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Ollama configuration
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_embedding_dimensions: int = 768
    ollama_generation_model: str = "qwen3.5:4b"
    ollama_timeout_seconds: float = 60.0
    ollama_generation_timeout_seconds: float = Field(default=90.0, gt=0.0)
    ollama_generation_temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    # Ingestion limits
    max_file_size_mb: int = Field(default=20, ge=1)
    max_files_per_upload: int = Field(default=10, ge=1)

    # Chunking parameters (configurable initial defaults)
    chunk_size_tokens: int = Field(default=700, ge=50)
    chunk_overlap_tokens: int = Field(default=100, ge=0)

    # Embedding batching
    embedding_batch_size: int = Field(default=32, ge=1)

    # Retrieval settings (cosine distance: lower indicates greater similarity)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_max_cosine_distance: float = Field(default=0.50, gt=0.0, le=2.0)

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum allowed file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
