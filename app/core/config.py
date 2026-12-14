from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """
    Application settings loaded from .env
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys
    GOOGLE_API_KEY: str = ""
    PINECONE_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    GROQ_API_KEYS: str = ""
    GROQ_MODEL: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_VISION_MODEL: str = ""
    NVIDIA_NIM_API_KEYS: str = ""
    NVIDIA_NIM_MODEL: str = ""
    NVIDIA_NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1/chat/completions"

    
    # Pinecone
    PINECONE_INDEX_NAME: str = ""
    PINECONE_NAMESPACE: str = "company-policy"

    # Models
    LLM_MODEL: str = ""
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    EMBEDDING_DIMENSION: int = Field(default=3072, gt=0)

    # Retrieval
    TOP_K: int = Field(default=5)

    # Chunking
    CHUNK_SIZE: int = Field(default=1000)
    CHUNK_OVERLAP: int = Field(default=200)

    # Application
    APP_NAME: str = "ComplianceIQ"
    APP_VERSION: str = "0.1.0"
    RUNTIME_DIR: Path = PROJECT_ROOT / "Data"
    LOG_DIR: Path = PROJECT_ROOT / "logs"
    MAX_UPLOAD_BYTES: int = Field(default=20 * 1024 * 1024, gt=0)
    # APP_DEBUG avoids collisions with generic host environment variables such as DEBUG=release.
    DEBUG: bool = Field(default=False, validation_alias="APP_DEBUG")

    # LLM Configuration
    LLM_PROVIDER: Literal["", "auto", "groq", "gemini", "nvidia"] = ""
    LLM_REQUEST_TIMEOUT: int = Field(default=30, gt=0)  # seconds
    LLM_JOB_REQUEST_LIMIT: int | None = Field(default=None, gt=0)
    LLM_MAX_RETRIES: int = Field(default=3, gt=0)  # maximum retry attempts
    MAX_CONCURRENT_LLM_REQUESTS: int = Field(default=4, gt=0)  # global max active LLM calls
    LLM_PROVIDER_LIMITS: dict[str, dict[str, int]] = Field(default_factory=dict)
    LLM_SLOT_WAIT_SECONDS: float = Field(default=10, gt=0, le=60)
    RAG_BATCH_SIZE: int = Field(default=1, ge=1, le=3)
    RAG_QUERY_CACHE: bool = True
    RAG_RECHECK_HIGH_RISK: bool = True
    PDF_VISION_MAX_PAGES: int = Field(default=10, gt=0)

    @field_validator("LLM_PROVIDER_LIMITS")
    @classmethod
    def validate_provider_limits(cls, value: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
        for name, limits in value.items():
            if name not in {"groq", "gemini", "nvidia"}:
                raise ValueError(f"Unknown provider quota configuration: {name}.")
            if any(key not in {"rpm", "tpm", "concurrency", "input", "output"} or amount < 1
                   for key, amount in limits.items()):
                raise ValueError(f"Provider {name} limits must use positive supported quota fields.")
        return value

    # Orchestration Configuration
    ARTICLE_WORKERS: int = Field(default=5, gt=0)  # article-level concurrency
    GROUP_WORKERS: int = Field(default=1, gt=0)  # group-level concurrency within each article
    ANALYSIS_WORKERS: int | None = Field(default=None, gt=0)

    @property
    def runtime_dir(self) -> Path:
        return PROJECT_ROOT / self.RUNTIME_DIR

    @property
    def analysis_workers(self) -> int:
        return self.ANALYSIS_WORKERS or self.MAX_CONCURRENT_LLM_REQUESTS


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    """
    return Settings()
