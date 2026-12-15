"""Centralized application configuration management via pydantic-settings."""

from pathlib import Path
from typing import Any, List, Optional, Union
from pydantic import AnyHttpUrl, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application Metadata
    APP_NAME: str = "NeuroQuery"
    APP_VERSION: str = "0.1.0"
    APP_ENV: str = "development"
    APP_DEBUG: bool = True
    API_V1_STR: str = "/api/v1"

    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS Settings
    BACKEND_CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, (list, str)):
            return v  # Handled by pydantic json decoder if string starts with [
        raise ValueError(v)

    # Database Settings
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "neuroquery_user"
    POSTGRES_PASSWORD: str = "neuroquery_pass"
    POSTGRES_DB: str = "neuroquery"
    DATABASE_URL: Union[str, None] = None

    # Connection pooling and probe settings
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_PRE_PING: bool = True
    DB_CONNECT_TIMEOUT_SECONDS: float = 2.0

    # Document Storage & Ingestion Settings (Phase 2)
    STORAGE_DIR: str = "storage/documents"
    MAX_UPLOAD_SIZE_BYTES: int = 25 * 1024 * 1024  # 25 MB default limit
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".docx", ".txt"]

    # Chunking Configuration (Phase 2)
    # Character-based sliding window with sentence/paragraph boundary preference.
    # 1500 chars ≈ 350-400 words/tokens; 200 chars overlap ≈ 45-50 words/tokens.
    CHUNK_SIZE: int = 1500
    CHUNK_OVERLAP: int = 200

    # Semantic Embeddings & Vector Settings (Phase 3)
    # Local Sentence-Transformers model. Default is 384-dimensional BGE English v1.5.
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DEVICE: str = "auto"  # "auto" (detects CUDA or falls back to CPU), "cpu", "cuda"
    EMBEDDING_NORMALIZE: bool = True  # L2 normalization for unit-vector cosine similarity

    # Hybrid Retrieval & Relevance Settings (Phase 4)
    DENSE_RETRIEVAL_TOP_K: int = 20
    BM25_RETRIEVAL_TOP_K: int = 20
    RRF_CONSTANT: int = 60
    HYBRID_RETRIEVAL_TOP_K: int = 20
    RERANKER_TOP_K: int = 5
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_BATCH_SIZE: int = 16
    RERANKER_DEVICE: str = "auto"  # "auto", "cpu", "cuda"
    ENABLE_RERANKING: bool = True
    DENSE_SIMILARITY_THRESHOLD: Union[float, None] = None  # None = disabled

    # Generation & RAG Orchestration Settings (Phase 5)
    LLM_PROVIDER: str = "ollama"  # "ollama", "mock"
    LLM_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL_NAME: str = "qwen2.5:1.5b-instruct"
    LLM_REQUEST_TIMEOUT_SECONDS: float = 60.0
    LLM_TEMPERATURE: float = 0.0  # Factual, deterministic grounding
    LLM_MAX_OUTPUT_TOKENS: int = 1024
    LLM_MAX_CONCURRENT_REQUESTS: int = 2
    LLM_CONTEXT_WINDOW_TOKENS: int = 4096  # Total model context capacity (system + question + evidence + output)
    RAG_CONTEXT_MAX_TOKENS: int = 2048    # Maximum ceiling reserved specifically for evidence passages
    RAG_MAX_EVIDENCE_CHUNKS: int = 5      # Top reranked passages selected for context
    RAG_SIMILARITY_OVERLAP_THRESHOLD: float = 0.85  # Deduplication cutoff for redundant passages
    RAG_ENABLE_STRUCTURED_OUTPUT: bool = True

    # Claim Verification & NLI Settings (Phase 6.1)
    ENABLE_CLAIM_VERIFICATION: bool = True
    NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-small"
    NLI_MODEL_REVISION: Optional[str] = "fa2804872c3b4bd748f38c0185cc85775361e735"
    NLI_DEVICE: str = "cpu"  # Strictly CPU to eliminate GPU VRAM contention with LLM generation
    NLI_BATCH_SIZE: int = 16
    NLI_MAX_SEQUENCE_LENGTH: int = 512
    NLI_MAX_CONCURRENT_REQUESTS: int = 2
    NLI_ENTAILMENT_THRESHOLD: float = 0.60
    NLI_CONTRADICTION_THRESHOLD: float = 0.50
    PYTORCH_CPU_THREADS: int = 4
    PYTORCH_INTEROP_THREADS: int = 2

    @field_validator("NLI_ENTAILMENT_THRESHOLD", "NLI_CONTRADICTION_THRESHOLD")
    @classmethod
    def validate_nli_thresholds(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"NLI threshold must be between 0.0 and 1.0 inclusive, got {v}")
        return v

    @field_validator(
        "PYTORCH_CPU_THREADS",
        "PYTORCH_INTEROP_THREADS",
        "NLI_BATCH_SIZE",
        "NLI_MAX_SEQUENCE_LENGTH",
        "NLI_MAX_CONCURRENT_REQUESTS",
    )
    @classmethod
    def validate_positive_integers(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"Setting must be greater than or equal to 1, got {v}")
        return v

    @field_validator("NLI_DEVICE")
    @classmethod
    def validate_nli_device(cls, v: str) -> str:
        clean = v.strip().lower()
        if clean != "cpu":
            raise ValueError(
                f"NLI_DEVICE must be strictly 'cpu' to reserve GPU resources for Ollama LLM inference; got '{v}'. "
                f"'cuda' and 'auto' are explicitly rejected for claim verification."
            )
        return clean

    # Cross-Document Contradiction Detection Settings (Phase 6.2)
    # Note: similarity and NLI thresholds are provisional pending controlled dataset evaluation.
    ENABLE_CONTRADICTION_DETECTION: bool = True
    CONTRADICTION_CHUNK_SIMILARITY_THRESHOLD: float = 0.62
    CONTRADICTION_STATEMENT_SIMILARITY_THRESHOLD: float = 0.55
    CONTRADICTION_MAX_CHUNK_PAIRS_PER_DOC: int = 100
    CONTRADICTION_NLI_THRESHOLD: float = 0.60
    CONTRADICTION_ASYMMETRIC_FLOOR: float = 0.35
    CONTRADICTION_MAX_STATEMENT_PAIRS: int = 500

    @field_validator(
        "CONTRADICTION_CHUNK_SIMILARITY_THRESHOLD",
        "CONTRADICTION_STATEMENT_SIMILARITY_THRESHOLD",
        "CONTRADICTION_NLI_THRESHOLD",
        "CONTRADICTION_ASYMMETRIC_FLOOR",
    )
    @classmethod
    def validate_contradiction_unit_thresholds(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Contradiction threshold must be between 0.0 and 1.0 inclusive, got {v}")
        return v

    @field_validator(
        "CONTRADICTION_MAX_CHUNK_PAIRS_PER_DOC",
        "CONTRADICTION_MAX_STATEMENT_PAIRS",
    )
    @classmethod
    def validate_contradiction_positive_caps(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"Contradiction capacity setting must be >= 1, got {v}")
        return v

    @model_validator(mode="after")
    def validate_contradiction_threshold_order(self) -> "Settings":
        if self.CONTRADICTION_ASYMMETRIC_FLOOR > self.CONTRADICTION_NLI_THRESHOLD:
            raise ValueError(
                f"CONTRADICTION_ASYMMETRIC_FLOOR ({self.CONTRADICTION_ASYMMETRIC_FLOOR}) must be <= "
                f"CONTRADICTION_NLI_THRESHOLD ({self.CONTRADICTION_NLI_THRESHOLD})."
            )
        return self



    def get_storage_path(self) -> Path:
        """Resolve storage path safely and ensure target directory exists."""
        path = Path(self.STORAGE_DIR)
        if not path.is_absolute():
            backend_root = Path(__file__).resolve().parent.parent.parent
            path = (backend_root / path).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def sync_database_url(self) -> str:
        """Return the SQLAlchemy connection URI."""
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def sanitized_database_url(self) -> str:
        """Return database URI with masked credentials for safe logging and diagnostics."""
        url = self.sync_database_url
        if "@" in url and "://" in url:
            scheme_and_auth, host_and_db = url.split("@", 1)
            scheme, auth = scheme_and_auth.split("://", 1)
            user = auth.split(":", 1)[0] if ":" in auth else auth
            return f"{scheme}://{user}:***@{host_and_db}"
        return url


settings = Settings()
