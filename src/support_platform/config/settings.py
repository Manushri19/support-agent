"""Application configuration validated on startup via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "support-platform"
    app_env: str = "development"
    log_level: str = "INFO"
    log_format: str = "json"

    database_url: str = Field(
        default="postgresql+psycopg://support:support@localhost:5432/support_platform",
        description="SQLAlchemy async database URL.",
    )
    database_pool_size: int = Field(default=10, ge=1, le=100)
    database_max_overflow: int = Field(default=20, ge=0, le=100)
    database_pool_timeout_seconds: int = Field(default=30, ge=1, le=120)
    database_pool_recycle_seconds: int = Field(default=1800, ge=60)
    database_echo: bool = False

    credentials_encryption_key: SecretStr = Field(
        default=SecretStr("dev-only-override-with-real-fernet-key-in-env"),
    )
    jwt_secret_key: SecretStr = Field(
        default=SecretStr("dev-only-override-with-strong-jwt-secret-key"),
    )
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)

    session_cookie_name: str = "sp_session"
    csrf_cookie_name: str = "sp_csrf"
    csrf_header_name: str = "X-CSRF-Token"
    cookie_secure: bool = True
    cookie_samesite: str = "lax"
    session_ttl_minutes: int = Field(default=480, ge=5, le=10080)
    invitation_ttl_hours: int = Field(default=72, ge=1, le=720)
    auth_max_failed_attempts: int = Field(default=5, ge=1, le=50)
    auth_lockout_seconds: int = Field(default=900, ge=30, le=86400)
    auth_ip_rate_limit_max: int = Field(default=20, ge=1, le=500)
    auth_ip_rate_limit_window_seconds: int = Field(default=60, ge=5, le=3600)

    embedding_model: str = "openai/BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = Field(default=384, ge=64, le=4096)
    embedding_version: str = "bge-small-en-v1.5-v1"
    embedding_api_base: str | None = "http://localhost:8081/v1"
    embedding_api_key: SecretStr | None = None
    embedding_timeout_seconds: int = Field(default=30, ge=1, le=300)
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    knowledge_chunk_size: int = Field(default=1000, ge=100, le=8000)
    knowledge_chunk_overlap: int = Field(default=150, ge=0, le=2000)
    knowledge_max_file_bytes: int = Field(default=26_214_400, ge=1024, le=104_857_600)

    retrieval_default_top_k: int = Field(default=6, ge=1, le=50)
    retrieval_max_top_k: int = Field(default=20, ge=1, le=50)
    retrieval_vector_candidate_limit: int = Field(default=25, ge=1, le=200)
    retrieval_fts_candidate_limit: int = Field(default=25, ge=1, le=200)
    retrieval_max_candidate_limit: int = Field(default=100, ge=1, le=200)
    retrieval_rrf_k: int = Field(default=60, ge=1, le=1000)
    retrieval_vector_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    retrieval_fts_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    retrieval_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    retrieval_min_vector_similarity: float = Field(default=0.25, ge=0.0, le=1.0)
    retrieval_rerank_candidate_limit: int = Field(default=20, ge=1, le=100)
    retrieval_reranker_backend: str = "none"
    retrieval_reranker_api_base: str | None = None
    retrieval_reranker_api_key: SecretStr | None = None
    retrieval_reranker_model: str = "BAAI/bge-reranker-base"
    retrieval_reranker_timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)
    retrieval_reranker_fail_open: bool = True
    retrieval_strict_embedding_model_match: bool = False

    storage_backend: str = "minio"
    storage_local_root: str = "./data/storage"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: SecretStr = Field(default=SecretStr("minioadmin"))
    minio_bucket: str = "support-platform"
    minio_secure: bool = False

    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    email_imap_timeout_seconds: int = Field(default=20, ge=1, le=120)
    email_smtp_timeout_seconds: int = Field(default=20, ge=1, le=120)
    email_poll_interval_seconds: int = Field(default=15, ge=1, le=3600)
    email_sync_batch_limit: int = Field(default=50, ge=1, le=500)

    llm_model: str = "openai/LFM3-Omni"
    llm_api_base: str | None = "http://localhost:9931/v1"
    llm_api_key: SecretStr | None = None
    llm_response_format_mode: str = "auto"
    llm_timeout_seconds: int = Field(default=60, ge=1, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1200, ge=128, le=16384)

    agent_evidence_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    agent_min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    agent_max_history_messages: int = Field(default=10, ge=1, le=50)

    langgraph_checkpointer_pool_min_size: int = Field(default=1, ge=1, le=20)
    langgraph_checkpointer_pool_max_size: int = Field(default=10, ge=1, le=100)
    langgraph_strict_msgpack: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached startup-validated settings instance."""
    return Settings()
