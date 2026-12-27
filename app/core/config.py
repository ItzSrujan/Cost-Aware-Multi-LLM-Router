"""Application configuration loaded from environment variables and .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, validated runtime settings for the LLM Router service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = "cost-aware-multi-llm-router"
    app_env: str = "development"
    app_version: str = "0.1.0"
    debug: bool = False

    # Logging
    log_level: str = "INFO"
    log_json: bool = False

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # PostgreSQL (async SQLAlchemy URL using asyncpg)
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/llm_router"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_connect_timeout_seconds: float = 2.0

    # Decision classifier (pplx via OpenRouter /api/v1/decisions)
    default_classifier: str = "pplx"
    pplx_api_url: str = "https://openrouter.ai/api/v1/decisions"
    pplx_model: str = "perplexity/pplx-decider-flash-v1.3:free"
    classifier_timeout_seconds: float = 15.0
    classifier_fallback_to_local: bool = True

    # Routing engine (Day 3)
    default_routing_strategy: str = "balanced"
    confidence_fallback_threshold: float = 0.65

    # LLM Gateway & caching (Day 4)
    llm_timeout_seconds: float = 30.0
    llm_allow_mock_fallback: bool = True
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600

    # Reliability & circuit breaker (Day 5)
    retry_max_attempts: int = 2
    retry_backoff_seconds: float = 0.25
    circuit_failure_threshold: int = 3
    circuit_recovery_seconds: float = 30.0

    # External provider keys (populated in later days)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_app_name: str = "cost-aware-multi-llm-router"

    # Observability (Day 5)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
