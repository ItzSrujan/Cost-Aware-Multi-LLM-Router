"""Async Redis client lifecycle and exact-match response caching service."""

import hashlib
import json
from typing import Any

import redis.asyncio as redis

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_redis_client: redis.Redis | None = None


def get_redis_client() -> redis.Redis:
    """Return a lazily initialized async Redis client singleton."""
    global _redis_client
    if _redis_client is None:
        settings = get_settings()
        _redis_client = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=settings.redis_connect_timeout_seconds,
            socket_timeout=settings.redis_connect_timeout_seconds,
        )
    return _redis_client


async def check_redis_health() -> tuple[bool, str]:
    """Ping Redis to verify connectivity."""
    try:
        client = get_redis_client()
        pong = await client.ping()
        return (True, "ok") if pong else (False, "unexpected ping response")
    except Exception as exc:
        logger.warning("redis_health_check_failed", error=str(exc))
        return False, str(exc)


async def close_redis() -> None:
    """Gracefully close the global Redis connection pool."""
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None
        logger.info("redis_client_closed")


def _normalize_text(text: str) -> str:
    """Lowercase, collapse whitespace, and strip trailing punctuation for cache matching."""
    collapsed = " ".join(text.lower().split())
    return collapsed.rstrip("?!.,;:")


def build_cache_key(
    prompt: str,
    model_id: str,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    prefix: str = "llm_cache",
) -> str:
    """Create a deterministic SHA-256 Redis key for an LLM request."""
    normalized = {
        "prompt": _normalize_text(prompt),
        "model_id": model_id.strip().lower(),
        "system_prompt": _normalize_text(system_prompt or ""),
        "temperature": round(temperature, 3),
    }
    digest = hashlib.sha256(
        json.dumps(normalized, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return f"{prefix}:{digest}"


class CacheService:
    """Exact-match Redis JSON cache with graceful degradation on Redis errors."""

    def __init__(
        self,
        client: redis.Redis | None = None,
        ttl_seconds: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        settings = get_settings()
        self._client = client
        self._ttl_seconds = (
            ttl_seconds if ttl_seconds is not None else settings.cache_ttl_seconds
        )
        self._enabled = enabled if enabled is not None else settings.cache_enabled

    def _get_client(self) -> redis.Redis:
        return self._client if self._client is not None else get_redis_client()

    async def get_json(self, key: str) -> dict[str, Any] | None:
        """Fetch a cached JSON payload, returning None on miss or Redis error."""
        if not self._enabled:
            return None
        try:
            raw = await self._get_client().get(key)
            if not raw:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("cache_get_failed", key=key, error=str(exc))
            return None

    async def set_json(
        self,
        key: str,
        value: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> bool:
        """Store a JSON payload in Redis with TTL, returning False on error."""
        if not self._enabled:
            return False
        ttl = ttl_seconds if ttl_seconds is not None else self._ttl_seconds
        try:
            await self._get_client().set(key, json.dumps(value), ex=ttl)
            return True
        except Exception as exc:
            logger.warning("cache_set_failed", key=key, error=str(exc))
            return False


_cache_service: CacheService | None = None


def get_cache_service() -> CacheService:
    """Return a singleton CacheService instance for FastAPI DI."""
    global _cache_service
    if _cache_service is None:
        _cache_service = CacheService()
    return _cache_service
