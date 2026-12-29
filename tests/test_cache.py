"""Day 4 tests for deterministic Redis cache keys and CacheService resilience."""

from unittest.mock import AsyncMock

import pytest

from app.services.cache_service import CacheService, build_cache_key


def test_build_cache_key_is_deterministic_and_sensitive() -> None:
    """Normalized equivalent prompts match; differing model/prompt/temp change the key."""
    key_a = build_cache_key("Hello world", "gpt-4o-mini", temperature=0.7)
    key_b = build_cache_key("  hello   world?!  ", "gpt-4o-mini", temperature=0.7)
    key_other_model = build_cache_key("Hello world", "gpt-4o", temperature=0.7)
    key_other_temp = build_cache_key("Hello world", "gpt-4o-mini", temperature=0.2)
    key_other_prompt = build_cache_key("Goodbye world", "gpt-4o-mini", temperature=0.7)

    assert key_a == key_b
    assert key_a != key_other_model
    assert key_a != key_other_temp
    assert key_a != key_other_prompt
    assert key_a.startswith("llm_cache:")


@pytest.mark.asyncio
async def test_cache_service_set_and_get_json() -> None:
    """CacheService stores and retrieves serialized JSON using TTL."""
    fake_redis = AsyncMock()
    fake_redis.get.return_value = '{"response_text": "cached hello"}'
    fake_redis.set.return_value = True

    service = CacheService(client=fake_redis, ttl_seconds=120, enabled=True)
    stored = await service.set_json("k1", {"response_text": "cached hello"})
    loaded = await service.get_json("k1")

    assert stored is True
    assert loaded == {"response_text": "cached hello"}
    fake_redis.set.assert_awaited_once()


@pytest.mark.asyncio
async def test_cache_service_degrades_gracefully_on_redis_error() -> None:
    """Redis failures return None / False instead of crashing requests."""
    broken_redis = AsyncMock()
    broken_redis.get.side_effect = ConnectionError("redis down")
    broken_redis.set.side_effect = ConnectionError("redis down")

    service = CacheService(client=broken_redis, enabled=True)
    assert await service.get_json("k1") is None
    assert await service.set_json("k1", {"ok": True}) is False
