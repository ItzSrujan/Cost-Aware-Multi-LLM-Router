"""Day 1 API tests covering the /health endpoint and request middleware."""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.llm.base import LLMResponse, TokenUsage
from app.main import app


@pytest.mark.asyncio
async def test_health_ok_when_dependencies_up() -> None:
    """GET /health returns 200 and status='ok' when Postgres and Redis are up."""
    with (
        patch("app.api.routes.check_database_health", new=AsyncMock(return_value=(True, "ok"))),
        patch("app.api.routes.check_redis_health", new=AsyncMock(return_value=(True, "ok"))),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["dependencies"]["postgres"]["status"] == "up"
    assert body["dependencies"]["redis"]["status"] == "up"
    assert "x-request-id" in response.headers


@pytest.mark.asyncio
async def test_health_degraded_when_dependency_down() -> None:
    """GET /health returns 503 and status='degraded' when Redis is unreachable."""
    with (
        patch("app.api.routes.check_database_health", new=AsyncMock(return_value=(True, "ok"))),
        patch(
            "app.api.routes.check_redis_health",
            new=AsyncMock(return_value=(False, "Connection refused")),
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["dependencies"]["postgres"]["status"] == "up"
    assert body["dependencies"]["redis"]["status"] == "down"
    assert body["dependencies"]["redis"]["detail"] == "Connection refused"


@pytest.mark.asyncio
async def test_classify_endpoint_default_pplx() -> None:
    """POST /classify returns normalized decision metadata using default classifier."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/classify",
            json={"query": "Design a distributed cache with Redis and explain trade-offs."},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["classifier_name"] == "pplx"
    assert body["complexity"] in {"easy", "medium", "hard"}
    assert body["task_type"] == "reasoning"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["latency_ms"] >= 0.0


@pytest.mark.asyncio
async def test_classify_endpoint_pplx_override() -> None:
    """POST /classify honors explicit classifier='pplx' override."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/classify",
            json={"query": "What is 2 + 2?", "classifier": "pplx"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["classifier_name"] == "pplx"
    assert body["complexity"] == "easy"
    assert body["task_type"] == "math"


@pytest.mark.asyncio
async def test_classify_endpoint_rejects_empty_query() -> None:
    """POST /classify returns 422 for an empty query string."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/classify", json={"query": ""})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_models_endpoint_lists_registry() -> None:
    """GET /models returns the registered LLMs."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/models")

    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 3
    assert len(body["models"]) == body["count"]


@pytest.mark.asyncio
async def test_route_endpoint_end_to_end() -> None:
    """POST /route classifies and returns a selected model with fallbacks."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/route",
            json={
                "query": "What is 10 + 20?",
                "strategy": "cost_optimized",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["classification"]["complexity"] == "easy"
    assert body["target_tier"] == "cheap"
    assert body["selected_model"]["tier"] == "cheap"
    assert len(body["fallback_models"]) >= 1


@pytest.mark.asyncio
async def test_route_endpoint_returns_422_on_impossible_constraints() -> None:
    """POST /route returns 422 when no model satisfies constraints."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/route",
            json={
                "query": "Explain HTTP.",
                "constraints": {"max_latency_ms": 10.0},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"] == "routing_error"


@pytest.mark.asyncio
async def test_generate_endpoint_miss_then_cache_hit() -> None:
    """POST /generate executes mock provider on miss, then serves cached response on hit."""
    store: dict[str, dict] = {}

    async def fake_get_json(key: str):
        return store.get(key)

    async def fake_set_json(key: str, value: dict, ttl_seconds: int | None = None):
        store[key] = value
        return True

    fake_llm_response = LLMResponse(
        text="[mock:openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free] 5 + 5 = 10",
        model_id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        provider="openrouter",
        usage=TokenUsage(prompt_tokens=12, completion_tokens=10),
        latency_ms=25.0,
        mock_used=True,
    )

    with (
        patch("app.services.cache_service.CacheService.get_json", side_effect=fake_get_json),
        patch("app.services.cache_service.CacheService.set_json", side_effect=fake_set_json),
        patch("app.api.routes._persist_request_log", new=AsyncMock(return_value=None)),
        patch(
            "app.llm.provider.MultiProviderGateway.generate",
            new=AsyncMock(return_value=fake_llm_response),
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = await client.post(
                "/generate",
                json={"query": "What is 5 + 5?", "strategy": "cost_optimized"},
            )
            second = await client.post(
                "/generate",
                json={"query": "What is 5 + 5?", "strategy": "cost_optimized"},
            )

    assert first.status_code == 200
    first_body = first.json()
    assert first_body["cache_hit"] is False
    assert first_body["mock_used"] is True
    assert first_body["cost"]["total_cost_usd"] >= 0.0
    assert first_body["cost"]["estimated_savings_usd"] >= 0.0

    assert second.status_code == 200
    second_body = second.json()
    assert second_body["cache_hit"] is True
    assert second_body["cost"]["total_cost_usd"] == 0.0
    assert second_body["response_text"] == first_body["response_text"]


@pytest.mark.asyncio
async def test_metrics_and_circuit_breakers_endpoints() -> None:
    """GET /metrics returns Prometheus text; GET /circuit-breakers returns JSON."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        metrics_resp = await client.get("/metrics")
        cb_resp = await client.get("/circuit-breakers")

    assert metrics_resp.status_code == 200
    assert "llm_router_requests_total" in metrics_resp.text
    assert cb_resp.status_code == 200
    assert isinstance(cb_resp.json(), dict)
