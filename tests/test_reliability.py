"""Day 5 tests for circuit breaker, retry/backoff, fallback chain, and Langfuse hook."""

import pytest

from app.core.exceptions import ProviderError
from app.llm.base import LLMResponse, TokenUsage
from app.router.model_registry import ModelSpec, ModelTier
from app.services.fallback_service import CircuitBreaker, CircuitState, FallbackService
from app.services.metrics_service import TracingService


def _model(model_id: str, tier: ModelTier = ModelTier.CHEAP) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        provider="openrouter",
        tier=tier,
        input_cost_per_1k=0.0001,
        output_cost_per_1k=0.0004,
        avg_latency_ms=400.0,
        max_context_tokens=128_000,
        quality_score=0.8,
    )


def _response(model_id: str) -> LLMResponse:
    return LLMResponse(
        text=f"reply from {model_id}",
        model_id=model_id,
        provider="openrouter",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=10),
        latency_ms=20.0,
        mock_used=True,
    )


def test_circuit_breaker_lifecycle_closed_open_half_open_closed() -> None:
    """Verify full circuit breaker transition cycle using a fake clock."""
    now = 0.0
    cb = CircuitBreaker(failure_threshold=2, recovery_seconds=10.0, clock=lambda: now)

    assert cb.get_state("m1") is CircuitState.CLOSED
    assert cb.allow_request("m1") is True

    cb.record_failure("m1", "err1")
    assert cb.get_state("m1") is CircuitState.CLOSED

    cb.record_failure("m1", "err2")
    assert cb.get_state("m1") is CircuitState.OPEN
    assert cb.allow_request("m1") is False

    # Advance past recovery window -> HALF_OPEN
    now = 11.0
    assert cb.get_state("m1") is CircuitState.HALF_OPEN
    assert cb.allow_request("m1") is True

    # Healthy probe closes the circuit again
    cb.record_success("m1")
    assert cb.get_state("m1") is CircuitState.CLOSED


@pytest.mark.asyncio
async def test_fallback_service_retries_then_falls_back_to_next_model() -> None:
    """Primary fails twice -> retries exhausted -> secondary model succeeds."""
    m1 = _model("primary-model", ModelTier.CHEAP)
    m2 = _model("backup-model", ModelTier.BALANCED)
    service = FallbackService(
        max_retries=2,
        backoff_seconds=0.0,
        circuit_breaker=CircuitBreaker(failure_threshold=3, recovery_seconds=30.0),
    )

    calls: list[str] = []

    async def fake_invoke(model: ModelSpec) -> LLMResponse:
        calls.append(model.model_id)
        if model.model_id == "primary-model":
            raise ProviderError("404 model unavailable")
        return _response(model.model_id)

    result = await service.execute([m1, m2], fake_invoke)

    assert calls == ["primary-model", "primary-model", "backup-model"]
    assert result.used_model.model_id == "backup-model"
    assert result.fallback_used is True
    assert len(result.attempts) == 3


@pytest.mark.asyncio
async def test_fallback_service_skips_open_circuit_and_raises_if_all_fail() -> None:
    """Models with OPEN circuits are skipped; all failing raises ProviderError."""
    cb = CircuitBreaker(failure_threshold=1, recovery_seconds=60.0)
    cb.record_failure("dead-model", "down")

    service = FallbackService(max_retries=1, backoff_seconds=0.0, circuit_breaker=cb)

    async def always_fail(model: ModelSpec) -> LLMResponse:
        raise ProviderError("boom")

    with pytest.raises(ProviderError):
        await service.execute([_model("dead-model"), _model("other-model")], always_fail)


@pytest.mark.asyncio
async def test_tracing_service_is_noop_without_keys() -> None:
    """Langfuse tracing returns False gracefully when API keys are empty."""
    tracer = TracingService(public_key="", secret_key="")
    assert tracer.enabled is False
    emitted = await tracer.record_trace(
        name="test",
        query="hi",
        output="hello",
        metadata={},
    )
    assert emitted is False


def test_tracing_service_builds_nested_otlp_child_spans() -> None:
    """Child spans share the root traceId and link via parentSpanId."""
    tracer = TracingService(public_key="pk", secret_key="sk")
    payload = tracer.build_otlp_payload(
        name="llm_router.generate",
        query="What is Python?",
        output="A programming language.",
        metadata={"latency_ms": 500.0, "cache_hit": False},
        child_spans=[
            {"name": "pplx.classify", "duration_ms": 100.0, "observation_type": "span"},
            {
                "name": "llm.generate",
                "duration_ms": 350.0,
                "observation_type": "generation",
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "usage_details": {"input": 10, "output": 20, "total": 30},
            },
        ],
    )
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 3
    root = spans[0]
    assert "parentSpanId" not in root
    for child in spans[1:]:
        assert child["traceId"] == root["traceId"]
        assert child["parentSpanId"] == root["spanId"]
