"""Prometheus metrics registry and helper recorders for the LLM Router."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.services.fallback_service import CircuitState

_STATE_TO_VALUE = {
    CircuitState.CLOSED: 0,
    CircuitState.HALF_OPEN: 1,
    CircuitState.OPEN: 2,
}

REQUESTS_TOTAL = Counter(
    "llm_router_requests_total",
    "Total number of routed generation requests.",
    ["model_id", "tier", "complexity", "cache_hit", "status"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "llm_router_latency_seconds",
    "End-to-end latency of /generate requests in seconds.",
    ["model_id", "tier", "cache_hit"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)

CACHE_HITS_TOTAL = Counter(
    "llm_router_cache_hits_total",
    "Total number of Redis cache hits on /generate.",
    ["model_id"],
)

TOKENS_TOTAL = Counter(
    "llm_router_tokens_total",
    "Total prompt and completion tokens processed.",
    ["model_id", "token_type"],
)

COST_USD_TOTAL = Counter(
    "llm_router_cost_usd_total",
    "Cumulative estimated USD cost of LLM calls.",
    ["model_id", "tier"],
)

SAVINGS_USD_TOTAL = Counter(
    "llm_router_savings_usd_total",
    "Cumulative estimated USD saved compared to the premium baseline model.",
)

FALLBACKS_TOTAL = Counter(
    "llm_router_fallbacks_total",
    "Number of requests served by a fallback model instead of the primary choice.",
    ["primary_model", "used_model"],
)

CIRCUIT_BREAKER_STATE = Gauge(
    "llm_router_circuit_state",
    "Circuit breaker state per model (0=closed, 1=half_open, 2=open).",
    ["model_id"],
)


def record_generation_metrics(
    *,
    model_id: str,
    tier: str,
    complexity: str,
    cache_hit: bool,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    savings_usd: float,
    status: str = "ok",
    primary_model: str | None = None,
    fallback_used: bool = False,
) -> None:
    """Record counters and latency histograms for a completed /generate request."""
    cache_label = "true" if cache_hit else "false"
    REQUESTS_TOTAL.labels(
        model_id=model_id,
        tier=tier,
        complexity=complexity,
        cache_hit=cache_label,
        status=status,
    ).inc()
    REQUEST_LATENCY_SECONDS.labels(
        model_id=model_id,
        tier=tier,
        cache_hit=cache_label,
    ).observe(max(latency_ms / 1000.0, 0.0))

    if cache_hit:
        CACHE_HITS_TOTAL.labels(model_id=model_id).inc()
    else:
        TOKENS_TOTAL.labels(model_id=model_id, token_type="prompt").inc(prompt_tokens)
        TOKENS_TOTAL.labels(model_id=model_id, token_type="completion").inc(completion_tokens)
        if cost_usd > 0:
            COST_USD_TOTAL.labels(model_id=model_id, tier=tier).inc(cost_usd)

    if savings_usd > 0:
        SAVINGS_USD_TOTAL.inc(savings_usd)

    if fallback_used and primary_model:
        FALLBACKS_TOTAL.labels(primary_model=primary_model, used_model=model_id).inc()


def update_circuit_gauge(model_id: str, state: CircuitState) -> None:
    """Sync the Prometheus gauge for a model's circuit breaker state."""
    CIRCUIT_BREAKER_STATE.labels(model_id=model_id).set(_STATE_TO_VALUE.get(state, 0))


def render_metrics() -> tuple[bytes, str]:
    """Serialize all registered Prometheus metrics for the /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
