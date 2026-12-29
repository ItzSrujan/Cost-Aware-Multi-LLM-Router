"""API route definitions for the Cost-Aware Multi-LLM Router."""

import time
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    DependencyStatus,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelListResponse,
    RequestLogItem,
    RequestLogsResponse,
    RouteRequest,
    RouteResponse,
)
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.database import AsyncSessionLocal, check_database_health
from app.db.models import RequestLog
from app.db.repository import RequestLogRepository
from app.decision.classifier_service import ClassifierService, get_classifier_service
from app.llm.base import LLMRequest, TokenUsage
from app.llm.provider import MultiProviderGateway, get_llm_gateway
from app.monitoring.prometheus import (
    record_generation_metrics,
    render_metrics,
    update_circuit_gauge,
)
from app.router.model_registry import ModelRegistry, ModelSpec, get_model_registry
from app.router.routing_engine import RoutingEngine, get_routing_engine
from app.services.cache_service import (
    CacheService,
    build_cache_key,
    check_redis_health,
    get_cache_service,
)
from app.services.cost_tracker import CostBreakdown, calculate_cost
from app.services.fallback_service import FallbackService, get_fallback_service
from app.services.metrics_service import TracingService, get_tracing_service

router = APIRouter()
logger = get_logger(__name__)


async def _persist_request_log(
    *,
    query_text: str,
    complexity: str,
    task_type: str,
    classifier_name: str,
    confidence: float,
    selected_model: str,
    provider: str,
    cache_hit: bool,
    prompt_tokens: int,
    completion_tokens: int,
    total_cost_usd: float,
    latency_ms: float,
) -> None:
    """Best-effort write to PostgreSQL `request_logs`; never breaks /generate."""
    try:
        async with AsyncSessionLocal() as session:
            repo = RequestLogRepository(session)
            await repo.create(
                RequestLog(
                    query_text=query_text,
                    complexity=complexity,
                    task_type=task_type,
                    classifier_name=classifier_name,
                    confidence=confidence,
                    selected_model=selected_model,
                    provider=provider,
                    cache_hit=cache_hit,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_cost_usd=total_cost_usd,
                    latency_ms=latency_ms,
                )
            )
    except Exception as exc:
        logger.warning("request_log_persist_failed", error=str(exc))


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service and dependency health check",
    tags=["infrastructure"],
)
async def health_check(response: Response) -> HealthResponse:
    """Verify that the API, PostgreSQL, and Redis are reachable.

    Returns HTTP 200 when all dependencies are up, or HTTP 503 (`degraded`)
    if any dependency fails its health ping.
    """
    settings = get_settings()

    db_ok, db_detail = await check_database_health()
    redis_ok, redis_detail = await check_redis_health()

    overall_ok = db_ok and redis_ok
    if not overall_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if overall_ok else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        dependencies={
            "postgres": DependencyStatus(status="up" if db_ok else "down", detail=db_detail),
            "redis": DependencyStatus(status="up" if redis_ok else "down", detail=redis_detail),
        },
    )


@router.post(
    "/classify",
    response_model=ClassifyResponse,
    summary="Classify query complexity and task type",
    tags=["decision"],
)
async def classify_query(
    payload: ClassifyRequest,
    service: Annotated[ClassifierService, Depends(get_classifier_service)],
) -> ClassifyResponse:
    """Run the pplx decision classifier (`perplexity/pplx-decider-flash-v1.3:free`)."""
    result = await service.classify(query=payload.query, classifier=payload.classifier)
    return ClassifyResponse(
        query=payload.query,
        complexity=result.complexity,
        task_type=result.task_type,
        confidence=result.confidence,
        reasoning=result.reasoning,
        classifier_name=result.classifier_name,
        latency_ms=result.latency_ms,
        fallback_used=result.fallback_used,
    )


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List registered LLMs and their capabilities",
    tags=["routing"],
)
async def list_models(
    registry: Annotated[ModelRegistry, Depends(get_model_registry)],
) -> ModelListResponse:
    """Return all enabled models in the routing registry."""
    models = registry.list_all()
    return ModelListResponse(count=len(models), models=models)


@router.post(
    "/route",
    response_model=RouteResponse,
    summary="Classify a query and select the optimal LLM",
    tags=["routing"],
)
async def route_query(
    payload: RouteRequest,
    engine: Annotated[RoutingEngine, Depends(get_routing_engine)],
) -> RouteResponse:
    """Run classification followed by policy-driven model selection."""
    decision = await engine.route(
        query=payload.query,
        classifier=payload.classifier,
        strategy=payload.strategy,
        constraints=payload.constraints,
    )
    c = decision.classification
    return RouteResponse(
        query=payload.query,
        classification=ClassifyResponse(
            query=payload.query,
            complexity=c.complexity,
            task_type=c.task_type,
            confidence=c.confidence,
            reasoning=c.reasoning,
            classifier_name=c.classifier_name,
            latency_ms=c.latency_ms,
            fallback_used=c.fallback_used,
        ),
        strategy=decision.strategy,
        target_tier=decision.target_tier,
        escalated_due_to_low_confidence=decision.escalated_due_to_low_confidence,
        selected_model=decision.selected_model,
        fallback_models=decision.fallback_models,
        reason=decision.reason,
    )


@router.get(
    "/metrics",
    summary="Prometheus metrics scrape endpoint",
    tags=["observability"],
)
async def prometheus_metrics() -> Response:
    """Expose Prometheus counters, gauges, and histograms."""
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)


@router.get(
    "/logs",
    response_model=RequestLogsResponse,
    summary="List recent routed query logs from PostgreSQL",
    tags=["observability"],
)
async def list_request_logs(
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> RequestLogsResponse:
    """Return the most recent rows stored in the `request_logs` table."""
    async with AsyncSessionLocal() as session:
        repo = RequestLogRepository(session)
        rows = await repo.list_recent(limit=limit)
    items = [
        RequestLogItem(
            id=row.id,
            query_text=row.query_text,
            complexity=row.complexity,
            task_type=row.task_type,
            classifier_name=row.classifier_name,
            confidence=row.confidence,
            selected_model=row.selected_model,
            provider=row.provider,
            cache_hit=row.cache_hit,
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            total_cost_usd=row.total_cost_usd,
            latency_ms=row.latency_ms,
            created_at=row.created_at,
        )
        for row in rows
    ]
    return RequestLogsResponse(count=len(items), logs=items)


@router.get(
    "/circuit-breakers",
    summary="Inspect per-model circuit breaker states",
    tags=["observability"],
)
async def circuit_breakers(
    fallback_service: Annotated[FallbackService, Depends(get_fallback_service)],
) -> dict[str, dict[str, object]]:
    """Return current circuit breaker states for all tracked models."""
    return fallback_service.circuit_breaker.snapshot()


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Classify, route, cache, and generate a response from the selected LLM",
    tags=["gateway"],
)
async def generate_response(
    payload: GenerateRequest,
    engine: Annotated[RoutingEngine, Depends(get_routing_engine)],
    registry: Annotated[ModelRegistry, Depends(get_model_registry)],
    gateway: Annotated[MultiProviderGateway, Depends(get_llm_gateway)],
    cache: Annotated[CacheService, Depends(get_cache_service)],
    fallback_service: Annotated[FallbackService, Depends(get_fallback_service)],
    tracing: Annotated[TracingService, Depends(get_tracing_service)],
) -> GenerateResponse:
    """End-to-end gateway: classify -> route -> cache -> retry/fallback -> cost -> metrics."""
    start = time.perf_counter()

    decision = await engine.route(
        query=payload.query,
        classifier=payload.classifier,
        strategy=payload.strategy,
        constraints=payload.constraints,
    )
    selected = decision.selected_model
    c = decision.classification

    classification_payload = ClassifyResponse(
        query=payload.query,
        complexity=c.complexity,
        task_type=c.task_type,
        confidence=c.confidence,
        reasoning=c.reasoning,
        classifier_name=c.classifier_name,
        latency_ms=c.latency_ms,
        fallback_used=c.fallback_used,
    )

    cache_key = build_cache_key(
        prompt=payload.query,
        model_id=selected.model_id,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
    )

    if not payload.bypass_cache:
        cached = await cache.get_json(cache_key)
        if cached is not None:
            usage = TokenUsage(
                prompt_tokens=int(cached.get("prompt_tokens", 0)),
                completion_tokens=int(cached.get("completion_tokens", 0)),
            )
            baseline = registry.get("nvidia/nemotron-3-ultra-550b-a55b:free")
            baseline_ref = calculate_cost(selected, usage, baseline_model=baseline)
            cost = CostBreakdown(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                input_cost_usd=0.0,
                output_cost_usd=0.0,
                total_cost_usd=0.0,
                baseline_cost_usd=baseline_ref.baseline_cost_usd,
                estimated_savings_usd=baseline_ref.baseline_cost_usd or baseline_ref.total_cost_usd,
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            record_generation_metrics(
                model_id=selected.model_id,
                tier=decision.target_tier.value,
                complexity=c.complexity.value,
                cache_hit=True,
                latency_ms=elapsed_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost_usd=0.0,
                savings_usd=cost.estimated_savings_usd,
            )
            await _persist_request_log(
                query_text=payload.query,
                complexity=c.complexity.value,
                task_type=c.task_type.value,
                classifier_name=c.classifier_name,
                confidence=c.confidence,
                selected_model=selected.model_id,
                provider=selected.provider,
                cache_hit=True,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_cost_usd=0.0,
                latency_ms=elapsed_ms,
            )
            await tracing.record_trace(
                name="llm_router.generate",
                query=payload.query,
                output=str(cached["response_text"]),
                metadata={
                    "complexity": c.complexity.value,
                    "task_type": c.task_type.value,
                    "strategy": decision.strategy.value,
                    "primary_model": selected.model_id,
                    "used_model": selected.model_id,
                    "cache_hit": True,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "total_cost_usd": 0.0,
                    "estimated_savings_usd": cost.estimated_savings_usd,
                    "latency_ms": elapsed_ms,
                },
                child_spans=[
                    {
                        "name": "pplx.classify",
                        "observation_type": "span",
                        "duration_ms": c.latency_ms,
                        "input": payload.query,
                        "output": f"{c.complexity.value}/{c.task_type.value} ({c.confidence:.2f})",
                        "metadata": {
                            "classifier": c.classifier_name,
                            "fallback_used": c.fallback_used,
                        },
                    },
                    {
                        "name": "router.select",
                        "observation_type": "span",
                        "duration_ms": 0.1,
                        "output": f"{selected.provider}/{selected.model_id}",
                        "metadata": {
                            "strategy": decision.strategy.value,
                            "target_tier": decision.target_tier.value,
                            "escalated": decision.escalated_due_to_low_confidence,
                        },
                    },
                    {
                        "name": "cache.redis_lookup",
                        "observation_type": "span",
                        "duration_ms": max(0.0, elapsed_ms - c.latency_ms - 0.1),
                        "output": "HIT",
                        "metadata": {"cache_key": cache_key, "cache_hit": True},
                    },
                ],
            )
            return GenerateResponse(
                query=payload.query,
                response_text=str(cached["response_text"]),
                selected_model=selected,
                target_tier=decision.target_tier,
                strategy=decision.strategy,
                classification=classification_payload,
                cost=cost,
                cache_hit=True,
                mock_used=bool(cached.get("mock_used", False)),
                fallback_model_used=False,
                attempts_count=1,
                latency_ms=elapsed_ms,
                routing_reason=decision.reason,
            )

    candidate_chain = [selected, *decision.fallback_models]

    async def _invoke_model(model: ModelSpec):
        return await gateway.generate(
            model.provider,
            LLMRequest(
                model_id=model.model_id,
                prompt=payload.query,
                system_prompt=payload.system_prompt,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            ),
        )

    exec_result = await fallback_service.execute(candidate_chain, _invoke_model)
    used_model = exec_result.used_model
    llm_response = exec_result.response

    for model in candidate_chain:
        update_circuit_gauge(
            model.model_id,
            fallback_service.circuit_breaker.get_state(model.model_id),
        )

    baseline = registry.get("nvidia/nemotron-3-ultra-550b-a55b:free")
    cost = calculate_cost(used_model, llm_response.usage, baseline_model=baseline)

    await cache.set_json(
        cache_key,
        {
            "response_text": llm_response.text,
            "prompt_tokens": llm_response.usage.prompt_tokens,
            "completion_tokens": llm_response.usage.completion_tokens,
            "mock_used": llm_response.mock_used,
        },
    )

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    record_generation_metrics(
        model_id=used_model.model_id,
        tier=used_model.tier.value,
        complexity=c.complexity.value,
        cache_hit=False,
        latency_ms=elapsed_ms,
        prompt_tokens=llm_response.usage.prompt_tokens,
        completion_tokens=llm_response.usage.completion_tokens,
        cost_usd=cost.total_cost_usd,
        savings_usd=cost.estimated_savings_usd,
        primary_model=selected.model_id,
        fallback_used=exec_result.fallback_used,
    )
    await _persist_request_log(
        query_text=payload.query,
        complexity=c.complexity.value,
        task_type=c.task_type.value,
        classifier_name=c.classifier_name,
        confidence=c.confidence,
        selected_model=used_model.model_id,
        provider=used_model.provider,
        cache_hit=False,
        prompt_tokens=llm_response.usage.prompt_tokens,
        completion_tokens=llm_response.usage.completion_tokens,
        total_cost_usd=cost.total_cost_usd,
        latency_ms=elapsed_ms,
    )
    await tracing.record_trace(
        name="llm_router.generate",
        query=payload.query,
        output=llm_response.text,
        metadata={
            "complexity": c.complexity.value,
            "task_type": c.task_type.value,
            "strategy": decision.strategy.value,
            "primary_model": selected.model_id,
            "used_model": used_model.model_id,
            "cache_hit": False,
            "fallback_model_used": exec_result.fallback_used,
            "attempts_count": len(exec_result.attempts),
            "prompt_tokens": llm_response.usage.prompt_tokens,
            "completion_tokens": llm_response.usage.completion_tokens,
            "total_tokens": llm_response.usage.total_tokens,
            "total_cost_usd": cost.total_cost_usd,
            "estimated_savings_usd": cost.estimated_savings_usd,
            "latency_ms": elapsed_ms,
        },
        child_spans=[
            {
                "name": "pplx.classify",
                "observation_type": "span",
                "duration_ms": c.latency_ms,
                "input": payload.query,
                "output": f"{c.complexity.value}/{c.task_type.value} ({c.confidence:.2f})",
                "metadata": {
                    "classifier": c.classifier_name,
                    "fallback_used": c.fallback_used,
                },
            },
            {
                "name": "router.select",
                "observation_type": "span",
                "duration_ms": 0.1,
                "output": f"{selected.provider}/{selected.model_id}",
                "metadata": {
                    "strategy": decision.strategy.value,
                    "target_tier": decision.target_tier.value,
                    "escalated": decision.escalated_due_to_low_confidence,
                },
            },
            {
                "name": "cache.redis_lookup",
                "observation_type": "span",
                "duration_ms": 1.0,
                "output": "MISS" if not payload.bypass_cache else "BYPASSED",
                "metadata": {"cache_key": cache_key, "cache_hit": False},
            },
            {
                "name": "llm.generate",
                "observation_type": "generation",
                "model": used_model.model_id,
                "duration_ms": llm_response.latency_ms,
                "input": payload.query,
                "output": llm_response.text,
                "usage_details": {
                    "input": llm_response.usage.prompt_tokens,
                    "output": llm_response.usage.completion_tokens,
                    "total": llm_response.usage.total_tokens,
                },
                "cost_details": {
                    "input": cost.input_cost_usd,
                    "output": cost.output_cost_usd,
                    "total": cost.total_cost_usd,
                },
                "metadata": {
                    "provider": used_model.provider,
                    "fallback_model_used": exec_result.fallback_used,
                    "attempts_count": len(exec_result.attempts),
                    "mock_used": llm_response.mock_used,
                },
            },
        ],
    )

    return GenerateResponse(
        query=payload.query,
        response_text=llm_response.text,
        selected_model=used_model,
        target_tier=decision.target_tier,
        strategy=decision.strategy,
        classification=classification_payload,
        cost=cost,
        cache_hit=False,
        mock_used=llm_response.mock_used,
        fallback_model_used=exec_result.fallback_used,
        attempts_count=max(1, len(exec_result.attempts)),
        latency_ms=elapsed_ms,
        routing_reason=decision.reason,
    )
