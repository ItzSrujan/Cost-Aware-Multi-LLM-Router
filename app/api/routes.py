"""API route definitions for the Cost-Aware Multi-LLM Router."""

import time
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    DependencyStatus,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelListResponse,
    RouteRequest,
    RouteResponse,
)
from app.core.config import get_settings
from app.db.database import check_database_health
from app.decision.classifier_service import ClassifierService, get_classifier_service
from app.llm.base import LLMRequest, TokenUsage
from app.llm.provider import MultiProviderGateway, get_llm_gateway
from app.router.model_registry import ModelRegistry, get_model_registry
from app.router.routing_engine import RoutingEngine, get_routing_engine
from app.services.cache_service import (
    CacheService,
    build_cache_key,
    check_redis_health,
    get_cache_service,
)
from app.services.cost_tracker import CostBreakdown, calculate_cost

router = APIRouter()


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
) -> GenerateResponse:
    """End-to-end multi-LLM gateway: classify -> route -> cache -> generate -> cost."""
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
            baseline = registry.get("z-ai/glm-5.3:free")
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
                latency_ms=elapsed_ms,
                routing_reason=decision.reason,
            )

    llm_response = await gateway.generate(
        selected.provider,
        LLMRequest(
            model_id=selected.model_id,
            prompt=payload.query,
            system_prompt=payload.system_prompt,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        ),
    )

    baseline = registry.get("z-ai/glm-5.3:free")
    cost = calculate_cost(selected, llm_response.usage, baseline_model=baseline)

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
    return GenerateResponse(
        query=payload.query,
        response_text=llm_response.text,
        selected_model=selected,
        target_tier=decision.target_tier,
        strategy=decision.strategy,
        classification=classification_payload,
        cost=cost,
        cache_hit=False,
        mock_used=llm_response.mock_used,
        latency_ms=elapsed_ms,
        routing_reason=decision.reason,
    )
