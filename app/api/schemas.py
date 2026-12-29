"""Pydantic schemas for API requests and responses."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.decision.decision_schemas import (
    ClassifierChoice,
    ComplexityLevel,
    TaskType,
)
from app.router.model_registry import ModelSpec, ModelTier
from app.router.policies import RoutingConstraints, RoutingStrategy
from app.services.cost_tracker import CostBreakdown


class DependencyStatus(BaseModel):
    """Health check result for a single infrastructure dependency."""

    status: Literal["up", "down"]
    detail: str = Field(default="ok", description="Short diagnostic message.")


class HealthResponse(BaseModel):
    """Structured response payload for GET /health."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    dependencies: dict[str, DependencyStatus]


class ClassifyRequest(BaseModel):
    """Request payload for POST /classify."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="User prompt to classify by complexity and task type.",
        examples=["Design a distributed rate limiter using Redis and discuss trade-offs."],
    )
    classifier: ClassifierChoice | None = Field(
        default=None,
        description=(
            "Classifier selector ('pplx' -> perplexity/pplx-decider-flash-v1.3:free "
            "via OpenRouter). Defaults to config."
        ),
    )


class ClassifyResponse(BaseModel):
    """Normalized response payload returned by POST /classify."""

    query: str
    complexity: ComplexityLevel
    task_type: TaskType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    classifier_name: str
    latency_ms: float = Field(ge=0.0)
    fallback_used: bool


class RouteRequest(BaseModel):
    """Request payload for POST /route."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="User prompt to classify and route to the optimal LLM.",
    )
    classifier: ClassifierChoice | None = Field(
        default=None,
        description=(
            "Classifier selector ('pplx' -> perplexity/pplx-decider-flash-v1.3:free "
            "via OpenRouter)."
        ),
    )
    strategy: RoutingStrategy | None = Field(
        default=None,
        description="Optional routing strategy override.",
    )
    constraints: RoutingConstraints | None = Field(
        default=None,
        description="Optional hard constraints (cost, latency, provider, quality).",
    )


class RouteResponse(BaseModel):
    """Response payload returned by POST /route."""

    query: str
    classification: ClassifyResponse
    strategy: RoutingStrategy
    target_tier: ModelTier
    escalated_due_to_low_confidence: bool
    selected_model: ModelSpec
    fallback_models: list[ModelSpec]
    reason: str


class ModelListResponse(BaseModel):
    """Response payload returned by GET /models."""

    count: int
    models: list[ModelSpec]


class GenerateRequest(BaseModel):
    """Request payload for POST /generate (end-to-end routed LLM gateway)."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="User prompt to classify, route, and generate a response for.",
    )
    system_prompt: str | None = Field(
        default=None,
        max_length=4_000,
        description="Optional system instruction passed to the selected LLM.",
    )
    classifier: ClassifierChoice | None = Field(
        default=None,
        description=(
            "Classifier selector ('pplx' -> perplexity/pplx-decider-flash-v1.3:free "
            "via OpenRouter)."
        ),
    )
    strategy: RoutingStrategy | None = Field(
        default=None,
        description="Optional routing strategy override.",
    )
    constraints: RoutingConstraints | None = Field(
        default=None,
        description="Optional hard constraints (cost, latency, provider, quality).",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    bypass_cache: bool = Field(
        default=False,
        description="When true, skip Redis cache lookup and call the LLM provider.",
    )


class GenerateResponse(BaseModel):
    """Response payload returned by POST /generate."""

    query: str
    response_text: str
    selected_model: ModelSpec
    target_tier: ModelTier
    strategy: RoutingStrategy
    classification: ClassifyResponse
    cost: CostBreakdown
    cache_hit: bool
    mock_used: bool
    fallback_model_used: bool = False
    attempts_count: int = Field(default=1, ge=1)
    latency_ms: float = Field(ge=0.0)
    routing_reason: str


class RequestLogItem(BaseModel):
    """Serialized row from the PostgreSQL `request_logs` table."""

    id: UUID
    query_text: str
    complexity: str | None = None
    task_type: str | None = None
    classifier_name: str | None = None
    confidence: float | None = None
    selected_model: str | None = None
    provider: str | None = None
    cache_hit: bool
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float
    latency_ms: float
    created_at: datetime


class RequestLogsResponse(BaseModel):
    """Response payload returned by GET /logs."""

    count: int
    logs: list[RequestLogItem]
