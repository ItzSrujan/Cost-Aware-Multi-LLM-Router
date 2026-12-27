"""Routing policies, constraint filters, confidence fallback, and scoring."""

from enum import StrEnum

from pydantic import BaseModel, Field

from app.core.exceptions import RoutingError
from app.decision.decision_schemas import ClassificationResult, ComplexityLevel
from app.router.model_registry import ModelSpec, ModelTier


class RoutingStrategy(StrEnum):
    """High-level optimization objective for ranking eligible models."""

    COST_OPTIMIZED = "cost_optimized"
    BALANCED = "balanced"
    QUALITY_FIRST = "quality_first"
    LATENCY_FIRST = "latency_first"


class RoutingConstraints(BaseModel):
    """Optional hard constraints applied when selecting a model."""

    max_cost_per_1k: float | None = Field(
        default=None,
        gt=0.0,
        description="Maximum allowed blended cost per 1K tokens (USD).",
    )
    max_latency_ms: float | None = Field(
        default=None,
        gt=0.0,
        description="Maximum allowed average model latency in milliseconds.",
    )
    preferred_provider: str | None = Field(
        default=None,
        description="Optional provider preference (e.g., 'openai', 'anthropic', 'google').",
    )
    min_quality_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum acceptable model quality score (0.0 to 1.0).",
    )


class RoutingDecision(BaseModel):
    """Final routing output pairing the classification with the chosen model."""

    classification: ClassificationResult
    strategy: RoutingStrategy
    target_tier: ModelTier
    escalated_due_to_low_confidence: bool = False
    selected_model: ModelSpec
    fallback_models: list[ModelSpec] = Field(default_factory=list)
    reason: str


_COMPLEXITY_TO_TIER: dict[ComplexityLevel, ModelTier] = {
    ComplexityLevel.EASY: ModelTier.CHEAP,
    ComplexityLevel.MEDIUM: ModelTier.BALANCED,
    ComplexityLevel.HARD: ModelTier.PREMIUM,
}

_TIER_ORDER: list[ModelTier] = [ModelTier.CHEAP, ModelTier.BALANCED, ModelTier.PREMIUM]


def resolve_target_tier(
    classification: ClassificationResult,
    confidence_threshold: float,
) -> tuple[ModelTier, bool]:
    """Map complexity to a model tier, escalating one step on low confidence."""
    base_tier = _COMPLEXITY_TO_TIER[classification.complexity]
    if classification.confidence >= confidence_threshold:
        return base_tier, False

    current_idx = _TIER_ORDER.index(base_tier)
    escalated_idx = min(current_idx + 1, len(_TIER_ORDER) - 1)
    escalated = escalated_idx != current_idx
    return _TIER_ORDER[escalated_idx], escalated


def filter_candidates(
    candidates: list[ModelSpec],
    classification: ClassificationResult,
    constraints: RoutingConstraints,
) -> list[ModelSpec]:
    """Filter enabled models by task capability and user-supplied constraints."""
    filtered: list[ModelSpec] = []
    preferred = (
        constraints.preferred_provider.lower().strip()
        if constraints.preferred_provider
        else None
    )

    for model in candidates:
        if not model.enabled:
            continue
        if classification.task_type not in model.supported_tasks:
            continue
        if (
            constraints.max_cost_per_1k is not None
            and model.blended_cost_per_1k > constraints.max_cost_per_1k
        ):
            continue
        if (
            constraints.max_latency_ms is not None
            and model.avg_latency_ms > constraints.max_latency_ms
        ):
            continue
        if (
            constraints.min_quality_score is not None
            and model.quality_score < constraints.min_quality_score
        ):
            continue
        if preferred and model.provider.lower() != preferred:
            continue
        filtered.append(model)

    return filtered


def _score_model(
    model: ModelSpec,
    max_cost: float,
    max_latency: float,
    strategy: RoutingStrategy,
) -> float:
    """Compute a normalized utility score (higher is better) for a candidate model."""
    cost_norm = 1.0 - (model.blended_cost_per_1k / max_cost if max_cost > 0 else 0.0)
    latency_norm = 1.0 - (model.avg_latency_ms / max_latency if max_latency > 0 else 0.0)
    quality_norm = model.quality_score

    if strategy is RoutingStrategy.COST_OPTIMIZED:
        return round(0.65 * cost_norm + 0.20 * latency_norm + 0.15 * quality_norm, 6)
    if strategy is RoutingStrategy.QUALITY_FIRST:
        return round(0.75 * quality_norm + 0.15 * latency_norm + 0.10 * cost_norm, 6)
    if strategy is RoutingStrategy.LATENCY_FIRST:
        return round(0.65 * latency_norm + 0.20 * cost_norm + 0.15 * quality_norm, 6)
    # BALANCED
    return round(0.40 * quality_norm + 0.35 * cost_norm + 0.25 * latency_norm, 6)


def rank_candidates(
    candidates: list[ModelSpec],
    target_tier: ModelTier,
    strategy: RoutingStrategy,
) -> list[ModelSpec]:
    """Rank models preferring the target tier when available, then strategy score."""
    if not candidates:
        return []

    max_cost = max(model.blended_cost_per_1k for model in candidates)
    max_latency = max(model.avg_latency_ms for model in candidates)

    tier_matches = [m for m in candidates if m.tier is target_tier]
    others = [m for m in candidates if m.tier is not target_tier]

    def sort_key(model: ModelSpec) -> float:
        return _score_model(model, max_cost, max_latency, strategy)

    tier_matches.sort(key=sort_key, reverse=True)
    others.sort(key=sort_key, reverse=True)
    return [*tier_matches, *others]


def apply_routing_policy(
    classification: ClassificationResult,
    candidates: list[ModelSpec],
    strategy: RoutingStrategy,
    constraints: RoutingConstraints,
    confidence_threshold: float,
) -> RoutingDecision:
    """Execute the full policy pipeline and return a RoutingDecision."""
    target_tier, escalated = resolve_target_tier(classification, confidence_threshold)
    eligible = filter_candidates(candidates, classification, constraints)

    if not eligible:
        raise RoutingError(
            "No registered LLM satisfies the requested task capability and constraints."
        )

    ranked = rank_candidates(eligible, target_tier, strategy)
    selected = ranked[0]
    fallbacks = ranked[1:]

    tier_note = (
        f"escalated to '{target_tier.value}' due to low confidence "
        f"({classification.confidence:.2f} < {confidence_threshold:.2f})"
        if escalated
        else f"mapped complexity '{classification.complexity.value}' to tier '{target_tier.value}'"
    )
    fallback_note = (
        ""
        if selected.tier is target_tier
        else f"; constraints selected '{selected.tier.value}' fallback"
    )
    reason = (
        f"Strategy '{strategy.value}' {tier_note}{fallback_note}; "
        f"selected {selected.provider}/{selected.model_id}."
    )

    return RoutingDecision(
        classification=classification,
        strategy=strategy,
        target_tier=target_tier,
        escalated_due_to_low_confidence=escalated,
        selected_model=selected,
        fallback_models=fallbacks,
        reason=reason,
    )
