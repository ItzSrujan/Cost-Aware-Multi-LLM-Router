"""Day 3 tests for model registry, routing policies, constraints, and fallback."""

import pytest

from app.core.exceptions import RoutingError
from app.decision import ClassificationResult, ComplexityLevel, TaskType
from app.router import (
    ModelRegistry,
    ModelTier,
    RoutingConstraints,
    RoutingEngine,
    RoutingStrategy,
    apply_routing_policy,
    resolve_target_tier,
)


def _make_classification(
    complexity: ComplexityLevel,
    confidence: float = 0.9,
    task_type: TaskType = TaskType.QA,
) -> ClassificationResult:
    return ClassificationResult(
        complexity=complexity,
        task_type=task_type,
        confidence=confidence,
        reasoning="unit-test",
        classifier_name="pplx",
        latency_ms=0.1,
        fallback_used=True,
    )


def test_default_tier_mapping() -> None:
    """Easy -> cheap, medium -> balanced, hard -> premium when confidence is high."""
    for complexity, expected_tier in (
        (ComplexityLevel.EASY, ModelTier.CHEAP),
        (ComplexityLevel.MEDIUM, ModelTier.BALANCED),
        (ComplexityLevel.HARD, ModelTier.PREMIUM),
    ):
        tier, escalated = resolve_target_tier(
            _make_classification(complexity, confidence=0.85),
            confidence_threshold=0.65,
        )
        assert tier is expected_tier
        assert escalated is False


def test_low_confidence_escalates_tier() -> None:
    """Low confidence escalates easy -> balanced and medium -> premium."""
    tier_easy, escalated_easy = resolve_target_tier(
        _make_classification(ComplexityLevel.EASY, confidence=0.40),
        confidence_threshold=0.65,
    )
    assert tier_easy is ModelTier.BALANCED
    assert escalated_easy is True

    tier_med, escalated_med = resolve_target_tier(
        _make_classification(ComplexityLevel.MEDIUM, confidence=0.50),
        confidence_threshold=0.65,
    )
    assert tier_med is ModelTier.PREMIUM
    assert escalated_med is True

    # Already at top tier -> stays premium without flagging escalation
    tier_hard, escalated_hard = resolve_target_tier(
        _make_classification(ComplexityLevel.HARD, confidence=0.30),
        confidence_threshold=0.65,
    )
    assert tier_hard is ModelTier.PREMIUM
    assert escalated_hard is False


def test_cost_and_latency_constraints_select_fallback_tier() -> None:
    """Hard query constrained by low cost/latency falls back to an eligible cheaper model."""
    registry = ModelRegistry()
    decision = apply_routing_policy(
        classification=_make_classification(ComplexityLevel.HARD, confidence=0.92),
        candidates=registry.list_all(),
        strategy=RoutingStrategy.BALANCED,
        constraints=RoutingConstraints(max_cost_per_1k=0.0005, max_latency_ms=500.0),
        confidence_threshold=0.65,
    )
    assert decision.target_tier is ModelTier.PREMIUM
    assert decision.selected_model.tier is ModelTier.CHEAP
    assert decision.selected_model.blended_cost_per_1k <= 0.0005
    assert decision.selected_model.avg_latency_ms <= 500.0
    assert "fallback" in decision.reason


def test_preferred_provider_and_strategy_selection() -> None:
    """Respect preferred_provider and rank by strategy."""
    registry = ModelRegistry()
    decision = apply_routing_policy(
        classification=_make_classification(ComplexityLevel.EASY, confidence=0.9),
        candidates=registry.list_all(),
        strategy=RoutingStrategy.COST_OPTIMIZED,
        constraints=RoutingConstraints(preferred_provider="openrouter"),
        confidence_threshold=0.65,
    )
    assert decision.selected_model.provider == "openrouter"
    assert decision.selected_model.model_id == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


def test_impossible_constraints_raise_routing_error() -> None:
    """Strict impossible constraints raise RoutingError."""
    registry = ModelRegistry()
    with pytest.raises(RoutingError):
        apply_routing_policy(
            classification=_make_classification(ComplexityLevel.HARD, confidence=0.9),
            candidates=registry.list_all(),
            strategy=RoutingStrategy.QUALITY_FIRST,
            constraints=RoutingConstraints(max_latency_ms=10.0),
            confidence_threshold=0.65,
        )


@pytest.mark.asyncio
async def test_routing_engine_end_to_end() -> None:
    """RoutingEngine classifies and selects appropriate tiers end-to-end."""
    engine = RoutingEngine()

    easy_decision = await engine.route("What is the capital of Japan?")
    assert easy_decision.selected_model.tier is ModelTier.CHEAP
    assert len(easy_decision.fallback_models) >= 1

    hard_decision = await engine.route(
        "Design a distributed microservices architecture with Redis rate limiting "
        "and analyze concurrency trade-offs and edge cases."
    )
    assert hard_decision.selected_model.tier is ModelTier.PREMIUM
