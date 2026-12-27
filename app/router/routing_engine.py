"""Routing engine orchestrating classification, policy evaluation, and selection."""

from app.core.config import get_settings
from app.core.logging import get_logger
from app.decision.classifier_service import ClassifierService, get_classifier_service
from app.decision.decision_schemas import ClassificationResult, ClassifierChoice
from app.router.model_registry import ModelRegistry, get_model_registry
from app.router.policies import (
    RoutingConstraints,
    RoutingDecision,
    RoutingStrategy,
    apply_routing_policy,
)

logger = get_logger(__name__)


class RoutingEngine:
    """Connects query classification to model registry and routing policies."""

    def __init__(
        self,
        classifier_service: ClassifierService | None = None,
        registry: ModelRegistry | None = None,
        default_strategy: RoutingStrategy | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        settings = get_settings()
        self._classifier = classifier_service or get_classifier_service()
        self._registry = registry or get_model_registry()

        if default_strategy is not None:
            self._default_strategy = default_strategy
        else:
            raw_strategy = settings.default_routing_strategy.lower().strip()
            self._default_strategy = (
                RoutingStrategy(raw_strategy)
                if raw_strategy in {s.value for s in RoutingStrategy}
                else RoutingStrategy.BALANCED
            )

        self._confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.confidence_fallback_threshold
        )

    async def route(
        self,
        query: str,
        classifier: ClassifierChoice | None = None,
        strategy: RoutingStrategy | None = None,
        constraints: RoutingConstraints | None = None,
        classification: ClassificationResult | None = None,
    ) -> RoutingDecision:
        """Classify a query (if not provided) and select the optimal LLM."""
        resolved_classification = classification or await self._classifier.classify(
            query=query,
            classifier=classifier,
        )
        resolved_strategy = strategy or self._default_strategy
        resolved_constraints = constraints or RoutingConstraints()

        decision = apply_routing_policy(
            classification=resolved_classification,
            candidates=self._registry.list_all(),
            strategy=resolved_strategy,
            constraints=resolved_constraints,
            confidence_threshold=self._confidence_threshold,
        )

        logger.info(
            "model_routed",
            classifier=decision.classification.classifier_name,
            complexity=decision.classification.complexity.value,
            task_type=decision.classification.task_type.value,
            confidence=decision.classification.confidence,
            strategy=decision.strategy.value,
            target_tier=decision.target_tier.value,
            escalated=decision.escalated_due_to_low_confidence,
            selected_model=decision.selected_model.model_id,
            provider=decision.selected_model.provider,
        )
        return decision


_routing_engine: RoutingEngine | None = None


def get_routing_engine() -> RoutingEngine:
    """Return a singleton RoutingEngine instance for FastAPI DI."""
    global _routing_engine
    if _routing_engine is None:
        _routing_engine = RoutingEngine()
    return _routing_engine
