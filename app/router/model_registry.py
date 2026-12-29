"""Model registry defining available LLMs, capabilities, costs, and latency."""

from enum import StrEnum

from pydantic import BaseModel, Field

from app.decision.decision_schemas import TaskType


class ModelTier(StrEnum):
    """Cost/capability tier used when mapping query complexity to models."""

    CHEAP = "cheap"
    BALANCED = "balanced"
    PREMIUM = "premium"


class ModelSpec(BaseModel):
    """Metadata and operational constraints for a registered LLM."""

    model_id: str = Field(description="Provider model identifier.")
    provider: str = Field(description="Upstream provider name (openai, anthropic, google).")
    tier: ModelTier = Field(description="Cost/capability tier.")
    input_cost_per_1k: float = Field(ge=0.0, description="USD cost per 1,000 input tokens.")
    output_cost_per_1k: float = Field(ge=0.0, description="USD cost per 1,000 output tokens.")
    avg_latency_ms: float = Field(gt=0.0, description="Estimated typical response latency (ms).")
    max_context_tokens: int = Field(gt=0, description="Maximum supported context window.")
    quality_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized benchmark quality score between 0.0 and 1.0.",
    )
    supported_tasks: list[TaskType] = Field(
        default_factory=lambda: list(TaskType),
        description="Task categories this model is suitable for.",
    )
    enabled: bool = Field(default=True, description="Whether this model is eligible for routing.")

    @property
    def blended_cost_per_1k(self) -> float:
        """Simple average of input and output cost per 1K tokens for ranking."""
        return round((self.input_cost_per_1k + self.output_cost_per_1k) / 2, 6)


def _default_models() -> list[ModelSpec]:
    """Return the configured OpenRouter models across cheap, balanced, and premium tiers."""
    all_tasks = list(TaskType)
    return [
        # Cheap tier — zero-cost model for easy queries
        ModelSpec(
            model_id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            provider="openrouter",
            tier=ModelTier.CHEAP,
            input_cost_per_1k=0.0001,
            output_cost_per_1k=0.0004,
            avg_latency_ms=420.0,
            max_context_tokens=128_000,
            quality_score=0.76,
            supported_tasks=all_tasks,
        ),
        # Balanced tier — strong quality/cost tradeoff for medium queries
        ModelSpec(
            model_id="nvidia/nemotron-3.5-super-vl:free",
            provider="openrouter",
            tier=ModelTier.BALANCED,
            input_cost_per_1k=0.0005,
            output_cost_per_1k=0.002,
            avg_latency_ms=850.0,
            max_context_tokens=128_000,
            quality_score=0.87,
            supported_tasks=all_tasks,
        ),
        # Premium tier — highest reasoning quality for hard/complex queries
        ModelSpec(
            model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
            provider="openrouter",
            tier=ModelTier.PREMIUM,
            input_cost_per_1k=0.002,
            output_cost_per_1k=0.008,
            avg_latency_ms=1_100.0,
            max_context_tokens=128_000,
            quality_score=0.94,
            supported_tasks=all_tasks,
        ),
    ]


class ModelRegistry:
    """In-memory catalog of LLM models and their capabilities."""

    def __init__(self, models: list[ModelSpec] | None = None) -> None:
        items = models if models is not None else _default_models()
        self._models: dict[str, ModelSpec] = {model.model_id: model for model in items}

    def list_all(self, include_disabled: bool = False) -> list[ModelSpec]:
        """Return all registered models, optionally including disabled ones."""
        models = list(self._models.values())
        if include_disabled:
            return models
        return [model for model in models if model.enabled]

    def get(self, model_id: str) -> ModelSpec | None:
        """Look up a single model by its ID."""
        return self._models.get(model_id)

    def register(self, spec: ModelSpec) -> None:
        """Add or replace a model specification in the registry."""
        self._models[spec.model_id] = spec

    def list_by_tier(self, tier: ModelTier) -> list[ModelSpec]:
        """Return enabled models belonging to the requested tier."""
        return [m for m in self._models.values() if m.enabled and m.tier is tier]


_registry: ModelRegistry | None = None


def get_model_registry() -> ModelRegistry:
    """Return a singleton ModelRegistry instance for FastAPI DI."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
