"""Token usage and USD cost calculation service."""

from pydantic import BaseModel, Field

from app.llm.base import TokenUsage
from app.router.model_registry import ModelSpec


class CostBreakdown(BaseModel):
    """Calculated token cost and estimated savings vs a premium baseline model."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    input_cost_usd: float = Field(ge=0.0)
    output_cost_usd: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    baseline_cost_usd: float | None = Field(default=None, ge=0.0)
    estimated_savings_usd: float = Field(default=0.0)


def calculate_cost(
    model: ModelSpec,
    usage: TokenUsage,
    baseline_model: ModelSpec | None = None,
) -> CostBreakdown:
    """Compute exact USD cost for a call and optional savings vs a premium baseline."""
    input_cost = (usage.prompt_tokens / 1000.0) * model.input_cost_per_1k
    output_cost = (usage.completion_tokens / 1000.0) * model.output_cost_per_1k
    total_cost = input_cost + output_cost

    baseline_cost: float | None = None
    savings = 0.0
    if baseline_model is not None:
        baseline_cost = (
            (usage.prompt_tokens / 1000.0) * baseline_model.input_cost_per_1k
            + (usage.completion_tokens / 1000.0) * baseline_model.output_cost_per_1k
        )
        savings = max(0.0, baseline_cost - total_cost)

    return CostBreakdown(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        input_cost_usd=round(input_cost, 8),
        output_cost_usd=round(output_cost, 8),
        total_cost_usd=round(total_cost, 8),
        baseline_cost_usd=round(baseline_cost, 8) if baseline_cost is not None else None,
        estimated_savings_usd=round(savings, 8),
    )
