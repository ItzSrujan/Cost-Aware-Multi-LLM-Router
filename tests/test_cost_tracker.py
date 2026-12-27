"""Day 4 tests for token usage cost tracking and baseline savings math."""

from app.llm.base import TokenUsage
from app.router.model_registry import ModelRegistry
from app.services.cost_tracker import calculate_cost


def test_calculate_cost_and_savings_vs_premium_baseline() -> None:
    """Verify exact USD token math and positive savings when routing to a cheaper model."""
    registry = ModelRegistry()
    balanced = registry.get("qwen/qwen4-35b-a3b:batch")
    premium = registry.get("tencent/hy4.1-flash")
    assert balanced is not None and premium is not None

    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500)
    breakdown = calculate_cost(balanced, usage, baseline_model=premium)

    expected_input = 0.0004
    expected_output = 0.0006
    expected_total = round(expected_input + expected_output, 8)
    expected_baseline = round(0.001 + 0.002, 8)

    assert breakdown.total_tokens == 1500
    assert breakdown.input_cost_usd == expected_input
    assert breakdown.output_cost_usd == expected_output
    assert breakdown.total_cost_usd == expected_total
    assert breakdown.baseline_cost_usd == expected_baseline
    assert breakdown.estimated_savings_usd == round(expected_baseline - expected_total, 8)
    assert breakdown.estimated_savings_usd > 0.0
