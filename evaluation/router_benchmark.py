"""Benchmark routing strategies on cost, quality, and latency over 100 queries."""

import argparse
import asyncio
import statistics
from collections import Counter

from app.core.config import get_settings
from app.llm.base import TokenUsage
from app.router import (
    ModelRegistry,
    ModelTier,
    RoutingConstraints,
    RoutingStrategy,
    apply_routing_policy,
)
from app.services.cost_tracker import calculate_cost
from evaluation.classifier_eval import evaluate_classifier

# Representative token budgets per complexity tier for apples-to-apples simulation
_TIER_TOKEN_ESTIMATES: dict[str, TokenUsage] = {
    "easy": TokenUsage(prompt_tokens=60, completion_tokens=120),
    "medium": TokenUsage(prompt_tokens=180, completion_tokens=360),
    "hard": TokenUsage(prompt_tokens=320, completion_tokens=720),
}


def benchmark_strategies(predictions: list[dict[str, object]]) -> dict[str, object]:
    """Compare all routing strategies against an always-premium baseline."""
    registry = ModelRegistry()
    candidates = registry.list_all()
    settings = get_settings()

    premium_models = registry.list_by_tier(ModelTier.PREMIUM)
    premium_baseline = premium_models[0] if premium_models else candidates[-1]

    # Always-premium baseline cost/quality/latency
    baseline_cost = 0.0
    for pred in predictions:
        usage = _TIER_TOKEN_ESTIMATES[str(pred["expected_complexity"])]
        baseline_cost += calculate_cost(premium_baseline, usage).total_cost_usd

    baseline_summary = {
        "strategy": "always_premium_baseline",
        "tier_distribution": {"premium": len(predictions)},
        "total_cost_usd": round(baseline_cost, 6),
        "savings_pct": 0.0,
        "avg_quality_score": round(premium_baseline.quality_score, 4),
        "avg_latency_ms": round(premium_baseline.avg_latency_ms, 1),
    }

    results: list[dict[str, object]] = [baseline_summary]
    for strategy in RoutingStrategy:
        tier_counts: Counter[str] = Counter()
        total_cost = 0.0
        qualities: list[float] = []
        latencies: list[float] = []

        for pred in predictions:
            decision = apply_routing_policy(
                classification=pred["result"],
                candidates=candidates,
                strategy=strategy,
                constraints=RoutingConstraints(),
                confidence_threshold=settings.confidence_fallback_threshold,
            )
            chosen = decision.selected_model
            usage = _TIER_TOKEN_ESTIMATES[str(pred["expected_complexity"])]
            total_cost += calculate_cost(chosen, usage).total_cost_usd
            tier_counts[chosen.tier.value] += 1
            qualities.append(chosen.quality_score)
            latencies.append(chosen.avg_latency_ms)

        savings_pct = (
            ((baseline_cost - total_cost) / baseline_cost) * 100.0
            if baseline_cost > 0
            else 0.0
        )
        results.append(
            {
                "strategy": strategy.value,
                "tier_distribution": dict(tier_counts),
                "total_cost_usd": round(total_cost, 6),
                "savings_pct": round(savings_pct, 2),
                "avg_quality_score": round(statistics.mean(qualities), 4),
                "avg_latency_ms": round(statistics.mean(latencies), 1),
            }
        )

    return {
        "baseline_model": premium_baseline.model_id,
        "total_queries": len(predictions),
        "strategies": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark routing strategies on 100 queries.")
    parser.add_argument("--live", action="store_true", help="Use live OpenRouter pplx classifier.")
    args = parser.parse_args()

    eval_data = asyncio.run(evaluate_classifier(live=args.live))
    bench = benchmark_strategies(eval_data["predictions"])

    print(f"Baseline model: {bench['baseline_model']} ({bench['total_queries']} queries)\n")
    for row in bench["strategies"]:
        print(
            f"{row['strategy']:24s} | cost=${row['total_cost_usd']:.6f} "
            f"| savings={row['savings_pct']:6.2f}% "
            f"| quality={row['avg_quality_score']:.3f} "
            f"| latency={row['avg_latency_ms']:6.1f}ms "
            f"| tiers={row['tier_distribution']}"
        )


if __name__ == "__main__":
    main()
