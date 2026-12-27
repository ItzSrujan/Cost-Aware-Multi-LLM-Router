"""Generate quality/risk analysis and full Markdown benchmark report."""

import argparse
import asyncio
from pathlib import Path

from evaluation.classifier_eval import CLASSES, evaluate_classifier
from evaluation.router_benchmark import benchmark_strategies

REPORT_PATH = Path(__file__).parent / "benchmark_report.md"
_ORDER = {"easy": 0, "medium": 1, "hard": 2}


def analyze_routing_risk(predictions: list[dict[str, object]]) -> dict[str, int]:
    """Count exact matches, under-routed (quality risk), and over-routed (cost waste)."""
    exact = 0
    under_routed = 0
    over_routed = 0
    severe_under_routed = 0  # hard predicted as easy

    for pred in predictions:
        exp = _ORDER[str(pred["expected_complexity"])]
        got = _ORDER[str(pred["predicted_complexity"])]
        if got == exp:
            exact += 1
        elif got < exp:
            under_routed += 1
            if exp - got == 2:
                severe_under_routed += 1
        else:
            over_routed += 1

    return {
        "exact_tier_match": exact,
        "under_routed": under_routed,
        "severe_under_routed": severe_under_routed,
        "over_routed": over_routed,
    }


def render_markdown_report(
    eval_data: dict[str, object],
    bench_data: dict[str, object],
    risk: dict[str, int],
) -> str:
    """Format evaluation metrics, confusion matrix, strategy comparison, and errors."""
    lines: list[str] = [
        "# Benchmark Report — Cost-Aware Multi-LLM Router",
        "",
        f"- **Classifier Mode:** `{eval_data['mode']}`",
        f"- **Golden Dataset Size:** `{eval_data['total_queries']}` labeled queries",
        f"- **Baseline Model:** `{bench_data['baseline_model']}`",
        "",
        "## 1. Classification Accuracy & Latency",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Complexity Accuracy | **{eval_data['complexity_accuracy'] * 100:.1f}%** |",
        f"| Task Type Accuracy | **{eval_data['task_type_accuracy'] * 100:.1f}%** |",
        f"| Latency Mean | `{eval_data['latency_mean_ms']} ms` |",
        f"| Latency p50 | `{eval_data['latency_p50_ms']} ms` |",
        f"| Latency p95 | `{eval_data['latency_p95_ms']} ms` |",
        "",
        "### Per-Class Complexity Metrics",
        "",
        "| Complexity | Precision | Recall | F1 | Support |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for label in CLASSES:
        m = eval_data["per_class_metrics"][label]
        lines.append(
            f"| `{label}` | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {int(m['support'])} |"
        )

    lines.extend(
        [
            "",
            "### Confusion Matrix (Rows = Expected, Cols = Predicted)",
            "",
            "| Expected \\ Predicted | `easy` | `medium` | `hard` |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    matrix = eval_data["confusion_matrix"]
    for exp in CLASSES:
        row = matrix.get(exp, {})
        lines.append(
            f"| `{exp}` | {row.get('easy', 0)} | {row.get('medium', 0)} | {row.get('hard', 0)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Routing Strategy Comparison",
            "",
            (
                "| Strategy | Total Cost (USD) | Savings vs Baseline "
                "| Avg Quality | Avg Latency | Tiers |"
            ),
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for row in bench_data["strategies"]:
        tiers = ", ".join(f"{k}:{v}" for k, v in sorted(row["tier_distribution"].items()))
        lines.append(
            f"| `{row['strategy']}` | `${row['total_cost_usd']:.6f}` | "
            f"`{row['savings_pct']:.2f}%` | `{row['avg_quality_score']:.3f}` | "
            f"`{row['avg_latency_ms']:.1f} ms` | {tiers} |"
        )

    lines.extend(
        [
            "",
            "## 3. Routing Quality & Risk Analysis",
            "",
            "| Outcome | Count | Meaning |",
            "| :--- | :--- | :--- |",
            f"| Exact tier match | **{risk['exact_tier_match']}** | Optimal cost/quality match |",
            (
                f"| Under-routed | **{risk['under_routed']}** "
                "| Quality risk (routed cheaper than label) |"
            ),
            (
                f"| Severe under-routed (`hard`→`easy`) | **{risk['severe_under_routed']}** "
                "| High quality risk |"
            ),
            f"| Over-routed | **{risk['over_routed']}** | Cost waste (routed pricier than label) |",
            "",
            "## 4. Sample Misclassified Queries (Top 10)",
            "",
            "| ID | Expected | Predicted | Confidence | Query |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for err in eval_data["errors"][:10]:
        lines.append(
            f"| {err['id']} | `{err['expected']}` | `{err['predicted']}` | "
            f"{err['confidence']:.2f} | {err['query'][:80]} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full Day 6 benchmark report.")
    parser.add_argument("--live", action="store_true", help="Use live OpenRouter pplx classifier.")
    args = parser.parse_args()

    eval_data = asyncio.run(evaluate_classifier(live=args.live))
    bench_data = benchmark_strategies(eval_data["predictions"])
    risk = analyze_routing_risk(eval_data["predictions"])

    report_md = render_markdown_report(eval_data, bench_data, risk)
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"Benchmark report saved to {REPORT_PATH}")
    print(
        f"Complexity Acc: {eval_data['complexity_accuracy'] * 100:.1f}% | "
        f"Task Acc: {eval_data['task_type_accuracy'] * 100:.1f}% | "
        f"Severe under-routed: {risk['severe_under_routed']}"
    )


if __name__ == "__main__":
    main()
