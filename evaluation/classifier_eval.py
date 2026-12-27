"""Evaluate the pplx decision classifier over the 100-query golden dataset."""

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.decision import ComplexityLevel, PplxClassifier

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
CLASSES = [ComplexityLevel.EASY.value, ComplexityLevel.MEDIUM.value, ComplexityLevel.HARD.value]


@dataclass
class DatasetItem:
    id: int
    query: str
    expected_complexity: str
    expected_task_type: str


def load_dataset(path: Path = DATASET_PATH) -> list[DatasetItem]:
    """Load labeled JSONL evaluation items."""
    items: list[DatasetItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        items.append(
            DatasetItem(
                id=int(raw["id"]),
                query=str(raw["query"]),
                expected_complexity=str(raw["expected_complexity"]).lower(),
                expected_task_type=str(raw["expected_task_type"]).lower(),
            )
        )
    return items


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def compute_prf(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> dict[str, dict[str, float]]:
    """Compute per-class precision, recall, and F1 without external ML deps."""
    metrics: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        metrics[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": float(tp + fn),
        }
    return metrics


async def evaluate_classifier(live: bool = False) -> dict[str, object]:
    """Run PplxClassifier across the dataset and return structured metrics."""
    items = load_dataset()
    classifier = PplxClassifier(
        openrouter_api_key=None if live else "",
        allow_fallback=True,
    )

    y_true_c: list[str] = []
    y_pred_c: list[str] = []
    y_true_t: list[str] = []
    y_pred_t: list[str] = []
    latencies_ms: list[float] = []
    errors: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    confusion: dict[str, Counter[str]] = {c: Counter() for c in CLASSES}

    for item in items:
        start = time.perf_counter()
        res = await classifier.classify(item.query)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

        pred_c = res.complexity.value
        pred_t = res.task_type.value
        y_true_c.append(item.expected_complexity)
        y_pred_c.append(pred_c)
        y_true_t.append(item.expected_task_type)
        y_pred_t.append(pred_t)
        latencies_ms.append(elapsed_ms)
        confusion[item.expected_complexity][pred_c] += 1

        predictions.append(
            {
                "id": item.id,
                "query": item.query,
                "expected_complexity": item.expected_complexity,
                "predicted_complexity": pred_c,
                "expected_task_type": item.expected_task_type,
                "predicted_task_type": pred_t,
                "confidence": res.confidence,
                "fallback_used": res.fallback_used,
                "latency_ms": elapsed_ms,
                "result": res,
            }
        )

        if pred_c != item.expected_complexity or pred_t != item.expected_task_type:
            errors.append(
                {
                    "id": item.id,
                    "query": item.query,
                    "expected": f"{item.expected_complexity}/{item.expected_task_type}",
                    "predicted": f"{pred_c}/{pred_t}",
                    "confidence": res.confidence,
                }
            )

    total = len(items)
    complexity_acc = sum(1 for t, p in zip(y_true_c, y_pred_c, strict=True) if t == p) / total
    task_acc = sum(1 for t, p in zip(y_true_t, y_pred_t, strict=True) if t == p) / total

    return {
        "mode": "live" if live else "offline-local-fallback",
        "total_queries": total,
        "complexity_accuracy": round(complexity_acc, 4),
        "task_type_accuracy": round(task_acc, 4),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 3),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 3),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 3),
        "per_class_metrics": compute_prf(y_true_c, y_pred_c, CLASSES),
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "errors": errors,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pplx classifier accuracy and latency.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call live OpenRouter /api/v1/decisions instead of offline fallback.",
    )
    args = parser.parse_args()

    report = asyncio.run(evaluate_classifier(live=args.live))
    print(f"Mode: {report['mode']} | Queries: {report['total_queries']}")
    print(f"Complexity Accuracy: {report['complexity_accuracy'] * 100:.1f}%")
    print(f"Task Type Accuracy:  {report['task_type_accuracy'] * 100:.1f}%")
    print(
        f"Latency (ms): mean={report['latency_mean_ms']}, "
        f"p50={report['latency_p50_ms']}, p95={report['latency_p95_ms']}"
    )
    print(f"Total misclassified (complexity or task): {len(report['errors'])}")


if __name__ == "__main__":
    main()
