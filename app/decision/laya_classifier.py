"""Laya System One decision classifier adapter (remote API + local fallback)."""

import re

import httpx

from app.core.config import get_settings
from app.core.exceptions import ClassificationError
from app.core.logging import get_logger
from app.decision.base import BaseDecisionClassifier
from app.decision.decision_schemas import (
    ClassificationResult,
    ComplexityLevel,
    TaskType,
)

logger = get_logger(__name__)

_TASK_KEYWORDS: list[tuple[TaskType, tuple[str, ...]]] = [
    (
        TaskType.CODING,
        (
            "python",
            "javascript",
            "typescript",
            "sql",
            "code",
            "function",
            "algorithm",
            "debug",
            "refactor",
            "api",
            "dockerfile",
            "regex",
            "class ",
            "async ",
            "bug",
        ),
    ),
    (
        TaskType.MATH,
        (
            "calculate",
            "solve",
            "integral",
            "derivative",
            "equation",
            "probability",
            "matrix",
            "eigenvalue",
            "theorem",
            "proof",
            "sum of",
            "factorial",
        ),
    ),
    (
        TaskType.TRANSLATION,
        (
            "translate",
            "in spanish",
            "in french",
            "in german",
            "in hindi",
            "in japanese",
            "to english",
        ),
    ),
    (
        TaskType.SUMMARIZATION,
        ("summarize", "summary", "tl;dr", "tldr", "key takeaways", "brief overview"),
    ),
    (
        TaskType.CLASSIFICATION,
        ("classify", "categorize", "sentiment", "spam or not", "label this"),
    ),
    (
        TaskType.CREATIVE,
        (
            "write a poem",
            "write a story",
            "short story",
            "haiku",
            "slogan",
            "brainstorm",
            "creative",
            "song about",
        ),
    ),
    (
        TaskType.REASONING,
        (
            "compare",
            "trade-off",
            "tradeoff",
            "architecture",
            "design a",
            "system design",
            "analyze",
            "evaluate",
            "why does",
            "step by step",
            "distributed",
            "strategy",
        ),
    ),
]

_HARD_MARKERS = (
    "prove",
    "theorem",
    "eigenvalue",
    "system design",
    "distributed",
    "trade-off",
    "tradeoff",
    "optimize",
    "multi-step",
    "edge cases",
    "production-grade",
    "benchmark",
    "concurrency",
    "deadlock",
    "microservices",
    "architecture",
    "formal",
    "time complexity",
    "space complexity",
)

_MEDIUM_MARKERS = (
    "explain",
    "compare",
    "summarize",
    "write a",
    "implement",
    "refactor",
    "debug",
    "function",
    "example",
    "difference between",
    "how does",
    "analyze",
    "pros and cons",
    "regex",
    "sql query",
)


def _detect_task_type(query_lower: str) -> TaskType:
    """Match the query against ordered task keyword signals."""
    for task_type, keywords in _TASK_KEYWORDS:
        if any(keyword in query_lower for keyword in keywords):
            return task_type
    if re.search(r"\b\d+\s*[\+\-\*/]\s*\d+\b", query_lower):
        return TaskType.MATH
    return TaskType.QA


def _classify_locally(query: str, classifier_name: str, reason_prefix: str) -> ClassificationResult:
    """Fast, deterministic keyword-and-length classifier for offline dev/fallback."""
    query_lower = query.lower().strip()
    words = query_lower.split()
    word_count = len(words)

    task_type = _detect_task_type(query_lower)
    hard_hits = sum(1 for marker in _HARD_MARKERS if marker in query_lower)
    medium_hits = sum(1 for marker in _MEDIUM_MARKERS if marker in query_lower)

    score = 0.0
    score += min(word_count / 35.0, 1.5)
    score += hard_hits * 1.4
    score += medium_hits * 0.6
    if task_type in {TaskType.CODING, TaskType.REASONING, TaskType.MATH} and word_count >= 12:
        score += 0.6
    if query.count("?") >= 2 or "\n" in query:
        score += 0.5

    if score >= 2.1:
        complexity = ComplexityLevel.HARD
        confidence = min(0.72 + hard_hits * 0.06, 0.94)
    elif score >= 0.85:
        complexity = ComplexityLevel.MEDIUM
        confidence = min(0.68 + medium_hits * 0.05, 0.88)
    else:
        complexity = ComplexityLevel.EASY
        confidence = 0.86 if word_count <= 10 else 0.74

    reasoning = (
        f"{reason_prefix}: words={word_count}, task={task_type.value}, "
        f"hard_hits={hard_hits}, medium_hits={medium_hits}, score={score:.2f}"
    )

    return ClassificationResult(
        complexity=complexity,
        task_type=task_type,
        confidence=round(confidence, 3),
        reasoning=reasoning,
        classifier_name=classifier_name,
        fallback_used=True,
    )


class LayaClassifier(BaseDecisionClassifier):
    """Classifier backed by the Laya decision API with optional local fallback."""

    name = "laya"

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        allow_fallback: bool | None = None,
    ) -> None:
        settings = get_settings()
        self._api_url = (api_url if api_url is not None else settings.laya_api_url).strip()
        self._api_key = (api_key if api_key is not None else settings.laya_api_key).strip()
        self._timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.classifier_timeout_seconds
        )
        self._allow_fallback = (
            allow_fallback
            if allow_fallback is not None
            else settings.classifier_fallback_to_local
        )

    async def classify(self, query: str) -> ClassificationResult:
        """Classify via remote Laya HTTP API if URL and API key are set, else local fallback."""
        if not self._api_url or not self._api_key:
            if not self._allow_fallback:
                raise ClassificationError(
                    "Laya API URL/key are not configured and fallback is disabled"
                )
            return _classify_locally(query, self.name, "laya-local-heuristic")

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        payload = {
            "model": "convaiinnovations/laya-multilingual",
            "state": {"query": query},
            "questions": {
                "complexity": {
                    "type": "choice",
                    "instructions": (
                        "Classify the complexity of this user query for LLM model routing."
                    ),
                    "criteria": {
                        "easy": (
                            "Simple factual lookup, short translation, basic greeting, "
                            "or trivial arithmetic."
                        ),
                        "medium": (
                            "Moderate explanation, summarization, single-function coding, "
                            "debugging, or straightforward comparison."
                        ),
                        "hard": (
                            "Complex system design, multi-step reasoning, formal proof, "
                            "concurrency, or architecture trade-offs."
                        ),
                    },
                },
                "task_type": {
                    "type": "choice",
                    "instructions": "Classify the primary task type of this user query.",
                    "criteria": {
                        "qa": "General question answering or factual lookup.",
                        "summarization": "Summarizing text or extracting key takeaways.",
                        "coding": "Writing, debugging, refactoring, or explaining code.",
                        "reasoning": "Architecture, analysis, comparisons, or trade-offs.",
                        "math": "Calculations, equations, probability, or proofs.",
                        "creative": "Stories, poems, slogans, or creative writing.",
                        "translation": "Translating text between languages.",
                        "classification": "Labeling, categorizing, or sentiment analysis.",
                        "other": "Anything that does not fit the above categories.",
                    },
                },
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(self._api_url, json=payload, headers=headers)
                if response.is_error:
                    logger.warning(
                        "laya_api_error_response",
                        status_code=response.status_code,
                        body=response.text[:500],
                    )
                response.raise_for_status()
                data = response.json()

            answers = data.get("answers", {})
            complexity_ans = answers.get("complexity", {})
            task_ans = answers.get("task_type", {})

            raw_complexity = complexity_ans.get("choice", data.get("complexity", "medium"))
            raw_task = task_ans.get("choice", data.get("task_type", TaskType.OTHER.value))

            c_conf = float(complexity_ans.get("confidence", data.get("confidence", 0.5)))
            t_conf = float(task_ans.get("confidence", c_conf))
            confidence = round(max(0.0, min(1.0, (c_conf + t_conf) / 2)), 3)

            model_label = data.get("model", "laya")
            return ClassificationResult(
                complexity=ComplexityLevel(str(raw_complexity).lower()),
                task_type=TaskType(str(raw_task).lower()),
                confidence=confidence,
                reasoning=(
                    f"laya-api({model_label}): complexity={raw_complexity} ({c_conf:.2f}), "
                    f"task_type={raw_task} ({t_conf:.2f})"
                ),
                classifier_name=self.name,
                fallback_used=False,
            )
        except Exception as exc:
            logger.warning("laya_api_failed", error=str(exc))
            if self._allow_fallback:
                return _classify_locally(query, self.name, f"laya-fallback({type(exc).__name__})")
            raise ClassificationError(f"Laya classification failed: {exc}") from exc
