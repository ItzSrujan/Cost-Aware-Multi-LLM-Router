"""Jev System One decision classifier adapter (remote API + local fallback)."""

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
from app.decision.laya_classifier import _detect_task_type

logger = get_logger(__name__)

_COMPLEXITY_SIGNALS = (
    "prove",
    "derive",
    "design",
    "architect",
    "optimize",
    "trade-off",
    "tradeoff",
    "distributed",
    "concurrency",
    "deadlock",
    "benchmark",
    "security",
    "scalability",
    "multi-step",
    "formal",
    "complexity",
)

_MODERATE_VERBS = (
    "explain",
    "summarize",
    "compare",
    "implement",
    "write",
    "refactor",
    "debug",
    "convert",
    "analyze",
    "describe",
    "difference",
)


def _classify_jev_locally(query: str, reason_prefix: str) -> ClassificationResult:
    """Structural feature scorer used when no remote Jev API is configured."""
    stripped = query.strip()
    query_lower = stripped.lower()
    words = query_lower.split()
    word_count = len(words)
    sentence_count = max(len([s for s in re.split(r"[.?!\n]+", stripped) if s.strip()]), 1)
    clause_count = stripped.count(",") + stripped.count(";") + stripped.count(":")
    has_code_block = "```" in stripped or "def " in stripped or "select " in query_lower

    task_type = _detect_task_type(query_lower)
    complex_hits = sum(1 for kw in _COMPLEXITY_SIGNALS if kw in query_lower)
    moderate_hits = sum(1 for verb in _MODERATE_VERBS if verb in query_lower)

    structural_score = (
        word_count * 0.045
        + (sentence_count - 1) * 0.45
        + clause_count * 0.2
        + complex_hits * 1.15
        + moderate_hits * 0.55
        + (0.9 if has_code_block else 0.0)
    )

    if structural_score >= 2.2:
        complexity = ComplexityLevel.HARD
        confidence = min(0.70 + complex_hits * 0.06, 0.93)
    elif structural_score >= 0.95:
        complexity = ComplexityLevel.MEDIUM
        confidence = min(0.66 + moderate_hits * 0.05, 0.87)
    else:
        complexity = ComplexityLevel.EASY
        confidence = 0.84 if word_count <= 9 else 0.72

    reasoning = (
        f"{reason_prefix}: words={word_count}, sentences={sentence_count}, "
        f"task={task_type.value}, structural_score={structural_score:.2f}"
    )

    return ClassificationResult(
        complexity=complexity,
        task_type=task_type,
        confidence=round(confidence, 3),
        reasoning=reasoning,
        classifier_name="pplx",
        fallback_used=True,
    )


class JevClassifier(BaseDecisionClassifier):
    """Classifier backed by the Jev decision API with optional local fallback."""

    name = "pplx"

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        allow_fallback: bool | None = None,
        openrouter_api_key: str | None = None,
        openrouter_model: str | None = None,
    ) -> None:
        settings = get_settings()
        self._api_url = (api_url if api_url is not None else settings.jev_api_url).strip()
        self._api_key = (api_key if api_key is not None else settings.jev_api_key).strip()
        self._openrouter_api_key = (
            openrouter_api_key
            if openrouter_api_key is not None
            else settings.openrouter_api_key
        ).strip()
        self._openrouter_url = settings.openrouter_base_url.strip()
        self._openrouter_model = (
            openrouter_model
            if openrouter_model is not None
            else settings.jev_openrouter_model
        ).strip()
        self._openrouter_app_name = settings.openrouter_app_name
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

    async def _classify_via_openrouter(self, query: str) -> ClassificationResult:
        """Classify via OpenRouter `/api/v1/decisions` using the free decider model."""
        decisions_url = self._openrouter_url.replace("/chat/completions", "/decisions")
        payload = {
            "model": self._openrouter_model,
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
        headers = {
            "Authorization": f"Bearer {self._openrouter_api_key}",
            "Content-Type": "application/json",
            "X-Title": self._openrouter_app_name,
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(decisions_url, json=payload, headers=headers)
            if response.is_error:
                logger.warning(
                    "jev_openrouter_error_response",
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

        model_label = data.get("model", self._openrouter_model)
        return ClassificationResult(
            complexity=ComplexityLevel(str(raw_complexity).lower()),
            task_type=TaskType(str(raw_task).lower()),
            confidence=confidence,
            reasoning=(
                f"openrouter({model_label}): complexity={raw_complexity} ({c_conf:.2f}), "
                f"task_type={raw_task} ({t_conf:.2f})"
            ),
            classifier_name=self.name,
            fallback_used=False,
        )

    async def classify(self, query: str) -> ClassificationResult:
        """Classify via OpenRouter (configured free decider) by default, else fallback."""
        if self._openrouter_api_key:
            try:
                return await self._classify_via_openrouter(query)
            except Exception as exc:
                logger.warning("jev_openrouter_failed", error=str(exc))
                if not (self._api_url and self._api_key):
                    if self._allow_fallback:
                        return _classify_jev_locally(
                            query, f"jev-fallback({type(exc).__name__})"
                        )
                    raise ClassificationError(
                        f"Jev OpenRouter classification failed: {exc}"
                    ) from exc

        if not self._api_url or not self._api_key:
            if not self._allow_fallback:
                raise ClassificationError(
                    "Jev API URL/key are not configured and fallback is disabled"
                )
            return _classify_jev_locally(query, "jev-local-structural")

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        payload = {
            "model": self._openrouter_model,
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
                        "jev_api_error_response",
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

            model_label = data.get("model", "jev")
            return ClassificationResult(
                complexity=ComplexityLevel(str(raw_complexity).lower()),
                task_type=TaskType(str(raw_task).lower()),
                confidence=confidence,
                reasoning=(
                    f"jev-api({model_label}): complexity={raw_complexity} ({c_conf:.2f}), "
                    f"task_type={raw_task} ({t_conf:.2f})"
                ),
                classifier_name=self.name,
                fallback_used=False,
            )
        except Exception as exc:
            logger.warning("jev_api_failed", error=str(exc))
            if self._allow_fallback:
                return _classify_jev_locally(query, f"jev-fallback({type(exc).__name__})")
            raise ClassificationError(f"Jev classification failed: {exc}") from exc
