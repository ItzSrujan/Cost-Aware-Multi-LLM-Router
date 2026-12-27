"""Service layer orchestrating decision classifiers and timing metrics."""

import time

from app.core.config import get_settings
from app.core.exceptions import ClassificationError
from app.core.logging import get_logger
from app.decision.base import BaseDecisionClassifier
from app.decision.decision_schemas import ClassificationResult, ClassifierChoice
from app.decision.jev_classifier import JevClassifier
from app.decision.laya_classifier import LayaClassifier

logger = get_logger(__name__)


def build_classifier(choice: ClassifierChoice) -> BaseDecisionClassifier:
    """Instantiate a decision classifier matching the requested choice."""
    if choice is ClassifierChoice.LAYA:
        return LayaClassifier()
    if choice is ClassifierChoice.PPLX:
        return JevClassifier()
    raise ClassificationError(f"Unsupported classifier: {choice}")


class ClassifierService:
    """Selects, executes, times, and logs typed query classification."""

    def __init__(self, default_choice: ClassifierChoice | None = None) -> None:
        if default_choice is not None:
            self._default_choice = default_choice
        else:
            raw_default = get_settings().default_classifier.lower().strip()
            self._default_choice = (
                ClassifierChoice(raw_default)
                if raw_default in {c.value for c in ClassifierChoice}
                else ClassifierChoice.LAYA
            )
        self._classifiers: dict[ClassifierChoice, BaseDecisionClassifier] = {
            ClassifierChoice.LAYA: build_classifier(ClassifierChoice.LAYA),
            ClassifierChoice.PPLX: build_classifier(ClassifierChoice.PPLX),
        }

    async def classify(
        self,
        query: str,
        classifier: ClassifierChoice | None = None,
    ) -> ClassificationResult:
        """Classify a user query with the chosen (or default) classifier."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ClassificationError("Query text must not be empty")

        selected = classifier or self._default_choice
        backend = self._classifiers[selected]

        start = time.perf_counter()
        result = await backend.classify(cleaned_query)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

        enriched = result.model_copy(update={"latency_ms": elapsed_ms})
        logger.info(
            "query_classified",
            classifier=enriched.classifier_name,
            complexity=enriched.complexity.value,
            task_type=enriched.task_type.value,
            confidence=enriched.confidence,
            latency_ms=enriched.latency_ms,
            fallback_used=enriched.fallback_used,
        )
        return enriched


_classifier_service: ClassifierService | None = None


def get_classifier_service() -> ClassifierService:
    """Return a singleton ClassifierService instance for FastAPI DI."""
    global _classifier_service
    if _classifier_service is None:
        _classifier_service = ClassifierService()
    return _classifier_service
