"""Abstract base interface for typed System One decision classifiers."""

from abc import ABC, abstractmethod

from app.decision.decision_schemas import ClassificationResult


class BaseDecisionClassifier(ABC):
    """Contract that every decision classifier (pplx, tiny LLM, etc.) implements."""

    name: str

    @abstractmethod
    async def classify(self, query: str) -> ClassificationResult:
        """Analyze a user query and return a normalized `ClassificationResult`.

        Args:
            query: Raw user prompt text.

        Returns:
            Normalized complexity tier, task type, confidence, and metadata.
        """
