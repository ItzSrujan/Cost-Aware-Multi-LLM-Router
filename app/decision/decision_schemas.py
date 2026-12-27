"""Normalized Pydantic schemas for typed query classification decisions."""

from enum import StrEnum

from pydantic import BaseModel, Field


class ComplexityLevel(StrEnum):
    """Normalized query complexity tier used by the routing engine."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class TaskType(StrEnum):
    """Normalized task category for capability-based model selection."""

    QA = "qa"
    SUMMARIZATION = "summarization"
    CODING = "coding"
    REASONING = "reasoning"
    MATH = "math"
    CREATIVE = "creative"
    TRANSLATION = "translation"
    CLASSIFICATION = "classification"
    OTHER = "other"


class ClassifierChoice(StrEnum):
    """Supported System One decision classifiers."""

    LAYA = "laya"
    PPLX = "pplx"


class ClassificationResult(BaseModel):
    """Normalized output contract returned by any decision classifier."""

    complexity: ComplexityLevel = Field(
        description="Estimated complexity tier: easy, medium, or hard."
    )
    task_type: TaskType = Field(
        description="Primary category of the user query."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Classifier confidence score between 0.0 and 1.0.",
    )
    reasoning: str = Field(
        default="",
        description="Short human-readable explanation of the decision.",
    )
    classifier_name: str = Field(
        description="Name of the classifier backend that produced this decision."
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock classification latency in milliseconds.",
    )
    fallback_used: bool = Field(
        default=False,
        description="True when a local heuristic fallback was used instead of a remote API.",
    )
