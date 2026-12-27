"""Tests for the pplx decision classifier and 20 sample queries."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.exceptions import ClassificationError
from app.decision import (
    ClassifierChoice,
    ClassifierService,
    ComplexityLevel,
    PplxClassifier,
    TaskType,
)

SAMPLE_20_QUERIES: list[tuple[str, ComplexityLevel, TaskType]] = [
    # Easy (7)
    ("What is the capital of France?", ComplexityLevel.EASY, TaskType.QA),
    ("Who wrote Hamlet?", ComplexityLevel.EASY, TaskType.QA),
    ("Translate 'good morning' to Spanish.", ComplexityLevel.EASY, TaskType.TRANSLATION),
    ("What is 15 + 27?", ComplexityLevel.EASY, TaskType.MATH),
    (
        "Classify the sentiment of: 'I love this product!'",
        ComplexityLevel.EASY,
        TaskType.CLASSIFICATION,
    ),
    ("Write a haiku about rain.", ComplexityLevel.EASY, TaskType.CREATIVE),
    ("What does HTTP stand for?", ComplexityLevel.EASY, TaskType.QA),
    # Medium (7)
    (
        "Explain how Redis caching improves API latency with an example.",
        ComplexityLevel.MEDIUM,
        TaskType.QA,
    ),
    (
        "Summarize the key takeaways of event-driven microservices.",
        ComplexityLevel.MEDIUM,
        TaskType.SUMMARIZATION,
    ),
    (
        "Write a Python function to reverse a linked list.",
        ComplexityLevel.MEDIUM,
        TaskType.CODING,
    ),
    (
        "Compare SQL and NoSQL databases and list pros and cons.",
        ComplexityLevel.MEDIUM,
        TaskType.REASONING,
    ),
    (
        "Debug why an async Python coroutine is never awaited.",
        ComplexityLevel.MEDIUM,
        TaskType.CODING,
    ),
    (
        "Calculate the probability of rolling two sixes on fair dice.",
        ComplexityLevel.MEDIUM,
        TaskType.MATH,
    ),
    (
        "Write a short story about a robot learning to paint.",
        ComplexityLevel.MEDIUM,
        TaskType.CREATIVE,
    ),
    # Hard (6)
    (
        "Design a distributed rate limiter using Redis and discuss consistency trade-offs "
        "under high concurrency and network partitions.",
        ComplexityLevel.HARD,
        TaskType.REASONING,
    ),
    (
        "Prove the theorem that the eigenvalues of a real symmetric matrix are always real, "
        "showing every step formally.",
        ComplexityLevel.HARD,
        TaskType.MATH,
    ),
    (
        "Refactor this multi-threaded Python pipeline to avoid deadlock, optimize memory, "
        "and analyze time complexity and space complexity.",
        ComplexityLevel.HARD,
        TaskType.CODING,
    ),
    (
        "Evaluate microservices vs modular monolith architecture for a production-grade "
        "fintech platform covering fault tolerance, deployment, and latency trade-offs.",
        ComplexityLevel.HARD,
        TaskType.REASONING,
    ),
    (
        "Analyze how to benchmark and optimize a multi-LLM routing gateway across "
        "cost, latency, and multi-step reasoning edge cases.",
        ComplexityLevel.HARD,
        TaskType.REASONING,
    ),
    (
        "Implement a production-grade Python async circuit breaker algorithm with "
        "comprehensive edge cases, backoff strategy, and concurrency safety.",
        ComplexityLevel.HARD,
        TaskType.CODING,
    ),
]


@pytest.mark.asyncio
async def test_pplx_20_sample_queries_local_fallback() -> None:
    """Verify PplxClassifier local fallback returns valid normalized results on 20 queries."""
    classifier = PplxClassifier(openrouter_api_key="", allow_fallback=True)
    complexity_hits = 0
    task_hits = 0

    for query, expected_complexity, expected_task in SAMPLE_20_QUERIES:
        result = await classifier.classify(query)
        assert result.classifier_name == "pplx"
        assert isinstance(result.complexity, ComplexityLevel)
        assert isinstance(result.task_type, TaskType)
        assert 0.0 <= result.confidence <= 1.0
        assert result.fallback_used is True

        if result.complexity == expected_complexity:
            complexity_hits += 1
        if result.task_type == expected_task:
            task_hits += 1

    assert complexity_hits >= 14, f"pplx complexity accuracy too low: {complexity_hits}/20"
    assert task_hits >= 16, f"pplx task accuracy too low: {task_hits}/20"


@pytest.mark.asyncio
async def test_pplx_remote_api_success() -> None:
    """When OpenRouter returns a valid /decisions payload, parse it cleanly."""
    mock_response = MagicMock()
    mock_response.is_error = False
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "id": "dec_123",
        "model": "perplexity/pplx-decider-flash-v1.3",
        "answers": {
            "complexity": {
                "type": "choice",
                "choice": "hard",
                "confidence": 0.96,
            },
            "task_type": {
                "type": "choice",
                "choice": "reasoning",
                "confidence": 0.92,
            },
        },
    }

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None

    classifier = PplxClassifier(
        decisions_url="https://openrouter.ai/api/v1/decisions",
        openrouter_api_key="test-key",
    )
    with patch("app.decision.pplx_classifier.httpx.AsyncClient", return_value=mock_client):
        result = await classifier.classify("Design a global CDN.")

    assert result.classifier_name == "pplx"
    assert result.complexity == ComplexityLevel.HARD
    assert result.task_type == TaskType.REASONING
    assert result.confidence == 0.94
    assert result.fallback_used is False


@pytest.mark.asyncio
async def test_pplx_raises_when_fallback_disabled() -> None:
    """When allow_fallback=False and no API key is set, raise ClassificationError."""
    classifier = PplxClassifier(openrouter_api_key="", allow_fallback=False)
    with pytest.raises(ClassificationError):
        await classifier.classify("What is Python?")


@pytest.mark.asyncio
async def test_classifier_service_rejects_empty_query() -> None:
    """Whitespace-only queries must raise ClassificationError."""
    service = ClassifierService(default_choice=ClassifierChoice.PPLX)
    with pytest.raises(ClassificationError):
        await service.classify("   ")
