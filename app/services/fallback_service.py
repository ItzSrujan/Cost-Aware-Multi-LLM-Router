"""Reliability layer: retries with exponential backoff, circuit breaker, and fallback chain."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum

from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.core.logging import get_logger
from app.llm.base import LLMResponse
from app.router.model_registry import ModelSpec

logger = get_logger(__name__)


class CircuitState(StrEnum):
    """Lifecycle states for a per-model circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _BreakerRecord:
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float | None = None
    last_error: str = ""


class CircuitBreaker:
    """Tracks per-model failures and temporarily skips unhealthy models."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._recovery_seconds = max(0.0, recovery_seconds)
        self._clock = clock
        self._records: dict[str, _BreakerRecord] = {}

    def _record(self, model_id: str) -> _BreakerRecord:
        if model_id not in self._records:
            self._records[model_id] = _BreakerRecord()
        return self._records[model_id]

    def get_state(self, model_id: str) -> CircuitState:
        """Return the effective state, transitioning OPEN -> HALF_OPEN after cooldown."""
        rec = self._record(model_id)
        if rec.state is CircuitState.OPEN and rec.opened_at is not None:
            elapsed = self._clock() - rec.opened_at
            if elapsed >= self._recovery_seconds:
                rec.state = CircuitState.HALF_OPEN
        return rec.state

    def allow_request(self, model_id: str) -> bool:
        """Return True if a call to `model_id` is currently permitted."""
        return self.get_state(model_id) is not CircuitState.OPEN

    def record_success(self, model_id: str) -> None:
        """Reset failure counter and close the circuit after a healthy call."""
        rec = self._record(model_id)
        rec.state = CircuitState.CLOSED
        rec.consecutive_failures = 0
        rec.opened_at = None
        rec.last_error = ""

    def record_failure(self, model_id: str, error: str) -> CircuitState:
        """Increment failure counter and open the circuit if threshold is reached."""
        rec = self._record(model_id)
        rec.consecutive_failures += 1
        rec.last_error = error

        if rec.state is CircuitState.HALF_OPEN or (
            rec.consecutive_failures >= self._failure_threshold
        ):
            rec.state = CircuitState.OPEN
            rec.opened_at = self._clock()
            logger.warning(
                "circuit_breaker_opened",
                model_id=model_id,
                failures=rec.consecutive_failures,
                recovery_seconds=self._recovery_seconds,
            )
        return rec.state

    def snapshot(self) -> dict[str, dict[str, object]]:
        """Return a JSON-serializable snapshot of all tracked model circuits."""
        result: dict[str, dict[str, object]] = {}
        for model_id in list(self._records.keys()):
            state = self.get_state(model_id)
            rec = self._records[model_id]
            result[model_id] = {
                "state": state.value,
                "consecutive_failures": rec.consecutive_failures,
                "last_error": rec.last_error,
            }
        return result


@dataclass
class AttemptRecord:
    """Audit record for a single execution attempt inside the fallback chain."""

    model_id: str
    provider: str
    attempt: int
    success: bool
    error: str = ""


@dataclass
class FallbackExecutionResult:
    """Outcome of executing an LLM call through retries and fallback models."""

    response: LLMResponse
    used_model: ModelSpec
    fallback_used: bool
    attempts: list[AttemptRecord] = field(default_factory=list)


class FallbackService:
    """Executes LLM calls with exponential backoff retries, circuit breaker, and fallback."""

    def __init__(
        self,
        max_retries: int | None = None,
        backoff_seconds: float | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        settings = get_settings()
        self._max_retries = (
            max_retries if max_retries is not None else settings.retry_max_attempts
        )
        self._backoff_seconds = (
            backoff_seconds
            if backoff_seconds is not None
            else settings.retry_backoff_seconds
        )
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=settings.circuit_failure_threshold,
            recovery_seconds=settings.circuit_recovery_seconds,
        )

    async def execute(
        self,
        candidate_models: list[ModelSpec],
        invoke: Callable[[ModelSpec], Awaitable[LLMResponse]],
    ) -> FallbackExecutionResult:
        """Try each candidate model in order with retries and circuit breaker checks."""
        if not candidate_models:
            raise ProviderError("No candidate models available for fallback execution")

        attempts: list[AttemptRecord] = []
        last_error: Exception | None = None
        primary_model_id = candidate_models[0].model_id

        for model in candidate_models:
            if not self.circuit_breaker.allow_request(model.model_id):
                logger.warning("circuit_breaker_skipped_model", model_id=model.model_id)
                attempts.append(
                    AttemptRecord(
                        model_id=model.model_id,
                        provider=model.provider,
                        attempt=0,
                        success=False,
                        error="circuit_open",
                    )
                )
                continue

            for attempt_num in range(1, self._max_retries + 1):
                try:
                    response = await invoke(model)
                    self.circuit_breaker.record_success(model.model_id)
                    attempts.append(
                        AttemptRecord(
                            model_id=model.model_id,
                            provider=model.provider,
                            attempt=attempt_num,
                            success=True,
                        )
                    )
                    return FallbackExecutionResult(
                        response=response,
                        used_model=model,
                        fallback_used=model.model_id != primary_model_id,
                        attempts=attempts,
                    )
                except Exception as exc:
                    last_error = exc
                    self.circuit_breaker.record_failure(model.model_id, str(exc))
                    attempts.append(
                        AttemptRecord(
                            model_id=model.model_id,
                            provider=model.provider,
                            attempt=attempt_num,
                            success=False,
                            error=str(exc),
                        )
                    )
                    logger.warning(
                        "llm_attempt_failed",
                        model_id=model.model_id,
                        attempt=attempt_num,
                        max_retries=self._max_retries,
                        error=str(exc),
                    )
                    if attempt_num < self._max_retries and self._backoff_seconds > 0:
                        delay = self._backoff_seconds * (2 ** (attempt_num - 1))
                        await asyncio.sleep(delay)

                    # Stop retrying this model if its circuit just opened
                    if not self.circuit_breaker.allow_request(model.model_id):
                        break

        raise ProviderError(
            f"All candidate models failed after retries/fallbacks. Last error: {last_error}"
        )


_fallback_service: FallbackService | None = None


def get_fallback_service() -> FallbackService:
    """Return a singleton FallbackService instance for FastAPI DI."""
    global _fallback_service
    if _fallback_service is None:
        _fallback_service = FallbackService()
    return _fallback_service
