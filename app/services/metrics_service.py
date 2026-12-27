"""Observability tracing hook (Langfuse OTLP/HTTP v4 endpoint with safe offline no-op)."""

import base64
import secrets
import time
from typing import Any

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def _to_otel_value(value: Any) -> dict[str, Any]:
    """Convert a Python value into an OTLP JSON AnyValue object."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


class TracingService:
    """Sends lightweight OTLP/HTTP JSON traces to Langfuse v4 when keys are configured."""

    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
    ) -> None:
        settings = get_settings()
        self._public_key = (
            public_key if public_key is not None else settings.langfuse_public_key
        ).strip()
        self._secret_key = (
            secret_key if secret_key is not None else settings.langfuse_secret_key
        ).strip()
        self._host = (host if host is not None else settings.langfuse_host).rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(self._public_key and self._secret_key)

    async def record_trace(
        self,
        *,
        name: str,
        query: str,
        output: str,
        metadata: dict[str, object],
    ) -> bool:
        """Emit an OTLP/HTTP trace span to Langfuse v4; never raises on failure."""
        if not self.enabled:
            return False

        token = base64.b64encode(f"{self._public_key}:{self._secret_key}".encode()).decode()
        now_ns = time.time_ns()
        latency_ms = float(metadata.get("latency_ms", 0.0) or 0.0)
        start_ns = max(0, now_ns - int(latency_ms * 1_000_000))

        trace_id = secrets.token_hex(16)
        span_id = secrets.token_hex(8)

        attributes: list[dict[str, Any]] = [
            {"key": "langfuse.observation.input", "value": _to_otel_value(query)},
            {"key": "langfuse.observation.output", "value": _to_otel_value(output)},
            {"key": "langfuse.trace.name", "value": _to_otel_value(name)},
        ]
        for key, value in metadata.items():
            attributes.append(
                {"key": f"langfuse.observation.metadata.{key}", "value": _to_otel_value(value)}
            )

        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": "cost-aware-multi-llm-router"},
                            }
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "llm-router", "version": "0.1.0"},
                            "spans": [
                                {
                                    "traceId": trace_id,
                                    "spanId": span_id,
                                    "name": name,
                                    "kind": 1,
                                    "startTimeUnixNano": str(start_ns),
                                    "endTimeUnixNano": str(now_ns),
                                    "attributes": attributes,
                                    "status": {"code": 1},
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
            "x-langfuse-ingestion-version": "4",
        }
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.post(
                    f"{self._host}/api/public/otel/v1/traces",
                    json=payload,
                    headers=headers,
                )
                if resp.is_error:
                    logger.warning(
                        "langfuse_trace_error_response",
                        status_code=resp.status_code,
                        body=resp.text[:300],
                    )
                resp.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("langfuse_trace_failed", error=str(exc))
            return False


_tracing_service: TracingService | None = None


def get_tracing_service() -> TracingService:
    """Return a singleton TracingService instance for FastAPI DI."""
    global _tracing_service
    if _tracing_service is None:
        _tracing_service = TracingService()
    return _tracing_service
