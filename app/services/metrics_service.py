"""Observability tracing hook (Langfuse OTLP/HTTP v4 endpoint with nested spans)."""

import base64
import json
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


def _build_span(
    *,
    trace_id: str,
    span_id: str,
    parent_span_id: str | None,
    name: str,
    start_ns: int,
    end_ns: int,
    input_value: str | None = None,
    output_value: str | None = None,
    metadata: dict[str, object] | None = None,
    observation_type: str | None = None,
    model: str | None = None,
    usage_details: dict[str, int] | None = None,
    cost_details: dict[str, float] | None = None,
    status_code: int = 1,
) -> dict[str, Any]:
    """Build a single OTLP JSON span dict compatible with Langfuse v4."""
    attributes: list[dict[str, Any]] = []
    if input_value is not None:
        attributes.append(
            {"key": "langfuse.observation.input", "value": _to_otel_value(input_value)}
        )
    if output_value is not None:
        attributes.append(
            {"key": "langfuse.observation.output", "value": _to_otel_value(output_value)}
        )
    if observation_type:
        attributes.append(
            {"key": "langfuse.observation.type", "value": _to_otel_value(observation_type)}
        )
    if model:
        attributes.append(
            {"key": "langfuse.observation.model.name", "value": _to_otel_value(model)}
        )
    if usage_details:
        attributes.append(
            {
                "key": "langfuse.observation.usage_details",
                "value": _to_otel_value(json.dumps(usage_details)),
            }
        )
    if cost_details:
        attributes.append(
            {
                "key": "langfuse.observation.cost_details",
                "value": _to_otel_value(json.dumps(cost_details)),
            }
        )
    if parent_span_id is None:
        attributes.append({"key": "langfuse.trace.name", "value": _to_otel_value(name)})
    for key, value in (metadata or {}).items():
        attributes.append(
            {"key": f"langfuse.observation.metadata.{key}", "value": _to_otel_value(value)}
        )

    span: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": 1,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(max(start_ns, end_ns)),
        "attributes": attributes,
        "status": {"code": status_code},
    }
    if parent_span_id is not None:
        span["parentSpanId"] = parent_span_id
    return span


class TracingService:
    """Sends lightweight OTLP/HTTP JSON traces (with child spans) to Langfuse v4."""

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

    def build_otlp_payload(
        self,
        *,
        name: str,
        query: str,
        output: str,
        metadata: dict[str, object],
        child_spans: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Construct the OTLP JSON payload containing the root span and nested child spans."""
        now_ns = time.time_ns()
        latency_ms = float(metadata.get("latency_ms", 0.0) or 0.0)
        root_start_ns = max(0, now_ns - int(latency_ms * 1_000_000))

        trace_id = secrets.token_hex(16)
        root_span_id = secrets.token_hex(8)

        spans: list[dict[str, Any]] = [
            _build_span(
                trace_id=trace_id,
                span_id=root_span_id,
                parent_span_id=None,
                name=name,
                start_ns=root_start_ns,
                end_ns=now_ns,
                input_value=query,
                output_value=output,
                metadata=metadata,
            )
        ]

        cursor_ns = root_start_ns
        for child in child_spans or []:
            dur_ms = max(0.0, float(child.get("duration_ms", 0.0) or 0.0))
            child_end_ns = min(now_ns, cursor_ns + int(dur_ms * 1_000_000))
            spans.append(
                _build_span(
                    trace_id=trace_id,
                    span_id=secrets.token_hex(8),
                    parent_span_id=root_span_id,
                    name=str(child["name"]),
                    start_ns=cursor_ns,
                    end_ns=child_end_ns,
                    input_value=child.get("input"),
                    output_value=child.get("output"),
                    metadata=child.get("metadata"),
                    observation_type=child.get("observation_type"),
                    model=child.get("model"),
                    usage_details=child.get("usage_details"),
                    cost_details=child.get("cost_details"),
                )
            )
            cursor_ns = child_end_ns

        return {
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
                            "spans": spans,
                        }
                    ],
                }
            ]
        }

    async def record_trace(
        self,
        *,
        name: str,
        query: str,
        output: str,
        metadata: dict[str, object],
        child_spans: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Emit an OTLP/HTTP trace (and optional child spans) to Langfuse v4; never raises."""
        if not self.enabled:
            return False

        token = base64.b64encode(f"{self._public_key}:{self._secret_key}".encode()).decode()
        payload = self.build_otlp_payload(
            name=name,
            query=query,
            output=output,
            metadata=metadata,
            child_spans=child_spans,
        )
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
