"""FastAPI application entrypoint for the Cost-Aware Multi-LLM Router."""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.config import get_settings
from app.core.exceptions import RouterAppError
from app.core.logging import configure_logging, get_logger
from app.db.database import close_db
from app.services.cache_service import close_redis


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup and shutdown lifecycle hooks for the FastAPI app."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_json=settings.log_json)
    logger = get_logger("app.lifespan")
    logger.info(
        "service_starting",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )
    yield
    await close_redis()
    await close_db()
    logger.info("service_stopped", service=settings.app_name)


def create_app() -> FastAPI:
    """Application factory creating and configuring the FastAPI instance."""
    settings = get_settings()

    app = FastAPI(
        title="Cost-Aware Multi-LLM Router",
        description=(
            "Routes incoming queries to the most cost-effective LLM based on "
            "typed complexity classification, policies, and reliability guards."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        """Attach a request ID and log method, path, status, and latency."""
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        start = time.perf_counter()

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        logger = get_logger("app.http")
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=duration_ms,
        )
        return response

    @app.exception_handler(RouterAppError)
    async def router_app_error_handler(_: Request, exc: RouterAppError) -> JSONResponse:
        """Convert domain exceptions into consistent JSON error responses."""
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "detail": exc.message},
        )

    app.include_router(api_router)
    return app


app = create_app()
