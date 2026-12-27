"""Custom domain exceptions for the Cost-Aware Multi-LLM Router."""


class RouterAppError(Exception):
    """Base exception for application-level errors."""

    def __init__(self, message: str, status_code: int = 500, error_code: str = "internal_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class DatabaseUnavailableError(RouterAppError):
    """Raised when PostgreSQL cannot be reached or fails a query."""

    def __init__(self, message: str = "Database is currently unavailable"):
        super().__init__(message=message, status_code=503, error_code="database_unavailable")


class CacheUnavailableError(RouterAppError):
    """Raised when Redis cannot be reached."""

    def __init__(self, message: str = "Cache is currently unavailable"):
        super().__init__(message=message, status_code=503, error_code="cache_unavailable")


class ClassificationError(RouterAppError):
    """Raised when a query classifier (Jev/Laya) fails to produce a valid decision."""

    def __init__(self, message: str = "Failed to classify query"):
        super().__init__(message=message, status_code=502, error_code="classification_error")


class RoutingError(RouterAppError):
    """Raised when no eligible model satisfies the routing constraints."""

    def __init__(self, message: str = "No eligible LLM matched routing constraints"):
        super().__init__(message=message, status_code=422, error_code="routing_error")


class ProviderError(RouterAppError):
    """Raised when an upstream LLM provider call fails."""

    def __init__(self, message: str = "Upstream LLM provider request failed"):
        super().__init__(message=message, status_code=502, error_code="provider_error")
