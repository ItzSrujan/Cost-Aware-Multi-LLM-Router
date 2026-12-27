"""Unified interface and normalized schemas for generative LLM providers."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class LLMRequest(BaseModel):
    """Normalized prompt request sent to any generative LLM provider."""

    model_id: str = Field(description="Target model identifier from the registry.")
    prompt: str = Field(min_length=1, description="User prompt text.")
    system_prompt: str | None = Field(
        default=None,
        description="Optional system instruction.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)


class TokenUsage(BaseModel):
    """Token counts returned (or estimated) for a generation call."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(BaseModel):
    """Normalized response returned by every LLM provider adapter."""

    text: str
    model_id: str
    provider: str
    usage: TokenUsage
    latency_ms: float = Field(default=0.0, ge=0.0)
    mock_used: bool = Field(
        default=False,
        description="True when a local mock response was used (no API key configured).",
    )


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for offline/mock usage."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


class BaseLLMProvider(ABC):
    """Contract implemented by OpenAI, Anthropic, and Google provider adapters."""

    provider_name: str

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Send a normalized generation request and return an `LLMResponse`."""
