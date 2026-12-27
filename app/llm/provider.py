"""Multi-provider LLM adapters (OpenAI, Anthropic, Google Gemini) with mock fallback."""

import time

import httpx

from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.core.logging import get_logger
from app.llm.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    estimate_tokens,
)

logger = get_logger(__name__)


def _mock_response(provider: str, request: LLMRequest, reason: str) -> LLMResponse:
    """Return a deterministic mock response when an API key is absent in dev."""
    text = (
        f"[mock:{provider}/{request.model_id}] ({reason}) "
        f"Received prompt ({len(request.prompt)} chars): {request.prompt[:120]}"
    )
    usage = TokenUsage(
        prompt_tokens=estimate_tokens(request.prompt),
        completion_tokens=estimate_tokens(text),
    )
    return LLMResponse(
        text=text,
        model_id=request.model_id,
        provider=provider,
        usage=usage,
        latency_ms=0.0,
        mock_used=True,
    )


class OpenAIProvider(BaseLLMProvider):
    """OpenAI Chat Completions adapter."""

    provider_name = "openai"
    _endpoint = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str | None = None, timeout_seconds: float | None = None) -> None:
        settings = get_settings()
        self._api_key = (api_key if api_key is not None else settings.openai_api_key).strip()
        self._timeout = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        self._allow_mock = settings.llm_allow_mock_fallback

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self._api_key:
            if self._allow_mock:
                return _mock_response(self.provider_name, request, "OPENAI_API_KEY not set")
            raise ProviderError("OPENAI_API_KEY is not configured")

        messages: list[dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": request.model_id,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("openai_request_failed", model=request.model_id, error=str(exc))
            raise ProviderError(f"OpenAI request failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        text = data["choices"][0]["message"]["content"]
        usage_raw = data.get("usage", {})
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", estimate_tokens(request.prompt))),
            completion_tokens=int(usage_raw.get("completion_tokens", estimate_tokens(text))),
        )
        return LLMResponse(
            text=text,
            model_id=request.model_id,
            provider=self.provider_name,
            usage=usage,
            latency_ms=elapsed_ms,
            mock_used=False,
        )


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Messages API adapter."""

    provider_name = "anthropic"
    _endpoint = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str | None = None, timeout_seconds: float | None = None) -> None:
        settings = get_settings()
        self._api_key = (api_key if api_key is not None else settings.anthropic_api_key).strip()
        self._timeout = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        self._allow_mock = settings.llm_allow_mock_fallback

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self._api_key:
            if self._allow_mock:
                return _mock_response(self.provider_name, request, "ANTHROPIC_API_KEY not set")
            raise ProviderError("ANTHROPIC_API_KEY is not configured")

        payload: dict[str, object] = {
            "model": request.model_id,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system_prompt:
            payload["system"] = request.system_prompt

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("anthropic_request_failed", model=request.model_id, error=str(exc))
            raise ProviderError(f"Anthropic request failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage_raw = data.get("usage", {})
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("input_tokens", estimate_tokens(request.prompt))),
            completion_tokens=int(usage_raw.get("output_tokens", estimate_tokens(text))),
        )
        return LLMResponse(
            text=text,
            model_id=request.model_id,
            provider=self.provider_name,
            usage=usage,
            latency_ms=elapsed_ms,
            mock_used=False,
        )


class GoogleGeminiProvider(BaseLLMProvider):
    """Google Gemini GenerateContent API adapter."""

    provider_name = "google"

    def __init__(self, api_key: str | None = None, timeout_seconds: float | None = None) -> None:
        settings = get_settings()
        self._api_key = (api_key if api_key is not None else settings.google_api_key).strip()
        self._timeout = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        self._allow_mock = settings.llm_allow_mock_fallback

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self._api_key:
            if self._allow_mock:
                return _mock_response(self.provider_name, request, "GOOGLE_API_KEY not set")
            raise ProviderError("GOOGLE_API_KEY is not configured")

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{request.model_id}:generateContent?key={self._api_key}"
        )
        payload: dict[str, object] = {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }
        if request.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("google_request_failed", model=request.model_id, error=str(exc))
            raise ProviderError(f"Google Gemini request failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts)
        usage_raw = data.get("usageMetadata", {})
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("promptTokenCount", estimate_tokens(request.prompt))),
            completion_tokens=int(
                usage_raw.get("candidatesTokenCount", estimate_tokens(text))
            ),
        )
        return LLMResponse(
            text=text,
            model_id=request.model_id,
            provider=self.provider_name,
            usage=usage,
            latency_ms=elapsed_ms,
            mock_used=False,
        )


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter adapter (OpenAI-compatible API giving access to many models with one key)."""

    provider_name = "openrouter"

    _MODEL_SLUG_MAP: dict[str, str] = {
        "gemini-2.0-flash-lite": "google/gemini-2.0-flash-lite-001",
        "gemini-2.0-flash": "google/gemini-2.0-flash-001",
        "gpt-4o-mini": "openai/gpt-4o-mini",
        "gpt-4o": "openai/gpt-4o",
        "claude-3-5-sonnet": "anthropic/claude-3.5-sonnet",
        "claude-opus-4": "anthropic/claude-opus-4",
    }

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        settings = get_settings()
        self._api_key = (api_key if api_key is not None else settings.openrouter_api_key).strip()
        self._endpoint = (
            base_url if base_url is not None else settings.openrouter_base_url
        ).strip()
        self._app_name = settings.openrouter_app_name
        self._timeout = (
            timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
        )
        self._allow_mock = settings.llm_allow_mock_fallback

    def resolve_model_slug(self, provider: str, model_id: str) -> str:
        """Convert registry model_id into OpenRouter's 'provider/model' slug."""
        if "/" in model_id:
            return model_id
        if model_id in self._MODEL_SLUG_MAP:
            return self._MODEL_SLUG_MAP[model_id]
        return f"{provider}/{model_id}"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self._api_key:
            if self._allow_mock:
                return _mock_response(self.provider_name, request, "OPENROUTER_API_KEY not set")
            raise ProviderError("OPENROUTER_API_KEY is not configured")

        messages: list[dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": request.model_id,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": self._app_name,
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("openrouter_request_failed", model=request.model_id, error=str(exc))
            raise ProviderError(f"OpenRouter request failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        text = data["choices"][0]["message"]["content"]
        usage_raw = data.get("usage", {})
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", estimate_tokens(request.prompt))),
            completion_tokens=int(usage_raw.get("completion_tokens", estimate_tokens(text))),
        )
        return LLMResponse(
            text=text,
            model_id=request.model_id,
            provider=self.provider_name,
            usage=usage,
            latency_ms=elapsed_ms,
            mock_used=False,
        )


class MultiProviderGateway:
    """Dispatches normalized LLM requests to direct providers or OpenRouter fallback."""

    def __init__(
        self,
        providers: dict[str, BaseLLMProvider] | None = None,
        openrouter: OpenRouterProvider | None = None,
    ) -> None:
        self._providers: dict[str, BaseLLMProvider] = providers or {
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
            "google": GoogleGeminiProvider(),
            "openrouter": OpenRouterProvider(),
        }
        self._openrouter = openrouter or self._providers.get("openrouter")

    def get_provider(self, provider_name: str) -> BaseLLMProvider:
        provider = self._providers.get(provider_name.lower().strip())
        if provider is None:
            raise ProviderError(f"Unsupported LLM provider: {provider_name}")
        return provider

    async def generate(self, provider_name: str, request: LLMRequest) -> LLMResponse:
        normalized = provider_name.lower().strip()
        provider = self.get_provider(normalized)

        # If a direct provider key isn't set, automatically route through OpenRouter when configured
        direct_key_missing = not getattr(provider, "_api_key", "")
        openrouter_configured = (
            self._openrouter is not None
            and isinstance(self._openrouter, OpenRouterProvider)
            and bool(self._openrouter._api_key)
        )
        if normalized != "openrouter" and direct_key_missing and openrouter_configured:
            slug = self._openrouter.resolve_model_slug(normalized, request.model_id)
            routed_request = request.model_copy(update={"model_id": slug})
            return await self._openrouter.generate(routed_request)

        return await provider.generate(request)


_gateway: MultiProviderGateway | None = None


def get_llm_gateway() -> MultiProviderGateway:
    """Return a singleton MultiProviderGateway instance for FastAPI DI."""
    global _gateway
    if _gateway is None:
        _gateway = MultiProviderGateway()
    return _gateway
