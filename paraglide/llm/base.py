"""Abstract LLM provider interface, response models, and provider exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RateLimitInfo:
    """Rate-limit telemetry parsed from provider HTTP headers."""

    remaining_requests: int | None = None
    remaining_tokens: int | None = None
    reset_requests_seconds: float | None = None
    reset_tokens_seconds: float | None = None
    retry_after_seconds: float | None = None


@dataclass(slots=True)
class ProviderResponse:
    """Normalized response returned by every LLMProvider implementation."""

    parsed_json: dict[str, Any] | None
    raw_text: str
    latency_ms: float
    provider_name: str
    rate_limit: RateLimitInfo = field(default_factory=RateLimitInfo)


class ProviderError(RuntimeError):
    """Base error raised by an LLM provider on HTTP/network/SDK failure."""

    def __init__(self, message: str, provider_name: str = "") -> None:
        super().__init__(message)
        self.provider_name = provider_name


class RateLimitError(ProviderError):
    """Raised when a provider returns HTTP 429 or RESOURCE_EXHAUSTED."""

    def __init__(
        self,
        message: str,
        provider_name: str = "",
        retry_after_seconds: float | None = None,
        rate_limit: RateLimitInfo | None = None,
    ) -> None:
        super().__init__(message, provider_name=provider_name)
        self.retry_after_seconds = retry_after_seconds
        self.rate_limit = rate_limit or RateLimitInfo(retry_after_seconds=retry_after_seconds)


class ProviderTimeoutError(ProviderError):
    """Raised when a provider call exceeds the configured timeout."""


class InvalidResponseError(ProviderError):
    """Raised when a provider returns non-JSON or schema-invalid output."""


class LLMProvider(ABC):
    """Provider-agnostic interface for structured JSON slow-path completions."""

    name: str

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        """Send chat messages and return a structured JSON ProviderResponse."""

    async def aclose(self) -> None:
        """Optional cleanup for pooled HTTP clients."""
