"""Groq OpenAI-compatible async LLM provider using pooled httpx.AsyncClient."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from paraglide.config import GroqConfig
from paraglide.llm.base import (
    InvalidResponseError,
    LLMProvider,
    ProviderError,
    ProviderResponse,
    ProviderTimeoutError,
    RateLimitError,
)
from paraglide.llm.rate_limiter import parse_rate_limit_headers


class GroqProvider(LLMProvider):
    """Primary LLM provider via Groq's OpenAI-compatible chat completions API."""

    name = "groq"

    def __init__(
        self,
        api_key: str,
        config: GroqConfig | None = None,
        timeout_seconds: float = 6.0,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._cfg = config or GroqConfig()
        self._timeout = timeout_seconds
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._owns_client = client is None
        self._client = client
        self._client_loop_id: int | None = None

    def _get_client(self) -> httpx.AsyncClient:
        import asyncio

        if not self._owns_client and self._client is not None:
            return self._client
        loop_id = id(asyncio.get_running_loop())
        if self._client is None or self._client.is_closed or self._client_loop_id != loop_id:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout),
                limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
            )
            self._client_loop_id = loop_id
        return self._client

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self._cfg.model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        if self._cfg.reasoning_effort and "gpt-oss" in self._cfg.model.lower():
            payload["reasoning_effort"] = self._cfg.reasoning_effort
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        client = self._get_client()
        try:
            resp = await client.post(
                self._cfg.endpoint,
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Groq request timed out after {self._timeout:.1f}s",
                provider_name=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Groq HTTP error: {exc}", provider_name=self.name) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        rl = parse_rate_limit_headers(resp.headers)

        if resp.status_code == 429:
            raise RateLimitError(
                "Groq rate limited (429)",
                provider_name=self.name,
                retry_after_seconds=rl.retry_after_seconds or 10.0,
                rate_limit=rl,
            )

        if resp.status_code >= 500:
            raise ProviderError(
                f"Groq server error ({resp.status_code})",
                provider_name=self.name,
            )

        if resp.status_code >= 400:
            raise ProviderError(
                f"Groq client error ({resp.status_code})",
                provider_name=self.name,
            )

        try:
            body = resp.json()
            raw_text = str(body["choices"][0]["message"]["content"] or "")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise InvalidResponseError(
                f"Groq returned malformed envelope: {exc}",
                provider_name=self.name,
            ) from exc

        try:
            parsed = json.loads(raw_text)
        except ValueError as exc:
            raise InvalidResponseError(
                f"Groq returned invalid JSON: {exc}",
                provider_name=self.name,
            ) from exc

        if not isinstance(parsed, dict):
            raise InvalidResponseError(
                "Groq JSON output is not an object",
                provider_name=self.name,
            )

        return ProviderResponse(
            parsed_json=parsed,
            raw_text=raw_text,
            latency_ms=latency_ms,
            provider_name=self.name,
            rate_limit=rl,
        )

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()
