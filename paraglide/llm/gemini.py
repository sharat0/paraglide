"""Gemini fallback LLM provider using the official google-genai SDK."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from paraglide.config import GeminiConfig
from paraglide.llm.base import (
    InvalidResponseError,
    LLMProvider,
    ProviderError,
    ProviderResponse,
    ProviderTimeoutError,
    RateLimitError,
    RateLimitInfo,
)


class GeminiProvider(LLMProvider):
    """Fallback LLM provider via Google's official `google-genai` SDK."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        config: GeminiConfig | None = None,
        timeout_seconds: float = 4.0,
        temperature: float = 0.1,
        max_output_tokens: int = 256,
        client: Any = None,
    ) -> None:
        self._api_key = api_key
        self._cfg = config or GeminiConfig()
        self._timeout = timeout_seconds
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._client = client

    def _ensure_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _build_prompt_and_system(
        self, messages: list[dict[str, str]]
    ) -> tuple[str | None, str]:
        system_parts: list[str] = []
        user_parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_parts.append(content)
            else:
                user_parts.append(f"{role.upper()}: {content}" if role != "user" else content)
        return ("\n\n".join(system_parts) or None), "\n\n".join(user_parts)

    def _call_sync(
        self,
        system_instruction: str | None,
        contents: str,
        json_schema: dict[str, Any] | None,
    ) -> str:
        from google.genai import types

        client = self._ensure_client()
        cfg_kwargs: dict[str, Any] = {
            "temperature": self._temperature,
            "max_output_tokens": self._max_output_tokens,
            "response_mime_type": "application/json",
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if json_schema is not None:
            cfg_kwargs["response_json_schema"] = json_schema

        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)
        resp = client.models.generate_content(
            model=self._cfg.model,
            contents=contents,
            config=gen_cfg,
        )
        return str(getattr(resp, "text", "") or "")

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        t0 = time.perf_counter()
        system_instruction, contents = self._build_prompt_and_system(messages)

        try:
            raw_text = await asyncio.wait_for(
                asyncio.to_thread(self._call_sync, system_instruction, contents, json_schema),
                timeout=self._timeout,
            )
        except asyncio.TimeoutError as exc:
            raise ProviderTimeoutError(
                f"Gemini request timed out after {self._timeout:.1f}s",
                provider_name=self.name,
            ) from exc
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if "429" in low or "resource_exhausted" in low or "quota" in low:
                raise RateLimitError(
                    f"Gemini rate limited: {msg}",
                    provider_name=self.name,
                    retry_after_seconds=15.0,
                    rate_limit=RateLimitInfo(retry_after_seconds=15.0),
                ) from exc
            raise ProviderError(f"Gemini error: {msg}", provider_name=self.name) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            parsed = json.loads(raw_text)
        except ValueError as exc:
            raise InvalidResponseError(
                f"Gemini returned invalid JSON: {exc}",
                provider_name=self.name,
            ) from exc

        if not isinstance(parsed, dict):
            raise InvalidResponseError(
                "Gemini JSON output is not an object",
                provider_name=self.name,
            )

        return ProviderResponse(
            parsed_json=parsed,
            raw_text=raw_text,
            latency_ms=latency_ms,
            provider_name=self.name,
            rate_limit=RateLimitInfo(),
        )
