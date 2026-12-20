"""LLM provider router with proactive rate-limit skipping, single JSON retry, and fallback."""

from __future__ import annotations

from typing import Any

from paraglide.llm.base import (
    InvalidResponseError,
    LLMProvider,
    ProviderError,
    ProviderResponse,
    ProviderTimeoutError,
    RateLimitError,
)
from paraglide.llm.rate_limiter import RateLimitTracker

COOLING_DOWN_MESSAGE = "AI cooling down, built-in commands still work"


class AllProvidersUnavailableError(RuntimeError):
    """Raised when local_only is enabled or every configured LLM provider is unavailable."""


class LLMRouter:
    """Routes structured JSON completions across ordered providers with rate tracking."""

    def __init__(
        self,
        providers: list[LLMProvider],
        local_only: bool = False,
        trackers: dict[str, RateLimitTracker] | None = None,
    ) -> None:
        self._providers = providers
        self._local_only = local_only
        self._trackers: dict[str, RateLimitTracker] = trackers or {
            p.name: RateLimitTracker(p.name) for p in providers
        }
        self.last_provider_used: str = ""
        self.last_error: str = ""

    def get_tracker(self, provider_name: str) -> RateLimitTracker | None:
        return self._trackers.get(provider_name)

    def low_rate_hint(self) -> str:
        """Return a short hint if the active/last provider is running low on quota."""
        hints = [
            h for p in self._providers if (h := self._trackers[p.name].low_rate_hint())
        ]
        return " | ".join(hints)

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        if self._local_only:
            raise AllProvidersUnavailableError("Local-only mode is enabled")

        if not self._providers:
            raise AllProvidersUnavailableError(COOLING_DOWN_MESSAGE)

        errors: list[str] = []
        for provider in self._providers:
            tracker = self._trackers.setdefault(provider.name, RateLimitTracker(provider.name))
            if not tracker.is_available():
                rem = tracker.cooldown_remaining_seconds()
                errors.append(f"{provider.name}: skipped (cooling down {rem:.0f}s or exhausted)")
                continue

            # Allow one retry on invalid JSON output before falling back
            for attempt in range(2):
                try:
                    resp = await provider.complete(messages, json_schema=json_schema)
                    tracker.update(resp.rate_limit)
                    self.last_provider_used = provider.name
                    self.last_error = ""
                    return resp
                except InvalidResponseError as exc:
                    errors.append(f"{provider.name} (attempt {attempt + 1}): {exc}")
                    if attempt == 0:
                        continue
                    break
                except RateLimitError as exc:
                    tracker.update(exc.rate_limit)
                    tracker.mark_cooldown(exc.retry_after_seconds or 10.0)
                    errors.append(f"{provider.name}: rate limited")
                    break
                except ProviderTimeoutError as exc:
                    tracker.mark_cooldown(3.0)
                    errors.append(f"{provider.name}: timeout ({exc})")
                    break
                except ProviderError as exc:
                    tracker.mark_cooldown(5.0)
                    errors.append(f"{provider.name}: {exc}")
                    break

        self.last_error = "; ".join(errors)
        raise AllProvidersUnavailableError(COOLING_DOWN_MESSAGE)

    async def aclose(self) -> None:
        for provider in self._providers:
            try:
                await provider.aclose()
            except Exception:
                pass
