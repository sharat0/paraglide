"""Per-provider rate-limit header parser and proactive exhaustion tracker."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping

from paraglide.llm.base import RateLimitInfo

_RE_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?")


def parse_duration_seconds(raw: str | None) -> float | None:
    """Parse seconds or Go-style durations (e.g. '12', '2.5s', '1m30s', '500ms')."""
    if not raw:
        return None
    s = raw.strip().lower()
    if not s:
        return None
    try:
        return max(0.0, float(s))
    except ValueError:
        pass
    m = _RE_DURATION.fullmatch(s)
    if not m or not any(m.groups()):
        return None
    hours = float(m.group(1) or 0.0)
    minutes = float(m.group(2) or 0.0)
    seconds = float(m.group(3) or 0.0)
    millis = float(m.group(4) or 0.0)
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def _parse_int(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def parse_rate_limit_headers(headers: Mapping[str, str]) -> RateLimitInfo:
    """Extract x-ratelimit-* and retry-after headers (case-insensitive)."""
    low = {k.lower(): v for k, v in headers.items()}
    return RateLimitInfo(
        remaining_requests=_parse_int(low.get("x-ratelimit-remaining-requests")),
        remaining_tokens=_parse_int(low.get("x-ratelimit-remaining-tokens")),
        reset_requests_seconds=parse_duration_seconds(low.get("x-ratelimit-reset-requests")),
        reset_tokens_seconds=parse_duration_seconds(low.get("x-ratelimit-reset-tokens")),
        retry_after_seconds=parse_duration_seconds(low.get("retry-after")),
    )


class RateLimitTracker:
    """Tracks remaining requests/tokens and cooldown windows per provider."""

    def __init__(
        self,
        provider_name: str,
        min_remaining_requests: int = 1,
        min_remaining_tokens: int = 400,
    ) -> None:
        self.provider_name = provider_name
        self._min_req = min_remaining_requests
        self._min_tok = min_remaining_tokens

        self.remaining_requests: int | None = None
        self.remaining_tokens: int | None = None
        self._cooldown_until: float = 0.0
        self._req_reset_at: float = 0.0
        self._tok_reset_at: float = 0.0

    def update(self, info: RateLimitInfo) -> None:
        """Record rate-limit info from a provider response."""
        now = time.monotonic()
        if info.remaining_requests is not None:
            self.remaining_requests = info.remaining_requests
        if info.remaining_tokens is not None:
            self.remaining_tokens = info.remaining_tokens
        if info.reset_requests_seconds is not None:
            self._req_reset_at = now + info.reset_requests_seconds
        if info.reset_tokens_seconds is not None:
            self._tok_reset_at = now + info.reset_tokens_seconds
        if info.retry_after_seconds is not None and info.retry_after_seconds > 0:
            self._cooldown_until = max(self._cooldown_until, now + info.retry_after_seconds)

    def mark_cooldown(self, seconds: float) -> None:
        """Place provider in cooldown without calling it again until expiry."""
        self._cooldown_until = max(self._cooldown_until, time.monotonic() + max(0.0, seconds))

    def _clear_expired(self, now: float) -> None:
        if self._req_reset_at and now >= self._req_reset_at:
            self.remaining_requests = None
            self._req_reset_at = 0.0
        if self._tok_reset_at and now >= self._tok_reset_at:
            self.remaining_tokens = None
            self._tok_reset_at = 0.0

    def is_available(self) -> bool:
        """Return False BEFORE hitting a limit if cooling down or nearly exhausted."""
        now = time.monotonic()
        self._clear_expired(now)
        if now < self._cooldown_until:
            return False
        if self.remaining_requests is not None and self.remaining_requests <= self._min_req:
            return False
        if self.remaining_tokens is not None and self.remaining_tokens <= self._min_tok:
            return False
        return True

    def cooldown_remaining_seconds(self) -> float:
        return max(0.0, self._cooldown_until - time.monotonic())

    def low_rate_hint(self) -> str:
        """Return a short indicator when remaining quota is getting low, else ''."""
        now = time.monotonic()
        self._clear_expired(now)
        if now < self._cooldown_until:
            rem = int(round(self._cooldown_until - now))
            return f"{self.provider_name}: cooling ({rem}s)"
        if self.remaining_requests is not None and self.remaining_requests <= 5:
            return f"{self.provider_name}: {self.remaining_requests} req left"
        if self.remaining_tokens is not None and self.remaining_tokens <= 1500:
            return f"{self.provider_name}: {self.remaining_tokens} tok left"
        return ""
