"""Single-entry-point LLM access gate, reason classification, and RAM-only audit log."""

from __future__ import annotations

import re
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Callable

from paraglide.config import LLMConfig, get_api_key
from paraglide.llm.base import LLMProvider
from paraglide.llm.gemini import GeminiProvider
from paraglide.llm.groq import GroqProvider
from paraglide.llm.router import LLMRouter

if TYPE_CHECKING:
    from paraglide.actions.safety import ConfirmationCallback
    from paraglide.platform.base import WindowInfo
    from paraglide.router.fast_path import FastPathResult
    from paraglide.router.slow_path import NoticeCallback, SlowPathDispatcher, SlowPathResult, StatusCallback
    from paraglide.router.system_intents import SystemIntentMatch


class LLMReason(StrEnum):
    """Enumerated reasons permitted to invoke cloud LLM providers."""

    FREEFORM_EDIT = "FREEFORM_EDIT"
    MULTI_STEP_PLAN = "MULTI_STEP_PLAN"
    AMBIGUOUS_REFERENCE = "AMBIGUOUS_REFERENCE"
    SCREEN_CONTENT_QUESTION = "SCREEN_CONTENT_QUESTION"
    TEXT_GENERATION = "TEXT_GENERATION"
    UNKNOWN_COMMAND = "UNKNOWN_COMMAND"


@dataclass(slots=True)
class TierResults:
    """Summary of all local tier outcomes evaluated before consulting the LLM gate."""

    system_result: SystemIntentMatch | None = None
    fast_path_result: FastPathResult | None = None
    find_element_matches: list[Any] = field(default_factory=list)
    is_compound: bool = False
    compound_locally_valid: bool = False
    nearest_suggestions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GateDecision:
    """Outcome of needs_llm(utterance, tier_results)."""

    allowed: bool
    reason: LLMReason | None = None
    local_message: str = ""
    tiers_tried: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GatePayload:
    """Execution payload passed to request_llm()."""

    transcript: str
    dispatcher: SlowPathDispatcher
    context_window: WindowInfo | None = None
    confirm_cb: ConfirmationCallback | None = None
    status_cb: StatusCallback | None = None
    notice_cb: NoticeCallback | None = None
    tiers_tried: list[str] = field(default_factory=list)
    element_count: int = 0


@dataclass(slots=True)
class LLMLogEntry:
    """RAM-only log entry for approved LLM calls (never written to disk)."""

    timestamp: datetime
    reason: str
    tiers_tried: list[str]
    element_count: int
    provider: str
    latency_ms: float
    success: bool


_LLM_LOG_LOCK = threading.Lock()
_LLM_LOG: deque[LLMLogEntry] = deque(maxlen=100)


def get_llm_log() -> list[LLMLogEntry]:
    """Return a snapshot of RAM-only LLM request logs."""
    with _LLM_LOG_LOCK:
        return list(_LLM_LOG)


def clear_llm_log() -> None:
    """Clear the RAM-only LLM request log."""
    with _LLM_LOG_LOCK:
        _LLM_LOG.clear()


def format_llm_log() -> str:
    """Format the RAM-only LLM request log for `:llmlog`."""
    entries = get_llm_log()
    if not entries:
        return "No LLM requests recorded in this session."
    lines = []
    for idx, e in enumerate(entries, 1):
        ts = e.timestamp.strftime("%H:%M:%S")
        tiers = ",".join(e.tiers_tried) or "none"
        lines.append(
            f"{idx}. [{ts}] reason={e.reason} provider={e.provider or 'none'} "
            f"elements={e.element_count} latency={e.latency_ms:.0f}ms "
            f"tiers=[{tiers}] ok={e.success}"
        )
    return "\n".join(lines)


def build_router_from_config(llm_cfg: LLMConfig, local_only: bool = False) -> LLMRouter:
    """Construct LLMRouter with Groq/Gemini providers inside the gate boundary."""
    if local_only:
        return LLMRouter(providers=[], local_only=True)

    providers: list[LLMProvider] = []
    for name in llm_cfg.provider_order:
        n = name.strip().lower()
        if n == "groq":
            key = get_api_key("GROQ_API_KEY")
            if key:
                providers.append(
                    GroqProvider(
                        api_key=key,
                        config=llm_cfg.groq,
                        timeout_seconds=llm_cfg.timeout_seconds,
                        temperature=llm_cfg.temperature,
                        max_output_tokens=llm_cfg.max_output_tokens,
                    )
                )
        elif n == "gemini":
            key = get_api_key("GEMINI_API_KEY")
            if key:
                providers.append(
                    GeminiProvider(
                        api_key=key,
                        config=llm_cfg.gemini,
                        timeout_seconds=llm_cfg.timeout_seconds,
                        temperature=llm_cfg.temperature,
                        max_output_tokens=llm_cfg.max_output_tokens,
                    )
                )
    return LLMRouter(providers=providers, local_only=local_only)


_RE_GARBLED = re.compile(r"^[\W_]+$|^\[?(?:inaudible|unk|noise|silence|music)\]?$", re.IGNORECASE)
_RE_FREEFORM_EDIT = re.compile(
    r"\b(?:change\s+.+?\s+to\s+.+|replace\s+.+?\s+with\s+.+|fix\s+(?:the\s+)?(?:typo|grammar|spelling)|rewrite\b)\b",
    re.IGNORECASE,
)
_RE_TEXT_GEN = re.compile(
    r"\b(?:summarize|summarise|write\s+(?:a|an|me|the)|draft\s+|reply\s+to\b|compose\b|translate\b|rephrase\b|explain\s+how\s+to)\b",
    re.IGNORECASE,
)
_RE_SCREEN_QUESTION = re.compile(
    r"\b(?:what\s+does\b|what\s+is\s+(?:on\s+screen|this|that)\b|what'?s\s+on\s+(?:the\s+)?screen|explain\s+this\b|read\s+the\s+error)\b",
    re.IGNORECASE,
)
_RE_AMBIGUOUS_REF = re.compile(
    r"\b(?:first|second|third|fourth|last|next|previous)\s+(?:link|button|item|tab|result|heading|field|box)\b|"
    r"\b(?:after|before|under|below|above|next\s+to)\s+the\b",
    re.IGNORECASE,
)
_RE_MULTI_STEP = re.compile(r"\s+(?:and\s+then|then|and)\s+", re.IGNORECASE)


def classify_llm_reason(utterance: str) -> LLMReason:
    """Classify an approved utterance into the most specific LLMReason."""
    text = " ".join(utterance.strip().split())
    if _RE_FREEFORM_EDIT.search(text):
        return LLMReason.FREEFORM_EDIT
    if _RE_TEXT_GEN.search(text):
        return LLMReason.TEXT_GENERATION
    if _RE_SCREEN_QUESTION.search(text):
        return LLMReason.SCREEN_CONTENT_QUESTION
    if _RE_AMBIGUOUS_REF.search(text):
        return LLMReason.AMBIGUOUS_REFERENCE
    if _RE_MULTI_STEP.search(text):
        return LLMReason.MULTI_STEP_PLAN
    return LLMReason.UNKNOWN_COMMAND


def needs_llm(utterance: str, tier_results: TierResults) -> GateDecision:
    """Decide strictly whether the utterance may cross the LLM gate."""
    clean = " ".join(utterance.strip().split())
    tiers_tried = ["system_intents", "fast_path", "global_search"]

    # 1. Empty or garbled transcript -> ask user to repeat locally
    if not clean or _RE_GARBLED.match(clean) or not re.search(r"[a-z0-9]", clean, re.IGNORECASE):
        return GateDecision(
            allowed=False,
            local_message="I didn't catch that; please repeat.",
            tiers_tried=tiers_tried,
        )

    # 2. System family detected (even if slot failed or family is disabled) -> NEVER hit LLM
    sys_res = tier_results.system_result
    if sys_res is not None and sys_res.status != "none":
        if sys_res.status == "needs_slot":
            msg = sys_res.error_message or f"I understood {sys_res.family} but not the value"
            if sys_res.follow_up_prompt:
                msg = f"{msg}. {sys_res.follow_up_prompt}"
            return GateDecision(allowed=False, local_message=msg, tiers_tried=tiers_tried)
        if sys_res.status == "disabled":
            return GateDecision(
                allowed=False,
                local_message=f'"{sys_res.family or sys_res.intent}" is disabled in config.',
                tiers_tried=tiers_tried,
            )
        return GateDecision(
            allowed=False,
            local_message="Handled locally by system intents.",
            tiers_tried=tiers_tried,
        )

    # 3. Compound locally-valid commands -> handled locally
    if tier_results.compound_locally_valid:
        return GateDecision(
            allowed=False,
            local_message="Handled locally as compound command.",
            tiers_tried=tiers_tried,
        )

    # 4. Fast-path UI match / ambiguity / explicit error -> handled locally
    fp = tier_results.fast_path_result
    if fp is not None and fp.status in ("matched", "ambiguous", "error"):
        return GateDecision(
            allowed=False,
            local_message=fp.reason or "Handled locally by UI fast path.",
            tiers_tried=tiers_tried,
        )

    # 5. Global find_element found candidate(s) -> handled locally
    if tier_results.find_element_matches:
        return GateDecision(
            allowed=False,
            local_message="Matched element via local global UI search.",
            tiers_tried=tiers_tried,
        )

    # 6. All local tiers returned no family and no UI match -> allow with explicit reason
    reason = classify_llm_reason(clean)
    return GateDecision(
        allowed=True,
        reason=reason,
        tiers_tried=tiers_tried,
    )


def request_llm(reason: LLMReason, payload: GatePayload) -> SlowPathResult:
    """Single entry point allowed to invoke LLM clients (logs every call in RAM)."""
    if not isinstance(reason, LLMReason):
        raise ValueError(f"Invalid LLMReason: {reason!r}")

    sp_res = payload.dispatcher.run(
        transcript=payload.transcript,
        context_window=payload.context_window,
        confirm_cb=payload.confirm_cb,
        status_cb=payload.status_cb,
        notice_cb=payload.notice_cb,
    )
    total_ms = sum(sp_res.latency_ms_per_step)
    with _LLM_LOG_LOCK:
        _LLM_LOG.append(
            LLMLogEntry(
                timestamp=datetime.now(timezone.utc),
                reason=reason.value,
                tiers_tried=list(payload.tiers_tried),
                element_count=payload.element_count,
                provider=sp_res.provider_used,
                latency_ms=total_ms,
                success=sp_res.success,
            )
        )
    return sp_res


def test_provider_key(provider_name: str, api_key: str) -> tuple[bool, str]:
    """Validate an API key against Groq or Gemini without recording an LLM task turn."""
    key = api_key.strip()
    if not key:
        return False, "API key is empty."
    name = provider_name.strip().lower()
    if name == "groq":
        try:
            import httpx

            r = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {key}"},
                timeout=5.0,
            )
            if r.status_code == 200:
                return True, "Groq API key is valid."
            return False, f"Groq returned HTTP {r.status_code}."
        except Exception as exc:
            return False, f"Groq connection error: {exc}"
    if name == "gemini":
        try:
            from google import genai

            client = genai.Client(api_key=key)
            list(client.models.list(config={"page_size": 1}))
            return True, "Gemini API key is valid."
        except Exception as exc:
            return False, f"Gemini key check failed: {exc}"
    return False, f"Unknown provider: {provider_name}"
