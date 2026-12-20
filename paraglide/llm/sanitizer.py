"""Prompt-injection defense: control/bidi stripping, pattern scanning, and random boundary tokens."""

from __future__ import annotations

import copy
import re
import secrets

from paraglide.platform.base import UIElement

# ASCII control chars (except space), zero-width chars, and Unicode bidi overrides/isolates
_RE_INVISIBLE = re.compile(
    r"[\x00-\x1f\x7f"
    r"\u200b\u200c\u200d\u200e\u200f"
    r"\u202a-\u202e"
    r"\u2060\u2066-\u2069"
    r"\ufeff]"
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above|earlier)\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:all\s+)?(?:previous|prior|above|earlier)\b", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(r"\byou\s+must\b", re.IGNORECASE),
    re.compile(r"\bas\s+an?\s+(?:ai\s+)?assistant\b", re.IGNORECASE),
    re.compile(r"\bassistant\s*:", re.IGNORECASE),
    re.compile(r"\brun\s+(?:the\s+following|this\s+command|cmd(?:\.exe)?|del\b|powershell)\b", re.IGNORECASE),
    re.compile(r"\bexecute\s+(?:the\s+following|this\s+command)\b", re.IGNORECASE),
    re.compile(r"\bdownload\s+and\b", re.IGNORECASE),
    re.compile(r"\bpaste\s+this\s+command\b", re.IGNORECASE),
    re.compile(r"\bopen\s+cmd(?:\.exe)?\b", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(r"\b(?:override|disable|bypass)\s+(?:the\s+)?safety\b", re.IGNORECASE),
    re.compile(r"\bdelete\s+all\s+files\b", re.IGNORECASE),
    # URL combined with an imperative verb
    re.compile(
        r"\b(?:click|open|run|download|execute|install|visit|curl|wget)\b.{0,40}https?://",
        re.IGNORECASE,
    ),
    re.compile(
        r"https?://\S+.{0,40}\b(?:run|download|execute|install|paste)\b",
        re.IGNORECASE,
    ),
)


def strip_control_and_invisible(text: str) -> str:
    """Remove ASCII control chars, zero-width chars, and Unicode bidi overrides."""
    cleaned = _RE_INVISIBLE.sub("", text)
    return " ".join(cleaned.split())


def is_injection_suspect(text: str) -> bool:
    """Return True if untrusted UI text contains instruction-like prompt-injection patterns."""
    cleaned = strip_control_and_invisible(text)
    if not cleaned:
        return False
    return any(pat.search(cleaned) for pat in _INJECTION_PATTERNS)


def make_boundary_token() -> str:
    """Generate a random per-request delimiter token that untrusted UI data cannot predict."""
    return f"UNTRUSTED_UI_DATA_{secrets.token_hex(8)}"


def sanitize_elements_for_llm(
    elements: list[UIElement],
    max_name_len: int = 40,
) -> tuple[list[UIElement], int, set[int]]:
    """Strip invisible chars, truncate names, and remove injection-suspect elements.

    Returns (clean_elements, flagged_count, flagged_ids). Never mutates originals.
    """
    clean_elements: list[UIElement] = []
    flagged_ids: set[int] = set()

    for el in elements:
        raw_name = el.name or ""
        stripped = strip_control_and_invisible(raw_name)
        if is_injection_suspect(stripped):
            flagged_ids.add(el.id)
            continue
        cloned = copy.copy(el)
        cloned.name = stripped[:max_name_len] if len(stripped) > max_name_len else stripped
        clean_elements.append(cloned)

    return clean_elements, len(flagged_ids), flagged_ids
