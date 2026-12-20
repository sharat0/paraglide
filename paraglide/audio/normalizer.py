"""Transcript normalization and spoken confirmation parsing."""

from __future__ import annotations

import re

_RE_TRAILING_PUNCT = re.compile(r"[.,!?;:]+$")

_CONFIRM_YES = frozenset({"yes", "yeah", "yep", "confirm", "ok", "okay", "proceed"})
_CONFIRM_NO = frozenset({"no", "nope", "cancel", "stop", "abort", "deny", "dont", "don't"})


def normalize_transcript(raw: str) -> str:
    """Normalize Whisper output for command routing.

    Collapses whitespace and strips trailing sentence punctuation (e.g. 'hello world.' -> 'hello world').
    Preserves internal casing/words for `type ...` payloads.
    """
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return ""
    cleaned = _RE_TRAILING_PUNCT.sub("", cleaned).strip()
    return cleaned


def parse_confirmation_speech(raw: str) -> bool | None:
    """Parse spoken yes/no/confirm/cancel into True, False, or None if unrecognized."""
    norm = normalize_transcript(raw).lower()
    if not norm:
        return None
    words = norm.split()
    if len(words) == 1:
        if words[0] in _CONFIRM_YES:
            return True
        if words[0] in _CONFIRM_NO:
            return False
    if any(w in _CONFIRM_NO for w in words):
        return False
    if any(w in _CONFIRM_YES for w in words):
        return True
    return None
