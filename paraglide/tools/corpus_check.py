"""Run the local-command corpus and LLM-allowlist corpus through Paraglide's routing & gate.

Usage:
    python -m paraglide.tools.corpus_check
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from paraglide.config import RouterConfig
from paraglide.llm.gate import TierResults, needs_llm
from paraglide.platform.base import InteractableRole, Rect, UIElement, WindowInfo
from paraglide.router.fast_path import FastPathMatcher
from paraglide.router.system_intents import SystemIntentRouter, suggest_commands

DEFAULT_CORPUS_PATH = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "local_corpus.txt"
)

ALLOWLIST_CORPUS: list[tuple[str, str]] = [
    ("change hello world to hello there", "FREEFORM_EDIT"),
    ("summarize this page", "TEXT_GENERATION"),
    ("click the second link after the heading", "AMBIGUOUS_REFERENCE"),
    ("reply to this email saying I'll be late", "TEXT_GENERATION"),
    ("what does this error mean", "SCREEN_CONTENT_QUESTION"),
]


def load_corpus(path: Path = DEFAULT_CORPUS_PATH) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def _mock_elements() -> list[UIElement]:
    return [
        UIElement(
            id=1,
            role=InteractableRole.BUTTON,
            name="Save",
            automation_id="btnSave",
            rect=Rect(10, 10, 80, 40),
            enabled=True,
            runtime_id="btn:save",
        ),
        UIElement(
            id=2,
            role=InteractableRole.BUTTON,
            name="Cancel",
            automation_id="btnCancel",
            rect=Rect(90, 10, 160, 40),
            enabled=True,
            runtime_id="btn:cancel",
        ),
    ]


def _mock_windows() -> list[WindowInfo]:
    return [
        WindowInfo(handle=1, title="Notepad", process_name="notepad.exe", pid=100),
        WindowInfo(handle=2, title="Google Chrome", process_name="chrome.exe", pid=200),
    ]


def evaluate_phrase(
    phrase: str,
    sys_router: SystemIntentRouter,
    fp_matcher: FastPathMatcher,
    elements: list[UIElement],
    windows: list[WindowInfo],
) -> tuple[bool, str | None, str]:
    """Evaluate a phrase through Tier 1 -> Tier 2 -> LLM gate.

    Returns (escalated_to_llm, reason_value, detail).
    """
    sys_res = sys_router.route(phrase)
    if sys_res.status != "none":
        return False, None, f"tier1:{sys_res.status}:{sys_res.intent}"

    segments = fp_matcher.split_compound(phrase)
    if len(segments) > 1:
        all_ok = all(
            fp_matcher.match(seg, elements, windows=windows).status != "slow_path"
            for seg in segments
        )
        if all_ok:
            return False, None, "tier2:compound_local"

    fp_res = fp_matcher.match(phrase, elements, windows=windows)
    decision = needs_llm(
        phrase,
        TierResults(
            system_result=sys_res,
            fast_path_result=fp_res,
            is_compound=(len(segments) > 1),
            compound_locally_valid=False,
            nearest_suggestions=suggest_commands(phrase),
        ),
    )
    if decision.allowed and decision.reason is not None:
        return True, decision.reason.value, "tier3:llm"
    return False, None, f"tier2:{fp_res.status}"


def main() -> int:
    phrases = load_corpus()
    sys_router = SystemIntentRouter()
    fp_matcher = FastPathMatcher(RouterConfig())
    elements = _mock_elements()
    windows = _mock_windows()

    unexpected_llm: list[tuple[str, str]] = []
    local_count = 0

    for phrase in phrases:
        escalated, reason, _ = evaluate_phrase(
            phrase, sys_router, fp_matcher, elements, windows
        )
        if escalated:
            unexpected_llm.append((phrase, reason or "UNKNOWN"))
        else:
            local_count += 1

    total = len(phrases)
    pct = (local_count / total * 100.0) if total else 0.0
    print(f"Local corpus: {local_count}/{total} ({pct:.1f}%) handled locally.")
    if unexpected_llm:
        print("Unexpected LLM escalations:")
        for phrase, reason in unexpected_llm:
            print(f"  - {phrase!r} -> {reason}")
    else:
        print("Unexpected LLM escalations: none (0).")

    reason_counts: Counter[str] = Counter()
    allowlist_mismatches: list[tuple[str, str, str | None]] = []
    for phrase, expected_reason in ALLOWLIST_CORPUS:
        escalated, reason, _ = evaluate_phrase(
            phrase, sys_router, fp_matcher, elements, windows
        )
        if escalated and reason:
            reason_counts[reason] += 1
        if not escalated or reason != expected_reason:
            allowlist_mismatches.append((phrase, expected_reason, reason))

    print("Allowlist LLM escalation reasons:")
    for reason, cnt in sorted(reason_counts.items()):
        print(f"  - {reason}: {cnt}")

    if allowlist_mismatches:
        print("Allowlist mismatches:")
        for phrase, exp, got in allowlist_mismatches:
            print(f"  - {phrase!r}: expected={exp}, got={got}")

    return 1 if (unexpected_llm or allowlist_mismatches) else 0


if __name__ == "__main__":
    sys.exit(main())
