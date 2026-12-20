"""Phonetic + fuzzy ASR correction and local corrections.json learning."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jellyfish
from rapidfuzz import fuzz

from paraglide.platform.base import WindowInfo

_KNOWN_VERBS = (
    "open",
    "launch",
    "start",
    "close",
    "quit",
    "exit",
    "switch to",
    "focus",
    "click",
    "tap",
    "type",
    "enter",
    "write",
    "press",
    "scroll",
    "select",
    "clear",
)

_APP_TARGET_VERBS = frozenset(
    {"open", "launch", "start", "close", "quit", "exit", "switch to", "focus"}
)

_RE_FIRST_TWO = re.compile(r"^(\S+)(?:\s+(\S+))?(?:\s+(.*))?$")


@dataclass(slots=True)
class ASRCorrectionResult:
    """Outcome of ASR verb + target correction."""

    status: Literal["ok", "ambiguous"]
    corrected_text: str
    heard_target: str = ""
    chosen_target: str = ""
    candidates: list[tuple[str, float]] = field(default_factory=list)


def _phonetic_similarity(a: str, b: str) -> float:
    """Compute phonetic similarity using jellyfish metaphone (and soundex fallback) + fuzz.ratio."""
    a_clean = re.sub(r"[^a-z0-9 ]+", "", a.lower()).strip()
    b_clean = re.sub(r"[^a-z0-9 ]+", "", b.lower()).strip()
    if not a_clean or not b_clean:
        return 0.0

    a_ns = a_clean.replace(" ", "")
    b_ns = b_clean.replace(" ", "")

    m_a = jellyfish.metaphone(a_clean)
    m_a_ns = jellyfish.metaphone(a_ns)
    m_b = jellyfish.metaphone(b_clean)
    m_b_ns = jellyfish.metaphone(b_ns)

    meta_score = max(fuzz.ratio(m_a, m_b), fuzz.ratio(m_a_ns, m_b_ns))

    try:
        s_a = jellyfish.soundex(a_ns)
        s_b = jellyfish.soundex(b_ns)
        sdx_score = fuzz.ratio(s_a, s_b) * 0.9
    except Exception:
        sdx_score = 0.0

    return float(max(meta_score, sdx_score))


def _blended_score(query: str, candidate: str) -> float:
    q_low = " ".join(query.lower().split())
    c_low = " ".join(candidate.lower().split())
    if not q_low or not c_low:
        return 0.0
    if q_low == c_low:
        return 100.0
    q_ns = q_low.replace(" ", "")
    c_ns = c_low.replace(" ", "")
    if q_ns == c_ns:
        return 100.0

    str_score = max(fuzz.WRatio(q_low, c_low), fuzz.ratio(q_ns, c_ns))
    phon_score = _phonetic_similarity(q_low, c_low)
    return 0.45 * str_score + 0.55 * phon_score


def list_start_menu_app_names() -> list[str]:
    """Discover installed Start Menu shortcut (.lnk) names on Windows."""
    names: list[str] = []
    seen: set[str] = set()
    start_dirs = [
        Path(os.environ.get("APPDATA", ""))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
        Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
    ]
    for base in start_dirs:
        if not base.is_dir():
            continue
        try:
            for lnk in base.rglob("*.lnk"):
                stem = lnk.stem.strip()
                low = stem.lower()
                if stem and low not in seen:
                    seen.add(low)
                    names.append(stem)
        except Exception:
            continue
    return names


class ASRCorrector:
    """Corrects misheard command verbs and app/window targets, and learns locally."""

    def __init__(
        self,
        app_aliases: dict[str, str] | None = None,
        installed_apps: list[str] | None = None,
        corrections_path: Path | str | None = "corrections.json",
        auto_accept_threshold: float = 80.0,
        suggest_threshold: float = 60.0,
        clear_margin: float = 5.0,
    ) -> None:
        self._app_aliases = app_aliases or {}
        self._installed_apps = list(installed_apps) if installed_apps is not None else []
        self._corrections_path = Path(corrections_path) if corrections_path else None
        self._auto_threshold = auto_accept_threshold
        self._suggest_threshold = suggest_threshold
        self._margin = clear_margin
        self._learned: dict[str, str] = {}
        self._load_corrections()

    def set_installed_apps(self, apps: list[str]) -> None:
        self._installed_apps = list(apps)

    def _load_corrections(self) -> None:
        if self._corrections_path is None or not self._corrections_path.is_file():
            return
        try:
            raw = json.loads(self._corrections_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._learned = {
                    str(k).strip().lower(): str(v).strip()
                    for k, v in raw.items()
                    if str(k).strip() and str(v).strip()
                }
        except Exception:
            self._learned = {}

    def learn_correction(self, heard: str, intended: str) -> None:
        """Persist a confirmed (heard -> intended) target correction locally."""
        key = " ".join(heard.strip().lower().split())
        val = " ".join(intended.strip().split())
        if not key or not val:
            return
        self._learned[key] = val
        if self._corrections_path is not None:
            try:
                self._corrections_path.parent.mkdir(parents=True, exist_ok=True)
                self._corrections_path.write_text(
                    json.dumps(self._learned, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def _correct_verb(self, text: str) -> tuple[str, str, str]:
        """Return (verb, remainder, full_corrected_text)."""
        low = text.lower().strip()
        for v in sorted(_KNOWN_VERBS, key=len, reverse=True):
            if low == v:
                return v, "", v
            if low.startswith(v + " "):
                return v, text[len(v) :].strip(), text

        m = _RE_FIRST_TWO.match(text)
        if not m:
            return "", "", text
        w1 = m.group(1)
        w2 = m.group(2) or ""
        rest_after_w1 = f"{w2} {m.group(3) or ''}".strip() if w2 else ""
        rest_after_w2 = (m.group(3) or "").strip()

        # Check two-word joined (e.g. "oh pen" -> "open") vs single-word verb
        candidates_to_try: list[tuple[str, str]] = [(w1, rest_after_w1)]
        if w2:
            candidates_to_try.insert(0, (f"{w1}{w2}", rest_after_w2))
            candidates_to_try.insert(1, (f"{w1} {w2}", rest_after_w2))

        best_verb = ""
        best_rest = ""
        best_score = 0.0
        for probe, rem in candidates_to_try:
            for verb in _KNOWN_VERBS:
                sc = _blended_score(probe, verb)
                if sc > best_score:
                    best_score = sc
                    best_verb = verb
                    best_rest = rem

        if best_score >= 80.0 and best_verb:
            rebuilt = f"{best_verb} {best_rest}".strip()
            return best_verb, best_rest, rebuilt

        return "", "", text

    def _build_app_candidates(self, windows: list[WindowInfo] | None) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []

        def add(name: str) -> None:
            clean = " ".join(name.strip().split())
            low = clean.lower()
            if clean and low not in seen:
                seen.add(low)
                out.append(clean)

        for alias in self._app_aliases:
            add(alias)
        for app in self._installed_apps:
            add(app)
        if windows:
            for w in windows:
                stem = w.process_name.rsplit(".", 1)[0]
                if stem:
                    add(stem)
                if w.title:
                    add(w.title)
        return out

    def correct(
        self,
        text: str,
        windows: list[WindowInfo] | None = None,
    ) -> ASRCorrectionResult:
        """Correct command verb and (if app-targeted) the app/window target."""
        clean = " ".join(text.strip().split())
        if not clean:
            return ASRCorrectionResult(status="ok", corrected_text="")

        verb, rest, rebuilt = self._correct_verb(clean)
        if verb not in _APP_TARGET_VERBS or not rest:
            return ASRCorrectionResult(status="ok", corrected_text=rebuilt)

        # Preserve `open <site> in <browser>`, `... in <app>`, or compound commands
        if verb == "open" and any(
            p in rest.lower()
            for p in (" in ", " inside ", " on ", " within ", " and ", " then ")
        ):
            return ASRCorrectionResult(status="ok", corrected_text=rebuilt)

        rest_low = rest.lower()
        if rest_low in self._learned:
            learned_target = self._learned[rest_low]
            return ASRCorrectionResult(
                status="ok",
                corrected_text=f"{verb} {learned_target}",
                heard_target=rest,
                chosen_target=learned_target,
            )

        candidates = self._build_app_candidates(windows)
        if not candidates:
            return ASRCorrectionResult(status="ok", corrected_text=rebuilt)

        scored: list[tuple[str, float]] = []
        for cand in candidates:
            sc = _blended_score(rest, cand)
            if sc >= self._suggest_threshold:
                scored.append((cand, sc))

        if not scored:
            return ASRCorrectionResult(status="ok", corrected_text=rebuilt)

        scored.sort(key=lambda item: item[1], reverse=True)
        best_cand, best_score = scored[0]
        second_score = scored[1][1] if len(scored) > 1 else 0.0

        # Exact match or confident auto-accept
        if best_score == 100.0 or (
            best_score >= self._auto_threshold and (best_score - second_score) >= self._margin
        ):
            return ASRCorrectionResult(
                status="ok",
                corrected_text=f"{verb} {best_cand}",
                heard_target=rest,
                chosen_target=best_cand,
            )

        # Ambiguous / [60, 80) range -> offer clickable chips + spoken first/second
        top_candidates = scored[:3]
        return ASRCorrectionResult(
            status="ambiguous",
            corrected_text=rebuilt,
            heard_target=rest,
            candidates=top_candidates,
        )
