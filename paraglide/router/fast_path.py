"""Fast-path local command parser and fuzzy element matcher (<100 ms, zero network)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal

from rapidfuzz import fuzz, process, utils

from paraglide.config import RouterConfig
from paraglide.platform.base import InteractableRole, UIElement, WindowInfo

ActionType = Literal[
    "invoke",
    "set_value",
    "focus",
    "scroll",
    "hotkey",
    "type_text",
    "launch_app",
    "switch_window",
    "close_window",
    "go_back",
    "open_url",
    "clear",
    "right_click",
]

# Precompiled command patterns
_RE_COMPOUND_SPLIT = re.compile(r"\s+(?:and\s+then|then|and)\s+", re.IGNORECASE)
_RE_IN_APP = re.compile(
    r"^(.+?)\s+(?:in|inside|on|within)\s+(.+?)(?:\s+(?:browser|app|window|program))?$",
    re.IGNORECASE,
)
_RE_RIGHT_CLICK = re.compile(r"^(?:right[\s\-]click|context\s+menu)\s+(.+)$", re.IGNORECASE)
_RE_CLICK = re.compile(r"^(?:click|tap|press button|hit)\s+(.+)$", re.IGNORECASE)
_RE_OPEN = re.compile(r"^(?:open|launch|start)\s+(.+)$", re.IGNORECASE)
_RE_TYPE = re.compile(r"^(?:type|enter|write)\s+(.+)$", re.IGNORECASE)
_RE_PRESS_KEY = re.compile(r"^press\s+(.+)$", re.IGNORECASE)
_RE_SCROLL = re.compile(r"^scroll\s+(up|down|left|right)(?:\s+(?:by\s+)?(\d+))?$", re.IGNORECASE)
_RE_SWITCH = re.compile(r"^switch\s+to\s+(.+)$", re.IGNORECASE)
_RE_CLOSE_TAB = re.compile(r"^close\s+(?:this\s+|current\s+|the\s+)?tab$", re.IGNORECASE)
_RE_CLOSE = re.compile(r"^close\s+(?:this|window|this\s+window)$", re.IGNORECASE)
_RE_CLOSE_APP = re.compile(r"^(?:close|quit|exit)\s+(.+)$", re.IGNORECASE)
_RE_CLEAR = re.compile(r"^clear(?:\s+(?:all|text|this))?$", re.IGNORECASE)
_RE_BACK = re.compile(r"^(?:go\s+back|back)$", re.IGNORECASE)
_RE_NEWLINE = re.compile(r"^(?:next\s+line|new\s+line|newline|line\s+break)$", re.IGNORECASE)
_RE_NEW_TAB = re.compile(r"^(?:(?:open|create|make|add)\s+(?:a\s+|an\s+|the\s+)?)?new\s+tab$", re.IGNORECASE)
_RE_SELECT = re.compile(r"^(?:select|choose|pick)\s+(.+)$", re.IGNORECASE)

# Exclude URLs, chrome-extension://, UUIDs, and long hex/internal IDs from element matching
_RE_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_RE_LONG_HEX = re.compile(r"^[0-9a-f]{16,}$", re.IGNORECASE)
_RE_DOMAIN = re.compile(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?$", re.IGNORECASE)

_MODIFIER_ALIASES = {
    "control": "ctrl",
    "ctrl": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "win": "win",
    "windows": "win",
    "super": "win",
    "cmd": "win",
    "command": "win",
    "escape": "esc",
    "return": "enter",
    "spacebar": "space",
    "del": "delete",
}


@dataclass(slots=True)
class FastPathAction:
    """Resolved local action ready for execution."""

    action_type: ActionType
    target_element: UIElement | None = None
    target_window: WindowInfo | None = None
    value: str | None = None
    confidence: float = 100.0
    pending_command: str | None = None
    target_process: str | None = None


@dataclass(slots=True)
class FastPathResult:
    """Outcome of fast-path command routing."""

    status: Literal["matched", "ambiguous", "slow_path", "error"]
    action: FastPathAction | None = None
    candidates: list[tuple[UIElement, float]] = field(default_factory=list)
    reason: str = ""
    latency_ms: float = 0.0


def _normalize_hotkey(raw_keys: str) -> str:
    """Normalize spoken key sequence like 'ctrl s' or 'control shift t' -> 'ctrl+s'."""
    tokens = re.split(r"[\s+\-]+", raw_keys.strip().lower())
    normalized = [_MODIFIER_ALIASES.get(t, t) for t in tokens if t]
    return "+".join(normalized)


def _is_internal_or_url_name(name: str) -> bool:
    """Return True if an element name looks like a URL, extension URI, GUID, or hex ID."""
    s = name.strip()
    if not s:
        return True
    s_low = s.lower()
    if "://" in s_low or s_low.startswith(("chrome-extension:", "ms-appx:", "about:")):
        return True
    if _RE_UUID.search(s):
        return True
    if " " not in s and _RE_LONG_HEX.match(s):
        return True
    return False


class FastPathMatcher:
    """Rule-based parser + RapidFuzz matcher against cached UI elements."""

    def __init__(self, config: RouterConfig | None = None) -> None:
        self._cfg = config or RouterConfig()

    def resolve_app_alias(self, app_query: str) -> str | None:
        """Resolve a user-friendly app name to a process executable via config aliases."""
        q = " ".join(app_query.strip().lower().split())
        for alias, exe in self._cfg.app_aliases.items():
            if alias.strip().lower() == q:
                return exe
        return None

    def resolve_site_url(self, site_query: str) -> str | None:
        """Resolve a well-known site alias, domain, or URL to a full URL."""
        s = site_query.strip()
        if not s:
            return None
        s_low = s.lower()
        for alias, url in self._cfg.site_aliases.items():
            if alias.strip().lower() == s_low:
                return url
        if s_low.startswith(("http://", "https://")):
            return s
        if " " not in s and _RE_DOMAIN.match(s):
            return f"https://{s}"
        return None

    def match(
        self,
        command: str,
        elements: list[UIElement],
        windows: list[WindowInfo] | None = None,
    ) -> FastPathResult:
        """Attempt to resolve `command` locally in <100 ms."""
        t0 = time.perf_counter()
        text = " ".join(command.strip().split())
        if not text:
            return self._finish("slow_path", t0, reason="Empty command")

        # Strip `<command> in/inside/on/within <app> [browser|app|window|program]` first
        target_window: WindowInfo | None = None
        app_query: str | None = None
        if m_in := _RE_IN_APP.match(text):
            base_cmd = m_in.group(1).strip()
            app_query = m_in.group(2).strip()
            if self._looks_like_fast_command(base_cmd):
                # Special case: `open <site> in <browser>`
                if m_open := _RE_OPEN.match(base_cmd):
                    site_url = self.resolve_site_url(m_open.group(1).strip())
                    if site_url is not None:
                        return self._handle_open_site_in_browser(
                            site_url, app_query, windows, t0
                        )

                if not windows:
                    return self._finish(
                        "error",
                        t0,
                        reason=f'No open window matched "{app_query}"',
                    )
                win_match = self._match_window(app_query, windows)
                if win_match is None:
                    return self._finish(
                        "error",
                        t0,
                        reason=f'No open window matched "{app_query}"',
                    )
                target_window, _ = win_match
                text = base_cmd

        res = self._match_base_command(text, elements, windows, t0)
        if target_window is not None:
            if res.status == "matched" and res.action is not None:
                res.action.target_window = target_window
            elif res.status == "slow_path" and (
                _RE_CLICK.match(text) or _RE_SELECT.match(text) or _RE_OPEN.match(text)
            ):
                # Element may exist in target_window after focusing it
                res = self._finish(
                    "matched",
                    t0,
                    action=FastPathAction(
                        action_type="focus",
                        target_window=target_window,
                        pending_command=text,
                    ),
                    reason=f'Focus "{target_window.title}" then run "{text}"',
                )
        return res

    def _handle_open_site_in_browser(
        self,
        url: str,
        browser_query: str,
        windows: list[WindowInfo] | None,
        t0: float,
    ) -> FastPathResult:
        win_match = self._match_window(browser_query, windows or [])
        if win_match is not None:
            win, score = win_match
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(
                    action_type="open_url",
                    target_window=win,
                    value=url,
                    confidence=score,
                ),
                reason=f'Open "{url}" in "{win.title}"',
            )

        # If browser isn't open yet, allow launching if it's a known app alias
        alias_exe = self.resolve_app_alias(browser_query)
        if alias_exe is not None:
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(
                    action_type="open_url",
                    target_window=None,
                    value=url,
                    target_process=alias_exe,
                ),
                reason=f'Launch "{alias_exe}" with "{url}"',
            )

        return self._finish(
            "error",
            t0,
            reason=f'Could not resolve browser "{browser_query}"',
        )

    def split_compound(self, command: str) -> list[str]:
        """Split a command on 'and then', 'then', or 'and' only if every segment is a valid command."""
        text = " ".join(command.strip().split())
        if not text:
            return []
        parts = [p.strip() for p in _RE_COMPOUND_SPLIT.split(text) if p.strip()]
        if len(parts) > 1 and all(self._is_valid_command_syntax(p) for p in parts):
            return parts
        return [text]

    @classmethod
    def _is_valid_command_syntax(cls, seg: str) -> bool:
        s = seg.strip()
        if m_in := _RE_IN_APP.match(s):
            s = m_in.group(1).strip()
        return cls._looks_like_fast_command(s) or bool(_RE_SWITCH.match(s))

    @staticmethod
    def _looks_like_fast_command(cmd: str) -> bool:
        if cmd.lower().startswith("clear "):
            return True
        return any(
            pat.match(cmd)
            for pat in (
                _RE_TYPE,
                _RE_RIGHT_CLICK,
                _RE_CLICK,
                _RE_PRESS_KEY,
                _RE_SCROLL,
                _RE_CLOSE_TAB,
                _RE_CLOSE,
                _RE_CLOSE_APP,
                _RE_CLEAR,
                _RE_BACK,
                _RE_NEWLINE,
                _RE_NEW_TAB,
                _RE_SELECT,
                _RE_OPEN,
            )
        )

    def _match_base_command(
        self,
        text: str,
        elements: list[UIElement],
        windows: list[WindowInfo] | None,
        t0: float,
    ) -> FastPathResult:
        # 1. Close tab / Close this / close|quit|exit <app> / Clear / Go back
        if _RE_CLOSE_TAB.match(text):
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="hotkey", value="ctrl+w"),
                reason="Matched close_tab rule",
            )

        if _RE_CLOSE.match(text):
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="close_window"),
                reason="Matched close_window rule",
            )

        if m := _RE_CLOSE_APP.match(text):
            app_query = m.group(1).strip()
            if not windows:
                return self._finish(
                    "error",
                    t0,
                    reason=f'No open window matched "{app_query}"',
                )
            win_match = self._match_window(app_query, windows)
            if win_match is None:
                return self._finish(
                    "error",
                    t0,
                    reason=f'No open window matched "{app_query}"',
                )
            win, score = win_match
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(
                    action_type="close_window",
                    target_window=win,
                    value=win.title,
                    confidence=score,
                ),
                reason=f'Matched close_window for "{win.title}"',
            )

        if m := _RE_CLEAR.match(text):
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="clear"),
                reason="Matched clear rule",
            )

        if text.lower().startswith("clear "):
            app_query = text[6:].strip()
            if app_query.lower() in ("all", "text", "this"):
                return self._finish(
                    "matched",
                    t0,
                    action=FastPathAction(action_type="clear"),
                    reason="Matched clear rule",
                )
            if not windows:
                return self._finish(
                    "error",
                    t0,
                    reason=f'No open window matched "{app_query}"',
                )
            win_match = self._match_window(app_query, windows)
            if win_match is None:
                return self._finish(
                    "error",
                    t0,
                    reason=f'No open window matched "{app_query}"',
                )
            win, score = win_match
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(
                    action_type="clear",
                    target_window=win,
                    confidence=score,
                ),
                reason=f'Matched clear in "{win.title}"',
            )

        if _RE_BACK.match(text):
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="go_back"),
                reason="Matched go_back rule",
            )

        if _RE_NEWLINE.match(text):
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="hotkey", value="enter"),
                reason="Matched newline rule",
            )

        if _RE_NEW_TAB.match(text):
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="hotkey", value="ctrl+t"),
                reason="Matched new_tab rule",
            )

        # 2. Scroll up/down/left/right
        if m := _RE_SCROLL.match(text):
            direction = m.group(1).lower()
            amount = m.group(2) or "3"
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="scroll", value=f"{direction}:{amount}"),
                reason="Matched scroll rule",
            )

        # 3. Type X
        if m := _RE_TYPE.match(text):
            payload = m.group(1)
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(action_type="type_text", value=payload),
                reason="Matched type_text rule",
            )

        # 4a. Right-click X / context menu X
        if m := _RE_RIGHT_CLICK.match(text):
            target = m.group(1).strip()
            return self._match_element(target, elements, "right_click", t0)

        # 4b. Click X (check before generic `press` so `press button X` is a click)
        if m := _RE_CLICK.match(text):
            target = m.group(1).strip()
            return self._match_element(target, elements, "invoke", t0)

        # 5. Press <keys>
        if m := _RE_PRESS_KEY.match(text):
            hotkey = _normalize_hotkey(m.group(1))
            if hotkey:
                return self._finish(
                    "matched",
                    t0,
                    action=FastPathAction(action_type="hotkey", value=hotkey),
                    reason="Matched hotkey rule",
                )

        # 6. Select X
        if m := _RE_SELECT.match(text):
            target = m.group(1).strip()
            preferred_roles = {
                InteractableRole.LIST_ITEM,
                InteractableRole.TAB,
                InteractableRole.COMBO_BOX,
                InteractableRole.CHECKBOX,
                InteractableRole.MENU_ITEM,
            }
            return self._match_element(
                target, elements, "invoke", t0, preferred_roles=preferred_roles
            )

        # 7. Switch to X (check open windows first, then tabs)
        if m := _RE_SWITCH.match(text):
            target = m.group(1).strip()
            if windows:
                win_match = self._match_window(target, windows)
                if win_match is not None:
                    win, score = win_match
                    return self._finish(
                        "matched",
                        t0,
                        action=FastPathAction(
                            action_type="switch_window",
                            target_window=win,
                            value=win.title,
                            confidence=score,
                        ),
                        reason="Matched open window",
                    )
            return self._match_element(
                target, elements, "invoke", t0, preferred_roles={InteractableRole.TAB}
            )

        # 8. Open X (check app alias first, then foreground elements, else launch_app)
        if m := _RE_OPEN.match(text):
            target = m.group(1).strip()
            alias_exe = self.resolve_app_alias(target)
            if alias_exe is not None:
                return self._finish(
                    "matched",
                    t0,
                    action=FastPathAction(
                        action_type="launch_app",
                        value=target,
                        target_process=alias_exe,
                    ),
                    reason=f'Matched app alias "{target}" -> {alias_exe}',
                )
            if _RE_COMPOUND_SPLIT.search(target):
                return self._finish(
                    "slow_path",
                    t0,
                    reason="Multi-step command requires slow path",
                )
            el_res = self._match_element(target, elements, "invoke", t0)
            if el_res.status in ("matched", "ambiguous"):
                return el_res
            return self._finish(
                "matched",
                t0,
                action=FastPathAction(
                    action_type="launch_app",
                    value=target,
                    target_process=None,
                ),
                reason="No matching element; routing open X to launch_app",
            )

        return self._finish("slow_path", t0, reason="No fast-path rule matched")

    def _match_window(
        self, query: str, windows: list[WindowInfo]
    ) -> tuple[WindowInfo, float] | None:
        if not windows:
            return None

        # 1. Exact process match via app_aliases
        alias_exe = self.resolve_app_alias(query)
        if alias_exe:
            alias_low = alias_exe.lower()
            for w in windows:
                if w.process_name.lower() == alias_low:
                    return w, 100.0

        # 2. Fuzzy match against window title and process stem
        choices: list[str] = []
        choice_to_win_idx: list[int] = []
        for idx, w in enumerate(windows):
            choices.append(w.title)
            choice_to_win_idx.append(idx)
            stem = w.process_name.rsplit(".", 1)[0]
            if stem:
                choices.append(stem)
                choice_to_win_idx.append(idx)

        res = process.extractOne(
            query,
            choices,
            scorer=fuzz.token_set_ratio,
            processor=utils.default_process,
            score_cutoff=self._cfg.fuzzy_threshold,
        )
        if res is None:
            return None
        _, score, choice_idx = res
        return windows[choice_to_win_idx[choice_idx]], float(score)

    def _match_element(
        self,
        query: str,
        elements: list[UIElement],
        action_type: ActionType,
        t0: float,
        preferred_roles: set[InteractableRole] | None = None,
    ) -> FastPathResult:
        named_elements = [
            el
            for el in elements
            if el.enabled and not _is_internal_or_url_name(el.name)
        ]
        if not named_elements:
            return self._finish("slow_path", t0, reason="No enabled named elements in cache")

        choices = [el.name for el in named_elements]
        matches = process.extract(
            query,
            choices,
            scorer=fuzz.WRatio,
            processor=utils.default_process,
            score_cutoff=self._cfg.fuzzy_threshold,
            limit=self._cfg.max_ambiguity_candidates * 2,
        )
        if not matches:
            return self._finish(
                "slow_path",
                t0,
                reason=f'No element matched "{query}" above {self._cfg.fuzzy_threshold}',
            )

        scored: list[tuple[UIElement, float]] = []
        q_norm = utils.default_process(query)
        for _, base_score, idx in matches:
            el = named_elements[idx]
            el_norm = utils.default_process(el.name)
            # Guard against WRatio partial-match inflation on long unrelated labels
            if len(el_norm) > max(len(q_norm) * 2.5, 25) and q_norm not in el_norm:
                if fuzz.token_sort_ratio(q_norm, el_norm) < self._cfg.fuzzy_threshold:
                    continue
            score = float(base_score)
            if el_norm == q_norm:
                score = 100.0
            elif preferred_roles and el.role in preferred_roles:
                score = min(100.0, score + 1.0)
            scored.append((el, score))

        if not scored:
            return self._finish(
                "slow_path",
                t0,
                reason=f'No element matched "{query}" above {self._cfg.fuzzy_threshold}',
            )

        scored.sort(key=lambda item: (item[1], 1 if item[0].visible else 0), reverse=True)
        best_el, best_score = scored[0]

        close = [
            (el, sc)
            for el, sc in scored
            if (best_score - sc) <= self._cfg.ambiguity_margin
        ][: self._cfg.max_ambiguity_candidates]

        if len(close) > 1:
            return self._finish(
                "ambiguous",
                t0,
                candidates=close,
                reason=f'Multiple elements matched "{query}"',
            )

        return self._finish(
            "matched",
            t0,
            action=FastPathAction(
                action_type=action_type,
                target_element=best_el,
                confidence=best_score,
            ),
            reason=f'Matched [{best_el.id}] {best_el.role.value} "{best_el.short_name()}"',
        )

    @staticmethod
    def _finish(
        status: Literal["matched", "ambiguous", "slow_path", "error"],
        t0: float,
        action: FastPathAction | None = None,
        candidates: list[tuple[UIElement, float]] | None = None,
        reason: str = "",
    ) -> FastPathResult:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FastPathResult(
            status=status,
            action=action,
            candidates=candidates or [],
            reason=reason,
            latency_ms=elapsed_ms,
        )
