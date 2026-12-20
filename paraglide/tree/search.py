"""Global multi-root UI element search with synonym expansion and privacy filtering."""

from __future__ import annotations

import time
from dataclasses import dataclass

from rapidfuzz import fuzz, utils

from paraglide.actions.safety import match_sensitive_title_pattern
from paraglide.config import SafetyConfig, TreeConfig
from paraglide.platform.base import AccessibilityBackend, InteractableRole, UIElement, WindowInfo
from paraglide.tree.cache import TreeCache

_SHELL_SCOPE_CLASS_HINTS: dict[str, tuple[str, ...]] = {
    "taskbar": ("shell_traywnd", "shell_secondarytraywnd"),
    "tray": ("shell_traywnd", "notifyiconoverflowwindow", "toplevelwindowforoverflowxamlisland"),
    "quick settings": ("controlcenterwindow", "corewindow", "shellexperiencehost"),
    "start menu": ("startmenuexperiencehost", "windows.ui.core.corewindow"),
    "desktop": ("progman", "workerw"),
}


@dataclass(slots=True)
class SearchMatch:
    """Single element match returned by GlobalElementSearch."""

    element: UIElement
    score: float
    window_title: str
    process_name: str
    root_kind: str
    toggle_state: str | None = None
    patterns: list[str] | None = None

    def to_compact_dict(self) -> dict[str, object]:
        return {
            "id": self.element.id,
            "role": self.element.role.value,
            "name": self.element.short_name(40),
            "app": self.process_name or self.window_title,
            "root": self.root_kind,
            "state": self.toggle_state,
            "enabled": self.element.enabled,
        }


class GlobalElementSearch:
    """Searches context window -> shell roots -> transient popups -> lazy top-level windows."""

    def __init__(
        self,
        backend: AccessibilityBackend,
        tree_cache: TreeCache,
        tree_config: TreeConfig | None = None,
        safety_config: SafetyConfig | None = None,
    ) -> None:
        self._backend = backend
        self._cache = tree_cache
        self._tree_cfg = tree_config or TreeConfig()
        self._safety_cfg = safety_config or SafetyConfig()

    def _expand_query_terms(self, query: str) -> list[str]:
        q_low = " ".join(query.strip().lower().split())
        if not q_low:
            return []
        terms = [q_low]
        seen = {q_low}
        for canonical, syns in self._tree_cfg.synonyms.items():
            group = [canonical.lower(), *(s.lower() for s in syns)]
            if any(g in q_low or q_low in g for g in group):
                for g in group:
                    if g not in seen:
                        seen.add(g)
                        terms.append(g)
        return terms

    def _is_window_disallowed(self, win: WindowInfo | None) -> bool:
        if win is None:
            return False
        if self._backend.is_own_window(win):
            return True
        proc_low = win.process_name.strip().lower()
        title_low = win.title.strip().lower()
        if any(a.strip().lower() == proc_low and proc_low for a in self._safety_cfg.blocklist_apps):
            return True
        if any(bt.strip().lower() in title_low for bt in self._safety_cfg.blocklist_window_titles if bt.strip()):
            return True
        if match_sensitive_title_pattern(win.title, self._safety_cfg.all_sensitive_patterns()) is not None:
            return True
        return False

    def _score_element(
        self,
        el: UIElement,
        terms: list[str],
        role: InteractableRole | None,
    ) -> float:
        if not el.enabled or el.is_password:
            return 0.0
        if role is not None and el.role != role:
            return 0.0

        haystacks = [
            el.name,
            el.automation_id,
            el.help_text,
            el.localized_control_type,
        ]
        non_empty = [utils.default_process(h) for h in haystacks if h and h.strip()]
        if not non_empty:
            return 0.0

        best = 0.0
        for term in terms:
            t_norm = utils.default_process(term)
            if not t_norm:
                continue
            for field_text in non_empty:
                if t_norm == field_text:
                    return 100.0
                if t_norm in field_text:
                    sc = 94.0
                else:
                    sc = float(fuzz.token_set_ratio(t_norm, field_text))
                if sc > best:
                    best = sc
        return best

    def _rank_candidates(
        self,
        elements: list[UIElement],
        terms: list[str],
        role: InteractableRole | None,
        fallback_win: WindowInfo | None,
        root_kind: str,
        min_score: float,
        limit: int,
    ) -> list[SearchMatch]:
        scored: list[SearchMatch] = []
        for el in elements:
            sc = self._score_element(el, terms, role)
            if sc < min_score:
                continue
            win_title = el.window_title or (fallback_win.title if fallback_win else "")
            proc_name = el.process_name or (fallback_win.process_name if fallback_win else "")
            if not el.window_handle and fallback_win is not None:
                el.window_handle = fallback_win.handle
            el.window_title = win_title
            el.process_name = proc_name
            el.root_kind = el.root_kind or root_kind
            if el.id == 0:
                self._cache.register_external_element(el)
            scored.append(
                SearchMatch(
                    element=el,
                    score=sc,
                    window_title=win_title,
                    process_name=proc_name,
                    root_kind=root_kind,
                    toggle_state=el.toggle_state,
                    patterns=list(el.patterns),
                )
            )
        scored.sort(key=lambda m: (m.score, 1 if m.element.visible else 0), reverse=True)
        return scored[:limit]

    @staticmethod
    def _matches_shell_scope(win: WindowInfo, scope_low: str) -> bool:
        hints = _SHELL_SCOPE_CLASS_HINTS.get(scope_low, ())
        if not hints:
            return True
        cls_low = win.class_name.lower()
        proc_low = win.process_name.lower()
        title_low = win.title.lower()
        return any(h in cls_low or h in proc_low or h in title_low for h in hints)

    def find_element(
        self,
        query: str,
        scope: str = "auto",
        role: InteractableRole | None = None,
        limit: int = 5,
        min_score: float = 80.0,
    ) -> tuple[list[SearchMatch], float]:
        """Find elements across context -> shell roots -> popups -> other windows.

        Returns (matches, elapsed_ms).
        """
        t0 = time.perf_counter()
        terms = self._expand_query_terms(query)
        if not terms:
            return [], (time.perf_counter() - t0) * 1000.0

        scope_low = (scope or "auto").strip().lower()
        results: list[SearchMatch] = []

        # 1. Context / foreground window (preferred)
        if scope_low in ("auto", "context", "all"):
            snap = self._cache.get_snapshot()
            if not snap.is_blocked and not self._is_window_disallowed(snap.window):
                matches = self._rank_candidates(
                    snap.elements, terms, role, snap.window, "context", min_score, limit
                )
                if matches:
                    return matches, (time.perf_counter() - t0) * 1000.0
            if scope_low == "context":
                return [], (time.perf_counter() - t0) * 1000.0

        # 2. Transient popup / menu roots
        if scope_low in ("auto", "popup", "all"):
            popup_els = self._cache.get_popup_elements()
            if popup_els:
                matches = self._rank_candidates(
                    popup_els, terms, role, None, "popup", min_score, limit
                )
                if matches:
                    return matches, (time.perf_counter() - t0) * 1000.0
            if scope_low == "popup":
                return [], (time.perf_counter() - t0) * 1000.0

        # 3. Shell roots (taskbar, tray, overflow, Quick Settings, Start menu, desktop)
        if scope_low in ("auto", "shell", "all", "taskbar", "tray", "quick settings", "start menu", "desktop"):
            shell_wins = self._backend.get_shell_windows()
            for sw in shell_wins:
                if self._is_window_disallowed(sw):
                    continue
                if scope_low not in ("auto", "shell", "all") and not self._matches_shell_scope(sw, scope_low):
                    continue
                els = self._backend.scan_window_elements(sw.handle, root_kind="shell")
                found = self._rank_candidates(els, terms, role, sw, "shell", min_score, limit)
                results.extend(found)
            if results:
                results.sort(key=lambda m: m.score, reverse=True)
                return results[:limit], (time.perf_counter() - t0) * 1000.0
            if scope_low != "auto":
                return [], (time.perf_counter() - t0) * 1000.0

        # 4. Other top-level windows (scanned lazily on demand)
        if scope_low in ("auto", "all windows", "all"):
            snap = self._cache.get_snapshot()
            ctx_hwnd = snap.window.handle if snap.window else 0
            for win in self._backend.list_windows():
                if win.handle == ctx_hwnd or self._is_window_disallowed(win):
                    continue
                els = self._backend.scan_window_elements(win.handle, root_kind="window")
                # Never return elements from a window containing a password field
                if any(e.is_password for e in els):
                    continue
                found = self._rank_candidates(els, terms, role, win, "window", min_score, limit)
                results.extend(found)
            results.sort(key=lambda m: m.score, reverse=True)
            return results[:limit], (time.perf_counter() - t0) * 1000.0

        return [], (time.perf_counter() - t0) * 1000.0
