"""Thread-safe, event-driven accessibility tree cache for the foreground window."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from paraglide.config import SafetyConfig, TreeConfig
from paraglide.platform.base import (
    AccessibilityBackend,
    TreeEvent,
    TreeEventType,
    UIElement,
    VisionFallbackProvider,
    WindowInfo,
)
from paraglide.tree.differ import compute_tree_diff, snapshot_from_elements
from paraglide.tree.pruner import prune_elements, serialize_elements


@dataclass(slots=True)
class TreeSnapshotResult:
    """Point-in-time view of the cached foreground window and its elements."""

    window: WindowInfo | None
    elements: list[UIElement]
    focused_element: UIElement | None
    poor_accessibility: bool
    is_blocked: bool
    has_password_field: bool
    last_updated_at: float
    blocked_reason: str | None = None


class TreeCache:
    """Caches the foreground window's interactable elements and updates incrementally."""

    def __init__(
        self,
        backend: AccessibilityBackend,
        tree_config: TreeConfig | None = None,
        safety_config: SafetyConfig | None = None,
        vision_fallback: VisionFallbackProvider | None = None,
    ) -> None:
        self._backend = backend
        self._tree_cfg = tree_config or TreeConfig()
        self._safety_cfg = safety_config or SafetyConfig()
        self._vision_fallback = vision_fallback

        self._lock = threading.RLock()
        self._elements_by_id: dict[int, UIElement] = {}
        self._rid_to_id: dict[tuple[int, ...], int] = {}
        self._next_id = 1
        self._current_window: WindowInfo | None = None
        self._last_updated_at = 0.0

        # Background debounce worker for structure/window changes
        self._refresh_requested = threading.Event()
        self._popup_opened_event = threading.Event()
        self._popup_elements_by_hwnd: dict[int, list[UIElement]] = {}
        self._external_elements_by_id: dict[int, UIElement] = {}
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    def start(self) -> None:
        """Perform initial foreground scan and start background event listener."""
        self.refresh_full()
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._debounce_worker,
            name="paraglide-tree-worker",
            daemon=True,
        )
        self._worker_thread.start()
        self._backend.subscribe_events(self._on_backend_event)

    def stop(self) -> None:
        """Stop event subscriptions and background worker."""
        self._stop_event.set()
        self._refresh_requested.set()
        self._popup_opened_event.set()
        self._backend.unsubscribe_events()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._worker_thread = None

    def refresh_full(self) -> None:
        """Rescan the current foreground window and update the cache."""
        win = self._backend.get_foreground_window()
        if win is None or self._backend.is_own_window(win):
            with self._lock:
                self._current_window = None
                self._elements_by_id.clear()
                self._rid_to_id.clear()
                self._last_updated_at = time.monotonic()
            return

        scanned = self._backend.scan_foreground_elements(win.handle)

        # Optional vision fallback plug-in point (OFF by default)
        if (
            len(scanned) < self._tree_cfg.poor_accessibility_threshold
            and self._tree_cfg.vision_fallback_enabled
            and self._vision_fallback is not None
        ):
            scanned = self._vision_fallback.analyze_poor_accessibility_window(win)

        focused_rid = self._backend.get_focused_runtime_id()

        with self._lock:
            window_changed = (
                self._current_window is None or self._current_window.handle != win.handle
            )
            if window_changed:
                self._rid_to_id.clear()
                self._next_id = 1

            new_by_id: dict[int, UIElement] = {}
            new_rid_to_id: dict[tuple[int, ...], int] = {}

            for el in scanned:
                if el.runtime_id and el.runtime_id in self._rid_to_id:
                    assigned_id = self._rid_to_id[el.runtime_id]
                else:
                    assigned_id = self._next_id
                    self._next_id += 1
                el.id = assigned_id
                if not el.window_handle:
                    el.window_handle = win.handle
                    el.window_title = win.title
                    el.process_name = win.process_name
                if focused_rid is not None and el.runtime_id == focused_rid:
                    el.focused = True
                new_by_id[assigned_id] = el
                if el.runtime_id:
                    new_rid_to_id[el.runtime_id] = assigned_id

            self._current_window = win
            self._elements_by_id = new_by_id
            self._rid_to_id = new_rid_to_id
            self._last_updated_at = time.monotonic()

    def _on_backend_event(self, event: TreeEvent) -> None:
        """Handle OS accessibility events without blocking the COM event pump."""
        if event.event_type == TreeEventType.MENU_OPENED:
            if event.window_handle:
                els = self._backend.scan_window_elements(event.window_handle, root_kind="popup")
                with self._lock:
                    for el in els:
                        el.root_kind = "popup"
                        if el.id == 0:
                            el.id = self._next_id
                            self._next_id += 1
                        self._external_elements_by_id[el.id] = el
                    self._popup_elements_by_hwnd[event.window_handle] = els
            self._popup_opened_event.set()
            return

        if event.event_type == TreeEventType.POPUP_CLOSED:
            if event.window_handle:
                with self._lock:
                    removed = self._popup_elements_by_hwnd.pop(event.window_handle, [])
                    for el in removed:
                        self._external_elements_by_id.pop(el.id, None)
            return

        if event.event_type == TreeEventType.WINDOW_OPENED:
            self._popup_opened_event.set()
            self._refresh_requested.set()
            return

        if event.event_type == TreeEventType.FOCUS_CHANGED:
            self._handle_focus_event(event)
            return

        if event.event_type == TreeEventType.PROPERTY_CHANGED:
            if event.element_runtime_id:
                self._refresh_single_element(event.element_runtime_id)
            return

        if event.event_type == TreeEventType.STRUCTURE_CHANGED:
            self._refresh_requested.set()

    def wait_for_popup(self, timeout_seconds: float = 1.5) -> bool:
        """Wait for a transient menu/flyout/popup event after Invoke or ExpandCollapse."""
        self._popup_opened_event.clear()
        return self._popup_opened_event.wait(timeout=timeout_seconds)

    def register_external_element(self, el: UIElement) -> int:
        """Assign a stable ID to a shell/popup/other-window element for safe lookup."""
        with self._lock:
            if el.runtime_id and el.runtime_id in self._rid_to_id:
                existing_id = self._rid_to_id[el.runtime_id]
                el.id = existing_id
                self._external_elements_by_id[existing_id] = el
                return existing_id
            assigned_id = self._next_id
            self._next_id += 1
            el.id = assigned_id
            if el.runtime_id:
                self._rid_to_id[el.runtime_id] = assigned_id
            self._external_elements_by_id[assigned_id] = el
            return assigned_id

    def get_popup_elements(self) -> list[UIElement]:
        with self._lock:
            out: list[UIElement] = []
            for els in self._popup_elements_by_hwnd.values():
                out.extend(els)
            return out

    def clear_popup_roots(self) -> None:
        with self._lock:
            for els in self._popup_elements_by_hwnd.values():
                for el in els:
                    self._external_elements_by_id.pop(el.id, None)
            self._popup_elements_by_hwnd.clear()

    def _handle_focus_event(self, event: TreeEvent) -> None:
        with self._lock:
            cur_hwnd = self._current_window.handle if self._current_window else None
            if event.window_handle and cur_hwnd and event.window_handle != cur_hwnd:
                self._refresh_requested.set()
                return

            if not event.element_runtime_id:
                return

            for el in self._elements_by_id.values():
                el.focused = el.runtime_id == event.element_runtime_id

            if event.element_runtime_id not in self._rid_to_id:
                self._refresh_single_element(event.element_runtime_id)

    def _refresh_single_element(self, runtime_id: tuple[int, ...]) -> None:
        with self._lock:
            hwnd = self._current_window.handle if self._current_window else None
        if hwnd is None:
            return
        updated = self._backend.read_element_by_runtime_id(runtime_id, window_handle=hwnd)
        if updated is None:
            return
        with self._lock:
            if runtime_id in self._rid_to_id:
                el_id = self._rid_to_id[runtime_id]
            else:
                el_id = self._next_id
                self._next_id += 1
                self._rid_to_id[runtime_id] = el_id
            updated.id = el_id
            self._elements_by_id[el_id] = updated
            self._last_updated_at = time.monotonic()

    def _debounce_worker(self) -> None:
        debounce_s = self._tree_cfg.event_debounce_ms / 1000.0
        while not self._stop_event.is_set():
            self._refresh_requested.wait()
            if self._stop_event.is_set():
                break
            time.sleep(debounce_s)
            self._refresh_requested.clear()
            try:
                self.refresh_full()
            except Exception:
                pass

    def _is_window_blocked(
        self, win: WindowInfo | None, elements: list[UIElement]
    ) -> tuple[bool, bool, str | None]:
        has_password = any(el.is_password for el in elements)
        if win is None:
            if has_password:
                return True, True, "password field detected"
            return False, False, None

        proc_lower = win.process_name.lower()
        title_lower = win.title.lower()

        for app in self._safety_cfg.blocklist_apps:
            if app.lower() == proc_lower and proc_lower:
                return True, has_password, f'Window "{win.title}" blocked: app "{win.process_name}"'
        for bt in self._safety_cfg.blocklist_window_titles:
            if bt.lower() in title_lower:
                return True, has_password, f'Window "{win.title}" blocked: blocklisted title "{bt}"'
        from paraglide.actions.safety import match_sensitive_title_pattern

        matched_pat = match_sensitive_title_pattern(
            win.title, self._safety_cfg.all_sensitive_patterns()
        )
        if matched_pat is not None:
            return (
                True,
                has_password,
                f'Window "{win.title}" blocked: matched sensitive title pattern "{matched_pat}"',
            )
        if has_password:
            return True, True, "password field detected"
        return False, False, None

    def get_snapshot(self) -> TreeSnapshotResult:
        """Return a thread-safe snapshot of the current cached tree."""
        with self._lock:
            win = self._current_window
            elements = list(self._elements_by_id.values())
            focused = next((e for e in elements if e.focused), None)
            updated_at = self._last_updated_at

        poor_a11y = len(elements) < self._tree_cfg.poor_accessibility_threshold
        is_blocked, has_pw, reason = self._is_window_blocked(win, elements)
        return TreeSnapshotResult(
            window=win,
            elements=elements,
            focused_element=focused,
            poor_accessibility=poor_a11y,
            is_blocked=is_blocked,
            has_password_field=has_pw,
            last_updated_at=updated_at,
            blocked_reason=reason,
        )

    def get_element_by_id(self, element_id: int) -> UIElement | None:
        with self._lock:
            return self._elements_by_id.get(element_id) or self._external_elements_by_id.get(
                element_id
            )

    def list_windows(self) -> list[WindowInfo]:
        return self._backend.list_windows()

    def build_llm_context(
        self, previous_snapshot: dict[int, str] | None = None
    ) -> tuple[str, dict[int, str], TreeSnapshotResult]:
        """Build pruned compact context (first step) or incremental diff (subsequent steps).

        Returns (context_text, snapshot_map, snapshot_result).
        """
        snap = self.get_snapshot()
        if snap.is_blocked:
            # Never leak sensitive window titles or elements to LLM context
            reason = snap.blocked_reason or "sensitive or blocklisted window"
            return f"(blocked: {reason})", {}, snap

        pruned = prune_elements(
            snap.elements,
            cap=self._tree_cfg.context_element_cap,
            focused_element=snap.focused_element,
        )
        max_len = self._tree_cfg.max_name_length

        if previous_snapshot is None:
            text = serialize_elements(pruned, max_name_len=max_len)
            new_snap = snapshot_from_elements(pruned, max_name_len=max_len)
            return text, new_snap, snap

        diff_text, new_snap = compute_tree_diff(
            previous_snapshot, pruned, max_name_len=max_len
        )
        return diff_text, new_snap, snap
