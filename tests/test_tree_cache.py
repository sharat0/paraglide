"""Unit tests for tree pruning, compact serialization, diffing, and TreeCache."""

from __future__ import annotations

from paraglide.config import SafetyConfig, TreeConfig
from paraglide.platform.base import (
    AccessibilityBackend,
    EventCallback,
    InteractableRole,
    Rect,
    TreeEvent,
    TreeEventType,
    UIElement,
    WindowInfo,
)
from paraglide.tree.cache import TreeCache
from paraglide.tree.differ import compute_tree_diff, snapshot_from_elements
from paraglide.tree.pruner import prune_elements, serialize_elements


def _make_el(
    el_id: int,
    name: str,
    role: InteractableRole = InteractableRole.BUTTON,
    rect: Rect | None = None,
    enabled: bool = True,
    focused: bool = False,
    visible: bool = True,
    is_password: bool = False,
) -> UIElement:
    return UIElement(
        id=el_id,
        runtime_id=(1, el_id),
        role=role,
        name=name,
        automation_id=f"auto_{el_id}",
        rect=rect or Rect(10 * el_id, 10, 10 * el_id + 50, 40),
        enabled=enabled,
        patterns=["Invoke"],
        focused=focused,
        visible=visible,
        is_password=is_password,
    )


class _MockBackend(AccessibilityBackend):
    def __init__(self, window: WindowInfo, elements: list[UIElement]) -> None:
        self.window = window
        self.elements = elements
        self.scan_count = 0
        self.single_read_count = 0
        self.callback: EventCallback | None = None

    def get_foreground_window(self) -> WindowInfo | None:
        return self.window

    def scan_foreground_elements(self, window_handle: int | None = None) -> list[UIElement]:
        self.scan_count += 1
        return [
            UIElement(
                id=0,
                runtime_id=e.runtime_id,
                role=e.role,
                name=e.name,
                automation_id=e.automation_id,
                rect=e.rect,
                enabled=e.enabled,
                patterns=list(e.patterns),
                focused=e.focused,
                visible=e.visible,
                is_password=e.is_password,
            )
            for e in self.elements
        ]

    def read_element_by_runtime_id(
        self, runtime_id: tuple[int, ...], window_handle: int | None = None
    ) -> UIElement | None:
        self.single_read_count += 1
        for e in self.elements:
            if e.runtime_id == runtime_id:
                return e
        return None

    def get_focused_runtime_id(self) -> tuple[int, ...] | None:
        for e in self.elements:
            if e.focused:
                return e.runtime_id
        return None

    def subscribe_events(self, callback: EventCallback) -> None:
        self.callback = callback

    def unsubscribe_events(self) -> None:
        self.callback = None

    def list_windows(self) -> list[WindowInfo]:
        return [self.window]

    def perform_uia_action(
        self,
        runtime_id: tuple[int, ...],
        action_type: str,
        value: str | None = None,
        window_handle: int | None = None,
    ) -> tuple[bool, str, str | None]:
        return True, "uia:Invoke", None

    def simulate_click(self, x: int, y: int) -> None:
        pass

    def simulate_type_text(self, text: str) -> None:
        pass

    def simulate_hotkey(self, keys: str) -> None:
        pass

    def simulate_scroll(self, direction: str, amount: int = 3) -> None:
        pass

    def focus_window(self, window_handle: int) -> bool:
        return True

    def launch_app(
        self,
        app_name: str,
        target_process: str | None = None,
        args: list[str] | None = None,
        sensitive_patterns: list[str] | None = None,
        allow_start_search_fallback: bool = False,
    ) -> tuple[bool, str, str | None]:
        return True, "launch:executable", None


def test_compact_serialization_and_truncation() -> None:
    long_name = "Save changes to the current project workspace immediately"
    el1 = _make_el(12, "Save")
    el2 = _make_el(13, long_name, role=InteractableRole.TEXT_FIELD)

    text = serialize_elements([el1, el2], max_name_len=40)
    lines = text.splitlines()
    assert lines[0] == '[12] button "Save"'
    assert lines[1].startswith('[13] text_field "')
    assert lines[1].endswith('..."')
    # Name inside quotes must be <= 40 chars
    quoted = lines[1].split('"', 1)[1].rsplit('"', 1)[0]
    assert len(quoted) <= 40


def test_prune_elements_caps_and_prioritizes_focus_and_proximity() -> None:
    focused = _make_el(50, "Focused Input", rect=Rect(100, 100, 200, 130), focused=True)
    near = _make_el(51, "Near Button", rect=Rect(110, 140, 180, 170))
    far_offscreen = _make_el(
        52, "Hidden Button", rect=Rect(5000, 5000, 5100, 5030), visible=False
    )
    others = [_make_el(i, f"Btn {i}", rect=Rect(i * 20, 600, i * 20 + 15, 620)) for i in range(1, 40)]

    all_els = [far_offscreen] + others + [near, focused]
    pruned = prune_elements(all_els, cap=10, focused_element=focused)
    pruned_ids = {e.id for e in pruned}

    assert len(pruned) == 10
    assert 50 in pruned_ids
    assert 51 in pruned_ids
    assert 52 not in pruned_ids


def test_tree_diff_tracks_added_removed_changed() -> None:
    el1 = _make_el(1, "Open")
    el2 = _make_el(2, "Save")
    prev = snapshot_from_elements([el1, el2])

    # Unchanged
    diff_none, snap_same = compute_tree_diff(prev, [el1, el2])
    assert diff_none == "(no UI changes)"

    # Modify el2, remove el1, add el3
    el2_disabled = _make_el(2, "Save", enabled=False)
    el3 = _make_el(3, "Export")
    diff_text, _ = compute_tree_diff(snap_same, [el2_disabled, el3])

    assert '+ [3] button "Export"' in diff_text
    assert '~ [2] button "Save" (disabled)' in diff_text
    assert '- [1] button "Open"' in diff_text


def test_tree_cache_incremental_property_and_focus_updates() -> None:
    win = WindowInfo(handle=100, title="Notepad", process_name="notepad.exe", pid=42)
    els = [_make_el(i, f"Action {i}") for i in range(1, 7)]
    backend = _MockBackend(win, els)
    cache = TreeCache(backend, TreeConfig(poor_accessibility_threshold=5), SafetyConfig())

    cache.start()
    try:
        assert backend.scan_count == 1
        snap = cache.get_snapshot()
        assert not snap.poor_accessibility
        assert not snap.is_blocked

        # Simulate property change on element 2 -> should NOT trigger full rescan
        backend.elements[1] = _make_el(2, "Save Now")
        assert backend.callback is not None
        backend.callback(
            TreeEvent(
                event_type=TreeEventType.PROPERTY_CHANGED,
                element_runtime_id=(1, 2),
                property_name="name",
            )
        )
        assert backend.scan_count == 1
        assert backend.single_read_count == 1
        assert cache.get_element_by_id(2).name == "Save Now"  # type: ignore[union-attr]

        # Simulate focus change
        backend.callback(
            TreeEvent(
                event_type=TreeEventType.FOCUS_CHANGED,
                window_handle=100,
                element_runtime_id=(1, 3),
            )
        )
        snap2 = cache.get_snapshot()
        assert snap2.focused_element is not None
        assert snap2.focused_element.runtime_id == (1, 3)
    finally:
        cache.stop()


def test_tree_cache_poor_a11y_and_password_block() -> None:
    win = WindowInfo(handle=200, title="Custom Game", process_name="game.exe", pid=99)
    els = [_make_el(1, "Play"), _make_el(2, "Password", is_password=True)]
    backend = _MockBackend(win, els)
    cache = TreeCache(backend, TreeConfig(poor_accessibility_threshold=5), SafetyConfig())
    cache.refresh_full()

    snap = cache.get_snapshot()
    assert snap.poor_accessibility is True
    assert snap.has_password_field is True
    assert snap.is_blocked is True

    ctx, _, _ = cache.build_llm_context()
    assert "blocked" in ctx.lower()
