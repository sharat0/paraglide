"""Unit tests for ActionExecutor and SafetyGuard."""

from __future__ import annotations

import threading
import time

from paraglide.actions import Action, ActionExecutor, KillSwitch, SafetyGuard
from paraglide.config import SafetyConfig, TreeConfig
from paraglide.platform.base import (
    AccessibilityBackend,
    EventCallback,
    InteractableRole,
    Rect,
    UIElement,
    WindowInfo,
)
from paraglide.tree.cache import TreeCache


def _el(
    el_id: int,
    name: str,
    role: InteractableRole = InteractableRole.BUTTON,
    enabled: bool = True,
    patterns: list[str] | None = None,
) -> UIElement:
    return UIElement(
        id=el_id,
        runtime_id=(1, el_id),
        role=role,
        name=name,
        automation_id=f"auto_{el_id}",
        rect=Rect(10, 10, 110, 50),
        enabled=enabled,
        patterns=patterns if patterns is not None else ["Invoke"],
    )


class _StubBackend(AccessibilityBackend):
    def __init__(
        self,
        window: WindowInfo,
        elements: list[UIElement],
        windows: list[WindowInfo] | None = None,
    ) -> None:
        self.window = window
        self.elements = elements
        self.windows = windows or [window]
        self.has_uia_pattern = True
        self.focus_should_succeed = True
        self.launch_should_succeed = True
        self.focused_rid: tuple[int, ...] | None = None
        self.clicked_coords: list[tuple[int, int]] = []
        self.typed_texts: list[str] = []
        self.hotkeys: list[str] = []

    def get_foreground_window(self) -> WindowInfo | None:
        return self.window

    def scan_foreground_elements(self, window_handle: int | None = None) -> list[UIElement]:
        return list(self.elements)

    def read_element_by_runtime_id(
        self, runtime_id: tuple[int, ...], window_handle: int | None = None
    ) -> UIElement | None:
        for e in self.elements:
            if e.runtime_id == runtime_id:
                return e
        return None

    def get_focused_runtime_id(self) -> tuple[int, ...] | None:
        return self.focused_rid

    def subscribe_events(self, callback: EventCallback) -> None:
        pass

    def unsubscribe_events(self) -> None:
        pass

    def list_windows(self) -> list[WindowInfo]:
        return list(self.windows)

    def perform_uia_action(
        self,
        runtime_id: tuple[int, ...],
        action_type: str,
        value: str | None = None,
        window_handle: int | None = None,
    ) -> tuple[bool, str, str | None]:
        if not self.has_uia_pattern:
            return False, "none", "No UIA pattern"
        if action_type == "invoke":
            return True, "uia:Invoke", None
        if action_type == "set_value":
            return True, "uia:Value", None
        return True, f"uia:{action_type}", None

    def simulate_click(self, x: int, y: int) -> None:
        self.clicked_coords.append((x, y))

    def simulate_type_text(self, text: str) -> None:
        self.typed_texts.append(text)

    def simulate_hotkey(self, keys: str) -> None:
        self.hotkeys.append(keys)

    def simulate_scroll(self, direction: str, amount: int = 3) -> None:
        pass

    def focus_window(self, window_handle: int) -> bool:
        if not self.focus_should_succeed:
            return False
        for w in self.windows:
            if w.handle == window_handle:
                self.window = w
                return True
        return False

    def launch_app(
        self,
        app_name: str,
        target_process: str | None = None,
        args: list[str] | None = None,
        sensitive_patterns: list[str] | None = None,
        allow_start_search_fallback: bool = False,
    ) -> tuple[bool, str, str | None]:
        if not self.launch_should_succeed:
            fg_title = self.window.title if self.window else "(none)"
            return False, "launch_failed", f'Launch failed: foreground is "{fg_title}"'
        if getattr(self, "launch_switches_to", None) is not None:
            self.window = self.launch_switches_to  # type: ignore[attr-defined]
        return True, "launch:executable", None


def _build_executor(
    window: WindowInfo,
    elements: list[UIElement],
    safety_cfg: SafetyConfig | None = None,
) -> tuple[_StubBackend, TreeCache, SafetyGuard, ActionExecutor]:
    backend = _StubBackend(window, elements)
    cfg = safety_cfg or SafetyConfig()
    cache = TreeCache(backend, TreeConfig(), cfg)
    cache.refresh_full()
    safety = SafetyGuard(cfg, enable_disk_logging=False)
    executor = ActionExecutor(backend, cache, safety)
    return backend, cache, safety, executor


def test_executor_uia_success_and_pattern_fallback() -> None:
    win = WindowInfo(handle=1, title="Untitled - Notepad", process_name="notepad.exe", pid=10)
    backend, _, safety, executor = _build_executor(win, [_el(1, "Save")])

    # Native UIA Invoke
    res = executor.execute(Action(type="invoke", target_id=1))
    assert res.success is True
    assert res.method_used == "uia:Invoke"

    # Pattern fallback -> simulated mouse click
    backend.has_uia_pattern = False
    res_fb = executor.execute(Action(type="invoke", target_id=1))
    assert res_fb.success is True
    assert res_fb.method_used == "simulated:mouse_click"
    assert backend.clicked_coords == [(60, 30)]
    assert len(safety.get_log()) == 2


def test_executor_stale_and_disabled_element() -> None:
    win = WindowInfo(handle=1, title="Notepad", process_name="notepad.exe", pid=10)
    backend, _, _, executor = _build_executor(
        win, [_el(1, "Save"), _el(2, "Submit", enabled=False)]
    )

    # Remove element 1 from live backend to simulate stale cache
    backend.elements = [_el(2, "Submit", enabled=False)]
    res_stale = executor.execute(Action(type="invoke", target_id=1))
    assert res_stale.success is False
    assert res_stale.method_used == "stale_element"

    # Disabled element
    res_disabled = executor.execute(Action(type="invoke", target_id=2))
    assert res_disabled.success is False
    assert res_disabled.method_used == "disabled_element"


def test_safety_kill_switch_aborts_mid_loop_under_100ms() -> None:
    win = WindowInfo(handle=1, title="Notepad", process_name="notepad.exe", pid=10)
    backend, _, safety, executor = _build_executor(win, [_el(1, "Save")])

    actions = [
        Action(type="wait", value="2.0"),
        Action(type="type_text", value="should not run"),
    ]

    def trigger_kill() -> None:
        time.sleep(0.03)
        safety.kill_switch.abort()

    t = threading.Thread(target=trigger_kill, daemon=True)
    t0 = time.perf_counter()
    t.start()
    results = executor.execute_batch(actions)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    t.join(timeout=1.0)

    assert elapsed_ms < 150.0  # 30ms delay + <100ms abort reaction
    assert len(results) == 1
    assert results[0].success is False
    assert results[0].method_used == "aborted"
    assert backend.typed_texts == []


def test_safety_confirmation_gate_blocks_without_confirm() -> None:
    win = WindowInfo(handle=1, title="File Explorer", process_name="explorer.exe", pid=10)
    _, _, _, executor = _build_executor(
        win, [_el(1, "Save"), _el(2, "Delete")]
    )

    # Save does NOT require confirmation
    res_save = executor.execute(Action(type="invoke", target_id=1), confirm_cb=lambda *_: False)
    assert res_save.success is True

    # Delete DOES require confirmation -> blocked when denied
    res_del_denied = executor.execute(Action(type="invoke", target_id=2), confirm_cb=lambda *_: False)
    assert res_del_denied.success is False
    assert res_del_denied.method_used == "unconfirmed"

    # Delete succeeds when confirmed
    res_del_ok = executor.execute(Action(type="invoke", target_id=2), confirm_cb=lambda *_: True)
    assert res_del_ok.success is True


def test_safety_sensitive_window_and_blocklist() -> None:
    # Sensitive window title ("password") is blocked at execution time
    pw_win = WindowInfo(handle=1, title="Change Password - Chrome", process_name="chrome.exe", pid=10)
    _, _, _, executor_pw = _build_executor(pw_win, [_el(1, "Next")])
    res_pw = executor_pw.execute(Action(type="invoke", target_id=1), confirm_cb=None)
    assert res_pw.success is False
    assert res_pw.method_used == "blocked"
    assert res_pw.error is not None
    assert "password" in res_pw.error

    # Blocklisted app refused at execution time even if cache has elements
    cfg = SafetyConfig(blocklist_apps=["1password.exe"])
    blocked_win = WindowInfo(handle=2, title="Vault", process_name="1Password.exe", pid=20)
    _, _, _, executor_blk = _build_executor(blocked_win, [_el(1, "Unlock")], safety_cfg=cfg)
    res_blk = executor_blk.execute(Action(type="invoke", target_id=1), confirm_cb=lambda *_: True)
    assert res_blk.success is False
    assert res_blk.method_used == "blocked"


def test_safety_step_limit_enforced() -> None:
    win = WindowInfo(handle=1, title="Notepad", process_name="notepad.exe", pid=10)
    cfg = SafetyConfig(max_steps_per_command=2, max_actions_per_second=60.0)
    _, _, _, executor = _build_executor(win, [_el(1, "Save")], safety_cfg=cfg)

    actions = [
        Action(type="type_text", value="a"),
        Action(type="type_text", value="b"),
        Action(type="type_text", value="c"),
    ]
    results = executor.execute_batch(actions)
    assert len(results) == 3
    assert results[0].success is True
    assert results[1].success is True
    assert results[2].success is False
    assert results[2].method_used == "step_limit"


def test_typing_refused_when_foreground_not_expected() -> None:
    win = WindowInfo(handle=1, title="Other App", process_name="other.exe", pid=10)
    backend, _, _, executor = _build_executor(win, [])

    res = executor.execute(
        Action(type="type_text", value="secret"),
        expected_window_handle=999,
        expected_window_title="Notepad",
    )
    assert res.success is False
    assert res.method_used == "wrong_foreground_window"
    assert res.verified is False
    assert res.foreground_window_title == "Other App"
    assert backend.typed_texts == []


def test_typing_refused_on_paraglide_own_window() -> None:
    import os

    own_win = WindowInfo(
        handle=1, title="Paraglide Terminal", process_name="python.exe", pid=os.getpid()
    )
    backend, _, _, executor = _build_executor(own_win, [])

    res = executor.execute(Action(type="type_text", value="should not type"))
    assert res.success is False
    assert res.method_used == "self_protection"
    assert res.verified is False
    assert backend.typed_texts == []


def test_launch_app_fails_if_focus_handoff_unverified() -> None:
    win = WindowInfo(handle=1, title="Terminal", process_name="wt.exe", pid=10)
    backend, _, _, executor = _build_executor(win, [])
    backend.launch_should_succeed = False

    res = executor.execute(Action(type="launch_app", value="notepad"))
    assert res.success is False
    assert res.verified is False


def test_type_hello_in_notepad_focuses_notepad_first() -> None:
    from paraglide.router.fast_path import FastPathMatcher

    other_win = WindowInfo(handle=1, title="Browser", process_name="chrome.exe", pid=10)
    notepad_win = WindowInfo(handle=2, title="Untitled - Notepad", process_name="notepad.exe", pid=20)
    backend = _StubBackend(other_win, [], windows=[other_win, notepad_win])
    cfg = SafetyConfig()
    cache = TreeCache(backend, TreeConfig(), cfg)
    cache.refresh_full()
    executor = ActionExecutor(backend, cache, SafetyGuard(cfg))
    matcher = FastPathMatcher()

    route = matcher.match("type hello in notepad", [], windows=backend.list_windows())
    assert route.status == "matched"
    assert route.action is not None
    assert route.action.target_window is not None
    assert route.action.target_window.handle == 2

    res = executor.execute_fast_path(route.action, matcher=matcher)
    assert res.success is True
    assert res.verified is True
    assert res.foreground_window_title == "Untitled - Notepad"
    assert backend.typed_texts == ["hello"]


def test_type_text_prefers_uia_value_pattern_when_available() -> None:
    win = WindowInfo(handle=1, title="Notepad", process_name="notepad.exe", pid=20)
    text_el = _el(
        1,
        "Text Editor",
        role=InteractableRole.TEXT_FIELD,
        patterns=["Value"],
    )
    backend, _, _, executor = _build_executor(win, [text_el])
    backend.focused_rid = text_el.runtime_id

    res = executor.execute(Action(type="type_text", value="hello uia"))
    assert res.success is True
    assert res.method_used == "uia:Value"
    assert res.verified is True
    assert backend.typed_texts == []


def test_launch_search_window_foreground_is_launch_failed_and_target_is_verified() -> None:
    search_win = WindowInfo(handle=1, title="Search", process_name="SearchHost.exe", pid=10)
    backend, _, _, executor = _build_executor(search_win, [])
    backend.launch_should_succeed = False

    res_fail = executor.execute(Action(type="launch_app", value="vs code"))
    assert res_fail.success is False
    assert res_fail.method_used == "launch_failed"
    assert res_fail.verified is False
    assert res_fail.foreground_window_title == "Search"

    code_win = WindowInfo(handle=2, title="Visual Studio Code", process_name="Code.exe", pid=20)
    backend.window = code_win
    backend.launch_should_succeed = True
    res_ok = executor.execute(Action(type="launch_app", value="vs code"))
    assert res_ok.success is True
    assert res_ok.verified is True
    assert res_ok.foreground_window_title == "Visual Studio Code"


def test_sensitive_title_api_key_notepad_blocked_and_excluded_from_tree() -> None:
    api_win = WindowInfo(handle=1, title=".api-key - Notepad", process_name="notepad.exe", pid=20)
    backend, cache, _, executor = _build_executor(
        api_win, [_el(1, "Save"), _el(2, "Text Editor", role=InteractableRole.TEXT_FIELD)]
    )

    res = executor.execute(Action(type="type_text", value="should not type"))
    assert res.success is False
    assert res.method_used == "blocked"
    assert res.error is not None
    assert ".api-key" in res.error
    assert backend.typed_texts == []

    ctx, _, snap = cache.build_llm_context()
    assert snap.is_blocked is True
    assert ".api-key" in ctx
    assert "Save" not in ctx
    assert "Text Editor" not in ctx


def test_edge_title_notepad_does_not_verify_for_notepad() -> None:
    edge_win = WindowInfo(
        handle=1,
        title="notepad and type hello world - Search",
        process_name="msedge.exe",
        pid=10,
    )
    backend, _, _, executor = _build_executor(edge_win, [])
    backend.launch_should_succeed = False

    res = executor.execute(Action(type="launch_app", value="notepad"))
    assert res.success is False
    assert res.verified is False
    assert res.foreground_window_title == "notepad and type hello world - Search"


def test_compound_execution_carries_context_and_stops_on_failure() -> None:
    from paraglide.router.fast_path import FastPathMatcher

    ide_win = WindowInfo(handle=1, title="VS Code", process_name="Code.exe", pid=10)
    np_win = WindowInfo(handle=2, title="Untitled - Notepad", process_name="notepad.exe", pid=20)
    backend = _StubBackend(ide_win, [], windows=[ide_win, np_win])
    backend.launch_switches_to = np_win  # type: ignore[attr-defined]
    cfg = SafetyConfig()
    cache = TreeCache(backend, TreeConfig(), cfg)
    cache.refresh_full()
    executor = ActionExecutor(backend, cache, SafetyGuard(cfg))
    matcher = FastPathMatcher()

    outcomes = executor.execute_compound("open notepad and type hello", matcher)
    assert len(outcomes) == 2
    assert outcomes[0][2] is not None and outcomes[0][2].success is True
    assert outcomes[1][2] is not None and outcomes[1][2].success is True
    assert backend.typed_texts == ["hello"]

    # Failure in segment 1 -> segment 2 never runs
    backend.typed_texts.clear()
    backend.launch_should_succeed = False
    outcomes_fail = executor.execute_compound("open notepad and type hello", matcher)
    assert len(outcomes_fail) == 1
    assert outcomes_fail[0][2] is not None and outcomes_fail[0][2].success is False
    assert backend.typed_texts == []


def test_env_vs_env_example_and_launch_from_env_example() -> None:
    env_example = WindowInfo(
        handle=1, title=".env.example - VS Code", process_name="Code.exe", pid=10
    )
    np_win = WindowInfo(handle=2, title="Untitled - Notepad", process_name="notepad.exe", pid=20)
    backend = _StubBackend(env_example, [], windows=[env_example, np_win])
    backend.launch_switches_to = np_win  # type: ignore[attr-defined]
    cfg = SafetyConfig()
    cache = TreeCache(backend, TreeConfig(), cfg)
    cache.refresh_full()
    executor = ActionExecutor(backend, cache, SafetyGuard(cfg))

    # .env.example is allowed for typing and launch_app succeeds
    res_ex_type = executor.execute(Action(type="type_text", value="FOO=bar"))
    assert res_ex_type.success is True
    res_launch = executor.execute(Action(type="launch_app", value="notepad"))
    assert res_launch.success is True

    # Real .env window is blocked for typing and names pattern + window title
    env_real = WindowInfo(handle=3, title=".env - Notepad", process_name="notepad.exe", pid=20)
    backend.window = env_real
    cache.refresh_full()
    res_env = executor.execute(Action(type="type_text", value="SECRET=123"))
    assert res_env.success is False
    assert res_env.method_used == "blocked"
    assert res_env.error is not None
    assert ".env" in res_env.error
    assert ".env - Notepad" in res_env.error


def test_close_with_unsaved_changes_requires_confirmation() -> None:
    from paraglide.router.fast_path import FastPathMatcher

    dirty_np = WindowInfo(
        handle=1, title="*Untitled - Notepad", process_name="notepad.exe", pid=20
    )
    backend, _, _, executor = _build_executor(dirty_np, [])
    matcher = FastPathMatcher()

    route = matcher.match("exit notepad", [], windows=[dirty_np])
    assert route.status == "matched" and route.action is not None

    # Denied -> not executed
    res_denied = executor.execute_fast_path(route.action, confirm_cb=lambda *_: False)
    assert res_denied.success is False
    assert res_denied.method_used == "unconfirmed"
    assert backend.hotkeys == []

    # Approved -> even if user switched focus to terminal during y/N prompt, re-focuses Notepad
    term_win = WindowInfo(handle=99, title="Terminal", process_name="wt.exe", pid=10)
    backend.windows = [dirty_np, term_win]

    def confirm_and_switch_to_term(*_args: object) -> bool:
        backend.window = term_win
        return True

    res_ok = executor.execute_fast_path(route.action, confirm_cb=confirm_and_switch_to_term)
    assert res_ok.success is True
    assert res_ok.foreground_window_title == "*Untitled - Notepad"
    assert backend.hotkeys == ["alt+f4"]



