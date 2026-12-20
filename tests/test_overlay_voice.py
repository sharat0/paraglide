"""Tests for non-activating PySide6 overlay, PTT context capture, mock STT pipeline, and timing."""

from __future__ import annotations

import ctypes
import os
import threading
import time

import numpy as np
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from paraglide.actions import Action, ActionExecutor, SafetyGuard
from paraglide.app import ParaglideController
from paraglide.audio.normalizer import normalize_transcript, parse_confirmation_speech
from paraglide.config import SafetyConfig, ParaglideConfig, TreeConfig
from paraglide.platform.base import (
    AccessibilityBackend,
    EventCallback,
    Rect,
    UIElement,
    WindowInfo,
)
from paraglide.tree.cache import TreeCache
from paraglide.ui.overlay import OverlayState, ParaglideOverlay, WS_EX_NOACTIVATE


def _ensure_qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


class _MockSTT:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.prompts: list[str | None] = []

    def warmup(self) -> None:
        pass

    def transcribe(self, audio: np.ndarray, initial_prompt: str | None = None) -> str:
        self.prompts.append(initial_prompt)
        if self.responses:
            return self.responses.pop(0)
        return ""


class _MockMic:
    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        pass

    def start_recording(self) -> None:
        pass

    def stop_recording(self) -> np.ndarray:
        return np.ones(1600, dtype=np.float32) * 0.1


class _MockPTT:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class _StubBackend(AccessibilityBackend):
    def __init__(self, window: WindowInfo, windows: list[WindowInfo] | None = None) -> None:
        self.window = window
        self.windows = windows or [window]
        self.elements: list[UIElement] = []
        self.typed_texts: list[str] = []
        self.hotkeys: list[str] = []

    def get_foreground_window(self) -> WindowInfo | None:
        return self.window

    def scan_foreground_elements(self, window_handle: int | None = None) -> list[UIElement]:
        return list(self.elements)

    def read_element_by_runtime_id(
        self, runtime_id: tuple[int, ...], window_handle: int | None = None
    ) -> UIElement | None:
        return None

    def get_focused_runtime_id(self) -> tuple[int, ...] | None:
        return None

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
        return False, "none", "no pattern"

    def simulate_click(self, x: int, y: int) -> None:
        pass

    def simulate_type_text(self, text: str) -> None:
        self.typed_texts.append(text)

    def simulate_hotkey(self, keys: str) -> None:
        self.hotkeys.append(keys)

    def simulate_scroll(self, direction: str, amount: int = 3) -> None:
        pass

    def focus_window(self, window_handle: int) -> bool:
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
        for w in self.windows:
            if w.process_name.lower() == (target_process or f"{app_name}.exe").lower():
                self.window = w
                return True, "launch:focused_existing", None
        return False, "app_not_found", "not found"


def test_overlay_non_activating_and_ws_ex_noactivate() -> None:
    app = _ensure_qt_app()
    fg_before = int(ctypes.windll.user32.GetForegroundWindow() or 0)

    overlay = ParaglideOverlay(theme="dark", confirm_timeout_seconds=5.0)
    overlay.show()
    app.processEvents()

    hwnd = int(overlay.winId())
    assert hwnd != 0

    user32 = ctypes.windll.user32
    get_long = (
        user32.GetWindowLongPtrW
        if ctypes.sizeof(ctypes.c_void_p) == 8
        else user32.GetWindowLongW
    )
    get_long.restype = ctypes.c_ssize_t
    ex_style = int(get_long(ctypes.c_void_p(hwnd), -20))
    assert (ex_style & WS_EX_NOACTIVATE) == WS_EX_NOACTIVATE

    overlay.set_acting("Running test")
    overlay.show_confirmation("Sensitive", "clear")
    overlay._yes_btn.click()
    overlay._stop_btn.click()
    app.processEvents()

    fg_after = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    assert fg_after == fg_before
    overlay.close()


def test_ptt_context_capture_ignores_paraglide_own_window() -> None:
    _ensure_qt_app()
    np_win = WindowInfo(handle=10, title="Untitled - Notepad", process_name="notepad.exe", pid=20)
    own_win = WindowInfo(handle=99, title="Paraglide", process_name="python.exe", pid=os.getpid())
    backend = _StubBackend(np_win, windows=[np_win, own_win])
    cfg = ParaglideConfig()
    cache = TreeCache(backend, cfg.tree, cfg.safety)
    overlay = ParaglideOverlay()

    ctrl = ParaglideController(
        cfg=cfg,
        backend=backend,
        tree_cache=cache,
        overlay=overlay,
        stt=_MockSTT(),
        mic=_MockMic(),  # type: ignore[arg-type]
        ptt=_MockPTT(),  # type: ignore[arg-type]
    )

    ctrl.on_ptt_down()
    assert ctrl.context_window is not None
    assert ctrl.context_window.handle == 10

    # If Paraglide's own window is foreground, context_window must not switch to it
    backend.window = own_win
    ctrl.on_ptt_down()
    assert ctrl.context_window is not None
    assert ctrl.context_window.handle == 10
    overlay.close()


def test_pipeline_mock_stt_normalize_spoken_keys_compound_and_confirm() -> None:
    app = _ensure_qt_app()
    np_win = WindowInfo(handle=10, title="Untitled - Notepad", process_name="notepad.exe", pid=20)
    backend = _StubBackend(np_win, windows=[np_win])
    cfg = ParaglideConfig()
    cache = TreeCache(backend, cfg.tree, cfg.safety)
    cache.refresh_full()
    overlay = ParaglideOverlay(confirm_timeout_seconds=5.0)
    stt = _MockSTT()

    from paraglide.llm import LLMRouter

    ctrl = ParaglideController(
        cfg=cfg,
        backend=backend,
        tree_cache=cache,
        overlay=overlay,
        stt=stt,
        mic=_MockMic(),  # type: ignore[arg-type]
        ptt=_MockPTT(),  # type: ignore[arg-type]
        llm_router=LLMRouter(providers=[]),
    )

    # Normalization + typing into captured context_window
    assert normalize_transcript("  Type hello world. ") == "Type hello world"
    assert parse_confirmation_speech("Yes.") is True
    assert parse_confirmation_speech("cancel!") is False

    res_type = ctrl.process_command(normalize_transcript("Type hello world."), context_window=np_win)
    assert len(res_type) == 1
    assert res_type[0].success is True
    assert res_type[0].verified is True
    assert backend.typed_texts == ["hello world"]

    # Spoken key chord normalization
    res_key = ctrl.process_command(normalize_transcript("Press control s."), context_window=np_win)
    assert res_key[0].success is True
    assert backend.hotkeys == ["ctrl+s"]

    # Compound command
    backend.typed_texts.clear()
    res_comp = ctrl.process_command(
        normalize_transcript("open notepad and type hi."), context_window=np_win
    )
    assert len(res_comp) == 2
    assert backend.typed_texts == ["hi"]

    # Slow-path command shows "needs LLM (not enabled)"
    res_slow = ctrl.process_command(
        normalize_transcript("find the quarterly report."), context_window=np_win
    )
    assert res_slow == []
    app.processEvents()
    assert "cooling down" in overlay._status_label.text().lower() or "needs llm" in overlay._result_label.text().lower()

    # Clear with overlay confirmation -> Yes executes, No aborts
    backend.hotkeys.clear()
    outcome_yes: list[list] = []

    def run_clear_yes() -> None:
        outcome_yes.append(ctrl.process_command("clear", context_window=np_win))

    t1 = threading.Thread(target=run_clear_yes, daemon=True)
    t1.start()
    deadline = time.monotonic() + 2.0
    while overlay._state != OverlayState.NEEDS_CONFIRMATION and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    assert overlay._state == OverlayState.NEEDS_CONFIRMATION
    overlay._yes_btn.click()
    t1.join(timeout=2.0)
    app.processEvents()
    assert outcome_yes[0][0].success is True
    assert backend.hotkeys == ["ctrl+a", "delete"]

    # Clear -> No aborts
    backend.hotkeys.clear()
    outcome_no: list[list] = []

    def run_clear_no() -> None:
        outcome_no.append(ctrl.process_command("clear", context_window=np_win))

    t2 = threading.Thread(target=run_clear_no, daemon=True)
    t2.start()
    deadline = time.monotonic() + 2.0
    while overlay._state != OverlayState.NEEDS_CONFIRMATION and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    overlay._no_btn.click()
    t2.join(timeout=2.0)
    assert outcome_no[0][0].success is False
    assert outcome_no[0][0].method_used == "unconfirmed"
    assert backend.hotkeys == []
    overlay.close()


def test_confirmation_wait_excluded_from_exec_ms() -> None:
    np_win = WindowInfo(handle=10, title="*Untitled - Notepad", process_name="notepad.exe", pid=20)
    backend = _StubBackend(np_win, windows=[np_win])
    cfg = SafetyConfig()
    cache = TreeCache(backend, TreeConfig(), cfg)
    cache.refresh_full()
    executor = ActionExecutor(backend, cache, SafetyGuard(cfg))

    def slow_confirm(*_args: object) -> bool:
        time.sleep(0.18)
        return True

    res = executor.execute(Action(type="hotkey", value="alt+f4"), confirm_cb=slow_confirm)
    assert res.success is True
    assert res.duration_ms < 80.0
