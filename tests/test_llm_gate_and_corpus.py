"""Tests for strict LLM gate, two-step system-intent routing, 200+ phrase tripwire, and import boundary."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from paraglide.app import ParaglideController
from paraglide.audio.stt import STTBackend
from paraglide.config import ParaglideConfig
from paraglide.llm import (
    LLMProvider,
    LLMReason,
    LLMRouter,
    ProviderResponse,
    clear_llm_log,
    format_llm_log,
    get_llm_log,
)
from paraglide.llm.gemini import GeminiProvider
from paraglide.llm.groq import GroqProvider
from paraglide.platform.base import (
    AccessibilityBackend,
    InteractableRole,
    Rect,
    UIElement,
    WindowInfo,
)
from paraglide.router.system_intents import SystemControlBackend
from paraglide.tools.corpus_check import ALLOWLIST_CORPUS, load_corpus
from paraglide.tree.cache import TreeCache


class _MockSTT(STTBackend):
    def warmup(self) -> None:
        pass

    def transcribe(self, audio, initial_prompt: str = "", hotwords: str = "") -> str:
        return ""


class _MockSysBackend(SystemControlBackend):
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def get_time_str(self) -> str:
        return "2:30 PM"

    def get_date_str(self) -> str:
        return "Saturday, 19 December 2026"

    def get_day_str(self) -> str:
        return "Saturday"

    def get_month_str(self) -> str:
        return "December 2026"

    def change_volume(self, delta: int) -> tuple[bool, str]:
        self.calls.append(("change_volume", delta))
        return True, f"Volume {max(0, min(100, 50 + delta))}%"

    def set_volume(self, level: int) -> tuple[bool, str]:
        self.calls.append(("set_volume", level))
        return True, f"Volume {level}%"

    def set_mute(self, muted: bool) -> tuple[bool, str]:
        self.calls.append(("set_mute", muted))
        return True, "Muted" if muted else "Unmuted"

    def send_media_key(self, vk_code: int) -> bool:
        self.calls.append(("media_key", vk_code))
        return True

    def change_brightness(self, delta: int) -> tuple[bool, str]:
        self.calls.append(("change_brightness", delta))
        return True, f"Brightness {max(0, min(100, 50 + delta))}%"

    def set_brightness(self, level: int) -> tuple[bool, str]:
        self.calls.append(("set_brightness", level))
        if level == 0:
            return True, "Brightness 0%, say 'brightness 50' to restore"
        return True, f"Brightness {level}%"

    def send_desktop_hotkey(self, keys: str) -> None:
        self.calls.append(("hotkey", keys))

    def lock_screen(self) -> bool:
        self.calls.append(("lock_screen", True))
        return True

    def get_battery_status(self) -> str:
        return "Battery 90% (on battery)"

    def get_wifi_status(self) -> str:
        return "Wi-Fi is on"

    def open_settings_uri(self, uri: str) -> tuple[bool, str]:
        self.calls.append(("open_settings_uri", uri))
        return True, f"Opened {uri}"

    def sleep_pc(self) -> bool:
        self.calls.append(("sleep_pc", True))
        return True


class _MockUIBackend(AccessibilityBackend):
    def __init__(self) -> None:
        self.fg = WindowInfo(handle=1, title="Notepad", process_name="notepad.exe", pid=100)
        self.windows = [
            self.fg,
            WindowInfo(handle=2, title="Google Chrome", process_name="chrome.exe", pid=200),
            WindowInfo(handle=3, title="Calculator", process_name="CalculatorApp.exe", pid=300),
            WindowInfo(handle=4, title="Microsoft Edge", process_name="msedge.exe", pid=400),
            WindowInfo(handle=5, title="File Explorer", process_name="explorer.exe", pid=500),
            WindowInfo(handle=6, title="Visual Studio Code", process_name="Code.exe", pid=600),
        ]
        self.elements = [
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

    def get_foreground_window(self) -> WindowInfo | None:
        return self.fg

    def list_windows(self) -> list[WindowInfo]:
        return list(self.windows)

    def scan_foreground_elements(self, max_elements: int = 200, max_depth: int = 12) -> list[UIElement]:
        return list(self.elements)

    def get_focused_runtime_id(self) -> str | None:
        return None

    def subscribe_events(self, callback) -> None:
        pass

    def unsubscribe_events(self) -> None:
        pass

    def read_element_by_runtime_id(self, runtime_id: str, window_handle: int | None = None) -> UIElement | None:
        for el in self.elements:
            if el.runtime_id == runtime_id:
                return el
        return None

    def perform_uia_action(
        self, runtime_id: str, action_type: str, value: str | None = None, window_handle: int | None = None
    ) -> tuple[bool, str, str | None]:
        return True, f"uia:{action_type}", None

    def simulate_click(self, x: int, y: int) -> None:
        pass

    def simulate_type_text(self, text: str) -> None:
        pass

    def simulate_hotkey(self, hotkey: str) -> None:
        pass

    def simulate_scroll(self, direction: str, amount: int = 3) -> None:
        pass

    def is_own_window(self, window: WindowInfo | None) -> bool:
        return False

    def focus_window(self, handle: int) -> bool:
        for w in self.windows:
            if w.handle == handle:
                self.fg = w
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
        return True, "launch:mock", None


def _make_controller(llm_router: LLMRouter | None = None) -> tuple[ParaglideController, _MockSysBackend]:
    from PySide6.QtWidgets import QApplication
    from paraglide.ui.overlay import ParaglideOverlay

    _qt = QApplication.instance() or QApplication([])
    cfg = ParaglideConfig()
    ui_backend = _MockUIBackend()
    sys_backend = _MockSysBackend()
    cache = TreeCache(ui_backend, tree_config=cfg.tree, safety_config=cfg.safety)
    cache.refresh_full()
    ctrl = ParaglideController(
        cfg=cfg,
        backend=ui_backend,
        tree_cache=cache,
        overlay=ParaglideOverlay(confirm_timeout_seconds=5.0),
        stt=_MockSTT(),
        system_backend=sys_backend,
        llm_router=llm_router or LLMRouter(providers=[]),
    )
    return ctrl, sys_backend


def test_import_boundary_only_gate_imports_providers() -> None:
    """No production module except paraglide/llm/gate.py may import groq or gemini provider clients."""
    paraglide_root = Path(__file__).resolve().parents[1] / "paraglide"
    allowed_files = {
        (paraglide_root / "llm" / "gate.py").resolve(),
        (paraglide_root / "llm" / "groq.py").resolve(),
        (paraglide_root / "llm" / "gemini.py").resolve(),
    }
    violations: list[str] = []

    for py_file in paraglide_root.rglob("*.py"):
        if py_file.resolve() in allowed_files:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("paraglide.llm.groq", "paraglide.llm.gemini"):
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod in ("paraglide.llm.groq", "paraglide.llm.gemini"):
                    violations.append(f"{py_file}: from {mod} import ...")
                if any(a.name in ("GroqProvider", "GeminiProvider") for a in node.names):
                    violations.append(f"{py_file}: imports provider class from {mod}")

    assert violations == [], f"Import boundary violations: {violations}"


def test_llm_tripwire_on_200_plus_local_corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 200+ local phrases must complete without ever calling Groq, Gemini, or LLMRouter."""
    phrases = load_corpus()
    assert len(phrases) >= 200

    async def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM client MUST NOT be called for local corpus phrases!")

    monkeypatch.setattr(GroqProvider, "complete", _boom)
    monkeypatch.setattr(GeminiProvider, "complete", _boom)
    monkeypatch.setattr(LLMRouter, "complete", _boom)

    ctrl, _ = _make_controller()
    for phrase in phrases:
        try:
            ctrl.process_command(phrase)
        except AssertionError as exc:
            raise AssertionError(f"Phrase {phrase!r} reached LLM: {exc}") from exc


def test_brightness_and_volume_regressions() -> None:
    ctrl, sys_backend = _make_controller()
    messages: list[str] = []
    ctrl.sig_system_result.connect(messages.append)

    ctrl.process_command("turn brightness to 0%")
    assert ("set_brightness", 0) in sys_backend.calls
    assert any("Brightness 0%, say 'brightness 50' to restore" in m for m in messages)

    ctrl.process_command("minimum brightness")
    assert ("set_brightness", 1) in sys_backend.calls

    ctrl.process_command("max brightness")
    assert ("set_brightness", 100) in sys_backend.calls

    ctrl.process_command("brightness down by 20")
    assert ("change_brightness", -20) in sys_backend.calls

    ctrl.process_command("volume to zero")
    assert ("set_volume", 0) in sys_backend.calls

    ctrl.process_command("set volume to 0%")
    assert sys_backend.calls.count(("set_volume", 0)) == 2


def test_unparsable_slot_asks_locally_and_resolves_followup_without_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM must not be called when system family is detected!")

    monkeypatch.setattr(LLMRouter, "complete", _boom)

    ctrl, sys_backend = _make_controller()
    errors: list[str] = []
    ctrl.sig_error.connect(errors.append)

    ctrl.process_command("set the brightness to banana")
    assert ctrl._pending_slot_family == "brightness"
    assert any("brightness" in e.lower() and "0 to 100" in e.lower() for e in errors)

    ctrl.process_command("50")
    assert ctrl._pending_slot_family is None
    assert ("set_brightness", 50) in sys_backend.calls


def test_allowlist_corpus_reaches_gate_with_exact_reason_and_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_llm_log()
    seen_reasons: list[tuple[str, LLMReason]] = []

    class _DummyProvider(LLMProvider):
        name = "dummy"

        async def complete(
            self, messages: list[dict[str, str]], json_schema: dict[str, Any] | None = None
        ) -> ProviderResponse:
            return ProviderResponse(
                provider_name="dummy",
                parsed_json={"actions": [], "done": True, "say": "ok"},
                raw_text='{"actions":[],"done":true,"say":"ok"}',
                latency_ms=4.0,
            )

    import paraglide.app as app_mod

    orig_request = app_mod.request_llm

    def _spy_request_llm(reason: LLMReason, payload):
        seen_reasons.append((payload.transcript, reason))
        return orig_request(reason, payload)

    monkeypatch.setattr(app_mod, "request_llm", _spy_request_llm)

    ctrl, _ = _make_controller(llm_router=LLMRouter(providers=[_DummyProvider()]))
    thinking_msgs: list[str] = []
    ctrl.sig_thinking.connect(thinking_msgs.append)

    for phrase, expected_reason in ALLOWLIST_CORPUS:
        ctrl.process_command(phrase)

    assert len(seen_reasons) == len(ALLOWLIST_CORPUS)
    for (phrase, expected_reason), (got_phrase, got_reason) in zip(ALLOWLIST_CORPUS, seen_reasons):
        assert got_phrase == phrase
        assert got_reason.value == expected_reason
        assert f"Using AI: {expected_reason}" in thinking_msgs

    logs = get_llm_log()
    assert len(logs) == len(ALLOWLIST_CORPUS)
    assert "FREEFORM_EDIT" in format_llm_log()
