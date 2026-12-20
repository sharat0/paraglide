"""Unit tests for Wi-Fi / Bluetooth / Airplane mode radio API, read-back, confirmation, and UI fallback."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from paraglide.actions import SafetyGuard
from paraglide.platform.base import (
    AccessibilityBackend,
    InteractableRole,
    Rect,
    UIElement,
    WindowInfo,
)
from paraglide.router.system_intents import (
    SystemControlBackend,
    SystemIntentExecutor,
    SystemIntentRouter,
)
from paraglide.tree.cache import TreeCache


class _MockRadioSysBackend(SystemControlBackend):
    def __init__(self) -> None:
        self.radio_state: dict[str, bool] = {"wifi": True, "bluetooth": False}
        self.radio_calls: list[tuple[str, bool]] = []
        self.opened_uris: list[str] = []
        self.hotkeys: list[str] = []
        self.fail_radio_api: bool = False
        self.readback_mismatch: bool = False

    def get_time_str(self) -> str:
        return "2:00 PM"

    def get_date_str(self) -> str:
        return "Sunday, 20 December 2026"

    def get_day_str(self) -> str:
        return "Sunday"

    def get_month_str(self) -> str:
        return "December 2026"

    def change_volume(self, delta: int) -> tuple[bool, str]:
        return True, "Volume 50%"

    def set_volume(self, level: int) -> tuple[bool, str]:
        return True, f"Volume {level}%"

    def set_mute(self, muted: bool) -> tuple[bool, str]:
        return True, "Muted" if muted else "Unmuted"

    def send_media_key(self, vk_code: int) -> bool:
        return True

    def change_brightness(self, delta: int) -> tuple[bool, str]:
        return True, "Brightness 50%"

    def set_brightness(self, level: int) -> tuple[bool, str]:
        return True, f"Brightness {level}%"

    def send_desktop_hotkey(self, keys: str) -> None:
        self.hotkeys.append(keys)

    def lock_screen(self) -> bool:
        return True

    def get_battery_status(self) -> str:
        return "Battery 90%"

    def get_wifi_status(self) -> str:
        return "Wi-Fi is on" if self.radio_state.get("wifi") else "Wi-Fi state: disconnected"

    def open_settings_uri(self, uri: str) -> tuple[bool, str]:
        self.opened_uris.append(uri)
        return True, f"Opened {uri}"

    def set_radio_state(self, kind: str, on: bool) -> tuple[bool, str, str]:
        self.radio_calls.append((kind, on))
        labels = {"wifi": "Wi-Fi", "bluetooth": "Bluetooth", "airplane_mode": "Airplane mode"}
        label = labels.get(kind, kind)
        if self.fail_radio_api:
            return False, f"{label} radio access denied", "radio_api:access_denied"
        if self.readback_mismatch:
            return False, f"{label} state read-back mismatch", "radio_api:readback_mismatch"
        self.radio_state[kind] = on
        return True, f"{label} is now {'on' if on else 'off'}", "radio_api"


class _MockRadioUIBackend(AccessibilityBackend):
    def __init__(self, include_toggle: bool = True) -> None:
        self.fg = WindowInfo(
            handle=200,
            title="Quick settings",
            process_name="ShellExperienceHost.exe",
            pid=2000,
            root_kind="shell",
        )
        self.include_toggle = include_toggle
        self.toggle_el = UIElement(
            id=1,
            role=InteractableRole.CHECKBOX,
            name="Wi-Fi",
            automation_id="wifiToggle",
            rect=Rect(10, 10, 90, 40),
            enabled=True,
            runtime_id="qs:wifi",
            window_handle=200,
            window_title="Quick settings",
            process_name="ShellExperienceHost.exe",
            root_kind="shell",
            patterns=["Toggle"],
            toggle_state="on",
        )

    def get_foreground_window(self) -> WindowInfo | None:
        return self.fg

    def list_windows(self) -> list[WindowInfo]:
        return [self.fg]

    def get_shell_windows(self) -> list[WindowInfo]:
        return [self.fg]

    def scan_foreground_elements(self, max_elements: int = 200, max_depth: int = 12) -> list[UIElement]:
        return [self.toggle_el] if self.include_toggle else []

    def scan_window_elements(
        self,
        window_handle: int,
        max_elements: int = 200,
        max_depth: int = 12,
        include_raw_fallback: bool = True,
        root_kind: str = "window",
    ) -> list[UIElement]:
        return [self.toggle_el] if self.include_toggle else []

    def get_focused_runtime_id(self) -> str | None:
        return None

    def subscribe_events(self, callback) -> None:
        pass

    def unsubscribe_events(self) -> None:
        pass

    def read_element_by_runtime_id(
        self, runtime_id: str, window_handle: int | None = None
    ) -> UIElement | None:
        if self.include_toggle and runtime_id == self.toggle_el.runtime_id:
            return self.toggle_el
        return None

    def perform_uia_action(
        self, runtime_id: str, action_type: str, value: str | None = None, window_handle: int | None = None
    ) -> tuple[bool, str, str | None]:
        return True, f"uia:{action_type}", None

    def toggle_and_verify(
        self, runtime_id: str, expected_state: str | None = None, window_handle: int | None = None
    ) -> tuple[bool, str, str | None]:
        if not self.include_toggle or runtime_id != self.toggle_el.runtime_id:
            return False, "stale_element", "not found"
        self.toggle_el.toggle_state = expected_state or (
            "off" if self.toggle_el.toggle_state == "on" else "on"
        )
        return True, f"uia:TogglePattern({self.toggle_el.toggle_state})", None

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
        return True

    def launch_app(
        self,
        app_name: str,
        target_process: str | None = None,
        args: list[str] | None = None,
        sensitive_patterns: list[str] | None = None,
        allow_start_search_fallback: bool = False,
    ) -> tuple[bool, str, str | None]:
        return True, "launch:mock", None


def test_radio_intents_call_radio_api_and_enforce_off_confirmation() -> None:
    router = SystemIntentRouter()
    sys_backend = _MockRadioSysBackend()
    executor = SystemIntentExecutor(backend=sys_backend, safety=SafetyGuard())

    # Turning OFF requires confirmation
    m_off = router.route("turn off wifi")
    assert m_off.status == "matched"
    assert m_off.intent == "wifi_off"
    assert m_off.requires_confirmation is True

    res_denied, _ = executor.execute(m_off, confirm_cb=lambda *a: False)
    assert res_denied.success is False
    assert res_denied.method_used == "unconfirmed"
    assert sys_backend.radio_calls == []

    res_off, msg_off = executor.execute(m_off, confirm_cb=lambda *a: True)
    assert res_off.success is True
    assert res_off.verified is True
    assert msg_off == "Wi-Fi is now off"
    assert res_off.method_used == "system:wifi_off:radio_api"
    assert sys_backend.radio_state["wifi"] is False

    # Short alias "wifi off"
    m_wifi_off = router.route("wifi off")
    assert m_wifi_off.intent == "wifi_off"
    assert m_wifi_off.requires_confirmation is True

    # Turning ON does NOT require confirmation
    m_bt_on = router.route("turn on bluetooth")
    assert m_bt_on.status == "matched"
    assert m_bt_on.intent == "bluetooth_on"
    assert m_bt_on.requires_confirmation is False

    res_bt, msg_bt = executor.execute(m_bt_on, confirm_cb=None)
    assert res_bt.success is True
    assert msg_bt == "Bluetooth is now on"
    assert res_bt.method_used == "system:bluetooth_on:radio_api"
    assert sys_backend.radio_state["bluetooth"] is True

    # "enable bluetooth" alias
    m_en_bt = router.route("enable bluetooth")
    assert m_en_bt.intent == "bluetooth_on"
    assert m_en_bt.requires_confirmation is False

    # Turning OFF Bluetooth should NOT require confirmation
    m_bt_off = router.route("turn off bluetooth")
    assert m_bt_off.intent == "bluetooth_off"
    assert m_bt_off.requires_confirmation is False
    res_bt_off, msg_bt_off = executor.execute(m_bt_off, confirm_cb=None)
    assert res_bt_off.success is True
    assert msg_bt_off == "Bluetooth is now off"

    # Settings navigation is ONLY for explicit "settings" commands
    m_settings = router.route("open wifi settings")
    assert m_settings.intent == "wifi_settings"
    res_set, _ = executor.execute(m_settings)
    assert res_set.success is True
    assert "ms-settings:network-wifi" in sys_backend.opened_uris


def test_failed_radio_api_triggers_ui_fallback_and_never_succeeds_on_nav_only(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("paraglide.router.system_intents.time.sleep", lambda _s: None)
    caplog.set_level(logging.WARNING, logger="paraglide.system_intents")

    router = SystemIntentRouter()
    sys_backend = _MockRadioSysBackend()
    sys_backend.fail_radio_api = True

    # Case 1: UI fallback finds toggle and verifies state flip -> success
    ui_ok = _MockRadioUIBackend(include_toggle=True)
    cache_ok = TreeCache(ui_ok)
    cache_ok.refresh_full()
    exec_ok = SystemIntentExecutor(
        backend=sys_backend,
        safety=SafetyGuard(),
        ui_backend=ui_ok,
        tree_cache=cache_ok,
    )
    res_ok, msg_ok = exec_ok.execute(router.route("turn off wifi"), confirm_cb=lambda *a: True)
    assert res_ok.success is True
    assert msg_ok == "Wi-Fi is now off"
    assert res_ok.method_used == "system:wifi_off:ui_fallback"
    assert ui_ok.toggle_el.toggle_state == "off"
    assert any("Radio API failed" in rec.message for rec in caplog.records)

    # Case 2: Navigation opens Settings, but NO toggle is found -> MUST return failure!
    ui_no_toggle = _MockRadioUIBackend(include_toggle=False)
    cache_no = TreeCache(ui_no_toggle)
    cache_no.refresh_full()
    exec_fail = SystemIntentExecutor(
        backend=sys_backend,
        safety=SafetyGuard(),
        ui_backend=ui_no_toggle,
        tree_cache=cache_no,
    )
    res_fail, msg_fail = exec_fail.execute(router.route("turn off wifi"), confirm_cb=lambda *a: True)
    assert res_fail.success is False
    assert res_fail.verified is False
    assert "ui_fallback:toggle_not_found" in res_fail.method_used
    assert "no Wi-Fi toggle" in msg_fail
