"""Tier 1: Local system intents with two-step family detection and slot parsing."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Callable, Protocol

import psutil
from rapidfuzz import fuzz, process, utils

from paraglide.actions.models import Action, ActionResult
from paraglide.actions.safety import ConfirmationCallback, SafetyGuard

# Virtual-key codes for Windows media & volume keys
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002

_FILLER_PREFIXES = (
    "hey paraglide",
    "ok paraglide",
    "okay paraglide",
    "can you please",
    "could you please",
    "would you please",
    "can you",
    "could you",
    "would you",
    "please",
    "hey",
)

_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

# UI-targeted prefixes must NEVER match system intents
_UI_COMMAND_PREFIXES = (
    "click ",
    "tap ",
    "press button ",
    "hit ",
    "type ",
    "enter ",
    "write ",
    "open ",
    "launch ",
    "start ",
    "select ",
    "choose ",
    "pick ",
    "clear",
    "close ",
    "quit ",
    "exit ",
    "switch to ",
)


class SystemIntentFamily(StrEnum):
    """Supported local Tier 1 system intent families."""

    BRIGHTNESS = "brightness"
    VOLUME = "volume"
    MEDIA = "media"
    TIME_DATE = "time_date"
    WIFI = "wifi"
    BLUETOOTH = "bluetooth"
    AIRPLANE_MODE = "airplane_mode"
    WINDOW_MANAGEMENT = "window_management"
    EDITING_SHORTCUTS = "editing_shortcuts"
    SCROLLING_ZOOM = "scrolling_zoom"
    POWER = "power"
    SETTINGS_NAVIGATION = "settings_navigation"
    BATTERY_SYSTEM_STATUS = "battery_system_status"


def parse_number_slot(text: str, allow_semantic: bool = True) -> int | None:
    """Parse digits, percentage strings, number words, or semantic level words (0..100).

    Explicitly treats 0 / 0% / zero as valid (never falsy/missing).
    """
    raw = " ".join(text.strip().lower().split())
    if not raw:
        return None

    if allow_semantic:
        if any(
            p in raw
            for p in ("as low as possible", "minimum", "min ", "lowest")
        ) or raw == "min":
            return 1
        if any(
            p in raw
            for p in ("all the way up", "maximum", "max ", "full", "highest")
        ) or raw == "max":
            return 100
        if "halfway" in raw or raw == "half" or "half " in raw:
            return 50
        if "a bit" in raw or "a little" in raw or "slightly" in raw:
            return 8
        if "a lot" in raw or "way up" in raw or "way down" in raw:
            return 30

    m = re.search(r"(?<![a-z0-9])(\d{1,3})\s*%?", raw)
    if m:
        val = int(m.group(1))
        return max(0, min(100, val))

    words = re.findall(r"[a-z]+", raw)
    for i, w in enumerate(words):
        if w == "hundred" or (
            w in ("one", "a") and i + 1 < len(words) and words[i + 1] == "hundred"
        ):
            return 100
        if w in _TENS:
            base = _TENS[w]
            if i + 1 < len(words) and words[i + 1] in _UNITS and _UNITS[words[i + 1]] < 10:
                return min(100, base + _UNITS[words[i + 1]])
            return base
        if w in _UNITS:
            return _UNITS[w]
    return None


def _strip_fillers(text: str) -> str:
    s = " ".join(text.strip().split())
    low = s.lower()
    changed = True
    while changed:
        changed = False
        for pref in _FILLER_PREFIXES:
            if low.startswith(pref + " "):
                s = s[len(pref) :].strip()
                low = s.lower()
                changed = True
                break
    if low.endswith(" please"):
        s = s[: -len(" please")].strip()
    return s


@dataclass(slots=True)
class SystemIntentMatch:
    """Matched (or slot-pending / disabled) local system intent."""

    intent: str
    slot_value: int | None = None
    requires_confirmation: bool = False
    confidence: float = 100.0
    family: str = ""
    status: str = "matched"  # matched | needs_slot | disabled | none
    follow_up_prompt: str | None = None
    error_message: str | None = None


class SystemControlBackend(Protocol):
    """OS system-control backend (mockable for unit tests)."""

    def get_time_str(self) -> str: ...
    def get_date_str(self) -> str: ...
    def get_day_str(self) -> str: ...
    def get_month_str(self) -> str: ...
    def change_volume(self, delta: int) -> tuple[bool, str]: ...
    def set_volume(self, level: int) -> tuple[bool, str]: ...
    def set_mute(self, muted: bool) -> tuple[bool, str]: ...
    def send_media_key(self, vk_code: int) -> bool: ...
    def change_brightness(self, delta: int) -> tuple[bool, str]: ...
    def set_brightness(self, level: int) -> tuple[bool, str]: ...
    def send_desktop_hotkey(self, keys: str) -> None: ...
    def lock_screen(self) -> bool: ...
    def get_battery_status(self) -> str: ...
    def get_wifi_status(self) -> str: ...


class WindowsSystemBackend:
    """Windows Core Audio (pycaw), media VK codes, WMI/DDC brightness, battery, Wi-Fi."""

    def __init__(self, hotkey_fn: Callable[[str], None] | None = None) -> None:
        self._hotkey_fn = hotkey_fn

    def get_time_str(self) -> str:
        return datetime.now().strftime("%I:%M %p").lstrip("0")

    def get_date_str(self) -> str:
        return datetime.now().strftime("%A, %d %B %Y")

    def get_day_str(self) -> str:
        return datetime.now().strftime("%A")

    def get_month_str(self) -> str:
        return datetime.now().strftime("%B %Y")

    @staticmethod
    def _get_volume_interface() -> Any:
        from pycaw.pycaw import AudioUtilities

        devices = AudioUtilities.GetSpeakers()
        return devices.EndpointVolume

    def change_volume(self, delta: int) -> tuple[bool, str]:
        try:
            vol = self._get_volume_interface()
            cur = int(round(float(vol.GetMasterVolumeLevelScalar()) * 100))
            new_lvl = max(0, min(100, cur + delta))
            vol.SetMasterVolumeLevelScalar(new_lvl / 100.0, None)
            return True, f"Volume {new_lvl}%"
        except Exception as exc:
            return False, f"Volume control unavailable: {exc}"

    def set_volume(self, level: int) -> tuple[bool, str]:
        try:
            vol = self._get_volume_interface()
            clamped = max(0, min(100, level))
            vol.SetMasterVolumeLevelScalar(clamped / 100.0, None)
            return True, f"Volume {clamped}%"
        except Exception as exc:
            return False, f"Volume control unavailable: {exc}"

    def set_mute(self, muted: bool) -> tuple[bool, str]:
        try:
            vol = self._get_volume_interface()
            vol.SetMute(1 if muted else 0, None)
            if muted:
                return True, "Muted"
            cur = int(round(float(vol.GetMasterVolumeLevelScalar()) * 100))
            return True, f"Unmuted (Volume {cur}%)"
        except Exception as exc:
            return False, f"Mute control unavailable: {exc}"

    def send_media_key(self, vk_code: int) -> bool:
        try:
            user32 = ctypes.windll.user32
            user32.keybd_event(vk_code, 0, 0, 0)
            user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)
            return True
        except Exception:
            return False

    def change_brightness(self, delta: int) -> tuple[bool, str]:
        try:
            import screen_brightness_control as sbc

            current = sbc.get_brightness(display=0)
            cur_val = int(current[0] if isinstance(current, list) else current)
            new_val = max(0, min(100, cur_val + delta))
            sbc.set_brightness(new_val, display=0)
            if new_val == 0:
                return True, "Brightness 0%, say 'brightness 50' to restore"
            return True, f"Brightness {new_val}%"
        except Exception:
            return (
                False,
                "This display does not support software brightness control (no DDC/CI)",
            )

    def set_brightness(self, level: int) -> tuple[bool, str]:
        try:
            import screen_brightness_control as sbc

            clamped = max(0, min(100, level))
            sbc.set_brightness(clamped, display=0)
            if clamped == 0:
                return True, "Brightness 0%, say 'brightness 50' to restore"
            return True, f"Brightness {clamped}%"
        except Exception:
            return (
                False,
                "This display does not support software brightness control (no DDC/CI)",
            )

    def send_desktop_hotkey(self, keys: str) -> None:
        if self._hotkey_fn is not None:
            self._hotkey_fn(keys)
            return
        from paraglide.platform.windows_uia import WindowsUIABackend

        WindowsUIABackend().simulate_hotkey(keys)

    def lock_screen(self) -> bool:
        try:
            return bool(ctypes.windll.user32.LockWorkStation())
        except Exception:
            return False

    def sleep_pc(self) -> bool:
        try:
            return bool(ctypes.windll.powrprof.SetSuspendState(0, 1, 0))
        except Exception:
            return False

    def open_settings_uri(self, uri: str) -> tuple[bool, str]:
        if not uri.startswith("ms-settings:"):
            return False, "Unsupported settings URI"
        try:
            os.startfile(uri)  # type: ignore[attr-defined]
            return True, f"Opened {uri}"
        except Exception as exc:
            return False, f"Could not open {uri}: {exc}"

    def set_radio_state(self, kind: str, on: bool) -> tuple[bool, str, str]:
        """Set Wi-Fi or Bluetooth radio via WinRT and read back state to verify.

        Returns (success, message, path_tag).
        """
        labels = {"wifi": "Wi-Fi", "bluetooth": "Bluetooth", "airplane_mode": "Airplane mode"}
        label = labels.get(kind, kind)
        if kind == "airplane_mode":
            return False, "Airplane mode has no direct Radio API", "radio_api:no_radio"

        try:
            from winrt.windows.devices.radios import (
                Radio,
                RadioAccessStatus,
                RadioKind,
                RadioState,
            )
        except ImportError:
            return (
                False,
                "Windows Radio API missing (install winrt-Windows.Devices.Radios)",
                "radio_api:api_missing",
            )

        target_kind = RadioKind.WI_FI if kind == "wifi" else RadioKind.BLUETOOTH
        target_state = RadioState.ON if on else RadioState.OFF
        state_word = "on" if on else "off"

        async def _apply() -> tuple[bool, str, str]:
            access = await Radio.request_access_async()
            if access != RadioAccessStatus.ALLOWED:
                return (
                    False,
                    f"{label} radio access denied ({access})",
                    "radio_api:access_denied",
                )
            radios = await Radio.get_radios_async()
            match = next((r for r in radios if r.kind == target_kind), None)
            if match is None:
                return False, f"No {label} radio found", "radio_api:no_radio"

            res = await match.set_state_async(target_state)
            if res != RadioAccessStatus.ALLOWED:
                return (
                    False,
                    f"{label} radio set failed ({res})",
                    "radio_api:set_failed",
                )

            # Always read the radio state back after setting it
            radios_after = await Radio.get_radios_async()
            match_after = next((r for r in radios_after if r.kind == target_kind), None)
            actual = match_after.state if match_after is not None else match.state
            if actual == target_state:
                return True, f"{label} is now {state_word}", "radio_api"
            return (
                False,
                f"{label} state read-back mismatch (expected {state_word}, got {actual})",
                "radio_api:readback_mismatch",
            )

        try:
            try:
                asyncio.get_running_loop()
                in_loop = True
            except RuntimeError:
                in_loop = False

            if not in_loop:
                return asyncio.run(_apply())

            box: list[tuple[bool, str, str]] = []
            err_box: list[Exception] = []

            def _runner() -> None:
                try:
                    box.append(asyncio.run(_apply()))
                except Exception as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_runner, daemon=True)
            t.start()
            t.join(timeout=5.0)
            if err_box:
                return False, f"{label} radio API error: {err_box[0]}", "radio_api:error"
            if box:
                return box[0]
            return False, f"{label} radio API timed out", "radio_api:timeout"
        except Exception as exc:
            return False, f"{label} radio API error: {exc}", "radio_api:error"

    def get_battery_status(self) -> str:
        try:
            bat = psutil.sensors_battery()
            if bat is None:
                return "Desktop / no battery detected"
            state = "charging" if bat.power_plugged else "on battery"
            return f"Battery {int(round(bat.percent))}% ({state})"
        except Exception as exc:
            return f"Battery status unavailable: {exc}"

    def get_wifi_status(self) -> str:
        try:
            res = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            out = res.stdout or ""
            if "There is no wireless interface" in out:
                return "No Wi-Fi adapter detected"
            state_m = re.search(r"^\s*State\s*:\s*(.+)$", out, re.MULTILINE | re.IGNORECASE)
            ssid_m = re.search(r"^\s*SSID\s*:\s*(.+)$", out, re.MULTILINE | re.IGNORECASE)
            state = state_m.group(1).strip() if state_m else "unknown"
            ssid = ssid_m.group(1).strip() if ssid_m else ""
            if state.lower() == "connected" and ssid:
                return f"Wi-Fi is on (connected to {ssid})"
            return f"Wi-Fi state: {state}"
        except Exception as exc:
            return f"Wi-Fi status unavailable: {exc}"


# Exact & fuzzy phrase table: (family, intent, phrase)
_INTENT_PHRASES: list[tuple[str, str, str]] = [
    # Time / Date
    (SystemIntentFamily.TIME_DATE, "time", "what time is it"),
    (SystemIntentFamily.TIME_DATE, "time", "what's the time"),
    (SystemIntentFamily.TIME_DATE, "time", "tell me the time"),
    (SystemIntentFamily.TIME_DATE, "time", "current time"),
    (SystemIntentFamily.TIME_DATE, "date", "what is the date"),
    (SystemIntentFamily.TIME_DATE, "date", "what date is it"),
    (SystemIntentFamily.TIME_DATE, "date", "what's today's date"),
    (SystemIntentFamily.TIME_DATE, "date", "current date"),
    (SystemIntentFamily.TIME_DATE, "day", "what day is it"),
    (SystemIntentFamily.TIME_DATE, "month", "what month is it"),
    # Volume
    (SystemIntentFamily.VOLUME, "volume_up", "volume up"),
    (SystemIntentFamily.VOLUME, "volume_up", "turn up the volume"),
    (SystemIntentFamily.VOLUME, "volume_up", "turn up the music"),
    (SystemIntentFamily.VOLUME, "volume_up", "turn up the sound"),
    (SystemIntentFamily.VOLUME, "volume_up", "increase volume"),
    (SystemIntentFamily.VOLUME, "volume_up", "louder"),
    (SystemIntentFamily.VOLUME, "volume_down", "volume down"),
    (SystemIntentFamily.VOLUME, "volume_down", "turn down the volume"),
    (SystemIntentFamily.VOLUME, "volume_down", "turn down the music"),
    (SystemIntentFamily.VOLUME, "volume_down", "turn down the sound"),
    (SystemIntentFamily.VOLUME, "volume_down", "decrease volume"),
    (SystemIntentFamily.VOLUME, "volume_down", "quieter"),
    (SystemIntentFamily.VOLUME, "mute", "mute"),
    (SystemIntentFamily.VOLUME, "mute", "mute volume"),
    (SystemIntentFamily.VOLUME, "mute", "mute audio"),
    (SystemIntentFamily.VOLUME, "unmute", "unmute"),
    (SystemIntentFamily.VOLUME, "unmute", "unmute volume"),
    # Media
    (SystemIntentFamily.MEDIA, "media_play_pause", "play"),
    (SystemIntentFamily.MEDIA, "media_play_pause", "play music"),
    (SystemIntentFamily.MEDIA, "media_play_pause", "pause"),
    (SystemIntentFamily.MEDIA, "media_play_pause", "pause music"),
    (SystemIntentFamily.MEDIA, "media_play_pause", "play pause"),
    (SystemIntentFamily.MEDIA, "media_play_pause", "resume"),
    (SystemIntentFamily.MEDIA, "media_play_pause", "resume music"),
    (SystemIntentFamily.MEDIA, "media_stop", "stop"),
    (SystemIntentFamily.MEDIA, "media_stop", "stop music"),
    (SystemIntentFamily.MEDIA, "media_next", "next song"),
    (SystemIntentFamily.MEDIA, "media_next", "next track"),
    (SystemIntentFamily.MEDIA, "media_next", "skip"),
    (SystemIntentFamily.MEDIA, "media_next", "skip song"),
    (SystemIntentFamily.MEDIA, "media_prev", "previous song"),
    (SystemIntentFamily.MEDIA, "media_prev", "previous track"),
    # Brightness
    (SystemIntentFamily.BRIGHTNESS, "brightness_up", "brightness up"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_up", "turn up the brightness"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_up", "turn up brightness"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_up", "make it brighter"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_up", "increase brightness"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "brightness down"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "turn down the brightness"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "turn down brightness"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "make it dimmer"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "make it darker"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "dim the screen"),
    (SystemIntentFamily.BRIGHTNESS, "brightness_down", "decrease brightness"),
    # Window management
    (SystemIntentFamily.WINDOW_MANAGEMENT, "minimize", "minimize"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "minimize", "minimize window"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "maximize", "maximize"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "maximize", "maximize window"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "restore", "restore"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "restore", "restore window"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "snap_left", "snap left"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "snap_right", "snap right"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "show_desktop", "show desktop"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "switch_window", "switch window"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "new_tab", "new tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "new_tab", "open new tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "new_tab", "open a new tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "close_tab", "close tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "close_tab", "close this tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "close_tab", "close current tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "close_tab", "close the tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "reopen_tab", "reopen tab"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "refresh", "refresh"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "refresh", "reload"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "go_back", "go back"),
    (SystemIntentFamily.WINDOW_MANAGEMENT, "go_forward", "go forward"),
    # Editing shortcuts
    (SystemIntentFamily.EDITING_SHORTCUTS, "copy", "copy"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "copy", "copy that"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "copy", "copy text"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "paste", "paste"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "paste", "paste text"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "cut", "cut"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "cut", "cut text"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "undo", "undo"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "undo", "undo that"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "redo", "redo"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "redo", "redo that"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "select_all", "select all"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "select_all", "select everything"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "save", "save"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "save", "save file"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "save", "save this"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "find", "find"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "find", "find text"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "backspace", "backspace"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "enter", "hit enter"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "escape", "escape"),
    (SystemIntentFamily.EDITING_SHORTCUTS, "tab_key", "press tab"),
    # Scrolling & Zoom
    (SystemIntentFamily.SCROLLING_ZOOM, "zoom_in", "zoom in"),
    (SystemIntentFamily.SCROLLING_ZOOM, "zoom_out", "zoom out"),
    (SystemIntentFamily.SCROLLING_ZOOM, "zoom_reset", "zoom reset"),
    (SystemIntentFamily.SCROLLING_ZOOM, "zoom_reset", "reset zoom"),
    (SystemIntentFamily.SCROLLING_ZOOM, "page_up", "page up"),
    (SystemIntentFamily.SCROLLING_ZOOM, "page_down", "page down"),
    (SystemIntentFamily.SCROLLING_ZOOM, "go_to_top", "go to top"),
    (SystemIntentFamily.SCROLLING_ZOOM, "go_to_top", "scroll to top"),
    (SystemIntentFamily.SCROLLING_ZOOM, "go_to_bottom", "go to bottom"),
    (SystemIntentFamily.SCROLLING_ZOOM, "go_to_bottom", "scroll to bottom"),
    # Power
    (SystemIntentFamily.POWER, "lock_screen", "lock screen"),
    (SystemIntentFamily.POWER, "lock_screen", "lock computer"),
    (SystemIntentFamily.POWER, "sleep_pc", "sleep computer"),
    (SystemIntentFamily.POWER, "sleep_pc", "put computer to sleep"),
    # Battery & System Status
    (SystemIntentFamily.BATTERY_SYSTEM_STATUS, "battery", "battery level"),
    (SystemIntentFamily.BATTERY_SYSTEM_STATUS, "battery", "battery status"),
    (SystemIntentFamily.BATTERY_SYSTEM_STATUS, "battery", "how much battery"),
    # Wi-Fi / Bluetooth / Airplane mode / Settings navigation
    (SystemIntentFamily.WIFI, "wifi", "is wifi on"),
    (SystemIntentFamily.WIFI, "wifi", "wifi status"),
    (SystemIntentFamily.WIFI, "wifi_on", "turn on wifi"),
    (SystemIntentFamily.WIFI, "wifi_on", "wifi on"),
    (SystemIntentFamily.WIFI, "wifi_on", "enable wifi"),
    (SystemIntentFamily.WIFI, "wifi_off", "turn off wifi"),
    (SystemIntentFamily.WIFI, "wifi_off", "wifi off"),
    (SystemIntentFamily.WIFI, "wifi_off", "disable wifi"),
    (SystemIntentFamily.WIFI, "wifi_settings", "open wifi settings"),
    (SystemIntentFamily.WIFI, "wifi_settings", "wifi settings"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_on", "turn on bluetooth"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_on", "bluetooth on"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_on", "enable bluetooth"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_off", "turn off bluetooth"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_off", "bluetooth off"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_off", "disable bluetooth"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_settings", "open bluetooth settings"),
    (SystemIntentFamily.BLUETOOTH, "bluetooth_settings", "bluetooth settings"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_on", "turn on airplane mode"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_on", "enable airplane mode"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_on", "airplane mode on"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_off", "turn off airplane mode"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_off", "disable airplane mode"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_off", "airplane mode off"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_settings", "open airplane mode settings"),
    (SystemIntentFamily.AIRPLANE_MODE, "airplane_settings", "airplane mode settings"),
    (SystemIntentFamily.SETTINGS_NAVIGATION, "open_settings", "open settings"),
    (SystemIntentFamily.SETTINGS_NAVIGATION, "display_settings", "open display settings"),
    (SystemIntentFamily.SETTINGS_NAVIGATION, "sound_settings", "open sound settings"),
]

_SUGGESTION_EXAMPLES = [
    "what time is it",
    "what date is it",
    "open notepad",
    "type hello world",
    "volume up",
    "volume to 40",
    "mute",
    "pause",
    "next song",
    "turn brightness to 50",
    "click Save",
    "scroll down",
    "new tab",
    "close tab",
    "copy",
    "undo",
]


def suggest_commands(utterance: str, limit: int = 3) -> list[str]:
    """Return nearest 2-3 known commands for helpful 'Didn't understand' feedback."""
    clean = _strip_fillers(utterance)
    if not clean:
        return _SUGGESTION_EXAMPLES[:limit]
    matches = process.extract(
        clean,
        _SUGGESTION_EXAMPLES,
        scorer=fuzz.WRatio,
        processor=utils.default_process,
        limit=limit,
    )
    return [m[0] for m in matches]


class SystemIntentRouter:
    """Two-step Tier 1 router: (A) intent family detection -> (B) strict slot parsing."""

    _RE_BRIGHTNESS_REL = re.compile(
        r"\b(up|down|raise|increase|higher|brighter|lower|decrease|dim|dimmer|darker)\b",
        re.IGNORECASE,
    )
    _RE_VOLUME_REL = re.compile(
        r"\b(up|down|raise|increase|higher|louder|lower|decrease|quieter|softer)\b",
        re.IGNORECASE,
    )
    _RE_SET_VERB = re.compile(
        r"^(?:(?:turn|make|set|put|change|adjust)\s+)?(?:the\s+)?",
        re.IGNORECASE,
    )

    def __init__(self, disabled_intents: list[str] | None = None) -> None:
        self._disabled = {d.strip().lower() for d in (disabled_intents or []) if d.strip()}

    def _is_disabled(self, intent_or_family: str) -> bool:
        return intent_or_family.lower() in self._disabled

    def _detect_family(self, low: str) -> str | None:
        if any(w in low for w in ("brightness", "dim the screen", "dim screen", "brighter", "dimmer", "darker")):
            return SystemIntentFamily.BRIGHTNESS
        if any(w in low for w in ("volume", "mute", "unmute", "louder", "quieter")):
            return SystemIntentFamily.VOLUME
        if any(w in low for w in ("airplane mode", "flight mode")):
            return SystemIntentFamily.AIRPLANE_MODE
        if "bluetooth" in low:
            return SystemIntentFamily.BLUETOOTH
        if "wi-fi" in low or "wifi" in low:
            return SystemIntentFamily.WIFI
        if "battery" in low:
            return SystemIntentFamily.BATTERY_SYSTEM_STATUS
        return None

    def _parse_level_family(self, family: str, clean: str) -> SystemIntentMatch:
        """Step B for brightness / volume families: parse absolute or relative slot."""
        low = clean.lower()

        # Mute/unmute inside volume family
        if family == SystemIntentFamily.VOLUME:
            if re.search(r"\bunmute\b", low):
                return SystemIntentMatch(intent="unmute", family=family)
            if re.search(r"\bmute\b", low):
                return SystemIntentMatch(intent="mute", family=family)

        # Strip leading action verbs + family noun to inspect the slot expression
        noun = "brightness" if family == SystemIntentFamily.BRIGHTNESS else "volume"
        remainder = re.sub(
            rf"^(?:(?:turn|make|set|put|change|adjust)\s+)?(?:the\s+|it\s+)?{noun}\b",
            "",
            low,
            flags=re.IGNORECASE,
        ).strip()
        remainder_no_to = re.sub(r"^(?:to|at|as|by)\b\s*", "", remainder).strip()

        # Check relative phrasing: "brightness down by 20", "lower the brightness a bit", "turn up the brightness"
        rel_re = (
            self._RE_BRIGHTNESS_REL
            if family == SystemIntentFamily.BRIGHTNESS
            else self._RE_VOLUME_REL
        )
        rel_m = rel_re.search(low)

        # Explicit "to <val>" (e.g., "turn brightness to 0%", "set brightness to banana") overrides relative words
        explicit_to = re.search(r"\bto\s+(.+)$", low)
        if explicit_to and not re.search(r"\b(?:up|down|higher|lower)\s+to\b", low):
            slot_val = parse_number_slot(explicit_to.group(1))
            if slot_val is not None:
                return SystemIntentMatch(
                    intent=f"{family}_set", slot_value=slot_val, family=family
                )
            return SystemIntentMatch(
                intent=f"{family}_set",
                family=family,
                status="needs_slot",
                follow_up_prompt=f"What {family} level, 0 to 100?",
                error_message=f"I understood {family} but not the value",
            )

        if rel_m is not None:
            word = rel_m.group(1).lower()
            is_up = word in ("up", "raise", "increase", "higher", "brighter", "louder")
            intent_name = f"{family}_{'up' if is_up else 'down'}"
            # Check for explicit delta ("by 20", "up 10 percent", "a bit", "a lot")
            delta = parse_number_slot(remainder_no_to, allow_semantic=True)
            if delta is None:
                # Also look after the direction keyword (e.g. "lower the brightness by 20")
                after_rel = low[rel_m.end() :]
                delta = parse_number_slot(after_rel, allow_semantic=True)
            if delta is not None and delta > 0:
                return SystemIntentMatch(
                    intent=intent_name, slot_value=delta, family=family
                )
            return SystemIntentMatch(intent=intent_name, slot_value=None, family=family)

        # Direct level without "to": "brightness zero", "brightness 100", "minimum brightness", "max brightness"
        slot_val = parse_number_slot(low, allow_semantic=True)
        if slot_val is not None:
            return SystemIntentMatch(
                intent=f"{family}_set", slot_value=slot_val, family=family
            )

        # Family detected (e.g. "set brightness to banana" or just "brightness"), slot missing/unparsable!
        return SystemIntentMatch(
            intent=f"{family}_set",
            family=family,
            status="needs_slot",
            follow_up_prompt=f"What {family} level, 0 to 100?",
            error_message=f"I understood {family} but not the value",
        )

    def resolve_follow_up(self, family: str, utterance: str) -> SystemIntentMatch:
        """Parse a spoken follow-up answer (e.g. '50' or 'zero') for a pending family."""
        clean = _strip_fillers(utterance)
        val = parse_number_slot(clean, allow_semantic=True)
        if val is None:
            return SystemIntentMatch(
                intent=f"{family}_set",
                family=family,
                status="needs_slot",
                follow_up_prompt=f"What {family} level, 0 to 100?",
                error_message=f"I understood {family} but not the value",
            )
        return SystemIntentMatch(
            intent=f"{family}_set", slot_value=val, family=family, status="matched"
        )

    def route(self, utterance: str) -> SystemIntentMatch:
        """Full two-step routing returning matched, needs_slot, disabled, or none."""
        clean = _strip_fillers(utterance)
        if not clean:
            return SystemIntentMatch(intent="", status="none")

        low = clean.lower()

        confirm_intents = {"lock_screen", "sleep_pc", "wifi_off", "airplane_off"}

        # 1. Exact phrase match (checked first so 'close tab', 'open a new tab', 'open wifi settings' work)
        for family, intent, phrase in _INTENT_PHRASES:
            if low == phrase:
                if self._is_disabled(intent) or self._is_disabled(family):
                    return SystemIntentMatch(intent=intent, family=family, status="disabled")
                return SystemIntentMatch(
                    intent=intent,
                    family=family,
                    requires_confirmation=(intent in confirm_intents),
                    status="matched",
                )

        # Defer app-scoped commands ("copy in notepad") and UI-verb commands ("open notepad", "click Save")
        if low.startswith(_UI_COMMAND_PREFIXES) or any(
            p in low for p in (" in ", " inside ", " on ", " within ")
        ):
            return SystemIntentMatch(intent="", status="none")

        # 2. Step A: Family detection for parameterized/system families
        family = self._detect_family(low)
        if family is not None:
            if self._is_disabled(family):
                return SystemIntentMatch(intent=family, family=family, status="disabled")

            if family in (SystemIntentFamily.BRIGHTNESS, SystemIntentFamily.VOLUME):
                res = self._parse_level_family(family, clean)
                if self._is_disabled(res.intent):
                    return SystemIntentMatch(
                        intent=res.intent, family=family, status="disabled"
                    )
                return res

            if family in (
                SystemIntentFamily.WIFI,
                SystemIntentFamily.BLUETOOTH,
                SystemIntentFamily.AIRPLANE_MODE,
            ):
                prefix = (
                    "wifi"
                    if family == SystemIntentFamily.WIFI
                    else ("bluetooth" if family == SystemIntentFamily.BLUETOOTH else "airplane")
                )
                if "setting" in low:
                    return SystemIntentMatch(
                        intent=f"{prefix}_settings", family=family, status="matched"
                    )
                if family == SystemIntentFamily.WIFI and any(
                    k in low for k in ("status", "connected", "is wifi", "check")
                ):
                    return SystemIntentMatch(intent="wifi", family=family, status="matched")
                if re.search(r"\b(off|disable|disconnect)\b", low):
                    return SystemIntentMatch(
                        intent=f"{prefix}_off",
                        family=family,
                        requires_confirmation=(prefix != "bluetooth"),
                        status="matched",
                    )
                if re.search(r"\b(on|enable|connect)\b", low):
                    return SystemIntentMatch(
                        intent=f"{prefix}_on",
                        family=family,
                        requires_confirmation=False,
                        status="matched",
                    )
                return SystemIntentMatch(
                    intent=f"{prefix}_settings", family=family, status="matched"
                )

            if family == SystemIntentFamily.BATTERY_SYSTEM_STATUS:
                return SystemIntentMatch(intent="battery", family=family, status="matched")

        # 3. Fuzzy match against multi-word phrase table (token_set_ratio >= 85)
        #    Single-word phrases (e.g. "find", "save") match via exact match only so they
        #    never hijack longer commands like "find the quarterly report".
        multi_word = [(i, fam, intent, p) for i, (fam, intent, p) in enumerate(_INTENT_PHRASES) if len(p.split()) >= 2]
        phrases = [p for _, _, _, p in multi_word]
        best = process.extractOne(
            low,
            phrases,
            scorer=fuzz.token_set_ratio,
            processor=utils.default_process,
            score_cutoff=85.0,
        )
        if best is not None:
            matched_phrase, score, idx = best
            if len(low.split()) <= len(matched_phrase.split()) + 3:
                _, family, intent, _ = multi_word[idx]
                prefix = intent.split("_", 1)[0]
                if (
                    self._is_disabled(intent)
                    or self._is_disabled(prefix)
                    or self._is_disabled(family)
                ):
                    return SystemIntentMatch(intent=intent, family=family, status="disabled")
                return SystemIntentMatch(
                    intent=intent,
                    family=family,
                    requires_confirmation=(intent in confirm_intents),
                    confidence=float(score),
                    status="matched",
                )

        return SystemIntentMatch(intent="", status="none")

    def match(self, utterance: str) -> SystemIntentMatch | None:
        """Backward-compatible match returning SystemIntentMatch only when fully matched."""
        res = self.route(utterance)
        if res.status == "matched":
            return res
        return None


_LOGGER = logging.getLogger("paraglide.system_intents")


class SystemIntentExecutor:
    """Executes SystemIntentMatch through SafetyGuard (kill switch, rate guard, log)."""

    def __init__(
        self,
        backend: SystemControlBackend | None = None,
        safety: SafetyGuard | None = None,
        volume_step: int = 10,
        brightness_step: int = 10,
        speak_replies: bool = False,
        ui_backend: Any = None,
        tree_cache: Any = None,
    ) -> None:
        self._backend = backend or WindowsSystemBackend()
        self._safety = safety or SafetyGuard()
        self._volume_step = volume_step
        self._brightness_step = brightness_step
        self._speak_replies = speak_replies
        self._ui_backend = ui_backend
        self._tree_cache = tree_cache

    def _speak(self, text: str) -> None:
        if not self._speak_replies or not text:
            return
        try:
            import pyttsx3

            eng = pyttsx3.init()
            eng.say(text)
            eng.runAndWait()
        except Exception:
            pass

    def execute(
        self,
        intent_match: SystemIntentMatch,
        confirm_cb: ConfirmationCallback | None = None,
    ) -> tuple[ActionResult, str]:
        """Execute a system intent. Returns (ActionResult, display_message)."""
        t0 = time.perf_counter()
        act = Action(
            type="hotkey",
            value=f"system:{intent_match.intent}"
            + (f":{intent_match.slot_value}" if intent_match.slot_value is not None else ""),
        )

        if self._safety.kill_switch.is_aborted():
            res = ActionResult(
                success=False,
                method_used="aborted",
                error="Aborted by global kill switch",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self._safety.record_log(act, res, window_title="(system)")
            return res, "Aborted"

        if intent_match.requires_confirmation:
            t_c = time.perf_counter()
            approved = (
                bool(confirm_cb(act, None, None, f"Confirm system action: {intent_match.intent}"))
                if confirm_cb is not None
                else False
            )
            t0 += time.perf_counter() - t_c
            if not approved:
                res = ActionResult(
                    success=False,
                    method_used="unconfirmed",
                    error="Confirmation required and not granted",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
                self._safety.record_log(act, res, window_title="(system)")
                return res, "Cancelled"

        if not self._safety.wait_for_rate_limit():
            res = ActionResult(
                success=False,
                method_used="aborted",
                error="Aborted by global kill switch",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self._safety.record_log(act, res, window_title="(system)")
            return res, "Aborted"

        path_tag = ""
        ok, msg, path_tag = self._run_intent_with_path(intent_match)
        method_used = f"system:{intent_match.intent}" + (f":{path_tag}" if path_tag else "")
        res = ActionResult(
            success=ok,
            method_used=method_used,
            error=None if ok else msg,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            foreground_window_title="(system)",
            verified=ok,
        )
        self._safety.record_log(act, res, window_title="(system)")
        if ok:
            self._speak(msg)
        return res, msg

    def _toggle_radio_via_ui(
        self, kind: str, on: bool, api_reason: str
    ) -> tuple[bool, str, str]:
        """Fallback UI route: open Quick Settings / Settings, find toggle, flip & read back."""
        labels = {"wifi": "Wi-Fi", "bluetooth": "Bluetooth", "airplane_mode": "Airplane mode"}
        uris = {
            "wifi": "ms-settings:network-wifi",
            "bluetooth": "ms-settings:bluetooth",
            "airplane_mode": "ms-settings:network-airplanemode",
        }
        queries = {"wifi": "Wi-Fi", "bluetooth": "Bluetooth", "airplane_mode": "Airplane mode"}
        label = labels.get(kind, kind)
        expected_state = "on" if on else "off"

        if self._ui_backend is None:
            _LOGGER.warning("Radio UI fallback skipped (%s): no UI backend", api_reason)
            return False, f"{api_reason}; UI fallback unavailable", "ui_fallback:no_ui_backend"

        # 1. Open Quick Settings (win+a) or Settings page
        opened = False
        open_uri = getattr(self._backend, "open_settings_uri", None)
        if callable(open_uri) and kind in uris:
            opened, _ = open_uri(uris[kind])
        if not opened:
            try:
                self._backend.send_desktop_hotkey("win+a")
                opened = True
            except Exception:
                opened = False

        if not opened:
            _LOGGER.warning("Radio UI fallback failed to open Settings/Quick Settings (%s)", api_reason)
            return (
                False,
                f"{api_reason}; could not open Settings or Quick Settings",
                "ui_fallback:open_failed",
            )

        time.sleep(0.5)

        # 2. Find toggle via GlobalElementSearch (never treat navigation alone as success)
        from paraglide.tree.cache import TreeCache
        from paraglide.tree.search import GlobalElementSearch

        cache = self._tree_cache if self._tree_cache is not None else TreeCache(self._ui_backend)
        try:
            cache.refresh_full()
        except Exception:
            pass

        search = GlobalElementSearch(self._ui_backend, cache)
        matches, _ = search.find_element(queries.get(kind, label), scope="all", limit=5)

        target_el = None
        for m in matches:
            el = m.element
            if "Toggle" in el.patterns or el.toggle_state is not None:
                target_el = el
                break
        if target_el is None and matches:
            target_el = matches[0].element

        if target_el is None:
            _LOGGER.warning("Radio UI fallback found no toggle for %s (%s)", label, api_reason)
            return (
                False,
                f"{api_reason}; UI fallback found no {label} toggle",
                "ui_fallback:toggle_not_found",
            )

        # Already in desired state? Verify via read-back
        if target_el.toggle_state is not None and target_el.toggle_state.lower() == expected_state:
            _LOGGER.info("Radio %s already %s via ui_fallback", kind, expected_state)
            return True, f"{label} is now {expected_state}", "ui_fallback"

        # 3. Toggle & verify read-back
        t_res = self._ui_backend.toggle_and_verify(
            target_el.runtime_id,
            window_handle=target_el.window_handle or 0,
        )
        if len(t_res) == 4:
            ok, method, _new_state, err = t_res
        else:
            ok, method, err = t_res
        if not ok:
            _LOGGER.warning("Radio UI fallback toggle failed for %s: %s (%s)", label, err, method)
            return (
                False,
                f"{api_reason}; UI fallback toggle failed ({err or method})",
                f"ui_fallback:{method or 'unverified'}",
            )

        time.sleep(0.15)
        fresh = self._ui_backend.read_element_by_runtime_id(
            target_el.runtime_id, window_handle=target_el.window_handle
        )
        if fresh is not None and fresh.toggle_state is not None:
            if fresh.toggle_state.lower() != expected_state:
                _LOGGER.warning(
                    "Radio UI fallback read-back mismatch for %s: expected=%s got=%s",
                    label,
                    expected_state,
                    fresh.toggle_state,
                )
                return (
                    False,
                    f"{api_reason}; {label} state read-back mismatch (got {fresh.toggle_state})",
                    "ui_fallback:readback_mismatch",
                )

        _LOGGER.info("Radio %s set to %s via ui_fallback", kind, expected_state)
        return True, f"{label} is now {expected_state}", "ui_fallback"

    def _execute_radio(self, kind: str, on: bool) -> tuple[bool, str, str]:
        set_fn = getattr(self._backend, "set_radio_state", None)
        if callable(set_fn):
            ok, msg, path = set_fn(kind, on)
            if ok:
                _LOGGER.info("Radio %s set to %s via %s", kind, "on" if on else "off", path)
                return True, msg, path
            _LOGGER.warning("Radio API failed for %s (%s): %s; trying UI fallback", kind, path, msg)
            return self._toggle_radio_via_ui(kind, on, msg)
        return self._toggle_radio_via_ui(kind, on, "Radio API not available on backend")

    def _run_intent(self, m: SystemIntentMatch) -> tuple[bool, str]:
        ok, msg, _ = self._run_intent_with_path(m)
        return ok, msg

    def _run_intent_with_path(self, m: SystemIntentMatch) -> tuple[bool, str, str]:
        i = m.intent
        if i == "wifi_on":
            return self._execute_radio("wifi", True)
        if i == "wifi_off":
            return self._execute_radio("wifi", False)
        if i == "bluetooth_on":
            return self._execute_radio("bluetooth", True)
        if i == "bluetooth_off":
            return self._execute_radio("bluetooth", False)
        if i == "airplane_on":
            return self._execute_radio("airplane_mode", True)
        if i == "airplane_off":
            return self._execute_radio("airplane_mode", False)

        if i == "time":
            return True, self._backend.get_time_str(), ""
        if i == "date":
            return True, self._backend.get_date_str(), ""
        if i == "day":
            return True, self._backend.get_day_str(), ""
        if i == "month":
            return True, self._backend.get_month_str(), ""
        if i == "volume_up":
            step = m.slot_value if m.slot_value is not None else self._volume_step
            ok, msg = self._backend.change_volume(step)
            return ok, msg, ""
        if i == "volume_down":
            step = m.slot_value if m.slot_value is not None else self._volume_step
            ok, msg = self._backend.change_volume(-step)
            return ok, msg, ""
        if i == "volume_set":
            ok, msg = self._backend.set_volume(m.slot_value if m.slot_value is not None else 50)
            return ok, msg, ""
        if i == "mute":
            ok, msg = self._backend.set_mute(True)
            return ok, msg, ""
        if i == "unmute":
            ok, msg = self._backend.set_mute(False)
            return ok, msg, ""
        if i == "media_play_pause":
            ok = self._backend.send_media_key(VK_MEDIA_PLAY_PAUSE)
            return ok, ("Play/Pause" if ok else "Media key failed"), ""
        if i == "media_stop":
            ok = self._backend.send_media_key(VK_MEDIA_STOP)
            return ok, ("Stopped media" if ok else "Media key failed"), ""
        if i == "media_next":
            ok = self._backend.send_media_key(VK_MEDIA_NEXT_TRACK)
            return ok, ("Next track" if ok else "Media key failed"), ""
        if i == "media_prev":
            ok = self._backend.send_media_key(VK_MEDIA_PREV_TRACK)
            return ok, ("Previous track" if ok else "Media key failed"), ""
        if i == "brightness_up":
            step = m.slot_value if m.slot_value is not None else self._brightness_step
            ok, msg = self._backend.change_brightness(step)
            return ok, msg, ""
        if i == "brightness_down":
            step = m.slot_value if m.slot_value is not None else self._brightness_step
            ok, msg = self._backend.change_brightness(-step)
            return ok, msg, ""
        if i == "brightness_set":
            level = m.slot_value if m.slot_value is not None else 50
            ok, msg = self._backend.set_brightness(level)
            if ok and level == 0 and "restore" not in msg.lower():
                msg = "Brightness 0%, say 'brightness 50' to restore"
            return ok, msg, ""
        if i == "battery":
            return True, self._backend.get_battery_status(), ""
        if i == "wifi":
            return True, self._backend.get_wifi_status(), ""
        if i == "lock_screen":
            ok = self._backend.lock_screen()
            return ok, ("Locked screen" if ok else "Lock screen failed"), ""
        if i == "sleep_pc":
            sleep_fn = getattr(self._backend, "sleep_pc", None)
            if callable(sleep_fn):
                ok = bool(sleep_fn())
                return ok, ("Sleeping..." if ok else "Sleep failed"), ""
            return False, "Sleep not supported on this backend", ""

        settings_uris = {
            "wifi_settings": "ms-settings:network-wifi",
            "bluetooth_settings": "ms-settings:bluetooth",
            "airplane_settings": "ms-settings:network-airplanemode",
            "open_settings": "ms-settings:",
            "display_settings": "ms-settings:display",
            "sound_settings": "ms-settings:sound",
        }
        if i in settings_uris:
            open_uri = getattr(self._backend, "open_settings_uri", None)
            if callable(open_uri):
                ok, msg = open_uri(settings_uris[i])
                return ok, msg, ""
            return True, f"Opened {settings_uris[i]}", ""

        hotkey_map = {
            "minimize": "win+down",
            "maximize": "win+up",
            "restore": "win+down",
            "snap_left": "win+left",
            "snap_right": "win+right",
            "show_desktop": "win+d",
            "switch_window": "alt+tab",
            "new_tab": "ctrl+t",
            "close_tab": "ctrl+w",
            "reopen_tab": "ctrl+shift+t",
            "refresh": "f5",
            "go_back": "alt+left",
            "go_forward": "alt+right",
            "copy": "ctrl+c",
            "paste": "ctrl+v",
            "cut": "ctrl+x",
            "undo": "ctrl+z",
            "redo": "ctrl+y",
            "select_all": "ctrl+a",
            "save": "ctrl+s",
            "find": "ctrl+f",
            "backspace": "backspace",
            "enter": "enter",
            "escape": "esc",
            "tab_key": "tab",
            "zoom_in": "ctrl+plus",
            "zoom_out": "ctrl+minus",
            "zoom_reset": "ctrl+0",
            "page_up": "page_up",
            "page_down": "page_down",
            "go_to_top": "ctrl+home",
            "go_to_bottom": "ctrl+end",
        }
        if i in hotkey_map:
            self._backend.send_desktop_hotkey(hotkey_map[i])
            return True, f"{i.replace('_', ' ').title()}", ""

        return False, f"Unknown system intent: {i}", ""
