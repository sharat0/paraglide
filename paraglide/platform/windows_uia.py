"""Windows UI Automation (UIA) backend implementation.

Uses `uiautomation` and `comtypes` to:
- Query the foreground window and its interactable UIA elements efficiently.
- Subscribe to UIA focus, window opened, structure changed, and property changed events
  on a dedicated background thread with its own COM apartment and message pump.
- Never read or store text field contents/values for privacy.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import comtypes
import comtypes.client
import psutil
import uiautomation as auto
from pynput import keyboard as pynput_kb
from pynput import mouse as pynput_mouse
from uiautomation import uiautomation as uia_mod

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

# Ensure UIAutomationClient type library is generated and imported
comtypes.client.GetModule("UIAutomationCore.dll")
import comtypes.gen.UIAutomationClient as UIAClient  # noqa: E402

_CONTROL_TYPE_TO_ROLE: dict[int, InteractableRole] = {
    auto.ControlType.ButtonControl: InteractableRole.BUTTON,
    auto.ControlType.HyperlinkControl: InteractableRole.LINK,
    auto.ControlType.MenuItemControl: InteractableRole.MENU_ITEM,
    auto.ControlType.TabItemControl: InteractableRole.TAB,
    auto.ControlType.EditControl: InteractableRole.TEXT_FIELD,
    auto.ControlType.CheckBoxControl: InteractableRole.CHECKBOX,
    auto.ControlType.ListItemControl: InteractableRole.LIST_ITEM,
    auto.ControlType.ComboBoxControl: InteractableRole.COMBO_BOX,
}

_PATTERN_PROPS: list[tuple[int, str]] = [
    (UIAClient.UIA_IsInvokePatternAvailablePropertyId, "Invoke"),
    (UIAClient.UIA_IsValuePatternAvailablePropertyId, "Value"),
    (UIAClient.UIA_IsRangeValuePatternAvailablePropertyId, "RangeValue"),
    (UIAClient.UIA_IsSelectionItemPatternAvailablePropertyId, "SelectionItem"),
    (UIAClient.UIA_IsExpandCollapsePatternAvailablePropertyId, "ExpandCollapse"),
    (UIAClient.UIA_IsScrollPatternAvailablePropertyId, "Scroll"),
    (UIAClient.UIA_IsScrollItemPatternAvailablePropertyId, "ScrollItem"),
    (UIAClient.UIA_IsTogglePatternAvailablePropertyId, "Toggle"),
    (UIAClient.UIA_IsWindowPatternAvailablePropertyId, "Window"),
    (UIAClient.UIA_IsItemContainerPatternAvailablePropertyId, "ItemContainer"),
    (UIAClient.UIA_IsVirtualizedItemPatternAvailablePropertyId, "VirtualizedItem"),
    (UIAClient.UIA_IsLegacyIAccessiblePatternAvailablePropertyId, "LegacyIAccessible"),
    (UIAClient.UIA_IsDockPatternAvailablePropertyId, "Dock"),
    (UIAClient.UIA_IsTransformPatternAvailablePropertyId, "Transform"),
]

_TOGGLE_STATE_MAP = {0: "off", 1: "on", 2: "indeterminate"}


def _get_uia_client() -> Any:
    return uia_mod._AutomationClient.instance().IUIAutomation


def _safe_runtime_id(element: Any) -> tuple[int, ...]:
    try:
        rid = element.GetRuntimeId()
        if rid:
            return tuple(int(x) for x in rid)
    except Exception:
        pass
    return ()


def _get_process_name(pid: int) -> str:
    if pid <= 0:
        return ""
    try:
        return psutil.Process(pid).name()
    except Exception:
        return ""


def _build_interactable_condition(uia: Any) -> Any:
    conditions = [
        uia.CreatePropertyCondition(UIAClient.UIA_ControlTypePropertyId, ct_id)
        for ct_id in _CONTROL_TYPE_TO_ROLE
    ]
    return uia.CreateOrConditionFromArray(conditions)


def _build_cache_request(uia: Any) -> Any:
    req = uia.CreateCacheRequest()
    for prop_id in (
        UIAClient.UIA_ControlTypePropertyId,
        UIAClient.UIA_NamePropertyId,
        UIAClient.UIA_AutomationIdPropertyId,
        UIAClient.UIA_HelpTextPropertyId,
        UIAClient.UIA_LocalizedControlTypePropertyId,
        UIAClient.UIA_BoundingRectanglePropertyId,
        UIAClient.UIA_IsEnabledPropertyId,
        UIAClient.UIA_HasKeyboardFocusPropertyId,
        UIAClient.UIA_IsOffscreenPropertyId,
        UIAClient.UIA_IsPasswordPropertyId,
        UIAClient.UIA_RuntimeIdPropertyId,
        UIAClient.UIA_ToggleToggleStatePropertyId,
    ):
        req.AddProperty(prop_id)
    for pattern_prop_id, _ in _PATTERN_PROPS:
        req.AddProperty(pattern_prop_id)
    return req


def _element_from_cached_uia(el: Any, parent_rid: tuple[int, ...] | None = None) -> UIElement | None:
    """Convert a cached IUIAutomationElement into a UIElement without reading text values."""
    try:
        ct = int(el.CachedControlType)
        role = _CONTROL_TYPE_TO_ROLE.get(ct)
        if role is None:
            return None

        rid = tuple(int(x) for x in (el.GetRuntimeId() or ()))
        name = str(el.CachedName or "")
        automation_id = str(el.CachedAutomationId or "")
        help_text = str(el.CachedHelpText or "")
        localized_ct = str(el.CachedLocalizedControlType or "")
        enabled = bool(el.CachedIsEnabled)
        focused = bool(el.CachedHasKeyboardFocus)
        is_offscreen = bool(el.CachedIsOffscreen)
        is_password = bool(el.CachedIsPassword)

        br = el.CachedBoundingRectangle
        rect = Rect(
            left=int(br.left),
            top=int(br.top),
            right=int(br.right),
            bottom=int(br.bottom),
        )
        visible = (not is_offscreen) and rect.is_visible_bounds

        patterns: list[str] = []
        for prop_id, pname in _PATTERN_PROPS:
            try:
                if el.GetCachedPropertyValue(prop_id):
                    patterns.append(pname)
            except Exception:
                pass

        toggle_state: str | None = None
        if "Toggle" in patterns:
            try:
                raw_ts = el.GetCachedPropertyValue(UIAClient.UIA_ToggleToggleStatePropertyId)
                if raw_ts is not None:
                    toggle_state = _TOGGLE_STATE_MAP.get(int(raw_ts))
            except Exception:
                pass

        return UIElement(
            id=0,
            runtime_id=rid,
            role=role,
            name=name,
            automation_id=automation_id,
            rect=rect,
            enabled=enabled,
            patterns=patterns,
            focused=focused,
            visible=visible,
            is_password=is_password,
            parent_runtime_id=parent_rid,
            help_text=help_text,
            localized_control_type=localized_ct,
            toggle_state=toggle_state,
        )
    except Exception:
        return None


def _element_from_live_uia(el: Any) -> UIElement | None:
    """Convert a live IUIAutomationElement into a UIElement (used for single-element updates)."""
    try:
        ct = int(el.CurrentControlType)
        role = _CONTROL_TYPE_TO_ROLE.get(ct)
        if role is None:
            return None

        rid = _safe_runtime_id(el)
        name = str(el.CurrentName or "")
        automation_id = str(el.CurrentAutomationId or "")
        enabled = bool(el.CurrentIsEnabled)
        focused = bool(el.CurrentHasKeyboardFocus)
        is_offscreen = bool(el.CurrentIsOffscreen)
        is_password = bool(el.CurrentIsPassword)

        br = el.CurrentBoundingRectangle
        rect = Rect(
            left=int(br.left),
            top=int(br.top),
            right=int(br.right),
            bottom=int(br.bottom),
        )
        visible = (not is_offscreen) and rect.is_visible_bounds

        patterns: list[str] = []
        for prop_id, pname in _PATTERN_PROPS:
            try:
                if el.GetCurrentPropertyValue(prop_id):
                    patterns.append(pname)
            except Exception:
                pass

        return UIElement(
            id=0,
            runtime_id=rid,
            role=role,
            name=name,
            automation_id=automation_id,
            rect=rect,
            enabled=enabled,
            patterns=patterns,
            focused=focused,
            visible=visible,
            is_password=is_password,
        )
    except Exception:
        return None


class _FocusHandler(comtypes.COMObject):
    _com_interfaces_ = [UIAClient.IUIAutomationFocusChangedEventHandler]

    def __init__(self, callback: EventCallback) -> None:
        super().__init__()
        self._callback = callback

    def HandleFocusChangedEvent(self, sender: Any) -> int:
        rid = _safe_runtime_id(sender)
        try:
            hwnd = int(sender.CurrentNativeWindowHandle or 0)
        except Exception:
            hwnd = 0
        self._callback(
            TreeEvent(
                event_type=TreeEventType.FOCUS_CHANGED,
                window_handle=hwnd or None,
                element_runtime_id=rid or None,
            )
        )
        return 0


class _WindowOpenedHandler(comtypes.COMObject):
    _com_interfaces_ = [UIAClient.IUIAutomationEventHandler]

    def __init__(self, callback: EventCallback) -> None:
        super().__init__()
        self._callback = callback

    def HandleAutomationEvent(self, sender: Any, event_id: int) -> int:
        try:
            hwnd = int(sender.CurrentNativeWindowHandle or 0)
        except Exception:
            hwnd = 0
        self._callback(
            TreeEvent(
                event_type=TreeEventType.WINDOW_OPENED,
                window_handle=hwnd or None,
                element_runtime_id=_safe_runtime_id(sender) or None,
            )
        )
        return 0


class _StructureHandler(comtypes.COMObject):
    _com_interfaces_ = [UIAClient.IUIAutomationStructureChangedEventHandler]

    def __init__(self, callback: EventCallback) -> None:
        super().__init__()
        self._callback = callback

    def HandleStructureChangedEvent(
        self, sender: Any, change_type: int, runtime_id: Any
    ) -> int:
        rid = tuple(int(x) for x in runtime_id) if runtime_id else _safe_runtime_id(sender)
        self._callback(
            TreeEvent(
                event_type=TreeEventType.STRUCTURE_CHANGED,
                element_runtime_id=rid or None,
            )
        )
        return 0


class _PropertyHandler(comtypes.COMObject):
    _com_interfaces_ = [UIAClient.IUIAutomationPropertyChangedEventHandler]

    def __init__(self, callback: EventCallback) -> None:
        super().__init__()
        self._callback = callback

    def HandlePropertyChangedEvent(
        self, sender: Any, property_id: int, new_value: Any
    ) -> int:
        prop_name = {
            UIAClient.UIA_NamePropertyId: "name",
            UIAClient.UIA_IsEnabledPropertyId: "enabled",
            UIAClient.UIA_IsOffscreenPropertyId: "visible",
        }.get(int(property_id), str(property_id))
        self._callback(
            TreeEvent(
                event_type=TreeEventType.PROPERTY_CHANGED,
                element_runtime_id=_safe_runtime_id(sender) or None,
                property_name=prop_name,
            )
        )
        return 0


class WindowsUIABackend(AccessibilityBackend):
    """Windows UI Automation backend using `uiautomation` and `comtypes`."""

    def __init__(self) -> None:
        self._event_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._handlers_ready = threading.Event()
        self._lock = threading.Lock()
        self._handlers_keepalive: list[Any] = []

    def get_foreground_window(self) -> WindowInfo | None:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return None
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                el = uia.ElementFromHandle(hwnd)
                if not el:
                    return None
                title = str(el.CurrentName or "")
                pid = int(el.CurrentProcessId or 0)
                br = el.CurrentBoundingRectangle
                rect = Rect(int(br.left), int(br.top), int(br.right), int(br.bottom))
                return WindowInfo(
                    handle=int(hwnd),
                    title=title,
                    process_name=_get_process_name(pid),
                    pid=pid,
                    rect=rect,
                )
            except Exception:
                return None

    def scan_foreground_elements(self, window_handle: int | None = None) -> list[UIElement]:
        hwnd = window_handle or ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return []
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(hwnd)
                if not root:
                    return []
                cond = _build_interactable_condition(uia)
                cache_req = _build_cache_request(uia)
                arr = root.FindAllBuildCache(UIAClient.TreeScope_Descendants, cond, cache_req)
                if not arr:
                    return []
                elements: list[UIElement] = []
                length = int(arr.Length)
                for i in range(length):
                    el = arr.GetElement(i)
                    parsed = _element_from_cached_uia(el)
                    if parsed is not None:
                        elements.append(parsed)
                return elements
            except Exception:
                return []

    def read_element_by_runtime_id(
        self, runtime_id: tuple[int, ...], window_handle: int | None = None
    ) -> UIElement | None:
        if not runtime_id:
            return None
        hwnd = window_handle or ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return None
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(hwnd)
                if not root:
                    return None
                cond = uia.CreatePropertyCondition(
                    UIAClient.UIA_RuntimeIdPropertyId, list(runtime_id)
                )
                el = root.FindFirst(UIAClient.TreeScope_Descendants, cond)
                if not el:
                    return None
                return _element_from_live_uia(el)
            except Exception:
                return None

    def get_focused_runtime_id(self) -> tuple[int, ...] | None:
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                focused = uia.GetFocusedElement()
                if not focused:
                    return None
                rid = _safe_runtime_id(focused)
                return rid or None
            except Exception:
                return None

    def list_windows(self) -> list[WindowInfo]:
        windows: list[WindowInfo] = []
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.GetRootElement()
                cond = uia.CreatePropertyCondition(
                    UIAClient.UIA_ControlTypePropertyId, auto.ControlType.WindowControl
                )
                arr = root.FindAll(UIAClient.TreeScope_Children, cond)
                if not arr:
                    return windows
                for i in range(int(arr.Length)):
                    w = arr.GetElement(i)
                    try:
                        if bool(w.CurrentIsOffscreen):
                            continue
                        title = str(w.CurrentName or "").strip()
                        if not title:
                            continue
                        hwnd = int(w.CurrentNativeWindowHandle or 0)
                        pid = int(w.CurrentProcessId or 0)
                        br = w.CurrentBoundingRectangle
                        rect = Rect(int(br.left), int(br.top), int(br.right), int(br.bottom))
                        windows.append(
                            WindowInfo(
                                handle=hwnd,
                                title=title,
                                process_name=_get_process_name(pid),
                                pid=pid,
                                rect=rect,
                            )
                        )
                    except Exception:
                        continue
            except Exception:
                pass
        return windows

    def subscribe_events(self, callback: EventCallback) -> None:
        with self._lock:
            if self._event_thread and self._event_thread.is_alive():
                return
            self._stop_event.clear()
            self._handlers_ready.clear()
            self._event_thread = threading.Thread(
                target=self._run_event_loop,
                args=(callback,),
                name="paraglide-uia-events",
                daemon=True,
            )
            self._event_thread.start()
        self._handlers_ready.wait(timeout=2.0)

    def unsubscribe_events(self) -> None:
        self._stop_event.set()
        if self._event_thread and self._event_thread.is_alive():
            self._event_thread.join(timeout=2.0)
        self._event_thread = None

    def _run_event_loop(self, callback: EventCallback) -> None:
        with auto.UIAutomationInitializerInThread():
            uia = _get_uia_client()
            root = uia.GetRootElement()

            focus_handler = _FocusHandler(callback)
            window_handler = _WindowOpenedHandler(callback)
            structure_handler = _StructureHandler(callback)
            property_handler = _PropertyHandler(callback)

            self._handlers_keepalive = [
                focus_handler,
                window_handler,
                structure_handler,
                property_handler,
            ]

            try:
                uia.AddFocusChangedEventHandler(None, focus_handler)
                uia.AddAutomationEventHandler(
                    UIAClient.UIA_Window_WindowOpenedEventId,
                    root,
                    UIAClient.TreeScope_Subtree,
                    None,
                    window_handler,
                )
                uia.AddStructureChangedEventHandler(
                    root,
                    UIAClient.TreeScope_Subtree,
                    None,
                    structure_handler,
                )
                uia.AddPropertyChangedEventHandler(
                    root,
                    UIAClient.TreeScope_Subtree,
                    None,
                    property_handler,
                    [
                        UIAClient.UIA_NamePropertyId,
                        UIAClient.UIA_IsEnabledPropertyId,
                        UIAClient.UIA_IsOffscreenPropertyId,
                    ],
                )
            except Exception:
                pass
            finally:
                self._handlers_ready.set()

            msg = ctypes.wintypes.MSG()
            PM_REMOVE = 0x0001
            while not self._stop_event.is_set():
                while ctypes.windll.user32.PeekMessageW(
                    ctypes.byref(msg), 0, 0, 0, PM_REMOVE
                ):
                    ctypes.windll.user32.TranslateMessage(ctypes.byref(msg))
                    ctypes.windll.user32.DispatchMessageW(ctypes.byref(msg))
                time.sleep(0.015)

            try:
                uia.RemoveAllEventHandlers()
            except Exception:
                pass
            self._handlers_keepalive.clear()

    def perform_uia_action(
        self,
        runtime_id: tuple[int, ...],
        action_type: str,
        value: str | None = None,
        window_handle: int | None = None,
    ) -> tuple[bool, str, str | None]:
        if not runtime_id:
            return False, "stale_element", "Missing element runtime ID"
        hwnd = window_handle or ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return False, "stale_element", "No foreground window"

        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(hwnd)
                if not root:
                    return False, "stale_element", "Foreground window handle is no longer valid"
                cond = uia.CreatePropertyCondition(
                    UIAClient.UIA_RuntimeIdPropertyId, list(runtime_id)
                )
                el = root.FindFirst(UIAClient.TreeScope_Descendants, cond)
                if not el:
                    return False, "stale_element", "Target element no longer exists"
                if not bool(el.CurrentIsEnabled):
                    return False, "disabled_element", "Target element is disabled"

                if action_type == "invoke":
                    return self._uia_invoke_like(el)
                if action_type == "set_value":
                    return self._uia_set_value(el, value or "")
                if action_type == "focus":
                    el.SetFocus()
                    return True, "uia:SetFocus", None
                if action_type == "scroll":
                    return self._uia_scroll(el, value or "down:3")
                return False, "none", f"Unsupported UIA action: {action_type}"
            except Exception as exc:
                return False, "none", str(exc)

    @staticmethod
    def _uia_invoke_like(el: Any) -> tuple[bool, str, str | None]:
        # Try Invoke -> SelectionItem -> Toggle -> ExpandCollapse
        try:
            if el.GetCurrentPropertyValue(UIAClient.UIA_IsInvokePatternAvailablePropertyId):
                pat = el.GetCurrentPattern(UIAClient.UIA_InvokePatternId)
                pat.QueryInterface(UIAClient.IUIAutomationInvokePattern).Invoke()
                return True, "uia:Invoke", None
        except Exception:
            pass
        try:
            if el.GetCurrentPropertyValue(UIAClient.UIA_IsSelectionItemPatternAvailablePropertyId):
                pat = el.GetCurrentPattern(UIAClient.UIA_SelectionItemPatternId)
                pat.QueryInterface(UIAClient.IUIAutomationSelectionItemPattern).Select()
                return True, "uia:SelectionItem", None
        except Exception:
            pass
        try:
            if el.GetCurrentPropertyValue(UIAClient.UIA_IsTogglePatternAvailablePropertyId):
                pat = el.GetCurrentPattern(UIAClient.UIA_TogglePatternId)
                pat.QueryInterface(UIAClient.IUIAutomationTogglePattern).Toggle()
                return True, "uia:Toggle", None
        except Exception:
            pass
        try:
            if el.GetCurrentPropertyValue(UIAClient.UIA_IsExpandCollapsePatternAvailablePropertyId):
                pat = el.GetCurrentPattern(UIAClient.UIA_ExpandCollapsePatternId)
                ec = pat.QueryInterface(UIAClient.IUIAutomationExpandCollapsePattern)
                if ec.CurrentExpandCollapseState == UIAClient.ExpandCollapseState_Collapsed:
                    ec.Expand()
                else:
                    ec.Collapse()
                return True, "uia:ExpandCollapse", None
        except Exception:
            pass
        return False, "none", "No invoke-compatible UIA pattern available"

    @staticmethod
    def _uia_set_value(el: Any, text: str) -> tuple[bool, str, str | None]:
        try:
            if el.GetCurrentPropertyValue(UIAClient.UIA_IsValuePatternAvailablePropertyId):
                pat = el.GetCurrentPattern(UIAClient.UIA_ValuePatternId)
                pat.QueryInterface(UIAClient.IUIAutomationValuePattern).SetValue(text)
                return True, "uia:Value", None
        except Exception as exc:
            return False, "none", str(exc)
        return False, "none", "No ValuePattern available"

    @staticmethod
    def _uia_scroll(el: Any, spec: str) -> tuple[bool, str, str | None]:
        parts = spec.split(":", 1)
        direction = parts[0].lower()
        try:
            if el.GetCurrentPropertyValue(UIAClient.UIA_IsScrollPatternAvailablePropertyId):
                pat = el.GetCurrentPattern(UIAClient.UIA_ScrollPatternId)
                sp = pat.QueryInterface(UIAClient.IUIAutomationScrollPattern)
                no_amt = UIAClient.ScrollAmount_NoAmount
                h_amt = no_amt
                v_amt = no_amt
                if direction == "down":
                    v_amt = UIAClient.ScrollAmount_SmallIncrement
                elif direction == "up":
                    v_amt = UIAClient.ScrollAmount_SmallDecrement
                elif direction == "right":
                    h_amt = UIAClient.ScrollAmount_SmallIncrement
                elif direction == "left":
                    h_amt = UIAClient.ScrollAmount_SmallDecrement
                sp.Scroll(h_amt, v_amt)
                return True, "uia:Scroll", None
        except Exception as exc:
            return False, "none", str(exc)
        return False, "none", "No ScrollPattern available"

    def simulate_click(self, x: int, y: int) -> None:
        mouse = pynput_mouse.Controller()
        mouse.position = (x, y)
        time.sleep(0.02)
        mouse.click(pynput_mouse.Button.left, 1)

    def simulate_type_text(self, text: str) -> None:
        kb = pynput_kb.Controller()
        kb.type(text)

    def simulate_hotkey(self, keys: str) -> None:
        ext_vk_map = {
            "home": 0x24,
            "end": 0x23,
            "page_up": 0x21,
            "page_down": 0x22,
            "up": 0x26,
            "down": 0x28,
            "left": 0x25,
            "right": 0x27,
            "delete": 0x2E,
        }
        mod_vk_map = {
            "ctrl": 0x11,
            "alt": 0x12,
            "shift": 0x10,
            "win": 0x5B,
        }
        key_map = {
            "ctrl": pynput_kb.Key.ctrl_l,
            "alt": pynput_kb.Key.alt_l,
            "shift": pynput_kb.Key.shift,
            "win": pynput_kb.Key.cmd,
            "enter": pynput_kb.Key.enter,
            "return": pynput_kb.Key.enter,
            "esc": pynput_kb.Key.esc,
            "escape": pynput_kb.Key.esc,
            "tab": pynput_kb.Key.tab,
            "space": pynput_kb.Key.space,
            "backspace": pynput_kb.Key.backspace,
            "delete": pynput_kb.Key.delete,
            "up": pynput_kb.Key.up,
            "down": pynput_kb.Key.down,
            "left": pynput_kb.Key.left,
            "right": pynput_kb.Key.right,
            "home": pynput_kb.Key.home,
            "end": pynput_kb.Key.end,
            "page_up": pynput_kb.Key.page_up,
            "page_down": pynput_kb.Key.page_down,
            "f4": pynput_kb.Key.f4,
            "f5": pynput_kb.Key.f5,
            "plus": "=",
            "minus": "-",
        }
        tokens = [t.strip().lower() for t in keys.split("+") if t.strip()]
        if not tokens:
            return

        # Use Win32 keybd_event with KEYEVENTF_EXTENDEDKEY for navigation keys so
        # NumLock never turns Home/End/PageUp/PageDown into numpad digits.
        if tokens[-1] in ext_vk_map and all(t in mod_vk_map for t in tokens[:-1]):
            user32 = ctypes.windll.user32
            KEYEVENTF_EXTENDEDKEY = 0x0001
            KEYEVENTF_KEYUP = 0x0002
            mods = [mod_vk_map[t] for t in tokens[:-1]]
            target_vk = ext_vk_map[tokens[-1]]
            try:
                for vk in mods:
                    user32.keybd_event(vk, 0, 0, 0)
                user32.keybd_event(target_vk, 0, KEYEVENTF_EXTENDEDKEY, 0)
                user32.keybd_event(target_vk, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
            finally:
                for vk in reversed(mods):
                    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
            return

        resolved = [key_map.get(t, t) for t in tokens]
        kb = pynput_kb.Controller()
        pressed: list[Any] = []
        try:
            for k in resolved[:-1]:
                kb.press(k)
                pressed.append(k)
            kb.press(resolved[-1])
            kb.release(resolved[-1])
        finally:
            for k in reversed(pressed):
                kb.release(k)

    def simulate_scroll(self, direction: str, amount: int = 5) -> None:
        mouse = pynput_mouse.Controller()
        # Ensure cursor is inside the active foreground window (and below the top overlay)
        # so Windows routes MOUSEEVENTF_WHEEL to the target app, not the overlay/taskbar.
        try:
            user32 = ctypes.windll.user32
            fg_hwnd = int(user32.GetForegroundWindow() or 0)
            if fg_hwnd:
                class _RECT(ctypes.Structure):
                    _fields_ = [
                        ("left", ctypes.c_long),
                        ("top", ctypes.c_long),
                        ("right", ctypes.c_long),
                        ("bottom", ctypes.c_long),
                    ]
                rc = _RECT()
                if user32.GetWindowRect(ctypes.c_void_p(fg_hwnd), ctypes.byref(rc)):
                    cx, cy = mouse.position
                    inside = (rc.left + 20) <= cx <= (rc.right - 20) and (rc.top + 100) <= cy <= (rc.bottom - 20)
                    if not inside and rc.right > rc.left and rc.bottom > rc.top:
                        tx = (rc.left + rc.right) // 2
                        ty = max(rc.top + 120, (rc.top + rc.bottom) // 2)
                        ty = min(ty, rc.bottom - 30)
                        mouse.position = (tx, ty)
                        time.sleep(0.01)
        except Exception:
            pass

        d = direction.lower()
        if d == "down":
            mouse.scroll(0, -amount)
        elif d == "up":
            mouse.scroll(0, amount)
        elif d == "right":
            mouse.scroll(amount, 0)
        elif d == "left":
            mouse.scroll(-amount, 0)

    def is_own_window(self, window: WindowInfo | None) -> bool:
        """Detect Paraglide's own GUI/console window or its parent terminal process."""
        if window is None:
            return False
        own_pid = os.getpid()
        if window.pid == own_pid:
            return True
        try:
            console_hwnd = int(ctypes.windll.kernel32.GetConsoleWindow() or 0)
            if console_hwnd and window.handle == console_hwnd:
                return True
        except Exception:
            pass
        try:
            terminal_names = {
                "conhost.exe",
                "windowsterminal.exe",
                "openconsole.exe",
                "cmd.exe",
                "powershell.exe",
                "pwsh.exe",
                "wt.exe",
                "mintty.exe",
                "alacritty.exe",
                "wezterm-gui.exe",
            }
            for parent in psutil.Process(own_pid).parents():
                if parent.pid == window.pid and parent.name().lower() in terminal_names:
                    return True
        except Exception:
            pass
        return False

    def focus_window(self, window_handle: int) -> bool:
        """Bring `window_handle` to the foreground with standard Windows workarounds."""
        if not window_handle:
            return False
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        SW_RESTORE = 9
        VK_MENU = 0x12
        KEYEVENTF_KEYUP = 0x0002

        try:
            if user32.IsIconic(window_handle):
                user32.ShowWindow(window_handle, SW_RESTORE)

            fg_hwnd = user32.GetForegroundWindow()
            if fg_hwnd == window_handle:
                return True

            cur_tid = kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
            target_tid = user32.GetWindowThreadProcessId(window_handle, None)

            attached_fg = False
            attached_target = False
            try:
                if fg_tid and fg_tid != cur_tid:
                    attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
                if target_tid and target_tid != cur_tid:
                    attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))

                user32.SetForegroundWindow(window_handle)
                user32.BringWindowToTop(window_handle)
            finally:
                if attached_target:
                    user32.AttachThreadInput(cur_tid, target_tid, False)
                if attached_fg:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)

            if user32.GetForegroundWindow() == window_handle:
                return True

            # Brief Alt key tap workaround for foreground lock
            user32.keybd_event(VK_MENU, 0, 0, 0)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
            user32.SetForegroundWindow(window_handle)
            return user32.GetForegroundWindow() == window_handle
        except Exception:
            return False

    @staticmethod
    def _lookup_app_path_registry(exe_name: str) -> str | None:
        """Look up an executable in Windows App Paths registry keys."""
        import winreg

        candidates = [exe_name if exe_name.lower().endswith(".exe") else f"{exe_name}.exe"]
        for root_key in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for cand in candidates:
                subkey = f"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{cand}"
                try:
                    with winreg.OpenKey(root_key, subkey) as key:
                        val, _ = winreg.QueryValueEx(key, "")
                        if val and Path(val).is_file():
                            return str(val)
                except OSError:
                    continue
        return None

    @staticmethod
    def _lookup_uwp_app_id(query: str) -> str | None:
        """Look up a UWP app ID via PowerShell Get-StartApps."""
        import json

        q_low = query.strip().lower()
        if not q_low:
            return None
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-StartApps | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return None
            data = json.loads(res.stdout)
            if isinstance(data, dict):
                data = [data]
            for item in data:
                name = str(item.get("Name", "")).strip().lower()
                app_id = str(item.get("AppID", "")).strip()
                if app_id and (name == q_low or q_low in name):
                    return app_id
        except Exception:
            return None
        return None

    def launch_app(
        self,
        app_name: str,
        target_process: str | None = None,
        args: list[str] | None = None,
        sensitive_patterns: list[str] | None = None,
        allow_start_search_fallback: bool = False,
    ) -> tuple[bool, str, str | None]:
        """Launch an app, poll up to ~4s for a window owned by the target process, and verify."""
        query = app_name.strip()
        if not query:
            return False, "app_not_found", "Empty application name"

        target_exe = (target_process or query).strip()
        target_stem = target_exe.rsplit(".", 1)[0].lower()
        q_lower = query.lower()
        sens_pats = [p.lower() for p in (sensitive_patterns or []) if p]

        before_handles = {w.handle for w in self.list_windows()}
        method_used = "app_not_found"
        launched_pid: int | None = None
        used_start_menu = False
        is_uwp = False
        is_ms_settings = bool(
            q_lower.startswith("ms-settings:")
            and all(ch.isalnum() or ch in ":-_/" for ch in q_lower)
        )
        if is_ms_settings:
            target_process = "SystemSettings.exe"
            target_stem = "systemsettings"
            is_uwp = True

        transitional_procs = {
            "searchhost.exe",
            "searchapp.exe",
            "startmenuexperiencehost.exe",
            "shellexperiencehost.exe",
        }

        def _is_transitional(w: WindowInfo) -> bool:
            if w.process_name.lower() in transitional_procs:
                return True
            if w.title.strip().lower() in {"search", "start", "windows shell experience host"}:
                return True
            return False

        def _is_sensitive(w: WindowInfo) -> bool:
            from paraglide.actions.safety import match_sensitive_title_pattern

            return match_sensitive_title_pattern(w.title, sens_pats) is not None

        def _matches_process(w: WindowInfo) -> bool:
            """Verify strictly by process identity (never title substring)."""
            if _is_transitional(w) or _is_sensitive(w) or self.is_own_window(w):
                return False
            if launched_pid is not None and w.pid == launched_pid:
                return True
            proc_low = w.process_name.lower()
            if target_process and proc_low == target_process.lower():
                return True
            if proc_low.rsplit(".", 1)[0] == target_stem:
                return True
            if is_uwp and proc_low == "applicationframehost.exe":
                if w.handle not in before_handles:
                    return True
                if is_ms_settings and w.title.strip().lower() == "settings":
                    return True
            return False

        # 0a. Safe ms-settings:* URI scheme (e.g. ms-settings:bluetooth, ms-settings:network-wifi)
        if is_ms_settings:
            method_used = "launch:ms_settings_uri"
            try:
                os.startfile(query)  # type: ignore[attr-defined]
            except Exception as exc:
                return False, "launch_failed", str(exc)
            exe = None
        else:
            # 0b. If X is already running (and no URL/args specified), focus the existing window
            if not args:
                existing = next((w for w in self.list_windows() if _matches_process(w)), None)
                if existing is not None:
                    if self.focus_window(existing.handle):
                        fg = self.get_foreground_window()
                        if fg is not None and fg.handle == existing.handle and _matches_process(fg):
                            return True, "launch:focused_existing", None

            # 1. Alias-map executable / PATH lookup
            exe = shutil.which(target_exe) or shutil.which(f"{target_stem}.exe")
        if exe:
            method_used = "launch:executable"
            try:
                proc = subprocess.Popen(
                    [exe, *(args or [])],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                launched_pid = proc.pid
            except Exception as exc:
                return False, "launch_failed", str(exc)
        elif not is_ms_settings:
            # 2. Start Menu .lnk search (when no URL/args needed)
            found_lnk: Path | None = None
            if not args:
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
                    for lnk in base.rglob("*.lnk"):
                        stem = lnk.stem.lower()
                        if q_lower in stem or target_stem in stem:
                            found_lnk = lnk
                            break
                    if found_lnk is not None:
                        break

            if found_lnk is not None:
                method_used = "launch:start_menu_shortcut"
                try:
                    os.startfile(str(found_lnk))  # type: ignore[attr-defined]
                except Exception as exc:
                    return False, "launch_failed", str(exc)
            else:
                # 3. App Paths registry
                reg_exe = self._lookup_app_path_registry(target_exe)
                if reg_exe:
                    method_used = "launch:app_paths_registry"
                    try:
                        proc = subprocess.Popen(
                            [reg_exe, *(args or [])],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        launched_pid = proc.pid
                    except Exception as exc:
                        return False, "launch_failed", str(exc)
                else:
                    # 4. UWP lookup (Get-StartApps / shell:AppsFolder)
                    uwp_id = None if args else self._lookup_uwp_app_id(query)
                    if uwp_id:
                        method_used = "launch:uwp"
                        is_uwp = True
                        try:
                            subprocess.Popen(
                                ["explorer.exe", f"shell:AppsFolder\\{uwp_id}"],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                        except Exception as exc:
                            return False, "launch_failed", str(exc)
                    elif allow_start_search_fallback:
                        # 5. Optional Start-menu search fallback (OFF by default)
                        method_used = "launch:start_menu_search"
                        used_start_menu = True
                        try:
                            kb = pynput_kb.Controller()
                            kb.press(pynput_kb.Key.cmd)
                            kb.release(pynput_kb.Key.cmd)
                            time.sleep(0.35)
                            kb.type(query)
                            time.sleep(0.35)
                            # Only press Enter if top focused/selected result is not a web result
                            fg_search = self.get_foreground_window()
                            if fg_search is not None:
                                focused_rid = self.get_focused_runtime_id()
                                if focused_rid:
                                    el = self.read_element_by_runtime_id(
                                        focused_rid, window_handle=fg_search.handle
                                    )
                                    if el and "web" in el.name.lower():
                                        self.simulate_hotkey("esc")
                                        return False, "app_not_found", f'Application "{query}" not found'
                            kb.press(pynput_kb.Key.enter)
                            kb.release(pynput_kb.Key.enter)
                        except Exception as exc:
                            return False, "launch_failed", str(exc)
                    else:
                        return False, "app_not_found", f'Application "{query}" not found'

        # Poll up to 4.0s (every 50ms) for a verified target-process foreground window
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            wins = self.list_windows()
            new_wins = [w for w in wins if w.handle not in before_handles]
            target = next((w for w in new_wins if _matches_process(w)), None)
            if target is None and not args:
                target = next((w for w in wins if _matches_process(w)), None)

            if target is not None:
                if self.focus_window(target.handle):
                    fg = self.get_foreground_window()
                    if fg is not None and fg.handle == target.handle and _matches_process(fg):
                        return True, method_used, None
            time.sleep(0.05)

        fg_after = self.get_foreground_window()
        fg_title = fg_after.title if fg_after else "(none)"
        if used_start_menu or (fg_after is not None and _is_transitional(fg_after)):
            try:
                self.simulate_hotkey("esc")
            except Exception:
                pass
        return (
            False,
            "launch_failed",
            f'Launch failed for "{query}": foreground window is "{fg_title}"',
        )

    @staticmethod
    def _get_window_class_name(hwnd: int) -> str:
        try:
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetClassNameW(hwnd, buf, 256)
            return buf.value or ""
        except Exception:
            return ""

    def get_shell_windows(self) -> list[WindowInfo]:
        """Discover taskbar, secondary taskbars, tray/overflow, Quick Settings, Start menu, and desktop."""
        shell_classes = {
            "shell_traywnd",
            "shell_secondarytraywnd",
            "notifyiconoverflowwindow",
            "toplevelwindowforoverflowxamlisland",
            "controlcenterwindow",
            "progman",
        }
        shell_procs = {
            "shellexperiencehost.exe",
            "startmenuexperiencehost.exe",
            "searchhost.exe",
        }
        found: list[WindowInfo] = []
        seen_hwnds: set[int] = set()

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not hwnd or hwnd in seen_hwnds:
                return True
            if not ctypes.windll.user32.IsWindowVisible(hwnd):
                return True
            cls = self._get_window_class_name(hwnd)
            cls_low = cls.lower()
            pid = ctypes.wintypes.DWORD(0)
            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc_name = _get_process_name(int(pid.value))
            proc_low = proc_name.lower()

            if cls_low in shell_classes or proc_low in shell_procs:
                title_buf = ctypes.create_unicode_buffer(256)
                ctypes.windll.user32.GetWindowTextW(hwnd, title_buf, 256)
                title = title_buf.value or cls or proc_name
                win = WindowInfo(
                    handle=int(hwnd),
                    title=title,
                    process_name=proc_name,
                    pid=int(pid.value),
                    class_name=cls,
                    root_kind="shell",
                )
                if not self.is_own_window(win):
                    seen_hwnds.add(int(hwnd))
                    found.append(win)
            return True

        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_ssize_t)
        try:
            ctypes.windll.user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        except Exception:
            pass
        return found

    def scan_window_elements(
        self,
        window_handle: int,
        root_kind: str = "window",
        use_raw_view: bool = False,
    ) -> list[UIElement]:
        """Scan a window using ControlView + CacheRequest, with UWP CoreWindow descent and RawView fallback."""
        if not window_handle:
            return []
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(window_handle)
                if not root:
                    return []

                # UWP / WinUI ApplicationFrameHost wrapper -> descend into real CoreWindow child
                cls_name = self._get_window_class_name(window_handle)
                if cls_name == "ApplicationFrameWindow":
                    core_cond = uia.CreatePropertyCondition(
                        UIAClient.UIA_ClassNamePropertyId, "Windows.UI.Core.CoreWindow"
                    )
                    core = root.FindFirst(UIAClient.TreeScope_Descendants, core_cond)
                    if core:
                        root = core

                cond = _build_interactable_condition(uia)
                cache_req = _build_cache_request(uia)
                if use_raw_view:
                    cache_req.TreeFilter = uia.RawViewCondition

                arr = root.FindAllBuildCache(UIAClient.TreeScope_Descendants, cond, cache_req)
                elements: list[UIElement] = []
                if arr:
                    for i in range(int(arr.Length)):
                        parsed = _element_from_cached_uia(arr.GetElement(i))
                        if parsed is not None:
                            parsed.window_handle = window_handle
                            parsed.root_kind = root_kind
                            elements.append(parsed)

                # Automatic RawView fallback if ControlView returned very few elements
                if not use_raw_view and len(elements) < 3:
                    raw_els = self.scan_window_elements(
                        window_handle, root_kind=root_kind, use_raw_view=True
                    )
                    if len(raw_els) > len(elements):
                        return raw_els
                return elements
            except Exception:
                return []

    def toggle_and_verify(
        self,
        runtime_id: tuple[int, ...],
        window_handle: int,
        desired_state: str | None = None,
    ) -> tuple[bool, str, str | None, str | None]:
        """Toggle an element via TogglePattern and read back ToggleState to confirm change."""
        if not runtime_id or not window_handle:
            return False, "stale_element", None, "Missing runtime_id or window handle"
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(window_handle)
                if not root:
                    return False, "stale_element", None, "Target window is no longer valid"
                cond = uia.CreatePropertyCondition(
                    UIAClient.UIA_RuntimeIdPropertyId, list(runtime_id)
                )
                el = root.FindFirst(UIAClient.TreeScope_Descendants, cond)
                if not el:
                    return False, "stale_element", None, "Target element no longer exists"
                if not bool(el.CurrentIsEnabled):
                    return False, "disabled_element", None, "Target element is disabled"
                if not el.GetCurrentPropertyValue(UIAClient.UIA_IsTogglePatternAvailablePropertyId):
                    return False, "none", None, "Element does not support TogglePattern"

                pat = el.GetCurrentPattern(UIAClient.UIA_TogglePatternId)
                tp = pat.QueryInterface(UIAClient.IUIAutomationTogglePattern)
                before_state = _TOGGLE_STATE_MAP.get(int(tp.CurrentToggleState))
                if desired_state and before_state == desired_state.lower():
                    return True, "uia:Toggle(already)", before_state, None
                tp.Toggle()
                time.sleep(0.08)
                after_state = _TOGGLE_STATE_MAP.get(int(tp.CurrentToggleState))
                if after_state == before_state:
                    return False, "uia:Toggle", after_state, f"Toggle state remained '{after_state}'"
                return True, "uia:Toggle", after_state, None
            except Exception as exc:
                return False, "uia:Toggle", None, str(exc)

    def realize_virtualized_item(
        self,
        container_runtime_id: tuple[int, ...],
        query_name: str,
        window_handle: int,
    ) -> UIElement | None:
        """Find and realize an off-screen item via ItemContainer + VirtualizedItem + ScrollItem."""
        if not container_runtime_id or not window_handle or not query_name:
            return None
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(window_handle)
                if not root:
                    return None
                c_cond = uia.CreatePropertyCondition(
                    UIAClient.UIA_RuntimeIdPropertyId, list(container_runtime_id)
                )
                container = root.FindFirst(UIAClient.TreeScope_Descendants, c_cond)
                if not container:
                    return None
                if not container.GetCurrentPropertyValue(
                    UIAClient.UIA_IsItemContainerPatternAvailablePropertyId
                ):
                    return None
                ic_pat = container.GetCurrentPattern(UIAClient.UIA_ItemContainerPatternId)
                ic = ic_pat.QueryInterface(UIAClient.IUIAutomationItemContainerPattern)
                item = ic.FindItemByProperty(None, UIAClient.UIA_NamePropertyId, query_name)
                if not item:
                    return None
                if item.GetCurrentPropertyValue(
                    UIAClient.UIA_IsVirtualizedItemPatternAvailablePropertyId
                ):
                    vi_pat = item.GetCurrentPattern(UIAClient.UIA_VirtualizedItemPatternId)
                    vi_pat.QueryInterface(UIAClient.IUIAutomationVirtualizedItemPattern).Realize()
                if item.GetCurrentPropertyValue(
                    UIAClient.UIA_IsScrollItemPatternAvailablePropertyId
                ):
                    si_pat = item.GetCurrentPattern(UIAClient.UIA_ScrollItemPatternId)
                    si_pat.QueryInterface(UIAClient.IUIAutomationScrollItemPattern).ScrollIntoView()
                return _element_from_live_uia(item)
            except Exception:
                return None

    def right_click_element(
        self,
        runtime_id: tuple[int, ...],
        window_handle: int,
    ) -> tuple[bool, str, str | None]:
        """Right-click via UIA GetClickablePoint or Focus + Shift+F10 (never guessed coordinates)."""
        if not runtime_id or not window_handle:
            return False, "stale_element", "Missing runtime_id or window handle"
        with auto.UIAutomationInitializerInThread():
            try:
                uia = _get_uia_client()
                root = uia.ElementFromHandle(window_handle)
                if not root:
                    return False, "stale_element", "Target window is no longer valid"
                cond = uia.CreatePropertyCondition(
                    UIAClient.UIA_RuntimeIdPropertyId, list(runtime_id)
                )
                el = root.FindFirst(UIAClient.TreeScope_Descendants, cond)
                if not el:
                    return False, "stale_element", "Target element no longer exists"
                if not bool(el.CurrentIsEnabled):
                    return False, "disabled_element", "Target element is disabled"

                # Prefer UIA-provided clickable point (derived from element, never guessed)
                try:
                    pt, got_pt = el.GetClickablePoint()
                    if got_pt and (pt.x != 0 or pt.y != 0):
                        mouse = pynput_mouse.Controller()
                        mouse.position = (int(pt.x), int(pt.y))
                        time.sleep(0.02)
                        mouse.click(pynput_mouse.Button.right, 1)
                        return True, "uia:clickable_point_right_click", None
                except Exception:
                    pass

                # Fallback: focus + Shift+F10 context menu key
                el.SetFocus()
                time.sleep(0.03)
                self.simulate_hotkey("shift+f10")
                return True, "keyboard:shift+f10", None
            except Exception as exc:
                return False, "none", str(exc)

    @staticmethod
    def _is_pid_elevated_win32(pid: int) -> bool:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        TOKEN_QUERY = 0x0008
        TokenElevation = 20
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid
        )
        if not handle:
            return False
        token = ctypes.wintypes.HANDLE()
        try:
            if not ctypes.windll.advapi32.OpenProcessToken(
                handle, TOKEN_QUERY, ctypes.byref(token)
            ):
                return False
            elevation = ctypes.c_ulong(0)
            ret_len = ctypes.c_ulong(0)
            ok = ctypes.windll.advapi32.GetTokenInformation(
                token,
                TokenElevation,
                ctypes.byref(elevation),
                ctypes.sizeof(elevation),
                ctypes.byref(ret_len),
            )
            return bool(ok and elevation.value != 0)
        finally:
            if token:
                ctypes.windll.kernel32.CloseHandle(token)
            ctypes.windll.kernel32.CloseHandle(handle)

    def is_process_elevated(self, pid: int) -> bool:
        """Return True if target `pid` is elevated while Paraglide is not (UIPI block)."""
        if pid <= 0 or sys.platform != "win32":
            return False
        try:
            if self._is_pid_elevated_win32(os.getpid()):
                return False
            return self._is_pid_elevated_win32(pid)
        except Exception:
            return False

    def detect_toolkit_hint(self, window: WindowInfo, element_count: int) -> str | None:
        """Detect sparse Chromium, Java, or Qt apps and return the exact accessibility fix."""
        if element_count >= 5:
            return None
        proc_low = window.process_name.lower()
        cls_low = window.class_name.lower() or self._get_window_class_name(window.handle).lower()
        if proc_low in ("chrome.exe", "msedge.exe", "electron.exe") or "chrome_widgetwin" in cls_low:
            try:
                ctypes.windll.UIAutomationCore.UiaClientsAreListening()
            except Exception:
                pass
            return (
                "Chromium app exposes sparse controls. Enable accessibility at "
                "chrome://accessibility or launch with --force-renderer-accessibility."
            )
        if proc_low in ("java.exe", "javaw.exe") or "sunawt" in cls_low:
            return (
                "Java app exposes sparse controls. Enable Java Access Bridge "
                "(jabswitch -enable) and restart the app."
            )
        if cls_low.startswith("qt5") or cls_low.startswith("qt6"):
            return (
                "Qt app exposes sparse controls. Ensure QT_ACCESSIBILITY=1 is set "
                "and restart the app."
            )
        return None


