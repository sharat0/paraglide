"""Abstract accessibility backend interface and cross-platform data models.

Linux (AT-SPI) and macOS (AX API) backends can implement AccessibilityBackend
without changing tree caching, routing, or action execution logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Callable, Protocol


class InteractableRole(StrEnum):
    """Normalized interactable element roles kept in the accessibility cache."""

    BUTTON = "button"
    LINK = "link"
    MENU_ITEM = "menu_item"
    TAB = "tab"
    TEXT_FIELD = "text_field"
    CHECKBOX = "checkbox"
    LIST_ITEM = "list_item"
    COMBO_BOX = "combo_box"


class TreeEventType(StrEnum):
    """Normalized OS accessibility events."""

    FOCUS_CHANGED = "focus_changed"
    WINDOW_OPENED = "window_opened"
    MENU_OPENED = "menu_opened"
    POPUP_CLOSED = "popup_closed"
    STRUCTURE_CHANGED = "structure_changed"
    PROPERTY_CHANGED = "property_changed"


@dataclass(frozen=True, slots=True)
class Rect:
    """Screen bounding rectangle in pixels."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def center(self) -> tuple[int, int]:
        return ((self.left + self.right) // 2, (self.top + self.bottom) // 2)

    @property
    def is_visible_bounds(self) -> bool:
        return self.width > 0 and self.height > 0


@dataclass(slots=True)
class WindowInfo:
    """Metadata for a top-level, shell, or popup window."""

    handle: int
    title: str
    process_name: str
    pid: int
    rect: Rect = field(default_factory=lambda: Rect(0, 0, 0, 0))
    class_name: str = ""
    root_kind: str = "window"


@dataclass(slots=True)
class UIElement:
    """Cached representation of a single interactable UI element.

    Note: Text field contents/values are NEVER stored for privacy.
    """

    id: int
    runtime_id: tuple[int, ...]
    role: InteractableRole
    name: str
    automation_id: str
    rect: Rect
    enabled: bool
    patterns: list[str] = field(default_factory=list)
    focused: bool = False
    visible: bool = True
    is_password: bool = False
    parent_runtime_id: tuple[int, ...] | None = None
    help_text: str = ""
    localized_control_type: str = ""
    toggle_state: str | None = None
    window_handle: int = 0
    window_title: str = ""
    process_name: str = ""
    root_kind: str = "context"
    clickable_point: tuple[int, int] | None = None

    def short_name(self, max_len: int = 40) -> str:
        """Return element name truncated cleanly to max_len characters."""
        clean = " ".join(self.name.split())
        if len(clean) <= max_len:
            return clean
        return clean[: max_len - 3].rstrip() + "..."

    def to_compact_line(self, max_name_len: int = 40) -> str:
        """Compact serialization for LLM context: `[12] button "Save"`."""
        label = self.short_name(max_name_len)
        return f'[{self.id}] {self.role.value} "{label}"'


@dataclass(frozen=True, slots=True)
class TreeEvent:
    """Incremental accessibility tree change event from the OS backend."""

    event_type: TreeEventType
    window_handle: int | None = None
    element_runtime_id: tuple[int, ...] | None = None
    property_name: str | None = None


EventCallback = Callable[[TreeEvent], None]


class AccessibilityBackend(ABC):
    """Platform-agnostic interface for OS accessibility trees and events."""

    @abstractmethod
    def get_foreground_window(self) -> WindowInfo | None:
        """Return metadata for the currently focused top-level window."""

    @abstractmethod
    def scan_foreground_elements(self, window_handle: int | None = None) -> list[UIElement]:
        """Scan interactable elements in the foreground window.

        Called when the foreground window changes or on major structure changes.
        Returned elements may have placeholder `id=0`; TreeCache assigns stable IDs.
        """

    @abstractmethod
    def read_element_by_runtime_id(
        self, runtime_id: tuple[int, ...], window_handle: int | None = None
    ) -> UIElement | None:
        """Read or refresh a single element by its OS runtime ID (for incremental updates)."""

    @abstractmethod
    def get_focused_runtime_id(self) -> tuple[int, ...] | None:
        """Return the OS runtime ID of the currently focused element, if any."""

    @abstractmethod
    def subscribe_events(self, callback: EventCallback) -> None:
        """Start listening to OS accessibility events in a background thread."""

    @abstractmethod
    def unsubscribe_events(self) -> None:
        """Stop listening to OS accessibility events and release OS handles."""

    @abstractmethod
    def list_windows(self) -> list[WindowInfo]:
        """Return visible top-level windows (for 'switch to X' commands)."""

    @abstractmethod
    def perform_uia_action(
        self,
        runtime_id: tuple[int, ...],
        action_type: str,
        value: str | None = None,
        window_handle: int | None = None,
    ) -> tuple[bool, str, str | None]:
        """Execute a native accessibility pattern action on an element.

        Returns (success, method_used, error_message).
        If no native pattern is available, returns (False, "none", reason)
        so the executor can fall back to simulated input.
        """

    @abstractmethod
    def simulate_click(self, x: int, y: int) -> None:
        """Simulate a mouse click at screen coordinates (x, y)."""

    @abstractmethod
    def simulate_type_text(self, text: str) -> None:
        """Simulate typing text into the currently focused element."""

    @abstractmethod
    def simulate_hotkey(self, keys: str) -> None:
        """Simulate a hotkey combination like 'ctrl+s' or 'alt+f4'."""

    @abstractmethod
    def simulate_scroll(self, direction: str, amount: int = 3) -> None:
        """Simulate scrolling in direction ('up', 'down', 'left', 'right')."""

    @abstractmethod
    def focus_window(self, window_handle: int) -> bool:
        """Bring a window to the foreground by its OS handle."""

    @abstractmethod
    def launch_app(
        self,
        app_name: str,
        target_process: str | None = None,
        args: list[str] | None = None,
        sensitive_patterns: list[str] | None = None,
        allow_start_search_fallback: bool = False,
    ) -> tuple[bool, str, str | None]:
        """Launch an application by name via executable lookup or Start menu."""

    def is_own_window(self, window: WindowInfo | None) -> bool:
        """Return True if `window` belongs to Paraglide or its host console/terminal."""
        if window is None:
            return False
        import os

        return window.pid == os.getpid()

    def get_shell_windows(self) -> list[WindowInfo]:
        """Return OS shell surface windows (taskbar, tray, overflow, quick settings, desktop)."""
        return []

    def scan_window_elements(
        self,
        window_handle: int,
        root_kind: str = "window",
        use_raw_view: bool = False,
    ) -> list[UIElement]:
        """Lazily scan interactable elements of a specific window handle."""
        return self.scan_foreground_elements(window_handle=window_handle)

    def toggle_and_verify(
        self,
        runtime_id: tuple[int, ...],
        window_handle: int,
        desired_state: str | None = None,
    ) -> tuple[bool, str, str | None, str | None]:
        """Toggle an element via TogglePattern and read back its state.

        Returns (success, method_used, new_state, error).
        """
        ok, method, err = self.perform_uia_action(
            runtime_id, "invoke", window_handle=window_handle
        )
        return ok, method, None, err

    def realize_virtualized_item(
        self,
        container_runtime_id: tuple[int, ...],
        query_name: str,
        window_handle: int,
    ) -> UIElement | None:
        """Realize an off-screen virtualized list item via ItemContainer/VirtualizedItem patterns."""
        return None

    def right_click_element(
        self,
        runtime_id: tuple[int, ...],
        window_handle: int,
    ) -> tuple[bool, str, str | None]:
        """Open context menu using UIA clickable point or Shift+F10 (never guessed coordinates)."""
        return False, "none", "Right-click not implemented on this backend"

    def is_process_elevated(self, pid: int) -> bool:
        """Return True if `pid` is running elevated (admin) while Paraglide is not."""
        return False

    def detect_toolkit_hint(self, window: WindowInfo, element_count: int) -> str | None:
        """Return an actionable accessibility fix hint for sparse Chromium/Java/Qt apps."""
        return None


class VisionFallbackProvider(Protocol):
    """Plug-in point for optional vision fallback on poorly accessible apps.

    Disabled by default and not implemented in core Paraglide.
    """

    def analyze_poor_accessibility_window(self, window: WindowInfo) -> list[UIElement]:
        """Optional fallback to detect UI elements when OS accessibility is insufficient."""
        ...
