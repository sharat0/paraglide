"""Platform abstraction layer for OS accessibility APIs."""

from paraglide.platform.base import (
    AccessibilityBackend,
    InteractableRole,
    Rect,
    TreeEvent,
    TreeEventType,
    UIElement,
    VisionFallbackProvider,
    WindowInfo,
)

__all__ = [
    "AccessibilityBackend",
    "InteractableRole",
    "Rect",
    "TreeEvent",
    "TreeEventType",
    "UIElement",
    "VisionFallbackProvider",
    "WindowInfo",
]
