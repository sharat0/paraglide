"""Tree pruning and compact serialization for low-token LLM context."""

from __future__ import annotations

import math

from paraglide.platform.base import UIElement


def _distance_sq(a: UIElement, b: UIElement) -> float:
    ax, ay = a.rect.center
    bx, by = b.rect.center
    return float((ax - bx) ** 2 + (ay - by) ** 2)


def prune_elements(
    elements: list[UIElement],
    cap: int = 60,
    focused_element: UIElement | None = None,
) -> list[UIElement]:
    """Select up to `cap` interactable elements, prioritizing focus, proximity, and visibility.

    Priority order:
    1. Currently focused element.
    2. Visible, enabled elements near the focused element (or with a non-empty name).
    3. Other visible elements.
    4. Remaining enabled elements.
    """
    if not elements or cap <= 0:
        return []

    if focused_element is None:
        focused_element = next((e for e in elements if e.focused), None)

    if len(elements) <= cap:
        # Still sort deterministically: focused first, then visible, then ID order
        return sorted(
            elements,
            key=lambda e: (
                0 if e.focused else 1,
                0 if e.visible else 1,
                0 if e.enabled else 1,
                e.id,
            ),
        )

    def score(el: UIElement) -> tuple[int, int, int, float, int]:
        is_focused = 0 if (focused_element is not None and el.id == focused_element.id) else 1
        is_visible = 0 if el.visible else 1
        is_enabled = 0 if el.enabled else 1
        has_name = 0 if el.name.strip() else 1

        # Proximity to focused element (lower is better)
        if focused_element is not None and el.visible and focused_element.rect.is_visible_bounds:
            dist = math.sqrt(_distance_sq(el, focused_element))
            if (
                focused_element.parent_runtime_id is not None
                and el.parent_runtime_id == focused_element.parent_runtime_id
            ):
                dist *= 0.5
        else:
            dist = float(el.rect.top * 10000 + el.rect.left)

        return (is_focused, is_visible, is_enabled + has_name, dist, el.id)

    ranked = sorted(elements, key=score)
    selected = ranked[:cap]
    # Preserve stable ID ordering for readability after selection
    selected.sort(key=lambda e: e.id)
    return selected


def serialize_elements(elements: list[UIElement], max_name_len: int = 40) -> str:
    """Serialize elements into compact lines: `[12] button "Save"`.

    Never includes text field contents or values.
    """
    if not elements:
        return "(no interactable elements)"
    return "\n".join(el.to_compact_line(max_name_len=max_name_len) for el in elements)
