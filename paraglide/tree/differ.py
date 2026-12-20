"""Incremental tree diffing for multi-step slow-path tasks."""

from __future__ import annotations

from paraglide.platform.base import UIElement


def _element_signature(el: UIElement, max_name_len: int = 40) -> str:
    flags = []
    if not el.enabled:
        flags.append("disabled")
    if el.focused:
        flags.append("focused")
    flag_str = f" ({', '.join(flags)})" if flags else ""
    return f"{el.to_compact_line(max_name_len=max_name_len)}{flag_str}"


def snapshot_from_elements(
    elements: list[UIElement], max_name_len: int = 40
) -> dict[int, str]:
    """Build a lightweight {id: signature} map for subsequent diffing."""
    return {el.id: _element_signature(el, max_name_len=max_name_len) for el in elements}


def compute_tree_diff(
    previous_snapshot: dict[int, str],
    current_elements: list[UIElement],
    max_name_len: int = 40,
) -> tuple[str, dict[int, str]]:
    """Compute a compact diff between `previous_snapshot` and `current_elements`.

    Returns (diff_text, new_snapshot).
    """
    current_snapshot = snapshot_from_elements(current_elements, max_name_len=max_name_len)
    lines: list[str] = []

    for el_id, sig in current_snapshot.items():
        if el_id not in previous_snapshot:
            lines.append(f"+ {sig}")
        elif previous_snapshot[el_id] != sig:
            lines.append(f"~ {sig}")

    for el_id, old_sig in previous_snapshot.items():
        if el_id not in current_snapshot:
            lines.append(f"- {old_sig}")

    if not lines:
        return "(no UI changes)", current_snapshot

    return "\n".join(lines), current_snapshot
