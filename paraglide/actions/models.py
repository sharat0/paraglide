"""Pydantic action and result models for Paraglide's action executor."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

ActionType = Literal[
    "invoke",
    "set_value",
    "focus",
    "scroll",
    "hotkey",
    "type_text",
    "launch_app",
    "wait",
    "right_click",
    "find_element",
]


class Action(BaseModel):
    """Structured action produced by either the fast path or slow-path LLM."""

    type: ActionType
    target_id: int | None = None
    value: str | None = None
    scope: str | None = None


class ActionResult(BaseModel):
    """Structured outcome of executing a single Action."""

    success: bool
    method_used: str
    error: str | None = None
    duration_ms: float = 0.0
    foreground_window_title: str = ""
    verified: bool = False


class ActionLogEntry(BaseModel):
    """In-memory audit entry for an executed (or blocked) action."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    window_title: str = ""
    action: Action
    result: ActionResult
