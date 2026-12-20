"""Strict Pydantic schema and validator for LLM slow-path JSON output."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from paraglide.llm.base import InvalidResponseError

AllowedActionType = Literal[
    "invoke",
    "set_value",
    "focus",
    "scroll",
    "hotkey",
    "type_text",
    "launch_app",
    "wait",
    "find_element",
]


class SlowPathAction(BaseModel):
    """Strict action schema returned by the LLM (no extra fields allowed)."""

    model_config = ConfigDict(extra="forbid")

    type: AllowedActionType
    target_id: int | None = None
    value: str | None = None
    scope: str | None = None


class SlowPathStep(BaseModel):
    """Strict step output schema returned by the LLM (no extra fields allowed)."""

    model_config = ConfigDict(extra="forbid")

    actions: list[SlowPathAction] = Field(default_factory=list, max_length=5)
    done: bool
    say: str | None = None


def slow_path_json_schema() -> dict[str, Any]:
    """Return the JSON schema for structured output requests."""
    return SlowPathStep.model_json_schema()


def validate_slow_path_output(
    raw: dict[str, Any] | None,
    allowed_ids: set[int],
    max_actions: int = 5,
) -> SlowPathStep:
    """Strictly validate model output against schema, action cap, and allowed element IDs.

    Rejects invalid output outright (raises InvalidResponseError); never repairs it.
    """
    if not isinstance(raw, dict):
        raise InvalidResponseError("Model output is not a JSON object")

    try:
        step = SlowPathStep.model_validate(raw)
    except ValidationError as exc:
        raise InvalidResponseError(f"Schema validation failed: {exc}") from exc

    if len(step.actions) > max_actions:
        raise InvalidResponseError(
            f"Model proposed {len(step.actions)} actions, exceeding limit of {max_actions}"
        )

    for act in step.actions:
        if act.type in ("invoke", "set_value", "focus") and act.target_id is None:
            raise InvalidResponseError(
                f"Action '{act.type}' requires a non-null integer target_id from the UI ELEMENTS list; "
                "use find_element if the control is not listed"
            )
        if act.target_id is not None and act.target_id not in allowed_ids:
            raise InvalidResponseError(
                f"Model referenced unknown target_id {act.target_id} not present in context"
            )

    return step
