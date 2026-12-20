"""Action models, safety layer, and OS action executor."""

from paraglide.actions.executor import ActionExecutor
from paraglide.actions.models import Action, ActionLogEntry, ActionResult
from paraglide.actions.safety import (
    ConfirmationCallback,
    KillSwitch,
    SafetyGuard,
    cli_confirm_callback,
)

__all__ = [
    "Action",
    "ActionExecutor",
    "ActionLogEntry",
    "ActionResult",
    "ConfirmationCallback",
    "KillSwitch",
    "SafetyGuard",
    "cli_confirm_callback",
]
