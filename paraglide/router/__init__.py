"""Command routing: ASR correction, Tier 1 system intents, and Tier 2 UI fast-path matcher."""

from paraglide.router.asr_correction import ASRCorrectionResult, ASRCorrector, list_start_menu_app_names
from paraglide.router.fast_path import FastPathAction, FastPathMatcher, FastPathResult
from paraglide.router.system_intents import (
    SystemControlBackend,
    SystemIntentExecutor,
    SystemIntentMatch,
    SystemIntentRouter,
    WindowsSystemBackend,
    parse_number_slot,
    suggest_commands,
)

__all__ = [
    "ASRCorrectionResult",
    "ASRCorrector",
    "FastPathAction",
    "FastPathMatcher",
    "FastPathResult",
    "SystemControlBackend",
    "SystemIntentExecutor",
    "SystemIntentMatch",
    "SystemIntentRouter",
    "WindowsSystemBackend",
    "list_start_menu_app_names",
    "parse_number_slot",
    "suggest_commands",
]
