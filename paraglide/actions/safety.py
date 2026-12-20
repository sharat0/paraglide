"""Safety layer: global kill switch, confirmation gate, blocklist, rate guard, and memory log."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from paraglide.actions.models import Action, ActionLogEntry, ActionResult
from paraglide.config import SafetyConfig
from paraglide.platform.base import UIElement, WindowInfo

ConfirmationCallback = Callable[[Action, UIElement | None, WindowInfo | None, str], bool]


def cli_confirm_callback(
    action: Action,
    element: UIElement | None,
    window: WindowInfo | None,
    reason: str,
) -> bool:
    """Prompt the user on the CLI for explicit y/n confirmation."""
    target = f'[{element.id}] {element.role.value} "{element.short_name()}"' if element else (
        action.value or action.type
    )
    win_title = window.title if window else "(unknown window)"
    print(f"\n[SAFETY CONFIRMATION REQUIRED]")
    print(f"  Reason : {reason}")
    print(f"  Window : {win_title}")
    print(f"  Action : {action.type} -> {target}")
    try:
        ans = input("Proceed? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in ("y", "yes")


class KillSwitch:
    """Global kill switch that aborts running action loops immediately."""

    def __init__(self, hotkey: str = "<ctrl>+<shift>+<f12>") -> None:
        self._hotkey = hotkey
        self._abort_event = threading.Event()
        self._listener: Any = None
        self._lock = threading.Lock()

    def abort(self) -> None:
        """Trigger the kill switch abort flag."""
        self._abort_event.set()

    def reset(self) -> None:
        """Clear the abort flag before starting a new user command."""
        self._abort_event.clear()

    def is_aborted(self) -> bool:
        return self._abort_event.is_set()

    def start_hotkey_listener(self) -> bool:
        """Start global hotkey listener using pynput. Returns False if unavailable."""
        with self._lock:
            if self._listener is not None:
                return True
            try:
                from pynput import keyboard

                self._listener = keyboard.GlobalHotKeys({self._hotkey: self.abort})
                self._listener.daemon = True
                self._listener.start()
                return True
            except Exception:
                self._listener = None
                return False

    def stop_hotkey_listener(self) -> None:
        with self._lock:
            if self._listener is not None:
                try:
                    self._listener.stop()
                except Exception:
                    pass
                self._listener = None


_RE_ENV_TOKEN = re.compile(
    r"(?:^|[\s/\\(\[])(\.env(?:\.[a-z0-9_-]+)?)(?=$|[\s\-—:)\]])",
    re.IGNORECASE,
)
_TEMPLATE_SUFFIXES = (".example", ".sample", ".template")


def match_sensitive_title_pattern(title: str, patterns: list[str]) -> str | None:
    """Return the matched sensitive title pattern if `title` is sensitive, else None.

    Refines `.env` matching to real env files (e.g. `.env`, `.env.local`, `.env.production`)
    while allowing template files ending in `.example`, `.sample`, or `.template`.
    """
    title_lower = title.strip().lower()
    if not title_lower:
        return None

    for pat in patterns:
        p = pat.strip().lower()
        if not p:
            continue
        if p == ".env":
            for m in _RE_ENV_TOKEN.finditer(title_lower):
                token = m.group(1)
                if not token.endswith(_TEMPLATE_SUFFIXES):
                    return p
        elif p in title_lower:
            return p
    return None


def has_unsaved_changes_title(title: str) -> bool:
    """Return True if window title indicates unsaved changes (e.g. leading '*' or '●')."""
    s = title.lstrip()
    return s.startswith("*") or s.startswith("●")


class SafetyGuard:
    """Enforces blocklist, confirmation gate, rate guard, step limit, and logging policy."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        kill_switch: KillSwitch | None = None,
        enable_disk_logging: bool = False,
        log_file_path: Path | None = None,
    ) -> None:
        self._cfg = config or SafetyConfig()
        self.kill_switch = kill_switch or KillSwitch(self._cfg.kill_switch_hotkey)
        self._enable_disk_logging = enable_disk_logging
        self._log_file_path = log_file_path or (Path.cwd() / "logs" / "paraglide_actions.log")

        self._action_timestamps: deque[float] = deque()
        self._log: deque[ActionLogEntry] = deque(maxlen=200)
        self._lock = threading.Lock()

        self._disk_logger: logging.Logger | None = None
        if self._enable_disk_logging:
            self._init_disk_logger()

    def _init_disk_logger(self) -> None:
        self._log_file_path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("paraglide.actions")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.FileHandler(self._log_file_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            logger.addHandler(handler)
        self._disk_logger = logger

    def matches_sensitive_title(self, title: str) -> str | None:
        """Return the matched sensitive title pattern if `title` is sensitive, else None."""
        return match_sensitive_title_pattern(title, self._cfg.all_sensitive_patterns())

    def is_window_blocked(self, window: WindowInfo | None) -> tuple[bool, str | None]:
        """Check blocklist apps, window titles, and sensitive title patterns at execution time."""
        if window is None:
            return False, None

        proc_lower = window.process_name.strip().lower()
        title_lower = window.title.strip().lower()

        for blocked_app in self._cfg.blocklist_apps:
            if blocked_app.strip().lower() == proc_lower and proc_lower:
                return (
                    True,
                    f'Window "{window.title}" blocked: app "{window.process_name}" is on the safety blocklist',
                )

        for blocked_title in self._cfg.blocklist_window_titles:
            bt = blocked_title.strip().lower()
            if bt and bt in title_lower:
                return (
                    True,
                    f'Window "{window.title}" blocked: matches blocklisted title "{blocked_title}"',
                )

        matched_pat = self.matches_sensitive_title(window.title)
        if matched_pat is not None:
            return (
                True,
                f'Window "{window.title}" blocked: matched sensitive title pattern "{matched_pat}"',
            )

        return False, None

    def needs_confirmation(
        self,
        action: Action,
        element: UIElement | None,
        window: WindowInfo | None,
    ) -> tuple[bool, str | None]:
        """Return (True, reason) if the action is destructive or in a sensitive window."""
        if window is not None:
            if action.type != "launch_app":
                matched_pat = self.matches_sensitive_title(window.title)
                if matched_pat is not None:
                    return (
                        True,
                        f'Window "{window.title}" matched sensitive title pattern "{matched_pat}"',
                    )
            if action.type == "hotkey" and (action.value or "").lower() == "alt+f4":
                if has_unsaved_changes_title(window.title):
                    return (
                        True,
                        f'Window "{window.title}" appears to have unsaved changes',
                    )

        haystack_parts: list[str] = []
        if element is not None:
            if element.name:
                haystack_parts.append(element.name.lower())
            haystack_parts.append(element.role.value.lower())
            if element.is_password:
                return True, "Target element is a password field"
        if action.value and action.type in ("invoke", "launch_app", "hotkey"):
            haystack_parts.append(action.value.lower())

        haystack = " ".join(haystack_parts)
        for kw in self._cfg.confirm_keywords:
            if self._contains_keyword(haystack, kw):
                return True, f'Target matches destructive/sensitive keyword "{kw}"'

        return False, None

    @staticmethod
    def _contains_keyword(text: str, keyword: str) -> bool:
        kw = keyword.strip().lower()
        if not kw or not text:
            return False
        pattern = r"\b" + re.escape(kw) + r"\b"
        return re.search(pattern, text) is not None

    def wait_for_rate_limit(self) -> bool:
        """Enforce max_actions_per_second. Returns False if kill switch aborts while waiting."""
        max_aps = self._cfg.max_actions_per_second
        if max_aps <= 0:
            return not self.kill_switch.is_aborted()

        window_s = 1.0
        max_count = max(1, int(max_aps))

        while True:
            if self.kill_switch.is_aborted():
                return False
            now = time.monotonic()
            with self._lock:
                while self._action_timestamps and (now - self._action_timestamps[0]) >= window_s:
                    self._action_timestamps.popleft()
                if len(self._action_timestamps) < max_count:
                    self._action_timestamps.append(now)
                    return True
                sleep_for = window_s - (now - self._action_timestamps[0])
            time.sleep(min(0.02, max(0.005, sleep_for)))

    @property
    def max_steps_per_command(self) -> int:
        return self._cfg.max_steps_per_command

    @property
    def wait_cap_seconds(self) -> float:
        return self._cfg.wait_cap_seconds

    def record_log(
        self, action: Action, result: ActionResult, window_title: str = ""
    ) -> None:
        """Record action in memory; write to disk only if explicitly enabled."""
        entry = ActionLogEntry(
            window_title=window_title,
            action=action,
            result=result,
        )
        with self._lock:
            self._log.append(entry)
        if self._disk_logger is not None:
            self._disk_logger.info(
                "window=%r action=%s success=%s method=%s error=%r",
                window_title,
                action.model_dump_json(),
                result.success,
                result.method_used,
                result.error,
            )

    def get_log(self) -> list[ActionLogEntry]:
        with self._lock:
            return list(self._log)
