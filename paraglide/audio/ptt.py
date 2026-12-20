"""Global push-to-talk key listener and typed-fallback hotkey listener via pynput."""

from __future__ import annotations

import threading
from typing import Any, Callable


def _resolve_pynput_key(key_name: str) -> Any:
    from pynput import keyboard

    name = key_name.strip().lower()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    return keyboard.Key.ctrl_r


class PushToTalkListener:
    """Listens for hold-to-talk key press/release and typed-fallback hotkey."""

    def __init__(
        self,
        ptt_key_name: str = "ctrl_r",
        typed_fallback_hotkey: str = "<ctrl>+<shift>+<space>",
        on_ptt_down: Callable[[], None] | None = None,
        on_ptt_up: Callable[[], None] | None = None,
        on_typed_fallback: Callable[[], None] | None = None,
    ) -> None:
        self._ptt_key_name = ptt_key_name
        self._typed_hotkey = typed_fallback_hotkey
        self._on_ptt_down = on_ptt_down
        self._on_ptt_up = on_ptt_up
        self._on_typed_fallback = on_typed_fallback

        self._key_listener: Any = None
        self._hotkey_listener: Any = None
        self._is_down = False
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start global key and hotkey listeners."""
        from pynput import keyboard

        target_key = _resolve_pynput_key(self._ptt_key_name)

        def on_press(key: Any) -> None:
            if key == target_key:
                fire = False
                with self._lock:
                    if not self._is_down:
                        self._is_down = True
                        fire = True
                if fire and self._on_ptt_down is not None:
                    self._on_ptt_down()

        def on_release(key: Any) -> None:
            if key == target_key:
                fire = False
                with self._lock:
                    if self._is_down:
                        self._is_down = False
                        fire = True
                if fire and self._on_ptt_up is not None:
                    self._on_ptt_up()

        self._key_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._key_listener.daemon = True
        self._key_listener.start()

        if self._on_typed_fallback is not None and self._typed_hotkey:
            try:
                self._hotkey_listener = keyboard.GlobalHotKeys(
                    {self._typed_hotkey: self._on_typed_fallback}
                )
                self._hotkey_listener.daemon = True
                self._hotkey_listener.start()
            except Exception:
                self._hotkey_listener = None

    def stop(self) -> None:
        """Stop global listeners."""
        if self._key_listener is not None:
            try:
                self._key_listener.stop()
            except Exception:
                pass
            self._key_listener = None
        if self._hotkey_listener is not None:
            try:
                self._hotkey_listener.stop()
            except Exception:
                pass
            self._hotkey_listener = None

    def rebind(
        self,
        ptt_key_name: str,
        typed_fallback_hotkey: str | None = None,
    ) -> None:
        """Stop and restart listeners with a new PTT key/hotkey without restarting Paraglide."""
        self.stop()
        self._ptt_key_name = ptt_key_name
        if typed_fallback_hotkey is not None:
            self._typed_hotkey = typed_fallback_hotkey
        with self._lock:
            self._is_down = False
        self.start()
