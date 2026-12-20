"""Unit tests for ASR correction, local system intents, 3-tier pipeline order, and STT fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from paraglide.actions import SafetyGuard
from paraglide.app import ParaglideController
from paraglide.audio.capture import normalize_audio_samples
from paraglide.audio.stt import FallbackSTT
from paraglide.config import ParaglideConfig
from paraglide.platform.base import (
    AccessibilityBackend,
    EventCallback,
    InteractableRole,
    Rect,
    UIElement,
    WindowInfo,
)
from paraglide.router.asr_correction import ASRCorrector
from paraglide.router.system_intents import (
    SystemIntentExecutor,
    SystemIntentRouter,
    VK_MEDIA_NEXT_TRACK,
    VK_MEDIA_PLAY_PAUSE,
    VK_MEDIA_PREV_TRACK,
    VK_MEDIA_STOP,
)
from paraglide.tree.cache import TreeCache
from paraglide.ui.overlay import ParaglideOverlay


class _MockSystemBackend:
    def __init__(self, brightness_supported: bool = True) -> None:
        self.volume = 50
        self.muted = False
        self.brightness = 70
        self.brightness_supported = brightness_supported
        self.media_keys: list[int] = []
        self.hotkeys: list[str] = []
        self.locked = False

    def get_time_str(self) -> str:
        return "1:30 PM"

    def get_date_str(self) -> str:
        return "Saturday, 19 December 2026"

    def get_day_str(self) -> str:
        return "Saturday"

    def get_month_str(self) -> str:
        return "December 2026"

    def change_volume(self, delta: int) -> tuple[bool, str]:
        self.volume = max(0, min(100, self.volume + delta))
        return True, f"Volume {self.volume}%"

    def set_volume(self, level: int) -> tuple[bool, str]:
        self.volume = max(0, min(100, level))
        return True, f"Volume {self.volume}%"

    def set_mute(self, muted: bool) -> tuple[bool, str]:
        self.muted = muted
        return True, "Muted" if muted else f"Unmuted (Volume {self.volume}%)"

    def send_media_key(self, vk_code: int) -> bool:
        self.media_keys.append(vk_code)
        return True

    def change_brightness(self, delta: int) -> tuple[bool, str]:
        if not self.brightness_supported:
            return False, "This display does not support software brightness control (no DDC/CI)"
        self.brightness = max(0, min(100, self.brightness + delta))
        return True, f"Brightness {self.brightness}%"

    def set_brightness(self, level: int) -> tuple[bool, str]:
        if not self.brightness_supported:
            return False, "This display does not support software brightness control (no DDC/CI)"
        self.brightness = max(0, min(100, level))
        return True, f"Brightness {self.brightness}%"

    def send_desktop_hotkey(self, keys: str) -> None:
        self.hotkeys.append(keys)

    def lock_screen(self) -> bool:
        self.locked = True
        return True

    def get_battery_status(self) -> str:
        return "Battery 88% (charging)"

    def get_wifi_status(self) -> str:
        return "Wi-Fi is on (connected to HomeNet)"


def test_asr_correction_and_learning(tmp_path: Path) -> None:
    corr_file = tmp_path / "corrections.json"
    corrector = ASRCorrector(
        app_aliases={"notepad": "notepad.exe", "chrome": "chrome.exe"},
        installed_apps=["Notes", "NordVPN"],
        corrections_path=corr_file,
    )

    assert corrector.correct("open note pad").corrected_text.lower() == "open notepad"
    assert corrector.correct("open not a pad").corrected_text.lower() == "open notepad"
    assert corrector.correct("oh pen chrome").corrected_text.lower() == "open chrome"

    # Ambiguous / [60, 80) range produces candidate chips
    res_ambig = corrector.correct("open nord bag")
    assert res_ambig.status == "ambiguous"
    assert len(res_ambig.candidates) >= 1

    # Learn from user confirmation and verify persistence across reload
    corrector.learn_correction("nord bag", "notepad")
    reloaded = ASRCorrector(
        app_aliases={"notepad": "notepad.exe", "chrome": "chrome.exe"},
        installed_apps=["Notes", "NordVPN"],
        corrections_path=corr_file,
    )
    res_learned = reloaded.correct("open nord bag")
    assert res_learned.status == "ok"
    assert res_learned.corrected_text == "open notepad"


def test_system_intents_all_phrases_and_variants() -> None:
    router = SystemIntentRouter()
    sys_backend = _MockSystemBackend()
    executor = SystemIntentExecutor(backend=sys_backend, safety=SafetyGuard())

    cases = [
        ("what time is it", "1:30 PM"),
        ("please tell me the time", "1:30 PM"),
        ("what is the date", "Saturday, 19 December 2026"),
        ("what day is it", "Saturday"),
        ("what's today's date", "Saturday, 19 December 2026"),
        ("what month is it", "December 2026"),
        ("volume up", "Volume 60%"),
        ("turn up music", "Volume 70%"),
        ("turn down the volume", "Volume 60%"),
        ("volume to forty", "Volume 40%"),
        ("set volume 30 percent", "Volume 30%"),
        ("mute", "Muted"),
        ("unmute", "Unmuted (Volume 30%)"),
        ("pause", "Play/Pause"),
        ("resume", "Play/Pause"),
        ("stop", "Stopped media"),
        ("next song", "Next track"),
        ("previous track", "Previous track"),
        ("skip", "Next track"),
        ("brightness up", "Brightness 80%"),
        ("make it brighter", "Brightness 90%"),
        ("turn down the brightness", "Brightness 80%"),
        ("brightness to 50", "Brightness 50%"),
        ("battery level", "Battery 88% (charging)"),
        ("is wifi on", "Wi-Fi is on (connected to HomeNet)"),
    ]

    for phrase, expected_msg in cases:
        m = router.match(phrase)
        assert m is not None, f"Expected match for {phrase!r}"
        res, msg = executor.execute(m)
        assert res.success is True
        assert msg == expected_msg

    assert sys_backend.media_keys == [
        VK_MEDIA_PLAY_PAUSE,
        VK_MEDIA_PLAY_PAUSE,
        VK_MEDIA_STOP,
        VK_MEDIA_NEXT_TRACK,
        VK_MEDIA_PREV_TRACK,
        VK_MEDIA_NEXT_TRACK,
    ]

    # Window & desktop intents
    for phrase, expected_hk in [
        ("minimize", "win+down"),
        ("maximize", "win+up"),
        ("snap left", "win+left"),
        ("snap right", "win+right"),
        ("show desktop", "win+d"),
        ("switch window", "alt+tab"),
        ("new tab", "ctrl+t"),
        ("close tab", "ctrl+w"),
        ("reopen tab", "ctrl+shift+t"),
        ("refresh", "f5"),
        ("go back", "alt+left"),
        ("go forward", "alt+right"),
    ]:
        m = router.match(phrase)
        assert m is not None
        res, _ = executor.execute(m)
        assert res.success is True
        assert sys_backend.hotkeys[-1] == expected_hk

    # Lock screen requires confirmation
    m_lock = router.match("lock screen")
    assert m_lock is not None and m_lock.requires_confirmation is True
    res_denied, _ = executor.execute(m_lock, confirm_cb=lambda *_: False)
    assert res_denied.success is False
    assert sys_backend.locked is False
    res_ok, _ = executor.execute(m_lock, confirm_cb=lambda *_: True)
    assert res_ok.success is True
    assert sys_backend.locked is True

    # External display without DDC/CI reports clear error
    sys_backend.brightness_supported = False
    m_bright = router.match("brightness down")
    assert m_bright is not None
    res_b, msg_b = executor.execute(m_bright)
    assert res_b.success is False
    assert "DDC/CI" in msg_b

    # Unrelated sentences return no match
    assert router.match("find the quarterly report and email it to Alex") is None
    assert router.match("click Volume") is None


def test_pipeline_order_system_vs_ui() -> None:
    app = QApplication.instance() or QApplication([])

    class _StubBackend(AccessibilityBackend):
        def __init__(self) -> None:
            self.win = WindowInfo(handle=1, title="App", process_name="app.exe", pid=10)
            self.invoked = False

        def get_foreground_window(self) -> WindowInfo | None:
            return self.win

        def scan_foreground_elements(self, window_handle: int | None = None) -> list[UIElement]:
            return [
                UIElement(
                    id=1,
                    runtime_id=(1, 1),
                    role=InteractableRole.BUTTON,
                    name="Volume",
                    automation_id="vol",
                    rect=Rect(0, 0, 50, 30),
                    enabled=True,
                )
            ]

        def read_element_by_runtime_id(
            self, runtime_id: tuple[int, ...], window_handle: int | None = None
        ) -> UIElement | None:
            return self.scan_foreground_elements()[0]

        def get_focused_runtime_id(self) -> tuple[int, ...] | None:
            return None

        def subscribe_events(self, callback: EventCallback) -> None:
            pass

        def unsubscribe_events(self) -> None:
            pass

        def list_windows(self) -> list[WindowInfo]:
            return [self.win]

        def perform_uia_action(
            self,
            runtime_id: tuple[int, ...],
            action_type: str,
            value: str | None = None,
            window_handle: int | None = None,
        ) -> tuple[bool, str, str | None]:
            self.invoked = True
            return True, "uia:Invoke", None

        def simulate_click(self, x: int, y: int) -> None:
            pass

        def simulate_type_text(self, text: str) -> None:
            pass

        def simulate_hotkey(self, keys: str) -> None:
            pass

        def simulate_scroll(self, direction: str, amount: int = 3) -> None:
            pass

        def focus_window(self, window_handle: int) -> bool:
            return True

        def launch_app(
            self,
            app_name: str,
            target_process: str | None = None,
            args: list[str] | None = None,
            sensitive_patterns: list[str] | None = None,
            allow_start_search_fallback: bool = False,
        ) -> tuple[bool, str, str | None]:
            return False, "app_not_found", "not found"

    backend = _StubBackend()
    cfg = ParaglideConfig()
    cache = TreeCache(backend, cfg.tree, cfg.safety)
    cache.refresh_full()
    overlay = ParaglideOverlay()
    sys_backend = _MockSystemBackend()

    ctrl = ParaglideController(
        cfg=cfg,
        backend=backend,
        tree_cache=cache,
        overlay=overlay,
        system_backend=sys_backend,
    )

    # Tier 1 system intent never invokes UI button
    r_sys = ctrl.process_command("what time is it")
    assert len(r_sys) == 1
    assert r_sys[0].method_used == "system:time"
    assert backend.invoked is False

    # Tier 2 click command never matches system intent
    r_ui = ctrl.process_command("click Volume")
    assert len(r_ui) == 1
    assert r_ui[0].method_used == "uia:Invoke"
    assert backend.invoked is True
    overlay.close()
    app.processEvents()


def test_stt_fallback_and_audio_normalization() -> None:
    class _FailingGroq:
        def warmup(self) -> None:
            pass

        def transcribe(
            self, audio: np.ndarray, initial_prompt: str | None = None, hotwords: str | None = None
        ) -> str:
            raise RuntimeError("429 Too Many Requests")

    class _LocalStub:
        def warmup(self) -> None:
            pass

        def transcribe(
            self, audio: np.ndarray, initial_prompt: str | None = None, hotwords: str | None = None
        ) -> str:
            return "open notepad"

    fb = FallbackSTT(local_stt=_LocalStub(), groq_stt=_FailingGroq(), force_local=False)
    out = fb.transcribe(np.zeros(1600, dtype=np.float32))
    assert out == "open notepad"
    assert fb.last_provider_used == "local"

    # Audio normalization: int16 stereo 32kHz -> float32 mono 16kHz
    stereo_i16 = np.full((3200, 2), 16384, dtype=np.int16)
    norm = normalize_audio_samples(stereo_i16, source_rate=32000, target_rate=16000)
    assert norm.dtype == np.float32
    assert norm.ndim == 1
    assert norm.size == 1600
    assert np.allclose(norm, 0.5, atol=1e-3)
