"""Main application controller: 3-tier pipeline (System Intents -> UI Fast Path -> LLM stub)."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from paraglide.actions import Action, ActionExecutor, ActionResult, KillSwitch, SafetyGuard
from paraglide.audio import (
    FallbackSTT,
    FasterWhisperSTT,
    GroqWhisperSTT,
    MicCapture,
    PushToTalkListener,
    STTBackend,
    normalize_transcript,
    parse_confirmation_speech,
)
from paraglide.config import ParaglideConfig, get_api_key
from paraglide.llm import (
    COOLING_DOWN_MESSAGE,
    GatePayload,
    LLMRouter,
    TierResults,
    build_router_from_config,
    needs_llm,
    request_llm,
)
from paraglide.platform.base import AccessibilityBackend, UIElement, WindowInfo
from paraglide.router import (
    ASRCorrector,
    FastPathMatcher,
    SystemControlBackend,
    SystemIntentExecutor,
    SystemIntentRouter,
    WindowsSystemBackend,
    list_start_menu_app_names,
    suggest_commands,
)
from paraglide.router.slow_path import SlowPathDispatcher
from paraglide.tree.cache import TreeCache
from paraglide.ui.overlay import ParaglideOverlay, ParaglideTray, TypedFallbackDialog

_COMMAND_VOCAB_PROMPT = (
    "open, close, click, type, scroll, switch to, next line, new line, "
    "volume up, volume down, volume to, mute, unmute, play, pause, next song, "
    "previous song, brightness up, brightness down, what time is it, what date is it, "
    "what day is it, battery level, is wifi on, minimize, maximize, new tab, close tab"
)

_ORDINAL_MAP = {
    "first": 0,
    "1": 0,
    "one": 0,
    "second": 1,
    "2": 1,
    "two": 1,
    "third": 2,
    "3": 2,
    "three": 2,
}


class ParaglideController(QObject):
    """Coordinates audio/STT, ASR correction, 3-tier routing, and the non-activating overlay."""

    sig_idle = Signal()
    sig_listening = Signal(str)
    sig_audio_level = Signal(float)
    sig_thinking = Signal(str)
    sig_acting = Signal(str)
    sig_error = Signal(str)
    sig_heard = Signal(str)
    sig_notice = Signal(str)
    sig_system_result = Signal(str)
    sig_last_result = Signal(bool, str, str, str)
    sig_slow_status = Signal(str, int, int, str, str)
    sig_confirm_request = Signal(str, str)
    sig_show_suggestions = Signal(str, list)
    sig_unknown = Signal(str, list)
    sig_open_typed_fallback = Signal(int)

    def __init__(
        self,
        cfg: ParaglideConfig,
        backend: AccessibilityBackend,
        tree_cache: TreeCache,
        overlay: ParaglideOverlay,
        stt: STTBackend | None = None,
        mic: MicCapture | None = None,
        ptt: PushToTalkListener | None = None,
        typed_dialog: TypedFallbackDialog | None = None,
        tray: ParaglideTray | None = None,
        system_backend: SystemControlBackend | None = None,
        asr_corrector: ASRCorrector | None = None,
        llm_router: LLMRouter | None = None,
        debug_audio: bool = False,
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._backend = backend
        self._cache = tree_cache
        self._overlay = overlay
        self._typed_dialog = typed_dialog
        self._tray = tray

        self._kill_switch = KillSwitch(cfg.safety.kill_switch_hotkey)
        self._safety = SafetyGuard(
            config=cfg.safety,
            kill_switch=self._kill_switch,
            enable_disk_logging=cfg.general.enable_logging,
        )
        self._executor = ActionExecutor(
            backend=backend,
            tree_cache=tree_cache,
            safety=self._safety,
            allow_start_search_fallback=cfg.router.allow_start_search_fallback,
        )
        self._matcher = FastPathMatcher(cfg.router)
        self._sys_router = SystemIntentRouter(
            disabled_intents=cfg.router.disable_system_intents
        )
        self._sys_executor = SystemIntentExecutor(
            backend=system_backend or WindowsSystemBackend(hotkey_fn=backend.simulate_hotkey),
            safety=self._safety,
            volume_step=cfg.audio.volume_step,
            brightness_step=cfg.audio.brightness_step,
            speak_replies=cfg.audio.speak_replies,
            ui_backend=backend,
            tree_cache=tree_cache,
        )
        self._llm_router = llm_router or build_router_from_config(
            cfg.llm, local_only=cfg.general.local_only
        )
        self._pending_slot_family: str | None = None
        self._slow_path = SlowPathDispatcher(
            llm_router=self._llm_router,
            backend=backend,
            tree_cache=tree_cache,
            executor=self._executor,
            safety=self._safety,
            llm_config=cfg.llm,
            tree_config=cfg.tree,
            local_only=cfg.general.local_only,
        )

        self._installed_apps: list[str] = []
        self._asr_corrector = asr_corrector or ASRCorrector(
            app_aliases=cfg.router.app_aliases,
            installed_apps=[],
            corrections_path=cfg.router.corrections_path,
        )

        self._local_stt: FasterWhisperSTT | None = None
        if stt is not None:
            self._stt: STTBackend = stt
        else:
            local_stt = FasterWhisperSTT(
                model_size=cfg.audio.whisper_model,
                compute_type=cfg.audio.whisper_compute_type,
                language=cfg.audio.language,
                beam_size=cfg.audio.whisper_beam_size,
                vad_pause_ms=cfg.audio.vad_pause_ms,
                vad_pad_ms=cfg.audio.vad_pad_ms,
                sample_rate=cfg.audio.sample_rate,
            )
            self._local_stt = local_stt
            groq_key = get_api_key("GROQ_API_KEY")
            force_local = cfg.audio.stt_provider in ("local", "faster-whisper")
            groq_stt = (
                GroqWhisperSTT(
                    api_key=groq_key,
                    endpoint=cfg.llm.groq.stt_endpoint,
                    model=cfg.llm.groq.stt_model,
                    language=cfg.audio.language,
                    timeout_seconds=cfg.audio.groq_stt_timeout_seconds,
                    vad_pause_ms=cfg.audio.vad_pause_ms,
                    vad_pad_ms=cfg.audio.vad_pad_ms,
                    sample_rate=cfg.audio.sample_rate,
                )
                if (groq_key and not force_local)
                else None
            )
            self._stt = FallbackSTT(local_stt=local_stt, groq_stt=groq_stt, force_local=force_local)

        self._mic: MicCapture = mic or MicCapture(
            sample_rate=cfg.audio.sample_rate,
            ring_buffer_ms=cfg.audio.ring_buffer_ms,
            level_callback=self.sig_audio_level.emit,
            debug_audio=debug_audio,
            device=cfg.audio.mic_device,
        )
        self._ptt: PushToTalkListener | None = ptt

        self._context_window: WindowInfo | None = None
        self._confirm_lock = threading.Lock()
        self._confirm_event = threading.Event()
        self._confirm_result = False
        self._awaiting_confirmation = False

        # Pending ASR suggestion state: (verb, heard_target, candidates, context_window)
        self._pending_suggestion: tuple[str, str, list[str], WindowInfo | None] | None = None

        self._connect_signals()

    def _connect_signals(self) -> None:
        self.sig_idle.connect(self._overlay.set_idle)
        self.sig_listening.connect(self._overlay.set_listening)
        self.sig_audio_level.connect(self._overlay.set_audio_level)
        self.sig_thinking.connect(self._overlay.set_thinking)
        self.sig_acting.connect(self._overlay.set_acting)
        self.sig_error.connect(self._overlay.set_error)
        self.sig_heard.connect(self._overlay.set_heard)
        self.sig_notice.connect(self._overlay.set_notice)
        self.sig_system_result.connect(self._overlay.set_system_result)
        self.sig_last_result.connect(self._overlay.set_last_result)
        self.sig_slow_status.connect(self._overlay.set_slow_path_status)
        self.sig_confirm_request.connect(self._overlay.show_confirmation)
        self.sig_show_suggestions.connect(self._overlay.show_suggestions)
        self.sig_unknown.connect(self._overlay.set_unknown)

        self._overlay.stop_clicked.connect(self._kill_switch.abort)
        self._overlay.confirmation_answered.connect(self._resolve_confirmation)
        self._overlay.suggestion_selected.connect(self._on_suggestion_picked)

        if self._typed_dialog is not None:
            self.sig_open_typed_fallback.connect(self._typed_dialog.open_for_window)
            self._typed_dialog.submitted.connect(self._on_typed_submitted)
            self._typed_dialog.cancelled.connect(self._on_typed_cancelled)

    def start(self) -> None:
        """Start tree cache, kill switch, mic stream, app discovery, STT warmup, and PTT."""
        self._cache.start()
        self._kill_switch.start_hotkey_listener()

        self._overlay.show()
        self.sig_thinking.emit("Loading voice model...")
        threading.Thread(target=self._safe_warmup, name="paraglide-stt-warmup", daemon=True).start()

        try:
            self._mic.start_stream()
        except Exception as exc:
            self.sig_error.emit(f"Mic unavailable: {exc}")

        if self._ptt is None:
            self._ptt = PushToTalkListener(
                ptt_key_name=self._cfg.audio.push_to_talk_key,
                typed_fallback_hotkey=self._cfg.audio.typed_fallback_hotkey,
                on_ptt_down=self.on_ptt_down,
                on_ptt_up=self.on_ptt_up,
                on_typed_fallback=self._on_typed_hotkey,
            )
        self._ptt.start()
        if self._tray is not None:
            self._tray.show()

    def stop(self) -> None:
        """Stop all background listeners and streams cleanly."""
        if self._ptt is not None:
            self._ptt.stop()
        self._mic.stop_stream()
        self._kill_switch.stop_hotkey_listener()
        self._cache.stop()
        self._slow_path.memory.clear()
        if self._tray is not None:
            self._tray.hide()

    def apply_config(self, new_cfg: ParaglideConfig) -> list[str]:
        """Apply updated settings live where possible; return list of restart-required items."""
        old_cfg = self._cfg
        self._cfg = new_cfg
        restart_needed: list[str] = []

        # UI theme & position
        self._overlay.set_theme(new_cfg.general.theme)
        self._overlay.set_position(new_cfg.general.overlay_position)
        self._overlay._confirm_timeout_ms = int(
            max(2.0, new_cfg.safety.confirm_timeout_seconds) * 1000
        )

        # Hold-to-talk key & kill switch (live rebind)
        if self._ptt is not None and (
            new_cfg.audio.push_to_talk_key != old_cfg.audio.push_to_talk_key
            or new_cfg.audio.typed_fallback_hotkey != old_cfg.audio.typed_fallback_hotkey
        ):
            self._ptt.rebind(
                new_cfg.audio.push_to_talk_key,
                typed_fallback_hotkey=new_cfg.audio.typed_fallback_hotkey,
            )

        if new_cfg.safety.kill_switch_hotkey != old_cfg.safety.kill_switch_hotkey:
            self._kill_switch.stop_hotkey_listener()
            self._kill_switch = GlobalKillSwitch(
                hotkey=new_cfg.safety.kill_switch_hotkey
            )
            self._kill_switch.start_hotkey_listener()

        # Microphone device
        if new_cfg.audio.mic_device != old_cfg.audio.mic_device:
            self._mic.set_device(new_cfg.audio.mic_device)

        # Safety, executor, routers (live)
        self._safety = SafetyGuard(
            new_cfg.safety,
            kill_switch=self._kill_switch,
            enable_disk_logging=new_cfg.general.enable_logging,
        )
        self._executor = ActionExecutor(
            backend=self._backend,
            tree_cache=self._cache,
            safety=self._safety,
            allow_start_search_fallback=new_cfg.router.allow_start_search_fallback,
        )
        self._matcher = FastPathMatcher(new_cfg.router)
        self._sys_router = SystemIntentRouter(
            disabled_intents=new_cfg.router.disable_system_intents
        )
        self._sys_executor._safety = self._safety
        self._sys_executor._volume_step = new_cfg.audio.volume_step
        self._sys_executor._brightness_step = new_cfg.audio.brightness_step
        self._sys_executor._speak_replies = new_cfg.audio.speak_replies

        # LLM router & slow path (preserve RAM session memory)
        mem = self._slow_path.memory
        self._llm_router = build_router_from_config(
            new_cfg.llm, local_only=new_cfg.general.local_only
        )
        self._slow_path = SlowPathDispatcher(
            llm_router=self._llm_router,
            backend=self._backend,
            tree_cache=self._cache,
            executor=self._executor,
            safety=self._safety,
            llm_config=new_cfg.llm,
            tree_config=new_cfg.tree,
            session_memory=mem,
            local_only=new_cfg.general.local_only,
        )

        # STT provider switch (live) vs Whisper model size (restart required)
        if self._local_stt is not None:
            groq_key = get_api_key("GROQ_API_KEY")
            force_local = new_cfg.audio.stt_provider in ("local", "faster-whisper")
            groq_stt = (
                GroqWhisperSTT(
                    api_key=groq_key,
                    endpoint=new_cfg.llm.groq.stt_endpoint,
                    model=new_cfg.llm.groq.stt_model,
                    language=new_cfg.audio.language,
                    timeout_seconds=new_cfg.audio.groq_stt_timeout_seconds,
                    vad_pause_ms=new_cfg.audio.vad_pause_ms,
                    vad_pad_ms=new_cfg.audio.vad_pad_ms,
                    sample_rate=new_cfg.audio.sample_rate,
                )
                if (groq_key and not force_local)
                else None
            )
            self._stt = FallbackSTT(
                local_stt=self._local_stt, groq_stt=groq_stt, force_local=force_local
            )

        if new_cfg.audio.whisper_model != old_cfg.audio.whisper_model:
            restart_needed.append("Local Whisper model size")
        if new_cfg.audio.sample_rate != old_cfg.audio.sample_rate:
            restart_needed.append("Audio sample rate")

        return restart_needed

    def clear_learned_corrections(self) -> None:
        """Clear in-memory and on-disk learned ASR corrections."""
        self._asr_corrector._learned.clear()
        p = self._asr_corrector._corrections_path
        if p is not None and p.is_file():
            try:
                p.unlink()
            except Exception:
                pass

    def clear_session_memory(self) -> None:
        """Clear RAM-only slow-path session memory."""
        self._slow_path.memory.clear()

    def _safe_warmup(self) -> None:
        try:
            self._installed_apps = list_start_menu_app_names()
            self._asr_corrector.set_installed_apps(self._installed_apps)
            self._stt.warmup()
            self.sig_idle.emit()
        except Exception as exc:
            self.sig_error.emit(f"Voice model error: {exc}")

    @property
    def context_window(self) -> WindowInfo | None:
        return self._context_window

    def on_ptt_down(self) -> None:
        """Capture current foreground HWND (ignoring Paraglide's own windows) and start recording."""
        fg = self._backend.get_foreground_window()
        if fg is not None and not self._backend.is_own_window(fg):
            self._context_window = fg
        elif fg is not None and self._backend.is_own_window(fg):
            if self._context_window is not None and self._backend.is_own_window(self._context_window):
                self._context_window = None

        self._mic.start_recording()
        self.sig_listening.emit("Listening...")

    def on_ptt_up(self) -> None:
        """Stop recording and run VAD + STT + 3-tier routing in a worker thread."""
        audio = self._mic.stop_recording()
        self.sig_thinking.emit("Transcribing...")
        threading.Thread(
            target=self._transcribe_and_dispatch,
            args=(audio, self._context_window),
            name="paraglide-stt-worker",
            daemon=True,
        ).start()

    def _build_bias_prompts(self) -> tuple[str, str]:
        """Build (initial_prompt, hotwords) from command vocab, installed apps, and open windows."""
        snap = self._cache.get_snapshot()
        app_names: list[str] = list(self._cfg.router.app_aliases.keys())
        app_names.extend(self._installed_apps[:25])

        if not snap.is_blocked:
            if snap.window and snap.window.title:
                app_names.append(snap.window.title[:40])
            for el in snap.elements[:10]:
                if el.name.strip():
                    app_names.append(el.short_name(25))

        seen: set[str] = set()
        dedup_apps: list[str] = []
        for a in app_names:
            low = a.strip().lower()
            if low and low not in seen:
                seen.add(low)
                dedup_apps.append(a.strip())

        hotwords = ", ".join(dedup_apps[:30])
        initial_prompt = f"{_COMMAND_VOCAB_PROMPT}. Apps: {hotwords}"
        return initial_prompt, hotwords

    def _transcribe_and_dispatch(
        self, audio: np.ndarray, captured_window: WindowInfo | None
    ) -> None:
        prompt, hotwords = self._build_bias_prompts()
        try:
            raw = self._stt.transcribe(audio, initial_prompt=prompt, hotwords=hotwords)
        except TypeError:
            # Support 2-arg mock STT signatures in tests
            raw = self._stt.transcribe(audio, initial_prompt=prompt)
        except Exception as exc:
            self.sig_error.emit(f"STT error: {exc}")
            return

        text = normalize_transcript(raw)
        if self._awaiting_confirmation:
            ans = parse_confirmation_speech(text)
            if ans is not None:
                self._resolve_confirmation(ans)
            else:
                self.sig_listening.emit(f'Say "yes" or "no" (heard: {text or "..."})')
            return

        if self._pending_suggestion is not None:
            low = text.lower()
            if low in _ORDINAL_MAP:
                self._on_suggestion_picked(_ORDINAL_MAP[low])
                return
            if low in ("cancel", "no", "never mind"):
                self._pending_suggestion = None
                self.sig_idle.emit()
                return

        if not text:
            self.sig_idle.emit()
            return

        self.process_command(text, context_window=captured_window)

    def _on_suggestion_picked(self, idx: int) -> None:
        pending = self._pending_suggestion
        self._pending_suggestion = None
        if pending is None:
            return
        verb, heard_target, candidates, ctx_win = pending
        if 0 <= idx < len(candidates):
            chosen = candidates[idx]
            self._asr_corrector.learn_correction(heard_target, chosen)
            threading.Thread(
                target=self.process_command,
                args=(f"{verb} {chosen}", ctx_win),
                kwargs={"skip_asr_correction": True},
                daemon=True,
            ).start()
        else:
            self.sig_idle.emit()

    def process_command(
        self,
        text: str,
        context_window: WindowInfo | None = None,
        skip_asr_correction: bool = False,
    ) -> list[ActionResult]:
        """Run 3-tier pipeline: normalize -> ASR correction -> (1) system -> (2) UI -> (3) LLM stub."""
        self._kill_switch.reset()
        self.sig_heard.emit(text)
        self.sig_acting.emit(text)

        effective_text = text
        if (
            not skip_asr_correction
            and self._pending_slot_family is None
            and self._sys_router.route(text).status == "none"
        ):
            windows = self._backend.list_windows()
            asr_res = self._asr_corrector.correct(text, windows=windows)
            if asr_res.status == "ambiguous" and asr_res.candidates:
                cand_names = [c for c, _ in asr_res.candidates]
                verb = asr_res.corrected_text.split(" ", 1)[0]
                self._pending_suggestion = (
                    verb,
                    asr_res.heard_target,
                    cand_names,
                    context_window,
                )
                self.sig_show_suggestions.emit(
                    f'Did you mean: {" / ".join(cand_names)}?',
                    cand_names,
                )
                return []
            effective_text = asr_res.corrected_text

        # Handle pending local slot follow-up (e.g. user said 'set brightness to banana', then '50')
        if self._pending_slot_family is not None:
            pending_fam = self._pending_slot_family
            low_followup = effective_text.strip().lower()
            if low_followup in ("cancel", "never mind", "stop", "no"):
                self._pending_slot_family = None
                self.sig_idle.emit()
                return []
            follow_res = self._sys_router.resolve_follow_up(pending_fam, effective_text)
            if follow_res.status == "matched":
                self._pending_slot_family = None
                res, msg = self._sys_executor.execute(
                    follow_res, confirm_cb=self._overlay_confirm_cb
                )
                self.sig_last_result.emit(res.verified, "(system)", msg, "system")
                if res.success:
                    self.sig_system_result.emit(msg)
                else:
                    self.sig_error.emit(msg)
                return [res]
            # Still unparsable: stay local, ask again, never escalate to LLM
            prompt_msg = follow_res.follow_up_prompt or f"What {pending_fam} level, 0 to 100?"
            self.sig_error.emit(f"{follow_res.error_message or 'Invalid value'}. {prompt_msg}")
            return []

        # Tier 1: Local system intents (two-step family detection -> slot parsing)
        sys_res = self._sys_router.route(effective_text)
        if sys_res.status == "matched":
            res, msg = self._sys_executor.execute(
                sys_res, confirm_cb=self._overlay_confirm_cb
            )
            self.sig_last_result.emit(
                res.verified, "(system)", f"{msg} [{res.method_used}]", "system"
            )
            if res.success:
                self.sig_system_result.emit(msg)
            else:
                self.sig_error.emit(msg)
            return [res]

        if sys_res.status == "needs_slot":
            self._pending_slot_family = sys_res.family
            msg = sys_res.error_message or f"I understood {sys_res.family} but not the value"
            if sys_res.follow_up_prompt:
                msg = f"{msg}. {sys_res.follow_up_prompt}"
            self.sig_last_result.emit(False, "(system)", msg, "system")
            self.sig_error.emit(msg)
            return []

        if sys_res.status == "disabled":
            msg = f'"{sys_res.family or sys_res.intent}" is disabled in config.'
            self.sig_last_result.emit(False, "(system)", msg, "system")
            self.sig_error.emit(msg)
            return []

        # Tier 2: UI Fast Path
        segments = self._matcher.split_compound(effective_text)
        results: list[ActionResult] = []

        if len(segments) > 1:
            outcomes = self._executor.execute_compound(
                effective_text,
                matcher=self._matcher,
                confirm_cb=self._overlay_confirm_cb,
                context_window=context_window,
            )
            for seg, route_res, exec_res in outcomes:
                if exec_res is None:
                    if route_res.status == "slow_path":
                        nearest = suggest_commands(effective_text)
                        self.sig_unknown.emit(text, nearest)
                        self.sig_error.emit(
                            f"I didn't recognize that command; nearest: {', '.join(nearest)}"
                        )
                    else:
                        self.sig_error.emit(route_res.reason or f"Failed: {seg}")
                    return results
                results.append(exec_res)
                self.sig_last_result.emit(
                    exec_res.verified,
                    exec_res.foreground_window_title,
                    exec_res.method_used,
                    "UI",
                )
                if not exec_res.success:
                    self.sig_error.emit(exec_res.error or f"Failed: {seg}")
                    return results
            self._context_window = self._backend.get_foreground_window()
            self.sig_idle.emit()
            return results

        snap = self._cache.get_snapshot()
        cmd_low = effective_text.lower()
        need_windows = (
            cmd_low.startswith("switch to ")
            or cmd_low.startswith(("close ", "quit ", "exit ", "clear "))
            or any(prep in cmd_low for prep in (" in ", " inside ", " on ", " within "))
        )
        windows = self._backend.list_windows() if need_windows else None
        route_res = self._matcher.match(effective_text, snap.elements, windows=windows)

        # Tier 3: Strict LLM Gate (single entry point)
        if route_res.status == "slow_path":
            tier_results = TierResults(
                system_result=sys_res,
                fast_path_result=route_res,
                is_compound=(len(segments) > 1),
                compound_locally_valid=False,
                nearest_suggestions=suggest_commands(effective_text),
            )
            gate_decision = needs_llm(effective_text, tier_results)
            if not gate_decision.allowed or gate_decision.reason is None:
                local_msg = gate_decision.local_message or (
                    f"I didn't recognize that command; nearest: {', '.join(tier_results.nearest_suggestions)}"
                )
                self.sig_error.emit(local_msg)
                return results

            self.sig_thinking.emit(f"Using AI: {gate_decision.reason.value}")
            sp_res = request_llm(
                gate_decision.reason,
                GatePayload(
                    transcript=effective_text,
                    dispatcher=self._slow_path,
                    context_window=context_window,
                    confirm_cb=self._overlay_confirm_cb,
                    status_cb=lambda prov, st, mx, act_t, hint: self.sig_slow_status.emit(
                        prov, st, mx, act_t, hint
                    ),
                    notice_cb=lambda note: self.sig_notice.emit(note),
                    tiers_tried=gate_decision.tiers_tried,
                    element_count=len(snap.elements),
                ),
            )
            if sp_res.say:
                self.sig_system_result.emit(sp_res.say)
            if sp_res.success:
                self.sig_last_result.emit(
                    True,
                    context_window.title if context_window else "",
                    f"steps={sp_res.steps_run}",
                    f"AI ({sp_res.provider_used})",
                )
                if not sp_res.say:
                    self.sig_idle.emit()
            else:
                err_msg = sp_res.error or COOLING_DOWN_MESSAGE
                self.sig_last_result.emit(
                    False,
                    context_window.title if context_window else "",
                    err_msg,
                    f"AI ({sp_res.provider_used or 'unavailable'})",
                )
                self.sig_error.emit(err_msg)
            return sp_res.action_results
        if route_res.status == "error" or route_res.action is None:
            self.sig_error.emit(route_res.reason or "Command could not be matched")
            return results
        if route_res.status == "ambiguous":
            names = ", ".join(el.short_name(20) for el, _ in route_res.candidates[:3])
            self.sig_error.emit(f"Ambiguous: {names}")
            return results

        act = route_res.action
        if (
            act.target_window is None
            and context_window is not None
            and act.action_type not in ("launch_app", "switch_window")
        ):
            act.target_window = context_window

        exec_res = self._executor.execute_fast_path(
            act, confirm_cb=self._overlay_confirm_cb, matcher=self._matcher
        )
        results.append(exec_res)
        self.sig_last_result.emit(
            exec_res.verified, exec_res.foreground_window_title, exec_res.method_used, "UI"
        )
        if exec_res.success:
            if act.action_type in ("launch_app", "switch_window", "open_url"):
                fg = self._backend.get_foreground_window()
                if fg is not None and not self._backend.is_own_window(fg):
                    self._context_window = fg
            self.sig_idle.emit()
        else:
            self.sig_error.emit(exec_res.error or exec_res.method_used)
        return results

    def _overlay_confirm_cb(
        self,
        action: Action,
        element: UIElement | None,
        window: WindowInfo | None,
        reason: str,
    ) -> bool:
        desc = (
            f'[{element.id}] {element.role.value} "{element.short_name()}"'
            if element
            else f"{action.type} {action.value or ''}".strip()
        )
        with self._confirm_lock:
            self._confirm_event.clear()
            self._confirm_result = False
            self._awaiting_confirmation = True

        self.sig_confirm_request.emit(reason, desc)
        timeout = self._cfg.safety.confirm_timeout_seconds + 1.0
        self._confirm_event.wait(timeout=timeout)

        with self._confirm_lock:
            self._awaiting_confirmation = False
            return self._confirm_result

    def _resolve_confirmation(self, approved: bool) -> None:
        with self._confirm_lock:
            self._confirm_result = approved
            self._awaiting_confirmation = False
            self._confirm_event.set()

    def _on_typed_hotkey(self) -> None:
        fg = self._backend.get_foreground_window()
        prev_hwnd = fg.handle if (fg is not None and not self._backend.is_own_window(fg)) else 0
        self.sig_open_typed_fallback.emit(prev_hwnd)

    def _on_typed_submitted(self, text: str, prev_hwnd: int) -> None:
        def worker() -> None:
            ctx: WindowInfo | None = None
            if prev_hwnd:
                self._backend.focus_window(prev_hwnd)
                fg = self._backend.get_foreground_window()
                if fg is not None and fg.handle == prev_hwnd:
                    ctx = fg
            self.process_command(normalize_transcript(text), context_window=ctx)

        threading.Thread(target=worker, name="paraglide-typed-worker", daemon=True).start()

    def _on_typed_cancelled(self, prev_hwnd: int) -> None:
        if prev_hwnd:
            self._backend.focus_window(prev_hwnd)
