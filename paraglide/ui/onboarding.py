"""First-run 7-step PySide6 onboarding wizard for Paraglide."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWizard,
    QWizardPage,
)

from paraglide.audio.capture import MicCapture, list_input_devices
from paraglide.config import (
    ParaglideConfig,
    get_api_key,
    save_user_config,
    set_api_key,
)
from paraglide.llm.gate import test_provider_key

if TYPE_CHECKING:
    from paraglide.app import ParaglideController


class _PrivacyWizardPage(QWizardPage):
    """Privacy notice page requiring explicit user acknowledgement before proceeding."""

    def __init__(self, parent: QWizard | None = None) -> None:
        super().__init__(parent)
        self.setTitle("Privacy Notice")
        self.setSubTitle("Please review what stays on your PC and what can use the cloud.")

        layout = QVBoxLayout(self)
        body = QLabel(
            "<b>What NEVER leaves your PC:</b><br>"
            "• Screenshots (Paraglide never captures your screen).<br>"
            "• Password fields, blocked apps, and sensitive windows (.env, tokens, banking).<br>"
            "• Built-in commands (volume, brightness, media, Wi-Fi/Bluetooth, time, copy/paste, clicks).<br><br>"
            "<b>What goes to Groq / Gemini (only when enabled &amp; needed):</b><br>"
            "• Spoken audio for cloud transcription (if Groq Whisper is selected).<br>"
            "• Sanitized UI button labels/roles + your command when a complex task needs AI planning.",
            self,
        )
        body.setWordWrap(True)
        layout.addWidget(body)

        self.ack_chk = QCheckBox("I understand and acknowledge this privacy policy", self)
        self.ack_chk.toggled.connect(lambda _checked: self.completeChanged.emit())
        layout.addWidget(self.ack_chk)

    def isComplete(self) -> bool:
        return self.ack_chk.isChecked()


class OnboardingWizard(QWizard):
    """7-step first-run onboarding wizard (also re-runnable from Settings)."""

    sig_mic_level = Signal(float)
    sig_key_test = Signal(str, bool, str)
    sig_mic_phrase_result = Signal(str)

    def __init__(
        self,
        controller: ParaglideController | None = None,
        config: ParaglideConfig | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._cfg = (
            controller._cfg.model_copy(deep=True)
            if controller is not None
            else (config.model_copy(deep=True) if config is not None else ParaglideConfig())
        )
        self._mic: MicCapture | None = None

        self.setWindowTitle("Welcome to Paraglide — Setup Wizard")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.resize(620, 460)

        self.sig_mic_level.connect(self._on_mic_level)
        self.sig_key_test.connect(self._on_key_test_done)
        self.sig_mic_phrase_result.connect(self._on_mic_phrase_result)

        self._add_welcome_page()
        self._add_mic_page()
        self._add_voice_mode_page()
        self._add_keys_page()
        self._privacy_page = _PrivacyWizardPage(self)
        self._privacy_page.ack_chk.setChecked(self._cfg.general.privacy_acknowledged)
        self.addPage(self._privacy_page)
        self._add_try_it_page()
        self._add_tips_page()

        self.accepted.connect(self._on_finished)

    def _add_welcome_page(self) -> None:
        page = QWizardPage(self)
        page.setTitle("Welcome to Paraglide")
        page.setSubTitle("Fast, private, voice-controlled computer use for Windows.")
        layout = QVBoxLayout(page)
        lbl = QLabel(
            "Paraglide reads Windows UI Automation instead of taking screenshots.<br><br>"
            "• <b>Tier 1 &amp; 2 (Instant, Offline):</b> System controls, shortcuts, clicking buttons, typing, scrolling.<br>"
            "• <b>Tier 3 (AI Gate, Optional):</b> Multi-step tasks and freeform edits when local tiers don't apply.<br>"
            "• <b>Hold-to-talk:</b> Hold <b>Right Ctrl</b> (customizable in Settings), speak, and release.<br>"
            "• <b>Panic stop:</b> Press <b>Ctrl+Shift+F12</b> anytime.",
            page,
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)
        self.addPage(page)

    def _add_mic_page(self) -> None:
        page = QWizardPage(self)
        page.setTitle("Microphone Check")
        page.setSubTitle("Select your microphone and verify the audio level.")
        form = QFormLayout(page)

        self._mic_combo = QComboBox(page)
        self._mic_combo.addItem("System Default", "")
        for idx, name in list_input_devices():
            self._mic_combo.addItem(f"[{idx}] {name}", str(idx))
        cur_idx = self._mic_combo.findData(self._cfg.audio.mic_device)
        self._mic_combo.setCurrentIndex(max(0, cur_idx))
        form.addRow("Microphone:", self._mic_combo)

        self._mic_bar = QProgressBar(page)
        self._mic_bar.setRange(0, 100)
        form.addRow("Live level:", self._mic_bar)

        btn_row = QHBoxLayout()
        self._mic_toggle_btn = QPushButton("Start Mic Monitor", page)
        self._mic_toggle_btn.clicked.connect(self._toggle_mic)
        self._say_test_btn = QPushButton('Test "open notepad" (2.5s)', page)
        self._say_test_btn.clicked.connect(self._run_say_test)
        btn_row.addWidget(self._mic_toggle_btn)
        btn_row.addWidget(self._say_test_btn)
        form.addRow("", btn_row)

        self._mic_test_lbl = QLabel('Click "Test" and say: open notepad', page)
        form.addRow("Result:", self._mic_test_lbl)

        self.addPage(page)

    def _add_voice_mode_page(self) -> None:
        page = QWizardPage(self)
        page.setTitle("Choose Voice Mode")
        page.setSubTitle("Pick how Paraglide transcribes your voice.")
        layout = QVBoxLayout(page)

        self._radio_groq_stt = QRadioButton(
            "Groq Whisper (fast cloud transcription, automatic offline fallback)", page
        )
        self._radio_local_stt = QRadioButton(
            "Local faster-whisper (100% offline, never sends audio)", page
        )
        is_local = self._cfg.audio.stt_provider in ("local", "faster-whisper")
        self._radio_local_stt.setChecked(is_local)
        self._radio_groq_stt.setChecked(not is_local)

        layout.addWidget(self._radio_groq_stt)
        layout.addWidget(self._radio_local_stt)
        self.addPage(page)

    def _add_keys_page(self) -> None:
        page = QWizardPage(self)
        page.setTitle("API Keys (Optional)")
        page.setSubTitle("Stored securely in Windows Credential Manager (never in plain-text files).")
        form = QFormLayout(page)

        links = QLabel(
            'Get free keys: <a href="https://console.groq.com/keys">Groq Console</a> | '
            '<a href="https://aistudio.google.com/apikey">Google AI Studio (Gemini)</a>',
            page,
        )
        links.setOpenExternalLinks(True)
        form.addRow("Key links:", links)

        g_row = QHBoxLayout()
        self._groq_key = QLineEdit(page)
        self._groq_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._groq_key.setText(get_api_key("GROQ_API_KEY") or "")
        g_btn = QPushButton("Test", page)
        g_btn.clicked.connect(lambda: self._test_key("groq", self._groq_key.text()))
        g_row.addWidget(self._groq_key, 1)
        g_row.addWidget(g_btn)
        form.addRow("Groq API Key:", g_row)

        m_row = QHBoxLayout()
        self._gemini_key = QLineEdit(page)
        self._gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._gemini_key.setText(get_api_key("GEMINI_API_KEY") or "")
        m_btn = QPushButton("Test", page)
        m_btn.clicked.connect(lambda: self._test_key("gemini", self._gemini_key.text()))
        m_row.addWidget(self._gemini_key, 1)
        m_row.addWidget(m_btn)
        form.addRow("Gemini API Key:", m_row)

        self._key_status_lbl = QLabel("", page)
        form.addRow("", self._key_status_lbl)

        self._skip_ai_chk = QCheckBox("Skip, use built-in commands only (local-only mode)", page)
        self._skip_ai_chk.setChecked(self._cfg.general.local_only)
        form.addRow("", self._skip_ai_chk)

        self.addPage(page)

    def _add_try_it_page(self) -> None:
        page = QWizardPage(self)
        page.setTitle("Try It Out")
        page.setSubTitle("Test three built-in commands right now with live checks.")
        layout = QVBoxLayout(page)

        self._try_checks: dict[str, QLabel] = {}
        for cmd in ("open notepad", "what time is it", "volume up"):
            row = QHBoxLayout()
            btn = QPushButton(f'Run "{cmd}"', page)
            status = QLabel("Pending", page)
            btn.clicked.connect(lambda _=False, c=cmd: self._run_try_command(c))
            row.addWidget(btn)
            row.addWidget(status, 1)
            layout.addLayout(row)
            self._try_checks[cmd] = status

        self.addPage(page)

    def _add_tips_page(self) -> None:
        page = QWizardPage(self)
        page.setTitle("Tips for Best Results")
        page.setSubTitle("You're all set!")
        layout = QVBoxLayout(page)
        lbl = QLabel(
            "• <b>Chrome / Electron apps (VS Code, Discord, Slack):</b> If an app exposes very few UI controls, "
            "launch it with <code>--force-renderer-accessibility</code> or restart it after Paraglide starts.<br><br>"
            "• <b>Administrator apps:</b> Windows UI Automation blocks standard apps from controlling elevated "
            "(Administrator) windows. Run Paraglide as Administrator if you need to control elevated tools.<br><br>"
            "• <b>Tray Menu:</b> Right-click the Paraglide tray icon anytime to open Settings or re-run this wizard.",
            page,
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)
        self.addPage(page)

    def _toggle_mic(self) -> None:
        if self._mic is not None:
            self._mic.stop_stream()
            self._mic = None
            self._mic_bar.setValue(0)
            self._mic_toggle_btn.setText("Start Mic Monitor")
            return
        dev = self._mic_combo.currentData()
        self._mic = MicCapture(
            level_callback=self.sig_mic_level.emit,
            device=int(dev) if isinstance(dev, str) and dev.isdigit() else None,
        )
        try:
            self._mic.start_stream()
            self._mic_toggle_btn.setText("Stop Mic Monitor")
        except Exception as exc:
            self._mic = None
            self._mic_test_lbl.setText(f"Mic error: {exc}")

    def _on_mic_level(self, level: float) -> None:
        self._mic_bar.setValue(int(max(0.0, min(1.0, level)) * 100))

    def _run_say_test(self) -> None:
        if self._mic is None:
            self._toggle_mic()
        if self._mic is None:
            return
        self._mic_test_lbl.setText("Listening for 2.5 seconds...")
        self._mic.start_recording()

        def _finish() -> None:
            import time

            time.sleep(2.5)
            if self._mic is None:
                return
            audio = self._mic.stop_recording()
            if self._controller is not None and audio.size > 0:
                try:
                    txt = self._controller._stt.transcribe(audio, initial_prompt="open notepad")
                    self.sig_mic_phrase_result.emit(f"Heard: {txt or '(silence)'}")
                    return
                except Exception as exc:
                    self.sig_mic_phrase_result.emit(f"STT error: {exc}")
                    return
            peak = float(abs(audio).max()) if audio.size else 0.0
            self.sig_mic_phrase_result.emit(
                f"Captured {audio.size} samples (peak={peak:.3f})"
            )

        threading.Thread(target=_finish, daemon=True).start()

    def _on_mic_phrase_result(self, text: str) -> None:
        self._mic_test_lbl.setText(text)

    def _test_key(self, provider: str, key: str) -> None:
        self._key_status_lbl.setText(f"Testing {provider}...")

        def _worker() -> None:
            ok, msg = test_provider_key(provider, key)
            self.sig_key_test.emit(provider, ok, msg)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_key_test_done(self, _provider: str, ok: bool, msg: str) -> None:
        self._key_status_lbl.setStyleSheet(f"color: {'#10b981' if ok else '#ef4444'};")
        self._key_status_lbl.setText(msg)

    def _run_try_command(self, cmd: str) -> None:
        lbl = self._try_checks[cmd]
        if self._controller is None:
            lbl.setText("✓ Ready (no live controller in test)")
            return
        res = self._controller.process_command(cmd)
        ok = bool(res and all(r.success for r in res))
        if ok:
            lbl.setStyleSheet("color: #10b981; font-weight: 600;")
            lbl.setText("✓ Passed")
        else:
            err = res[0].error if res and res[0].error else "check overlay"
            lbl.setStyleSheet("color: #ef4444;")
            lbl.setText(f"✗ {err}")

    def apply_and_persist(self) -> ParaglideConfig:
        """Persist wizard choices to keyring + %APPDATA%\\Paraglide\\config.toml."""
        set_api_key("GROQ_API_KEY", self._groq_key.text())
        set_api_key("GEMINI_API_KEY", self._gemini_key.text())

        new_cfg = self._cfg.model_copy(deep=True)
        new_cfg.audio.mic_device = str(self._mic_combo.currentData() or "")
        new_cfg.audio.stt_provider = "local" if self._radio_local_stt.isChecked() else "auto"
        new_cfg.general.local_only = self._skip_ai_chk.isChecked()
        new_cfg.general.privacy_acknowledged = self._privacy_page.ack_chk.isChecked()
        new_cfg.general.onboarding_completed = True

        save_user_config(new_cfg)
        self._cfg = new_cfg
        if self._controller is not None:
            self._controller.apply_config(new_cfg)
        return new_cfg

    def _on_finished(self) -> None:
        if self._mic is not None:
            self._mic.stop_stream()
            self._mic = None
        self.apply_and_persist()

    def closeEvent(self, event: Any) -> None:
        if self._mic is not None:
            self._mic.stop_stream()
            self._mic = None
        super().closeEvent(event)
