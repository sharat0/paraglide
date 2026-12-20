"""PySide6 Settings window with 6 tabs, live config application, validation, and keyring secrets."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from paraglide.audio.capture import MicCapture, list_input_devices
from paraglide.config import (
    ParaglideConfig,
    get_api_key,
    save_user_config,
    set_api_key,
    set_start_with_windows,
)
from paraglide.llm.gate import format_llm_log, test_provider_key

if TYPE_CHECKING:
    from paraglide.app import ParaglideController


_QT_KEY_TO_PYNPUT: dict[int, str] = {
    int(Qt.Key.Key_Control): "ctrl_l",
    int(Qt.Key.Key_Alt): "alt_l",
    int(Qt.Key.Key_Shift): "shift",
    int(Qt.Key.Key_CapsLock): "caps_lock",
    int(Qt.Key.Key_Space): "space",
    int(Qt.Key.Key_Tab): "tab",
    int(Qt.Key.Key_Return): "enter",
    int(Qt.Key.Key_Enter): "enter",
    int(Qt.Key.Key_Escape): "esc",
    int(Qt.Key.Key_Insert): "insert",
    int(Qt.Key.Key_Delete): "delete",
    int(Qt.Key.Key_Home): "home",
    int(Qt.Key.Key_End): "end",
    int(Qt.Key.Key_PageUp): "page_up",
    int(Qt.Key.Key_PageDown): "page_down",
    int(Qt.Key.Key_Pause): "pause",
    int(Qt.Key.Key_ScrollLock): "scroll_lock",
    **{int(getattr(Qt.Key, f"Key_F{i}")): f"f{i}" for i in range(1, 13)},
}


def qt_key_to_pynput_name(qt_key: int, native_vk: int = 0, text: str = "") -> str:
    """Map a Qt key press (+ optional Win32 virtual key) to a pynput key name."""
    if native_vk == 0xA3:  # VK_RCONTROL
        return "ctrl_r"
    if native_vk == 0xA2:  # VK_LCONTROL
        return "ctrl_l"
    if native_vk == 0xA5:  # VK_RMENU
        return "alt_r"
    if native_vk == 0xA4:  # VK_LMENU
        return "alt_l"
    if native_vk == 0xA1:  # VK_RSHIFT
        return "shift_r"
    if qt_key in _QT_KEY_TO_PYNPUT:
        return _QT_KEY_TO_PYNPUT[qt_key]
    clean = text.strip().lower()
    if len(clean) == 1 and clean.isalnum():
        return clean
    return ""


class KeyRecorderButton(QPushButton):
    """Button that records a single key press for hold-to-talk."""

    key_recorded = Signal(str)

    def __init__(self, initial_key: str = "ctrl_r", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._key_name = initial_key
        self._recording = False
        self._update_label()
        self.clicked.connect(self._start_recording)

    def key_name(self) -> str:
        return self._key_name

    def set_key_name(self, name: str) -> None:
        self._key_name = name.strip() or "ctrl_r"
        self._recording = False
        self._update_label()

    def _update_label(self) -> None:
        if self._recording:
            self.setText("Press any key... (Esc to cancel)")
        else:
            self.setText(f"{self._key_name}  (Click to record)")

    def _start_recording(self) -> None:
        self._recording = True
        self._update_label()
        self.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self._recording:
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_Escape:
            self._recording = False
            self._update_label()
            event.accept()
            return
        mapped = qt_key_to_pynput_name(
            int(event.key()),
            native_vk=int(event.nativeVirtualKey() or 0),
            text=event.text() or "",
        )
        if mapped:
            self._key_name = mapped
            self._recording = False
            self._update_label()
            self.key_recorded.emit(mapped)
        event.accept()


def validate_table_pairs(
    rows: list[tuple[str, str]],
    kind: str,
) -> dict[str, str]:
    """Validate Apps/Sites/Settings table rows, raising ValueError on invalid entries."""
    out: dict[str, str] = {}
    for idx, (k, v) in enumerate(rows, 1):
        key = k.strip().lower()
        val = v.strip()
        if not key and not val:
            continue
        if not key or not val:
            raise ValueError(f"{kind} row {idx}: both name and target must be non-empty.")
        if kind == "Website shortcuts" and not (
            val.startswith("http://") or val.startswith("https://")
        ):
            raise ValueError(
                f"Website shortcuts row {idx} ({key!r}): URL must start with http:// or https://."
            )
        if kind == "Settings topics" and not val.lower().startswith("ms-settings:"):
            raise ValueError(
                f"Settings topics row {idx} ({key!r}): URI must start with ms-settings:."
            )
        out[key] = val
    return out


class SettingsWindow(QDialog):
    """Normal PySide6 Settings window opened from the tray menu."""

    sig_mic_level = Signal(float)
    sig_key_test_done = Signal(str, bool, str)

    def __init__(
        self,
        controller: ParaglideController | None = None,
        config: ParaglideConfig | None = None,
        on_rerun_onboarding: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._cfg = (
            controller._cfg.model_copy(deep=True)
            if controller is not None
            else (config.model_copy(deep=True) if config is not None else ParaglideConfig())
        )
        self._on_rerun_onboarding = on_rerun_onboarding
        self._test_mic: MicCapture | None = None
        self._devices: list[tuple[int, str]] = []

        self.setWindowTitle("Paraglide Settings")
        self.resize(700, 560)

        self.sig_mic_level.connect(self._on_mic_level)
        self.sig_key_test_done.connect(self._on_key_test_done)

        self._build_ui()
        self._load_from_config(self._cfg)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self._tabs = QTabWidget(self)
        root.addWidget(self._tabs, 1)

        self._build_general_tab()
        self._build_voice_tab()
        self._build_ai_tab()
        self._build_safety_tab()
        self._build_privacy_tab()
        self._build_apps_tab()

        self._status_lbl = QLabel("", self)
        self._status_lbl.setWordWrap(True)
        root.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._apply_btn = QPushButton("Apply", self)
        self._apply_btn.clicked.connect(lambda: self._save_and_apply(close_after=False))
        self._ok_btn = QPushButton("Save & Close", self)
        self._ok_btn.clicked.connect(lambda: self._save_and_apply(close_after=True))
        self._cancel_btn = QPushButton("Cancel", self)
        self._cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._apply_btn)
        btn_row.addWidget(self._ok_btn)
        btn_row.addWidget(self._cancel_btn)
        root.addLayout(btn_row)

    def _build_general_tab(self) -> None:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self._ptt_recorder = KeyRecorderButton(self._cfg.audio.push_to_talk_key, tab)
        form.addRow("Hold-to-talk key:", self._ptt_recorder)

        self._kill_switch_edit = QLineEdit(tab)
        form.addRow("Kill-switch hotkey:", self._kill_switch_edit)

        self._pos_combo = QComboBox(tab)
        self._pos_combo.addItems(["top_center", "top_left", "top_right", "bottom_center"])
        form.addRow("Overlay position:", self._pos_combo)

        self._theme_combo = QComboBox(tab)
        self._theme_combo.addItems(["dark", "light"])
        form.addRow("Overlay theme:", self._theme_combo)

        self._startup_chk = QCheckBox("Start Paraglide when Windows starts", tab)
        form.addRow("", self._startup_chk)

        self._speak_chk = QCheckBox("Speak system replies aloud (pyttsx3)", tab)
        form.addRow("", self._speak_chk)

        rerun_btn = QPushButton("Re-run Onboarding Wizard...", tab)
        rerun_btn.clicked.connect(self._handle_rerun_onboarding)
        form.addRow("Setup:", rerun_btn)

        self._tabs.addTab(tab, "General")

    def _build_voice_tab(self) -> None:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self._stt_combo = QComboBox(tab)
        self._stt_combo.addItems(["auto", "groq_whisper", "local"])
        form.addRow("STT provider:", self._stt_combo)

        self._whisper_combo = QComboBox(tab)
        self._whisper_combo.addItems(["tiny.en", "base.en", "small.en", "medium.en"])
        form.addRow("Local model size (restart required):", self._whisper_combo)

        self._lang_edit = QLineEdit(tab)
        form.addRow("Language:", self._lang_edit)

        self._mic_combo = QComboBox(tab)
        self._mic_combo.addItem("System Default", "")
        self._devices = list_input_devices()
        for idx, name in self._devices:
            self._mic_combo.addItem(f"[{idx}] {name}", str(idx))
        form.addRow("Microphone:", self._mic_combo)

        mic_row = QHBoxLayout()
        self._mic_meter = QProgressBar(tab)
        self._mic_meter.setRange(0, 100)
        self._mic_meter.setValue(0)
        self._mic_test_btn = QPushButton("Test Mic", tab)
        self._mic_test_btn.clicked.connect(self._toggle_mic_test)
        mic_row.addWidget(self._mic_meter, 1)
        mic_row.addWidget(self._mic_test_btn)
        form.addRow("Mic level:", mic_row)

        self._tabs.addTab(tab, "Voice")

    def _build_ai_tab(self) -> None:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self._provider_order_edit = QLineEdit(tab)
        form.addRow("Provider order (comma-separated):", self._provider_order_edit)

        self._groq_model_edit = QLineEdit(tab)
        form.addRow("Groq model ID:", self._groq_model_edit)

        groq_row = QHBoxLayout()
        self._groq_key_edit = QLineEdit(tab)
        self._groq_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._groq_key_edit.setPlaceholderText("Stored in Windows Credential Manager")
        groq_test_btn = QPushButton("Test key", tab)
        groq_test_btn.clicked.connect(lambda: self._start_key_test("groq", self._groq_key_edit.text()))
        groq_row.addWidget(self._groq_key_edit, 1)
        groq_row.addWidget(groq_test_btn)
        form.addRow("Groq API key:", groq_row)

        self._gemini_model_edit = QLineEdit(tab)
        form.addRow("Gemini model ID:", self._gemini_model_edit)

        gem_row = QHBoxLayout()
        self._gemini_key_edit = QLineEdit(tab)
        self._gemini_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._gemini_key_edit.setPlaceholderText("Stored in Windows Credential Manager")
        gem_test_btn = QPushButton("Test key", tab)
        gem_test_btn.clicked.connect(
            lambda: self._start_key_test("gemini", self._gemini_key_edit.text())
        )
        gem_row.addWidget(self._gemini_key_edit, 1)
        gem_row.addWidget(gem_test_btn)
        form.addRow("Gemini API key:", gem_row)

        self._key_test_lbl = QLabel("", tab)
        form.addRow("", self._key_test_lbl)

        self._local_only_chk = QCheckBox("Local-only mode (disable all cloud AI)", tab)
        form.addRow("", self._local_only_chk)

        self._max_steps_spin = QSpinBox(tab)
        self._max_steps_spin.setRange(1, 30)
        form.addRow("Max AI steps per task:", self._max_steps_spin)

        self._rate_status_lbl = QLabel("No rate-limit data yet.", tab)
        self._rate_status_lbl.setWordWrap(True)
        form.addRow("Live rate-limit status:", self._rate_status_lbl)

        self._tabs.addTab(tab, "AI")

    def _build_safety_tab(self) -> None:
        tab = QWidget(self)
        form = QFormLayout(tab)

        self._safety_kill_edit = QLineEdit(tab)
        form.addRow("Kill switch:", self._safety_kill_edit)

        self._destructive_chk = QCheckBox(
            "Require confirmation for destructive actions (cannot be disabled)", tab
        )
        self._destructive_chk.setChecked(True)
        self._destructive_chk.clicked.connect(self._enforce_destructive_gate)
        form.addRow("", self._destructive_chk)

        self._confirm_timeout_spin = QDoubleSpinBox(tab)
        self._confirm_timeout_spin.setRange(2.0, 120.0)
        self._confirm_timeout_spin.setSuffix(" s")
        form.addRow("Confirmation timeout:", self._confirm_timeout_spin)

        self._confirm_keywords_edit = QLineEdit(tab)
        self._confirm_keywords_edit.textChanged.connect(self._update_safety_warning)
        form.addRow("Confirm keywords:", self._confirm_keywords_edit)

        self._safety_warning_lbl = QLabel("", tab)
        self._safety_warning_lbl.setStyleSheet("color: #f59e0b; font-weight: 600;")
        self._safety_warning_lbl.setWordWrap(True)
        form.addRow("", self._safety_warning_lbl)

        self._blocklist_apps_edit = QLineEdit(tab)
        self._blocklist_apps_edit.setPlaceholderText("e.g. keepass.exe, 1password.exe")
        form.addRow("Blocked apps:", self._blocklist_apps_edit)

        self._sensitive_pats_edit = QPlainTextEdit(tab)
        self._sensitive_pats_edit.setMaximumHeight(90)
        form.addRow("Sensitive title patterns (one per line):", self._sensitive_pats_edit)

        self._tabs.addTab(tab, "Safety")

    def _build_privacy_tab(self) -> None:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)

        info_box = QGroupBox("What is sent to Groq / Gemini and when", tab)
        info_layout = QVBoxLayout(info_box)
        info_lbl = QLabel(
            "• Tier 1 (system controls) and Tier 2 (UI fast path) run 100% locally — nothing leaves your PC.\n"
            "• Only when a command crosses the LLM gate (e.g. multi-step tasks, editing, summarizing) are "
            "the active window's sanitized UI labels, element roles, and your spoken command sent to Groq/Gemini.\n"
            "• Voice audio is sent to Groq Whisper ONLY when cloud STT is enabled.\n"
            "• NEVER sent: screenshots, password fields, blocked apps, or sensitive windows (.env, tokens, banking).",
            info_box,
        )
        info_lbl.setWordWrap(True)
        info_layout.addWidget(info_lbl)
        layout.addWidget(info_box)

        self._logging_chk = QCheckBox("Enable local disk action logging (off by default)", tab)
        layout.addWidget(self._logging_chk)

        clear_row = QHBoxLayout()
        clr_corr_btn = QPushButton("Clear Learned Corrections", tab)
        clr_corr_btn.clicked.connect(self._clear_corrections)
        clr_mem_btn = QPushButton("Clear Session Memory", tab)
        clr_mem_btn.clicked.connect(self._clear_memory)
        clear_row.addWidget(clr_corr_btn)
        clear_row.addWidget(clr_mem_btn)
        clear_row.addStretch(1)
        layout.addLayout(clear_row)

        log_hdr = QHBoxLayout()
        log_hdr.addWidget(QLabel("In-memory LLM request log (:llmlog):", tab))
        ref_btn = QPushButton("Refresh Log", tab)
        ref_btn.clicked.connect(self._refresh_llm_log)
        log_hdr.addStretch(1)
        log_hdr.addWidget(ref_btn)
        layout.addLayout(log_hdr)

        self._llm_log_view = QPlainTextEdit(tab)
        self._llm_log_view.setReadOnly(True)
        layout.addWidget(self._llm_log_view, 1)

        self._tabs.addTab(tab, "Privacy")

    def _build_apps_tab(self) -> None:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)

        self._apps_table = self._make_kv_table("App Alias", "Executable (e.g. chrome.exe)")
        self._sites_table = self._make_kv_table("Site Name", "URL (https://...)")
        self._topics_table = self._make_kv_table("Settings Topic", "URI (ms-settings:...)")

        for title, tbl in (
            ("App Aliases", self._apps_table),
            ("Website Shortcuts", self._sites_table),
            ("Settings Topic Map", self._topics_table),
        ):
            grp = QGroupBox(title, tab)
            gl = QVBoxLayout(grp)
            gl.addWidget(tbl)
            btn_r = QHBoxLayout()
            add_b = QPushButton("+ Add Row", grp)
            add_b.clicked.connect(lambda _=False, t=tbl: t.insertRow(t.rowCount()))
            del_b = QPushButton("Remove Selected", grp)
            del_b.clicked.connect(lambda _=False, t=tbl: self._remove_selected_row(t))
            btn_r.addWidget(add_b)
            btn_r.addWidget(del_b)
            btn_r.addStretch(1)
            gl.addLayout(btn_r)
            layout.addWidget(grp)

        self._tabs.addTab(tab, "Apps & Sites")

    @staticmethod
    def _make_kv_table(col1: str, col2: str) -> QTableWidget:
        tbl = QTableWidget(0, 2)
        tbl.setHorizontalHeaderLabels([col1, col2])
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return tbl

    @staticmethod
    def _populate_table(tbl: QTableWidget, data: dict[str, str]) -> None:
        tbl.setRowCount(0)
        for k, v in data.items():
            row = tbl.rowCount()
            tbl.insertRow(row)
            tbl.setItem(row, 0, QTableWidgetItem(k))
            tbl.setItem(row, 1, QTableWidgetItem(v))

    @staticmethod
    def _read_table(tbl: QTableWidget) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        for r in range(tbl.rowCount()):
            k_item = tbl.item(r, 0)
            v_item = tbl.item(r, 1)
            rows.append((k_item.text() if k_item else "", v_item.text() if v_item else ""))
        return rows

    @staticmethod
    def _remove_selected_row(tbl: QTableWidget) -> None:
        row = tbl.currentRow()
        if row >= 0:
            tbl.removeRow(row)

    def _load_from_config(self, cfg: ParaglideConfig) -> None:
        self._ptt_recorder.set_key_name(cfg.audio.push_to_talk_key)
        self._kill_switch_edit.setText(cfg.safety.kill_switch_hotkey)
        self._safety_kill_edit.setText(cfg.safety.kill_switch_hotkey)
        self._pos_combo.setCurrentText(cfg.general.overlay_position)
        self._theme_combo.setCurrentText(cfg.general.theme)
        self._startup_chk.setChecked(cfg.general.start_with_windows)
        self._speak_chk.setChecked(cfg.audio.speak_replies)

        self._stt_combo.setCurrentText(
            "local" if cfg.audio.stt_provider in ("local", "faster-whisper") else cfg.audio.stt_provider
        )
        self._whisper_combo.setCurrentText(cfg.audio.whisper_model)
        self._lang_edit.setText(cfg.audio.language)
        idx = self._mic_combo.findData(cfg.audio.mic_device)
        self._mic_combo.setCurrentIndex(max(0, idx))

        self._provider_order_edit.setText(", ".join(cfg.llm.provider_order))
        self._groq_model_edit.setText(cfg.llm.groq.model)
        self._gemini_model_edit.setText(cfg.llm.gemini.model)
        self._groq_key_edit.setText(get_api_key("GROQ_API_KEY") or "")
        self._gemini_key_edit.setText(get_api_key("GEMINI_API_KEY") or "")
        self._local_only_chk.setChecked(cfg.general.local_only)
        self._max_steps_spin.setValue(cfg.safety.max_steps_per_command)
        self._refresh_rate_status()

        self._destructive_chk.setChecked(True)
        self._confirm_timeout_spin.setValue(cfg.safety.confirm_timeout_seconds)
        self._confirm_keywords_edit.setText(", ".join(cfg.safety.confirm_keywords))
        self._blocklist_apps_edit.setText(", ".join(cfg.safety.blocklist_apps))
        self._sensitive_pats_edit.setPlainText("\n".join(cfg.safety.sensitive_title_patterns))
        self._update_safety_warning()

        self._logging_chk.setChecked(cfg.general.enable_logging)
        self._refresh_llm_log()

        self._populate_table(self._apps_table, cfg.router.app_aliases)
        self._populate_table(self._sites_table, cfg.router.site_aliases)
        self._populate_table(self._topics_table, cfg.router.settings_topics)

    def _enforce_destructive_gate(self) -> None:
        if not self._destructive_chk.isChecked():
            self._destructive_chk.setChecked(True)
            self._safety_warning_lbl.setText(
                "Warning: The destructive-action confirmation gate cannot be fully disabled."
            )

    def _update_safety_warning(self) -> None:
        kws = [k.strip() for k in self._confirm_keywords_edit.text().split(",") if k.strip()]
        if len(kws) < 4:
            self._safety_warning_lbl.setText(
                "Warning: Fewer than 4 confirmation keywords configured — destructive actions may execute without prompting."
            )
        else:
            self._safety_warning_lbl.setText("")

    def _refresh_rate_status(self) -> None:
        if self._controller is None:
            self._rate_status_lbl.setText("Rate tracker active once Paraglide is running.")
            return
        parts = []
        for pname in self._cfg.llm.provider_order:
            tr = self._controller._llm_router.get_tracker(pname.strip().lower())
            if tr is None:
                parts.append(f"{pname}: not configured")
            elif not tr.is_available():
                parts.append(f"{pname}: cooling down ({tr.cooldown_remaining_seconds():.0f}s)")
            else:
                parts.append(f"{pname}: ready {tr.low_rate_hint() or ''}".strip())
        self._rate_status_lbl.setText(" | ".join(parts) or "None")

    def _refresh_llm_log(self) -> None:
        self._llm_log_view.setPlainText(format_llm_log())

    def _clear_corrections(self) -> None:
        if self._controller is not None:
            self._controller.clear_learned_corrections()
        self._status_lbl.setText("Cleared learned ASR corrections.")

    def _clear_memory(self) -> None:
        if self._controller is not None:
            self._controller.clear_session_memory()
        self._status_lbl.setText("Cleared RAM session memory.")

    def _start_key_test(self, provider: str, key: str) -> None:
        self._key_test_lbl.setText(f"Testing {provider} key...")

        def _worker() -> None:
            ok, msg = test_provider_key(provider, key)
            self.sig_key_test_done.emit(provider, ok, msg)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_key_test_done(self, _provider: str, ok: bool, msg: str) -> None:
        color = "#10b981" if ok else "#ef4444"
        self._key_test_lbl.setStyleSheet(f"color: {color};")
        self._key_test_lbl.setText(msg)

    def _toggle_mic_test(self) -> None:
        if self._test_mic is not None:
            self._test_mic.stop_stream()
            self._test_mic = None
            self._mic_meter.setValue(0)
            self._mic_test_btn.setText("Test Mic")
            return
        dev = self._mic_combo.currentData()
        self._test_mic = MicCapture(
            level_callback=self.sig_mic_level.emit,
            device=int(dev) if isinstance(dev, str) and dev.isdigit() else None,
        )
        try:
            self._test_mic.start_stream()
            self._mic_test_btn.setText("Stop Test")
        except Exception as exc:
            self._test_mic = None
            QMessageBox.warning(self, "Microphone Error", str(exc))

    def _on_mic_level(self, level: float) -> None:
        self._mic_meter.setValue(int(max(0.0, min(1.0, level)) * 100))

    def _handle_rerun_onboarding(self) -> None:
        if self._on_rerun_onboarding is not None:
            self._on_rerun_onboarding()

    def build_validated_config(self) -> ParaglideConfig:
        """Validate all form inputs and return a new ParaglideConfig (raises ValueError on invalid)."""
        candidate = self._cfg.model_copy(deep=True)
        kill_hk = self._safety_kill_edit.text().strip() or self._kill_switch_edit.text().strip()
        if not kill_hk:
            raise ValueError("Kill-switch hotkey cannot be empty.")

        candidate.general.theme = self._theme_combo.currentText()  # type: ignore[assignment]
        candidate.general.overlay_position = self._pos_combo.currentText()  # type: ignore[assignment]
        candidate.general.start_with_windows = self._startup_chk.isChecked()
        candidate.general.local_only = self._local_only_chk.isChecked()
        candidate.general.enable_logging = self._logging_chk.isChecked()

        candidate.audio.push_to_talk_key = self._ptt_recorder.key_name()
        candidate.audio.speak_replies = self._speak_chk.isChecked()
        candidate.audio.stt_provider = self._stt_combo.currentText()  # type: ignore[assignment]
        candidate.audio.whisper_model = self._whisper_combo.currentText()
        candidate.audio.language = self._lang_edit.text().strip()
        candidate.audio.mic_device = str(self._mic_combo.currentData() or "")

        providers = [p.strip().lower() for p in self._provider_order_edit.text().split(",") if p.strip()]
        if not providers or any(p not in ("groq", "gemini") for p in providers):
            raise ValueError("Provider order must contain 'groq' and/or 'gemini'.")
        candidate.llm.provider_order = providers
        if not self._groq_model_edit.text().strip() or not self._gemini_model_edit.text().strip():
            raise ValueError("Model IDs cannot be empty.")
        candidate.llm.groq.model = self._groq_model_edit.text().strip()
        candidate.llm.gemini.model = self._gemini_model_edit.text().strip()

        candidate.safety.kill_switch_hotkey = kill_hk
        candidate.safety.require_destructive_confirmation = self._destructive_chk.isChecked()
        candidate.safety.confirm_timeout_seconds = float(self._confirm_timeout_spin.value())
        candidate.safety.max_steps_per_command = int(self._max_steps_spin.value())
        candidate.safety.confirm_keywords = [
            k.strip() for k in self._confirm_keywords_edit.text().split(",") if k.strip()
        ]
        candidate.safety.blocklist_apps = [
            a.strip() for a in self._blocklist_apps_edit.text().split(",") if a.strip()
        ]
        candidate.safety.sensitive_title_patterns = [
            ln.strip() for ln in self._sensitive_pats_edit.toPlainText().splitlines() if ln.strip()
        ]

        candidate.router.app_aliases = validate_table_pairs(
            self._read_table(self._apps_table), "App aliases"
        )
        candidate.router.site_aliases = validate_table_pairs(
            self._read_table(self._sites_table), "Website shortcuts"
        )
        candidate.router.settings_topics = validate_table_pairs(
            self._read_table(self._topics_table), "Settings topics"
        )

        # Run full Pydantic validation
        return ParaglideConfig.model_validate(candidate.model_dump())

    def _save_and_apply(self, close_after: bool) -> None:
        try:
            new_cfg = self.build_validated_config()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Settings", str(exc))
            return

        set_api_key("GROQ_API_KEY", self._groq_key_edit.text())
        set_api_key("GEMINI_API_KEY", self._gemini_key_edit.text())
        set_start_with_windows(new_cfg.general.start_with_windows)
        save_user_config(new_cfg)
        self._cfg = new_cfg

        restart_items: list[str] = []
        if self._controller is not None:
            restart_items = self._controller.apply_config(new_cfg)

        if restart_items:
            self._status_lbl.setText(
                f"Saved. Restart required for: {', '.join(restart_items)}."
            )
        else:
            self._status_lbl.setText("Settings saved and applied live.")

        if close_after:
            self.accept()

    def closeEvent(self, event: Any) -> None:
        if self._test_mic is not None:
            self._test_mic.stop_stream()
            self._test_mic = None
        super().closeEvent(event)
