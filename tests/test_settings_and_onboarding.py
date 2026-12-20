"""Unit tests for config merge precedence, keyring secrets, validation, key recording, and onboarding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from paraglide.audio.ptt import PushToTalkListener
from paraglide.config import (
    SafetyConfig,
    ParaglideConfig,
    get_api_key,
    load_config,
    save_user_config,
    set_api_key,
)
from paraglide.ui.onboarding import OnboardingWizard
from paraglide.ui.settings import KeyRecorderButton, SettingsWindow, qt_key_to_pynput_name


def _ensure_qt() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def test_config_merge_precedence_and_no_keys_in_toml(tmp_path: Path) -> None:
    bundled = tmp_path / "bundled.toml"
    bundled.write_text(
        '[general]\ntheme = "dark"\nlocal_only = false\n'
        '[audio]\npush_to_talk_key = "ctrl_r"\nvolume_step = 10\n',
        encoding="utf-8",
    )
    user_cfg = tmp_path / "user.toml"
    user_cfg.write_text(
        '[general]\ntheme = "light"\n'
        '[audio]\npush_to_talk_key = "f8"\n',
        encoding="utf-8",
    )

    merged = load_config(config_path=bundled, user_config_path=user_cfg)
    assert merged.general.theme == "light"
    assert merged.general.local_only is False  # kept from bundled
    assert merged.audio.push_to_talk_key == "f8"
    assert merged.audio.volume_step == 10  # kept from bundled

    saved_path = tmp_path / "saved.toml"
    save_user_config(merged, path=saved_path)
    raw_text = saved_path.read_text(encoding="utf-8")
    assert "GROQ_API_KEY" not in raw_text
    assert "GEMINI_API_KEY" not in raw_text

    reloaded = load_config(config_path=saved_path)
    assert reloaded.general.theme == "light"
    assert reloaded.audio.push_to_talk_key == "f8"


def test_keyring_read_write_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[tuple[str, str], str] = {}

    class _FakeKeyring:
        @staticmethod
        def get_password(service: str, username: str) -> str | None:
            return store.get((service, username))

        @staticmethod
        def set_password(service: str, username: str, password: str) -> None:
            store[(service, username)] = password

        @staticmethod
        def delete_password(service: str, username: str) -> None:
            store.pop((service, username), None)

    import sys

    monkeypatch.setitem(sys.modules, "keyring", _FakeKeyring)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert get_api_key("GROQ_API_KEY") is None
    set_api_key("GROQ_API_KEY", "gsk_secret_123")
    assert store[("Paraglide", "GROQ_API_KEY")] == "gsk_secret_123"
    assert get_api_key("GROQ_API_KEY") == "gsk_secret_123"

    set_api_key("GROQ_API_KEY", "")
    assert get_api_key("GROQ_API_KEY") is None


def test_safety_gate_cannot_be_disabled_and_invalid_inputs_rejected() -> None:
    with pytest.raises(ValidationError):
        SafetyConfig(require_destructive_confirmation=False)

    _ensure_qt()
    dlg = SettingsWindow(config=ParaglideConfig())

    # Attempting to uncheck destructive confirmation snaps back + warns
    dlg._destructive_chk.setChecked(False)
    dlg._enforce_destructive_gate()
    assert dlg._destructive_chk.isChecked() is True
    assert "cannot be fully disabled" in dlg._safety_warning_lbl.text().lower()

    # Invalid provider order
    dlg._provider_order_edit.setText("openai")
    with pytest.raises(ValueError, match="groq"):
        dlg.build_validated_config()
    dlg._provider_order_edit.setText("groq, gemini")

    # Invalid website URL
    r = dlg._sites_table.rowCount()
    dlg._sites_table.insertRow(r)
    from PySide6.QtWidgets import QTableWidgetItem

    dlg._sites_table.setItem(r, 0, QTableWidgetItem("badsite"))
    dlg._sites_table.setItem(r, 1, QTableWidgetItem("ftp://not-http"))
    with pytest.raises(ValueError, match="http://"):
        dlg.build_validated_config()
    dlg._sites_table.removeRow(r)

    # Invalid settings topic URI
    tr = dlg._topics_table.rowCount()
    dlg._topics_table.insertRow(tr)
    dlg._topics_table.setItem(tr, 0, QTableWidgetItem("badtopic"))
    dlg._topics_table.setItem(tr, 1, QTableWidgetItem("http://wrong"))
    with pytest.raises(ValueError, match="ms-settings:"):
        dlg.build_validated_config()


def test_hotkey_recording_and_live_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_qt()
    assert qt_key_to_pynput_name(int(Qt.Key.Key_F8)) == "f8"

    btn = KeyRecorderButton("ctrl_r")
    recorded: list[str] = []
    btn.key_recorded.connect(recorded.append)
    btn._start_recording()

    ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_F8, Qt.KeyboardModifier.NoModifier)
    btn.keyPressEvent(ev)
    assert btn.key_name() == "f8"
    assert recorded == ["f8"]

    # PushToTalkListener.rebind updates key without restart
    started: list[str] = []
    ptt = PushToTalkListener(ptt_key_name="ctrl_r")
    monkeypatch.setattr(ptt, "start", lambda: started.append(ptt._ptt_key_name))
    monkeypatch.setattr(ptt, "stop", lambda: None)
    ptt.rebind("f8")
    assert ptt._ptt_key_name == "f8"
    assert started == ["f8"]


def test_onboarding_privacy_ack_and_state_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qt()
    store: dict[tuple[str, str], str] = {}

    class _FakeKeyring:
        @staticmethod
        def get_password(service: str, username: str) -> str | None:
            return store.get((service, username))

        @staticmethod
        def set_password(service: str, username: str, password: str) -> None:
            store[(service, username)] = password

        @staticmethod
        def delete_password(service: str, username: str) -> None:
            store.pop((service, username), None)

    import sys

    user_toml = tmp_path / "Paraglide" / "config.toml"
    monkeypatch.setitem(sys.modules, "keyring", _FakeKeyring)
    monkeypatch.setattr("paraglide.config.get_user_config_path", lambda: user_toml)

    wiz = OnboardingWizard(config=ParaglideConfig())
    assert wiz._privacy_page.isComplete() is False

    wiz._radio_local_stt.setChecked(True)
    wiz._groq_key.setText("gsk_onboard_test")
    wiz._privacy_page.ack_chk.setChecked(True)
    assert wiz._privacy_page.isComplete() is True

    saved_cfg = wiz.apply_and_persist()
    assert saved_cfg.general.onboarding_completed is True
    assert saved_cfg.general.privacy_acknowledged is True
    assert saved_cfg.audio.stt_provider == "local"
    assert store[("Paraglide", "GROQ_API_KEY")] == "gsk_onboard_test"
    assert user_toml.is_file()

    reloaded = load_config(user_config_path=user_toml)
    assert reloaded.general.onboarding_completed is True
    assert reloaded.general.privacy_acknowledged is True
    assert reloaded.audio.stt_provider == "local"
