"""Configuration loader, user-profile override merger, TOML writer, and Windows Credential Manager secrets."""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

KEYRING_SERVICE = "Paraglide"


class GeneralConfig(BaseModel):
    local_only: bool = False
    enable_logging: bool = False
    theme: Literal["dark", "light"] = "dark"
    overlay_position: Literal["top_center", "top_left", "top_right", "bottom_center"] = "top_center"
    start_with_windows: bool = False
    onboarding_completed: bool = False
    privacy_acknowledged: bool = False


class TreeConfig(BaseModel):
    context_element_cap: int = Field(default=60, ge=5, le=300)
    max_name_length: int = Field(default=40, ge=10, le=200)
    poor_accessibility_threshold: int = Field(default=5, ge=1, le=50)
    event_debounce_ms: int = Field(default=50, ge=10, le=1000)
    vision_fallback_enabled: bool = False
    synonyms: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "wifi": ["wi-fi", "wireless", "wlan", "internet"],
            "bluetooth": ["bt"],
            "battery": ["power", "charging"],
            "volume": ["sound", "audio", "speakers"],
            "network": ["ethernet", "wifi", "wi-fi", "internet"],
            "notifications": ["notification center", "action center", "alerts"],
            "airplane mode": ["flight mode"],
            "night light": ["blue light", "night shift"],
            "hidden icons": ["show hidden icons", "overflow", "notification chevron"],
        }
    )


class RouterConfig(BaseModel):
    fuzzy_threshold: float = Field(default=85.0, ge=0.0, le=100.0)
    ambiguity_margin: float = Field(default=5.0, ge=0.0, le=50.0)
    max_ambiguity_candidates: int = Field(default=5, ge=2, le=15)
    max_slow_path_steps: int = Field(default=8, ge=1, le=30)
    allow_start_search_fallback: bool = False
    corrections_path: str = "corrections.json"
    disable_system_intents: list[str] = Field(default_factory=list)
    app_aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "vs code": "Code.exe",
            "vscode": "Code.exe",
            "visual studio code": "Code.exe",
            "chrome": "chrome.exe",
            "google chrome": "chrome.exe",
            "edge": "msedge.exe",
            "microsoft edge": "msedge.exe",
            "firefox": "firefox.exe",
            "notepad": "notepad.exe",
            "explorer": "explorer.exe",
            "file explorer": "explorer.exe",
            "calculator": "calc.exe",
            "calc": "calc.exe",
            "terminal": "WindowsTerminal.exe",
            "windows terminal": "WindowsTerminal.exe",
        }
    )
    site_aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "gmail": "https://mail.google.com",
            "youtube": "https://www.youtube.com",
            "github": "https://github.com",
            "google": "https://www.google.com",
            "reddit": "https://www.reddit.com",
            "chatgpt": "https://chatgpt.com",
            "calendar": "https://calendar.google.com",
            "drive": "https://drive.google.com",
            "docs": "https://docs.google.com",
        }
    )
    settings_topics: dict[str, str] = Field(
        default_factory=lambda: {
            "wifi": "ms-settings:network-wifi",
            "bluetooth": "ms-settings:bluetooth",
            "airplane mode": "ms-settings:network-airplanemode",
            "display": "ms-settings:display",
            "sound": "ms-settings:sound",
            "battery": "ms-settings:batterysaver",
            "privacy": "ms-settings:privacy",
        }
    )


class SafetyConfig(BaseModel):
    kill_switch_hotkey: str = "<ctrl>+<shift>+<f12>"
    confirm_timeout_seconds: float = Field(default=15.0, ge=2.0, le=120.0)
    require_destructive_confirmation: bool = True
    start_elevated: bool = False
    max_actions_per_second: float = Field(default=5.0, ge=0.5, le=60.0)
    max_steps_per_command: int = Field(default=8, ge=1, le=50)
    wait_cap_seconds: float = Field(default=3.0, ge=0.1, le=10.0)
    confirm_keywords: list[str] = Field(
        default_factory=lambda: [
            "delete",
            "remove",
            "send",
            "submit",
            "purchase",
            "buy",
            "pay",
            "confirm order",
            "close without saving",
            "uninstall",
            "format",
            "empty trash",
        ]
    )
    sensitive_title_patterns: list[str] = Field(
        default_factory=lambda: [
            ".env",
            ".api-key",
            "api key",
            "secret",
            "token",
            "credential",
            "id_rsa",
            "private key",
            "password",
            "passphrase",
            "wallet",
            "seed phrase",
            "2fa",
            "recovery code",
            "bank",
            "payment",
            "checkout",
            "vault",
        ]
    )
    sensitive_window_keywords: list[str] = Field(default_factory=list)
    blocklist_apps: list[str] = Field(default_factory=list)
    blocklist_window_titles: list[str] = Field(default_factory=list)

    @field_validator("require_destructive_confirmation")
    @classmethod
    def _must_keep_destructive_gate(cls, v: bool) -> bool:
        if not v:
            raise ValueError("Destructive action confirmation gate cannot be fully disabled")
        return v

    @field_validator("kill_switch_hotkey")
    @classmethod
    def _valid_kill_switch(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Kill switch hotkey cannot be empty")
        return clean

    def all_sensitive_patterns(self) -> list[str]:
        """Return deduplicated sensitive title patterns."""
        seen: set[str] = set()
        out: list[str] = []
        for pat in (*self.sensitive_title_patterns, *self.sensitive_window_keywords):
            p = pat.strip().lower()
            if p and p not in seen:
                seen.add(p)
                out.append(p)
        return out


class AudioConfig(BaseModel):
    stt_provider: Literal["auto", "groq_whisper", "groq", "local", "faster-whisper"] = "auto"
    whisper_model: str = "small.en"
    whisper_compute_type: str = "int8"
    whisper_beam_size: int = Field(default=5, ge=1, le=10)
    groq_stt_timeout_seconds: float = Field(default=3.5, ge=0.5, le=15.0)
    language: str = "en"
    mic_device: str = ""
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    ring_buffer_ms: int = Field(default=300, ge=0, le=2000)
    vad_pause_ms: int = Field(default=400, ge=150, le=2000)
    vad_pad_ms: int = Field(default=300, ge=0, le=1000)
    push_to_talk_key: str = "ctrl_r"
    push_to_talk_hotkey: str = "<ctrl>+<space>"
    typed_fallback_hotkey: str = "<ctrl>+<shift>+<space>"
    continuous_mode: bool = False
    speak_replies: bool = False
    volume_step: int = Field(default=10, ge=1, le=50)
    brightness_step: int = Field(default=10, ge=1, le=50)

    @field_validator("push_to_talk_key", "language", "whisper_model")
    @classmethod
    def _non_empty_audio_str(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Audio configuration field cannot be empty")
        return clean


class GroqConfig(BaseModel):
    endpoint: str = "https://api.groq.com/openai/v1/chat/completions"
    model: str = "openai/gpt-oss-20b"
    reasoning_effort: str = "low"
    stt_endpoint: str = "https://api.groq.com/openai/v1/audio/transcriptions"
    stt_model: str = "whisper-large-v3-turbo"
    rpm_limit: int = Field(default=30, ge=1, le=10000)
    tpm_limit: int = Field(default=12000, ge=100, le=10000000)


class GeminiConfig(BaseModel):
    model: str = "gemini-2.5-flash"
    rpm_limit: int = Field(default=15, ge=1, le=10000)
    tpm_limit: int = Field(default=250000, ge=100, le=10000000)


class LLMConfig(BaseModel):
    provider_order: list[str] = Field(default_factory=lambda: ["groq", "gemini"])
    timeout_seconds: float = Field(default=6.0, ge=1.0, le=60.0)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    max_actions_per_step: int = Field(default=5, ge=1, le=10)
    groq: GroqConfig = Field(default_factory=GroqConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)


class ParaglideConfig(BaseModel):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    tree: TreeConfig = Field(default_factory=TreeConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)


def get_user_config_path() -> Path:
    """Return %APPDATA%\\Paraglide\\config.toml on Windows (or ~/.config/paraglide/config.toml)."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Paraglide" / "config.toml"
    return Path.home() / ".config" / "paraglide" / "config.toml"


def _get_legacy_user_config_path() -> Path:
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Skyfall" / "config.toml"
    return Path.home() / ".config" / "skyfall" / "config.toml"


def migrate_legacy_skyfall_profile() -> None:
    """One-time migration from legacy %APPDATA%\\Skyfall & 'Skyfall' keyring, leaving old ones untouched."""
    new_cfg_path = get_user_config_path()
    old_cfg_path = _get_legacy_user_config_path()
    if not new_cfg_path.is_file() and old_cfg_path.is_file():
        try:
            new_cfg_path.parent.mkdir(parents=True, exist_ok=True)
            new_cfg_path.write_bytes(old_cfg_path.read_bytes())
        except Exception:
            pass

    try:
        import keyring

        for env_var in ("GROQ_API_KEY", "GEMINI_API_KEY"):
            cur = keyring.get_password(KEYRING_SERVICE, env_var)
            if cur and cur.strip():
                continue
            legacy = keyring.get_password("Skyfall", env_var)
            if legacy and legacy.strip():
                keyring.set_password(KEYRING_SERVICE, env_var, legacy.strip())
    except Exception:
        pass


def find_config_path(explicit_path: Path | str | None = None) -> Path:
    """Locate bundled config.toml from explicit path, CWD, or repository root."""
    if explicit_path is not None:
        return Path(explicit_path)
    cwd_candidate = Path.cwd() / "config.toml"
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parent.parent / "config.toml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(
    config_path: Path | str | None = None,
    user_config_path: Path | str | None = None,
) -> ParaglideConfig:
    """Load bundled config.toml merged with %APPDATA%\\Paraglide\\config.toml (user wins)."""
    load_dotenv(override=False)
    if config_path is None and user_config_path is None:
        migrate_legacy_skyfall_profile()
    bundled_path = find_config_path(config_path)
    raw: dict[str, Any] = {}
    if bundled_path.is_file():
        with bundled_path.open("rb") as f:
            raw = tomllib.load(f)

    # Only merge user config when caller didn't pass an explicit standalone test config
    user_path = (
        Path(user_config_path)
        if user_config_path is not None
        else (None if config_path is not None else get_user_config_path())
    )
    if user_path is not None and user_path.is_file():
        with user_path.open("rb") as f:
            user_raw = tomllib.load(f)
        raw = _deep_merge(raw, user_raw)

    return ParaglideConfig.model_validate(raw)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, str):
        escaped = val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(x) for x in val) + "]"
    return _toml_value(str(val))


def _dump_toml_section(prefix: str, data: dict[str, Any], lines: list[str]) -> None:
    scalars: list[tuple[str, Any]] = []
    subtables: list[tuple[str, dict[str, Any]]] = []
    for k, v in data.items():
        if isinstance(v, dict):
            subtables.append((k, v))
        else:
            scalars.append((k, v))

    if prefix and scalars:
        lines.append(f"[{prefix}]")
        for k, v in scalars:
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")

    for k, sub in subtables:
        sub_key = f"{prefix}.{k}" if prefix else k
        if all(not isinstance(sv, dict) for sv in sub.values()):
            lines.append(f"[{sub_key}]")
            for sk, sv in sub.items():
                key_fmt = _toml_value(sk) if any(c in sk for c in (" ", ".", "-", ":")) else sk
                lines.append(f"{key_fmt} = {_toml_value(sv)}")
            lines.append("")
        else:
            _dump_toml_section(sub_key, sub, lines)


def save_user_config(cfg: ParaglideConfig, path: Path | str | None = None) -> Path:
    """Persist ParaglideConfig to %APPDATA%\\Paraglide\\config.toml (never stores API keys)."""
    target = Path(path) if path is not None else get_user_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Paraglide user settings (overrides bundled config.toml)", ""]
    _dump_toml_section("", cfg.model_dump(), lines)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def get_api_key(env_var: str) -> str | None:
    """Retrieve an API key from Windows Credential Manager (keyring) or .env/env fallback."""
    try:
        import keyring

        val = keyring.get_password(KEYRING_SERVICE, env_var)
        if val and val.strip():
            return val.strip()
    except Exception:
        pass
    val = os.environ.get(env_var, "").strip()
    return val or None


def set_api_key(env_var: str, value: str) -> None:
    """Store (or clear) an API key in Windows Credential Manager via keyring."""
    import keyring

    clean = value.strip()
    if clean:
        keyring.set_password(KEYRING_SERVICE, env_var, clean)
    else:
        delete_api_key(env_var)


def delete_api_key(env_var: str) -> None:
    """Remove an API key from Windows Credential Manager via keyring."""
    import keyring

    try:
        keyring.delete_password(KEYRING_SERVICE, env_var)
    except Exception:
        pass


def set_start_with_windows(enabled: bool) -> bool:
    """Enable or disable HKCU Run startup entry for Paraglide on Windows."""
    if sys.platform != "win32":
        return False
    import winreg

    run_key = r"Software\Microsoft\Windows\CurrentVersion\Run"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, run_key, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                cmd = f'"{sys.executable}" -m paraglide'
                winreg.SetValueEx(key, "Paraglide", 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, "Paraglide")
                except FileNotFoundError:
                    pass
        return True
    except Exception:
        return False
