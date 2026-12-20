"""Tests verifying complete Skyfall -> Paraglide rename and legacy migration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from paraglide.config import migrate_legacy_skyfall_profile


def test_no_leftover_skyfall_strings() -> None:
    """No 'skyfall' strings remain except in migration code, this test, or CHANGELOG."""
    root = Path(__file__).resolve().parents[1]
    allowed_paths = {
        (root / "paraglide" / "config.py").resolve(),
        (root / "tests" / "test_rename_paraglide.py").resolve(),
    }
    offenders: list[str] = []

    scan_files = (
        list((root / "paraglide").rglob("*.py"))
        + list((root / "tests").rglob("*.py"))
        + [
            root / "pyproject.toml",
            root / "config.toml",
            root / "LICENSE",
            root / ".env.example",
        ]
    )
    for f in scan_files:
        if not f.is_file() or f.resolve() in allowed_paths:
            continue
        if f.name.upper().startswith("CHANGELOG"):
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        if "skyfall" in txt.lower():
            offenders.append(str(f.relative_to(root)))

    assert offenders == [], f"Leftover legacy name in: {offenders}"


def test_legacy_migration_copies_without_modifying_old_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    appdata = tmp_path / "AppData"
    old_dir = appdata / "Skyfall"
    old_dir.mkdir(parents=True)
    old_cfg = old_dir / "config.toml"
    old_cfg.write_text('[general]\ntheme = "light"\n', encoding="utf-8")

    monkeypatch.setenv("APPDATA", str(appdata))

    store: dict[tuple[str, str], str] = {
        ("Skyfall", "GROQ_API_KEY"): "gsk_legacy_123",
    }

    class _FakeKeyring:
        @staticmethod
        def get_password(service: str, username: str) -> str | None:
            return store.get((service, username))

        @staticmethod
        def set_password(service: str, username: str, password: str) -> None:
            store[(service, username)] = password

    monkeypatch.setitem(sys.modules, "keyring", _FakeKeyring)

    migrate_legacy_skyfall_profile()

    new_cfg = appdata / "Paraglide" / "config.toml"
    assert new_cfg.is_file()
    assert 'theme = "light"' in new_cfg.read_text(encoding="utf-8")
    assert old_cfg.is_file()  # old file untouched
    assert store[("Paraglide", "GROQ_API_KEY")] == "gsk_legacy_123"
    assert store[("Skyfall", "GROQ_API_KEY")] == "gsk_legacy_123"  # old key untouched

    # Subsequent migration must NOT overwrite existing Paraglide config or key
    new_cfg.write_text('[general]\ntheme = "dark"\n', encoding="utf-8")
    store[("Paraglide", "GROQ_API_KEY")] = "gsk_new_456"
    migrate_legacy_skyfall_profile()
    assert 'theme = "dark"' in new_cfg.read_text(encoding="utf-8")
    assert store[("Paraglide", "GROQ_API_KEY")] == "gsk_new_456"
