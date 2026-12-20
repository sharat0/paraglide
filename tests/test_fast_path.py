"""Unit tests for the fast-path command router and RapidFuzz matcher."""

from __future__ import annotations

from paraglide.config import RouterConfig
from paraglide.platform.base import InteractableRole, Rect, UIElement, WindowInfo
from paraglide.router.fast_path import FastPathMatcher


def _el(
    el_id: int,
    name: str,
    role: InteractableRole = InteractableRole.BUTTON,
    enabled: bool = True,
) -> UIElement:
    return UIElement(
        id=el_id,
        runtime_id=(1, el_id),
        role=role,
        name=name,
        automation_id=f"id_{el_id}",
        rect=Rect(10, 10, 100, 40),
        enabled=enabled,
        patterns=["Invoke"],
    )


def test_rule_based_commands() -> None:
    matcher = FastPathMatcher(RouterConfig(fuzzy_threshold=85.0))
    elements = [
        _el(1, "Save"),
        _el(2, "Settings"),
        _el(3, "Downloads", role=InteractableRole.LIST_ITEM),
    ]
    windows = [
        WindowInfo(handle=1, title="Visual Studio Code", process_name="Code.exe", pid=10),
        WindowInfo(handle=2, title="Google Chrome", process_name="chrome.exe", pid=20),
    ]

    r_click = matcher.match("click Save", elements)
    assert r_click.status == "matched"
    assert r_click.action is not None
    assert r_click.action.action_type == "invoke"
    assert r_click.action.target_element is not None
    assert r_click.action.target_element.id == 1

    r_type = matcher.match("type hello world", elements)
    assert r_type.status == "matched"
    assert r_type.action is not None
    assert r_type.action.action_type == "type_text"
    assert r_type.action.value == "hello world"

    r_hotkey = matcher.match("press ctrl s", elements)
    assert r_hotkey.status == "matched"
    assert r_hotkey.action is not None
    assert r_hotkey.action.action_type == "hotkey"
    assert r_hotkey.action.value == "ctrl+s"

    r_scroll = matcher.match("scroll down", elements)
    assert r_scroll.status == "matched"
    assert r_scroll.action is not None
    assert r_scroll.action.action_type == "scroll"
    assert r_scroll.action.value == "down:3"

    r_switch = matcher.match("switch to Chrome", elements, windows=windows)
    assert r_switch.status == "matched"
    assert r_switch.action is not None
    assert r_switch.action.action_type == "switch_window"
    assert r_switch.action.target_window is not None
    assert r_switch.action.target_window.handle == 2

    r_close = matcher.match("close this", elements)
    assert r_close.status == "matched"
    assert r_close.action is not None
    assert r_close.action.action_type == "close_window"

    r_back = matcher.match("go back", elements)
    assert r_back.status == "matched"
    assert r_back.action is not None
    assert r_back.action.action_type == "go_back"

    r_select = matcher.match("select Downloads", elements)
    assert r_select.status == "matched"
    assert r_select.action is not None
    assert r_select.action.target_element is not None
    assert r_select.action.target_element.id == 3

    r_open_app = matcher.match("open Notepad", elements)
    assert r_open_app.status == "matched"
    assert r_open_app.action is not None
    assert r_open_app.action.action_type == "launch_app"
    assert r_open_app.action.value == "Notepad"


def test_fuzzy_match_typo_and_disabled_skip() -> None:
    matcher = FastPathMatcher(RouterConfig(fuzzy_threshold=85.0))
    elements = [
        _el(1, "Settings", enabled=True),
        _el(2, "Submit", enabled=False),
    ]

    r_typo = matcher.match("click Setings", elements)
    assert r_typo.status == "matched"
    assert r_typo.action is not None
    assert r_typo.action.target_element is not None
    assert r_typo.action.target_element.id == 1

    # Disabled element should not be matched
    r_disabled = matcher.match("click Submit", elements)
    assert r_disabled.status == "slow_path"


def test_ambiguity_detection() -> None:
    matcher = FastPathMatcher(RouterConfig(fuzzy_threshold=85.0, ambiguity_margin=5.0))
    elements = [
        _el(10, "Delete"),
        _el(11, "Delete"),
    ]
    res = matcher.match("click Delete", elements)
    assert res.status == "ambiguous"
    assert len(res.candidates) == 2


def test_conversational_command_goes_to_slow_path() -> None:
    matcher = FastPathMatcher()
    elements = [_el(1, "Save"), _el(2, "Cancel")]
    res = matcher.match("find the quarterly report and email it to Alex", elements)
    assert res.status == "slow_path"


def test_fast_path_latency_under_100ms() -> None:
    matcher = FastPathMatcher()
    elements = [_el(i, f"Toolbar Button {i}") for i in range(1, 250)]
    elements.append(_el(999, "Export PDF"))

    res = matcher.match("click Export PDF", elements)
    assert res.status == "matched"
    assert res.latency_ms < 100.0


def test_in_app_command_parsing_and_missing_window_error() -> None:
    matcher = FastPathMatcher()
    windows = [
        WindowInfo(handle=1, title="Untitled - Notepad", process_name="notepad.exe", pid=10),
    ]

    ok_res = matcher.match("type hello in notepad", [], windows=windows)
    assert ok_res.status == "matched"
    assert ok_res.action is not None
    assert ok_res.action.action_type == "type_text"
    assert ok_res.action.value == "hello"
    assert ok_res.action.target_window is not None
    assert ok_res.action.target_window.handle == 1

    err_res = matcher.match("type test in nonexistentapp", [], windows=windows)
    assert err_res.status == "error"
    assert err_res.action is None


def test_open_site_in_browser_and_filler_words() -> None:
    matcher = FastPathMatcher()
    windows = [
        WindowInfo(handle=1, title="New Tab - Google Chrome", process_name="chrome.exe", pid=10),
        WindowInfo(handle=2, title="Untitled - Notepad", process_name="notepad.exe", pid=20),
    ]

    r1 = matcher.match("open gmail inside chrome", [], windows=windows)
    assert r1.status == "matched"
    assert r1.action is not None
    assert r1.action.action_type == "open_url"
    assert r1.action.value == "https://mail.google.com"
    assert r1.action.target_window is not None
    assert r1.action.target_window.handle == 1

    r2 = matcher.match("open gmail.com in chrome browser", [], windows=windows)
    assert r2.status == "matched"
    assert r2.action is not None
    assert r2.action.action_type == "open_url"
    assert r2.action.value == "https://gmail.com"
    assert r2.action.target_window is not None
    assert r2.action.target_window.handle == 1

    r3 = matcher.match("type hi in notepad app", [], windows=windows)
    assert r3.status == "matched"
    assert r3.action is not None
    assert r3.action.action_type == "type_text"
    assert r3.action.value == "hi"
    assert r3.action.target_window is not None
    assert r3.action.target_window.handle == 2


def test_matcher_excludes_urls_and_chrome_extensions() -> None:
    matcher = FastPathMatcher()
    elements = [
        _el(1, "chrome-extension://abcdef1234567890/popup.html"),
        _el(2, "https://mail.google.com/mail/u/0/"),
        _el(3, "550e8400-e29b-41d4-a716-446655440000"),
    ]
    res = matcher.match("click popup", elements)
    assert res.status == "slow_path"


def test_compound_splitting_vs_salt_and_pepper() -> None:
    matcher = FastPathMatcher()
    assert matcher.split_compound("open notepad and type hello") == [
        "open notepad",
        "type hello",
    ]
    assert matcher.split_compound("type salt and pepper") == ["type salt and pepper"]


def test_exit_app_and_clear_parsing() -> None:
    matcher = FastPathMatcher()
    windows = [WindowInfo(handle=1, title="Untitled - Notepad", process_name="notepad.exe", pid=10)]
    r_exit = matcher.match("exit notepad", [], windows=windows)
    assert r_exit.status == "matched"
    assert r_exit.action is not None
    assert r_exit.action.action_type == "close_window"
    assert r_exit.action.target_window is not None
    assert r_exit.action.target_window.handle == 1

    r_clear = matcher.match("clear", [])
    assert r_clear.status == "matched"
    assert r_clear.action is not None
    assert r_clear.action.action_type == "clear"

    r_clear_np = matcher.match("clear notepad", [], windows=windows)
    assert r_clear_np.status == "matched"
    assert r_clear_np.action is not None
    assert r_clear_np.action.action_type == "clear"
    assert r_clear_np.action.target_window is not None
    assert r_clear_np.action.target_window.handle == 1

    # Multi-step with slow-path second half must not falsely match unrelated IDE labels
    ide_els = [
        _el(59, "Terminal 2, python Run the command: python -m paraglide"),
        _el(65, "Antigravity, Antigravity — signed in as user"),
    ]
    r_slow = matcher.match("open chrome and search for gmail", ide_els, windows=windows)
    assert r_slow.status == "slow_path"


def test_newline_and_compound_newline() -> None:
    matcher = FastPathMatcher()
    for phrase in ("next line", "new line", "newline", "line break"):
        res = matcher.match(phrase, [])
        assert res.status == "matched"
        assert res.action is not None
        assert res.action.action_type == "hotkey"
        assert res.action.value == "enter"

    assert matcher.split_compound("type hello and then next line and then type world") == [
        "type hello",
        "next line",
        "type world",
    ]


def test_open_new_tab_in_chrome_avoids_ambiguity() -> None:
    matcher = FastPathMatcher()
    windows = [WindowInfo(handle=2, title="Google Chrome", process_name="chrome.exe", pid=20)]
    chrome_els = [
        _el(1, "New Tab", role=InteractableRole.BUTTON),
        _el(2, "New Tab", role=InteractableRole.TAB),
    ]
    for phrase in ("open a new tab on chrome", "open new tab in chrome", "new tab"):
        res = matcher.match(phrase, chrome_els, windows=windows)
        assert res.status == "matched"
        assert res.action is not None
        assert res.action.action_type == "hotkey"
        assert res.action.value == "ctrl+t"
        if "chrome" in phrase:
            assert res.action.target_window is not None
            assert res.action.target_window.handle == 2

    res_multi = matcher.match("Open a new tab and search for Gmail", chrome_els, windows=windows)
    assert res_multi.status == "slow_path"

    for close_phrase in ("close tab", "close this tab", "close this tab in chrome"):
        r_ct = matcher.match(close_phrase, chrome_els, windows=windows)
        assert r_ct.status == "matched"
        assert r_ct.action is not None
        assert r_ct.action.action_type == "hotkey"
        assert r_ct.action.value == "ctrl+w"
