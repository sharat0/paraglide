"""Paraglide entry point: PySide6 voice + overlay UI by default, `--cli` for debug CLI."""

from __future__ import annotations

import argparse
import sys

from paraglide.actions import (
    Action,
    ActionExecutor,
    KillSwitch,
    SafetyGuard,
    cli_confirm_callback,
)
from paraglide.config import load_config
from paraglide.router.fast_path import FastPathMatcher
from paraglide.tree.cache import TreeCache


def _print_banner(kill_hotkey: str) -> None:
    print("Paraglide v0.1.0 — Debug CLI (Tree Cache + Fast-Path + ActionExecutor + Safety)")
    print("Type a command (e.g., 'click Save', 'press ctrl s', 'scroll down', 'type hello').")
    print(f"Global kill switch: {kill_hotkey}")
    print("Inspector commands: :tree | :diff | :windows | :refresh | :log | :quit\n")


def run_cli() -> int:
    """Run the interactive debug CLI loop (`python -m paraglide --cli`)."""
    if sys.platform != "win32":
        print("Error: Only Windows (UIA) backend is currently implemented.", file=sys.stderr)
        return 1

    from paraglide.platform.windows_uia import WindowsUIABackend

    cfg = load_config()
    backend = WindowsUIABackend()
    cache = TreeCache(
        backend=backend,
        tree_config=cfg.tree,
        safety_config=cfg.safety,
    )
    kill_switch = KillSwitch(cfg.safety.kill_switch_hotkey)
    safety = SafetyGuard(
        config=cfg.safety,
        kill_switch=kill_switch,
        enable_disk_logging=cfg.general.enable_logging,
    )
    executor = ActionExecutor(
        backend=backend,
        tree_cache=cache,
        safety=safety,
        allow_start_search_fallback=cfg.router.allow_start_search_fallback,
    )
    matcher = FastPathMatcher(cfg.router)

    cache.start()
    kill_switch.start_hotkey_listener()
    _print_banner(cfg.safety.kill_switch_hotkey)

    last_llm_snapshot: dict[int, str] | None = None

    try:
        while True:
            try:
                raw = input("paraglide> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not raw:
                continue

            cmd_lower = raw.lower()
            if cmd_lower in (":quit", ":exit", "quit", "exit"):
                break

            if cmd_lower == ":refresh":
                cache.refresh_full()
                snap = cache.get_snapshot()
                title = snap.window.title if snap.window else "(none)"
                print(f"[refreshed] window='{title}' elements={len(snap.elements)}")
                continue

            if cmd_lower == ":windows":
                wins = cache.list_windows()
                for idx, w in enumerate(wins, 1):
                    print(f"  {idx}. {w.title} ({w.process_name})")
                continue

            if cmd_lower == ":log":
                entries = safety.get_log()
                if not entries:
                    print("[log] (empty)")
                for idx, entry in enumerate(entries, 1):
                    ts = entry.timestamp.strftime("%H:%M:%S")
                    status = "OK" if entry.result.success else "FAIL"
                    err = f" err={entry.result.error}" if entry.result.error else ""
                    print(
                        f"  {idx}. [{ts}] {status} {entry.action.type} "
                        f"method={entry.result.method_used} win={entry.window_title!r}{err}"
                    )
                continue

            if cmd_lower == ":llmlog":
                from paraglide.llm.gate import format_llm_log

                print(format_llm_log())
                continue

            if cmd_lower == ":tree":
                text, last_llm_snapshot, snap = cache.build_llm_context(previous_snapshot=None)
                title = snap.window.title if snap.window else "(none)"
                proc = snap.window.process_name if snap.window else ""
                print(f"[window] {title} ({proc}) | cached={len(snap.elements)}")
                if snap.poor_accessibility:
                    print("[notice] This app has poor accessibility support.")
                if snap.is_blocked:
                    print(f"[privacy] {text}")
                else:
                    print(text)
                continue

            if cmd_lower == ":coverage":
                from paraglide.tree.coverage import compute_coverage_report

                snap = cache.get_snapshot()
                rep = compute_coverage_report(
                    snap.window, snap.elements, backend, cfg.tree.poor_accessibility_threshold
                )
                print(
                    f"[coverage] window={rep.window_title!r} proc={rep.process_name!r} "
                    f"class={rep.class_name!r} score={rep.coverage_percent:.0f}% "
                    f"({rep.elements_found}/{rep.expected_baseline})"
                )
                print(f"  {rep.message}")
                continue

            if cmd_lower == ":diff":
                text, last_llm_snapshot, snap = cache.build_llm_context(
                    previous_snapshot=last_llm_snapshot
                )
                print(text)
                continue

            kill_switch.reset()
            segments = matcher.split_compound(raw)
            if len(segments) > 1:
                outcomes = executor.execute_compound(
                    raw, matcher=matcher, confirm_cb=cli_confirm_callback
                )
                for idx, (seg, route_res, exec_res) in enumerate(outcomes, 1):
                    if exec_res is None:
                        print(f"[step {idx}/{len(segments)} {route_res.status}] {seg!r}: {route_res.reason}")
                        break
                    status_tag = "executed" if exec_res.success else "failed"
                    err_part = f" | error={exec_res.error}" if exec_res.error else ""
                    print(
                        f"[step {idx}/{len(segments)} {status_tag}] {seg!r} "
                        f"method={exec_res.method_used} verified={exec_res.verified} "
                        f"fg={exec_res.foreground_window_title!r}{err_part}"
                    )
                continue

            snap = cache.get_snapshot()
            if snap.poor_accessibility:
                print("[notice] This app has poor accessibility support.")

            need_windows = (
                cmd_lower.startswith("switch to ")
                or cmd_lower.startswith(("close ", "quit ", "exit ", "clear "))
                or any(prep in cmd_lower for prep in (" in ", " inside ", " on ", " within "))
            )
            windows = cache.list_windows() if need_windows else None
            result = matcher.match(raw, snap.elements, windows=windows)

            if result.status == "matched" and result.action is not None:
                exec_res = executor.execute_fast_path(
                    result.action,
                    confirm_cb=cli_confirm_callback,
                    matcher=matcher,
                )
                status_tag = "executed" if exec_res.success else "failed"
                err_part = f" | error={exec_res.error}" if exec_res.error else ""
                print(
                    f"[{status_tag}] route={result.latency_ms:.2f}ms "
                    f"exec={exec_res.duration_ms:.2f}ms method={exec_res.method_used} "
                    f"verified={exec_res.verified} fg={exec_res.foreground_window_title!r}{err_part}"
                )
            elif result.status == "error":
                print(f"[error {result.latency_ms:.2f}ms] {result.reason}")
            elif result.status == "ambiguous":
                print(f"[ambiguous {result.latency_ms:.2f} ms] Multiple matches:")
                for idx, (el, score) in enumerate(result.candidates, 1):
                    print(
                        f"  {idx}. {el.to_compact_line(cfg.tree.max_name_length)} "
                        f"(score={score:.1f})"
                    )
                choice = input("Pick a number (or Enter to cancel): ").strip()
                if choice.isdigit():
                    pick = int(choice)
                    if 1 <= pick <= len(result.candidates):
                        chosen_el, _ = result.candidates[pick - 1]
                        exec_res = executor.execute(
                            Action(type="invoke", target_id=chosen_el.id),
                            confirm_cb=cli_confirm_callback,
                        )
                        status_tag = "executed" if exec_res.success else "failed"
                        err_part = f" | error={exec_res.error}" if exec_res.error else ""
                        print(
                            f"[{status_tag}] exec={exec_res.duration_ms:.2f}ms "
                            f"method={exec_res.method_used} "
                            f"verified={exec_res.verified} fg={exec_res.foreground_window_title!r}{err_part}"
                        )
            else:
                print(f"[slow-path {result.latency_ms:.2f} ms] needs LLM (not enabled)")
    finally:
        kill_switch.stop_hotkey_listener()
        cache.stop()

    return 0


def run_gui(debug_audio: bool = False) -> int:
    """Launch the PySide6 non-activating overlay + voice pipeline."""
    if sys.platform != "win32":
        print("Error: Only Windows (UIA) backend is currently implemented.", file=sys.stderr)
        return 1

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    cfg = load_config()
    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(False)

    from paraglide.app import ParaglideController
    from paraglide.platform.windows_uia import WindowsUIABackend
    from paraglide.ui.onboarding import OnboardingWizard
    from paraglide.ui.overlay import ParaglideOverlay, ParaglideTray, TypedFallbackDialog
    from paraglide.ui.settings import SettingsWindow

    backend = WindowsUIABackend()
    cache = TreeCache(
        backend=backend,
        tree_config=cfg.tree,
        safety_config=cfg.safety,
    )
    overlay = ParaglideOverlay(
        theme=cfg.general.theme,
        confirm_timeout_seconds=cfg.safety.confirm_timeout_seconds,
        position=cfg.general.overlay_position,
    )
    typed_dialog = TypedFallbackDialog()
    tray = ParaglideTray()

    controller = ParaglideController(
        cfg=cfg,
        backend=backend,
        tree_cache=cache,
        overlay=overlay,
        typed_dialog=typed_dialog,
        tray=tray,
        debug_audio=debug_audio,
    )

    active_windows: dict[str, Any] = {"settings": None, "wizard": None}

    def _open_onboarding() -> None:
        wiz = active_windows.get("wizard")
        if wiz is not None and wiz.isVisible():
            wiz.raise_()
            wiz.activateWindow()
            return
        wiz = OnboardingWizard(controller=controller)
        active_windows["wizard"] = wiz
        wiz.show()
        wiz.raise_()
        wiz.activateWindow()

    def _open_settings() -> None:
        dlg = active_windows.get("settings")
        if dlg is not None and dlg.isVisible():
            dlg.raise_()
            dlg.activateWindow()
            return
        dlg = SettingsWindow(controller=controller, on_rerun_onboarding=_open_onboarding)
        active_windows["settings"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    tray.settings_requested.connect(_open_settings)
    tray.onboarding_requested.connect(_open_onboarding)
    tray.quit_requested.connect(qt_app.quit)
    qt_app.aboutToQuit.connect(controller.stop)

    controller.start()
    if not cfg.general.onboarding_completed:
        QTimer.singleShot(250, _open_onboarding)
    return qt_app.exec()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="paraglide", description="Paraglide voice computer-use agent")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the typed debug CLI instead of the voice + overlay UI",
    )
    parser.add_argument(
        "--debug-audio",
        action="store_true",
        help="Print utterance RMS/duration and save the last utterance as a temporary WAV",
    )
    args = parser.parse_args(argv)
    code = run_cli() if args.cli else run_gui(debug_audio=args.debug_audio)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
