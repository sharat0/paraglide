"""Action executor with fresh element re-verification, UIA-first execution, and safety checks."""

from __future__ import annotations

import time

from paraglide.actions.models import Action, ActionResult
from paraglide.actions.safety import ConfirmationCallback, SafetyGuard
from paraglide.platform.base import AccessibilityBackend, InteractableRole, UIElement, WindowInfo
from paraglide.router.fast_path import FastPathAction, FastPathMatcher, FastPathResult
from paraglide.tree.cache import TreeCache


class ActionExecutor:
    """Executes structured Actions safely against the OS accessibility backend."""

    def __init__(
        self,
        backend: AccessibilityBackend,
        tree_cache: TreeCache,
        safety: SafetyGuard | None = None,
        allow_start_search_fallback: bool = False,
    ) -> None:
        self._backend = backend
        self._cache = tree_cache
        self._safety = safety or SafetyGuard()
        self._allow_start_search_fallback = allow_start_search_fallback

    def execute_batch(
        self,
        actions: list[Action],
        confirm_cb: ConfirmationCallback | None = None,
        expected_window_handle: int | None = None,
        expected_window_title: str | None = None,
    ) -> list[ActionResult]:
        """Execute a sequence of actions, enforcing step limits and kill switch."""
        results: list[ActionResult] = []
        max_steps = self._safety.max_steps_per_command

        for idx, action in enumerate(actions):
            if self._safety.kill_switch.is_aborted():
                results.append(
                    ActionResult(
                        success=False,
                        method_used="aborted",
                        error="Aborted by global kill switch",
                    )
                )
                break

            if idx >= max_steps:
                results.append(
                    ActionResult(
                        success=False,
                        method_used="step_limit",
                        error=f"Exceeded max steps per command ({max_steps})",
                    )
                )
                break

            res = self.execute(
                action,
                confirm_cb=confirm_cb,
                expected_window_handle=expected_window_handle,
                expected_window_title=expected_window_title,
            )
            results.append(res)
            if not res.success:
                break

        return results

    def execute_fast_path(
        self,
        fast_action: FastPathAction,
        confirm_cb: ConfirmationCallback | None = None,
        matcher: FastPathMatcher | None = None,
    ) -> ActionResult:
        """Convert a FastPathAction into an Action (or window operation) and execute it."""
        t0 = time.perf_counter()
        if self._safety.kill_switch.is_aborted():
            return self._finish(
                False, "aborted", t0, error="Aborted by global kill switch"
            )

        if fast_action.action_type == "switch_window":
            if fast_action.target_window is None:
                return self._finish(False, "none", t0, error="No target window specified")
            blocked, reason = self._safety.is_window_blocked(fast_action.target_window)
            if blocked:
                return self._finish(False, "blocked", t0, error=reason)
            ok = self._backend.focus_window(fast_action.target_window.handle)
            live = self._backend.get_foreground_window()
            fg_title = live.title if live else ""
            if ok and live is not None and live.handle == fast_action.target_window.handle:
                self._cache.refresh_full()
                return self._finish(
                    True,
                    "window:focus",
                    t0,
                    foreground_window_title=fg_title,
                    verified=True,
                )
            return self._finish(
                False,
                "wrong_foreground_window",
                t0,
                error=(
                    f'Failed to focus "{fast_action.target_window.title}"; '
                    f'foreground is "{fg_title or "(none)"}"'
                ),
                foreground_window_title=fg_title,
                verified=False,
            )

        expected_hwnd: int | None = None
        expected_title: str | None = None

        if fast_action.target_window is not None:
            blocked, reason = self._safety.is_window_blocked(fast_action.target_window)
            if blocked:
                return self._finish(False, "blocked", t0, error=reason)
            if self._backend.is_own_window(fast_action.target_window):
                return self._finish(
                    False,
                    "self_protection",
                    t0,
                    error=(
                        f"Refused to target Paraglide's own window "
                        f'"{fast_action.target_window.title}"'
                    ),
                    foreground_window_title=fast_action.target_window.title,
                )
            ok = self._backend.focus_window(fast_action.target_window.handle)
            live = self._backend.get_foreground_window()
            fg_title = live.title if live else ""
            if not ok or live is None or live.handle != fast_action.target_window.handle:
                return self._finish(
                    False,
                    "wrong_foreground_window",
                    t0,
                    error=(
                        f'Expected "{fast_action.target_window.title}" in foreground, '
                        f'got "{fg_title or "(none)"}"'
                    ),
                    foreground_window_title=fg_title,
                    verified=False,
                )
            self._cache.refresh_full()
            expected_hwnd = fast_action.target_window.handle
            expected_title = fast_action.target_window.title

            if fast_action.pending_command:
                active_matcher = matcher or FastPathMatcher()
                snap = self._cache.get_snapshot()
                sub_res = active_matcher.match(fast_action.pending_command, snap.elements)
                if sub_res.status == "matched" and sub_res.action is not None:
                    fast_action = sub_res.action
                else:
                    return self._finish(
                        False,
                        "none",
                        t0,
                        error=sub_res.reason or f'Could not match "{fast_action.pending_command}"',
                        foreground_window_title=fg_title,
                    )

        if fast_action.action_type == "open_url":
            url = fast_action.value or ""
            if expected_hwnd is not None:
                res_hl = self.execute(
                    Action(type="hotkey", value="ctrl+l"),
                    confirm_cb=confirm_cb,
                    expected_window_handle=expected_hwnd,
                    expected_window_title=expected_title,
                )
                if not res_hl.success:
                    return res_hl
                # Type URL directly via simulated keyboard (address bar focus)
                checked_win, err_res = self._verify_for_simulated_input(
                    t0, expected_hwnd, expected_title
                )
                if err_res is not None:
                    return err_res
                self._backend.simulate_type_text(url)
                self._backend.simulate_hotkey("enter")
                self._cache.refresh_full()
                return self._finish(
                    True,
                    "browser:address_bar",
                    t0,
                    foreground_window_title=checked_win.title if checked_win else "",
                    verified=True,
                )
            # Launch browser directly with URL
            proc = fast_action.target_process or "chrome.exe"
            ok, method, err = self._backend.launch_app(
                proc,
                target_process=proc,
                args=[url] if url else None,
                sensitive_patterns=self._safety._cfg.all_sensitive_patterns(),
                allow_start_search_fallback=self._allow_start_search_fallback,
            )
            post_win = self._backend.get_foreground_window()
            post_title = post_win.title if post_win else ""
            if ok:
                self._cache.refresh_full()
            return self._finish(
                ok,
                method,
                t0,
                error=err,
                foreground_window_title=post_title,
                verified=ok,
            )

        if fast_action.action_type == "launch_app":
            app = fast_action.value or ""
            ok, method, err = self._backend.launch_app(
                app,
                target_process=fast_action.target_process,
                sensitive_patterns=self._safety._cfg.all_sensitive_patterns(),
                allow_start_search_fallback=self._allow_start_search_fallback,
            )
            post_win = self._backend.get_foreground_window()
            post_title = post_win.title if post_win else ""
            if ok:
                self._cache.refresh_full()
            return self._finish(
                ok,
                method,
                t0,
                error=err,
                foreground_window_title=post_title,
                verified=ok,
            )

        if fast_action.action_type == "clear":
            live_win = self._backend.get_foreground_window()
            win_title = live_win.title if live_win else ""
            blocked, block_reason = self._safety.is_window_blocked(live_win)
            if blocked:
                return self._finish(
                    False, "blocked", t0, error=block_reason, foreground_window_title=win_title
                )
            confirm_hwnd = expected_hwnd or (live_win.handle if live_win else None)
            confirm_title = expected_title or win_title
            clear_act = Action(type="hotkey", value="ctrl+a+delete")
            t_confirm = time.perf_counter()
            approved = bool(
                confirm_cb(clear_act, None, live_win, "Clear all content (Ctrl+A + Delete)")
            ) if confirm_cb is not None else False
            t0 += time.perf_counter() - t_confirm
            if not approved:
                return self._finish(
                    False,
                    "unconfirmed",
                    t0,
                    error="Confirmation required to clear content",
                    foreground_window_title=win_title,
                )
            if confirm_hwnd is not None:
                cur_fg = self._backend.get_foreground_window()
                if cur_fg is None or cur_fg.handle != confirm_hwnd:
                    self._backend.focus_window(confirm_hwnd)
            checked_win, err_res = self._verify_for_simulated_input(
                t0, confirm_hwnd, confirm_title
            )
            if err_res is not None:
                return err_res
            self._backend.simulate_hotkey("ctrl+a")
            self._backend.simulate_hotkey("delete")
            self._cache.refresh_full()
            return self._finish(
                True,
                "simulated:clear",
                t0,
                foreground_window_title=checked_win.title if checked_win else "",
                verified=True,
            )

        if fast_action.action_type == "close_window":
            return self.execute(
                Action(type="hotkey", value="alt+f4"),
                confirm_cb=confirm_cb,
                expected_window_handle=expected_hwnd,
                expected_window_title=expected_title,
            )

        if fast_action.action_type == "go_back":
            return self.execute(
                Action(type="hotkey", value="alt+left"),
                confirm_cb=confirm_cb,
                expected_window_handle=expected_hwnd,
                expected_window_title=expected_title,
            )

        target_id = fast_action.target_element.id if fast_action.target_element else None
        action = Action(
            type=fast_action.action_type,  # type: ignore[arg-type]
            target_id=target_id,
            value=fast_action.value,
        )
        return self.execute(
            action,
            confirm_cb=confirm_cb,
            expected_window_handle=expected_hwnd,
            expected_window_title=expected_title,
        )

    def execute_compound(
        self,
        command: str,
        matcher: FastPathMatcher,
        confirm_cb: ConfirmationCallback | None = None,
        context_window: WindowInfo | None = None,
    ) -> list[tuple[str, FastPathResult, ActionResult | None]]:
        """Execute a potentially compound command sequentially, carrying window context."""
        segments = matcher.split_compound(command)
        outcomes: list[tuple[str, FastPathResult, ActionResult | None]] = []
        carried_window: WindowInfo | None = context_window

        for seg in segments:
            if self._safety.kill_switch.is_aborted():
                aborted_res = ActionResult(
                    success=False,
                    method_used="aborted",
                    error="Aborted by global kill switch",
                )
                outcomes.append((seg, FastPathResult(status="error", reason="Aborted"), aborted_res))
                break

            snap = self._cache.get_snapshot()
            need_windows = (
                seg.lower().startswith("switch to ")
                or seg.lower().startswith(("close ", "quit ", "exit "))
                or any(p in seg.lower() for p in (" in ", " inside ", " on ", " within "))
            )
            windows = self._backend.list_windows() if need_windows else None
            route_res = matcher.match(seg, snap.elements, windows=windows)

            if route_res.status != "matched" or route_res.action is None:
                outcomes.append((seg, route_res, None))
                break

            act = route_res.action
            if (
                act.target_window is None
                and carried_window is not None
                and act.action_type not in ("launch_app", "switch_window")
            ):
                act.target_window = carried_window

            exec_res = self.execute_fast_path(
                act, confirm_cb=confirm_cb, matcher=matcher
            )
            outcomes.append((seg, route_res, exec_res))
            if not exec_res.success:
                break

            if act.action_type in ("launch_app", "switch_window", "open_url") or act.target_window:
                carried_window = self._backend.get_foreground_window()

        return outcomes

    def execute(
        self,
        action: Action,
        confirm_cb: ConfirmationCallback | None = None,
        expected_window_handle: int | None = None,
        expected_window_title: str | None = None,
    ) -> ActionResult:
        """Execute a single Action with blocklist, confirmation, fresh check, and tree refresh."""
        t0 = time.perf_counter()

        if self._safety.kill_switch.is_aborted():
            res = self._finish(False, "aborted", t0, error="Aborted by global kill switch")
            self._safety.record_log(action, res)
            return res

        # 1. Execution-time blocklist check:
        # For launch_app, check the target app only (not the current foreground window).
        live_win: WindowInfo | None = self._backend.get_foreground_window()
        win_title = live_win.title if live_win else ""
        if action.type == "launch_app":
            target_app = (action.value or "").strip()
            blocked, block_reason = self._safety.is_window_blocked(
                WindowInfo(handle=0, title=target_app, process_name=target_app, pid=0)
            )
        else:
            blocked, block_reason = self._safety.is_window_blocked(live_win)

        if blocked:
            res = self._finish(
                False,
                "blocked",
                t0,
                error=block_reason,
                foreground_window_title=win_title,
            )
            self._safety.record_log(action, res, window_title=win_title)
            return res

        # 2. Resolve and re-verify target_id if specified
        cached_el: UIElement | None = None
        fresh_el: UIElement | None = None
        target_win_handle: int | None = live_win.handle if live_win else None
        if action.target_id is not None:
            cached_el = self._cache.get_element_by_id(action.target_id)
            if cached_el is None:
                res = self._finish(
                    False,
                    "stale_element",
                    t0,
                    error=f"Element id {action.target_id} not found in TreeCache",
                    foreground_window_title=win_title,
                )
                self._safety.record_log(action, res, window_title=win_title)
                return res

            if cached_el.window_handle is not None:
                target_win_handle = cached_el.window_handle
                if live_win is None or cached_el.window_handle != live_win.handle:
                    ext_win = WindowInfo(
                        handle=cached_el.window_handle,
                        title=cached_el.window_title,
                        process_name=cached_el.process_name,
                        pid=0,
                        root_kind=cached_el.root_kind,
                    )
                    ext_blocked, ext_reason = self._safety.is_window_blocked(ext_win)
                    if ext_blocked:
                        res = self._finish(
                            False,
                            "blocked",
                            t0,
                            error=ext_reason,
                            foreground_window_title=win_title,
                        )
                        self._safety.record_log(action, res, window_title=cached_el.window_title or win_title)
                        return res

            fresh_el = self._backend.read_element_by_runtime_id(
                cached_el.runtime_id,
                window_handle=target_win_handle,
            )
            if fresh_el is None:
                res = self._finish(
                    False,
                    "stale_element",
                    t0,
                    error=f'Element [{action.target_id}] "{cached_el.short_name()}" no longer exists',
                    foreground_window_title=win_title,
                )
                self._safety.record_log(action, res, window_title=win_title)
                return res

            # Preserve multi-root metadata from cache if backend didn't populate it
            if fresh_el.window_handle is None and cached_el.window_handle is not None:
                fresh_el.window_handle = cached_el.window_handle
                fresh_el.window_title = cached_el.window_title
                fresh_el.process_name = cached_el.process_name
                fresh_el.root_kind = cached_el.root_kind

            if not fresh_el.enabled:
                res = self._finish(
                    False,
                    "disabled_element",
                    t0,
                    error=f'Element [{action.target_id}] "{fresh_el.short_name()}" is disabled',
                    foreground_window_title=win_title,
                )
                self._safety.record_log(action, res, window_title=win_title)
                return res

        # 3. Confirmation gate for destructive/sensitive actions or windows
        needs_confirm, confirm_reason = self._safety.needs_confirmation(
            action, fresh_el or cached_el, live_win
        )
        if needs_confirm:
            confirm_hwnd = expected_window_handle or (live_win.handle if live_win else None)
            confirm_title = expected_window_title or win_title
            t_confirm = time.perf_counter()
            approved = False
            if confirm_cb is not None:
                approved = bool(
                    confirm_cb(action, fresh_el or cached_el, live_win, confirm_reason or "")
                )
            t0 += time.perf_counter() - t_confirm
            if not approved:
                res = self._finish(
                    False,
                    "unconfirmed",
                    t0,
                    error=f"Confirmation required and not granted: {confirm_reason}",
                    foreground_window_title=win_title,
                )
                self._safety.record_log(action, res, window_title=win_title)
                return res
            # Re-focus and re-verify context window after confirmation
            if confirm_hwnd is not None:
                expected_window_handle = confirm_hwnd
                expected_window_title = confirm_title
                cur_fg = self._backend.get_foreground_window()
                if cur_fg is None or cur_fg.handle != confirm_hwnd:
                    self._backend.focus_window(confirm_hwnd)
                    live_win = self._backend.get_foreground_window()
                    win_title = live_win.title if live_win else ""

        # 4. Rate guard (kill-switch aware)
        if not self._safety.wait_for_rate_limit():
            res = self._finish(
                False,
                "aborted",
                t0,
                error="Aborted by global kill switch",
                foreground_window_title=win_title,
            )
            self._safety.record_log(action, res, window_title=win_title)
            return res

        # 5. Execute the action
        res = self._dispatch_action(
            action,
            fresh_el,
            live_win,
            t0,
            expected_window_handle=expected_window_handle,
            expected_window_title=expected_window_title,
        )
        self._safety.record_log(action, res, window_title=res.foreground_window_title or win_title)

        # 6. Refresh tree cache after state-changing actions
        if res.success and action.type != "wait":
            try:
                self._cache.refresh_full()
            except Exception:
                pass

        return res

    def _verify_for_simulated_input(
        self,
        t0: float,
        expected_window_handle: int | None,
        expected_window_title: str | None,
    ) -> tuple[WindowInfo | None, ActionResult | None]:
        """Verify live foreground window is not Paraglide itself and matches expected target."""
        live_win = self._backend.get_foreground_window()
        fg_title = live_win.title if live_win else ""

        if live_win is not None and self._backend.is_own_window(live_win):
            return live_win, self._finish(
                False,
                "self_protection",
                t0,
                error=f'Refused to send simulated input to Paraglide\'s own window "{fg_title}"',
                foreground_window_title=fg_title,
                verified=False,
            )

        if expected_window_handle is not None:
            if live_win is None or live_win.handle != expected_window_handle:
                return live_win, self._finish(
                    False,
                    "wrong_foreground_window",
                    t0,
                    error=(
                        f'Expected "{expected_window_title or expected_window_handle}" '
                        f'in foreground, got "{fg_title or "(none)"}"'
                    ),
                    foreground_window_title=fg_title,
                    verified=False,
                )

        if live_win is None:
            return None, self._finish(
                False,
                "wrong_foreground_window",
                t0,
                error="No active foreground window for simulated input",
                foreground_window_title="",
                verified=False,
            )

        return live_win, None

    def _dispatch_action(
        self,
        action: Action,
        target_el: UIElement | None,
        live_win: WindowInfo | None,
        t0: float,
        expected_window_handle: int | None = None,
        expected_window_title: str | None = None,
    ) -> ActionResult:
        win_handle = live_win.handle if live_win else None
        win_title = live_win.title if live_win else ""

        if action.type == "wait":
            try:
                requested = float(action.value) if action.value is not None else 0.5
            except ValueError:
                requested = 0.5
            duration = max(0.0, min(requested, self._safety.wait_cap_seconds))
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                if self._safety.kill_switch.is_aborted():
                    return self._finish(
                        False,
                        "aborted",
                        t0,
                        error="Wait aborted by global kill switch",
                        foreground_window_title=win_title,
                    )
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            return self._finish(
                True, "wait", t0, foreground_window_title=win_title, verified=True
            )

        if action.type == "launch_app":
            app = action.value or ""
            ok, method, err = self._backend.launch_app(
                app,
                sensitive_patterns=self._safety._cfg.all_sensitive_patterns(),
                allow_start_search_fallback=self._allow_start_search_fallback,
            )
            post_win = self._backend.get_foreground_window()
            post_title = post_win.title if post_win else ""
            return self._finish(
                ok,
                method,
                t0,
                error=err,
                foreground_window_title=post_title,
                verified=ok,
            )

        if action.type == "type_text":
            text = action.value or ""
            # Prefer UIA ValuePattern on the focused text control when available
            if live_win is not None and not self._backend.is_own_window(live_win):
                if expected_window_handle is None or live_win.handle == expected_window_handle:
                    focused_rid = self._backend.get_focused_runtime_id()
                    if focused_rid:
                        focused_el = self._backend.read_element_by_runtime_id(
                            focused_rid, window_handle=live_win.handle
                        )
                        if (
                            focused_el is not None
                            and focused_el.enabled
                            and (
                                focused_el.role == InteractableRole.TEXT_FIELD
                                or "Value" in focused_el.patterns
                            )
                        ):
                            ok, method, _ = self._backend.perform_uia_action(
                                focused_rid,
                                "set_value",
                                value=text,
                                window_handle=live_win.handle,
                            )
                            if ok:
                                return self._finish(
                                    True,
                                    method,
                                    t0,
                                    foreground_window_title=win_title,
                                    verified=True,
                                )

            checked_win, err_res = self._verify_for_simulated_input(
                t0, expected_window_handle, expected_window_title
            )
            if err_res is not None:
                return err_res
            self._backend.simulate_type_text(text)
            return self._finish(
                True,
                "simulated:keyboard_type",
                t0,
                foreground_window_title=checked_win.title if checked_win else "",
                verified=True,
            )

        if action.type == "hotkey":
            keys = action.value or ""
            if not keys:
                return self._finish(
                    False,
                    "none",
                    t0,
                    error="Empty hotkey specification",
                    foreground_window_title=win_title,
                )
            checked_win, err_res = self._verify_for_simulated_input(
                t0, expected_window_handle, expected_window_title
            )
            if err_res is not None:
                return err_res
            self._backend.simulate_hotkey(keys)
            return self._finish(
                True,
                "simulated:hotkey",
                t0,
                foreground_window_title=checked_win.title if checked_win else "",
                verified=True,
            )

        if action.type == "scroll":
            spec = action.value or "down:3"
            if target_el is not None:
                ok, method, _ = self._backend.perform_uia_action(
                    target_el.runtime_id, "scroll", value=spec, window_handle=win_handle
                )
                if ok:
                    return self._finish(
                        True,
                        method,
                        t0,
                        foreground_window_title=win_title,
                        verified=True,
                    )
            checked_win, err_res = self._verify_for_simulated_input(
                t0, expected_window_handle, expected_window_title
            )
            if err_res is not None:
                return err_res
            parts = spec.split(":", 1)
            direction = parts[0].lower()
            amount = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 3
            self._backend.simulate_scroll(direction, amount=amount)
            return self._finish(
                True,
                "simulated:mouse_wheel",
                t0,
                foreground_window_title=checked_win.title if checked_win else "",
                verified=True,
            )

        # Element-targeted actions: invoke, set_value, focus, right_click
        if target_el is None:
            return self._finish(
                False,
                "none",
                t0,
                error=f"Action '{action.type}' requires target_id",
                foreground_window_title=win_title,
            )

        el_win_handle = (
            target_el.window_handle if target_el.window_handle is not None else win_handle
        )

        if action.type == "right_click":
            ok, method, err = self._backend.right_click_element(
                target_el.runtime_id,
                window_handle=el_win_handle,
            )
            if ok:
                return self._finish(
                    True, method, t0, foreground_window_title=win_title, verified=True
                )
            if self._is_target_elevated(el_win_handle, live_win):
                return self._finish(
                    False,
                    "target_elevated",
                    t0,
                    error=(
                        f'Target window is running as Administrator and blocks UIA input: '
                        f'{err or "access denied"}'
                    ),
                    foreground_window_title=win_title,
                )
            return self._finish(
                False, method or "none", t0, error=err, foreground_window_title=win_title
            )

        if action.type == "invoke" and (
            "Toggle" in target_el.patterns or target_el.toggle_state is not None
        ):
            ok, method, err = self._backend.toggle_and_verify(
                target_el.runtime_id,
                expected_state=None,
                window_handle=el_win_handle,
            )
            if ok:
                return self._finish(
                    True, method, t0, foreground_window_title=win_title, verified=True
                )
            if method == "toggle_unverified":
                return self._finish(
                    False, method, t0, error=err, foreground_window_title=win_title
                )
            if self._is_target_elevated(el_win_handle, live_win):
                return self._finish(
                    False,
                    "target_elevated",
                    t0,
                    error=(
                        f'Target window is running as Administrator and blocks UIA input: '
                        f'{err or "access denied"}'
                    ),
                    foreground_window_title=win_title,
                )

        ok, method, err = self._backend.perform_uia_action(
            target_el.runtime_id,
            action.type,
            value=action.value,
            window_handle=el_win_handle,
        )
        if ok:
            return self._finish(
                True, method, t0, foreground_window_title=win_title, verified=True
            )

        if method in ("stale_element", "disabled_element"):
            return self._finish(
                False, method, t0, error=err, foreground_window_title=win_title
            )

        if self._is_target_elevated(el_win_handle, live_win):
            return self._finish(
                False,
                "target_elevated",
                t0,
                error=(
                    f'Target window is running as Administrator and blocks UIA input: '
                    f'{err or "access denied"}'
                ),
                foreground_window_title=win_title,
            )

        # Pattern fallback: simulated mouse/keyboard (must pass foreground + self-protection)
        checked_win, err_res = self._verify_for_simulated_input(
            t0, expected_window_handle, expected_window_title
        )
        if err_res is not None:
            return err_res

        if not target_el.rect.is_visible_bounds:
            return self._finish(
                False,
                "none",
                t0,
                error=f"No UIA pattern and element has non-visible bounds ({err})",
                foreground_window_title=checked_win.title if checked_win else "",
            )

        cx, cy = (
            target_el.clickable_point
            if target_el.clickable_point is not None
            else target_el.rect.center
        )
        if action.type in ("invoke", "focus"):
            self._backend.simulate_click(cx, cy)
            return self._finish(
                True,
                "simulated:mouse_click",
                t0,
                foreground_window_title=checked_win.title if checked_win else "",
                verified=True,
            )

        if action.type == "set_value":
            self._backend.simulate_click(cx, cy)
            self._backend.simulate_type_text(action.value or "")
            return self._finish(
                True,
                "simulated:keyboard_type",
                t0,
                foreground_window_title=checked_win.title if checked_win else "",
                verified=True,
            )

        return self._finish(
            False, "none", t0, error=err, foreground_window_title=win_title
        )

    def _is_target_elevated(
        self, win_handle: int | None, live_win: WindowInfo | None
    ) -> bool:
        if win_handle is None:
            return False
        pid = 0
        if live_win is not None and live_win.handle == win_handle:
            pid = live_win.pid
        else:
            try:
                for w in self._backend.list_windows():
                    if w.handle == win_handle:
                        pid = w.pid
                        break
            except Exception:
                return False
        if pid <= 0:
            return False
        try:
            return bool(self._backend.is_process_elevated(pid))
        except Exception:
            return False

    @staticmethod
    def _finish(
        success: bool,
        method_used: str,
        t0: float,
        error: str | None = None,
        foreground_window_title: str = "",
        verified: bool = False,
    ) -> ActionResult:
        return ActionResult(
            success=success,
            method_used=method_used,
            error=error,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            foreground_window_title=foreground_window_title,
            verified=verified,
        )
