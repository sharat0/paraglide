"""Per-app accessibility coverage scoring and honest no-pixel fallback reporting."""

from __future__ import annotations

from dataclasses import dataclass

from paraglide.platform.base import AccessibilityBackend, UIElement, WindowInfo

# Expected minimum interactable element baselines by process/window class hint
_EXPECTED_BASELINES: dict[str, int] = {
    "chrome.exe": 20,
    "msedge.exe": 20,
    "firefox.exe": 20,
    "code.exe": 25,
    "explorer.exe": 20,
    "systemsettings.exe": 15,
    "notepad.exe": 10,
    "windowsterminal.exe": 10,
}


@dataclass(slots=True)
class CoverageReport:
    """Accessibility coverage snapshot for a window."""

    window_title: str
    process_name: str
    class_name: str
    elements_found: int
    expected_baseline: int
    coverage_percent: float
    is_sparse: bool
    elevated_blocked: bool = False
    toolkit_hint: str | None = None
    message: str = ""


def compute_coverage_report(
    window: WindowInfo | None,
    elements: list[UIElement],
    backend: AccessibilityBackend | None = None,
    sparse_threshold: int = 5,
) -> CoverageReport:
    """Compute interactable element coverage vs. expected baseline and detect fixes."""
    if window is None:
        return CoverageReport(
            window_title="(none)",
            process_name="",
            class_name="",
            elements_found=0,
            expected_baseline=10,
            coverage_percent=0.0,
            is_sparse=True,
            message="No active window.",
        )

    proc_low = window.process_name.strip().lower()
    expected = _EXPECTED_BASELINES.get(proc_low, 12)
    found = len(elements)
    pct = min(100.0, (found / float(expected)) * 100.0) if expected > 0 else 0.0
    is_sparse = found < sparse_threshold

    elevated = False
    toolkit_hint: str | None = None
    if backend is not None:
        try:
            elevated = backend.is_process_elevated(window.pid)
        except Exception:
            elevated = False
        if is_sparse:
            try:
                toolkit_hint = backend.detect_toolkit_hint(window, found)
            except Exception:
                toolkit_hint = None

    if elevated:
        msg = "This app is running as administrator; restart Paraglide as administrator to control it."
    elif toolkit_hint:
        msg = toolkit_hint
    elif is_sparse:
        app_label = window.process_name or window.title or "This app"
        msg = (
            f"{app_label} exposes no controls to Windows accessibility, "
            "so I can't operate it reliably."
        )
    else:
        msg = f"Coverage {pct:.0f}% ({found}/{expected} expected controls)"

    return CoverageReport(
        window_title=window.title,
        process_name=window.process_name,
        class_name=window.class_name,
        elements_found=found,
        expected_baseline=expected,
        coverage_percent=pct,
        is_sparse=is_sparse,
        elevated_blocked=elevated,
        toolkit_hint=toolkit_hint,
        message=msg,
    )
