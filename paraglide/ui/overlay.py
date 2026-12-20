"""Non-activating PySide6 overlay, confirmation card, typed fallback, and system tray."""

from __future__ import annotations

import ctypes
import sys
from enum import StrEnum

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QMouseEvent, QPainter, QPaintEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020


def apply_non_activating_exstyle(hwnd: int) -> int:
    """Apply WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW to a Win32 HWND so it never steals focus."""
    if sys.platform != "win32" or not hwnd:
        return 0
    user32 = ctypes.windll.user32
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
    else:
        get_long = user32.GetWindowLongW
        set_long = user32.SetWindowLongW
    get_long.restype = ctypes.c_ssize_t
    cur_style = int(get_long(ctypes.c_void_p(hwnd), GWL_EXSTYLE))
    new_style = cur_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
    set_long(ctypes.c_void_p(hwnd), GWL_EXSTYLE, ctypes.c_ssize_t(new_style))
    user32.SetWindowPos(
        ctypes.c_void_p(hwnd),
        ctypes.c_void_p(HWND_TOPMOST),
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )
    return new_style


class OverlayState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    ACTING = "acting"
    NEEDS_CONFIRMATION = "needs_confirmation"
    ERROR = "error"


class _LevelMeter(QWidget):
    """Animated audio level meter bar for listening state."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = 0.0
        self._bar_color = QColor("#38bdf8")
        self.setFixedSize(48, 12)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, level))
        self.update()

    def set_color(self, color: QColor) -> None:
        self._bar_color = color
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 35))
        painter.drawRoundedRect(0, 3, self.width(), 6, 3, 3)

        fill_w = max(4, int(self.width() * self._level))
        painter.setBrush(self._bar_color)
        painter.drawRoundedRect(0, 3, fill_w, 6, 3, 3)


class ParaglideOverlay(QWidget):
    """Frameless, always-on-top, non-activating pill overlay near top-center."""

    stop_clicked = Signal()
    confirmation_answered = Signal(bool)
    suggestion_selected = Signal(int)

    def __init__(
        self,
        theme: str = "dark",
        confirm_timeout_seconds: float = 15.0,
        position: str = "top_center",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme if theme in ("dark", "light") else "dark"
        self._position = (
            position
            if position in ("top_center", "top_left", "top_right", "bottom_center")
            else "top_center"
        )
        self._state = OverlayState.IDLE
        self._confirm_timeout_ms = int(max(2.0, confirm_timeout_seconds) * 1000)
        self._exstyle_applied = False
        self._user_resized = False
        self._custom_width: int | None = None
        self._custom_height: int | None = None
        self._resize_margin = 10
        self._resize_edges = ""
        self._resize_start_pos: QPoint | None = None
        self._resize_start_geo: QRect | None = None

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(220, 44)

        self._confirm_timer = QTimer(self)
        self._confirm_timer.setSingleShot(True)
        self._confirm_timer.timeout.connect(self._on_confirm_timeout)

        self._build_ui()
        self.set_theme(self._theme)
        self.set_idle()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        self._card = QWidget(self)
        self._card.setObjectName("paraglideCard")
        self._card.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._card.setMouseTracking(True)
        outer.addWidget(self._card)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(14, 8, 14, 8)
        card_layout.setSpacing(6)

        # Top row: dot + level meter + status/transcript + Stop button
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self._dot = QLabel("●", self._card)
        self._dot.setFixedWidth(14)
        self._dot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        top_row.addWidget(self._dot)

        self._meter = _LevelMeter(self._card)
        self._meter.hide()
        top_row.addWidget(self._meter)

        self._status_label = QLabel("Ready", self._card)
        self._status_label.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        self._status_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._status_label.setMinimumWidth(140)
        self._status_label.setWordWrap(True)
        top_row.addWidget(self._status_label, 1)

        self._stop_btn = QPushButton("Stop", self._card)
        self._stop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stop_btn.clicked.connect(self.stop_clicked.emit)
        self._stop_btn.hide()
        top_row.addWidget(self._stop_btn)

        card_layout.addLayout(top_row)

        # Heard transcript line
        self._heard_label = QLabel("", self._card)
        self._heard_label.setFont(QFont("Segoe UI", 8))
        self._heard_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._heard_label.setWordWrap(True)
        self._heard_label.hide()
        card_layout.addWidget(self._heard_label)

        # Last result line (tier + verified=True/False + foreground app)
        self._result_label = QLabel("", self._card)
        self._result_label.setFont(QFont("Segoe UI", 8))
        self._result_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._result_label.setWordWrap(True)
        self._result_label.hide()
        card_layout.addWidget(self._result_label)

        # Suggestion chips ("Did you mean: A / B / C?")
        self._chips_box = QWidget(self._card)
        self._chips_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._chips_layout = QHBoxLayout(self._chips_box)
        self._chips_layout.setContentsMargins(0, 2, 0, 0)
        self._chips_layout.setSpacing(6)
        self._chips_box.hide()
        card_layout.addWidget(self._chips_box)

        # Confirmation card section
        self._confirm_box = QWidget(self._card)
        self._confirm_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        confirm_layout = QVBoxLayout(self._confirm_box)
        confirm_layout.setContentsMargins(0, 4, 0, 0)
        confirm_layout.setSpacing(6)

        self._confirm_reason_label = QLabel("", self._confirm_box)
        self._confirm_reason_label.setWordWrap(True)
        self._confirm_reason_label.setFont(QFont("Segoe UI", 9))
        self._confirm_reason_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        confirm_layout.addWidget(self._confirm_reason_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._yes_btn = QPushButton("Yes", self._confirm_box)
        self._yes_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._yes_btn.clicked.connect(lambda: self._answer_confirmation(True))

        self._no_btn = QPushButton("No", self._confirm_box)
        self._no_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._no_btn.clicked.connect(lambda: self._answer_confirmation(False))

        hint = QLabel('Click or say "yes" / "no"', self._confirm_box)
        hint.setFont(QFont("Segoe UI", 8))
        hint.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        btn_row.addWidget(self._yes_btn)
        btn_row.addWidget(self._no_btn)
        btn_row.addWidget(hint, 1)
        confirm_layout.addLayout(btn_row)

        self._confirm_box.hide()
        card_layout.addWidget(self._confirm_box)

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        if not self._exstyle_applied:
            apply_non_activating_exstyle(int(self.winId()))
            self._exstyle_applied = True
        self._reposition_top_center()

    def set_position(self, position: str) -> None:
        if position in ("top_center", "top_left", "top_right", "bottom_center"):
            self._position = position
            self._reposition_top_center()

    def _reposition_top_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        if self._user_resized and self._custom_width is not None and self._custom_height is not None:
            hint = self.sizeHint()
            w = max(self.minimumWidth(), min(self._custom_width, geo.width() - 20))
            h = max(self.minimumHeight(), hint.height(), min(self._custom_height, geo.height() - 20))
            self.resize(w, h)
        else:
            self.adjustSize()
            if self.width() > 560:
                self.resize(560, self.height())
        if self._position == "top_left":
            x, y = geo.x() + 14, geo.y() + 14
        elif self._position == "top_right":
            x, y = geo.x() + geo.width() - self.width() - 14, geo.y() + 14
        elif self._position == "bottom_center":
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + geo.height() - self.height() - 14
        else:
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + 14
        self.move(x, y)

    def _hit_test_resize_edges(self, pos: QPoint) -> str:
        """Return edge string combining 'l', 'r', 't', 'b' when cursor is on a resize margin."""
        m = self._resize_margin
        edges = ""
        if pos.x() <= m:
            edges += "l"
        elif pos.x() >= self.width() - m:
            edges += "r"
        if pos.y() <= m:
            edges += "t"
        elif pos.y() >= self.height() - m:
            edges += "b"
        return edges

    def _cursor_for_edges(self, edges: str) -> Qt.CursorShape:
        if edges in ("lt", "rb"):
            return Qt.CursorShape.SizeFDiagCursor
        if edges in ("rt", "lb"):
            return Qt.CursorShape.SizeBDiagCursor
        if edges in ("l", "r"):
            return Qt.CursorShape.SizeHorCursor
        if edges in ("t", "b"):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            edges = self._hit_test_resize_edges(pos)
            if edges:
                self._resize_edges = edges
                self._resize_start_pos = event.globalPosition().toPoint()
                self._resize_start_geo = self.geometry()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._resize_edges
            and self._resize_start_pos is not None
            and self._resize_start_geo is not None
        ):
            delta = event.globalPosition().toPoint() - self._resize_start_pos
            geo = QRect(self._resize_start_geo)
            min_w = self.minimumWidth()
            min_h = self.minimumHeight()
            screen = QApplication.primaryScreen()
            avail = screen.availableGeometry() if screen is not None else QRect(0, 0, 3840, 2160)
            max_w = max(min_w, avail.width() - 20)
            max_h = max(min_h, avail.height() - 20)

            if "r" in self._resize_edges:
                new_w = max(min_w, min(max_w, geo.width() + delta.x()))
                geo.setWidth(new_w)
            elif "l" in self._resize_edges:
                new_w = max(min_w, min(max_w, geo.width() - delta.x()))
                geo.setLeft(geo.right() - new_w + 1)

            if "b" in self._resize_edges:
                new_h = max(min_h, min(max_h, geo.height() + delta.y()))
                geo.setHeight(new_h)
            elif "t" in self._resize_edges:
                new_h = max(min_h, min(max_h, geo.height() - delta.y()))
                geo.setTop(geo.bottom() - new_h + 1)

            self.setGeometry(geo)
            self._user_resized = True
            self._custom_width = geo.width()
            self._custom_height = geo.height()
            event.accept()
            return

        edges = self._hit_test_resize_edges(event.position().toPoint())
        self.setCursor(self._cursor_for_edges(edges))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._resize_edges and event.button() == Qt.MouseButton.LeftButton:
            self._resize_edges = ""
            self._resize_start_pos = None
            self._resize_start_geo = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def set_theme(self, theme: str) -> None:
        self._theme = theme if theme in ("dark", "light") else "dark"
        if self._theme == "dark":
            bg = "rgba(22, 24, 30, 224)"
            border = "rgba(255, 255, 255, 38)"
            fg = "#f1f5f9"
            sub = "#94a3b8"
            stop_bg = "#ef4444"
            yes_bg = "#10b981"
            no_bg = "#475569"
        else:
            bg = "rgba(248, 250, 252, 232)"
            border = "rgba(15, 23, 42, 36)"
            fg = "#0f172a"
            sub = "#475569"
            stop_bg = "#dc2626"
            yes_bg = "#059669"
            no_bg = "#cbd5e1"

        self._card.setStyleSheet(
            f"#paraglideCard {{ background-color: {bg}; border: 1px solid {border}; border-radius: 18px; }}"
        )
        self._status_label.setStyleSheet(f"color: {fg};")
        self._heard_label.setStyleSheet(f"color: {sub};")
        self._result_label.setStyleSheet(f"color: {sub};")
        self._confirm_reason_label.setStyleSheet(f"color: {fg};")
        self._stop_btn.setStyleSheet(
            f"QPushButton {{ background: {stop_bg}; color: white; border: none; "
            f"border-radius: 10px; padding: 3px 10px; font-weight: 600; }}"
        )
        self._yes_btn.setStyleSheet(
            f"QPushButton {{ background: {yes_bg}; color: white; border: none; "
            f"border-radius: 8px; padding: 4px 14px; font-weight: 600; }}"
        )
        no_fg = "white" if self._theme == "dark" else "#0f172a"
        self._no_btn.setStyleSheet(
            f"QPushButton {{ background: {no_bg}; color: {no_fg}; border: none; "
            f"border-radius: 8px; padding: 4px 14px; font-weight: 600; }}"
        )

    def _apply_state_ui(self, state: OverlayState, text: str, dot_color: str) -> None:
        self._state = state
        self._dot.setStyleSheet(f"color: {dot_color}; font-size: 12px;")
        self._status_label.setText(text)
        self._meter.setVisible(state == OverlayState.LISTENING)
        self._stop_btn.setVisible(state == OverlayState.ACTING)
        if state != OverlayState.NEEDS_CONFIRMATION:
            self._confirm_box.hide()
            self._confirm_timer.stop()
        if state in (OverlayState.LISTENING, OverlayState.THINKING):
            self._chips_box.hide()
        self._reposition_top_center()

    def set_idle(self) -> None:
        self._apply_state_ui(OverlayState.IDLE, "Ready", "#22c55e")

    def set_listening(self, transcript: str = "Listening...") -> None:
        self._apply_state_ui(OverlayState.LISTENING, transcript or "Listening...", "#38bdf8")

    def set_audio_level(self, level: float) -> None:
        self._meter.set_level(level)

    def set_thinking(self, text: str = "Thinking...") -> None:
        self._apply_state_ui(OverlayState.THINKING, text, "#eab308")

    def set_acting(self, action_text: str) -> None:
        self._apply_state_ui(OverlayState.ACTING, action_text, "#a855f7")

    def set_error(self, message: str) -> None:
        self._apply_state_ui(OverlayState.ERROR, message, "#ef4444")

    def set_heard(self, raw_text: str) -> None:
        if raw_text.strip():
            self._heard_label.setText(f"heard: {raw_text.strip()}")
            self._heard_label.show()
        else:
            self._heard_label.hide()
        self._reposition_top_center()

    def set_system_result(self, text: str) -> None:
        self._apply_state_ui(OverlayState.IDLE, text, "#22c55e")

    def set_last_result(
        self, verified: bool, fg_title: str, detail: str = "", tier: str = "UI"
    ) -> None:
        fg = fg_title or "(none)"
        suffix = f" | {detail}" if detail else ""
        self._result_label.setText(f"tier={tier} | verified={verified} | fg={fg}{suffix}")
        self._result_label.show()
        self._reposition_top_center()

    def show_suggestions(self, prompt_text: str, candidates: list[str]) -> None:
        while self._chips_layout.count():
            item = self._chips_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        chip_bg = "#334155" if self._theme == "dark" else "#e2e8f0"
        chip_fg = "#f8fafc" if self._theme == "dark" else "#0f172a"
        for idx, cand in enumerate(candidates):
            btn = QPushButton(f"{idx + 1}. {cand}", self._chips_box)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: {chip_bg}; color: {chip_fg}; border: none; "
                f"border-radius: 8px; padding: 3px 10px; font-size: 8.5pt; }}"
            )
            btn.clicked.connect(lambda _=False, i=idx: self._on_chip_clicked(i))
            self._chips_layout.addWidget(btn)
        self._chips_box.show()
        self._apply_state_ui(OverlayState.NEEDS_CONFIRMATION, prompt_text, "#f59e0b")

    def _on_chip_clicked(self, idx: int) -> None:
        self._chips_box.hide()
        self.suggestion_selected.emit(idx)

    def set_unknown(self, heard: str, suggestions: list[str]) -> None:
        sug_str = " / ".join(suggestions[:3]) if suggestions else ""
        msg = f"Didn't understand: {heard}"
        if sug_str:
            self._result_label.setText(f"tier=AI | Try: {sug_str}")
            self._result_label.show()
        self.set_error(msg)

    def set_slow_path_status(
        self, provider: str, step: int, max_steps: int, action_text: str, rate_hint: str = ""
    ) -> None:
        self._apply_state_ui(
            OverlayState.ACTING,
            f"[{provider} {step}/{max_steps}] {action_text}",
            "#a855f7",
        )
        hint_part = f" | {rate_hint}" if rate_hint else ""
        self._result_label.setText(f"tier=AI ({provider}) | step {step}/{max_steps}{hint_part}")
        self._result_label.show()
        self._reposition_top_center()

    def set_notice(self, message: str) -> None:
        self._heard_label.setText(message)
        self._heard_label.show()
        self._reposition_top_center()

    def show_confirmation(self, reason: str, action_desc: str) -> None:
        self._confirm_reason_label.setText(f"{reason}\nAction: {action_desc}")
        self._confirm_box.show()
        self._apply_state_ui(
            OverlayState.NEEDS_CONFIRMATION, "Confirmation required", "#f59e0b"
        )
        self._confirm_timer.start(self._confirm_timeout_ms)

    def _answer_confirmation(self, approved: bool) -> None:
        self._confirm_timer.stop()
        self._confirm_box.hide()
        if approved:
            self._apply_state_ui(OverlayState.ACTING, "Confirmed...", "#a855f7")
        else:
            self._apply_state_ui(OverlayState.IDLE, "Cancelled", "#94a3b8")
        self.confirmation_answered.emit(approved)

    def _on_confirm_timeout(self) -> None:
        if self._state == OverlayState.NEEDS_CONFIRMATION:
            self._answer_confirmation(False)


class TypedFallbackDialog(QWidget):
    """Optional Ctrl+Shift+Space typed input box that restores focus on submit or Esc."""

    submitted = Signal(str, int)
    cancelled = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._prev_hwnd = 0
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Type a command (Enter to run, Esc to cancel)...")
        self._input.setMinimumWidth(420)
        self._input.setStyleSheet(
            "QLineEdit { background: rgba(22, 24, 30, 240); color: #f1f5f9; "
            "border: 1px solid rgba(255,255,255,50); border-radius: 12px; "
            "padding: 8px 14px; font-size: 11pt; }"
        )
        self._input.returnPressed.connect(self._on_submit)
        layout.addWidget(self._input)

    def open_for_window(self, prev_hwnd: int) -> None:
        self._prev_hwnd = prev_hwnd
        self._input.clear()
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.adjustSize()
            self.move(geo.x() + (geo.width() - self.width()) // 2, geo.y() + 80)
        self.show()
        self.raise_()
        self.activateWindow()
        self._input.setFocus()

    def keyPressEvent(self, event: QEvent) -> None:  # type: ignore[override]
        from PySide6.QtGui import QKeyEvent

        if isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.cancelled.emit(self._prev_hwnd)
            return
        super().keyPressEvent(event)

    def _on_submit(self) -> None:
        text = self._input.text().strip()
        self.hide()
        if text:
            self.submitted.emit(text, self._prev_hwnd)
        else:
            self.cancelled.emit(self._prev_hwnd)


class ParaglideTray(QObject):
    """System tray icon with Settings, Setup Wizard, and Quit."""

    settings_requested = Signal()
    onboarding_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._tray = QSystemTrayIcon(self._make_icon(), self)
        self._tray.setToolTip("Paraglide — Voice Computer-Use Agent")

        menu = QMenu()
        settings_act = QAction("Settings...", menu)
        settings_act.triggered.connect(self.settings_requested.emit)
        wizard_act = QAction("Run Setup Wizard...", menu)
        wizard_act.triggered.connect(self.onboarding_requested.emit)
        quit_act = QAction("Quit", menu)
        quit_act.triggered.connect(self.quit_requested.emit)

        menu.addAction(settings_act)
        menu.addAction(wizard_act)
        menu.addSeparator()
        menu.addAction(quit_act)
        self._tray.setContextMenu(menu)

    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    @staticmethod
    def _make_icon() -> QIcon:
        pm = QPixmap(32, 32)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#38bdf8"))
        painter.drawEllipse(4, 4, 24, 24)
        painter.setBrush(QColor("#0f172a"))
        painter.drawEllipse(11, 11, 10, 10)
        painter.end()
        return QIcon(pm)
