"""One row of the Processing Queue list."""

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QStackedWidget,
)

from behav3d.napari._queue_steps import QueueStep, StepStatus

_STATUS_ICONS = {
    StepStatus.PENDING: "⏸️",
    StepStatus.RUNNING: "⏳",
    StepStatus.DONE: "✅",
    StepStatus.FAILED: "❌",
    StepStatus.SKIPPED: "⏭",
    StepStatus.STOPPED: "⏹",
}

_SMALL_BUTTON_STYLE = (
    "QPushButton { background: transparent; border: none; font-size: 10px; color: #888; }"
    "QPushButton:hover { background: #0f3460; color: white; border-radius: 2px; }"
    "QPushButton:disabled { color: #444; }"
)


def _small_button(text: str, tooltip: str, on_click) -> QPushButton:
    button = QPushButton(text)
    button.setFixedSize(16, 16)
    button.setStyleSheet(_SMALL_BUTTON_STYLE)
    button.setToolTip(tooltip)
    button.clicked.connect(lambda _checked=False: on_click())
    return button


class QueueStepRow(QFrame):
    """Status icon, name, time or progress, and move / remove buttons."""

    remove_requested = Signal()
    move_requested = Signal(int)

    def __init__(self, step: QueueStep, parent=None):
        super().__init__(parent)
        self.step = step
        self.setFixedHeight(24)
        self.setStyleSheet(
            "QFrame { background: #2b2b2b; border: 1px solid #444; "
            "border-radius: 2px; padding: 0; margin: 0; }"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(4)

        self.status_label = QLabel()
        self.status_label.setFixedWidth(28)
        row.addWidget(self.status_label)

        self.name_label = QLabel()
        self.name_label.setMinimumWidth(40)
        row.addWidget(self.name_label, stretch=1)

        # The elapsed time and the mini progress bar share one fixed footprint
        # so the row height stays the same in every state.
        self.right_stack = QStackedWidget()
        self.right_stack.setFixedSize(60, 14)
        self.time_label = QLabel("")
        self.time_label.setAlignment(Qt.AlignCenter)
        self.right_stack.addWidget(self.time_label)
        self.mini_bar = QProgressBar()
        self.mini_bar.setRange(0, 0)
        self.mini_bar.setTextVisible(False)
        self.mini_bar.setFixedHeight(8)
        self.mini_bar.setStyleSheet(
            "QProgressBar { border: 1px solid #444; border-radius: 2px; "
            "background: #1a1a1a; }"
            "QProgressBar::chunk { background: #28a745; border-radius: 2px; }"
        )
        self.right_stack.addWidget(self.mini_bar)
        row.addWidget(self.right_stack)

        self.btn_up = _small_button("▲", "Move up", lambda: self.move_requested.emit(-1))
        self.btn_down = _small_button("▼", "Move down", lambda: self.move_requested.emit(1))
        self.btn_remove = _small_button("x", "Remove from queue", self.remove_requested.emit)
        for button in (self.btn_up, self.btn_down, self.btn_remove):
            row.addWidget(button)

        self.refresh()

    def refresh(self):
        """Update visual state from the step data."""
        step = self.step
        self.status_label.setText(_STATUS_ICONS[step.status])

        name = step.display_label
        if step.note:
            name = f"⚠ {name} ({step.note})"
        self.name_label.setText(name)
        colour = "#ffc107" if step.note else "#ddd"
        self.name_label.setStyleSheet(f"color: {colour}; font-size: 10px;")
        self.setToolTip("\n".join(t for t in (step.display_label, step.note, step.message) if t))

        text, colour = "", "#888"
        if step.status == StepStatus.DONE:
            secs = step.elapsed
            text = f"{secs / 60:.1f}m" if secs >= 60 else f"{secs:.0f}s"
        elif step.status == StepStatus.FAILED:
            text, colour = "failed", "#dc3545"
        elif step.status == StepStatus.SKIPPED:
            text, colour = "skipped", "#ffc107"
        elif step.status == StepStatus.STOPPED:
            text, colour = "stopped", "#9aa1aa"  # the page's grey "Stopped at …" label
        self.time_label.setText(text)
        self.time_label.setStyleSheet(f"color: {colour}; font-size: 9px;")
        running = step.status == StepStatus.RUNNING
        self.right_stack.setCurrentWidget(self.mini_bar if running else self.time_label)

        waiting = step.status == StepStatus.PENDING
        self.btn_up.setEnabled(waiting)
        self.btn_down.setEnabled(waiting)
        self.btn_remove.setEnabled(not running)

    def update_progress(self, current: int, total: int) -> None:
        """Drive the inline progress bar; ``total <= 0`` keeps it busy."""
        if total > 0:
            if self.mini_bar.maximum() != total:
                self.mini_bar.setRange(0, total)
            self.mini_bar.setValue(max(0, min(current, total)))
        else:
            self.mini_bar.setRange(0, 0)
