"""
"Combine selected" bar used by the rename cluster dialog.

Holds the combined name, the color button, Combine and Deselect all. The dialog
owns the selection; it tells the bar which color to offer by default through
:meth:`CombineBar.set_default_color`.
"""
from __future__ import annotations

from typing import Optional

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QColorDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
)

_NO_COLOR = "#808080"


def set_swatch_color(button: QPushButton, hex_color: str):
    """Paint a color button and remember its color."""
    button.setStyleSheet(
        f"QPushButton {{ background: {hex_color}; border: 1px solid #555; "
        f"border-radius: 2px; }}"
        f"QPushButton:hover {{ border: 1px solid #aaa; }}"
    )
    button.setProperty("hex_color", hex_color)


def swatch_color(button: QPushButton) -> str:
    return button.property("hex_color") or _NO_COLOR


class _CombineNameEdit(QLineEdit):
    """Enter combines; a plain QLineEdit would also press the dialog's Save."""

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.returnPressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class CombineBar(QFrame):
    """Name, color and buttons for combining the ticked clusters."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._default_color: Optional[str] = None  # None: nothing is ticked
        self._picked_color: Optional[str] = None

        self.setObjectName("combineBar")
        self.setFrameShape(QFrame.StyledPanel)
        # Scoped by object name so the frame style does not reach child widgets.
        self.setStyleSheet(
            "QFrame#combineBar { background: #2a2a3a; border: 1px solid #444; "
            "border-radius: 3px; }"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)

        label = QLabel("Combine selected →")
        label.setStyleSheet("color: #aaa; font-size: 11px;")
        layout.addWidget(label)

        self.name_edit = _CombineNameEdit()
        self.name_edit.setPlaceholderText("New combined name…")
        self.name_edit.setStyleSheet(
            "background: #1a1a2e; color: #ddd; border: 1px solid #555; "
            "border-radius: 2px; padding: 2px 4px;"
        )
        layout.addWidget(self.name_edit, stretch=1)

        self.color_button = QPushButton()
        self.color_button.setFixedSize(36, 22)
        self.color_button.setAutoDefault(False)
        self.color_button.setToolTip("Color of the combined cluster")
        self.color_button.clicked.connect(self._pick_color)
        layout.addWidget(self.color_button)

        self.combine_button = self._make_button("Combine", "#2d5a8e", "#3a72b3")
        self.name_edit.returnPressed.connect(self.combine_button.click)
        layout.addWidget(self.combine_button)

        self.deselect_button = self._make_button("Deselect all", "#555", "#666")
        self.deselect_button.setAutoDefault(False)
        layout.addWidget(self.deselect_button)

        self._refresh()

    @staticmethod
    def _make_button(text: str, color: str, hover: str) -> QPushButton:
        button = QPushButton(text)
        button.setFixedHeight(26)
        button.setStyleSheet(
            f"QPushButton {{ background: {color}; color: #ddd; "
            f"border-radius: 3px; padding: 2px 10px; font-size: 11px; }}"
            f"QPushButton:hover {{ background: {hover}; }}"
            f"QPushButton:disabled {{ background: #3a3a3a; color: #777; }}"
        )
        return button

    def color(self) -> Optional[str]:
        """The picked color, else the default; None while nothing is ticked."""
        if self._default_color is None:
            return None
        return self._picked_color or self._default_color

    def set_default_color(self, hex_color: Optional[str]):
        """Offer *hex_color*; pass None when nothing is ticked."""
        self._default_color = hex_color
        if hex_color is None:
            self._picked_color = None
        self._refresh()

    def _pick_color(self):
        chosen = QColorDialog.getColor(
            QColor(self.color() or _NO_COLOR), self, "Color for the combined cluster"
        )
        if chosen.isValid():
            self._picked_color = chosen.name()
            self._refresh()

    def _refresh(self):
        has_selection = self._default_color is not None
        set_swatch_color(self.color_button, self.color() or _NO_COLOR)
        self.color_button.setEnabled(has_selection)
        self.deselect_button.setEnabled(has_selection)
