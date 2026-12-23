"""Run controls of a segmentation page's Apply panel (live preview, Run ↔ Stop).

One :class:`RunControls` per page (APOC, ConvPaint, Pixel Classifier,
Cellpose-SAM). It owns two check boxes that the page puts into its Apply panel:

* ``live_preview_box`` ("Show live preview"): remembered per user and page
  under ``segmentation_panels/<page_key>_live_preview``, locked during a run.
* ``follow_box`` ("Follow latest"): shown only while a run goes. Its text
  names a newer running sample when the view is not following it.

During a run the button that started it reads "⏹  Stop after this timepoint"
on the red of "Clear Layer" (#dc3545); while stopping it is disabled with the
queue's disabled style (#555 / #999). The page's other Run buttons are
disabled with that style and :data:`BUSY_TIP`; everything comes back as it was
when the run ends.

The page's own ``clicked`` slot on its Run button stays connected: during a
run it must return early when :meth:`RunControls.is_busy` is true, because
this object handles that click (it switches to "stopping" and emits
:attr:`RunControls.stop_requested`).

The widgets only change looks and emit a signal; the run itself, its stop
request and the preview are driven by the run session (``_seg_live_run``).
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, Optional, Tuple

from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import QAbstractButton, QCheckBox, QWidget

__all__ = [
    "BUSY_TIP",
    "FOLLOW_TIP",
    "LOCKED_TIP",
    "PAGE_KEYS",
    "PREVIEW_TIP",
    "RunControls",
    "STOPPING_TEXT",
    "STOP_MODE_PROPERTY",
    "STOP_RED",
    "STOP_TEXT",
    "STOP_TIP",
    "is_stop_button",
    "settings_key",
    "short_middle",
]

PAGE_KEYS = ("apoc", "convpaint", "pixel_classifier", "cellpose_sam")

STOP_TEXT = "\u23f9  Stop after this timepoint"
STOPPING_TEXT = "\u23f9  Stopping after this timepoint\u2026"
STOP_TIP = "Ends the run after the timepoint in progress. Finished timepoints are kept."
BUSY_TIP = "A run is in progress. Use +\U0001f6d2 to queue another run."
STOP_RED = "#dc3545"  # the Segmentation tab's existing red ("Clear Layer")
STOP_RED_HOVER = "#c82333"
# The Processing Queue's disabled rule for its Run button.
DISABLED_QSS = "QPushButton:disabled { background: #555; color: #999; }"
#: Qt dynamic property set on the button that reads Stop (or "Stopping…") during a
#: run, cleared when the run ends. App-level event filters on Run buttons (the
#: queue offer in ``_queue_job``) check it with :func:`is_stop_button` and let a
#: press on that button through, so the click stops the run.
STOP_MODE_PROPERTY = "behav3dStopMode"

PREVIEW_TIP = (
    "Show the sample being segmented in the viewer as the run goes: each finished timepoint "
    "appears with its raw channels and labels. Clears the viewer when the run starts. "
    "Locked while a run is going."
)
LOCKED_TIP = "Applies to the next run"
FOLLOW_TIP = (
    "Keep the view on the newest segmented timepoint. Dragging the time slider unticks it; "
    "tick it to jump back to the newest."
)
FOLLOW_TEXT = "Follow latest"
HINT_MAX_CHARS = 24  # a longer sample name is shortened in the middle (D19)

_IDLE, _RUNNING, _STOPPING = "idle", "running", "stopping"


def is_stop_button(button) -> bool:
    """True while ``button`` is a page's Stop button (running or stopping)."""
    try:
        return bool(button.property(STOP_MODE_PROPERTY))
    except RuntimeError:  # the button was deleted with its page
        return False


def settings_key(page_key: str) -> str:
    """The UI-settings key of a page's "Show live preview" box."""
    return f"segmentation_panels/{page_key}_live_preview"


def _ui_settings():
    """Per-user UI settings (no experiment data).

    Same store as the Apply panels' open/folded state; ``BEHAV3D_UI_SETTINGS_FILE``
    points it at an ini file so tests never touch the user's own settings.
    """
    from qtpy.QtCore import QSettings

    path = os.environ.get("BEHAV3D_UI_SETTINGS_FILE")
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings("BEHAV3D", "Explorer")


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return default


def short_middle(text: str, limit: int = HINT_MAX_CHARS) -> str:
    """``text`` shortened in the middle with "…" to at most ``limit`` characters."""
    text = str(text)
    if len(text) <= limit:
        return text
    keep = max(limit - 1, 2)
    head = (keep + 1) // 2
    tail = keep - head
    return text[:head] + "\u2026" + (text[-tail:] if tail else "")


# -- stylesheets --------------------------------------------------------------
_RULE = re.compile(r"([^{}]*)\{([^{}]*)\}")
_BACKGROUND = re.compile(r"background(?:-color)?\s*:\s*[^;}]+;?", re.IGNORECASE)


def _as_rules(sheet: str) -> str:
    """A button stylesheet in rule form (bare declarations wrapped in ``QPushButton{…}``)."""
    sheet = (sheet or "").strip()
    if sheet and "{" not in sheet:
        return "QPushButton { " + sheet + " }"
    return sheet


def _with_disabled_rule(sheet: str) -> str:
    """``sheet`` plus the queue's disabled rule (#555 background, #999 text).

    A sheet without any border gets ``border: none`` in that rule too: Qt then
    paints the flat #555 instead of a native bevel tinted by it.
    """
    sheet = _as_rules(sheet)
    rule = DISABLED_QSS if "border" in sheet else DISABLED_QSS.replace(" }", " border: none; }")
    return (sheet + " " + rule).strip()


def _stop_sheet(sheet: str) -> str:
    """The page's own Run stylesheet with only the background swapped for the Stop red.

    Text colour, weight, radius and padding stay the page's own (white bold on
    every Run button today); a hover rule gets a darker red so hovering does
    not bring the Run colour back.
    """
    sheet = _as_rules(sheet)
    out, has_base = [], False
    for selector, body in _RULE.findall(sheet):
        sel = selector.strip()
        if ":disabled" in sel:
            out.append(f"{sel} {{{body}}}")
            continue
        hover = ":hover" in sel or ":pressed" in sel
        colour = STOP_RED_HOVER if hover else STOP_RED
        body, n = _BACKGROUND.subn(f"background-color: {colour};", body, count=1)
        if n == 0 and not hover:
            body = body.strip().rstrip(";")
            body = (body + "; " if body else " ") + f"background-color: {colour};"
        if not hover:
            has_base = True
            if not re.search(r"(?<![-\w])color\s*:", body):
                body += " color: white;"
            if "font-weight" not in body:
                body += " font-weight: bold;"
            if "border" not in body:  # flat red, not a native bevel tinted red
                body += " border: none;"
        out.append(f"{sel} {{{body}}}")
    if not has_base:
        out.insert(0, f"QPushButton {{ background-color: {STOP_RED}; color: white; "
                      "font-weight: bold; border: none; }")
    return " ".join(out)


class _Saved:
    """A button's look before the run, put back by :meth:`RunControls.set_idle`."""

    __slots__ = ("text", "sheet", "tip", "enabled", "applied")

    def __init__(self, button: QAbstractButton) -> None:
        self.text = button.text()
        self.sheet = button.styleSheet()
        self.tip = button.toolTip()
        self.enabled = button.isEnabled()
        self.applied: Optional[str] = None  # the sheet this object set last


class RunControls(QObject):
    """"Show live preview", Run ↔ Stop and "Follow latest" for one segmentation page.

    ``page_key`` is one of :data:`PAGE_KEYS`. ``run_button`` is the page's batch
    Run button; ``other_run_buttons`` are its other Run buttons (APOC's
    "Run <CellType> Segmentation", Cellpose-SAM's "👁 Preview segmentation").
    Any of them can be the one that turns into Stop (:meth:`set_running`).
    The +🛒 queue buttons are not Run buttons and stay enabled.
    """

    stop_requested = Signal()

    def __init__(self, page_key: str, run_button: QAbstractButton, *,
                 other_run_buttons: Iterable[QAbstractButton] = (),
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        if page_key not in PAGE_KEYS:
            raise ValueError(f"unknown page key {page_key!r}; expected one of {PAGE_KEYS}")
        self.page_key = page_key
        self.run_button = run_button
        self.other_run_buttons: Tuple[QAbstractButton, ...] = tuple(
            b for b in other_run_buttons if b is not None and b is not run_button)
        self._state = _IDLE
        self._stop_button: Optional[QAbstractButton] = None
        self._saved: Dict[int, Tuple[QAbstractButton, _Saved]] = {}
        self._hint: Optional[str] = None
        self._follow_available = True
        self._follow_unavailable_tip: Optional[str] = None

        widget_parent = parent if isinstance(parent, QWidget) else None
        self.live_preview_box = QCheckBox("Show live preview", widget_parent)
        self.live_preview_box.setObjectName("live_preview_checkbox")
        self.live_preview_box.setToolTip(PREVIEW_TIP)
        self.live_preview_box.setChecked(
            _as_bool(_ui_settings().value(settings_key(page_key)), True))
        self.live_preview_box.toggled.connect(self._store_preview_setting)

        self.follow_box = QCheckBox(FOLLOW_TEXT, widget_parent)
        self.follow_box.setObjectName("follow_latest_checkbox")
        self.follow_box.setToolTip(FOLLOW_TIP)
        self.follow_box.setChecked(True)
        self.follow_box.setVisible(False)  # explicit: an Apply panel row hides with it

        for button in self._run_buttons():
            button.clicked.connect(lambda *_a, _b=button: self._on_button_clicked(_b))

    # -- state ------------------------------------------------------------
    def live_preview_enabled(self) -> bool:
        """Whether "Show live preview" is ticked (the setting for the next run)."""
        return bool(self.live_preview_box.isChecked())

    def is_running(self) -> bool:
        return self._state == _RUNNING

    def is_stopping(self) -> bool:
        return self._state == _STOPPING

    def is_busy(self) -> bool:
        """True from :meth:`set_running` until :meth:`set_idle` (running or stopping)."""
        return self._state != _IDLE

    @property
    def stop_button(self) -> Optional[QAbstractButton]:
        """The button that reads Stop during the current run (``None`` when idle)."""
        return self._stop_button

    # -- transitions --------------------------------------------------------
    def set_running(self, button: Optional[QAbstractButton] = None, *,
                    follow: Optional[bool] = None) -> None:
        """Turn ``button`` (default: the batch Run button) into Stop and lock the rest.

        "Follow latest" is shown (ticked, focused) when ``follow`` is true; by
        default when "Show live preview" is ticked. Pass ``follow=False`` for a
        run that goes without preview (e.g. a queue step added with it off).
        """
        button = button if button is not None else self.run_button
        if self._state != _IDLE:
            self._restore_buttons()
        self._state = _RUNNING
        self._stop_button = button

        self._remember(button)
        button.setText(STOP_TEXT)
        self._apply_sheet(button, _stop_sheet(self._saved[id(button)][1].sheet))
        button.setToolTip(STOP_TIP)
        button.setEnabled(True)
        button.setProperty(STOP_MODE_PROPERTY, True)

        for other in self._run_buttons():
            if other is button:
                continue
            self._remember(other)
            self._apply_sheet(other, _with_disabled_rule(self._saved[id(other)][1].sheet))
            other.setToolTip(BUSY_TIP)
            other.setEnabled(False)

        self.live_preview_box.setEnabled(False)
        self.live_preview_box.setToolTip(LOCKED_TIP)

        show_follow = self.live_preview_enabled() if follow is None else bool(follow)
        self._hint = None
        self._follow_available = True
        self._follow_unavailable_tip = None
        self.follow_box.setText(FOLLOW_TEXT)
        self.follow_box.setEnabled(True)
        self.follow_box.setChecked(True)
        self._refresh_follow_tip()
        self.follow_box.setVisible(show_follow)
        if show_follow:
            self._focus_follow()
            # Once the row holding it has been laid out (it was hidden until now).
            QTimer.singleShot(0, self._focus_follow)

    def set_stopping(self) -> None:
        """Stop was clicked: "⏹  Stopping after this timepoint…", disabled (#555 / #999)."""
        if self._state != _RUNNING or self._stop_button is None:
            return
        self._state = _STOPPING
        button = self._stop_button
        button.setText(STOPPING_TEXT)
        self._apply_sheet(button, _with_disabled_rule(_stop_sheet(self._saved[id(button)][1].sheet)))
        button.setEnabled(False)

    def set_idle(self) -> None:
        """The run ended: every button, tooltip and the checkbox as before the run."""
        self._restore_buttons()
        self._state = _IDLE
        self._stop_button = None
        self.live_preview_box.setEnabled(True)
        self.live_preview_box.setToolTip(PREVIEW_TIP)
        self.follow_box.setVisible(False)
        self._hint = None
        self._follow_available = True
        self._follow_unavailable_tip = None
        self.follow_box.setText(FOLLOW_TEXT)
        self.follow_box.setEnabled(True)
        self._refresh_follow_tip()

    # -- Follow latest ------------------------------------------------------
    def set_follow_hint(self, sample: Optional[str]) -> None:
        """Name a newer running sample on the checkbox: "Follow latest (<sample> running)".

        ``None`` puts back plain "Follow latest". A name over 24 characters is
        shortened in the middle; the full name is in the tooltip.
        """
        self._hint = None if sample is None or str(sample) == "" else str(sample)
        if self._hint is None:
            self.follow_box.setText(FOLLOW_TEXT)
        else:
            self.follow_box.setText(f"{FOLLOW_TEXT} ({short_middle(self._hint)} running)")
        self._refresh_follow_tip()

    def set_follow_available(self, available: bool, tooltip: Optional[str] = None) -> None:
        """Enable or disable "Follow latest"; ``tooltip`` explains why it is off
        (e.g. "No preview for s1 (see log)")."""
        self._follow_available = bool(available)
        self._follow_unavailable_tip = None if available else (tooltip or None)
        self.follow_box.setEnabled(self._follow_available)
        self._refresh_follow_tip()

    # -- internals ----------------------------------------------------------
    def _run_buttons(self):
        return (self.run_button,) + self.other_run_buttons

    def _store_preview_setting(self, checked: bool) -> None:
        settings = _ui_settings()
        settings.setValue(settings_key(self.page_key), bool(checked))
        settings.sync()

    def _on_button_clicked(self, button: QAbstractButton) -> None:
        if self._state != _RUNNING or button is not self._stop_button:
            return
        self.set_stopping()
        self.stop_requested.emit()

    def _focus_follow(self) -> None:
        box = self.follow_box
        if self._state == _IDLE or box.isHidden() or not box.isEnabled():
            return
        box.setFocus(Qt.OtherFocusReason)

    def _refresh_follow_tip(self) -> None:
        if not self._follow_available and self._follow_unavailable_tip:
            self.follow_box.setToolTip(self._follow_unavailable_tip)
        elif self._hint is not None:
            self.follow_box.setToolTip(
                f"{self._hint} is running. Tick to show it.\n\n{FOLLOW_TIP}")
        else:
            self.follow_box.setToolTip(FOLLOW_TIP)

    def _remember(self, button: QAbstractButton) -> None:
        if id(button) not in self._saved:
            self._saved[id(button)] = (button, _Saved(button))

    def _apply_sheet(self, button: QAbstractButton, sheet: str) -> None:
        button.setStyleSheet(sheet)
        self._saved[id(button)][1].applied = sheet

    def _restore_buttons(self) -> None:
        for button, saved in self._saved.values():
            try:
                button.setProperty(STOP_MODE_PROPERTY, False)
                if button is self._stop_button:
                    button.setText(saved.text)
                # Keep a stylesheet the page itself set during the run.
                if saved.applied is None or button.styleSheet() == saved.applied:
                    button.setStyleSheet(saved.sheet)
                button.setToolTip(saved.tip)
                button.setEnabled(saved.enabled)
            except RuntimeError:  # the button was deleted with its page
                pass
        self._saved.clear()
