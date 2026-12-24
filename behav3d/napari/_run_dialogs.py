"""Two questions asked before a run (live segmentation preview spec R-3, R-31; decisions D6, D22).

* The manual-edit warning (:func:`make_manual_edits_box` / :func:`ask_manual_edits`): shown before
  an action replaces, or makes stale, tracked segments that were edited by hand.
* The unsaved-work question (:func:`make_unsaved_work_box` / :func:`ask_unsaved_work`): shown
  before a run with live preview clears the viewer while there is unsaved work.

The ``make_*_box`` functions only build the (not yet shown) ``QMessageBox``; the ``ask_*``
functions take the same arguments, run it modally and return a short answer string. Only
``qtpy`` is used. Nothing here reads or writes files or logs anything.
"""
from __future__ import annotations

import html
import re
from typing import Iterable, Sequence

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDialogButtonBox, QGridLayout, QLabel, QMessageBox

_Role = QMessageBox.ButtonRole

#: Longest list before the rest moves under "Show Details…" (spec R-31).
MAX_ROWS = 8
#: Width of the wrapped text column; with "Show Details…" the button row alone is wider, so the
#: text column is a little wider too (dialog <= 560 px, <= 640 px with details; spec R-31).
_LABEL_WIDTH = 420
_LABEL_WIDTH_DETAILS = 489
_NBSP = "\u00a0"
_SEP = " \u00b7 "
_ROW_OPEN = '<div style="margin:0 0 5px 0">'

TITLE_STALE = "Edited tracked segments will no longer match"
TITLE_LOST = "Manual edits will be lost"
SEGMENTATION_TEXT = (
    "Re-segmenting replaces the segments these edits were made on. The edited tracked segments stay "
    "on disk but no longer match; the next tracking run replaces them."
)
TRACKING_TEXT = "Tracking replaces the tracked segments, including these edits."
IMPORT_TEXT = "Importing replaces the tracked segments, including these edits."
REBUILD_TEXT = "Rebuilding replaces the merged tracked segments, including these edits."

#: kind -> (bold title, text of what happens). "queue" builds its text from the steps in the rows.
_KINDS = {
    "segmentation": (TITLE_STALE, SEGMENTATION_TEXT),
    "tracking": (TITLE_LOST, TRACKING_TEXT),
    "import": (TITLE_LOST, IMPORT_TEXT),
    "rebuild_merged": (TITLE_LOST, REBUILD_TEXT),
    "queue": (TITLE_LOST, None),
}

OVERWRITE_TEXT = "Overwrite anyway"
SKIP_TEXT = "Skip edited samples"
CANCEL_TEXT = "Cancel"
SAVE_TEXT = "Save and run"
NO_PREVIEW_TEXT = "Run without preview"

UNSAVED_TITLE = "Unsaved work in the viewer"
_UNSAVED_LEAD = "Live preview clears the viewer (all layers)."
_NOT_ROW_ITEM = re.compile(r"^(\d+ frames? edited|saved .*|unsaved edits|edit record unreadable)$")


class _Question(QMessageBox):
    """A ``QMessageBox`` whose Esc answers at once.

    Qt animates the Esc click for about 100 ms on macOS, so the dialog would linger and a test
    that presses Esc and checks right away would not see the answer yet. The answer is the same:
    the escape button (Cancel) is clicked.
    """

    def keyPressEvent(self, event):  # noqa: N802 (Qt override)
        if event.key() == Qt.Key.Key_Escape and self.escapeButton() is not None:
            event.accept()
            self.escapeButton().click()
            return
        super().keyPressEvent(event)

    def showEvent(self, event):  # noqa: N802 (Qt override)
        # the style and the stylesheet are in place now, so the wrapped height is the real one
        _fit_label_heights(self)
        super().showEvent(event)


def _fit_label_heights(box: QMessageBox) -> None:
    """Make each wrapped text label of ``box`` at least as tall as its text needs at its width.

    ``QMessageBox`` can give a label of fixed width less height than the wrapped text needs
    (seen on macOS: 270 px given, 283 px needed), which cuts off the last paragraph.
    """
    for name in ("qt_msgbox_label", "qt_msgbox_informativelabel"):
        label = box.findChild(QLabel, name)
        if label is not None and label.wordWrap() and label.width() > 0:
            label.setMinimumHeight(max(label.minimumHeight(), label.heightForWidth(label.width())))


def _span_button_row(box: QMessageBox) -> None:
    """Let the button row use the full dialog width, under the icon as well.

    ``QMessageBox`` puts the buttons in the text column only. Four native macOS buttons (with
    "Show Details...") need 574 px, so the dialog would be 700 px wide. Spanning the icon column
    too makes it 622 px. Nothing changes if the layout is not the expected grid.
    """
    grid = box.layout()
    buttons = box.findChild(QDialogButtonBox, "qt_msgbox_buttonbox")
    if not isinstance(grid, QGridLayout) or buttons is None:
        return
    index = grid.indexOf(buttons)
    if index < 0:
        return
    row, column, row_span, column_span = grid.getItemPosition(index)
    if column == 0:
        return
    grid.removeWidget(buttons)
    grid.addWidget(buttons, row, 0, row_span, column + column_span)


# ---------------------------------------------------------------- manual-edit warning

def _row_text(row) -> str:
    """A row as plain text: strings as they are, ``EditedUnit``s through ``format_row``."""
    if isinstance(row, str):
        return row
    from behav3d.core.manual_edits import format_row  # lazy: keeps this module light

    return format_row(row)


def _row_html(text: str) -> str:
    """Non-breaking spaces inside each ' · '-separated item, so a line breaks only between items."""
    items = [item.replace(" ", _NBSP) for item in text.split(_SEP)]
    return html.escape(_SEP.join(items), quote=False)


def _queue_steps(rows: Sequence[str]) -> list[str]:
    """Step names at the end of queue rows (``"... · APOC segmentation, Tracking"``), in order."""
    steps: list[str] = []
    for text in rows:
        items = text.split(_SEP)
        if len(items) < 3:
            continue
        last = items[-1].strip()
        if _NOT_ROW_ITEM.match(last):
            continue
        for step in last.split(", "):
            if step and step not in steps:
                steps.append(step)
    return steps


def _queue_explanation(rows: Sequence[str]) -> list[str]:
    """One paragraph per step that touches the edits: 'In the <step> step: <what happens>'."""
    steps = _queue_steps(rows)
    out = [f"In the {s} step: {SEGMENTATION_TEXT}" for s in steps if "segmentation" in s.lower()]
    out += [f"In the {s} step: {TRACKING_TEXT}" for s in steps if s.lower().startswith("tracking")]
    # steps not recognised (or no steps in the rows): say both, without naming a step
    return out or [SEGMENTATION_TEXT, TRACKING_TEXT]


def make_manual_edits_box(parent, kind: str, rows: Iterable, details=None,
                          single_file: bool = False) -> QMessageBox:
    """Build the manual-edit warning (spec D22, R-31); the caller shows it.

    ``kind`` is ``segmentation``, ``tracking``, ``import``, ``rebuild_merged`` or ``queue``.
    ``rows`` are the edited units, as strings (``format_row`` output) or ``EditedUnit``s: at most 8
    are listed, then "… and <k> more". The full list goes under "Show Details…" (``details``: a
    string or a sequence of lines, default all rows) when there are more than 8 rows.
    ``single_file`` (one tracked-zarr import) leaves out "Skip edited samples".

    Buttons keep their Qt roles, so the platform decides their order: "Overwrite anyway"
    (DestructiveRole), "Skip edited samples" (AcceptRole), "Cancel" (RejectRole; default and Esc).
    """
    if kind not in _KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {sorted(_KINDS)}")
    title, what = _KINDS[kind]
    texts = [_row_text(r) for r in rows]
    shown = [_row_html(t) for t in texts[:MAX_ROWS]]
    if len(texts) > MAX_ROWS:
        shown.append(f"\u2026 and {len(texts) - MAX_ROWS} more")
    paragraphs = _queue_explanation(texts) if what is None else [what]
    body = "".join(f"{_ROW_OPEN}{line}</div>" for line in shown)
    body += "".join(
        f'<div style="margin:{14 if i == 0 else 0}px 0 8px 0">{html.escape(p, quote=False)}</div>'
        for i, p in enumerate(paragraphs))

    box = _Question(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setText(f"<b>{html.escape(title, quote=False)}</b>")  # macOS hides message-box titles
    box.setInformativeText(body)
    with_details = len(texts) > MAX_ROWS or bool(details)
    if with_details:
        if details is None:
            details = texts
        box.setDetailedText(details if isinstance(details, str) else "\n".join(str(d) for d in details))
    box.addButton(OVERWRITE_TEXT, _Role.DestructiveRole)
    if not single_file:
        box.addButton(SKIP_TEXT, _Role.AcceptRole)
    cancel = box.addButton(CANCEL_TEXT, _Role.RejectRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    # keep the dialog narrow: the rows wrap inside a text column of fixed width
    info = box.findChild(QLabel, "qt_msgbox_informativelabel")
    if info is not None:
        info.setWordWrap(True)
        info.setFixedWidth(_LABEL_WIDTH_DETAILS if with_details else _LABEL_WIDTH)
        _fit_label_heights(box)
    if with_details:
        _span_button_row(box)
    return box


def _run_modal(box: QMessageBox) -> str | None:
    """Run ``box`` modally; the text of the button that was clicked, ``None`` if it was just closed."""
    try:
        run = getattr(box, "exec", None) or box.exec_
        run()
        clicked = box.clickedButton()
        return clicked.text().replace("&", "") if clicked is not None else None
    finally:
        box.deleteLater()


def ask_manual_edits(parent, kind: str, rows: Iterable, details=None, single_file: bool = False) -> str:
    """Show the manual-edit warning; ``"overwrite"``, ``"skip"`` or ``"cancel"`` (also on Esc / close)."""
    answer = _run_modal(make_manual_edits_box(parent, kind, rows, details=details, single_file=single_file))
    return {OVERWRITE_TEXT: "overwrite", SKIP_TEXT: "skip"}.get(answer, "cancel")


# ---------------------------------------------------------------- unsaved work

#: Sentence fragments for the parts of unsaved work (``{method}`` is the page's method name).
_UNSAVED_PARTS = {
    "session": "ends your labeling session on the {method} page",
    "editor": "discards unsaved segment edits in the Visualization tab",
}


def make_unsaved_work_box(parent, method: str, parts: Iterable[str] = ("session",)) -> QMessageBox:
    """Build the unsaved-work question (spec D6, R-3); the caller shows it.

    ``method`` is the name of the segmentation page ("APOC", "Pixel Classifier", ...). ``parts``
    says what the clear would lose: ``"session"`` (a labeling session on that page) and/or
    ``"editor"`` (unsaved Segment editor edits); any other string is used as a sentence fragment
    as it is. Buttons: "Save and run" (AcceptRole, default), "Run without preview"
    (DestructiveRole), "Cancel" (RejectRole, Esc).
    """
    fragments = [_UNSAVED_PARTS[p].format(method=method) if p in _UNSAVED_PARTS else str(p) for p in parts]
    sentence = _UNSAVED_LEAD
    if fragments:
        sentence += " This " + " and ".join(fragments) + "."
    box = _Question(parent)
    box.setWindowTitle(UNSAVED_TITLE)
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(f"<b>{UNSAVED_TITLE}</b>")  # macOS hides message-box titles
    box.setInformativeText(f"{sentence}\n\nWhat do you want to do?")
    save = box.addButton(SAVE_TEXT, _Role.AcceptRole)
    box.addButton(NO_PREVIEW_TEXT, _Role.DestructiveRole)
    cancel = box.addButton(CANCEL_TEXT, _Role.RejectRole)
    box.setDefaultButton(save)
    box.setEscapeButton(cancel)
    return box


def ask_unsaved_work(parent, method: str, parts: Iterable[str] = ("session",)) -> str:
    """Show the unsaved-work question; ``"save"``, ``"no_preview"`` or ``"cancel"`` (also on Esc / close)."""
    answer = _run_modal(make_unsaved_work_box(parent, method, parts))
    return {SAVE_TEXT: "save", NO_PREVIEW_TEXT: "no_preview"}.get(answer, "cancel")
