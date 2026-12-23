"""Tests for ``behav3d.napari._run_dialogs`` (spec R-3, R-31; decisions D6, D22).

Offscreen, synthetic sample names only. ``QMessageBox.exec`` is patched so that a chosen
button is clicked instead of a modal loop.
"""
import re

import pytest
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QLabel, QMessageBox, QWidget

from behav3d.napari import _run_dialogs as rd

NBSP = "\u00a0"
LONG = "2026-12-01_ctrl_highdose_pos1"  # 29 characters
Role = QMessageBox.ButtonRole


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def parent(app):
    w = QWidget()
    yield w
    w.deleteLater()


def _rows(n):
    return [f"s{i} · tcell tracked segments · {i} frames edited · saved 2026-12-20 14:32" for i in range(1, n + 1)]


def _plain(text):
    return re.sub(r"<[^>]+>", "", text.replace(NBSP, " "))


def _roles(box):
    return {b.text().replace("&", ""): box.buttonRole(b) for b in box.buttons()
            if box.buttonRole(b) != Role.ActionRole}


def _click_on_exec(monkeypatch, label):
    def fake_exec(self, *a, **k):
        for b in self.buttons():
            if b.text().replace("&", "") == label:
                b.click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec, raising=False)
    monkeypatch.setattr(QMessageBox, "exec_", fake_exec, raising=False)


def test_titles_and_texts_per_kind(parent):
    want = {
        "segmentation": ("Edited tracked segments will no longer match", "the next tracking run replaces them"),
        "tracking": ("Manual edits will be lost", "Tracking replaces the tracked segments, including these edits."),
        "import": ("Manual edits will be lost", "Importing replaces the tracked segments, including these edits."),
        "rebuild_merged": ("Manual edits will be lost",
                           "Rebuilding replaces the merged tracked segments, including these edits."),
    }
    for kind, (title, text) in want.items():
        box = rd.make_manual_edits_box(parent, kind, _rows(2))
        assert box.text() == f"<b>{title}</b>", kind
        assert text in _plain(box.informativeText()), kind
        assert box.icon() == QMessageBox.Icon.Warning


def test_unknown_kind_is_an_error(parent):
    with pytest.raises(ValueError):
        rd.make_manual_edits_box(parent, "nope", _rows(1))


def test_at_most_eight_rows_and_details(parent):
    box = rd.make_manual_edits_box(parent, "tracking", _rows(10))
    info = _plain(box.informativeText())
    assert [r for r in _rows(10) if r in info] == _rows(8)
    assert info.count("… and 2 more") == 1
    assert box.detailedText().splitlines() == _rows(10)
    box = rd.make_manual_edits_box(parent, "tracking", _rows(8))
    assert "… and" not in _plain(box.informativeText())
    assert box.detailedText() == ""


def test_details_argument_overrides_the_list(parent):
    box = rd.make_manual_edits_box(parent, "tracking", _rows(9), details=["a", "b"])
    assert box.detailedText() == "a\nb"
    box = rd.make_manual_edits_box(parent, "tracking", _rows(9), details="whole text")
    assert box.detailedText() == "whole text"


def test_non_breaking_spaces_inside_items(parent):
    box = rd.make_manual_edits_box(parent, "segmentation", [f"{LONG} · tcell tracked segments · 5 frames edited · saved 2026-12-19 09:05"])
    raw = box.informativeText()
    assert f"saved{NBSP}2026-12-19{NBSP}09:05" in raw
    assert f"tcell{NBSP}tracked{NBSP}segments" in raw
    assert " · " in raw  # items are separated by ordinary spaces, where a line may break
    assert "saved 2026-12-19" not in raw


def test_rows_are_escaped(parent):
    box = rd.make_manual_edits_box(parent, "tracking", ["<b>x</b> & y · tcell tracked segments"])
    assert "<b>x</b>" not in box.informativeText()
    assert "&lt;b&gt;x&lt;/b&gt; &amp; y" in box.informativeText().replace(NBSP, " ")


def test_buttons_roles_default_escape(parent):
    box = rd.make_manual_edits_box(parent, "tracking", _rows(3))
    assert _roles(box) == {"Overwrite anyway": Role.DestructiveRole, "Skip edited samples": Role.AcceptRole,
                           "Cancel": Role.RejectRole}
    assert box.defaultButton().text() == "Cancel"
    assert box.escapeButton() is box.defaultButton()


def test_single_file_has_two_buttons(parent):
    box = rd.make_manual_edits_box(parent, "import", _rows(1), single_file=True)
    assert _roles(box) == {"Overwrite anyway": Role.DestructiveRole, "Cancel": Role.RejectRole}
    assert len(box.buttons()) == 2
    assert box.defaultButton().text() == "Cancel"


def test_esc_answers_cancel_at_once(parent, app):
    for builder in (lambda: rd.make_manual_edits_box(parent, "tracking", _rows(2)),
                    lambda: rd.make_unsaved_work_box(parent, "APOC", ["session"])):
        box = builder()
        clicked = []
        box.buttonClicked.connect(lambda b: clicked.append(b.text()))
        box.show()
        QTest.keyClick(box, Qt.Key.Key_Escape)
        assert clicked == ["Cancel"]
        box.close()


def test_widths(parent, app):
    box = rd.make_manual_edits_box(parent, "segmentation", _rows(3))
    box.show()
    app.processEvents()
    assert box.width() <= 560
    box.close()
    box = rd.make_manual_edits_box(parent, "queue", _rows(10))
    box.show()
    app.processEvents()
    assert box.width() <= 640
    box.close()


def _long_rows(kind, n):
    """Rows with a 29-character sample name; queue rows end with both steps (the longest case)."""
    tail = " · APOC segmentation, Tracking" if kind == "queue" else ""
    return [f"{LONG} · tcell tracked segments · {i} frames edited · saved 2026-12-20 14:32{tail}"
            for i in range(1, n + 1)]


@pytest.mark.parametrize("kind,n,single", [("segmentation", 3, False), ("segmentation", 10, False),
                                           ("tracking", 8, False), ("tracking", 10, False),
                                           ("import", 1, True), ("import", 10, False),
                                           ("rebuild_merged", 9, False), ("queue", 3, False),
                                           ("queue", 8, False), ("queue", 10, False)])
def test_no_text_is_clipped_and_dialog_is_narrow(parent, app, kind, n, single):
    """Every text label is as tall as its wrapped text needs at its width (X4); width limits (X5)."""
    box = rd.make_manual_edits_box(parent, kind, _long_rows(kind, n), single_file=single)
    box.setModal(False)
    box.show()
    app.processEvents()
    try:
        for name in ("qt_msgbox_label", "qt_msgbox_informativelabel"):
            label = box.findChild(QLabel, name)
            assert label.height() >= label.heightForWidth(label.width()), (kind, n, name)
        assert box.width() <= (640 if n > rd.MAX_ROWS else 560), (kind, n, box.width())
    finally:
        box.close()


def test_label_height_also_right_before_the_dialog_is_shown(parent):
    box = rd.make_manual_edits_box(parent, "queue", _long_rows("queue", 10))
    info = box.findChild(QLabel, "qt_msgbox_informativelabel")
    assert info.minimumHeight() >= info.heightForWidth(info.width()) > 0


def test_button_row_spans_the_icon_column_with_details(parent):
    from qtpy.QtWidgets import QDialogButtonBox

    for rows, column in ((_rows(10), 0), (_rows(3), 2)):
        box = rd.make_manual_edits_box(parent, "tracking", rows)
        grid = box.layout()
        bb = box.findChild(QDialogButtonBox, "qt_msgbox_buttonbox")
        assert grid.getItemPosition(grid.indexOf(bb))[1] == column
        assert [b.text() for b in bb.buttons()].count("Cancel") == 1  # still its own buttons


def test_queue_text_follows_the_steps(parent):
    both = "APOC segmentation, Tracking"
    rows = [f"s2 · tcell tracked segments · 2 frames edited · saved 2026-12-20 14:32 · {both}",
            "s3 · tumor tracked segments · edit record unreadable · Tracking"]
    info = _plain(rd.make_manual_edits_box(parent, "queue", rows).informativeText())
    assert "In the APOC segmentation step: Re-segmenting replaces" in info
    assert "In the Tracking step: Tracking replaces the tracked segments, including these edits." in info
    assert rows[0] in info and rows[1] in info
    only_tracking = _plain(rd.make_manual_edits_box(parent, "queue", rows[1:]).informativeText())
    assert "In the Tracking step" in only_tracking and "Re-segmenting" not in only_tracking
    # rows without steps: both texts, no step named
    plain = _plain(rd.make_manual_edits_box(parent, "queue", _rows(1)).informativeText())
    assert "Re-segmenting replaces" in plain and "Tracking replaces" in plain and "In the" not in plain


def test_unsaved_rows_are_not_taken_for_steps(parent):
    rows = ["s2 · tcell tracked segments · unsaved edits", "s2 · tumor tracked segments · 3 frames edited"]
    info = _plain(rd.make_manual_edits_box(parent, "queue", rows).informativeText())
    assert "In the" not in info


def test_rows_may_be_edited_units(parent):
    from behav3d.core.manual_edits import EditedUnit

    unit = EditedUnit("s1", "tcell", "/none/s1_tcell_tracked.zarr", None, ["Tracking"], unsaved=True)
    box = rd.make_manual_edits_box(parent, "queue", [unit])
    assert "s1 · tcell tracked segments · unsaved edits · Tracking" in _plain(box.informativeText())


@pytest.mark.parametrize("label,want", [("Overwrite anyway", "overwrite"), ("Skip edited samples", "skip"),
                                        ("Cancel", "cancel"), (None, "cancel")])
def test_ask_manual_edits(parent, monkeypatch, label, want):
    _click_on_exec(monkeypatch, label)
    assert rd.ask_manual_edits(parent, "tracking", _rows(2)) == want


def test_ask_manual_edits_single_file(parent, monkeypatch):
    _click_on_exec(monkeypatch, "Skip edited samples")  # no such button: closed without an answer
    assert rd.ask_manual_edits(parent, "import", _rows(1), single_file=True) == "cancel"
    _click_on_exec(monkeypatch, "Overwrite anyway")
    assert rd.ask_manual_edits(parent, "import", _rows(1), single_file=True) == "overwrite"


# ---------------------------------------------------------------- unsaved work

def test_unsaved_box_text_and_buttons(parent):
    box = rd.make_unsaved_work_box(parent, "APOC", ["session"])
    assert box.text() == "<b>Unsaved work in the viewer</b>"
    assert box.informativeText() == ("Live preview clears the viewer (all layers). This ends your labeling "
                                     "session on the APOC page.\n\nWhat do you want to do?")
    assert box.icon() == QMessageBox.Icon.Question
    assert _roles(box) == {"Save and run": Role.AcceptRole, "Run without preview": Role.DestructiveRole,
                           "Cancel": Role.RejectRole}
    assert box.defaultButton().text() == "Save and run"
    assert box.escapeButton().text() == "Cancel"


def test_unsaved_box_parts(parent):
    editor = rd.make_unsaved_work_box(parent, "APOC", ["editor"]).informativeText()
    assert "This discards unsaved segment edits in the Visualization tab." in editor
    assert "labeling session" not in editor
    both = rd.make_unsaved_work_box(parent, "Pixel Classifier", ["session", "editor"]).informativeText()
    assert ("This ends your labeling session on the Pixel Classifier page and discards unsaved "
            "segment edits in the Visualization tab.") in both


@pytest.mark.parametrize("label,want", [("Save and run", "save"), ("Run without preview", "no_preview"),
                                        ("Cancel", "cancel"), (None, "cancel")])
def test_ask_unsaved_work(parent, monkeypatch, label, want):
    _click_on_exec(monkeypatch, label)
    assert rd.ask_unsaved_work(parent, "APOC", ["session"]) == want
