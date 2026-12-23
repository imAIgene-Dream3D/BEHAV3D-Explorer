"""Acceptance check for the shape of the manual-edit warning (spec R-31, D22).

``make_manual_edits_box(parent, kind, rows, details=None, single_file=False)`` (interface 6) is
built offscreen with 10 synthetic rows (strings, as ``format_row`` returns them); the longest
sample name has 29 characters. ``ask_manual_edits`` takes the same arguments (assumption 4).
New modules are imported inside the test.
"""
import _live_preview_synth as syn

LONG = "2026-12-01_ctrl_highdose_pos1"  # 29 characters
NAMES = [LONG] + [f"s{i}" for i in range(2, 11)]
NBSP = "\u00a0"

TITLES = {
    "segmentation": "Edited tracked segments will no longer match",
    "tracking": "Manual edits will be lost",
    "import": "Manual edits will be lost",
    "rebuild_merged": "Manual edits will be lost",
}
TEXTS = {
    "segmentation": "the next tracking run replaces them",
    "tracking": "Tracking replaces",
    "import": "Importing replaces",
    "rebuild_merged": "Rebuilding replaces",
}


def _rows(n=10):
    return [f"{s} · tcell tracked segments · {i + 1} frames edited · saved 2026-12-20 14:32"
            for i, s in enumerate(NAMES[:n])]


def _plain(text):
    import re

    return re.sub(r"<[^>]+>", "", (text or "").replace(NBSP, " ").replace("&nbsp;", " ")
                  .replace("&#160;", " ").replace("&middot;", "·").replace("&hellip;", "…"))


def _buttons(box):
    from qtpy.QtWidgets import QMessageBox

    return {b.text().replace("&", ""): box.buttonRole(b) for b in box.buttons()
            if box.buttonRole(b) != QMessageBox.ButtonRole.ActionRole or b.text()}


def test_k31_dialog_shape(monkeypatch):
    """K-31 · R-31 (A-6): 10 edited units → 8 rows + "… and 2 more", all 10 in detailedText();
    Overwrite anyway (Destructive) / Skip edited samples (Accept) / Cancel (Reject), Cancel default
    and on Esc; text per kind; width ≤ 560 px (≤ 640 with Show Details…), no clipped row; import
    single-file → exactly 2 buttons; ask_manual_edits maps the buttons to overwrite/skip/cancel."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QLabel, QMessageBox, QWidget

    from behav3d.napari import _run_dialogs as rd

    syn.qapp()
    parent = QWidget()
    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    rows = _rows(10)
    for kind in ("segmentation", "tracking", "import", "rebuild_merged"):
        box = rd.make_manual_edits_box(parent, kind, rows)
        try:
            text = _plain(box.text()) + "\n" + _plain(box.informativeText())
            check(text.lstrip().startswith(TITLES[kind]), f"{kind}: body must start with the bold title {TITLES[kind]!r}")
            check("<b>" in box.text() or "font-weight" in box.text(), f"{kind}: title is bold")
            check(TEXTS[kind] in text, f"{kind}: text lacks {TEXTS[kind]!r}")
            shown = [r for r in rows if _plain(r) in text]
            check(len(shown) == 8, f"{kind}: {len(shown)} rows shown, want 8")
            check(rows[0] in shown, f"{kind}: the first row (29-char name) is listed")
            check("… and 2 more" in text, f"{kind}: '… and 2 more' missing")
            det = _plain(box.detailedText())
            check(all(_plain(r) in det for r in rows), f"{kind}: detailedText() lacks some of the 10 rows")
            roles = _buttons(box)
            check(roles.get("Overwrite anyway") == QMessageBox.ButtonRole.DestructiveRole, f"{kind}: Overwrite role {roles}")
            check(roles.get("Skip edited samples") == QMessageBox.ButtonRole.AcceptRole, f"{kind}: Skip role {roles}")
            check(roles.get("Cancel") == QMessageBox.ButtonRole.RejectRole, f"{kind}: Cancel role {roles}")
            check(box.defaultButton() is not None and box.defaultButton().text().replace("&", "") == "Cancel",
                  f"{kind}: default button must be Cancel")
            esc = box.escapeButton()
            check(esc is not None and esc.text().replace("&", "") == "Cancel", f"{kind}: Esc button must be Cancel")
            box.show()
            syn.pump(50)
            check(box.width() <= 640, f"{kind}: width {box.width()} > 640 with Show Details…")
            for lbl in box.findChildren(QLabel):
                if LONG in _plain(lbl.text()) and lbl.isVisible():
                    fm = lbl.fontMetrics()
                    for line in _plain(lbl.text()).splitlines():
                        if LONG in line:
                            check(fm.horizontalAdvance(line) <= lbl.width() or lbl.wordWrap(),
                                  f"{kind}: row with the 29-char name is clipped")
            # Esc → Cancel
            clicked = []
            box.buttonClicked.connect(lambda b: clicked.append(b.text().replace("&", "")))
            QTest.keyClick(box, Qt.Key.Key_Escape)
            syn.pump(50)
            check(clicked == ["Cancel"] or (box.clickedButton() is not None
                                            and box.clickedButton().text().replace("&", "") == "Cancel"),
                  f"{kind}: Esc must give Cancel, got {clicked}")
        finally:
            box.close()
            box.deleteLater()

    # without details: ≤ 560 px
    box = rd.make_manual_edits_box(parent, "segmentation", _rows(3))
    try:
        box.show()
        syn.pump(50)
        check(not box.detailedText(), "3 rows: no Show Details…")
        check(box.width() <= 560, f"3 rows: width {box.width()} > 560")
    finally:
        box.close()

    # queue kind: rows end with the steps
    qrow = "s2 · tcell tracked segments · 2 frames edited · saved 2026-12-20 14:32 · APOC segmentation, Tracking"
    box = rd.make_manual_edits_box(parent, "queue", [qrow])
    try:
        check(_plain(qrow) in _plain(box.text()) + _plain(box.informativeText()), "queue row listed with its steps")
    finally:
        box.close()

    # single-file import: exactly two buttons
    box = rd.make_manual_edits_box(parent, "import", _rows(1), single_file=True)
    try:
        roles = _buttons(box)
        check(sorted(roles) == ["Cancel", "Overwrite anyway"], f"single-file import buttons {sorted(roles)}")
        check(len(box.buttons()) == 2, f"single-file import: {len(box.buttons())} buttons")
    finally:
        box.close()

    # ask_manual_edits: same arguments, answer per button
    for label, want in (("Overwrite anyway", "overwrite"), ("Skip edited samples", "skip"), ("Cancel", "cancel")):
        def fake_exec(self, *a, _label=label, **k):
            for b in self.buttons():
                if b.text().replace("&", "") == _label:
                    b.click()
                    return 0
            return 0

        monkeypatch.setattr(QMessageBox, "exec", fake_exec, raising=False)
        monkeypatch.setattr(QMessageBox, "exec_", fake_exec, raising=False)
        got = rd.ask_manual_edits(parent, "segmentation", _rows(2))
        check(got == want, f"ask_manual_edits after {label!r}: {got!r} != {want!r}")

    parent.deleteLater()
    assert not failures, "\n".join(failures)
