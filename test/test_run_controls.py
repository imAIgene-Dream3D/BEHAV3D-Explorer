"""Run controls (T7): "Show live preview", Run <-> Stop, Follow latest, and the
ProgressBarRow label (colour, elision, rounding, stopped/failed outcome).

R-1, R-7, R-8, R-14, R-17, R-18, R-22, R-24. UI settings go to a per-test file
(conftest sets ``BEHAV3D_UI_SETTINGS_FILE``).
"""
import os
import re
import time

import pytest

# The pages' own Run stylesheets (behav3d/napari/_segmentation.py), so the
# stop look is checked on the real rule shapes: rule form with a hover rule,
# bare declarations, and a button with no background of its own.
APOC_RUN_QSS = ("QPushButton { background: #28a745; color: white; font-weight: bold; "
                "border-radius: 4px; padding: 6px; } "
                "QPushButton:hover { background: #218838; }")
PC_RUN_QSS = "background-color: #28a745; color: white; font-weight: bold; border-radius: 4px; padding: 6px;"
CT_RUN_QSS = "background-color:#1976D2; color:white; font-weight:bold; padding:6px 12px;"
SAM_PREVIEW_QSS = ("QPushButton{color:#1565C0;border:1px solid #90CAF9;"
                   "border-radius:3px;padding:4px;}"
                   "QPushButton:hover{background:#E3F2FD;}"
                   "QPushButton:disabled{color:#aaa;border-color:#ddd;}")


_APP = []  # keeps the QApplication alive for the whole session


def _app():
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        _APP.append(app)
    return app


def _pump(ms=0):
    app = _app()
    end = time.monotonic() + ms / 1000.0
    app.processEvents()
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def _rgb(widget, dx=6):
    img = widget.grab().toImage()
    c = img.pixelColor(min(dx, max(0, img.width() - 1)), img.height() // 2)
    return (c.red(), c.green(), c.blue())


def _close(rgb, hex_colour, tol=10):
    h = hex_colour.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    want = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return all(abs(a - b) <= tol for a, b in zip(rgb, want))


def _button(text, qss, tip="original tooltip"):
    from qtpy.QtWidgets import QPushButton

    b = QPushButton(text)
    b.setStyleSheet(qss)
    b.setToolTip(tip)
    b.resize(260, 30)
    return b


def _controls(page_key="apoc", run_qss=APOC_RUN_QSS, other_qss=(CT_RUN_QSS,)):
    """RunControls on a small container laid out like an Apply panel."""
    from qtpy.QtWidgets import QVBoxLayout, QWidget

    from behav3d.napari._run_controls import RunControls

    _app()
    host = QWidget()
    lay = QVBoxLayout(host)
    run = _button("\u25b6 Run batch", run_qss, "run tip")
    others = [_button(f"\u25b6 Other {i}", q) for i, q in enumerate(other_qss)]
    rc = RunControls(page_key, run, other_run_buttons=others, parent=host)
    for w in (rc.live_preview_box, run, *others, rc.follow_box):
        lay.addWidget(w)
    host.resize(320, 260)
    return host, rc, run, others


# ── constants and settings ───────────────────────────────────────────────────
def test_constants_are_the_approved_texts():
    from behav3d.napari import _run_controls as rc

    assert rc.STOP_TEXT == "\u23f9  Stop after this timepoint"
    assert rc.STOPPING_TEXT == "\u23f9  Stopping after this timepoint\u2026"
    assert rc.BUSY_TIP == "A run is in progress. Use +\U0001f6d2 to queue another run."
    assert rc.STOP_RED == "#dc3545"
    assert rc.STOP_TIP == "Ends the run after the timepoint in progress. Finished timepoints are kept."
    assert rc.LOCKED_TIP == "Applies to the next run"


def test_child_widgets_and_unknown_page_key():
    from behav3d.napari._run_controls import RunControls

    host, rc, run, _ = _controls()
    assert rc.live_preview_box.objectName() == "live_preview_checkbox"
    assert rc.live_preview_box.text() == "Show live preview"
    assert rc.follow_box.objectName() == "follow_latest_checkbox"
    assert rc.follow_box.text() == "Follow latest"
    with pytest.raises(ValueError):
        RunControls("cellpose", run)


def test_live_preview_setting_is_remembered_per_page():
    """R-1: ticked by default, stored under segmentation_panels/<page>_live_preview."""
    from qtpy.QtCore import QSettings

    host, apoc, _, _ = _controls("apoc")
    host2, conv, _, _ = _controls("convpaint")
    assert apoc.live_preview_box.isChecked() and apoc.live_preview_enabled()
    assert conv.live_preview_enabled()
    apoc.live_preview_box.setChecked(False)
    ini = os.environ["BEHAV3D_UI_SETTINGS_FILE"]
    val = QSettings(ini, QSettings.IniFormat).value("segmentation_panels/apoc_live_preview")
    assert str(val).lower() in ("false", "0")
    host3, apoc2, _, _ = _controls("apoc")
    host4, conv2, _, _ = _controls("convpaint")
    assert not apoc2.live_preview_enabled(), "APOC remembered unticked"
    assert conv2.live_preview_enabled(), "ConvPaint keeps its own (ticked) setting"


# ── Run <-> Stop ─────────────────────────────────────────────────────────────
def test_running_stopping_idle_looks_and_restores():
    """R-14, R-17 (D4, D8): red Stop, disabled others with BUSY_TIP, stopping #555, all back after."""
    from behav3d.napari import _run_controls as m

    host, rc, run, (other,) = _controls()
    host.show()
    _pump(30)
    run_rgb0, other_rgb0 = _rgb(run), _rgb(other)
    run_sheet0, other_sheet0 = run.styleSheet(), other.styleSheet()
    assert rc.follow_box.isHidden(), "Follow latest hidden when no run goes"

    rc.set_running(run)
    _pump(30)
    assert rc.is_running() and rc.is_busy() and rc.stop_button is run
    assert run.text() == m.STOP_TEXT and run.isEnabled()
    assert run.toolTip() == m.STOP_TIP
    assert _close(_rgb(run), m.STOP_RED), _rgb(run)
    assert not other.isEnabled() and other.toolTip() == m.BUSY_TIP
    assert _close(_rgb(other), "#555555"), _rgb(other)
    box = rc.live_preview_box
    assert not box.isEnabled() and box.toolTip() == "Applies to the next run"
    assert not rc.follow_box.isHidden() and rc.follow_box.isChecked()

    stops = []
    rc.stop_requested.connect(lambda: stops.append(1))
    run.click()
    _pump(20)
    assert stops == [1], "one stop request per click"
    assert rc.is_stopping() and run.text() == m.STOPPING_TEXT and not run.isEnabled()
    assert _close(_rgb(run), "#555555"), _rgb(run)
    run.click()  # disabled: nothing more
    rc.set_stopping()  # the session may call it too: idempotent
    assert stops == [1]

    rc.set_idle()
    _pump(30)
    assert not rc.is_busy() and rc.stop_button is None
    assert run.text() == "\u25b6 Run batch" and run.toolTip() == "run tip" and run.isEnabled()
    assert other.isEnabled() and other.toolTip() == "original tooltip"
    assert run.styleSheet() == run_sheet0 and other.styleSheet() == other_sheet0
    assert _close(_rgb(run), "#%02x%02x%02x" % run_rgb0)
    assert _close(_rgb(other), "#%02x%02x%02x" % other_rgb0)
    assert box.isEnabled() and box.toolTip() == m.PREVIEW_TIP
    assert rc.follow_box.isHidden()
    host.hide()


def test_click_on_run_while_idle_is_not_a_stop():
    host, rc, run, _ = _controls()
    stops = []
    rc.stop_requested.connect(lambda: stops.append(1))
    run.click()
    assert stops == [] and not rc.is_busy()


def test_other_run_button_can_be_the_stop_button():
    """D10: APOC's cell-type run turns into Stop; the batch Run is then disabled."""
    from behav3d.napari import _run_controls as m

    host, rc, run, (ct,) = _controls()
    host.show()
    stops = []
    rc.stop_requested.connect(lambda: stops.append(1))
    rc.set_running(ct)
    _pump(20)
    assert ct.text() == m.STOP_TEXT and ct.isEnabled()
    assert _close(_rgb(ct), m.STOP_RED), _rgb(ct)
    assert not run.isEnabled() and run.toolTip() == m.BUSY_TIP
    run.click()  # disabled
    ct.click()
    assert stops == [1] and ct.text() == m.STOPPING_TEXT
    rc.set_idle()
    assert ct.text() == "\u25b6 Other 0" and run.text() == "\u25b6 Run batch"
    assert run.isEnabled() and ct.isEnabled() and run.toolTip() == "run tip"
    host.hide()


@pytest.mark.parametrize("run_qss", [APOC_RUN_QSS, PC_RUN_QSS, "", "QPushButton { color: white; }"])
def test_stop_red_on_every_run_stylesheet_shape(run_qss):
    from behav3d.napari import _run_controls as m

    host, rc, run, _ = _controls(run_qss=run_qss, other_qss=(SAM_PREVIEW_QSS,))
    host.show()
    rc.set_running()
    _pump(20)
    assert _close(_rgb(run), m.STOP_RED), (run_qss, _rgb(run))
    assert "#28a745" not in run.styleSheet(), "no Run colour left (e.g. on hover)"
    rc.set_stopping()
    _pump(20)
    assert _close(_rgb(run), "#555555"), (run_qss, _rgb(run))
    rc.set_idle()
    assert run.styleSheet() == run_qss
    host.hide()


def test_sam_preview_button_disabled_style():
    """R-17: SAM's "Preview segmentation" (own :disabled rule, no background) renders #555."""
    from behav3d.napari import _run_controls as m

    host, rc, run, (preview,) = _controls("cellpose_sam", other_qss=(SAM_PREVIEW_QSS,))
    host.show()
    rc.set_running(run)
    _pump(20)
    assert not preview.isEnabled() and preview.toolTip() == m.BUSY_TIP
    assert _close(_rgb(preview), "#555555"), _rgb(preview)
    rc.set_idle()
    assert preview.styleSheet() == SAM_PREVIEW_QSS and preview.toolTip() == "original tooltip"
    host.hide()


def test_original_enabled_state_and_page_sheet_changes_are_kept():
    host, rc, run, (other,) = _controls()
    other.setEnabled(False)
    rc.set_running()
    other.setStyleSheet("QPushButton { background: #123456; }")  # the page restyles it mid-run
    rc.set_idle()
    assert not other.isEnabled(), "a button disabled before the run stays disabled"
    assert other.styleSheet() == "QPushButton { background: #123456; }"


def test_set_running_twice_restores_the_first_button():
    from behav3d.napari import _run_controls as m

    host, rc, run, (ct,) = _controls()
    rc.set_running(run)
    rc.set_running(ct)
    assert run.text() != m.STOP_TEXT and ct.text() == m.STOP_TEXT
    rc.set_idle()
    assert run.text() == "\u25b6 Run batch" and ct.text() == "\u25b6 Other 0"
    assert run.styleSheet() == APOC_RUN_QSS and ct.styleSheet() == CT_RUN_QSS


# ── Follow latest ────────────────────────────────────────────────────────────
def test_follow_hint_shortened_in_the_middle():
    """R-8 (D19): "Follow latest (<sample> running)", names over 24 characters shortened."""
    host, rc, run, _ = _controls()
    rc.set_running()
    rc.set_follow_hint("s3")
    assert rc.follow_box.text() == "Follow latest (s3 running)"
    assert "s3" in rc.follow_box.toolTip()
    long_name = "2026-12-01_ctrl_highdose_pos1"
    rc.set_follow_hint(long_name)
    text = rc.follow_box.text()
    assert text.startswith("Follow latest (") and text.endswith(" running)")
    inner = text[len("Follow latest ("):-len(" running)")]
    assert len(inner) == 24 and "\u2026" in inner
    assert inner.startswith(long_name[:12]) and inner.endswith(long_name[-11:])
    assert long_name in rc.follow_box.toolTip()
    rc.set_follow_hint(None)
    assert rc.follow_box.text() == "Follow latest"
    rc.set_follow_hint("x" * 24)
    assert rc.follow_box.text() == "Follow latest (" + "x" * 24 + " running)", "24 characters fit"
    rc.set_idle()
    assert rc.follow_box.text() == "Follow latest"


def test_follow_available_tooltip():
    """R-19: disabled with "No preview for <sample> (see log)"; back with the hint tooltip."""
    from behav3d.napari._run_controls import FOLLOW_TIP

    host, rc, run, _ = _controls()
    rc.set_running()
    rc.set_follow_available(False, "No preview for s1 (see log)")
    assert not rc.follow_box.isEnabled()
    assert rc.follow_box.toolTip() == "No preview for s1 (see log)"
    rc.set_follow_hint("s2")
    assert rc.follow_box.toolTip() == "No preview for s1 (see log)", "the reason wins while disabled"
    rc.set_follow_available(True)
    assert rc.follow_box.isEnabled() and "s2" in rc.follow_box.toolTip()
    rc.set_follow_hint(None)
    assert rc.follow_box.toolTip() == FOLLOW_TIP


def test_follow_shown_only_with_preview():
    host, rc, run, _ = _controls()
    rc.live_preview_box.setChecked(False)
    rc.set_running()
    assert rc.follow_box.isHidden(), "no preview, no Follow latest"
    rc.set_idle()
    rc.set_running(follow=True)
    assert not rc.follow_box.isHidden()
    rc.set_idle()
    rc.live_preview_box.setChecked(True)
    rc.set_running(follow=False)
    assert rc.follow_box.isHidden()


def test_focus_moves_to_follow_latest_and_space_does_not_stop():
    """R-24: a run started with Space on Run puts focus on Follow latest."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    host, rc, run, _ = _controls()
    run.clicked.connect(lambda *_: None if rc.is_busy() else rc.set_running(run))
    stops = []
    rc.stop_requested.connect(lambda: stops.append(1))
    host.show()
    host.activateWindow()
    _pump(30)
    run.setFocus()
    _pump(10)
    QTest.keyClick(run, Qt.Key_Space)
    _pump(50)
    assert rc.is_running()
    assert QApplication.focusWidget() is rc.follow_box, QApplication.focusWidget()
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Space)
    _pump(20)
    assert stops == [] and rc.is_running(), "the second Space toggles Follow latest, not Stop"
    assert not rc.follow_box.isChecked()
    rc.set_idle()
    host.hide()


def test_follow_row_in_an_action_panel_shows_and_hides():
    """R-7: the Follow latest row of an Apply panel shows during a run only, also when folded."""
    from qtpy.QtWidgets import QPushButton

    from behav3d.napari._run_controls import RunControls
    from behav3d.napari._segmentation import _ActionPanel

    _app()
    panel = _ActionPanel("Apply", "t7_test_apply")
    run = QPushButton("\u25b6 Run")
    run.setStyleSheet(APOC_RUN_QSS)
    rc = RunControls("convpaint", run, parent=panel)
    cb_row = panel.add_row(rc.live_preview_box)
    panel.add_row(run, main=True)
    frow = panel.add_row(rc.follow_box, main=True)
    panel.resize(380, 200)
    panel.show()
    _pump(20)
    assert frow.isHidden() and not cb_row.isHidden()
    rc.set_running()
    _pump(20)
    assert not frow.isHidden()
    panel.set_open(False, remember=False)
    _pump(20)
    assert not frow.isHidden(), "Follow latest stays visible when the panel is folded"
    assert cb_row.isHidden()
    rc.set_idle()
    _pump(20)
    assert frow.isHidden()
    panel.hide()


# ── ProgressBarRow ───────────────────────────────────────────────────────────
_HOSTS = []


def _row(width=None, parent=True):
    """A ProgressBarRow inside a tab-like (not shown) parent, as every tab embeds it;
    ``parent=False`` gives a top-level row (shown as its own window)."""
    from qtpy.QtWidgets import QVBoxLayout, QWidget

    from behav3d.napari._background_runner import ProgressBarRow

    _app()
    host = None
    if parent:
        host = QWidget()
        _HOSTS.append(host)
    row = ProgressBarRow(host)
    if host is not None:
        QVBoxLayout(host).addWidget(row)
    if width:
        row.setFixedWidth(width)
    return row


def test_progress_label_colour_and_rounded_percent():
    """R-18: label #9aa1aa; label % and bar % rounded the same way."""
    row = _row()
    assert "#9aa1aa" in row.lbl.styleSheet().lower()
    row.start("APOC segmentation\u2026")
    assert row.isVisible() or not row.isHidden()
    row.update(2, 3, "s1 (1/1) \u00b7 2/3 timepoints")
    pct = int(re.search(r"\u2014 (\d+)%", row.lbl.text()).group(1))
    assert pct == 67 == int(round(100 * row.bar.value() / row.bar.maximum()))
    assert row.bar.text() == "67%", row.bar.text()  # Qt alone would show 66%
    row.update(3, 12, "s1 (1/2) \u00b7 3/6 timepoints")
    assert row.lbl.text().startswith("s1 (1/2) \u00b7 3/6 timepoints \u2014 25%")
    assert (row.bar.value(), row.bar.maximum()) == (3, 12)


def test_progress_label_elided_with_full_text_tooltip():
    """R-18: at 380 px a long label ends with "…" and the tooltip holds the full text."""
    row = _row(380, parent=False)
    row.show()
    long = "2026-12-01_ctrl_highdose_pos1 (1/2) \u00b7 3/6 timepoints \u00b7 no preview (see log)"
    row.update(3, 12, long)
    _pump(30)
    assert row.lbl.text().endswith("\u2026"), row.lbl.text()
    assert row.lbl.toolTip().startswith(long + " \u2014 25%"), row.lbl.toolTip()
    assert row.bar.width() == 120 and row.lbl.width() > 140
    row.update(4, 12, "s1 \u00b7 4/6")
    _pump(10)
    assert row.lbl.text().startswith("s1 \u00b7 4/6 \u2014 33%") and row.lbl.toolTip() == ""
    # wider: the long text fits again, no tooltip
    row.setFixedWidth(1400)
    row.update(5, 12, long)
    _pump(30)
    assert row.lbl.text().startswith(long) and row.lbl.toolTip() == ""
    row.hide()


def test_hidden_row_keeps_the_full_text():
    row = _row()
    row.update(1, 4, "x" * 200)
    assert row.lbl.text().startswith("x" * 200), "never elided before it is laid out"


def test_backward_compatible_api():
    """Every page uses start / set_busy / update / finish as before."""
    row = _row()
    row.start("Running\u2026")
    assert not row.isHidden() and row.bar.maximum() == 0 and row.lbl.text() == "Running\u2026"
    row.update(1, 4)  # bare progress keeps the label's own text
    assert row.lbl.text().startswith("Running\u2026 \u2014 25%")
    row.update(2, 4)
    assert row.lbl.text().startswith("Running\u2026 \u2014 50%"), row.lbl.text()
    row.update(0, 0, "busy again")
    assert row.bar.maximum() == 0 and row.lbl.text() == "busy again"
    row.set_busy("Working")
    assert row.lbl.text() == "Working" and row.bar.maximum() == 0
    row.finish()
    assert row.isHidden() and row.lbl.text() == "" and row.bar.maximum() == 0
    assert row.outcome is None


def test_outcome_stopped_and_failed_and_reset():
    """R-22 (D18): grey Stopped / red Failed label stays after finish(), bar keeps its value;
    the next run resets it."""
    row = _row()
    row.start("APOC")
    row.update(4, 12, "s1 (1/2) \u00b7 4/6 timepoints")
    row.finish()  # BackgroundOperation's cleanup runs first
    assert row.isHidden()
    row.set_outcome("failed", "Failed at s2 t 3 \u2014 see log")
    assert not row.isHidden() and row.outcome == "failed"
    assert row.lbl.text() == "Failed at s2 t 3 \u2014 see log"
    assert "#ff6b6b" in row.lbl.styleSheet().lower()
    assert (row.bar.value(), row.bar.maximum()) == (4, 12) and row.bar.text() == "33%"
    row.start("APOC again")
    assert row.outcome is None and row.lbl.text() == "APOC again"
    assert "#9aa1aa" in row.lbl.styleSheet().lower() and row.bar.maximum() == 0

    row.update(4, 6, "s2")
    row.finish()
    row.set_outcome("stopped", "Stopped at s2 (4 of 6 timepoints) \u2014 see log")
    assert row.lbl.text() == "Stopped at s2 (4 of 6 timepoints) \u2014 see log"
    assert "#9aa1aa" in row.lbl.styleSheet().lower() and not row.isHidden()
    row.set_outcome(None)
    assert row.isHidden() and row.outcome is None
    with pytest.raises(ValueError):
        row.set_outcome("done", "x")


def test_outcome_without_progress_hides_the_bar():
    row = _row()
    row.start("Cellpose-SAM")
    row.finish()
    row.set_outcome("stopped", "Stopped at tcell \u00b7 s1 (0 of 20 timepoints) \u2014 see log")
    assert not row.isHidden() and row.bar.isHidden(), "no busy animation after the run"
    row.start("next")
    assert not row.bar.isHidden()


def test_outcome_shown_only_for_the_owning_page():
    """R-22: the shared row shows the outcome only while the page that ran is selected."""
    from qtpy.QtWidgets import QWidget

    apoc, convpaint = QWidget(), QWidget()
    row = _row()
    row.show_for(apoc)
    row.set_owner(apoc)
    row.start("run")
    row.show_for(convpaint)
    assert not row.isHidden(), "a running row is not hidden by a page switch"
    row.show_for(apoc)
    row.update(4, 6, "s2")
    row.finish()
    row.set_outcome("stopped", "Stopped at s2 (4 of 6 timepoints) \u2014 see log")
    assert not row.isHidden()
    row.show_for(convpaint)
    assert row.isHidden(), "hidden on another page"
    row.show_for(apoc)
    assert not row.isHidden(), "back on the run's page"
    # the user switched page during the run: the outcome arrives hidden
    row.show_for(convpaint)
    row.start("run 2")
    row.finish()
    row.set_outcome("failed", "Failed at s1 t 0 \u2014 see log")
    assert row.isHidden()
    row.show_for(apoc)
    assert not row.isHidden()
    # a run started from the other page takes the row over
    row.set_owner(convpaint)
    row.show_for(convpaint)
    row.start("ConvPaint")
    assert row.outcome is None and not row.isHidden()
