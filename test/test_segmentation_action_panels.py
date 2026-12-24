"""The pinned "Training" / "Apply" panels of the pixel-classifier pages.

The run buttons of APOC, ConvPaint and the Pixel Classifier sit in two panels
under each page's scroll area. Each panel folds to its main buttons; whether it
is open is remembered (in a per-test file, see conftest). The single preview
button runs the preview of the active tab (the tabs have no preview button of
their own).
"""
import numpy as np

from test_apoc_shared import _apoc_page  # noqa: E402


def _qapp():
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_apoc_page_puts_run_buttons_in_training_and_apply_panels(tmp_path, monkeypatch):
    _app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget

    # Training panel (session active): Save / Train / preview of the active tab.
    assert not page.training_panel.isHidden()
    for btn in (tw.save_labels_btn, tw.train_current_btn, tw.train_all_btn, tw.run_instance_current_btn):
        assert page.training_panel.isAncestorOf(btn)
    assert tw.run_instance_current_btn.text() == "Rerun instance segmentation"
    for tab in tw.tabs.values():
        if tab.run_instance_btn is not None:
            assert tab.run_instance_btn.isHidden()

    # Apply panel: one timepoint range and worker count for both run buttons.
    for w in (page.check_process_all, page.spin_workers, page.btn_run_segmentation,
              page._global_run_instance_btn):
        assert page.apply_panel.isAncestorOf(w)
    assert not page._global_run_instance_btn.isHidden()
    assert not hasattr(page, "check_limit_timerange_ct")

    # Without training data the Training panel is hidden; Apply stays.
    page._is_session_active = False
    page._update_training_controls_state()
    assert page.training_panel.isHidden()
    assert not page.apply_panel.isHidden()


def test_apoc_rerun_instance_segmentation_previews_the_active_tab(tmp_path, monkeypatch):
    _app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget
    ran = []
    for ct in ("tumor", "tcell"):
        monkeypatch.setattr(tw.tabs[ct], "_run_instance_callback", ran.append)

    tw.tab_widget.setCurrentWidget(tw.tabs["tcell"])
    tw.run_instance_current_btn.click()
    tw.tab_widget.setCurrentWidget(tw.tabs["tumor"])
    tw.run_instance_current_btn.click()
    assert ran == ["tcell", "tumor"]


def test_convpaint_rerun_preview_previews_the_active_tab(tmp_path):
    from napari.components import ViewerModel

    from behav3d.preprocessing.segmentation.convpaint_train import ConvPaintTrainingWidget

    app = _qapp()  # keep a reference: a collected QApplication aborts the widget build  # noqa: F841
    viewer = ViewerModel()
    tw = ConvPaintTrainingWidget(
        viewer=viewer, all_images=[np.zeros((2, 4, 16, 16), np.float32)],
        pixel_class_outdir=str(tmp_path), all_cell_types=["tumor", "tcell"], has_death=True,
        initial_params={}, unified_input_channels=["Channel 0", "Channel 1"],
        death_input_channels=["Channel 1"], show_device=False, external_log=lambda *_: None,
        external_action_buttons=True,
    )
    ran = []
    tw._run_instance_preview = ran.append

    # Every tab, the first one included, previews itself (cell types and Dead).
    for ct in ("tumor", "tcell", "dead"):
        tw.tab_widget.setCurrentWidget(tw.tabs[ct])
        tw._on_rerun_preview()
    assert ran == ["tumor", "tcell", "dead"]

    # The host places these buttons; the tabs show no preview button of their own.
    for btn in (tw.btn_train, tw.btn_rerun_preview, tw.btn_save_labels):
        assert not tw.isAncestorOf(btn)
    for tab in tw.tabs.values():
        assert tab.btn_preview.isHidden()


def _visible_in_panel(panel, widget):
    """Shown inside *panel* (ignores whether the panel itself is on screen)."""
    w = widget
    while w is not None and w is not panel:
        if w.isHidden():
            return False
        w = w.parentWidget()
    return w is panel


def test_folded_panels_keep_only_their_main_buttons(tmp_path, monkeypatch):
    _app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget

    page.training_panel.set_open(False)
    page.apply_panel.set_open(False)
    shown = [tw.save_labels_btn, tw.train_all_btn, page.btn_run_segmentation, page.btn_queue_apoc_segment]
    tucked = [tw.train_current_btn, tw.run_instance_current_btn, page.check_process_all,
              page._global_run_instance_btn]
    for w in shown:
        assert _visible_in_panel(page.training_panel, w) or _visible_in_panel(page.apply_panel, w)
    for w in tucked:
        assert not _visible_in_panel(page.training_panel, w)
        assert not _visible_in_panel(page.apply_panel, w)
    assert page.training_panel._summary.text() == "+2 more"

    page.training_panel.set_open(True)
    page.apply_panel.set_open(True)
    for w in shown + tucked:
        assert _visible_in_panel(page.training_panel, w) or _visible_in_panel(page.apply_panel, w)


def test_panel_open_state_is_remembered(tmp_path, monkeypatch):
    from behav3d.napari._segmentation import _ActionPanel

    app = _qapp()  # keep a reference (see above)  # noqa: F841
    first = _ActionPanel("Apply", "test_apply", default_open=False)
    assert not first.is_open()
    first.set_open(True)
    assert _ActionPanel("Apply", "test_apply", default_open=False).is_open()


def test_apply_summary_shows_timepoints_and_workers(tmp_path, monkeypatch):
    _app, page = _apoc_page(tmp_path, monkeypatch)
    page.spin_workers.setValue(1)
    page.check_process_all.setChecked(True)
    assert page.apply_panel._summary.text() == "all timepoints · 1 worker · preview"

    page.run_controls.live_preview_box.setChecked(False)
    assert page.apply_panel._summary.text() == "all timepoints · 1 worker"
    page.check_process_all.setChecked(False)
    page.spin_t_start.setValue(5)
    page.spin_t_end.setValue(9)
    assert page.apply_panel._summary.text() == "timepoints 5–9 · 1 worker"
    assert "f0ad4e" not in page.apply_panel._summary.styleSheet()
    page.spin_t_start.setValue(12)  # start after end: shown as a warning
    assert "f0ad4e" in page.apply_panel._summary.styleSheet()
    page.run_controls.live_preview_box.setChecked(True)  # the warning stays with the suffix
    assert page.apply_panel._summary.text() == "timepoints 12–9 · 1 worker · preview"
    assert "f0ad4e" in page.apply_panel._summary.styleSheet()


def test_pixel_classifier_apply_panel_and_hidden_training_buttons(tmp_path):
    import types

    import pandas as pd
    from napari.components import ViewerModel

    from behav3d.napari._segmentation import PixelClassifierWidget

    app = _qapp()  # noqa: F841
    loader = types.SimpleNamespace(
        metadata=pd.DataFrame({"or_tumor_line_condition": ["a"], "im_tcell_line_condition": ["b"]}),
        output_dir=str(tmp_path), behav3d_parameters={"pixel_classifier": {}},
    )
    page = PixelClassifierWidget(ViewerModel(), loader, log_callback=lambda *_: None)
    panel = page.apply_panel
    panel.set_open(True)

    # Workers sits next to "Process ALL timepoints"; the range shows only when that is unticked.
    assert panel.isAncestorOf(page.spin_workers)
    assert page.check_process_all.text() == "Process ALL timepoints"
    page.check_process_all.setChecked(True)
    assert not _visible_in_panel(panel, page.spin_t_start)
    page.check_process_all.setChecked(False)
    assert _visible_in_panel(panel, page.spin_t_start)

    # Before training data is loaded the Save / Clear / Train rows stay hidden, even when open.
    page.training_panel.set_open(True)
    for btn in (page.btn_save_labels, page.btn_train_update):
        assert not _visible_in_panel(page.training_panel, btn)
    page.btn_save_labels.setVisible(True)
    assert _visible_in_panel(page.training_panel, page.btn_save_labels)


def test_panel_rows_stack_buttons_that_do_not_fit():
    from qtpy.QtWidgets import QBoxLayout, QPushButton

    from behav3d.napari._segmentation import _ActionPanel

    app = _qapp()  # keep a reference (see above)  # noqa: F841
    panel = _ActionPanel("Training", "test_training")
    row = panel.add_row(QPushButton("A rather long button label"), QPushButton("Another long label"))
    panel.resize(600, 200)  # never shown: no top-level window in the test run
    row.resize(600, 40)
    row._adapt()
    assert row._lay.direction() == QBoxLayout.LeftToRight
    row.resize(120, 40)
    row._adapt()
    assert row._lay.direction() == QBoxLayout.TopToBottom
    assert row.minimumSizeHint().width() < 300  # the row may get narrower than its buttons side by side


def test_apoc_training_status_sits_in_the_training_panel(tmp_path, monkeypatch):
    """The save/train status line lives in the Training panel, shows only when it has
    text, and a fresh training-data load starts it empty (no leftover "Saving …")."""
    _app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget
    status = tw.status_label
    assert page.training_panel.isAncestorOf(status)
    assert status.isHidden()

    status.setText("Saving death labels…")
    assert not status.isHidden() and status.toolTip() == "Saving death labels…"
    page.training_panel.set_open(False)  # the status stays visible when folded
    assert not status.parentWidget().isHidden()

    status.setText("")
    assert status.isHidden()


def test_convpaint_training_status_shows_save_progress(tmp_path):
    from napari.components import ViewerModel

    from behav3d.preprocessing.segmentation.convpaint_train import ConvPaintTrainingWidget

    app = _qapp()  # noqa: F841
    tw = ConvPaintTrainingWidget(
        viewer=ViewerModel(), all_images=[np.zeros((2, 4, 16, 16), np.float32)],
        pixel_class_outdir=str(tmp_path), all_cell_types=["tumor"], has_death=False,
        initial_params={}, unified_input_channels=["Channel 0", "Channel 1"],
        death_input_channels=[], show_device=False, external_log=lambda *_: None,
        external_action_buttons=True,
    )
    assert tw.status_label.isHidden()
    tw._bg.progress.emit(1, 2, "Saving tumor labels…")
    app.processEvents()
    assert tw.status_label.text() == "Saving tumor labels…"


# ── Live preview: "Show live preview", Run ↔ Stop and "Follow latest" (R-1, R-7, R-17) ──
def _loader(tmp_path, **params):
    import types

    import pandas as pd

    return types.SimpleNamespace(
        metadata=pd.DataFrame({"sample_name": ["s1"], "or_tumor_line_condition": ["a"],
                               "im_tcell_line_condition": ["b"]}),
        output_dir=str(tmp_path), behav3d_parameters=dict(params),
    )


def _patch_sam_env(monkeypatch):
    """A 'ready' Cellpose-SAM environment without probing the real sidecar."""
    import sys

    import behav3d.preprocessing.segmentation.cpsam_env as cpe
    from behav3d.napari import _segmentation as seg

    ready = {"available": True, "python": sys.executable, "cellpose_version": "4",
             "torch_version": "2", "gpus": [], "error": None}
    monkeypatch.setattr(cpe, "cpsam_env_status", lambda *a, **k: dict(ready))
    monkeypatch.setattr(seg, "cpsam_env_status_safe", lambda *a, **k: dict(ready))


_KEEP_APP = []


def _page(key, tmp_path, monkeypatch):
    from napari.components import ViewerModel

    from behav3d.napari import _segmentation as seg

    _KEEP_APP[:] = [_qapp()]  # a collected QApplication deletes every widget with it
    if key == "apoc":
        return _apoc_page(tmp_path, monkeypatch)[1]
    if key == "convpaint":
        return seg.ConvPaintWidget(ViewerModel(), _loader(tmp_path, convpaint={}), log_callback=lambda *_: None)
    if key == "pixel_classifier":
        return seg.PixelClassifierWidget(ViewerModel(), _loader(tmp_path, pixel_classifier={}),
                                         log_callback=lambda *_: None)
    _patch_sam_env(monkeypatch)
    return seg.CellposeSAMWidget(ViewerModel(), _loader(tmp_path, cellpose_sam={}), log_callback=lambda *_: None)


_PAGE_KEYS = ("apoc", "convpaint", "pixel_classifier", "cellpose_sam")


def _row_of(panel, widget):
    while widget is not None and widget.parentWidget() is not panel:
        widget = widget.parentWidget()
    return widget


def _run_button(page):
    return page.btn_run if hasattr(page, "btn_run") else page.btn_run_segmentation


def test_every_apply_panel_has_the_live_preview_controls(tmp_path, monkeypatch):
    """R-1: "Show live preview" (ticked) sits under the timepoint rows; "Follow latest" is the
    panel's last row and hidden while no run goes; the header ends " · preview"."""
    from behav3d.napari._run_controls import RunControls

    for key in _PAGE_KEYS:
        page = _page(key, tmp_path / key, monkeypatch)
        rc, panel = page.run_controls, page.apply_panel
        assert isinstance(rc, RunControls) and rc.page_key == key
        assert rc.run_button is _run_button(page)
        assert page.live_session is None
        panel.set_open(True, remember=False)
        lay = panel.layout()
        box_row = _row_of(panel, rc.live_preview_box)
        follow_row = _row_of(panel, rc.follow_box)
        assert rc.live_preview_box.isChecked(), key
        assert _visible_in_panel(panel, rc.live_preview_box), key
        assert not box_row.main and follow_row.main, key
        assert lay.indexOf(follow_row) == lay.count() - 1, f"{key}: Follow latest is the last row"
        assert lay.indexOf(box_row) < lay.indexOf(_row_of(panel, _run_button(page))), key
        if key != "cellpose_sam":
            assert lay.indexOf(box_row) > lay.indexOf(_row_of(panel, page.spin_t_start)), key
        assert not _visible_in_panel(panel, rc.follow_box), f"{key}: hidden while idle"

        summary = panel._summary.text()
        if key == "cellpose_sam":
            assert summary == "live preview"
        else:
            assert summary.endswith(" · preview"), summary
        rc.live_preview_box.setChecked(False)
        assert not panel._summary.text().endswith("preview"), key
        rc.live_preview_box.setChecked(True)


def test_follow_latest_shows_under_the_last_run_button_also_when_folded(tmp_path, monkeypatch):
    """R-7: during a run "Follow latest" shows (also with the panel folded); "Show live preview"
    folds away with the other settings (the header says "· preview")."""
    for key in _PAGE_KEYS:
        page = _page(key, tmp_path / key, monkeypatch)
        rc, panel = page.run_controls, page.apply_panel
        panel.set_open(False, remember=False)
        rc.set_running()
        assert _visible_in_panel(panel, rc.follow_box), f"{key}: visible while folded"
        assert _visible_in_panel(panel, rc.run_button), key
        assert not _visible_in_panel(panel, rc.live_preview_box), key
        assert panel._summary.text().endswith("preview"), key
        panel.set_open(True, remember=False)
        assert _visible_in_panel(panel, rc.follow_box), key
        rc.set_idle()
        assert not _visible_in_panel(panel, rc.follow_box), f"{key}: hidden after the run"
        assert not _row_of(panel, rc.follow_box).isVisibleTo(panel), f"{key}: no empty row left"


def test_other_run_buttons_are_locked_during_a_run(tmp_path, monkeypatch):
    """R-17 (wiring): APOC's "Run <CellType> Segmentation" and SAM's "👁 Preview segmentation"
    are the page's other Run buttons; +🛒 stays enabled."""
    from behav3d.napari._run_controls import BUSY_TIP

    for key, other, queue in (("apoc", "_global_run_instance_btn", "btn_queue_apoc_segment"),
                              ("cellpose_sam", "btn_preview", "btn_queue_cellpose_sam")):
        page = _page(key, tmp_path / key, monkeypatch)
        rc, btn = page.run_controls, getattr(page, other)
        assert rc.other_run_buttons == (btn,)
        btn.setEnabled(True)
        tip = btn.toolTip()
        rc.set_running()
        assert not btn.isEnabled() and btn.toolTip() == BUSY_TIP, key
        assert getattr(page, queue).isEnabled(), key
        rc.set_idle()
        assert btn.isEnabled() and btn.toolTip() == tip, key


def test_cellpose_sam_run_sits_in_a_pinned_apply_panel(tmp_path, monkeypatch):
    """D16: Run, +🛒, "Show live preview" and "Follow latest" are in a pinned, foldable
    Apply panel outside the settings' scroll area; folded, the Run row stays."""
    from qtpy.QtWidgets import QScrollArea

    page = _page("cellpose_sam", tmp_path, monkeypatch)
    panel = page.apply_panel
    for w in (page.btn_run, page.btn_queue_cellpose_sam, page.run_controls.live_preview_box,
              page.run_controls.follow_box):
        assert panel.isAncestorOf(w)
    assert not any(s.isAncestorOf(panel) for s in page.findChildren(QScrollArea))
    assert not any(s.isAncestorOf(page.btn_run) for s in page.findChildren(QScrollArea))
    assert any(s.isAncestorOf(page.btn_preview) for s in page.findChildren(QScrollArea))
    panel.set_open(False, remember=False)
    assert _visible_in_panel(panel, page.btn_run)
    assert panel._summary.text() == "live preview"


def test_queue_params_carry_live_preview(tmp_path, monkeypatch):
    """Interface 8: get_queue_params() has "live_preview", the checkbox's state."""
    for key in _PAGE_KEYS:
        page = _page(key, tmp_path / key, monkeypatch)
        if key == "convpaint":  # avoid the torch device probe of the full snapshot
            monkeypatch.setattr(page, "_ensure_torch_devices", lambda: None)
            monkeypatch.setattr(page, "_selected_device", lambda: "cpu")
        assert page.get_queue_params()["live_preview"] is True, key
        page.run_controls.live_preview_box.setChecked(False)
        assert page.get_queue_params()["live_preview"] is False, key
