"""The pinned "Training" / "Apply" panels of the pixel-classifier pages.

The run buttons of APOC, ConvPaint and the Pixel Classifier sit in two panels
under each page's scroll area. The single preview button there runs the
preview of the active tab (the tabs have no preview button of their own).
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
