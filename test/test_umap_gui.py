"""Diagnostic section: UMAP settings mirrored from Advanced Configuration, and the
"Calculate UMAP only" button.

Runs under pytest or standalone (needs the behav3d conda env with qtpy). Same
QApplication pattern as the other widget tests.
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_APP = None
CT = "tcells"


def _app():
    global _APP
    from qtpy.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _tab(out_dir):
    # _analysis must load first: it and _single_cell import each other.
    import behav3d.napari._analysis  # noqa: F401
    from behav3d.napari._single_cell import TrackClassificationSubTab
    loader = SimpleNamespace(output_dir=str(out_dir), behav3d_parameters={}, metadata=None)
    return TrackClassificationSubTab(viewer=None, metadata_loader=loader, cell_type_getter=lambda: CT)


def _model_file(out_dir):
    path = Path(out_dir) / "analysis" / CT / "behavioral_trajectories" / f"BEHAV3D_{CT}_behavioral_trajectories.h5ad"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_diagnostic_umap_settings_follow_advanced_configuration_and_back():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab.spin_dtw_umap_neighbors.setValue(30)
        tab.spin_dtw_umap_spread.setValue(2.0)
        tab.spin_dtw_umap_min_dist.setValue(0.4)
        assert tab.spin_diag_umap_neighbors.value() == 30
        assert tab.spin_diag_umap_spread.value() == 2.0
        assert abs(tab.spin_diag_umap_min_dist.value() - 0.4) < 1e-9

        tab.spin_diag_umap_neighbors.setValue(8)
        tab.spin_diag_umap_spread.setValue(1.5)
        tab.spin_diag_umap_min_dist.setValue(0.2)
        assert tab.spin_dtw_umap_neighbors.value() == 8
        assert tab.spin_dtw_umap_spread.value() == 1.5
        assert abs(tab.spin_dtw_umap_min_dist.value() - 0.2) < 1e-9
        assert tab._dtw_umap_params() == {
            "umap_n_neighbors": 8, "umap_min_dist": 0.2, "umap_spread": 1.5,
        }


def test_diagnostic_min_dist_cannot_exceed_spread_and_stays_in_step():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab.spin_diag_umap_spread.setValue(2.0)
        tab.spin_diag_umap_min_dist.setValue(1.5)
        tab.spin_diag_umap_spread.setValue(0.5)
        assert tab.spin_diag_umap_min_dist.value() <= 0.5
        assert tab.spin_dtw_umap_min_dist.value() == tab.spin_diag_umap_min_dist.value()
        assert tab.spin_dtw_umap_spread.value() == 0.5


def test_umap_only_button_needs_the_saved_trajectory_model():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab._refresh_buttons()
        assert not tab.btn_umap_only.isEnabled()
        _model_file(tmp)
        tab._refresh_buttons()
        assert tab.btn_umap_only.isEnabled()


def test_umap_controls_are_replaced_by_a_note_for_the_original_method_and_hidden_for_bouts():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab._apply_clustering_family_mode("state_based")
        assert not tab._diag_umap_frame.isHidden()
        assert not tab.btn_umap_only.isHidden()
        assert tab._diag_umap_legacy_note.isHidden()

        tab.combo_clustering_family.blockSignals(True)
        tab.combo_clustering_family.setCurrentIndex(tab.combo_clustering_family.findData("feature_based"))
        tab.combo_clustering_family.blockSignals(False)
        tab.chk_run_legacy_behav3d.blockSignals(True)
        tab.chk_run_legacy_behav3d.setChecked(True)
        tab.chk_run_legacy_behav3d.blockSignals(False)
        tab._apply_clustering_family_mode("feature_based")
        assert tab._diag_umap_frame.isHidden()
        assert tab.btn_umap_only.isHidden()
        assert not tab._diag_umap_legacy_note.isHidden()

        tab.chk_run_legacy_behav3d.blockSignals(True)
        tab.chk_run_legacy_behav3d.setChecked(False)
        tab.chk_run_legacy_behav3d.blockSignals(False)
        tab._apply_clustering_family_mode("feature_based")
        assert not tab._diag_umap_frame.isHidden()
        assert not tab.btn_umap_only.isHidden()
        assert tab._diag_umap_legacy_note.isHidden()


def test_umap_only_click_runs_in_the_background_with_the_current_settings():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab._track_adata = object()
        tab.spin_diag_umap_neighbors.setValue(11)
        tab.spin_diag_umap_spread.setValue(1.5)
        tab.spin_diag_umap_min_dist.setValue(0.25)
        tab.spin_seed.setValue(77)
        captured = {}
        tab._bg = SimpleNamespace(run=lambda **kw: captured.update(kw), is_running=lambda: False)
        with mock.patch(
            "behav3d.analysis.behavior.track.state_dtw.save_dtaidistance_umap_only",
            return_value={"umap_pdf": "p.pdf"},
        ) as backend:
            tab._on_umap_only()
            assert captured["fn"] is not None and backend.call_count == 0  # nothing ran on the GUI thread
            captured["fn"]()
        kwargs = backend.call_args.kwargs
        assert kwargs["umap_n_neighbors"] == 11
        assert kwargs["umap_min_dist"] == 0.25
        assert kwargs["umap_spread"] == 1.5
        assert kwargs["random_state"] == 77
        assert backend.call_args.args[0] is tab._track_adata
        assert tab.btn_umap_only in captured["buttons"]


def test_umap_only_click_without_a_loaded_model_asks_to_run_clustering_first():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab._track_adata = None
        captured = {}
        tab._bg = SimpleNamespace(run=lambda **kw: captured.update(kw), is_running=lambda: False)
        with mock.patch("behav3d.napari._single_cell.QMessageBox.warning") as warn:
            tab._on_umap_only()
        assert warn.call_count == 1
        assert captured == {}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)


def _umap_pdf(out_dir, name="dtaidistance_umap_plots.pdf"):
    from behav3d.analysis.behavior.track.utils import _peek_track_outfolder
    clustering = Path(_peek_track_outfolder(Path(out_dir), CT)) / "clustering"
    clustering.mkdir(parents=True, exist_ok=True)
    path = clustering / name
    path.write_bytes(b"%PDF")
    return path


def test_view_umap_button_follows_the_umap_pdf_not_other_diagnostics_pdfs():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab._update_view_buttons()
        assert not tab.btn_view_umap.isEnabled()

        _umap_pdf(tmp, "dtaidistance_clustering_diagnostics.pdf")
        tab._update_view_buttons()
        assert tab.btn_view_diagnostics.isEnabled()
        assert not tab.btn_view_umap.isEnabled()

        _umap_pdf(tmp)
        tab._update_view_buttons()
        assert tab.btn_view_umap.isEnabled()


def test_view_umap_button_opens_the_umap_pdf():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        _umap_pdf(tmp, "dtaidistance_clustering_diagnostics.pdf")
        umap = _umap_pdf(tmp)
        with mock.patch.object(tab, "_open_result") as opened:
            tab._on_view("track_umap")
        opened.assert_called_once_with(umap)


def test_view_umap_button_hides_with_the_umap_only_button():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _tab(tmp)
        tab._apply_clustering_family_mode("state_based")
        assert not tab.btn_view_umap.isHidden()
        tab.combo_clustering_family.blockSignals(True)
        tab.combo_clustering_family.setCurrentIndex(tab.combo_clustering_family.findData("feature_based"))
        tab.combo_clustering_family.blockSignals(False)
        tab.chk_run_legacy_behav3d.blockSignals(True)
        tab.chk_run_legacy_behav3d.setChecked(True)
        tab.chk_run_legacy_behav3d.blockSignals(False)
        tab._apply_clustering_family_mode("feature_based")
        assert tab.btn_view_umap.isHidden()
