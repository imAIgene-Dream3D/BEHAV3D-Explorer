"""Combining clusters in the three rename menus (intrinsic, full, track).

Runs under pytest or standalone (behav3d conda env with qtpy).
"""
import tempfile
from pathlib import Path
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd

_APP = None
RED = "#ff0000"
MODES = ("intrinsic", "full", "track")


def _app():
    global _APP
    from qtpy.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _model(mode, method="x"):
    from behav3d.core.state_columns import FULL_STATE_COL, INTRINSIC_STATE_COL

    col = {"track": "ClusterID", "intrinsic": INTRINSIC_STATE_COL, "full": FULL_STATE_COL}[mode]
    labels = ["0", "0", "1", "1", "2", "2"]
    obs = pd.DataFrame({col: pd.Categorical(labels)}, index=[f"t{i}" for i in range(6)])
    positions = np.array([0.0, 1.0, 2.0, 4.0, 20.0, 21.0])
    adata = ad.AnnData(X=np.abs(positions[:, None] - positions[None, :]), obs=obs)
    if mode == "track":
        from behav3d.analysis.behavior.track.dtw import _add_cluster_medoids

        adata.obs[f"{col}_raw"] = pd.Categorical(labels)
        adata.uns["dtai_trajectory_clustering"] = {"cluster_key": col, "method": method}
        _add_cluster_medoids(adata, adata.X, cluster_key=col)
    return adata, col


def _dialog(mode="track", path=None, method="x"):
    _app()
    import behav3d.napari._analysis  # noqa: F401  (_analysis and _single_cell import each other)
    from behav3d.napari._rename_dialog import RenameClusterDialog

    adata, col = _model(mode, method)
    return RenameClusterDialog(mode=mode, model_adata=adata, adata_path=path), col


def _swatch(button):
    from behav3d.napari._rename_combine_bar import swatch_color

    return swatch_color(button)


def _color(dlg, name):
    return _swatch(dlg._color_buttons[name])


def _tick(dlg, *names):
    for name in names:
        dlg._select_checks[name].setChecked(True)


def _combine(dlg, target, *names):
    _tick(dlg, *names)
    dlg._combine_bar.name_edit.setText(target)
    dlg._combine_bar.combine_button.click()


def _type_name(dlg, row, text):
    dlg._name_edits[row].setText(text)
    dlg._name_edits[row].editingFinished.emit()


def _pick(button, color, module):
    from qtpy.QtGui import QColor

    with mock.patch(f"behav3d.napari.{module}.QColorDialog.getColor", return_value=QColor(color)):
        button.click()


def _ticked(dlg):
    return [name for name, chk in dlg._select_checks.items() if chk.isChecked()]


def _medoids(adata, col):
    return adata.obs.loc[adata.obs[f"{col}_medoid"].astype(bool), col].astype(str).tolist()


def test_every_mode_offers_checkboxes_and_the_combine_bar():
    for mode in MODES:
        dlg, _ = _dialog(mode)
        assert sorted(dlg._select_checks) == ["0", "1", "2"], mode
        assert not dlg._combine_bar.color_button.isEnabled(), mode
        assert not dlg._combine_bar.deselect_button.isEnabled(), mode


def test_default_combine_color_follows_tick_order():
    dlg, _ = _dialog()
    button = dlg._combine_bar.color_button
    _tick(dlg, "2", "0")
    assert _swatch(button) == _color(dlg, "2")
    dlg._select_checks["2"].setChecked(False)
    assert _swatch(button) == _color(dlg, "0")


def test_picked_combine_color_wins_and_survives_selection_changes():
    dlg, _ = _dialog()
    bar = dlg._combine_bar
    _tick(dlg, "0")
    _pick(bar.color_button, RED, "_rename_combine_bar")
    _tick(dlg, "1")
    assert _swatch(bar.color_button) == RED
    bar.name_edit.setText("Fast")
    bar.combine_button.click()
    assert _color(dlg, "0") == _color(dlg, "1") == RED


def test_deselect_all_unticks_without_touching_names_or_colors():
    dlg, _ = _dialog()
    before = _color(dlg, "1")
    _tick(dlg, "0", "1")
    _pick(dlg._combine_bar.color_button, RED, "_rename_combine_bar")
    dlg._combine_bar.deselect_button.click()
    assert _ticked(dlg) == []
    assert _color(dlg, "1") == before
    assert dlg._name_edits["1"].text() == "1"
    _tick(dlg, "2")
    assert _swatch(dlg._combine_bar.color_button) == _color(dlg, "2")


def test_combine_unticks_so_the_next_selection_starts_fresh():
    dlg, _ = _dialog()
    _combine(dlg, "Fast", "0", "1")
    assert _ticked(dlg) == []
    assert dlg._combine_bar.name_edit.text() == ""


def test_enter_in_the_combine_name_combines_instead_of_saving():
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    dlg, _ = _dialog()
    dlg.setAttribute(Qt.WA_DontShowOnScreen, True)
    dlg.show()  # the dialog only has a default (Save) button once shown
    saved = []
    dlg.clusters_renamed.connect(saved.append)
    _tick(dlg, "0", "1")
    dlg._combine_bar.name_edit.setText("Fast")
    QTest.keyClick(dlg._combine_bar.name_edit, Qt.Key_Return)
    assert saved == []
    assert [e.text() for e in dlg._name_edits.values()] == ["Fast", "Fast", "2"]
    dlg.close()


def test_combine_and_save_gives_one_cluster_with_the_chosen_color():
    from behav3d.analysis.behavior.state.utils import _get_classification_state_colors

    for mode in MODES:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.h5ad"
            dlg, col = _dialog(mode, path)
            _tick(dlg, "0", "1")
            _pick(dlg._combine_bar.color_button, RED, "_rename_combine_bar")
            dlg._combine_bar.name_edit.setText("Fast")
            dlg._combine_bar.combine_button.click()
            dlg._on_save()
            for adata in (dlg._adata, ad.read_h5ad(path)):
                assert list(adata.obs[col].astype(str)) == ["Fast"] * 4 + ["2", "2"], mode
                assert _get_classification_state_colors(adata, col)["Fast"].lower() == RED, mode


def test_recoloring_one_row_of_a_group_recolors_the_group_only():
    dlg, _ = _dialog()
    other = _color(dlg, "2")
    _combine(dlg, "Fast", "0", "1")
    _pick(dlg._color_buttons["1"], RED, "_rename_dialog")
    assert _color(dlg, "0") == _color(dlg, "1") == RED
    assert _color(dlg, "2") == other


def test_typing_an_existing_name_adopts_that_groups_color():
    dlg, _ = _dialog()
    _combine(dlg, "Fast", "0", "1")
    _type_name(dlg, "2", "Fast")
    assert _color(dlg, "2") == _color(dlg, "0")


def test_renaming_a_row_out_of_a_group_restores_its_previous_color():
    dlg, _ = _dialog()
    previous = _color(dlg, "1")
    _combine(dlg, "Fast", "0", "1")
    combined = _color(dlg, "0")
    _type_name(dlg, "1", "Slow")
    assert _color(dlg, "1") == previous
    assert _color(dlg, "0") == combined
    _pick(dlg._color_buttons["0"], RED, "_rename_dialog")
    assert _color(dlg, "1") == previous
    _type_name(dlg, "1", "Fast")
    assert _color(dlg, "1") == RED


def test_the_last_member_of_a_group_keeps_its_color_when_renamed():
    dlg, _ = _dialog()
    _combine(dlg, "Fast", "0", "1")
    combined = _color(dlg, "0")
    _type_name(dlg, "1", "Slow")
    _type_name(dlg, "0", "Quick")
    assert _color(dlg, "0") == combined


def test_leaving_a_name_field_unchanged_does_not_touch_colors():
    dlg, _ = _dialog()
    before = _color(dlg, "0")
    dlg._name_edits["0"].editingFinished.emit()
    assert _color(dlg, "0") == before


def test_track_merge_keeps_one_medoid_per_cluster_and_reset_restores_them():
    dlg, col = _dialog()
    _combine(dlg, "Fast", "0", "1")
    dlg._on_save()
    assert sorted(_medoids(dlg._adata, col)) == ["2", "Fast"]
    dlg._apply_reset()
    assert sorted(_medoids(dlg._adata, col)) == ["0", "1", "2"]


def test_bouts_models_are_not_given_distance_based_medoids():
    dlg, col = _dialog(method="bouts_feature_clustering")
    before = dlg._adata.obs[f"{col}_medoid"].tolist()
    _combine(dlg, "Fast", "0", "1")
    dlg._on_save()
    assert dlg._adata.obs[f"{col}_medoid"].tolist() == before


if __name__ == "__main__":
    import sys

    failed = 0
    for name, test in list(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            test()
            print(f"PASS {name}")
        except Exception as exc:  # report every test, not just the first failure
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failed else 0)
