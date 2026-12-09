"""Renaming clusters must not freeze the app or write the model twice.

The dialog keeps the quick in-memory relabel on the GUI thread but can hand the
slow disk write to a background job; the owner then chains the report refresh
after that job and skips the second model write.

Runs under pytest or standalone (behav3d conda env with qtpy).
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd

_APP = None
CT = "tcells"


def _app():
    global _APP
    from qtpy.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _track_model():
    n = 6
    obs = pd.DataFrame(
        {"ClusterID": pd.Categorical(["0", "0", "1", "1", "2", "2"])},
        index=[f"t{i}" for i in range(n)],
    )
    adata = ad.AnnData(X=np.zeros((n, n)), obs=obs)
    adata.uns["dtai_trajectory_clustering"] = {"cluster_key": "ClusterID", "method": "x"}
    return adata


def _dialog(path, **kwargs):
    import behav3d.napari._analysis  # noqa: F401  (_analysis and _single_cell import each other)
    from behav3d.napari._rename_dialog import RenameClusterDialog
    return RenameClusterDialog(mode="track", model_adata=_track_model(), adata_path=path, **kwargs)


def test_rename_dialog_writes_immediately_by_default():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.h5ad"
        dlg = _dialog(path)
        dlg._name_edits["0"].setText("Fast")
        dlg._on_save()
        assert path.exists()
        assert list(dlg._adata.obs["ClusterID"].astype(str)) == ["Fast", "Fast", "1", "1", "2", "2"]


def test_deferred_rename_relabels_in_memory_but_leaves_the_write_for_later():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.h5ad"
        dlg = _dialog(path, defer_persist=True)
        dlg._name_edits["0"].setText("Fast")
        dlg._on_save()
        assert not path.exists()
        assert dlg.persist_pending is True
        assert list(dlg._adata.obs["ClusterID"].astype(str)) == ["Fast", "Fast", "1", "1", "2", "2"]

        dlg.persist()
        assert path.exists()
        assert dlg.persist_pending is False
        assert path.with_suffix(".csv").exists() or any(Path(tmp).glob("*.csv"))


def test_deferred_persist_writes_the_file_exactly_once():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.h5ad"
        dlg = _dialog(path, defer_persist=True)
        dlg._name_edits["1"].setText("Slow")
        with mock.patch("anndata.AnnData.write_h5ad", autospec=True) as write:
            dlg._on_save()
            assert write.call_count == 0
            dlg.persist()
            dlg.persist()  # nothing pending any more
        assert write.call_count == 1


def test_deferred_reset_also_waits_for_the_background_write():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.h5ad"
        dlg = _dialog(path, defer_persist=True)
        dlg._adata.obs["ClusterID_raw"] = dlg._adata.obs["ClusterID"].astype(str).to_numpy()
        dlg._name_edits["0"].setText("Fast")
        dlg._on_save()
        dlg._apply_reset()
        assert not path.exists()
        assert dlg.persist_pending is True
        assert list(dlg._adata.obs["ClusterID"].astype(str)) == ["0", "0", "1", "1", "2", "2"]


# ── The Track tab: save in the background, then refresh the reports ─────────

class _Signal:
    def connect(self, fn):
        self.fn = fn


class _FakeDialog:
    instances = []

    def __init__(self, mode, model_adata, adata_path=None, parent=None, defer_persist=False):
        self.defer_persist = defer_persist
        self.persist_pending = bool(defer_persist)
        self.persist_calls = 0
        self.clusters_renamed = _Signal()
        _FakeDialog.instances.append(self)

    def exec_(self):
        from qtpy.QtWidgets import QDialog
        return QDialog.Accepted

    def persist(self):
        self.persist_calls += 1
        self.persist_pending = False


def _track_tab(out_dir):
    import behav3d.napari._analysis  # noqa: F401
    from behav3d.napari._single_cell import TrackClassificationSubTab
    loader = SimpleNamespace(output_dir=str(out_dir), behav3d_parameters={}, metadata=None)
    return TrackClassificationSubTab(viewer=None, metadata_loader=loader, cell_type_getter=lambda: CT)


def _model_file(out_dir):
    path = Path(out_dir) / "analysis" / CT / "behavioral_trajectories" / f"BEHAV3D_{CT}_behavioral_trajectories.h5ad"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_track_rename_saves_in_the_background_then_refreshes_reports():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _track_tab(tmp)
        model_path = _model_file(tmp)
        tab._track_adata = _track_model()
        runs = []
        tab._bg = SimpleNamespace(run=lambda **kw: runs.append(kw), is_running=lambda: False)
        _FakeDialog.instances.clear()
        with mock.patch("behav3d.napari._single_cell.RenameClusterDialog", _FakeDialog), mock.patch.object(
            tab, "_regenerate_track_reports_after_rename"
        ) as regenerate:
            tab._on_rename_track()
            dlg = _FakeDialog.instances[0]
            assert dlg.defer_persist is True
            assert dlg.persist_calls == 0, "the write must not run on the GUI thread"
            assert len(runs) == 1 and runs[0]["fn"] == dlg.persist
            assert regenerate.call_count == 0, "reports are refreshed only after the save"

            model_path.write_bytes(b"xx")  # the background write changed the file
            runs[0]["on_done"](None)
        assert regenerate.call_count == 1
        assert regenerate.call_args.args == (CT,)
        assert regenerate.call_args.kwargs.get("chained") is True
        assert tab._track_adata_key[0] == str(model_path)
        assert tab._track_adata_key[2] == 2, "the cached model key must match the file just written"


def test_track_rename_failure_to_save_is_reported_and_skips_the_refresh():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _track_tab(tmp)
        _model_file(tmp)
        tab._track_adata = _track_model()
        runs = []
        tab._bg = SimpleNamespace(run=lambda **kw: runs.append(kw), is_running=lambda: False)
        logged = []
        tab._log = logged.append
        with mock.patch("behav3d.napari._single_cell.RenameClusterDialog", _FakeDialog), mock.patch.object(
            tab, "_regenerate_track_reports_after_rename"
        ) as regenerate:
            tab._on_rename_track()
            runs[0]["on_failed"]("disk full")
        assert regenerate.call_count == 0
        assert any("disk full" in line for line in logged)


def test_report_refresh_after_rename_skips_second_model_write_and_loads_overviews_once():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _track_tab(tmp)
        tab._track_adata = _track_model()
        runs = []
        tab._bg = SimpleNamespace(run=lambda **kw: runs.append(kw), is_running=lambda: False)
        tab._regenerate_track_reports_after_rename(CT, chained=True)
        assert runs[0]["chained"] is True
        with mock.patch(
            "behav3d.analysis.behavior.track.state_dtw.save_dtaidistance_diagnostics", return_value={}
        ) as diagnostics, mock.patch(
            "behav3d.analysis.behavior.track.state_dtw.save_dtaidistance_overviews", return_value={}
        ) as overviews:
            runs[0]["fn"]()
        assert diagnostics.call_args.kwargs["save_outputs"] is False
        assert overviews.call_count == 1


def test_report_refresh_after_rename_skips_overviews_for_models_without_states():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _track_tab(tmp)
        model = _track_model()
        model.uns["dtai_trajectory_clustering"]["has_behavioral_states"] = False
        tab._track_adata = model
        runs = []
        tab._bg = SimpleNamespace(run=lambda **kw: runs.append(kw), is_running=lambda: False)
        tab._regenerate_track_reports_after_rename(CT)
        with mock.patch(
            "behav3d.analysis.behavior.track.state_dtw.save_dtaidistance_diagnostics", return_value={}
        ), mock.patch(
            "behav3d.analysis.behavior.track.state_dtw.save_dtaidistance_overviews", return_value={}
        ) as overviews:
            runs[0]["fn"]()
        assert overviews.call_count == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
