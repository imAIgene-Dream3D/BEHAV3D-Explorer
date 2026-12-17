"""Analysis-tab handlers hand their slow work to the background runner.

Each handler must return before any file is read; the worker function it
queues is the one that touches the disk. The `_bg` object is replaced by a
recorder so nothing actually runs on a thread.

Runs under pytest or standalone (behav3d conda env with qtpy).
"""
import tempfile
import time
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


class _RecordingBg:
    """Stand-in for BackgroundOperation that records the job instead of running it."""

    def __init__(self):
        self.calls = []

    def is_running(self):
        return False

    def run(self, **kwargs):
        self.calls.append(kwargs)


def _loader(out_dir):
    return SimpleNamespace(output_dir=str(out_dir), behav3d_parameters={}, metadata=None)


def _state_tab(out_dir):
    import behav3d.napari._analysis  # noqa: F401  (_analysis and _single_cell import each other)
    from behav3d.napari._single_cell import StateClassificationSubTab
    tab = StateClassificationSubTab(viewer=None, metadata_loader=_loader(out_dir), cell_type_getter=lambda: CT)
    tab._bg = _RecordingBg()
    return tab


def _track_tab(out_dir):
    import behav3d.napari._analysis  # noqa: F401
    from behav3d.napari._single_cell import TrackClassificationSubTab
    tab = TrackClassificationSubTab(viewer=None, metadata_loader=_loader(out_dir), cell_type_getter=lambda: CT)
    tab._bg = _RecordingBg()
    return tab


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def _small_state_adata():
    obs = pd.DataFrame(
        {
            "sample_name": ["s"] * 4,
            "TrackID": [1, 1, 2, 2],
            "position_t": [0, 1, 0, 1],
            "state": ["Move", "Rest", "Move", "Move"],
        },
        index=[f"c{i}" for i in range(4)],
    )
    return ad.AnnData(X=np.zeros((4, 1)), obs=obs)


def _failing_reader(calls):
    def _read(path):
        calls.append(path)
        raise RuntimeError("stop after the read")
    return _read


def test_show_state_backprojection_reads_files_in_the_worker_only():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        _touch(tab._full_adata_path(CT))
        reads = []
        with mock.patch("behav3d.napari._single_cell._read_h5ad_shared", _failing_reader(reads)):
            tab._on_show_state_bp()
            assert reads == []                      # nothing read on the GUI thread
            assert len(tab._bg.calls) == 1
            try:
                tab._bg.calls[0]["fn"]()
            except RuntimeError:
                pass
            assert len(reads) == 1                  # the queued job does the read


def test_show_track_backprojection_reads_files_in_the_worker_only():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _track_tab(tmp)
        _touch(tab._per_timepoint_adata_path(CT))
        from behav3d.analysis.behavior.track.utils import (
            _peek_track_outfolder,
            get_dtaidistance_track_trajectories_filename,
        )
        _touch(
            _peek_track_outfolder(Path(tmp), CT) / get_dtaidistance_track_trajectories_filename(CT)
        )
        reads = []
        with mock.patch("behav3d.napari._single_cell._read_h5ad_shared", _failing_reader(reads)):
            tab._on_show_track_bp()
            assert reads == []
            assert len(tab._bg.calls) == 1
            try:
                tab._bg.calls[0]["fn"]()
            except RuntimeError:
                pass
            assert len(reads) == 1


def test_find_behavior_searches_in_the_worker_and_reads_the_file_there():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        _touch(tab._full_adata_path(CT))
        tab.list_bp_sequence.addItem("Move")
        reads = []
        with mock.patch("behav3d.napari._single_cell._read_h5ad_shared", _failing_reader(reads)):
            tab._on_find_behavior_sequence()
            assert reads == []
            assert len(tab._bg.calls) == 1
            try:
                tab._bg.calls[0]["fn"]()
            except RuntimeError:
                pass
            assert len(reads) == 1


def test_find_behavior_reuses_the_loaded_file_without_reading_again():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        _touch(tab._full_adata_path(CT))
        tab.list_bp_sequence.addItem("Move")
        tab._bp_sequence_adata = _small_state_adata()
        tab._bp_sequence_state_col = "state"
        tab._bp_sequence_color_by = tab.combo_state_color_by.currentText()
        reads = []
        fake = pd.DataFrame(columns=["sample_name", "TrackID", "start_time", "end_time"])
        with mock.patch("behav3d.napari._single_cell._read_h5ad_shared", _failing_reader(reads)), \
                mock.patch(
                    "behav3d.analysis.behavior.state.sequence_search.find_tracks_matching_state_sequence",
                    return_value=fake,
                ):
            tab._on_find_behavior_sequence()
            out = tab._bg.calls[0]["fn"]()
        assert reads == []
        assert out["loaded"] is None
        assert out["results"] is fake
        assert out["n_total"] == 2  # tracks with an assigned state, for the summary line


def test_load_states_reads_in_the_worker_only():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        _touch(tab._full_adata_path(CT))
        reads = []
        with mock.patch("behav3d.napari._single_cell._read_h5ad_shared", _failing_reader(reads)):
            tab._on_bp_sequence_load_states()
            assert reads == []
            assert len(tab._bg.calls) == 1


def test_matched_track_visualization_loads_in_the_worker_only():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        tab._bp_sequence_adata = _small_state_adata()
        tab._bp_sequence_state_col = "state"
        tab._bp_sequence_results = pd.DataFrame(
            {"sample_name": ["s"], "TrackID": [1], "start_time": [0], "end_time": [1]}
        )
        tab.tbl_bp_sequence_matches.setColumnCount(1)
        tab.tbl_bp_sequence_matches.setRowCount(1)
        tab.tbl_bp_sequence_matches.setCurrentCell(0, 0)
        with mock.patch("behav3d.io.images.load_image", side_effect=AssertionError("GUI thread read")):
            tab._on_visualize_matched_track()
        assert len(tab._bg.calls) == 1
        assert tab._bg.calls[0]["buttons"] == [tab.btn_bp_sequence_visualize]


def test_match_table_fills_in_slices_so_the_window_stays_responsive():
    app = _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        n = tab._SEQUENCE_ROWS_PER_SLICE * 3 + 2
        results = pd.DataFrame(
            {
                "sample_name": ["s"] * n,
                "TrackID": list(range(n)),
                "start_time": [0] * n,
                "end_time": [1] * n,
            }
        )
        tab._bp_sequence_state_col = "state"
        tab._populate_bp_sequence_results_table(results, prepared=({}, {}))
        table = tab.tbl_bp_sequence_matches
        filled_now = sum(table.cellWidget(i, 0) is not None for i in range(n))
        assert 0 < filled_now < n                      # first slice only, the rest is scheduled
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(table.cellWidget(i, 0) is None for i in range(n)):
            app.processEvents()
            time.sleep(0.005)
        assert all(table.cellWidget(i, 0) is not None for i in range(n))


def test_a_newer_search_stops_the_older_table_fill():
    app = _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        n = tab._SEQUENCE_ROWS_PER_SLICE * 4
        old = pd.DataFrame(
            {"sample_name": ["old"] * n, "TrackID": list(range(n)), "start_time": [0] * n, "end_time": [1] * n}
        )
        new = pd.DataFrame(
            {"sample_name": ["new"], "TrackID": [7], "start_time": [0], "end_time": [1]}
        )
        tab._bp_sequence_state_col = "state"
        tab._populate_bp_sequence_results_table(old, prepared=({}, {}))
        tab._populate_bp_sequence_results_table(new, prepared=({}, {}))
        for _ in range(20):
            app.processEvents()
        assert tab.tbl_bp_sequence_matches.rowCount() == 1


def test_filtering_length_preview_builds_the_figure_in_the_worker():
    _app()
    from behav3d.napari._filtering import CellTypeFilterPanel
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "analysis" / CT / "track_features" / f"BEHAV3D_{CT}_combined_track_features.csv"
        csv.parent.mkdir(parents=True)
        pd.DataFrame({"sample_name": ["a", "a", "b"], "TrackID": [1, 1, 2]}).to_csv(csv, index=False)
        bg = _RecordingBg()
        logs = []
        fake_self = SimpleNamespace(
            cell_type=CT,
            metadata_loader=SimpleNamespace(output_dir=tmp),
            log=logs.append,
            _bg=bg,
            tab_progress_row=None,
            btn_preview_lengths=object(),
        )
        with mock.patch(
            "behav3d.widgets.utils.build_track_length_distribution_figure",
            side_effect=AssertionError("GUI thread build"),
        ):
            CellTypeFilterPanel._on_preview_lengths_clicked(fake_self)
        assert len(bg.calls) == 1
        # The queued job builds the real figure from the CSV.
        fig = bg.calls[0]["fn"]()
        assert fig is not None


def test_rename_save_job_puts_the_buttons_back_to_the_tabs_own_state():
    _app()
    from behav3d.napari._single_cell import _save_renamed_in_background
    refreshed = []
    bg = _RecordingBg()
    owner = SimpleNamespace(
        _bg=bg, progress_row=None, viewer=None, _log=lambda m: None,
        _refresh_buttons=lambda: refreshed.append(1), _key=None,
    )
    dlg = SimpleNamespace(persist_pending=True, persist=lambda: None)
    done = []
    with tempfile.TemporaryDirectory() as tmp:
        _save_renamed_in_background(
            owner, dlg, Path(tmp) / "m.h5ad", desc="x", buttons=[], on_saved=lambda: done.append(1),
            key_attr="_key",
        )
        bg.calls[0]["on_done"](None)
        assert refreshed == [1] and done == [1]
        bg.calls[0]["on_failed"]("disk full")
        assert refreshed == [1, 1] and done == [1]


def test_matched_track_worker_leaves_the_shared_search_table_untouched():
    _app()
    with tempfile.TemporaryDirectory() as tmp:
        tab = _state_tab(tmp)
        shared = _small_state_adata()
        before = list(shared.obs.columns)

        def _add_columns(adata, **kw):
            adata.obs["pixel_position_x"] = 1.0

        with mock.patch(
            "behav3d.analysis.behavior.track.visualization.plots.exemplar_coordinate_utils."
            "ensure_exemplar_coordinate_columns", side_effect=_add_columns,
        ):
            try:
                tab._load_matched_track_data(shared, "state", CT, Path(tmp), "s", 1)
            except Exception:
                pass  # stops later (no state column / images); only the obs side effect matters
        assert list(shared.obs.columns) == before
