"""F6: samples finished in a run whose metadata was never saved get their paths back.

User steps: APOC run on all samples, Stop, the app is closed before the stopped run
returned (its metadata CSV never written), the app is reopened and the run started
again. The second run skips the samples finished in the first run as complete and
never wrote their segment / dead-mask paths, so tracking said "No segmented ... image"
for them and BTRACK failed with ``KeyError: 'tcell_segments_image_path'``.

Synthetic data only. The APOC checks run on the OpenCL CPU device (skipped without one).
"""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from _apoc_synth import opencl_available, segmentation_project, sphere_stack, train_synthetic_classifiers

T = 3
SHAPE = (16, 32, 32)
CELL_TYPES = ["organoid", "tcell"]
COLS = {"organoid": "or_organoid_segments_image_path", "tcell": "im_tcell_segments_image_path"}
ALL_COLS = list(COLS.values()) + ["dead_mask_path"]


def _blank(v):
    return v is None or (not isinstance(v, str) and pd.isna(v)) or not str(v).strip()


def _write_array(path, done, t_total=T):
    """A tiny label zarr at ``path`` with a journal that has ``done`` (None: no journal)."""
    import zarr

    from behav3d.preprocessing.segmentation.segment_journal import (
        journal_path, new_journal, write_journal,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    zarr.open(str(path), mode="w", shape=(t_total, 2, 2, 2), dtype="uint16")
    if done is not None:
        write_journal(journal_path(path), new_journal("fp", (t_total, 2, 2, 2), done=done))


# ─────────────────────────────────────────────────────────────────────────────
# fill_complete_output_paths (no OpenCL needed)
# ─────────────────────────────────────────────────────────────────────────────
def test_fill_only_empty_cells_of_complete_outputs(tmp_path):
    from behav3d.preprocessing.segmentation.segment_journal import fill_complete_output_paths

    img = tmp_path / "images"
    _write_array(img / "a" / "a_tcell_segments.zarr", range(T))        # complete
    _write_array(img / "a" / "a_mask_dead.zarr", range(T))             # complete
    _write_array(img / "b" / "b_tcell_segments.zarr", [0])             # partial (stopped)
    _write_array(img / "c" / "c_tcell_segments.zarr", None)            # no journal
    _write_array(img / "d" / "d_tcell_segments.zarr", range(T))        # complete, path kept
    md = pd.DataFrame({
        "sample_name": ["a", "b", "c", "d", "e"],
        "im_tcell_segments_image_path": [np.nan, np.nan, np.nan, "/kept/d.zarr", np.nan],
    })

    filled = fill_complete_output_paths(md, tmp_path, {"tcell": COLS["tcell"]}, dead_mask=True)

    assert sorted(filled) == [("a", "dead_mask_path"), ("a", COLS["tcell"])]
    assert md.at[0, COLS["tcell"]] == str(img / "a" / "a_tcell_segments.zarr")
    assert md.at[0, "dead_mask_path"] == str(img / "a" / "a_mask_dead.zarr")
    for i in (1, 2, 4):
        assert _blank(md.at[i, COLS["tcell"]])
        assert _blank(md.at[i, "dead_mask_path"])
    assert md.at[3, COLS["tcell"]] == "/kept/d.zarr"


def test_nothing_to_do_run_restores_paths_and_saves_csv(tmp_path):
    """The page's "everything is already complete" branch never calls the backend."""
    from behav3d.napari._segmentation import _restore_complete_output_paths

    img = tmp_path / "images"
    for ct in CELL_TYPES:
        _write_array(img / "s1" / f"s1_{ct}_segments.zarr", range(T))
    _write_array(img / "s1" / "s1_mask_dead.zarr", range(T))
    md = pd.DataFrame([{
        "sample_name": "s1", "raw_image_path": "x", "or_organoid_line_condition": "a",
        "im_tcell_line_condition": "b", "dead_channel": "Channel 2",
    }])
    csv = tmp_path / "metadata.csv"
    md.to_csv(csv, index=False)
    logs = []
    loader = SimpleNamespace(metadata=md, output_dir=str(tmp_path),
                             behav3d_parameters={"paths": {"metadata_csv": str(csv)}})
    page = SimpleNamespace(metadata_loader=loader, log=logs.append)

    filled = _restore_complete_output_paths(page, CELL_TYPES)

    assert len(filled) == 3
    on_disk = pd.read_csv(csv)
    for col in ALL_COLS:
        assert not _blank(loader.metadata.at[0, col]), col
        assert not _blank(on_disk.at[0, col]), col
    assert any("Restored 3" in m for m in logs)


# ─────────────────────────────────────────────────────────────────────────────
# APOC: Stop, run result lost (app closed), run again
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def apoc_cpu():
    if not opencl_available():
        pytest.skip("no OpenCL device: APOC cannot run")
    import pyclesperanto_prototype as cle

    if not cle.available_device_names(dev_type="cpu"):
        pytest.skip("no OpenCL CPU device")
    previous = cle.get_device().name
    cle.select_device(dev_type="cpu")
    yield
    cle.select_device(previous)


@pytest.fixture(scope="module")
def apoc_template(apoc_cpu, tmp_path_factory):
    root = tmp_path_factory.mktemp("f6_template")
    img, small, large = sphere_stack(n_timepoints=T, shape=SHAPE, seed=11)
    segmentation_project(root, img, sample_names=("s1", "s2", "s3"), with_dead=True)
    train_synthetic_classifiers(root / "images" / "PixelClassification", img, small, large)
    return root


class _StopAt:
    """RunEvents that requests a stop once (sample, t) is done."""

    def __init__(self, stop, sample, t):
        self.stop, self.sample, self.t = stop, sample, t

    def sample_started(self, start):
        pass

    def timepoint_done(self, sample, t, cell_type=None):
        if (sample, int(t)) == (self.sample, self.t):
            self.stop.request()

    def sample_finished(self, sample, cell_type=None):
        pass


@pytest.mark.parametrize("with_plan", [False, True], ids=["resume", "plan_keep_existing"])
def test_apoc_rerun_after_unsaved_stopped_run_sets_paths(apoc_template, tmp_path, with_plan):
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan, scan_segmentation_items
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    root = tmp_path / "proj"
    shutil.copytree(apoc_template, root)
    md0 = segmentation_project(root, None, sample_names=("s1", "s2", "s3"), with_dead=True)

    # Run 1: s1 finishes, Stop during s2. The app is closed: the result is never saved.
    stop = StopRequest()
    first = run_apoc_segmentation(str(root), md0.copy(), "", events=_StopAt(stop, "s2", 0), stop=stop)
    s2 = first[first["sample_name"] == "s2"].iloc[0]
    assert all(c not in first.columns or _blank(s2[c]) for c in ALL_COLS)  # K-14 still holds

    # Run 2 starts from the metadata as saved before run 1 (no paths at all).
    kw = {}
    if with_plan:
        kw["plan"] = RunPlan.skip_existing(scan_segmentation_items(
            md0, str(root), CELL_TYPES, include_mask=True, include_dead=True))
    second = run_apoc_segmentation(str(root), md0.copy(), "", **kw)

    for sample in ("s1", "s2", "s3"):
        row = second[second["sample_name"] == sample].iloc[0]
        for col in ALL_COLS:
            assert col in second.columns and not _blank(row[col]), f"{sample}: {col} missing"
            assert Path(row[col]).exists()
    s1 = second[second["sample_name"] == "s1"].iloc[0]
    assert s1[COLS["tcell"]] == str(root / "images" / "s1" / "s1_tcell_segments.zarr")
