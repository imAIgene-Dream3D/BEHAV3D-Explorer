"""Feature extraction starts one worker pool per sample and cell type.

A counting ``ThreadPoolExecutor`` subclass stands in for the spawn
``ProcessPoolExecutor`` (same ``map``/``shutdown`` API, no subprocesses), so
the real per-timepoint feature functions run in threads. Synthetic project
under ``tmp_path``: 2 samples, T cells + organoid + dead mask, so all feature
steps that can run in parallel (morphology, intensity, top-quantile
intensity, dead mask, contact) do.
"""

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd
import pytest

T, Z, Y, X = 3, 4, 16, 16
FEATURES = ["movement", "intensity", "morphology", "contact", "death"]


class CountingPool(ThreadPoolExecutor):
    """Accepts and ignores ``mp_context`` (and any other process-pool kwargs)."""

    created = []

    def __init__(self, max_workers=None, mp_context=None, **_ignored):
        super().__init__(max_workers=max_workers)
        self.map_calls = 0
        self.shut_down = False
        CountingPool.created.append(self)

    def map(self, *args, **kwargs):
        self.map_calls += 1
        return super().map(*args, **kwargs)

    def shutdown(self, *args, **kwargs):
        self.shut_down = True
        return super().shutdown(*args, **kwargs)


@pytest.fixture
def counting_pool(monkeypatch):
    from behav3d.features import timepoint_features

    CountingPool.created = []
    monkeypatch.setattr(timepoint_features, "ProcessPoolExecutor", CountingPool)
    return CountingPool


def _write(path, arr):
    import zarr

    z = zarr.open_array(str(path), mode="w", shape=arr.shape, dtype=arr.dtype,
                        chunks=(1,) + arr.shape[1:])
    z[:] = arr
    return path


def _project(root, samples=("s1", "s2")):
    from behav3d.preprocessing.tracking import convert_tracked_image_to_csv

    rows = []
    for i, smp in enumerate(samples):
        d = root / "images" / smp
        d.mkdir(parents=True)
        rng = np.random.default_rng(i)
        tcell = np.zeros((T, Z, Y, X), np.uint16)
        org = np.zeros((T, Z, Y, X), np.uint16)
        dead = np.zeros((T, Z, Y, X), np.uint8)
        for t in range(T):
            tcell[t, 1:3, 2 + t:5 + t, 2:5] = 1
            tcell[t, 1:3, 9:12, 9 + t:12 + t] = 2
            org[t, :, 6:9, 6:9] = 1
            dead[t, 1:3, 9:12, 9:16] = 1
        raw = rng.integers(0, 200, size=(T, 3, Z, Y, X)).astype(np.uint16)
        raw[:, 2] += dead.astype(np.uint16) * 500
        tcell_z = _write(d / f"{smp}_tcell_tracked.zarr", tcell)
        org_z = _write(d / f"{smp}_organoid_tracked.zarr", org)
        dead_z = _write(d / f"{smp}_mask_dead.zarr", dead)
        raw_z = _write(d / f"{smp}.zarr", raw)
        csvs = {}
        for ct, zp in (("tcell", tcell_z), ("organoid", org_z)):
            csvs[ct] = d / f"{smp}_{ct}_tracks.csv"
            convert_tracked_image_to_csv(zp, csvs[ct], element_size_z=2.0,
                                         element_size_y=0.5, element_size_x=0.5)
        rows.append({
            "sample_name": smp, "exp_nr": 1, "well": "A1", "number_of_channels": 3,
            "dead_channel": 2, "dead_mask_path": str(dead_z),
            "pixel_distance_xy": 0.5, "pixel_distance_z": 2.0, "distance_unit": "um",
            "time_interval": 2.0, "time_unit": "m", "dimension_order": "TCZYX",
            "raw_image_path": str(raw_z),
            "im_tcell_line_condition": "a", "im_tcell_tracks_image_path": str(tcell_z),
            "im_tcell_tracks_csv_path": str(csvs["tcell"]),
            "or_organoid_line_condition": "o", "or_organoid_tracks_image_path": str(org_z),
            "or_organoid_tracks_csv_path": str(csvs["organoid"]),
        })
    return pd.DataFrame(rows)


def _run(root, md, n_workers=2, **kw):
    from behav3d.features.timepoint_features import run_feature_extraction

    return run_feature_extraction(md, output_dir=str(root), cell_type="tcell",
                                  features_choice=FEATURES, contact_threshold=1.0,
                                  overwrite=True, n_workers=n_workers, **kw)


# ---------------------------------------------------------------------------

def test_one_pool_per_sample_used_by_every_step(tmp_path, counting_pool):
    """Red on the old code: every step started its own pool (5 per sample)."""
    md = _project(tmp_path)
    df = _run(tmp_path, md)
    assert sorted(df["sample_name"].unique()) == ["s1", "s2"]
    pools = counting_pool.created
    assert len(pools) == 2
    assert [p.map_calls for p in pools] == [5, 5]
    assert all(p.shut_down for p in pools)


def test_no_pool_with_one_worker(tmp_path, counting_pool):
    md = _project(tmp_path)
    _run(tmp_path, md, n_workers=1)
    assert counting_pool.created == []


def test_results_equal_the_per_call_path(tmp_path, counting_pool, monkeypatch):
    from behav3d.features import timepoint_features

    md = _project(tmp_path)
    shared = _run(tmp_path, md)
    assert len(counting_pool.created) == 2
    counting_pool.created = []
    # per-call path: no shared pool, each step starts its own
    monkeypatch.setattr(timepoint_features._SamplePool, "get", lambda self: None)
    per_call = _run(tmp_path, md)
    assert len(counting_pool.created) == 10
    serial = _run(tmp_path, md, n_workers=1)
    pd.testing.assert_frame_equal(shared.reset_index(drop=True), per_call.reset_index(drop=True))
    pd.testing.assert_frame_equal(shared.reset_index(drop=True), serial.reset_index(drop=True))


def test_skipped_sample_starts_no_pool(tmp_path, counting_pool):
    """s2 has no tracks: it is skipped and starts no pool. Red on the old code
    (s1 alone started 5 pools)."""
    md = _project(tmp_path)
    md.loc[1, "im_tcell_tracks_image_path"] = np.nan
    _run(tmp_path, md)
    assert len(counting_pool.created) == 1


def test_pool_closed_when_a_step_fails(tmp_path, counting_pool, monkeypatch):
    """A failing step skips the sample; its pool is still shut down.
    (Also true for the old per-call pools: regression guard.)"""
    from behav3d.features import timepoint_features

    def boom(*a, **k):
        raise RuntimeError("synthetic contact failure")

    monkeypatch.setattr(timepoint_features, "calculate_contact_features", boom)
    md = _project(tmp_path)
    df = _run(tmp_path, md)
    assert df.empty
    assert counting_pool.created and all(p.shut_down for p in counting_pool.created)


def test_crashed_shared_pool_is_reported_as_out_of_memory(tmp_path, counting_pool, monkeypatch):
    """BrokenProcessPool from the shared pool still ends the run with
    WorkerOutOfMemoryError, and the pool is shut down (regression guard)."""
    from behav3d.features.timepoint_features import WorkerOutOfMemoryError

    def broken(self, *a, **k):
        raise BrokenProcessPool("synthetic crash")

    monkeypatch.setattr(CountingPool, "map", broken)
    md = _project(tmp_path)
    with pytest.raises(WorkerOutOfMemoryError):
        _run(tmp_path, md)
    assert len(counting_pool.created) == 1 and counting_pool.created[0].shut_down


def test_sample_pool_is_lazy_and_closes_once(counting_pool):
    """Red on the old code (no _SamplePool)."""
    from behav3d.features.timepoint_features import _SamplePool, _run_parallel_with_fallback

    assert _SamplePool(1).get() is None
    pool = _SamplePool(2)
    assert counting_pool.created == []
    ex = pool.get()
    assert pool.get() is ex and counting_pool.created == [ex]
    assert _run_parallel_with_fallback(abs, [-1, -2], 2, executor=pool) == [1, 2]
    assert len(counting_pool.created) == 1 and ex.map_calls == 1
    pool.close()
    pool.close()
    assert ex.shut_down
    # threads requested: the shared pool is not used
    other = _SamplePool(2)
    assert _run_parallel_with_fallback(abs, [-3], 2, use_processes=False, executor=other) == [3]
    assert other._executor is None
