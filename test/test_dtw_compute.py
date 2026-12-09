"""Tests for the blocked, cached DTW distance-matrix driver (dtw_compute)."""
from unittest import mock

import numpy as np

from behav3d.analysis.behavior.track import dtw_compute as dc

DTW_KWARGS = dict(
    window=None, max_dist=None, max_length_diff=None, penalty=None, psi=None,
    inner_dist="squared euclidean",
)


def _sequences(n=23, length=14, ndim=3, seed=0):
    rng = np.random.default_rng(seed)
    return [np.ascontiguousarray(rng.normal(size=(length, ndim)), dtype=np.double) for _ in range(n)]


def _reference(seqs, **overrides):
    from dtaidistance import dtw_ndim

    kwargs = {**DTW_KWARGS, **overrides}
    return np.asarray(dtw_ndim.distance_matrix_fast(seqs, compact=False, parallel=False, **kwargs))


def test_plan_row_blocks_cover_all_rows_without_gaps():
    for n in (1, 2, 5, 40, 1000):
        blocks = dc.plan_row_blocks(n, max_blocks=7)
        assert blocks[0][0] == 0
        assert blocks[-1][1] == n
        assert all(a < b for a, b in blocks)
        assert all(blocks[i][1] == blocks[i + 1][0] for i in range(len(blocks) - 1))
        assert len(blocks) <= 7


def test_plan_row_blocks_balance_pair_counts():
    n = 400
    blocks = dc.plan_row_blocks(n, max_blocks=8)
    pairs = [sum(n - 1 - i for i in range(a, b)) for a, b in blocks]
    assert max(pairs) < 2.2 * (n * (n - 1) / 2) / len(blocks)


def test_blocked_matrix_matches_single_call():
    seqs = _sequences()
    for parallel in (False, True):
        blocked = dc.compute_blocked_distance_matrix(
            seqs, dtw_kwargs=DTW_KWARGS, parallel=parallel, max_blocks=5
        )
        assert np.allclose(blocked, _reference(seqs))
        assert np.array_equal(blocked, blocked.T)
        assert np.all(np.diag(blocked) == 0)


def test_blocked_matrix_matches_with_window():
    seqs = _sequences()
    blocked = dc.compute_blocked_distance_matrix(
        seqs, dtw_kwargs={**DTW_KWARGS, "window": 3}, parallel=False, max_blocks=4
    )
    assert np.allclose(blocked, _reference(seqs, window=3))


def test_single_sequence_returns_zero_matrix():
    out = dc.compute_blocked_distance_matrix(_sequences(n=1), dtw_kwargs=DTW_KWARGS, parallel=False)
    assert out.shape == (1, 1) and out[0, 0] == 0


def test_progress_reports_reach_100_percent_in_order():
    seqs = _sequences()
    seen = []
    dc.compute_blocked_distance_matrix(
        seqs, dtw_kwargs=DTW_KWARGS, parallel=False, max_blocks=4,
        progress=lambda done, total, elapsed: seen.append((done, total)),
    )
    dones = [d for d, _ in seen]
    assert dones == sorted(dones)
    assert seen[-1][0] == seen[-1][1] == len(seqs) * (len(seqs) - 1) // 2


def test_fingerprint_is_stable_and_sensitive():
    seqs = _sequences()
    base = dc.dtw_fingerprint(seqs, {"window": None})
    assert base == dc.dtw_fingerprint([s.copy() for s in seqs], {"window": None})
    assert base != dc.dtw_fingerprint(seqs, {"window": 5})
    changed = [s.copy() for s in seqs]
    changed[3][0, 0] += 1e-9
    assert base != dc.dtw_fingerprint(changed, {"window": None})
    assert base != dc.dtw_fingerprint(seqs[:-1], {"window": None})
    assert base != dc.dtw_fingerprint(list(reversed(seqs)), {"window": None})


def test_cache_round_trip_is_bit_identical(tmp_path):
    seqs = _sequences()
    matrix = dc.compute_blocked_distance_matrix(seqs, dtw_kwargs=DTW_KWARGS, parallel=False)
    path = tmp_path / "dtw_cache" / "dtw_test.npz"
    dc.save_cached_distances(path, "abc", matrix)
    loaded = dc.load_cached_distances(path, "abc", len(seqs))
    assert loaded is not None
    assert np.array_equal(loaded, matrix)
    assert dc.load_cached_distances(path, "other", len(seqs)) is None
    assert dc.load_cached_distances(path, "abc", len(seqs) + 1) is None
    assert dc.load_cached_distances(tmp_path / "missing.npz", "abc", 3) is None


def test_corrupt_cache_file_is_ignored(tmp_path):
    path = tmp_path / "bad.npz"
    path.write_bytes(b"not a real npz file")
    assert dc.load_cached_distances(path, "abc", 5) is None


def test_compute_dtw_matrix_reuses_cache_without_calling_dtaidistance(tmp_path):
    seqs = _sequences()
    logs = []
    first = dc.compute_dtw_matrix(
        seqs, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
        parallel=False, log=logs.append,
    )
    with mock.patch.object(dc.dtw_ndim, "distance_matrix_fast", side_effect=AssertionError("recomputed")):
        second = dc.compute_dtw_matrix(
            seqs, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
            parallel=False, log=logs.append,
        )
    assert np.array_equal(first, second)
    assert any("Reusing saved DTW" in m for m in logs)


def test_corrupt_cache_is_recomputed_and_replaced(tmp_path):
    seqs = _sequences(n=8)
    (tmp_path / "dtw_dtaidistance.npz").write_bytes(b"garbage")
    out = dc.compute_dtw_matrix(
        seqs, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
        parallel=False, log=lambda m: None,
    )
    assert np.allclose(out, _reference(seqs))
    fingerprint = dc.dtw_fingerprint(seqs, dc.fingerprint_params(DTW_KWARGS, "dtaidistance"))
    assert dc.load_cached_distances(tmp_path / "dtw_dtaidistance.npz", fingerprint, 8) is not None


def test_changed_settings_recompute_and_overwrite_single_file(tmp_path):
    seqs = _sequences()
    dc.compute_dtw_matrix(
        seqs, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
        parallel=False, log=lambda m: None,
    )
    windowed = dc.compute_dtw_matrix(
        seqs, route="dtaidistance", cache_dir=tmp_path,
        dtw_kwargs={**DTW_KWARGS, "window": 2}, parallel=False, log=lambda m: None,
    )
    assert np.allclose(windowed, _reference(seqs, window=2))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dtw_dtaidistance.npz"]


def test_routes_use_separate_cache_files(tmp_path):
    seqs = _sequences(n=6)
    for route in ("dtaidistance", "original_behav3d"):
        dc.compute_dtw_matrix(
            seqs, route=route, cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
            parallel=False, log=lambda m: None,
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "dtw_dtaidistance.npz", "dtw_original_behav3d.npz",
    ]


def test_no_cache_dir_computes_without_writing(tmp_path):
    out = dc.compute_dtw_matrix(
        _sequences(n=6), route="dtaidistance", cache_dir=None, dtw_kwargs=DTW_KWARGS,
        parallel=False, log=lambda m: None,
    )
    assert out.shape == (6, 6)
    assert list(tmp_path.iterdir()) == []


def test_backend_description_has_expected_keys():
    info = dc.describe_dtw_backend()
    assert {"version", "c_available", "openmp_available", "cpus"} <= set(info)
    assert isinstance(dc.format_backend_line(info, parallel=True), str)


def test_missing_openmp_is_warned_when_parallel_requested():
    info = {"version": "x", "c_available": True, "openmp_available": False, "cpus": 8}
    assert "single" in dc.format_backend_line(info, parallel=True).lower()
    assert "single" not in dc.format_backend_line({**info, "openmp_available": True}, parallel=True).lower()


def test_estimate_seconds_is_positive_and_small_for_tiny_input():
    est = dc.estimate_dtw_seconds(_sequences(n=30), dtw_kwargs=DTW_KWARGS, parallel=False)
    assert 0 < est < 60


def test_format_seconds():
    assert dc.format_seconds(5) == "5s"
    assert dc.format_seconds(65) == "1m05s"
    assert dc.format_seconds(3725) == "1h02m"


def test_any_save_failure_still_returns_the_finished_matrix(tmp_path):
    seqs = _sequences(n=8)
    logs = []
    with mock.patch.object(dc, "save_cached_distances", side_effect=MemoryError("too big")):
        out = dc.compute_dtw_matrix(
            seqs, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
            parallel=False, log=logs.append,
        )
    assert np.allclose(out, _reference(seqs))
    assert any("could not save" in m.lower() for m in logs)


def test_a_changed_sequence_value_replaces_the_cache(tmp_path):
    seqs = _sequences(n=8)
    dc.compute_dtw_matrix(
        seqs, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
        parallel=False, log=lambda m: None,
    )
    changed = [s.copy() for s in seqs]
    changed[0][0, 0] += 1.0
    out = dc.compute_dtw_matrix(
        changed, route="dtaidistance", cache_dir=tmp_path, dtw_kwargs=DTW_KWARGS,
        parallel=False, log=lambda m: None,
    )
    assert np.allclose(out, _reference(changed))
    new_fp = dc.dtw_fingerprint(changed, dc.fingerprint_params(DTW_KWARGS, "dtaidistance"))
    assert dc.load_cached_distances(tmp_path / "dtw_dtaidistance.npz", new_fp, 8) is not None
