"""DTW reuse is wired into both clustering pipelines.

Changing only clustering / UMAP / seed settings must not recompute DTW, and the
reused (or blocked) matrix must equal what the previous direct dtaidistance
call produced, so results do not change.
"""
from unittest import mock

import numpy as np
import pandas as pd

from behav3d.analysis.behavior.track import dtw_compute as dc
from behav3d.analysis.behavior.track import feature_dtw
from behav3d.analysis.behavior.track.dtw import compute_dtaidistance_numeric_distance_matrix
from behav3d.analysis.behavior.track.state_dtw import (
    run_categorical_dtaidistance_trajectory_clustering,
)

from test_track_state_features_preset import _make_state_adata_with_scaler


def _counting_dtaidistance():
    """Patch the dtaidistance call used by dtw_compute with a call counter."""
    return mock.patch.object(
        dc.dtw_ndim, "distance_matrix_fast", wraps=dc.dtw_ndim.distance_matrix_fast
    )


def _numeric_sequences(n=9, length=12, ndim=3, seed=3):
    rng = np.random.default_rng(seed)
    return [np.ascontiguousarray(rng.normal(size=(length, ndim)), dtype=np.double) for _ in range(n)]


def test_numeric_distance_matrix_reuses_saved_matrix(tmp_path):
    seqs = _numeric_sequences()
    first = compute_dtaidistance_numeric_distance_matrix(
        seqs, parallel=False, verbose=False, cache_dir=tmp_path
    )
    with _counting_dtaidistance() as spy:
        second = compute_dtaidistance_numeric_distance_matrix(
            seqs, parallel=False, verbose=False, cache_dir=tmp_path
        )
    assert spy.call_count == 0
    assert np.array_equal(first, second)


def test_numeric_distance_matrix_without_cache_dir_matches_direct_call():
    from dtaidistance import dtw_ndim

    seqs = _numeric_sequences()
    direct = np.asarray(dtw_ndim.distance_matrix_fast(seqs, compact=False, parallel=False))
    direct = 0.5 * (direct + direct.T)
    np.fill_diagonal(direct, 0.0)
    ours = compute_dtaidistance_numeric_distance_matrix(seqs, parallel=False, verbose=False)
    assert np.allclose(ours, direct)


def _legacy_tracks(n_tracks=8, length=10, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for track_id in range(n_tracks):
        sample = f"sample_{track_id % 2}"
        for t in range(length):
            rows.append({
                "sample_name": sample,
                "TrackID": track_id,
                "relative_time": t,
                "position_t": t,
                "exp_nr": 1 + track_id % 2,
                "mean_square_displacement": float(rng.gamma(2.0 + track_id % 3)),
                "speed": float(rng.gamma(2.0)),
                "mean_dead_dye": float(rng.random()),
                "organoid1_contact": float(rng.random() > 0.6),
            })
    return pd.DataFrame(rows)


def test_legacy_calculate_dtw_matches_old_direct_call_and_reuses_cache(tmp_path):
    from dtaidistance import dtw_ndim

    df = _legacy_tracks()
    features = ["speed", "mean_dead_dye", "organoid1_contact"]
    ordered = df.sort_values(by=["sample_name", "TrackID", "relative_time"])
    arrays, names = [], []
    for (track_id, sample), group in ordered.groupby(["TrackID", "sample_name"]):
        arrays.append(group[features].to_numpy().astype(np.double))
        names.append(f"{track_id}--{sample}")
    expected = np.asarray(dtw_ndim.distance_matrix_fast(arrays))

    fresh = feature_dtw.calculate_dtw(df, features=features)
    assert list(fresh.index) == names
    assert np.allclose(fresh.to_numpy(), expected)

    feature_dtw.calculate_dtw(df, features=features, cache_dir=tmp_path)
    with _counting_dtaidistance() as spy:
        reused = feature_dtw.calculate_dtw(df, features=features, cache_dir=tmp_path)
    assert spy.call_count == 0
    assert np.allclose(reused.to_numpy(), expected)
    assert list(reused.index) == names


def test_legacy_rerun_with_new_umap_and_cluster_settings_skips_dtw(tmp_path):
    df = _legacy_tracks(n_tracks=14)
    csv = tmp_path / "tracks.csv"
    df.to_csv(csv, index=False)

    def _run(**overrides):
        settings = dict(
            output_dir=str(tmp_path / "project"),
            df_tracks_path=str(csv),
            df_tracks_summarized_path=str(tmp_path / "missing_summary.csv"),
            cell_type="tcell",
            nr_of_clusters=2,
            umap_n_neighbors=4,
            umap_minimal_distance=0.1,
            min_track_length=10,
            max_track_length=10,
            feature_scaling_preset="original_behav3d",
            plot_results=False,
            seed=1,
        )
        settings.update(overrides)
        return feature_dtw.run_tcell_analysis(**settings)

    with _counting_dtaidistance() as spy:
        _run()
    first_calls = spy.call_count
    assert first_calls > 0
    cache_file = tmp_path / "project" / "analysis" / "tcell" / "dtw_cache" / "dtw_original_behav3d.npz"
    assert cache_file.exists()

    with _counting_dtaidistance() as spy:
        _run(umap_n_neighbors=5, nr_of_clusters=3, seed=2)
    assert spy.call_count == 0


def test_default_route_rerun_with_new_cluster_count_skips_dtw(tmp_path):
    adata = _make_state_adata_with_scaler()
    states_path = tmp_path / "states.h5ad"
    adata.write(states_path, compression="gzip")

    def _run(n_clusters):
        return run_categorical_dtaidistance_trajectory_clustering(
            output_dir=str(tmp_path),
            cell_type="tcell",
            adata_full_path=str(states_path),
            sequence_source="features",
            behavioral_trajectory_size=None,
            n_clusters=n_clusters,
            clustering_method="agglomerative",
            parallel=False,
            save_outputs=False,
            clear_outputs=False,
            plot_results=False,
            verbose=False,
            random_state=7,
        )

    with _counting_dtaidistance() as spy:
        first = _run(2)
    assert spy.call_count > 0
    assert (tmp_path / "analysis" / "tcell" / "dtw_cache" / "dtw_dtaidistance_features.npz").exists()

    with _counting_dtaidistance() as spy:
        second = _run(3)
    assert spy.call_count == 0
    assert np.array_equal(np.asarray(first.X), np.asarray(second.X))
