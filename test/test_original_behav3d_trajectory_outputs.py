"""Original-BEHAV3D (legacy feature-DTW) trajectory outputs.

Covers three behaviours:
- renamed clusters (names, colors, order stored in the track h5ad) reach the
  regenerated diagnostics, while the first-run plots in ``raw/`` stay untouched;
- the run leaves a per-timepoint file so trajectory clusters can be
  backprojected onto each sample, limited to the frames that were clustered;
- a seeded UMAP no longer triggers umap-learn's "n_jobs overridden" warning.
"""
import hashlib
import os
import tempfile
import warnings
from pathlib import Path
from unittest import mock

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "behav3d-mpl-cache"))

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg", force=True)

from behav3d.analysis.behavior.general import relabel_cluster_ids
from behav3d.analysis.behavior.state.utils import (
    _get_classification_state_colors,
    _set_classification_state_colors,
    _set_classification_state_order,
)
from behav3d.analysis.behavior.track import feature_dtw
from behav3d.analysis.behavior.track.visualization.backprojection import (
    build_track_cluster_frame_assignments,
)
from behav3d.core.h5_access import read_h5ad_locked, write_adata

_CT = "tcell"
_RENAME = {"1": "Fast", "2": "Slow"}
_NEW_COLORS = {"Fast": "#ff0000", "Slow": "#0000ff"}
_NEW_ORDER = ["Slow", "Fast"]
_N_CLUSTERED_FRAMES = 3


def _write_fake_raw_run(output_dir):
    """Mimic what `cluster_umap` leaves in original_behav3d/raw/."""
    raw_dir = feature_dtw._feature_dtw_raw_outdir(output_dir, _CT)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tracks = [("s1", 1, 1), ("s1", 2, 2), ("s2", 1, 2), ("s2", 3, 1)]
    umap_df = pd.DataFrame(
        {
            "sample_name": [s for s, _, _ in tracks],
            "TrackID": [t for _, t, _ in tracks],
            "track_length": [_N_CLUSTERED_FRAMES] * len(tracks),
            "mean_speed": [1.0, 0.2, 0.3, 1.1],
            "UMAP1": [0.0, 1.0, 1.1, 0.1],
            "UMAP2": [0.0, 1.0, 0.9, 0.2],
            "ClusterID": [c for _, _, c in tracks],
        }
    )
    umap_df.to_csv(feature_dtw._feature_dtw_umap_csv_path(output_dir, _CT), index=False)
    # Tracks start at different frames; only the first N frames were clustered.
    rows = []
    for (sample, track, cluster), start in zip(tracks, [0, 4, 2, 7]):
        for t in range(start, start + _N_CLUSTERED_FRAMES):
            rows.append(
                {"sample_name": sample, "TrackID": track, "position_t": t,
                 "relative_time": t - start, "speed": 1.0, "ClusterID": cluster}
            )
    pd.DataFrame(rows).to_csv(feature_dtw._feature_dtw_clustered_csv_path(output_dir, _CT), index=False)
    return raw_dir, tracks


def _hash_dir(folder):
    return {
        p.name: hashlib.md5(p.read_bytes()).hexdigest()
        for p in sorted(Path(folder).iterdir())
        if p.is_file()
    }


def _rename_like_dialog(adata):
    """Same calls the napari Rename Track Clusters dialog makes."""
    _set_classification_state_colors(adata, "ClusterID", _NEW_COLORS)
    _set_classification_state_order(adata, "ClusterID", _NEW_ORDER)
    relabel_cluster_ids(
        adata=adata, mapping=_RENAME, cluster_key="ClusterID", new_key="ClusterID",
        overwrite_original=True, keep_unmapped=True, categories=_NEW_ORDER,
    )
    return adata


def _run_qc_with_mocked_plots(output_dir, **kwargs):
    calls = {}

    def _capture(name):
        def _fn(*args, **kw):
            calls[name] = (args, kw)
        return _fn

    with mock.patch.object(feature_dtw, "plot_feature_umap", _capture("umap")), \
            mock.patch.object(feature_dtw, "plot_clustering_feature_heatmap", _capture("heatmap")), \
            mock.patch.object(feature_dtw, "plot_cluster_percentage_bars", _capture("bars")):
        feature_dtw._save_feature_dtw_quality_control(str(output_dir), _CT, **kwargs)
    return calls


def _assert_plots_use_renamed_clusters(calls):
    umap_kw = calls["umap"][1]
    assert set(umap_kw["df_umap"]["ClusterID"].astype(str)) == {"Fast", "Slow"}
    assert umap_kw["cluster_colors"] == _NEW_COLORS
    assert umap_kw["cluster_order"] == _NEW_ORDER

    heat_kw = calls["heatmap"][1]
    assert heat_kw["cluster_colors"] == _NEW_COLORS
    assert heat_kw["cluster_order"] == _NEW_ORDER

    bars_args, bars_kw = calls["bars"]
    assert set(bars_args[0]["ClusterID"].astype(str)) == {"Fast", "Slow"}
    assert bars_kw["cluster_colors"] == _NEW_COLORS
    assert bars_kw["saved_cluster_order"] == _NEW_ORDER


def test_renamed_clusters_reach_diagnostics_and_raw_stays_untouched(tmp_path):
    raw_dir, _ = _write_fake_raw_run(tmp_path)
    adata = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)
    before = _hash_dir(raw_dir)

    calls = _run_qc_with_mocked_plots(tmp_path, adata_tracks=_rename_like_dialog(adata))

    _assert_plots_use_renamed_clusters(calls)
    assert _hash_dir(raw_dir) == before


def test_diagnostics_load_renamed_clusters_from_saved_h5ad(tmp_path):
    _write_fake_raw_run(tmp_path)
    adata = _rename_like_dialog(feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT))
    write_adata(adata, feature_dtw._original_behav3d_track_adata_path(str(tmp_path), _CT))

    calls = _run_qc_with_mocked_plots(tmp_path)

    _assert_plots_use_renamed_clusters(calls)


def test_renamed_diagnostics_render_pdfs_outside_raw(tmp_path):
    raw_dir, _ = _write_fake_raw_run(tmp_path)
    adata = _rename_like_dialog(feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT))
    before = _hash_dir(raw_dir)

    paths = feature_dtw._save_feature_dtw_quality_control(str(tmp_path), _CT, adata_tracks=adata)

    for key in ("umap_pdf", "heatmap_pdf", "percentages_pdf"):
        pdf = Path(paths[key])
        assert pdf.exists() and pdf.stat().st_size > 0
        assert pdf.parent != raw_dir
    assert _hash_dir(raw_dir) == before


def test_notebook_rename_updates_h5ad_keeps_colors_and_raw(tmp_path):
    raw_dir, _ = _write_fake_raw_run(tmp_path)
    first = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)
    color_of_1 = _get_classification_state_colors(first, "ClusterID")["1"]
    before = _hash_dir(raw_dir)

    feature_dtw.apply_original_behav3d_rename(str(tmp_path), _CT, _RENAME, order=_NEW_ORDER)
    adata = feature_dtw.apply_original_behav3d_rename(
        str(tmp_path), _CT, {"1": "Quick", "2": "Slow"}, order=["Slow", "Quick"],
    )

    saved = read_h5ad_locked(feature_dtw._original_behav3d_track_adata_path(str(tmp_path), _CT))
    for a in (adata, saved):
        assert list(a.obs["ClusterID"].cat.categories) == ["Slow", "Quick"]
        assert a.obs.loc["2--s1", "ClusterID"] == "Slow"
        assert _get_classification_state_colors(a, "ClusterID")["Quick"] == color_of_1
    assert _hash_dir(raw_dir) == before


def test_flag_column_with_gaps_does_not_block_track_h5ad(tmp_path):
    _write_fake_raw_run(tmp_path)
    csv = feature_dtw._feature_dtw_clustered_csv_path(tmp_path, _CT)
    df = pd.read_csv(csv)
    df["is_flag"] = [True, None] * (len(df) // 2) + [False] * (len(df) % 2)
    df["note"] = "x"
    df.to_csv(csv, index=False)

    adata = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)

    assert feature_dtw._original_behav3d_track_adata_path(str(tmp_path), _CT).exists()
    source = adata.uns["dtai_trajectory_clustering"]["source_adata_full_path"]
    assert {"sample_name", "TrackID", "position_t"} <= set(read_h5ad_locked(source).obs.columns)


def test_rename_state_shows_napari_names_and_umap_ids(tmp_path):
    _write_fake_raw_run(tmp_path)
    # A track without a cluster leaves NaN in the per-frame CSV (ids read as 1.0).
    csv = feature_dtw._feature_dtw_clustered_csv_path(tmp_path, _CT)
    df = pd.read_csv(csv)
    extra = df.iloc[[0]].assign(TrackID=99, ClusterID=np.nan)
    pd.concat([df, extra]).to_csv(csv, index=False)
    adata = _rename_like_dialog(feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT))
    write_adata(adata, feature_dtw._original_behav3d_track_adata_path(str(tmp_path), _CT))

    names, order = feature_dtw.original_behav3d_rename_state(str(tmp_path), _CT)

    assert names == _RENAME
    assert order == _NEW_ORDER
    renamed = feature_dtw.apply_original_behav3d_rename(str(tmp_path), _CT, names, order=order)
    assert set(renamed.obs["ClusterID"].astype(str)) == {"Fast", "Slow"}


def test_old_notebook_renames_are_migrated_into_h5ad(tmp_path):
    _write_fake_raw_run(tmp_path)
    adata = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)
    adata.uns["dtai_trajectory_clustering"].pop("legacy_names_migrated")
    yaml_path = feature_dtw._feature_dtw_rename_mapping_path(str(tmp_path), _CT)
    yaml_path.write_text(
        "cluster_names: {'1': Fast, '2': Slow}\n"
        "cluster_colors: {Fast: '#ff0000', Slow: '#0000ff'}\n"
        "cluster_order: [Slow, Fast]\n",
        encoding="utf-8",
    )

    changed = feature_dtw.ensure_original_behav3d_backprojection_source(adata, str(tmp_path), _CT)

    assert changed
    assert list(adata.obs["ClusterID"].cat.categories) == _NEW_ORDER
    assert _get_classification_state_colors(adata, "ClusterID") == _NEW_COLORS
    assert not feature_dtw.ensure_original_behav3d_backprojection_source(adata, str(tmp_path), _CT)


def test_original_run_seeds_default_colors_shared_with_raw_plots(tmp_path):
    _write_fake_raw_run(tmp_path)
    adata = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)

    colors = _get_classification_state_colors(adata, "ClusterID")

    assert set(colors) == {"1", "2"}
    assert colors == feature_dtw._default_feature_dtw_cluster_colors(["1", "2"])


def test_original_run_enables_backprojection_of_clustered_frames_only(tmp_path):
    _write_fake_raw_run(tmp_path)
    adata_tracks = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)

    meta = adata_tracks.uns["dtai_trajectory_clustering"]
    source = Path(meta["source_adata_full_path"])
    assert source.exists()
    assert "raw" not in source.parent.name
    # No behavioural states: the state-based track classifier stays disabled.
    assert not meta["has_behavioral_states"]
    adata_full = read_h5ad_locked(source)
    assert {"sample_name", "TrackID", "position_t"} <= set(adata_full.obs.columns)

    # A states-style per-timepoint table spans whole tracks; only the clustered
    # window (first N frames) may be colored.
    whole_tracks = pd.DataFrame(
        [{"sample_name": s, "TrackID": t, "position_t": f}
         for s, t in [("s1", 1), ("s1", 2), ("s2", 1), ("s2", 3)] for f in range(0, 15)]
    )
    frames, missing = build_track_cluster_frame_assignments(
        ad.AnnData(obs=whole_tracks), _rename_like_dialog(adata_tracks), verbose=False,
    )
    assert missing == 0
    per_track = frames.groupby(["sample_name", "TrackID"])["position_t"].agg(["min", "max", "size"])
    assert per_track.loc[("s1", 2)].tolist() == [4, 6, _N_CLUSTERED_FRAMES]
    assert per_track.loc[("s2", 3)].tolist() == [7, 9, _N_CLUSTERED_FRAMES]
    assert set(frames["track_behavioral_cluster"]) == {"Fast", "Slow"}


def test_existing_track_adata_without_source_gets_per_timepoint_file(tmp_path):
    _write_fake_raw_run(tmp_path)
    adata = feature_dtw._create_original_behav3d_adata(str(tmp_path), _CT)
    # Simulate a project clustered before per-timepoint files existed.
    adata.uns["dtai_trajectory_clustering"].pop("source_adata_full_path")
    Path(feature_dtw._original_behav3d_timepoints_path(str(tmp_path), _CT)).unlink()

    changed = feature_dtw.ensure_original_behav3d_backprojection_source(adata, str(tmp_path), _CT)

    assert changed
    assert Path(adata.uns["dtai_trajectory_clustering"]["source_adata_full_path"]).exists()


def test_seeded_umap_does_not_warn_about_n_jobs():
    from behav3d.analysis.behavior.general.umap import fit_umap

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(30, 3))
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    names = [f"{i}--s1" for i in range(30)]
    matrix = pd.DataFrame(dist, index=names, columns=names)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_umap(matrix, umap_n_neighbors=5, umap_minimal_distance=0.1, random_state=7)

    assert not [w for w in caught if "n_jobs" in str(w.message)]


def _cluster_on(output_dir, plot_feature_cols):
    """Run the real clustering step on four tracks, plots mocked out."""
    tracks = pd.DataFrame(
        {"sample_name": ["s1", "s1", "s2", "s2"], "TrackID": [1, 2, 1, 3]}
    )
    summarized = tracks.assign(
        track_length=_N_CLUSTERED_FRAMES,
        mean_speed=[1.0, 0.2, 0.3, 1.1],
        mean_volume=[10.0, 50.0, 55.0, 12.0],
    )
    embedding = tracks.assign(UMAP1=[0.0, 1.0, 1.1, 0.1], UMAP2=[0.0, 1.0, 0.9, 0.2])
    raw_dir = feature_dtw._feature_dtw_raw_outdir(output_dir, _CT)
    subdir = raw_dir.relative_to(Path(output_dir, "analysis", _CT))
    with mock.patch.object(feature_dtw, "plot_feature_umap"), \
            mock.patch.object(feature_dtw, "plot_clustering_feature_heatmap"), \
            mock.patch.object(feature_dtw, "plot_cluster_percentage_bars"):
        feature_dtw.cluster_umap(
            umap_embedding=embedding, output_dir=str(output_dir), nr_of_clusters=2,
            df_tracks=tracks.assign(position_t=0), df_tracks_summarized=summarized,
            random_state=0, output_subdir_name=str(subdir), plot_results=False,
            plot_feature_cols=plot_feature_cols,
        )


def test_diagnostics_plot_the_features_that_were_clustered_on(tmp_path):
    _cluster_on(tmp_path, ["mean_volume"])

    calls = _run_qc_with_mocked_plots(tmp_path)

    assert calls["umap"][1]["info_cols"] == ["sample_name", "mean_volume"]
    assert calls["heatmap"][0][1] == ["sample_name", "mean_volume"]


def test_diagnostics_of_runs_without_a_feature_record_use_the_original_set(tmp_path):
    _write_fake_raw_run(tmp_path)

    calls = _run_qc_with_mocked_plots(tmp_path)

    assert calls["umap"][1]["info_cols"] == ["sample_name", "mean_speed"]
