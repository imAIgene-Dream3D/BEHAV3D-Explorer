"""UMAP-only refresh, seed fallback and shared overview loading for state trajectory models.

"Calculate UMAP only" must redraw just the UMAP pages: no model rewrite, no
exemplar / medoid rebuild, no full diagnostics PDF. Diagnostics after a rename
must reuse the model's own seed (so the stored UMAP is not recomputed), and the
exemplar and medoid overviews must share one read of the per-timepoint file.
"""
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from behav3d.analysis.behavior.track import state_dtw
from behav3d.analysis.behavior.track.state_dtw import (
    run_categorical_dtaidistance_trajectory_clustering,
    save_dtaidistance_diagnostics,
    save_dtaidistance_overviews,
    save_dtaidistance_umap_only,
)

from test_track_state_features_preset import _make_state_adata_with_scaler

SEED = 7


def _build_model(tmp_path, *, save_outputs=False):
    adata = _make_state_adata_with_scaler(n_tracks=10)
    states_path = tmp_path / "states.h5ad"
    adata.write(states_path, compression="gzip")
    model = run_categorical_dtaidistance_trajectory_clustering(
        output_dir=str(tmp_path),
        cell_type="tcell",
        adata_full_path=str(states_path),
        sequence_source="features",
        behavioral_trajectory_size=None,
        n_clusters=2,
        clustering_method="agglomerative",
        parallel=False,
        save_outputs=save_outputs,
        clear_outputs=False,
        plot_results=False,
        verbose=False,
        random_state=SEED,
    )
    return model


def _clustering_dir(tmp_path):
    return tmp_path / "analysis" / "tcell" / "behavioral_trajectories" / "clustering"


def test_umap_only_writes_only_umap_files(tmp_path):
    model = _build_model(tmp_path)
    with mock.patch.object(state_dtw, "write_adata") as write, mock.patch.object(
        state_dtw, "_load_filtered_state_adata_for_model"
    ) as load:
        paths = save_dtaidistance_umap_only(
            model, tmp_path, "tcell", umap_n_neighbors=5, umap_min_dist=0.2, umap_spread=1.5,
            verbose=False,
        )
    assert write.call_count == 0
    assert load.call_count == 0
    out = _clustering_dir(tmp_path)
    assert Path(paths["umap_pdf"]) == out / "dtaidistance_umap_plots.pdf"
    assert (out / "dtaidistance_umap_plots.pdf").stat().st_size > 0
    assert (out / "dtaidistance_umap_clusters.csv").exists()
    assert not (out / "dtaidistance_clustering_diagnostics.pdf").exists()


def test_umap_only_leaves_existing_diagnostics_pdf_untouched(tmp_path):
    model = _build_model(tmp_path)
    out = _clustering_dir(tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = out / "dtaidistance_clustering_diagnostics.pdf"
    diagnostics.write_bytes(b"previous full diagnostics")
    save_dtaidistance_umap_only(model, tmp_path, "tcell", verbose=False)
    assert diagnostics.read_bytes() == b"previous full diagnostics"


def test_umap_only_refuses_feature_only_models(tmp_path):
    model = _build_model(tmp_path)
    model.uns["dtai_trajectory_clustering"]["method"] = "original_behav3d_feature_dtw"
    try:
        save_dtaidistance_umap_only(model, tmp_path, "tcell", verbose=False)
    except ValueError as exc:
        assert "not available" in str(exc)
    else:
        raise AssertionError("expected ValueError for a feature-only model")


def test_umap_only_remembers_new_umap_settings_in_memory(tmp_path):
    model = _build_model(tmp_path)
    save_dtaidistance_umap_only(
        model, tmp_path, "tcell", umap_n_neighbors=4, umap_min_dist=0.3, umap_spread=2.0,
        verbose=False,
    )
    meta = model.uns["dtai_trajectory_clustering"]
    assert (meta["umap_n_neighbors"], meta["umap_min_dist"], meta["umap_spread"]) == (4, 0.3, 2.0)


def test_umap_only_then_diagnostics_with_same_settings_computes_umap_once(tmp_path):
    model = _build_model(tmp_path)
    with mock.patch(
        "umap.UMAP", wraps=__import__("umap").UMAP
    ) as reducer:
        save_dtaidistance_umap_only(
            model, tmp_path, "tcell", umap_n_neighbors=4, umap_min_dist=0.3, umap_spread=2.0,
            verbose=False,
        )
        save_dtaidistance_diagnostics(model, tmp_path, "tcell", save_outputs=False, verbose=False)
    assert reducer.call_count == 1


def test_diagnostics_default_to_the_models_own_seed(tmp_path):
    model = _build_model(tmp_path)
    seen = []
    real = state_dtw._ensure_dtaidistance_umap

    def _spy(*args, **kwargs):
        seen.append(kwargs.get("random_state"))
        return real(*args, **kwargs)

    with mock.patch.object(state_dtw, "_ensure_dtaidistance_umap", side_effect=_spy):
        save_dtaidistance_diagnostics(model, tmp_path, "tcell", save_outputs=False, verbose=False)
    assert seen == [SEED]


def test_diagnostics_after_run_reuse_the_stored_umap(tmp_path):
    model = _build_model(tmp_path)
    save_dtaidistance_diagnostics(model, tmp_path, "tcell", save_outputs=False, verbose=False)
    with mock.patch("umap.UMAP", wraps=__import__("umap").UMAP) as reducer:
        save_dtaidistance_diagnostics(model, tmp_path, "tcell", save_outputs=False, verbose=False)
    assert reducer.call_count == 0


def _fake_figure(*args, **kwargs):
    return plt.figure(), None, None


def test_overviews_read_the_per_timepoint_file_once(tmp_path):
    model = _build_model(tmp_path)
    with mock.patch.object(
        state_dtw, "_load_filtered_state_adata_for_model", return_value=object()
    ) as load, mock.patch.object(
        state_dtw, "_ensure_exemplar_coordinate_columns"
    ), mock.patch.object(
        state_dtw, "plot_exemplar_tracks_by_cluster", side_effect=_fake_figure
    ):
        paths = save_dtaidistance_overviews(model, tmp_path, "tcell", verbose=False)
    assert load.call_count == 1
    out = _clustering_dir(tmp_path)
    assert Path(paths["exemplar_overview_pdf"]) == out / "example_tracks_overview.pdf"
    assert Path(paths["medoid_overview_pdf"]) == out / "medoid_tracks_overview.pdf"


def test_overviews_skip_models_without_behavioral_states(tmp_path):
    model = _build_model(tmp_path)
    model.uns["dtai_trajectory_clustering"]["has_behavioral_states"] = False
    with mock.patch.object(state_dtw, "_load_filtered_state_adata_for_model") as load:
        paths = save_dtaidistance_overviews(model, tmp_path, "tcell", verbose=False)
    assert load.call_count == 0
    assert paths == {}


def test_overviews_keep_exemplar_pdf_when_medoid_fails(tmp_path):
    model = _build_model(tmp_path)
    with mock.patch.object(
        state_dtw, "_load_filtered_state_adata_for_model", return_value=object()
    ), mock.patch.object(state_dtw, "_ensure_exemplar_coordinate_columns"), mock.patch.object(
        state_dtw, "plot_exemplar_tracks_by_cluster", side_effect=_fake_figure
    ), mock.patch.object(
        state_dtw, "_build_medoid_overview_figure", side_effect=ValueError("no medoids")
    ):
        paths = save_dtaidistance_overviews(model, tmp_path, "tcell", verbose=False)
    assert paths["exemplar_overview_pdf"]
    assert paths.get("medoid_overview_pdf") is None
    assert "no medoids" in paths["medoid_error"]


def test_existing_single_overview_functions_accept_a_preloaded_table(tmp_path):
    model = _build_model(tmp_path)
    with mock.patch.object(state_dtw, "_load_filtered_state_adata_for_model") as load, mock.patch.object(
        state_dtw, "_ensure_exemplar_coordinate_columns"
    ), mock.patch.object(state_dtw, "plot_exemplar_tracks_by_cluster", side_effect=_fake_figure):
        state_dtw.save_dtaidistance_exemplar_overview(
            model, tmp_path, "tcell", adata_filt=object(), verbose=False
        )
    assert load.call_count == 0
    assert np.isfinite(model.n_obs)
