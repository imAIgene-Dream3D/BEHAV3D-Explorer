import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dtaidistance import dtw_ndim
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from behav3d.core.h5_access import read_h5ad_locked, write_adata
from behav3d.analysis.behavior.general.umap import fit_umap
from behav3d.analysis.behavior.state.utils import (
    _apply_state_order,
    _get_classification_state_colors,
    _get_classification_state_order,
    _normalize_label_color_map,
    _set_classification_state_colors,
    _set_classification_state_order,
)
from behav3d.analysis.behavior.track.dtw_compute import compute_dtw_matrix
from behav3d.analysis.behavior.track.utils import (
    _dtw_cache_outfolder,
    _resolve_track_paths,
    _timed_stage,
    get_dtaidistance_track_trajectories_filename,
)
from behav3d.analysis.behavior.track.visualization.plots.feature_dtw import (
    plot_cluster_percentage_bars,
    plot_clustering_feature_heatmap,
    plot_feature_umap,
)
from behav3d.analysis.behavior.utils import (
    _categorical_natural_sorted,
    _handle_nan_in_distance_matrix,
    _mixed_label_sort_key,
    _save_adata_obs_csv,
)
from behav3d.core.thread_limits import openmp_thread_cap
from behav3d.core.utils import expand_column_patterns, format_time, rmtree_ignore_missing


# ---------------------------------------------------------------------------
# Scaling helpers
# ---------------------------------------------------------------------------

def _minmax_scale(series):
    series = pd.to_numeric(series, errors="coerce").astype("float64")
    min_value = series.min(skipna=True)
    max_value = series.max(skipna=True)
    if pd.isna(min_value) or pd.isna(max_value) or max_value == min_value:
        return pd.Series(0.0, index=series.index)
    return (series - min_value) / (max_value - min_value)


def _original_behav3d_quantile_scale(values):
    values = pd.to_numeric(values, errors="coerce").astype("float64")
    std = values.std()
    if pd.isna(std) or std == 0:
        z_values = pd.Series(0.0, index=values.index)
    else:
        z_values = (values - values.mean()) / std

    q75 = z_values.quantile(0.75)
    min_z = z_values.min(skipna=True)
    if pd.isna(q75) or pd.isna(min_z):
        q_values = pd.Series(0.0, index=values.index)
    else:
        q_values = z_values.where(z_values > q75, min_z)

    q_values = _minmax_scale(q_values)
    max_quantile = q_values.quantile(0.9999999)
    if pd.notna(max_quantile) and max_quantile != 0:
        q_values = q_values / max_quantile

    return q_values


# Written to raw/ by the clustering run, read back by "Create diagnostics".
_PLOT_FEATURES_FILENAME = "BEHAV3D_{cell_type}_clustering_features.json"

# The three kinematic features every original-BEHAV3D feature set starts with;
# the contact features that complete it are detected per frame.
_KINEMATIC_FEATURES = [
    "mean_square_displacement",
    "speed",
    "mean_dead_dye",
]


def _detect_contact_feature_cols(df_columns):
    """List of the *raw* per-partner contact columns in a track-features frame —
    one per interacting cell type (organoids and other cell types alike).

    Current feature extraction names contact columns after each interacting type
    (e.g. ``organoid1_contact``, ``tcell1_contact``, ``nk_contact``). This returns
    every raw per-partner ``*_contact`` column, excluding:

    * derived/scaled variants (``active_/cumulative_/max_/s_/z_/q_``);
    * the ``any_*`` aggregates (``any_organoid_contact``, ``any_immune_cell_contact``)
      — including these alongside the per-partner columns would double-count the
      same contact information and over-weight it in the DTW distance;
    * ``pix_*`` contacts, the pixel-distance duplicate of the same contact (the
      GUI hides them from feature pickers for the same reason);
    * private ``_``-prefixed working columns;
    * ``*_on_distance`` variants (they don't end in ``_contact``).

    so each real contact partner contributes exactly one DTW feature.

    Summarized track frames carry each column's per-track mean under a ``mean_``
    prefix, so that prefix is stripped before the exclusion test -- otherwise
    ``mean_any_organoid_contact`` would slip past the ``any_`` rule.
    """
    excluded_prefixes = (
        "active_", "cumulative_", "max_", "s_", "z_", "q_", "any_", "pix_", "_",
    )
    cols = []
    for col in df_columns:
        col = str(col)
        if not col.endswith("_contact"):
            continue
        base = col[len("mean_"):] if col.startswith("mean_") else col
        if base.startswith(excluded_prefixes):
            continue
        cols.append(col)
    return cols


def apply_original_behav3d_feature_scaling(
    df_tracks, cell_type="tcell", contact_cols=None
):
    """Add the original BEHAV3D/R-style scaled feature columns used for feature DTW.

    The three kinematic features (``mean_square_displacement``, ``speed``,
    ``mean_dead_dye``) are quantile-scaled per experiment. Every contact column is
    min-max scaled per experiment into ``s_<col>`` and contributes its own DTW
    feature — so each interacting partner (each organoid *and* each other cell
    type) is kept separate rather than aggregated. ``contact_cols`` optionally
    names the raw contact columns to use; if omitted they are auto-detected from
    the frame.
    """
    df_scaled = df_tracks.copy()

    if contact_cols is None:
        contact_cols = _detect_contact_feature_cols(df_scaled.columns)
    contact_cols = [c for c in contact_cols if c in df_scaled.columns]

    required_cols = [
        "mean_square_displacement",
        "speed",
        "mean_dead_dye",
        "exp_nr",
    ]
    missing_cols = [col for col in required_cols if col not in df_scaled.columns]
    if missing_cols:
        raise ValueError(
            "feature_scaling_preset='original_behav3d' requires missing columns: "
            + ", ".join(missing_cols)
        )
    if not contact_cols:
        raise ValueError(
            "feature_scaling_preset='original_behav3d' found no contact columns "
            "(expected at least one '<cell_type>_contact' column)."
        )

    print(
        "- Applying original BEHAV3D feature scaling preset "
        f"(contact features: {', '.join(contact_cols)})"
    )
    quantile_features = {
        "mean_square_displacement": "q_mean_square_displacement",
        "speed": "q_speed",
        "mean_dead_dye": "q_mean_dead_dye",
    }

    group_key = "exp_nr"
    for source_col, out_col in quantile_features.items():
        df_scaled[out_col] = (
            df_scaled
            .groupby(group_key, group_keys=False)[source_col]
            .transform(_original_behav3d_quantile_scale)
        )

    contact_features = []
    for source_col in contact_cols:
        out_col = f"s_{source_col}"
        df_scaled[out_col] = (
            df_scaled
            .groupby(group_key, group_keys=False)[source_col]
            .transform(_minmax_scale)
        )
        contact_features.append(out_col)

    dtw_features = [
        "q_mean_square_displacement",
        "q_speed",
        "q_mean_dead_dye",
    ] + contact_features
    return df_scaled, dtw_features


def normalize_track_features(
    df_tracks,
    columns=["mean_square_displacement", "speed", "mean_dead_dye"],
):
    for column_name in columns:
        if column_name not in df_tracks.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df_tracks[column_name]):
            try:
                df_tracks[column_name] = pd.to_numeric(df_tracks[column_name], errors="coerce")
            except Exception:
                print(f"Skipping normalization of non-numeric column: {column_name}")
                continue
        if df_tracks[column_name].std() > 0:
            df_tracks.loc[:, f"z_{column_name}"] = df_tracks[column_name].transform(
                lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
            )
        else:
            print(f"Skipping normalization of zero-variance column: {column_name}")
            df_tracks[f"z_{column_name}"] = 0
    return df_tracks


# ---------------------------------------------------------------------------
# Track filtering & summarization
# ---------------------------------------------------------------------------

def filter_feature_dtw_track_lengths(
    df_tracks,
    min_track_length=None,
    max_track_length=None,
    group_cols=("sample_name", "TrackID"),
):
    """Filter tracks by number of timepoints and trim each track from its start."""
    group_cols = [col for col in group_cols if col in df_tracks.columns]
    if len(group_cols) == 0:
        raise ValueError("Track length filtering requires sample_name and/or TrackID columns.")

    time_cols = [col for col in ["relative_time", "position_t", "time"] if col in df_tracks.columns]
    sort_cols = group_cols + time_cols
    df_filtered = df_tracks.sort_values(sort_cols).reset_index(drop=True).copy()
    before_tracks = df_filtered[group_cols].drop_duplicates().shape[0]

    if min_track_length is not None:
        min_track_length = int(min_track_length)
        track_lengths = df_filtered.groupby(group_cols, observed=True)[group_cols[0]].transform("size")
        df_filtered = df_filtered.loc[track_lengths >= min_track_length].reset_index(drop=True)

    if max_track_length is not None:
        max_track_length = int(max_track_length)
        if max_track_length < 1:
            raise ValueError("max_track_length must be at least 1.")
        df_filtered = (
            df_filtered
            .groupby(group_cols, group_keys=False, observed=True)
            .head(max_track_length)
            .reset_index(drop=True)
        )

    after_tracks = df_filtered[group_cols].drop_duplicates().shape[0]
    print(
        "- Applied Feature DTW track length filtering: "
        f"{before_tracks} → {after_tracks} tracks"
    )
    if len(df_filtered) == 0:
        raise ValueError("No tracks remain after Feature DTW track length filtering.")
    return df_filtered


def summarize_feature_dtw_tracks(df_tracks):
    """Summarize the in-memory tracks used for Feature DTW plotting/clustering."""
    group_cols = ["sample_name", "TrackID"]
    missing = [col for col in group_cols if col not in df_tracks.columns]
    if missing:
        raise ValueError("Cannot summarize Feature DTW tracks; missing columns: " + ", ".join(missing))

    df_tracks = df_tracks.copy()
    for col in df_tracks.columns:
        if col.startswith("touching_"):
            df_tracks[col] = df_tracks[col].astype(str)

    grouped = df_tracks.groupby(group_cols, observed=True)
    df_summarized = grouped.size().reset_index(name="track_length")

    num_bool_cols = df_tracks.select_dtypes(include=[np.number, bool]).columns.drop(
        ["TrackID"], errors="ignore"
    )
    if len(num_bool_cols) > 0:
        means = grouped[num_bool_cols].mean().reset_index()
        means = means.rename(columns={col: f"mean_{col}" for col in num_bool_cols})
        df_summarized = pd.merge(df_summarized, means, on=group_cols, how="left")

    if "dead" in df_tracks.columns:
        df_summarized["dies"] = grouped["dead"].any().reset_index()["dead"]
    if "displacement_from_origin" in df_tracks.columns:
        df_summarized["displacement_from_origin"] = (
            grouped["displacement_from_origin"].max().reset_index()["displacement_from_origin"]
        )
    if "cumulative_displacement" in df_tracks.columns:
        df_summarized["cumulative_displacement"] = (
            grouped["cumulative_displacement"].last().reset_index()["cumulative_displacement"]
        )

    contact_cols = [
        col for col in df_tracks.columns
        if col.endswith("_contact") and not col.startswith("active_")
    ]
    for contact_col in contact_cols:
        active_col = f"active_{contact_col}"
        if active_col in df_tracks.columns:
            def _active_contact_mean(group, contact_col=contact_col, active_col=active_col):
                mask = group[contact_col].fillna(False).astype(bool)
                return group.loc[mask, active_col].mean() if mask.any() else 0

            result = grouped.apply(_active_contact_mean, include_groups=False)
            if isinstance(result, pd.DataFrame):
                result = result.iloc[:, 0]
            df_summarized[active_col] = result.values

    metadata_cols = ["TrackID", "sample_name"]
    for col in ["well", "exp_nr"]:
        if col in df_tracks.columns:
            metadata_cols.append(col)
    metadata_cols.extend([col for col in df_tracks.columns if col.endswith("_line_condition")])
    metadata_cols = list(dict.fromkeys(metadata_cols))

    df_trackinfo = df_tracks[metadata_cols].drop_duplicates()
    return pd.merge(df_trackinfo, df_summarized, how="left")


def _resolve_selected_plot_feature_columns(
    df_tracks_summarized,
    df_tracks,
    selected_features,
    summary_match_mode="all",
):
    """Resolve user-selected feature names to columns available for result PDFs."""
    if selected_features is None:
        selected_features = []
    elif isinstance(selected_features, str):
        selected_features = [selected_features]
    else:
        selected_features = list(selected_features)
    summary_cols = [str(c) for c in list(df_tracks_summarized.columns)]
    summary_set = set(summary_cols)
    track_cols = set(str(c) for c in list(df_tracks.columns))
    out = []
    seen = set()

    def _is_allowed_plot_column(col):
        return "_on_distance" not in str(col)

    def _add(col):
        col = str(col)
        if col in summary_set and col not in seen and _is_allowed_plot_column(col):
            out.append(col)
            seen.add(col)

    def _summary_matches_for_feature(raw_feature):
        token = str(raw_feature).strip()
        if token == "":
            return []
        escaped = re.escape(token)
        pattern = re.compile(rf"(^|_){escaped}($|_)")
        matched = [
            col for col in summary_cols
            if _is_allowed_plot_column(col) and bool(pattern.search(str(col)))
        ]
        if summary_match_mode == "all":
            return matched
        return matched[:1]

    for feature in selected_features:
        feature = str(feature)
        expanded = expand_column_patterns(feature, df_tracks_summarized.columns)
        exact_summary_matches = [
            str(col) for col in expanded
            if str(col) in summary_set and _is_allowed_plot_column(col)
        ]
        for col in exact_summary_matches:
            _add(col)

        base_feature = feature[2:] if feature.startswith("z_") else feature
        base_feature = str(base_feature).strip()
        if base_feature in summary_set:
            _add(base_feature)
            continue

        mean_feature = f"mean_{base_feature}"
        if mean_feature in summary_set:
            _add(mean_feature)
            continue

        if len(exact_summary_matches) == 0 and base_feature not in summary_set:
            for col in _summary_matches_for_feature(base_feature):
                _add(col)
            if base_feature in track_cols:
                for col in _summary_matches_for_feature(base_feature):
                    _add(col)
    return out


# ---------------------------------------------------------------------------
# DTW computation
# ---------------------------------------------------------------------------

def calculate_dtw(
    df_tracks,
    features=None,
    cache_dir=None,
    parallel=True,
):
    """DTW distance matrix over ``features`` (one row per track).

    With ``cache_dir`` set, the matrix is saved there and reused on later calls
    whose tracks and features are identical, so changing only the UMAP or
    clustering settings does not repeat the slow DTW step.

    ``features=None`` resolves to the original BEHAV3D set: the three z-scored
    kinematic features plus every raw ``*_contact`` column present in
    ``df_tracks`` (see ``_detect_contact_feature_cols``). The previous default
    hardcoded ``tcell_contact``/``organoid_contact``, names current feature
    extraction does not produce -- it emits per-partner columns such as
    ``organoid1_contact`` -- so any caller relying on the default raised a
    KeyError instead of running.
    """
    if features is None:
        features = [
            "z_mean_square_displacement",
            "z_speed",
            "z_mean_dead_dye",
        ] + _detect_contact_feature_cols(df_tracks.columns)

    print("- Calculating the dynamic time warping distance matrix")
    df_tracks = df_tracks.sort_values(by=["sample_name", "TrackID", "relative_time"])

    nan_counts = df_tracks[features].isna().sum()
    features_with_nan = nan_counts[nan_counts > 0]
    if len(features_with_nan) > 0:
        print("  ⚠️ Warning: Found NaN values in selected features:")
        for feat, count in features_with_nan.items():
            print(f"     - {feat}: {count} NaN values")
        print("  → Filling NaN with 0 for DTW calculation")

    df_tracks_filled = df_tracks.copy()
    df_tracks_filled[features] = df_tracks_filled[features].fillna(0)

    dtw_input_tracks = []
    dtw_rownames = []
    for (TrackID, sample_name), group in df_tracks_filled.groupby(["TrackID", "sample_name"]):
        track_features = group[features].to_numpy().astype(np.double)
        dtw_rownames.append(f"{TrackID}--{sample_name}")
        dtw_input_tracks.append(track_features)

    dtw_distance_matrix = compute_dtw_matrix(
        dtw_input_tracks,
        route="original_behav3d",
        cache_dir=cache_dir,
        dtw_kwargs=dict(inner_dist="squared euclidean"),
        parallel=bool(parallel),
        log=print,
    )
    dtw_distance_matrix = pd.DataFrame(dtw_distance_matrix, index=dtw_rownames, columns=dtw_rownames)
    dtw_distance_matrix = _handle_nan_in_distance_matrix(
        dtw_distance_matrix, context="DTW distance matrix"
    )
    return dtw_distance_matrix


# ---------------------------------------------------------------------------
# UMAP clustering
# ---------------------------------------------------------------------------

def cluster_umap(
    umap_embedding,
    config=None,
    nr_of_clusters=None,
    df_tracks=None,
    df_tracks_summarized=None,
    random_state=None,
    output_dir=None,
    cell_type="tcell",
    cluster_percentage_group_by=None,
    plot_results=True,
    output_subdir_name="results",
    clear_outputs=True,
    plot_feature_cols=None,
):
    assert config is not None or all(
        [output_dir, nr_of_clusters]
    ), "Either 'config' or 'output_dir, nr_of_clusters' parameters must be supplied"

    print("- Performing clustering on the UMAP data")
    if all([output_dir, nr_of_clusters]) is None:
        output_dir = Path(config["output_dir"])
        nr_of_clusters = config["nr_of_clusters"]

    analysis_outdir = Path(output_dir, "analysis", cell_type)
    feature_outdir = Path(analysis_outdir, "track_features")
    results_outdir = Path(analysis_outdir, str(output_subdir_name).strip() or "results")
    analysis_outdir.mkdir(parents=True, exist_ok=True)
    feature_outdir.mkdir(parents=True, exist_ok=True)
    if bool(clear_outputs) and results_outdir.exists():
        rmtree_ignore_missing(results_outdir)
        print(f"- Cleared previous results directory: {results_outdir}")
    results_outdir.mkdir(parents=True, exist_ok=True)

    if df_tracks is None:
        df_tracks = pd.read_csv(
            Path(feature_outdir, "BEHAV3D_combined_track_features_filtered.csv")
        )
    if df_tracks_summarized is None:
        df_tracks_summarized = pd.read_csv(
            Path(feature_outdir, "BEHAV3D_combined_track_features_summarized.csv")
        )

    df_umap = pd.merge(df_tracks_summarized, umap_embedding, how="left")

    kmeans = KMeans(n_clusters=nr_of_clusters, n_init=100, random_state=random_state)
    with openmp_thread_cap():  # KMeans crashes on >128 CPUs without it
        df_umap["ClusterID"] = kmeans.fit_predict(
            df_umap[umap_embedding.columns.difference(df_tracks_summarized.columns)]
        )
    df_umap["ClusterID"] = df_umap["ClusterID"] + 1
    df_umap["ClusterID"] = df_umap["ClusterID"].astype("category")

    df_umap_out_path = Path(results_outdir, f"BEHAV3D_{cell_type}_UMAP_clusters.csv")
    print(f"- Writing clustered tracks to {df_umap_out_path}")
    df_umap.to_csv(df_umap_out_path, sep=",", index=False)

    line_cols = [c for c in df_tracks_summarized.columns if c.endswith("_line_condition")]
    sample_cols = line_cols + ["sample_name"]
    if "well" in df_tracks_summarized.columns:
        sample_cols.append("well")
    if "exp_nr" in df_tracks_summarized.columns:
        sample_cols.append("exp_nr")
    if cluster_percentage_group_by is None:
        cluster_percentage_context_cols = []
    elif isinstance(cluster_percentage_group_by, str):
        cluster_percentage_context_cols = [cluster_percentage_group_by]
    else:
        cluster_percentage_context_cols = list(cluster_percentage_group_by)
    metadata_cols = [
        c for c in sample_cols + cluster_percentage_context_cols
        if c in df_umap.columns
    ]
    if plot_feature_cols is None:
        info_cols = list(df_umap.drop(columns=["TrackID", "UMAP1", "UMAP2", "ClusterID"]).columns)
    else:
        selected_plot_cols = [c for c in list(plot_feature_cols) if c in df_umap.columns]
        if len(selected_plot_cols) == 0:
            print(
                "  ⚠️ Warning: None of the selected DTW features could be resolved to summarized columns for plotting. "
                "Output PDFs will show metadata/context columns only."
            )
        info_cols = list(dict.fromkeys(metadata_cols + selected_plot_cols))
        features_path = Path(results_outdir, _PLOT_FEATURES_FILENAME.format(cell_type=cell_type))
        features_path.write_text(json.dumps(selected_plot_cols, indent=2), encoding="utf-8")

    raw_cluster_order, raw_cluster_colors = _resolve_feature_dtw_cluster_display(df_umap["ClusterID"])

    cluster_UMAP_path = Path(results_outdir, f"BEHAV3D_{cell_type}_UMAP_clusters.pdf")
    print(f"- Plotting clustered UMAP plots with displayed Track features to {cluster_UMAP_path}")
    plot_feature_umap(
        df_umap=df_umap,
        info_cols=info_cols,
        sample_cols=sample_cols,
        outpath=cluster_UMAP_path,
        rows_per_page=4,
        nr_cols=2,
        rows_first_img=2,
        figsize=(8.27, 11.69),
        plot_results=plot_results,
        cluster_colors=raw_cluster_colors,
        cluster_order=raw_cluster_order,
    )

    cluster_features_heatmap_path = Path(
        results_outdir, f"BEHAV3D_{cell_type}_UMAP_cluster_feature_heatmap.pdf"
    )
    print(f"- Plotting heatmaps with summarized cluster features to {cluster_features_heatmap_path}")
    plot_clustering_feature_heatmap(
        df_umap,
        info_cols,
        sample_cols,
        cluster_features_heatmap_path,
        rows_per_page=7,
        nr_cols=2,
        figsize=(8.27, 11.69),
        plot_results=plot_results,
        cluster_colors=raw_cluster_colors,
        cluster_order=raw_cluster_order,
    )

    df_clust_perc = _compute_feature_dtw_cluster_percentages(
        df_umap, cell_type, cluster_percentage_group_by=cluster_percentage_group_by,
    )

    cluster_percentage_plot_prefix = Path(
        results_outdir, f"BEHAV3D_{cell_type}_UMAP_cluster_percentages"
    )
    print(f"- Plotting percentage plots of each cluster per sample to {cluster_percentage_plot_prefix}_*.pdf")
    plot_cluster_percentage_bars(
        df_clust_perc,
        cluster_percentage_plot_prefix,
        group_cols=cluster_percentage_group_by,
        plot_results=plot_results,
        cluster_colors=raw_cluster_colors,
        saved_cluster_order=raw_cluster_order,
    )

    df_clust_perc_out_path = Path(results_outdir, f"BEHAV3D_{cell_type}_UMAP_cluster_percentages.csv")
    print(f"- Writing cluster percentages to {df_clust_perc_out_path}")
    df_clust_perc.to_csv(df_clust_perc_out_path, sep=",", index=False)

    df_clust_tracks_out_path = Path(
        results_outdir, f"BEHAV3D_{cell_type}_combined_track_features_clustered.csv"
    )
    print(f"- Writing clustered track info to {df_clust_tracks_out_path}")
    # TrackIDs restart in every sample, so the cluster labels must be joined on
    # (sample_name, TrackID) -- the key every other stage uses (see
    # summarize_feature_dtw_tracks and the "TrackID--sample_name" DTW rownames).
    # Merging on TrackID alone cross-joined tracks sharing an id across samples:
    # each timepoint row came back once per sample carrying that id, so this CSV
    # had inflated row counts and rows tagged with another sample's ClusterID.
    cluster_merge_keys = [
        key for key in ("sample_name", "TrackID")
        if key in df_tracks.columns and key in df_umap.columns
    ]
    if "TrackID" not in cluster_merge_keys:
        raise ValueError(
            "Cannot attach ClusterID to tracks: 'TrackID' is missing from the "
            "track features or the UMAP frame."
        )
    if "sample_name" not in cluster_merge_keys:
        print(
            "  Warning: no 'sample_name' column to join clusters on; TrackIDs "
            "shared between samples may be assigned the wrong ClusterID."
        )
    df_tracks = pd.merge(
        df_tracks,
        df_umap[cluster_merge_keys + ["ClusterID"]],
        on=cluster_merge_keys,
        how="left",
    )
    df_tracks.to_csv(df_clust_tracks_out_path, sep=",", index=False)
    return()


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_tcell_analysis(
    config=None,
    output_dir=None,
    df_tracks_path=None,
    df_tracks_summarized_path=None,
    cell_type="tcell",
    columns_to_use=None,
    columns_to_normalize=None,
    umap_minimal_distance=None,
    umap_n_neighbors=None,
    nr_of_clusters=None,
    cluster_percentage_group_by=None,
    plot_results=True,
    seed=42,
    output_subdir_name="results",
    clear_outputs=True,
    feature_scaling_preset=None,
    min_track_length=None,
    max_track_length=None,
    contact_cols=None,
    reuse_dtw=True,
):
    print(f"--------------- Performing {cell_type} behavioral analysis ---------------")
    start_time = time.time()

    if output_dir is None:
        output_dir = config["output_dir"]
    if feature_scaling_preset is None and config is not None:
        feature_scaling_preset = config.get("feature_scaling_preset", None)

    analysis_outdir = Path(output_dir, "analysis", cell_type)
    feature_outdir = Path(analysis_outdir, "track_features")
    analysis_outdir.mkdir(parents=True, exist_ok=True)
    feature_outdir.mkdir(parents=True, exist_ok=True)

    if df_tracks_path is None:
        df_tracks_path = Path(feature_outdir, f"BEHAV3D_{cell_type}_combined_track_features_filtered.csv")
    if df_tracks_summarized_path is None:
        df_tracks_summarized_path = Path(feature_outdir, f"BEHAV3D_{cell_type}_combined_track_features_summarized.csv")

    df_tracks = pd.read_csv(df_tracks_path, low_memory=False)
    if Path(df_tracks_summarized_path).exists():
        df_tracks_summarized = pd.read_csv(df_tracks_summarized_path, low_memory=False)
    else:
        df_tracks_summarized = summarize_feature_dtw_tracks(df_tracks)
    df_tracks = df_tracks.sort_values(by=["sample_name", "TrackID", "relative_time"])

    if min_track_length is not None or max_track_length is not None:
        df_tracks = filter_feature_dtw_track_lengths(
            df_tracks,
            min_track_length=min_track_length,
            max_track_length=max_track_length,
        )
        df_tracks_summarized = summarize_feature_dtw_tracks(df_tracks)

    if df_tracks_summarized["track_length"].nunique() != 1:
        print("Warning: The track lengths are not cut to similar length, this might influence dynamic time warping")
        print("Set 'min_track_length' and 'max_track_length' to the same value to create equal tracks")

    # Resolve the feature defaults now that the frame is loaded: the contact
    # columns can only be named once we can see them (they are per interacting
    # partner, e.g. `organoid1_contact`), so they are detected rather than
    # hardcoded.
    if columns_to_normalize is None:
        columns_to_normalize = list(_KINEMATIC_FEATURES)
    if columns_to_use is None:
        columns_to_use = (
            list(_KINEMATIC_FEATURES)
            + _detect_contact_feature_cols(df_tracks.columns)
        )

    if feature_scaling_preset is None:
        non_wildcard_cols_to_normalize = []
        for col in columns_to_normalize:
            non_wildcard_cols_to_normalize += expand_column_patterns(col, df_tracks.columns)
        df_tracks = normalize_track_features(df_tracks, columns=non_wildcard_cols_to_normalize)
        dtw_features = [x if x not in columns_to_normalize else f"z_{x}" for x in columns_to_use]
        plot_feature_cols = _resolve_selected_plot_feature_columns(
            df_tracks_summarized=df_tracks_summarized,
            df_tracks=df_tracks,
            selected_features=columns_to_use,
        )
    elif feature_scaling_preset == "original_behav3d":
        if contact_cols is None:
            contact_cols = _detect_contact_feature_cols(df_tracks.columns)
        df_tracks, dtw_features = apply_original_behav3d_feature_scaling(
            df_tracks,
            cell_type=cell_type,
            contact_cols=contact_cols,
        )
        plot_feature_cols = _resolve_selected_plot_feature_columns(
            df_tracks_summarized=df_tracks_summarized,
            df_tracks=df_tracks,
            selected_features=[
                "mean_square_displacement",
                "speed",
                "mean_dead_dye",
            ] + list(contact_cols),
        )
    else:
        raise ValueError(
            "Invalid feature_scaling_preset. Supported values are None and 'original_behav3d'."
        )

    with _timed_stage("feature-dtw", "DTW distances"):
        dtw_distance_matrix = calculate_dtw(
            df_tracks,
            features=dtw_features,
            cache_dir=_dtw_cache_outfolder(output_dir, cell_type) if reuse_dtw else None,
        )

    with _timed_stage("feature-dtw", "UMAP"):
        umap_embedding = fit_umap(
            dtw_distance_matrix=dtw_distance_matrix,
            umap_n_neighbors=umap_n_neighbors,
            umap_minimal_distance=umap_minimal_distance,
            random_state=seed,
        )

    with _timed_stage("feature-dtw", "K-means clustering and plots"):
        df_clusters = cluster_umap(
            umap_embedding=umap_embedding,
            output_dir=output_dir,
            nr_of_clusters=nr_of_clusters,
            df_tracks=df_tracks,
            df_tracks_summarized=df_tracks_summarized,
            cell_type=cell_type,
            cluster_percentage_group_by=cluster_percentage_group_by,
            plot_results=plot_results,
            random_state=seed,
            output_subdir_name=output_subdir_name,
            clear_outputs=clear_outputs,
            plot_feature_cols=plot_feature_cols,
        )
    end_time = time.time()
    h, m, s = format_time(start_time, end_time)
    print(f"### DONE - elapsed time: {h}:{m:02}:{s:02}\n")
    return df_clusters


# ---------------------------------------------------------------------------
# Path helpers and QC wrapper (unchanged from before)
# ---------------------------------------------------------------------------

def _feature_dtw_outdir(output_dir, cell_type):
    return _resolve_track_paths(output_dir, cell_type).original_behav3d_outfolder


def _feature_dtw_raw_outdir(output_dir, cell_type):
    """Where the untouched, first-pass clustering output lives (unnamed clusters)."""
    return _feature_dtw_outdir(output_dir, cell_type) / "raw"


def _feature_dtw_clustered_csv_path(output_dir, cell_type):
    return _feature_dtw_raw_outdir(output_dir, cell_type) / f"BEHAV3D_{cell_type}_combined_track_features_clustered.csv"


def _feature_dtw_umap_csv_path(output_dir, cell_type):
    return _feature_dtw_raw_outdir(output_dir, cell_type) / f"BEHAV3D_{cell_type}_UMAP_clusters.csv"


def _original_behav3d_track_adata_path(output_dir, cell_type):
    """Track-level h5ad (one row per track) that the rename dialog edits."""
    return _feature_dtw_outdir(output_dir, cell_type).parent / get_dtaidistance_track_trajectories_filename(cell_type)


def _original_behav3d_timepoints_path(output_dir, cell_type):
    """Per-timepoint h5ad of the clustered frames; the backprojection source.

    Lives next to raw/ (not inside it) so raw/ keeps only first-run outputs.
    """
    return _feature_dtw_outdir(output_dir, cell_type) / f"BEHAV3D_{cell_type}_original_behav3d_timepoints.h5ad"


def _feature_dtw_rename_mapping_path(output_dir, cell_type):
    return _feature_dtw_outdir(output_dir, cell_type) / f"feature_dtw_cluster_names_{cell_type}.yml"


def _load_feature_dtw_name_mapping(output_dir, cell_type):
    mapping_path = _feature_dtw_rename_mapping_path(output_dir, cell_type)
    if not mapping_path.exists():
        return {}
    try:
        with mapping_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        mapping = data.get("cluster_names", data)
        if not isinstance(mapping, dict):
            return {}
        return {str(k): str(v) for k, v in mapping.items()}
    except Exception:
        return {}


def _load_feature_dtw_cluster_colors(output_dir, cell_type):
    mapping_path = _feature_dtw_rename_mapping_path(output_dir, cell_type)
    if not mapping_path.exists():
        return {}
    try:
        with mapping_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        colors = data.get("cluster_colors", {})
        if not isinstance(colors, dict):
            return {}
        return {str(k): str(v) for k, v in colors.items()}
    except Exception:
        return {}


def _load_feature_dtw_cluster_order(output_dir, cell_type):
    """User-defined display order for original-BEHAV3D cluster names, or [] if none saved."""
    mapping_path = _feature_dtw_rename_mapping_path(output_dir, cell_type)
    if not mapping_path.exists():
        return []
    try:
        with mapping_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        order = data.get("cluster_order", [])
        if not isinstance(order, (list, tuple)):
            return []
        return [str(x) for x in order]
    except Exception:
        return []


def _feature_dtw_plot_info_cols(df, cell_type=None):
    """Real behavioral feature columns to display on the UMAP/heatmap QC pages.

    Must mirror the feature set the original BEHAV3D clustering was run on —
    plotting identifier/embedding columns (TrackID, UMAP1, UMAP2) here would
    show those instead of actual behavioral features in the cluster heatmap.

    Contact columns are detected from ``df`` (one per interacting partner)
    rather than assumed to be ``organoid_contact``/``<cell_type>_contact``.
    ``cell_type`` is kept for call-site compatibility and is no longer needed
    to pick them.

    The only caller passes the *summarized* UMAP frame, where each feature is
    stored as its per-track mean (``mean_speed``), so the kinematic names fall
    back to their ``mean_`` variant — the same convention
    ``_resolve_selected_plot_feature_columns`` uses. Without that fallback none
    of the three resolved and the QC pages showed metadata only.
    """
    preferred = ["sample_name"]
    for feature in _KINEMATIC_FEATURES:
        if feature in df.columns:
            preferred.append(feature)
        elif f"mean_{feature}" in df.columns:
            preferred.append(f"mean_{feature}")
    preferred += _detect_contact_feature_cols(df.columns)
    return [col for col in preferred if col and col in df.columns]


def _recorded_plot_info_cols(df, output_dir, cell_type):
    """Columns to plot for the features the saved run was clustered on.

    Runs saved without a feature record fall back to the original BEHAV3D set.
    """
    path = _feature_dtw_raw_outdir(output_dir, cell_type) / _PLOT_FEATURES_FILENAME.format(
        cell_type=cell_type
    )
    if not path.exists():
        print(
            "  Note: this run did not record its features; plotting the original BEHAV3D set. "
            "Re-run the clustering to plot your own selection."
        )
        return _feature_dtw_plot_info_cols(df, cell_type=cell_type)
    features = json.loads(path.read_text(encoding="utf-8"))
    return [col for col in dict.fromkeys(["sample_name"] + features) if col in df.columns]


def _feature_dtw_sample_cols(df):
    sample_cols = [col for col in ["sample_name"] if col in df.columns]
    return sample_cols if len(sample_cols) > 0 else None


def _compute_feature_dtw_cluster_percentages(df_umap, cell_type, cluster_percentage_group_by=None):
    """Per-sample (and optionally per-group) cluster percentages.

    Shared by `cluster_umap` (raw run) and `_save_feature_dtw_quality_control`
    (Create Diagnostics) so both produce the same grouping/columns.
    """
    all_line_cols = [c for c in df_umap.columns if c.endswith("_line_condition")]
    this_cell_line_cols = [c for c in all_line_cols if f"_{cell_type}_" in c]
    other_line_cols = [c for c in all_line_cols if c not in this_cell_line_cols]
    line_cols = this_cell_line_cols + other_line_cols

    if cluster_percentage_group_by is None:
        cluster_percentage_groups = []
    elif isinstance(cluster_percentage_group_by, str):
        cluster_percentage_groups = [cluster_percentage_group_by]
    else:
        cluster_percentage_groups = list(cluster_percentage_group_by)
    extra_group_cols = [
        col for col in cluster_percentage_groups
        if col in df_umap.columns and col not in line_cols
    ]

    group_cols_sample = line_cols + extra_group_cols + ["sample_name", "ClusterID"]
    group_cols_sample_only = line_cols + extra_group_cols + ["sample_name"]

    df_clust_perc = (
        df_umap
        .groupby(group_cols_sample, observed=True)
        .size()
        .reset_index(name="count")
    )
    sample_totals = (
        df_clust_perc
        .groupby(group_cols_sample_only, observed=True)["count"]
        .sum()
        .reset_index(name="sample_total")
    )
    combo_totals = (
        df_clust_perc
        .groupby(line_cols, observed=True)["count"]
        .sum()
        .reset_index(name="combo_total")
    ) if line_cols else None

    df_clust_perc = df_clust_perc.merge(sample_totals, how="left", on=group_cols_sample_only)
    if combo_totals is not None:
        df_clust_perc = df_clust_perc.merge(combo_totals, how="left", on=line_cols)
    df_clust_perc["percentage"] = df_clust_perc["count"] / df_clust_perc["sample_total"]
    return df_clust_perc.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cluster display (names / colors / order) and backprojection source
# ---------------------------------------------------------------------------

_ORIGINAL_BEHAV3D_METHOD = "original_behav3d_feature_dtw"
_ORIGINAL_CLUSTER_KEY = "ClusterID"
_TRACK_KEY_COLS = ["sample_name", "TrackID"]


def _default_feature_dtw_cluster_colors(labels):
    """Default per-cluster colors: the same ones the rename dialog shows."""
    return _normalize_label_color_map([str(x) for x in labels])


def _resolve_feature_dtw_cluster_display(labels, colors=None, order=None):
    """(display order, label -> hex color) for the clusters present in `labels`."""
    present = sorted(
        {str(v) for v in pd.Series(labels).dropna().tolist()}, key=_mixed_label_sort_key,
    )
    ordered = _apply_state_order(present, order)
    return ordered, _normalize_label_color_map(ordered, colors=colors)


def _feature_dtw_track_index(df):
    """`TrackID--sample_name` keys, the index of the original-BEHAV3D track h5ad."""
    track = df["TrackID"] if "TrackID" in df.columns else pd.Series(range(len(df)), index=df.index)
    sample = df["sample_name"] if "sample_name" in df.columns else pd.Series([""] * len(df), index=df.index)
    return pd.Index(track.astype(str) + "--" + sample.astype(str), dtype=object)


def _load_original_behav3d_track_adata(output_dir, cell_type):
    """Saved original-BEHAV3D track h5ad, or None when absent or from another method."""
    path = _original_behav3d_track_adata_path(output_dir, cell_type)
    if not path.exists():
        return None
    try:
        adata = read_h5ad_locked(path)
    except Exception as exc:
        print(f"  Warning: could not read {path} ({exc}); using the raw cluster names instead.")
        return None
    meta = adata.uns.get("dtai_trajectory_clustering", {}) or {}
    if meta.get("method") != _ORIGINAL_BEHAV3D_METHOD:
        return None
    return adata


def _feature_dtw_plot_frame_from_adata(df_umap, adata_tracks):
    """Raw UMAP rows relabelled with the (possibly renamed) clusters stored in the h5ad.

    Returns (plot frame, colors, order). Colors and order come from
    adata.uns["classification"], which the rename dialogs write.
    """
    labels = adata_tracks.obs[_ORIGINAL_CLUSTER_KEY]
    labels = labels[labels.notna()].astype(str)
    mapped = pd.Series(
        _feature_dtw_track_index(df_umap).map(labels.to_dict()), index=df_umap.index, dtype=object,
    )
    n_missing = int(mapped.isna().sum())
    if n_missing:
        print(f"  Warning: {n_missing} track(s) in the raw UMAP table have no cluster in the h5ad; skipped.")
    df_plot = df_umap.loc[mapped.notna()].copy()
    order, colors = _resolve_feature_dtw_cluster_display(
        mapped.dropna(),
        colors=_get_classification_state_colors(adata_tracks, _ORIGINAL_CLUSTER_KEY),
        order=_get_classification_state_order(adata_tracks, _ORIGINAL_CLUSTER_KEY),
    )
    df_plot[_ORIGINAL_CLUSTER_KEY] = pd.Categorical(mapped.loc[df_plot.index], categories=order)
    return df_plot, colors, order


def _feature_dtw_plot_frame_legacy(df_umap, output_dir, cell_type):
    """Old projects without a track h5ad: names from ClusterName, colors/order from the YAML."""
    if "ClusterName" in df_umap.columns:
        labels = df_umap["ClusterName"].astype(str)
    elif _ORIGINAL_CLUSTER_KEY in df_umap.columns:
        labels = df_umap[_ORIGINAL_CLUSTER_KEY].astype(str)
    else:
        raise ValueError("Original BEHAV3D UMAP CSV is missing ClusterID.")
    order, colors = _resolve_feature_dtw_cluster_display(
        labels,
        colors=_load_feature_dtw_cluster_colors(output_dir, cell_type),
        order=_load_feature_dtw_cluster_order(output_dir, cell_type),
    )
    df_plot = df_umap.copy()
    df_plot[_ORIGINAL_CLUSTER_KEY] = pd.Categorical(labels, categories=order)
    return df_plot, colors, order


def _write_original_behav3d_timepoints(output_dir, cell_type):
    """Save the clustered frames (raw/..._clustered.csv) as an obs-only per-timepoint h5ad.

    Returns (path, per-track frame windows), or (None, None) when the CSV is
    missing or lacks sample_name/TrackID/position_t.
    """
    import anndata as ad

    clustered_csv = _feature_dtw_clustered_csv_path(output_dir, cell_type)
    if not clustered_csv.exists():
        return None, None
    df = pd.read_csv(clustered_csv, low_memory=False)
    required = _TRACK_KEY_COLS + ["position_t"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  Warning: cannot enable backprojection, {clustered_csv.name} lacks {missing}.")
        return None, None
    # Keys plus numeric/boolean features only: free-text or mixed columns (e.g. a
    # flag with gaps, read back as object) cannot be written to h5ad. The raw
    # ClusterID is left out because it goes stale after a rename; backprojection
    # reads the cluster from the track h5ad instead.
    features = [
        c for c in df.columns
        if c not in required and c != _ORIGINAL_CLUSTER_KEY and pd.api.types.is_numeric_dtype(df[c])
    ]
    obs = df[required + features].reset_index(drop=True)
    obs["sample_name"] = obs["sample_name"].astype(str)
    obs.index = pd.Index([str(i) for i in range(len(obs))], dtype=object)
    path = _original_behav3d_timepoints_path(output_dir, cell_type)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_adata(ad.AnnData(X=np.zeros((len(obs), 0), dtype=float), obs=obs), path, compression="gzip")
    windows = (
        df.groupby(_TRACK_KEY_COLS, observed=True)["position_t"]
        .agg(position_t_min="min", position_t_max="max")
        .reset_index()
    )
    return path, windows


def _attach_frame_windows(adata_tracks, windows):
    """Add position_t_min/max so backprojection colors only the clustered frames."""
    by_key = windows.set_index(_feature_dtw_track_index(windows))
    keys = pd.Index(adata_tracks.obs_names.astype(str))
    for col in ("position_t_min", "position_t_max"):
        adata_tracks.obs[col] = by_key[col].reindex(keys).to_numpy()


def _clustering_meta(adata_tracks):
    return dict(adata_tracks.uns.get("dtai_trajectory_clustering", {}) or {})


def _update_clustering_meta(adata_tracks, **values):
    meta = _clustering_meta(adata_tracks)
    meta.update(values)
    adata_tracks.uns["dtai_trajectory_clustering"] = meta


def _attach_backprojection_source(adata_tracks, output_dir, cell_type):
    """Per-frame file + clustered frame windows; True when `adata_tracks` changed."""
    src = _clustering_meta(adata_tracks).get("source_adata_full_path")
    if src and Path(str(src)).exists() and "position_t_min" in adata_tracks.obs.columns:
        return False
    path, windows = _write_original_behav3d_timepoints(output_dir, cell_type)
    if path is None:
        return False
    _attach_frame_windows(adata_tracks, windows)
    _update_clustering_meta(adata_tracks, source_adata_full_path=str(path))
    return True


def _migrate_legacy_notebook_names(adata_tracks, output_dir, cell_type):
    """Older notebook renames kept names/colors/order in a YAML and raw/ CSVs, not
    in the h5ad. Copy them into the h5ad once; True when `adata_tracks` changed."""
    if _clustering_meta(adata_tracks).get("legacy_names_migrated"):
        return False
    names = _load_feature_dtw_name_mapping(output_dir, cell_type)
    if names and _feature_dtw_umap_csv_path(output_dir, cell_type).exists():
        raw_ids = _raw_cluster_ids_for_tracks(output_dir, cell_type, adata_tracks)
        current = adata_tracks.obs[_ORIGINAL_CLUSTER_KEY].astype(object)
        never_renamed = all(str(c) == r for r, c in zip(raw_ids, current) if pd.notna(r) and pd.notna(c))
        if never_renamed:
            _relabel_by_raw_id(
                adata_tracks, raw_ids, names,
                order=_load_feature_dtw_cluster_order(output_dir, cell_type),
                preset_colors=_load_feature_dtw_cluster_colors(output_dir, cell_type),
            )
    _update_clustering_meta(adata_tracks, legacy_names_migrated=True)
    return True


def ensure_original_behav3d_backprojection_source(adata_tracks, output_dir, cell_type):
    """Bring an original-BEHAV3D track h5ad up to date.

    - copies names from older notebook renames into the h5ad (once);
    - marks it as having no behavioral states (the state-based classifier needs them);
    - makes it backprojectable: writes the per-frame file of the clustered
      frames, adds each track's frame window and records the file as
      `source_adata_full_path`.

    Returns True when `adata_tracks` was changed (the caller should save it).
    """
    meta = _clustering_meta(adata_tracks)
    if meta.get("method") != _ORIGINAL_BEHAV3D_METHOD:
        return False
    changed = _migrate_legacy_notebook_names(adata_tracks, output_dir, cell_type)
    if meta.get("has_behavioral_states", True):
        _update_clustering_meta(adata_tracks, has_behavioral_states=False)
        changed = True
    return _attach_backprojection_source(adata_tracks, output_dir, cell_type) or changed


def _raw_cluster_ids_for_tracks(output_dir, cell_type, adata_tracks):
    """First-run (raw/) ClusterID of every track in `adata_tracks`, as strings."""
    raw = pd.read_csv(
        _feature_dtw_umap_csv_path(output_dir, cell_type),
        usecols=["TrackID", "sample_name", _ORIGINAL_CLUSTER_KEY],
        low_memory=False,
    )
    by_key = pd.Series(raw[_ORIGINAL_CLUSTER_KEY].astype(str).to_numpy(), index=_feature_dtw_track_index(raw))
    return by_key.reindex(pd.Index(adata_tracks.obs_names.astype(str)))


def _current_name_by_raw_id(raw_ids, current):
    """First-run cluster id -> the name that cluster carries now."""
    names = {}
    for raw_id, label in zip(raw_ids, current):
        if pd.notna(raw_id) and pd.notna(label):
            names.setdefault(str(raw_id), str(label))
    return names


def _relabel_by_raw_id(adata, raw_ids, mapping, order=None, preset_colors=None):
    """Rename clusters in memory by first-run id; colors follow their cluster.

    Ids left out of `mapping` keep their current name. `preset_colors`
    (keyed by new name) take priority over the carried-over colors.
    """
    mapping = {str(k): str(v) for k, v in dict(mapping).items()}
    current = adata.obs[_ORIGINAL_CLUSTER_KEY].astype(object)
    current_name = _current_name_by_raw_id(raw_ids, current)
    new_labels = [
        mapping.get(str(r), current_name.get(str(r), c)) if pd.notna(r) else c
        for r, c in zip(raw_ids, current)
    ]
    old_colors = _get_classification_state_colors(adata, _ORIGINAL_CLUSTER_KEY)
    carried = {}
    for raw_id, name in current_name.items():
        if name in old_colors:
            carried.setdefault(mapping.get(raw_id, name), old_colors[name])
    carried.update({str(k): v for k, v in dict(preset_colors or {}).items()})
    ordered, colors = _resolve_feature_dtw_cluster_display(new_labels, colors=carried, order=order)
    adata.obs[_ORIGINAL_CLUSTER_KEY] = pd.Categorical(new_labels, categories=ordered)
    _set_classification_state_colors(adata, _ORIGINAL_CLUSTER_KEY, colors)
    _set_classification_state_order(adata, _ORIGINAL_CLUSTER_KEY, ordered)


def _require_original_behav3d_track_adata(output_dir, cell_type):
    adata = _load_original_behav3d_track_adata(output_dir, cell_type)
    if adata is None or _ORIGINAL_CLUSTER_KEY not in adata.obs.columns:
        raise FileNotFoundError(
            "No readable original BEHAV3D trajectory result at "
            f"{_original_behav3d_track_adata_path(output_dir, cell_type)}. Run the original BEHAV3D clustering first."
        )
    return adata


def original_behav3d_rename_state(output_dir, cell_type):
    """(first-run id -> current name, saved display order) for the notebook rename
    panel, read from the track h5ad so names set in napari show up too.
    None when there is no track h5ad yet."""
    adata = _load_original_behav3d_track_adata(output_dir, cell_type)
    if adata is None or _ORIGINAL_CLUSTER_KEY not in adata.obs.columns:
        return None
    raw_ids = _raw_cluster_ids_for_tracks(output_dir, cell_type, adata)
    names = _current_name_by_raw_id(raw_ids, adata.obs[_ORIGINAL_CLUSTER_KEY].astype(object))
    return names, _get_classification_state_order(adata, _ORIGINAL_CLUSTER_KEY)


def apply_original_behav3d_rename(output_dir, cell_type, mapping, order=None):
    """Rename original-BEHAV3D clusters in the track h5ad and save it.

    `mapping` is keyed by the first-run (raw/) cluster id, as the notebook
    rename panel lists them; ids left out keep their current name. Each
    cluster keeps its color through the rename. raw/ is not modified.
    """
    adata = _require_original_behav3d_track_adata(output_dir, cell_type)
    raw_ids = _raw_cluster_ids_for_tracks(output_dir, cell_type, adata)
    _relabel_by_raw_id(adata, raw_ids, mapping, order=order)
    out_path = _original_behav3d_track_adata_path(output_dir, cell_type)
    write_adata(adata, out_path, compression="gzip")
    _save_adata_obs_csv(adata, out_path)
    return adata


def _feature_dtw_qc_plot_frame(df_umap, output_dir, cell_type, adata_tracks=None):
    """(plot frame, colors, order): from the track h5ad when there is one, else
    from the older ClusterName column / YAML."""
    if adata_tracks is None:
        adata_tracks = _load_original_behav3d_track_adata(output_dir, cell_type)
        if adata_tracks is not None:
            # Old projects: pick up names from earlier notebook renames.
            _migrate_legacy_notebook_names(adata_tracks, output_dir, cell_type)
    if adata_tracks is not None and _ORIGINAL_CLUSTER_KEY in adata_tracks.obs.columns:
        return _feature_dtw_plot_frame_from_adata(df_umap, adata_tracks)
    return _feature_dtw_plot_frame_legacy(df_umap, output_dir, cell_type)


def _save_feature_dtw_quality_control(
    output_dir, cell_type, *, adata_tracks=None, outfolder=None,
    cluster_percentage_group_by=None, proportions_outfolder=None,
):
    """Regenerate the original-BEHAV3D QC plots ("Create diagnostics").

    Reads the raw clustered UMAP CSV (behavioral_trajectories/original_behav3d/raw/)
    and writes the refreshed plots — reflecting any cluster renaming — directly
    into behavioral_trajectories/original_behav3d/ (unless `outfolder` overrides it).
    The cluster-percentage (proportion) plot is written into `proportions_outfolder`
    when given (e.g. the shared behavioral_trajectories/behavior_proportions folder),
    falling back to `qc_outdir` otherwise.

    Cluster names, colors and order come from the track h5ad (`adata_tracks`, or
    the saved one when not given): `obs["ClusterID"]` and
    `adata.uns["classification"]`, which the rename dialogs write. Projects
    without that h5ad fall back to the older ClusterName column / YAML mapping.
    Files in raw/ are only read, never written.
    """
    outdir = _feature_dtw_outdir(output_dir, cell_type)
    qc_outdir = outdir if outfolder is None else Path(outfolder)
    qc_outdir.mkdir(parents=True, exist_ok=True)
    prop_outdir = qc_outdir if proportions_outfolder is None else Path(proportions_outfolder)
    prop_outdir.mkdir(parents=True, exist_ok=True)
    umap_csv = _feature_dtw_umap_csv_path(output_dir, cell_type)
    if not umap_csv.exists():
        raise FileNotFoundError(f"Original BEHAV3D UMAP CSV not found: {umap_csv}")

    df_plot, cluster_colors, cluster_order = _feature_dtw_qc_plot_frame(
        pd.read_csv(umap_csv, low_memory=False), output_dir, cell_type, adata_tracks,
    )
    sample_cols = _feature_dtw_sample_cols(df_plot)
    info_cols = _recorded_plot_info_cols(df_plot, output_dir, cell_type)
    cluster_umap_path = qc_outdir / f"BEHAV3D_{cell_type}_UMAP_clusters.pdf"
    heatmap_path = qc_outdir / f"BEHAV3D_{cell_type}_UMAP_cluster_feature_heatmap.pdf"
    perc_prefix = prop_outdir / f"BEHAV3D_{cell_type}_UMAP_cluster_percentages"

    plot_feature_umap(
        df_umap=df_plot,
        info_cols=info_cols,
        sample_cols=sample_cols,
        outpath=cluster_umap_path,
        rows_per_page=4,
        nr_cols=2,
        rows_first_img=2,
        figsize=(8.27, 11.69),
        plot_results=False,
        cluster_colors=cluster_colors,
        cluster_order=cluster_order,
    )
    plot_clustering_feature_heatmap(
        df_plot,
        info_cols,
        sample_cols,
        heatmap_path,
        rows_per_page=7,
        nr_cols=2,
        figsize=(8.27, 11.69),
        plot_results=False,
        cluster_colors=cluster_colors,
        cluster_order=cluster_order,
    )
    df_clust_perc = _compute_feature_dtw_cluster_percentages(
        df_plot, cell_type, cluster_percentage_group_by=cluster_percentage_group_by,
    )
    df_clust_perc.to_csv(perc_prefix.with_suffix(".csv"), index=False)
    plot_cluster_percentage_bars(
        df_clust_perc, perc_prefix, group_cols=cluster_percentage_group_by, plot_results=False,
        cluster_colors=cluster_colors, saved_cluster_order=cluster_order,
    )

    return {
        "umap_pdf": str(cluster_umap_path),
        "heatmap_pdf": str(heatmap_path),
        "percentages_pdf": str(perc_prefix.with_suffix(".pdf")),
    }


def _create_original_behav3d_adata(output_dir, cell_type):
    """Create and save an AnnData h5ad wrapping original BEHAV3D feature-DTW cluster results.

    Reads the UMAP clusters CSV produced by run_tcell_analysis and packages it
    as an AnnData so the rest of the pipeline (rename dialog, backprojection,
    napari track-adata loading) can work with original BEHAV3D results the same
    way it works with the dtaidistance method.

    The file is saved to:
        behavioral_trajectories/BEHAV3D_{cell_type}_behavioral_trajectories.h5ad
    """
    import anndata as ad

    umap_csv = _feature_dtw_umap_csv_path(output_dir, cell_type)
    if not umap_csv.exists():
        raise FileNotFoundError(
            f"Original BEHAV3D UMAP CSV not found: {umap_csv}. "
            "Run the original BEHAV3D feature-DTW step first."
        )

    df = pd.read_csv(umap_csv, low_memory=False)
    obs = df.copy()
    obs.index = _feature_dtw_track_index(obs)
    obs.index.name = None

    umap_cols = [c for c in ["UMAP1", "UMAP2"] if c in obs.columns]
    if umap_cols:
        X = obs[umap_cols].to_numpy(dtype=float)
        obs = obs.drop(columns=umap_cols)
    else:
        X = np.zeros((len(obs), 0), dtype=float)

    if "ClusterID" in obs.columns:
        obs["ClusterID"] = _categorical_natural_sorted(obs["ClusterID"])

    adata = ad.AnnData(X=X, obs=obs)
    adata.uns["dtai_trajectory_clustering"] = {
        "method": _ORIGINAL_BEHAV3D_METHOD,
        "cluster_key": _ORIGINAL_CLUSTER_KEY,
        "has_behavioral_states": False,
        # A fresh run starts from numbered clusters; old YAML names do not apply.
        "legacy_names_migrated": True,
    }
    if _ORIGINAL_CLUSTER_KEY in obs.columns:
        _set_classification_state_colors(
            adata,
            _ORIGINAL_CLUSTER_KEY,
            _default_feature_dtw_cluster_colors(obs[_ORIGINAL_CLUSTER_KEY].cat.categories),
        )
    try:
        _attach_backprojection_source(adata, output_dir, cell_type)
    except Exception as exc:  # backprojection is optional; never lose the clustering result
        print(f"  Warning: backprojection data could not be prepared ({exc}).")

    out_path = _original_behav3d_track_adata_path(output_dir, cell_type)
    write_adata(adata, out_path, compression="gzip")
    _save_adata_obs_csv(adata, out_path)
    print(f"- Saved original BEHAV3D AnnData ({len(adata)} tracks) to {out_path}")
    return adata
