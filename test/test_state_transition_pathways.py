"""Pathway trees in `save_state_transition_report`: full routes of bouts stay apart, even when the
one-step transition matrix can't tell them apart.
"""
import os
import re

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/behav3d-mpl-cache")

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg", force=True)

from behav3d.analysis.behavior.state.visualization.plots.pathway_tree import (
    _build_tree,
    compute_state_pathways,
    plot_state_pathway_tree,
)
from behav3d.analysis.behavior.state.visualization.plots.state_transitions import (
    compute_cluster_transition_matrix,
    save_state_transition_report,
)

_STATE_COL = "full_behavioral_state"


def _build_adata(tracks):
    """AnnData from a list of per-timepoint state lists, one per track."""
    rows = [
        {"sample_name": "s1", "TrackID": track_id, "position_t": t, _STATE_COL: state}
        for track_id, states in enumerate(tracks)
        for t, state in enumerate(states)
    ]
    obs = pd.DataFrame(rows)
    obs.index = obs.index.astype(str)
    return ad.AnnData(obs=obs)


def _pathways(tracks, **kwargs):
    return compute_state_pathways(_build_adata(tracks), _STATE_COL, **kwargs)


def _row(pathways, path_str, ended=False):
    rows = pathways[(pathways["path_str"] == path_str) & (pathways["ended"] == ended)]
    assert len(rows) == 1, f"{path_str} (ended={ended}): {len(rows)} rows"
    return rows.iloc[0]


def _no_self_probs(tracks):
    _, probs = compute_cluster_transition_matrix(
        _build_adata(tracks), _STATE_COL, plot=False, only_transitions=True,
    )
    return probs


def test_routes_differ_where_the_transition_matrix_cannot_tell():
    passing_through = [list("abc"), list("cba")]
    going_back = [list("aba"), list("cbc")]

    pd.testing.assert_frame_equal(_no_self_probs(passing_through), _no_self_probs(going_back))

    through = _pathways(passing_through)
    back = _pathways(going_back)
    # Two starting points in a each: the other one is the last bout of its track.
    assert _row(through, "a > b > c")["probability"] == 0.5
    assert "a > b > a" not in set(through["path_str"])
    assert _row(back, "a > b > a")["probability"] == 0.5
    assert "a > b > c" not in set(back["path_str"])


def test_probability_is_a_share_of_starting_points_with_track_ends_kept():
    # Starting points in a: 3 (one track ends right there). Two continue to b, then split.
    pathways = _pathways([list("abc"), list("aba")])
    assert _row(pathways, "a")["count"] == 3
    assert _row(pathways, "a > b")["probability"] == pytest.approx(2 / 3)
    assert _row(pathways, "a > b > c")["probability"] == pytest.approx(1 / 3)
    assert _row(pathways, "a > b > c")["conditional_probability"] == pytest.approx(1 / 2)
    assert _row(pathways, "a", ended=True)["probability"] == pytest.approx(1 / 3)


def test_branches_add_up_at_every_split():
    rng = np.random.default_rng(0)
    tracks = [list(rng.choice(list("abcd"), size=rng.integers(1, 15))) for _ in range(60)]
    pathways = _pathways(tracks, pathway_length=4)
    for row in pathways[~pathways["ended"] & (pathways["n_states"] < 4)].itertuples():
        children = pathways[
            pathways["path"].map(lambda p: p[:row.n_states] == row.path)
            & (
                (~pathways["ended"] & (pathways["n_states"] == row.n_states + 1))
                | (pathways["ended"] & (pathways["n_states"] == row.n_states))
            )
        ]
        assert children["conditional_probability"].sum() == pytest.approx(1.0)
        assert children["count"].sum() == row.count


def test_first_split_without_track_ends_matches_the_no_self_matrix():
    rng = np.random.default_rng(1)
    tracks = [list(rng.choice(list("abc"), size=rng.integers(2, 20))) for _ in range(40)]
    pathways = _pathways(tracks)
    probs = _no_self_probs(tracks)
    pairs = pathways[(pathways["n_states"] == 2) & ~pathways["ended"]]
    for start, group in pairs.groupby("start_state"):
        shares = group["count"] / group["count"].sum()
        for path, share in zip(group["path"], shares):
            assert share == pytest.approx(probs.loc[start, path[1]])


def test_runs_within_a_state_are_one_bout():
    pathways = _pathways([list("aaabbbccc")])
    assert _row(pathways, "a > b > c")["count"] == 1
    assert _row(pathways, "a")["count"] == 1


def test_missing_state_splits_the_route():
    pathways = _pathways([["a", "b", None, "c", "d"]])
    assert "a > b > c" not in set(pathways["path_str"])
    assert _row(pathways, "a > b", ended=True)["count"] == 1
    assert _row(pathways, "c > d", ended=True)["count"] == 1
    assert not pathways["path_str"].str.contains("nan|<NA>").any()


def test_n_tracks_counts_each_track_once():
    pathways = _pathways([list("abab"), list("abc")])
    row = _row(pathways, "a > b")
    assert row["count"] == 3
    assert row["n_tracks"] == 2


def test_pathway_length_below_two_is_rejected():
    with pytest.raises(ValueError):
        _pathways([list("ab")], pathway_length=1)


def test_start_states_follow_the_saved_order():
    pathways = _pathways([list("abc")], state_order=["c", "a", "b"])
    assert list(pathways["start_state"].drop_duplicates()) == ["c", "a", "b"]


def test_rare_branches_merge_into_other_but_stay_in_the_table():
    tracks = [list("abc")] * 18 + [list("abd"), list("abe")]
    pathways = _pathways(tracks)
    assert _row(pathways, "a > b > d")["count"] == 1

    tree = _build_tree(pathways[pathways["start_state"] == "a"], min_prob=0.08)
    b = tree.children[0]
    assert [child.label for child in b.children] == ["c", "other"]
    other = b.children[1]
    assert other.n_paths == 2
    assert other.count == 2
    assert other.probability == pytest.approx(0.1)
    assert not other.children


def test_most_likely_branch_comes_first_and_track_ended_after_the_states():
    tracks = [list("ab")] * 5 + [list("ac")] * 10 + [["a"]] * 20
    pathways = _pathways(tracks)
    tree = _build_tree(pathways[pathways["start_state"] == "a"], min_prob=0.0)
    assert [child.label for child in tree.children] == ["c", "b", "track ended"]


def test_plot_handles_long_names_deep_paths_and_small_cutoffs():
    rng = np.random.default_rng(2)
    names = ["a very long behavioural state name", "scanning", "engager", "static"]
    tracks = [list(rng.choice(names, size=rng.integers(1, 12))) for _ in range(50)]
    pathways = _pathways(tracks, pathway_length=5)
    for start in pathways["start_state"].unique():
        fig = plot_state_pathway_tree(pathways, start, min_prob=0.01)
        fig.canvas.draw()
        matplotlib.pyplot.close(fig)


def test_plot_rejects_a_state_without_pathways():
    pathways = _pathways([list("ab")])
    with pytest.raises(ValueError):
        plot_state_pathway_tree(pathways, "z")


def _pdf_page_count(path):
    data = open(path, "rb").read()
    return len(re.findall(rb"/Type\s*/Page\b", data))


def _run_report(tmp_path, tracks, **kwargs):
    return save_state_transition_report(
        adata=_build_adata(tracks),
        output_dir=tmp_path,
        state_col=_STATE_COL,
        include_circular_diagram=False,
        include_ngram_rankings=False,
        include_sankey_pairs=False,
        verbose=False,
        **kwargs,
    )


def test_report_adds_one_page_per_start_state_and_the_csv(tmp_path):
    tracks = [list("aabbcc"), list("ccbbaa")]
    off = _run_report(tmp_path / "off", tracks, include_pathway_trees=False)
    assert off["transition_pathways_csv"] is None
    assert not list((tmp_path / "off").rglob("transition_pathways.csv"))

    on = _run_report(tmp_path / "on", tracks)
    pages_off = _pdf_page_count(off["transition_matrix_heatmap_pdf"])
    assert _pdf_page_count(on["transition_matrix_heatmap_pdf"]) == pages_off + 3

    saved = pd.read_csv(on["transition_pathways_csv"])
    assert list(saved.columns) == [
        "start_state", "path", "n_states", "ended", "count",
        "probability", "conditional_probability", "n_tracks",
    ]
    assert "a > b > c" in set(saved["path"])


def test_report_counts_routes_after_the_min_bout_filter(tmp_path):
    # The single x would make a > x > a a route if it weren't merged into its neighbours first.
    tracks = [["a"] * 5 + ["x"] + ["a"] * 5 + ["b"] * 5]
    kept = _run_report(tmp_path / "kept", tracks)
    filtered = _run_report(tmp_path / "filtered", tracks, min_bout_length=2)
    assert "a > x > a" in set(pd.read_csv(kept["transition_pathways_csv"])["path"])
    paths = set(pd.read_csv(filtered["transition_pathways_csv"])["path"])
    assert "a > x > a" not in paths
    assert "a > b" in paths


def test_state_tab_settings_reach_the_report(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from qtpy.QtWidgets import QApplication

    import behav3d.napari._analysis  # noqa: F401  (resolves a circular import first)
    from behav3d.analysis.behavior.state.visualization.plots import state_transitions
    from behav3d.napari._single_cell import StateClassificationSubTab

    _app = QApplication.instance() or QApplication([])
    h5ad_path = tmp_path / "states.h5ad"
    _build_adata([list("aabbcc"), list("ccbbaa")]).write_h5ad(h5ad_path)

    received = {}
    real_report = state_transitions.save_state_transition_report

    def recording(*args, **kwargs):
        received.update(kwargs)
        return real_report(*args, **kwargs)

    monkeypatch.setattr(state_transitions, "save_state_transition_report", recording)

    loader = SimpleNamespace(output_dir=str(tmp_path), behav3d_parameters={}, metadata=None)
    tab = StateClassificationSubTab(viewer=None, metadata_loader=loader, cell_type_getter=lambda: "tcells")
    tab._bg = SimpleNamespace(is_running=lambda: False, run=lambda fn, on_done, **kwargs: on_done(fn()))
    tab._full_adata_path = lambda cell_type: h5ad_path
    tab.spin_state_transition_pathway_length.setValue(4)
    tab.spin_state_transition_pathway_min_prob.setValue(10.0)
    tab._on_state_transition()

    assert received["include_pathway_trees"] is True
    assert received["pathway_length"] == 4
    assert received["pathway_min_prob"] == pytest.approx(0.10)
