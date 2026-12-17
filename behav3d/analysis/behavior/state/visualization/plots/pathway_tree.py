"""Full state pathways: how often cells follow each route of consecutive bouts.

A transition matrix or circular diagram only records P(next | current), so `a > b > c` and
`a > b > a` both reduce to arrows around `b`. This module keeps the whole route: it counts every
path of up to `pathway_length` bouts and draws one tree per start state, whose branches never merge
again, so routes that share a beginning stay visibly separate.
"""
import textwrap
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from behav3d.analysis.behavior.state.utils import (
    _apply_state_order,
    _normalize_label_color_map,
    collapse_runs,
)

PATH_SEPARATOR = " > "
PATHWAY_COLUMNS = [
    "start_state",
    "path",
    "path_str",
    "n_states",
    "ended",
    "count",
    "probability",
    "conditional_probability",
    "n_tracks",
]

_TRACK_ENDED_LABEL = "track ended"
_TRACK_ENDED_COLOR = "#d4d4d4"
_OTHER_COLOR = "#a8a8a8"

# Figure layout, in inches.
_FULL_BAND_HEIGHT = 6.0  # thickness of a band holding 100% of the bouts
_MIN_LEAF_ROW = 0.34  # room for one line of label, however thin the band is
_LEAF_GAP = 0.12
_PAGE_WIDTH = 11.69
_LEFT_MARGIN = 1.5
_RIGHT_MARGIN = 3.0
_TOP_MARGIN = 1.15
_BOTTOM_MARGIN = 0.25
_BLOCK_WIDTH = 0.14
_BAND_ALPHA = 0.5


def _bout_sequences(obs, state_col, id_cols, time_col):
    """Yield `(track_key, bouts)` per uninterrupted stretch of a track.

    A missing state splits the track, as it does in the transition matrix, where neither of the
    transitions around it is counted.
    """
    df = obs.loc[:, [*id_cols, time_col, state_col]].sort_values([*id_cols, time_col], kind="stable")
    df["_state"] = df[state_col].astype("string").str.strip()
    for track_key, track in df.groupby(list(id_cols), sort=False, observed=True):
        segment = []
        for state in track["_state"].tolist():
            if pd.isna(state):
                if segment:
                    yield track_key, collapse_runs(segment)
                segment = []
            else:
                segment.append(state)
        if segment:
            yield track_key, collapse_runs(segment)


def compute_state_pathways(
    adata,
    state_col,
    *,
    id_cols=("sample_name", "TrackID"),
    time_col="position_t",
    pathway_length=3,
    state_order=None,
):
    """Count every path of up to `pathway_length` bouts, per start state.

    Every bout is one starting point, including later bouts of the same track. Returns one row per
    path and per shorter beginning of it, sorted by start state, then length, then count:

    - `path` (tuple of states) and `path_str`, with `n_states` states;
    - `ended`: the track stopped right after this path, before reaching `pathway_length`. Such a
      row sits next to the paths continuing from the same beginning, so they add up to it;
    - `count`: starting points that followed this path;
    - `probability`: `count` as a share of all starting points in `start_state`;
    - `conditional_probability`: `count` as a share of those that got as far as the previous bout;
    - `n_tracks`: tracks contributing to `count`.
    """
    pathway_length = int(pathway_length)
    if pathway_length < 2:
        raise ValueError("pathway_length must be at least 2 states.")

    counts = {}
    tracks = {}

    def add(key, track_key):
        counts[key] = counts.get(key, 0) + 1
        tracks.setdefault(key, set()).add(track_key)

    for track_key, bouts in _bout_sequences(adata.obs, state_col, tuple(id_cols), time_col):
        for start in range(len(bouts)):
            path = tuple(bouts[start:start + pathway_length])
            for n_states in range(1, len(path) + 1):
                add((path[:n_states], False), track_key)
            if len(path) < pathway_length:
                add((path, True), track_key)

    rows = []
    for (path, ended), count in counts.items():
        parent = path if ended else path[:-1]
        parent_count = counts[(parent, False)] if parent else count
        rows.append(
            {
                "start_state": path[0],
                "path": path,
                "path_str": PATH_SEPARATOR.join(path),
                "n_states": len(path),
                "ended": ended,
                "count": count,
                "probability": count / counts[((path[0],), False)],
                "conditional_probability": count / parent_count,
                "n_tracks": len(tracks[(path, ended)]),
            }
        )
    if not rows:
        return pd.DataFrame(columns=PATHWAY_COLUMNS)

    start_order = _apply_state_order(sorted({row["start_state"] for row in rows}), state_order)
    start_rank = {state: i for i, state in enumerate(start_order)}
    out = pd.DataFrame(rows, columns=PATHWAY_COLUMNS)
    out = out.assign(_rank=out["start_state"].map(start_rank)).sort_values(
        ["_rank", "n_states", "count", "path_str"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    return out.drop(columns="_rank").reset_index(drop=True)


def pathway_table_for_csv(pathways):
    """The pathway table with `path` as readable text, for saving."""
    return pathways.drop(columns="path").rename(columns={"path_str": "path"})


@dataclass
class _TreeNode:
    label: str
    kind: str  # "state", "ended" or "other"
    probability: float
    count: int
    n_tracks: int = 0
    n_paths: int = 1
    column: int = 0
    children: list = field(default_factory=list)
    center: float = 0.0
    top: float = 0.0


def _build_tree(rows, min_prob):
    """Tree of one start state. Siblings below `min_prob` are merged into one unexpanded "other"."""
    rows_by_parent = {}
    for row in rows.itertuples(index=False):
        parent = row.path if row.ended else row.path[:-1]
        rows_by_parent.setdefault(parent, []).append(row)

    def attach_children(node, path):
        kept, rare = [], []
        for row in rows_by_parent.get(path, []):
            (kept if row.probability >= min_prob else rare).append(row)

        # Most likely route on top; the grey branches that aren't states go below the states.
        states = sorted((r for r in kept if not r.ended), key=lambda r: (-r.probability, r.path_str))
        for row in states:
            child = _TreeNode(
                row.path[-1], "state", row.probability, row.count, row.n_tracks, column=node.column + 1,
            )
            node.children.append(child)
            attach_children(child, row.path)
        for row in kept:
            if row.ended:
                node.children.append(_TreeNode(
                    _TRACK_ENDED_LABEL, "ended", row.probability, row.count, row.n_tracks,
                    column=node.column + 1,
                ))
        if rare:
            node.children.append(_TreeNode(
                "other", "other", sum(r.probability for r in rare), sum(r.count for r in rare),
                n_paths=len(rare), column=node.column + 1,
            ))

    root_row = rows_by_parent[()][0]
    root = _TreeNode(root_row.path[0], "state", 1.0, root_row.count, root_row.n_tracks)
    attach_children(root, root_row.path)
    return root


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _assign_rows(node, y):
    """Place the tree top to bottom, returning the y below it. Every end point gets a row at least
    as thick as its band, and a parent's band fits within its children's rows, so bands of the same
    column can't overlap."""
    if not node.children:
        row = max(node.probability * _FULL_BAND_HEIGHT, _MIN_LEAF_ROW)
        node.center = y + row / 2
        return y + row + _LEAF_GAP
    first_y = y
    for child in node.children:
        y = _assign_rows(child, y)
    node.center = (first_y + y - _LEAF_GAP) / 2
    return y


def _draw_band(ax, x0, y0_top, x1, y1_top, thickness, color):
    """A band of constant thickness curving from the end of one block to the start of the next."""
    mid = (x0 + x1) / 2
    y0_bottom, y1_bottom = y0_top + thickness, y1_top + thickness
    vertices = [
        (x0, y0_top), (mid, y0_top), (mid, y1_top), (x1, y1_top),
        (x1, y1_bottom),
        (mid, y1_bottom), (mid, y0_bottom), (x0, y0_bottom),
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(
        MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=_BAND_ALPHA, zorder=1,
    ))


def _end_point_label(node):
    share = f"{100 * node.probability:.0f}%"
    if node.kind == "other":
        noun = "path" if node.n_paths == 1 else "paths"
        return f"other: {share} ({node.n_paths} {noun}, {node.count} bouts)"
    noun = "track" if node.n_tracks == 1 else "tracks"
    return f"{node.label}: {share} ({node.count} bouts, {node.n_tracks} {noun})"


def plot_state_pathway_tree(pathways, start_state, *, state_colors=None, min_prob=0.05, subtitle=None):
    """One figure: the tree of all paths from `start_state`, from `compute_state_pathways`.

    Band thickness is the share of all bouts in `start_state` that followed the path up to there.
    The page grows with the number of end points, so its height differs between start states.
    """
    all_states = sorted({state for path in pathways["path"] for state in path})
    colors = _normalize_label_color_map(all_states, colors=state_colors)
    colors = {**colors, _TRACK_ENDED_LABEL: _TRACK_ENDED_COLOR, "other": _OTHER_COLOR}

    rows = pathways[pathways["start_state"].astype(str) == str(start_state)]
    if rows.empty:
        raise ValueError(f"No pathways start in state '{start_state}'.")
    root = _build_tree(rows, min_prob)

    content_height = _assign_rows(root, 0.0) - _LEAF_GAP
    n_columns = max(node.column for node in _walk(root)) + 1
    column_step = (_PAGE_WIDTH - _LEFT_MARGIN - _RIGHT_MARGIN) / max(n_columns - 1, 1)
    page_height = max(content_height, _FULL_BAND_HEIGHT) + _TOP_MARGIN + _BOTTOM_MARGIN

    # One axes unit is one inch, and y grows downward.
    fig = plt.figure(figsize=(_PAGE_WIDTH, page_height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, _PAGE_WIDTH)
    ax.set_ylim(page_height, 0)
    ax.axis("off")
    offset = _TOP_MARGIN + max(_FULL_BAND_HEIGHT - content_height, 0) / 2

    def x_of(column):
        return _LEFT_MARGIN + column * column_step

    for node in _walk(root):
        node.center += offset
        node.top = node.center - node.probability * _FULL_BAND_HEIGHT / 2

    # Keep the order of the children within the parent's block, so bands don't cross.
    for node in _walk(root):
        next_top = node.top
        for child in node.children:
            thickness = child.probability * _FULL_BAND_HEIGHT
            _draw_band(
                ax, x_of(node.column) + _BLOCK_WIDTH, next_top, x_of(child.column), child.top,
                thickness, colors[child.label],
            )
            next_top += thickness

    stroke = [patheffects.withStroke(linewidth=2.5, foreground="white", alpha=0.85)]
    inner_wrap = max(10, int(column_step * 8))
    for node in _walk(root):
        x = x_of(node.column)
        ax.add_patch(Rectangle(
            (x, node.top), _BLOCK_WIDTH, node.probability * _FULL_BAND_HEIGHT,
            facecolor=colors[node.label], edgecolor="none", zorder=2,
        ))
        if node is root:
            ax.text(
                x - 0.08, node.center, textwrap.fill(node.label, 16), ha="right", va="center",
                fontsize=10, fontweight="bold", zorder=4,
            )
        elif node.children:
            label = f"{textwrap.fill(node.label, inner_wrap)}\n{100 * node.probability:.0f}%"
            ax.text(
                x + _BLOCK_WIDTH + 0.06, node.center, label, ha="left", va="center",
                fontsize=9, zorder=4, path_effects=stroke,
            )
        else:
            ax.text(
                x + _BLOCK_WIDTH + 0.06, node.center, _end_point_label(node), ha="left", va="center",
                fontsize=9, color="#555555" if node.kind != "state" else "black", zorder=4,
            )

    for column in range(n_columns):
        ax.text(
            x_of(column) + _BLOCK_WIDTH / 2, _TOP_MARGIN - 0.12, f"Bout {column + 1}",
            ha="center", va="bottom", fontsize=9, color="#555555",
        )

    noun = "track" if root.n_tracks == 1 else "tracks"
    ax.text(
        0.3, 0.22, f"Start: {start_state}, {root.count} bouts from {root.n_tracks} {noun}",
        ha="left", va="top", fontsize=12, fontweight="bold",
    )
    caption = "Band thickness: share of all bouts starting in this state that followed the path"
    if subtitle:
        caption = f"{caption}{subtitle}"
    ax.text(0.3, 0.5, caption, ha="left", va="top", fontsize=9, color="#555555")
    return fig
