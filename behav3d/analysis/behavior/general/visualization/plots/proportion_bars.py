import hashlib
from contextlib import nullcontext
from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

A4_PORTRAIT = (8.27, 11.69)


def _resolve_effective_group_cols(group_cols, group_x=None, group_y=None):
    """Combine explicit X/Y axis choices with a "group per page" column list.

    Returns ``(effective_group_cols, axis_cols)``. ``axis_cols`` is a
    ``(col_y, col_x)`` tuple that forces explicit 2D-grid axis assignment when
    the grid is driven purely by ``group_x``/``group_y`` (no additional
    page-grouping columns selected); otherwise it is ``None`` and the caller
    falls back to automatic cardinality-based axis assignment.
    """
    xy = [c for c in (group_x, group_y) if c]
    page_cols = list(group_cols) if group_cols else []
    effective_group_cols = list(dict.fromkeys(xy + page_cols))
    axis_cols = (group_y, group_x) if (group_x and group_y and not page_cols) else None
    return effective_group_cols, axis_cols


def _make_group_label(df, group_cols):
    """Return a Series of concatenated group-column values (index aligned with df)."""
    parts = []
    for col in group_cols:
        if col in df.columns:
            # astype(object) first: fillna on a Categorical raises for a value outside its categories.
            parts.append(df[col].astype(object).fillna("(unknown)").astype(str))
        else:
            parts.append(pd.Series(["(unknown)"] * len(df), index=df.index))
    if len(parts) == 0:
        return pd.Series(["(all)"] * len(df), index=df.index)
    result = parts[0]
    for p in parts[1:]:
        result = result + " | " + p
    return result


def hash_stable_label_color(label, cmap_name="tab20"):
    """Deterministic per-label color independent of sort order or subset filtering."""
    cmap = plt.get_cmap(cmap_name)
    n = max(int(getattr(cmap, "N", 20)), 1)
    idx = int(hashlib.md5(str(label).encode("utf-8")).hexdigest(), 16) % n
    return str(mcolors.to_hex(cmap(idx / max(n - 1, 1))))


def _distinct_palette(n_needed, cmap_name="tab20"):
    """Ordered list of distinct hex colors, at least `n_needed` long.

    Starts from `cmap_name`; for the default tab20 it is extended with tab20b/tab20c (60 colors),
    and beyond that with evenly spaced hues, so large cluster sets never have to repeat a color.
    """
    cmap = plt.get_cmap(cmap_name)
    n = max(int(getattr(cmap, "N", 20)), 1)
    palette = [str(mcolors.to_hex(cmap(i / max(n - 1, 1)))) for i in range(n)]
    if cmap_name == "tab20":
        for extra in ("tab20b", "tab20c"):
            ecmap = plt.get_cmap(extra)
            palette += [str(mcolors.to_hex(ecmap(i / (ecmap.N - 1)))) for i in range(ecmap.N)]
    palette = list(dict.fromkeys(palette))
    k = 0
    while len(palette) < n_needed:
        hue = (k * 0.618033988749895) % 1.0
        cand = str(mcolors.to_hex(mcolors.hsv_to_rgb((hue, 0.65, 0.9))))
        if cand not in palette:
            palette.append(cand)
        k += 1
    return palette


def hash_stable_label_color_map(labels, colors=None, cmap_name="tab20"):
    """Per-label colors that never repeat within `labels`.

    Saved colors are kept as is. Every other label prefers its hash-stable color (so a label
    looks the same across reports when there is no clash) and, if that color is already taken
    by another label in this set, takes the next free color of a larger palette instead.
    """
    labels = [str(x) for x in list(labels or [])]
    saved = {str(k): v for k, v in dict(colors or {}).items()} if colors else {}
    result = {label: saved[label] for label in labels if label in saved}

    def _key(c):
        try:
            return str(mcolors.to_hex(c, keep_alpha=False)).lower()
        except Exception:
            return str(c)

    used = {_key(c) for c in result.values()}
    pending = [label for label in labels if label not in result]
    palette = _distinct_palette(len(used) + len(pending), cmap_name=cmap_name)
    for label in pending:
        pref = _key(hash_stable_label_color(label, cmap_name=cmap_name))
        if pref not in used:
            choice = pref
        else:
            choice = next((c for c in palette if _key(c) not in used), pref)
        result[label] = choice
        used.add(_key(choice))
    return {label: result[label] for label in labels}


def legend_layout(n_labels, *, max_ncol=8, row_height_in=0.22, base_margin_in):
    """(ncol, nrows, margin_in) for a bottom-center fig.legend that scales with label count.

    `base_margin_in` is the margin needed for a single legend row (i.e. today's
    existing fixed constant at each call site); each extra wrapped row beyond the
    first adds `row_height_in` so the reserved space keeps up with `ncol=min(n, 8)`
    wrapping into more rows and doesn't get overlapped by the panel grid above it.
    """
    n_labels = max(0, int(n_labels))
    ncol = max(1, min(n_labels, int(max_ncol))) if n_labels > 0 else 1
    nrows = max(1, int(np.ceil(n_labels / ncol))) if n_labels > 0 else 1
    margin_in = float(base_margin_in) + float(row_height_in) * (nrows - 1)
    return ncol, nrows, margin_in


def legend_max_ncol_for_width(labels, fig_w_in, *, fontsize=7, handle_in=0.45, max_ncol=8):
    """Largest legend column count whose widest row still fits inside `fig_w_in` — pass as
    `legend_layout(..., max_ncol=...)` so long labels (e.g. sample names) wrap into more rows
    instead of running off both sides of the page."""
    labels = [str(x) for x in list(labels or [])]
    if not labels:
        return 1
    # ~0.6 em per character is a conservative average for the default sans-serif font.
    longest_in = max(len(s) for s in labels) * float(fontsize) * 0.6 / 72.0
    usable_in = max(float(fig_w_in) - 0.4, 1.0)
    return max(1, min(int(max_ncol), int(usable_in // (longest_in + handle_in))))


def wrap_title_to_width(text, fig_w_in, *, fontsize=10):
    """Wrap each line of a (suptitle) string so it fits inside `fig_w_in` at `fontsize` (bold).
    Returns ``(wrapped_text, n_lines)``."""
    import textwrap

    max_chars = max(20, int((float(fig_w_in) - 0.3) * 72.0 / (float(fontsize) * 0.62)))
    lines = []
    for line in str(text).split("\n"):
        lines.extend(textwrap.wrap(line, width=max_chars, break_long_words=False) or [""])
    return "\n".join(lines), len(lines)


def draw_thin_stacked_proportion_barh(
    ax,
    values,
    class_order,
    colors,
    *,
    xmax=1.0,
    bar_height_frac=0.22,
):
    """Draw one thin horizontal stacked bar of class proportions on `ax`, always summing to `xmax`.

    Caller is expected to set a title above the axes (e.g. ax.set_title(..., pad=1)) for the
    row/group label.
    """
    half = float(bar_height_frac) / 2.0
    left = 0.0
    for class_name in reversed(list(class_order)):
        val = float(values.get(class_name, 0.0))
        if val <= 0.0:
            continue
        ax.barh(
            [0.0], [val], left=left, color=colors[class_name],
            height=bar_height_frac, edgecolor="none", linewidth=0.0,
        )
        left += val
    ax.set_xlim(0.0, xmax if xmax and xmax > 0 else 1.0)
    ax.set_ylim(-half - 0.05, half + 0.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_stacked_proportion_barv(
    ax,
    props_df,
    class_order,
    stack_order,
    colors,
    *,
    ymax=1.0,
    bar_width=0.6,
    xtick_fontsize=7,
):
    """Draw a grid-cell panel of vertical stacked bars: one bar per `class_order` entry on the
    x-axis, each stacked bottom-up by `stack_order`, height summing to `ymax`.

    `props_df` is indexed by class (rows) with `stack_order` columns holding proportions (e.g.
    from `compute_class_by_stack_proportions`); missing (class, stack) combos default to 0.
    """
    x = np.arange(len(class_order))
    bottom = np.zeros(len(class_order))
    for stack_name in reversed(list(stack_order)):
        if stack_name in props_df.columns:
            vals = props_df[stack_name].reindex(class_order).fillna(0.0).to_numpy(dtype=float)
        else:
            vals = np.zeros(len(class_order))
        ax.bar(x, vals, bottom=bottom, width=bar_width, color=colors[stack_name], edgecolor="none", linewidth=0.0)
        bottom += vals
    ax.set_xlim(-0.5, len(class_order) - 0.5)
    ax.set_ylim(0.0, ymax if ymax and ymax > 0 else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in class_order], rotation=45, ha="right", fontsize=xtick_fontsize)
    ax.tick_params(axis="y", labelsize=xtick_fontsize)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def compute_class_by_stack_proportions(df, *, class_col, stack_col, class_order, stack_order):
    """Crosstab of `class_col` x `stack_col`, normalized so each class's row sums to 1."""
    props = pd.crosstab(df[class_col], df[stack_col], normalize="index")
    return props.reindex(index=list(class_order), columns=list(stack_order), fill_value=0.0)


def compute_class_by_group_mean_sem(df, *, class_col, group_col, value_col, class_order, group_order):
    """Pivot per-(class, group) mean/SEM/n of `value_col`, feeding `draw_grouped_value_barh`. Returns `(mean_df, sem_df, n_df)`,
    each indexed by `class_order` with `group_order` columns."""
    grouped = df.groupby([class_col, group_col], observed=True)[value_col]
    mean_df = grouped.mean().unstack(group_col).reindex(index=list(class_order), columns=list(group_order))
    sem_df = grouped.apply(_sem).unstack(group_col).reindex(index=list(class_order), columns=list(group_order))
    n_df = grouped.count().unstack(group_col).reindex(index=list(class_order), columns=list(group_order)).fillna(0).astype(int)
    return mean_df, sem_df, n_df


def _chunk_list(lst, n):
    """Split list into chunks of at most n items."""
    n = max(1, int(n))
    lst = list(lst)
    return [lst[i : i + n] for i in range(0, max(1, len(lst)), n)]


def _wrap_row_label(text, max_chars=60):
    """Wrap a long label at underscore boundaries, capped at 2 lines."""
    text = str(text)
    if len(text) <= max_chars:
        return text
    parts = text.split("_")
    lines, line = [], ""
    for p in parts:
        candidate = (line + "_" + p) if line else p
        if line and len(candidate) > max_chars:
            lines.append(line)
            line = p
            if len(lines) >= 2:
                break
        else:
            line = candidate
    if line and len(lines) < 2:
        lines.append(line)
    return "\n".join(lines)


def stacked_proportion_barh_rows_per_page(page_size=A4_PORTRAIT, row_height_in=0.20, base_height_in=1.1):
    """Recommended max rows per page before `plot_page_stacked_proportion_barh_grid`'s height caps out."""
    return max(1, int((page_size[1] - base_height_in) / row_height_in))


def plot_page_stacked_proportion_barh_grid(
    data_by_key,
    *,
    row_order,
    class_order,
    colors,
    title,
    page_size=A4_PORTRAIT,
    bar_height_frac=0.22,
    row_height_in=0.20,
    base_height_in=1.1,
    row_label_fontsize=8,
):
    """One page of thin stacked-proportion bars, one per row (sample/group).

    Figure height grows with the number of rows but is capped at ``page_size[1]`` so a
    dense page stays compact instead of growing indefinitely; page ``row_order`` with
    `_chunk_list` (sized via `stacked_proportion_barh_rows_per_page`) when there are more
    rows than comfortably fit on one page.
    """
    rows = [k for k in row_order if k in data_by_key]
    n_rows = max(1, len(rows))
    fig_h = min(page_size[1], row_height_in * n_rows + base_height_in)
    fig, axes = plt.subplots(nrows=n_rows, ncols=1, figsize=(page_size[0], fig_h), squeeze=False)
    axes = axes.flatten()

    for i, key in enumerate(rows):
        values = data_by_key.get(key)
        if values is None:
            values = {}
        draw_thin_stacked_proportion_barh(
            axes[i], values, class_order, colors, xmax=1.0, bar_height_frac=bar_height_frac,
        )
        axes[i].set_title(_wrap_row_label(key), fontsize=row_label_fontsize, pad=1, loc="left")

    handles = [Patch(facecolor=colors[c], label=str(c)) for c in reversed(list(class_order))]
    legend_ncol, _, legend_margin_in = legend_layout(len(handles), base_margin_in=0.58)
    fig.legend(handles=handles, loc="lower center", ncol=legend_ncol, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0.03, legend_margin_in / fig_h, 1, 0.94), h_pad=0.3)
    fig.suptitle(title, y=0.97, fontsize=12, fontweight="bold")
    return fig


DIFF_BAR_LEGEND_TEXT = (
    "Bar = difference in mean cluster share (right level − left level)\n"
    "whisker = SEM of the difference"
)
FOLD_CHANGE_BAR_LEGEND_TEXT = (
    "Bar = fold change of mean cluster share (larger / smaller), towards the larger level\n"
    "whisker = SE (log2 scale); hatched = a share < 0.2% was raised to 0.2%"
)
# Inches reserved below a diff-bar grid for the last row's tick labels + x-axis label plus the
# two footnote lines.
_DIFF_GRID_BOTTOM_IN = 0.92


def _add_diff_bar_legend(fig, *, y, fontsize=7, fold_change=False):
    """Draw the note explaining the bars and whiskers, centered near the bottom of `fig`."""
    text = FOLD_CHANGE_BAR_LEGEND_TEXT if fold_change else DIFF_BAR_LEGEND_TEXT
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=fontsize, linespacing=1.4)


def _diff_grid_title_margin_in(title, fig_w_in):
    """``(wrapped_title, top_margin_in)`` for a diff-bar grid page's suptitle."""
    wrapped, n_lines = wrap_title_to_width(title, fig_w_in, fontsize=11)
    # + room for the first row's two-line "<a> vs <b> / n=..." panel title.
    return wrapped, 0.65 + 0.22 * n_lines


# Vertical gap between grid rows: the x-axis label below one panel plus the two-line
# "<a> vs <b> / n=..." title above the next.
_DIFF_GRID_ROW_GAP_IN = 0.95


def _diff_panel_h(n_classes):
    return max(0.8 + 0.35 * n_classes, 2.2)


def _diff_grid_figure(fig_w, heights_in, top_in, *, ncols, width_ratios=None):
    """Figure + GridSpec with every margin and row gap fixed in inches. ``tight_layout`` can't be
    used here (the axis-off header cells make it bail out silently, leaving matplotlib's
    fractional defaults — which on a tall page become several inches of blank space)."""
    gaps_in = _DIFF_GRID_ROW_GAP_IN * (len(heights_in) - 1)
    fig_h = top_in + sum(heights_in) + gaps_in + _DIFF_GRID_BOTTOM_IN
    fig = plt.figure(figsize=(fig_w, fig_h))
    avg_h = sum(heights_in) / len(heights_in)
    outer = GridSpec(
        nrows=len(heights_in), ncols=ncols, figure=fig,
        width_ratios=width_ratios, height_ratios=heights_in,
        hspace=_DIFF_GRID_ROW_GAP_IN / avg_h, wspace=0.25,
        top=1.0 - top_in / fig_h, bottom=_DIFF_GRID_BOTTOM_IN / fig_h,
        left=min(0.6 / fig_w, 0.2), right=1.0 - min(0.2 / fig_w, 0.1),
    )
    return fig, outer, fig_h


# Mean cluster shares below this (as a fraction, i.e. 0.2%) are raised to it before taking the
# fold change, so a cluster absent on one side gives a large but finite ratio instead of infinity.
FOLD_CHANGE_FLOOR = 0.002


def _class_diff_rows(class_order, vals_a_panel, vals_b_panel):
    """Per-class mean difference (b - a) and its standard error between two panels of samples,
    plus the log2 fold change of the means (b / a) and its delta-method standard error.
    ``se_diff``/``se_log2_fc`` need at least two samples on each side, and are NaN otherwise.
    Means below ``FOLD_CHANGE_FLOOR`` are floored for the fold change only (``fc_floored``)."""
    rows = []
    for class_name in class_order:
        vals_a = pd.to_numeric(vals_a_panel[class_name], errors="coerce").dropna().to_numpy()
        vals_b = pd.to_numeric(vals_b_panel[class_name], errors="coerce").dropna().to_numpy()
        mean_a = float(np.mean(vals_a)) if len(vals_a) > 0 else float("nan")
        mean_b = float(np.mean(vals_b)) if len(vals_b) > 0 else float("nan")
        both = np.isfinite(mean_a) and np.isfinite(mean_b)
        if len(vals_a) >= 2 and len(vals_b) >= 2:
            sem2_a = float(np.var(vals_a, ddof=1)) / len(vals_a)
            sem2_b = float(np.var(vals_b, ddof=1)) / len(vals_b)
            se_diff = float(np.sqrt(sem2_a + sem2_b))
        else:
            sem2_a = sem2_b = se_diff = float("nan")
        if both:
            fc_a = max(mean_a, FOLD_CHANGE_FLOOR)
            fc_b = max(mean_b, FOLD_CHANGE_FLOOR)
            log2_fc = float(np.log2(fc_b / fc_a))
            fc_floored = bool(mean_a < FOLD_CHANGE_FLOOR or mean_b < FOLD_CHANGE_FLOOR)
            se_log2_fc = (
                float(np.sqrt(sem2_a / fc_a ** 2 + sem2_b / fc_b ** 2) / np.log(2.0))
                if np.isfinite(se_diff) else float("nan")
            )
        else:
            log2_fc = se_log2_fc = float("nan")
            fc_floored = False
        rows.append({
            "class": class_name,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "diff": (mean_b - mean_a) if both else float("nan"),
            "se_diff": se_diff,
            "log2_fc": log2_fc,
            "fold_change": float(2.0 ** log2_fc) if both else float("nan"),
            "se_log2_fc": se_log2_fc,
            "fc_floored": fc_floored,
            "n_a": int(len(vals_a)),
            "n_b": int(len(vals_b)),
        })
    return rows


def compute_condition_diff_stats_pairwise(
    per_sample_class_props,
    sample_metadata,
    *,
    class_order,
    condition_col,
    group_cols=None,
    condition_groups=None,
):
    """Per group (or a single '(all)' bucket if group_cols is empty), per pair of
    condition_col levels present anywhere in the dataset — every combination, ordered by
    first appearance in the data, e.g. levels [None, M21, M23] -> (None, M21), (None,
    M23), (M21, M23) — per class: mean difference and its standard error. The same set of
    pairs is used for every group so rows stay aligned in the resulting grid; a pair
    with too few samples on one side within a given group simply gets NaN values for it.

    diff = mean of the second level minus mean of the first level in each pair.

    Parameters
    ----------
    per_sample_class_props : pd.DataFrame
        index=sample, columns=class_order, values=proportion (0-1).
    sample_metadata : pd.DataFrame
        index=sample, columns include condition_col (+ group_cols if given).
    condition_groups : dict[str, str], optional
        Maps each raw condition_col level (as str) to a merged group label, e.g.
        {"M1": "M1+M2", "M2": "M1+M2", "not_added": "not_added"}. When given, levels
        are relabeled to their merged group before comparison (so e.g. all "M1"/"M2"
        samples get pooled into one "M1+M2" side), and rows whose level isn't present
        in the mapping are dropped. Only the merged labels are compared pairwise
        instead of every raw level - typically exactly one pair for a two-sided
        grouping. When None (default), every raw level is compared as-is.

    Returns
    -------
    dict[str, dict[tuple[str, str], pd.DataFrame]]
        Keyed by group label (or "(all)"), then by (level_a, level_b); each DataFrame
        has columns: class, mean_a, mean_b, diff, se_diff, n_a, n_b, n_samples_a, n_samples_b.
    """
    class_order = [str(c) for c in list(class_order)]
    joined = per_sample_class_props.join(sample_metadata, how="inner")

    # Excluding condition_col here too (not just at the caller) guards against
    # any other caller passing an overlapping group_cols/condition_col combo -
    # joined[condition_col] would otherwise be ambiguous if condition_col were
    # duplicated among the selected columns, since DataFrame.unique() doesn't exist.
    valid_group_cols = [c for c in (group_cols or []) if c in joined.columns and c != condition_col]
    if valid_group_cols:
        group_labels = _make_group_label(joined, valid_group_cols).astype(str)
        groups = {label: joined[group_labels == label] for label in group_labels.unique().tolist()}
    else:
        groups = {"(all)": joined}

    if condition_groups:
        raw_levels = sample_metadata[condition_col].astype(str).drop_duplicates().tolist()
        all_levels = list(dict.fromkeys(
            condition_groups[lvl] for lvl in raw_levels if lvl in condition_groups
        ))
    else:
        all_levels = sample_metadata[condition_col].astype(str).drop_duplicates().tolist()

    out = {}
    for group_label, panel in groups.items():
        cond = panel[condition_col].astype(str)
        if condition_groups:
            cond = cond.map(condition_groups)
            panel = panel[cond.notna()]
            cond = cond[cond.notna()]
        pair_stats = {}
        for level_a, level_b in combinations(all_levels, 2):
            vals_a_panel = panel[cond == level_a]
            vals_b_panel = panel[cond == level_b]
            rows = _class_diff_rows(class_order, vals_a_panel, vals_b_panel)
            df_rows = pd.DataFrame(rows)
            # Raw unit counts on each side (before per-class NaN dropping) - i.e. how many
            # samples were merged into level_a/level_b for this group, for display in plot
            # headers. Distinct from the per-class n_a/n_b above.
            df_rows["n_samples_a"] = int(len(vals_a_panel))
            df_rows["n_samples_b"] = int(len(vals_b_panel))
            pair_stats[(level_a, level_b)] = df_rows
        out[str(group_label)] = pair_stats
    return out


def draw_diff_barh(
    ax,
    class_order,
    diff_df,
    colors,
    *,
    xlim=None,
    bar_height_frac=0.6,
    label_fontsize=8,
    fold_change=False,
):
    """One horizontal bar per class showing signed proportion difference (diff_df['diff'] in
    fractional units, plotted as percent), with a one-sided whisker (SEM of the difference,
    extending only outward from zero, cap drawn only at the outer end - not at the bar tip).
    class_order[0] is drawn at the top (matches typical reference-figure convention: first
    cluster on top).

    With ``fold_change=True`` the bar is instead ``log2_fc`` on a log2 axis labelled as
    fold changes (1×, 2×, ...): it points towards the level with the larger share and its
    length reads as larger / smaller. Bars whose fold change used a floored mean are hatched."""
    class_order = [str(c) for c in list(class_order)]
    by_class = diff_df.set_index("class")
    rows = list(reversed(class_order))
    y_positions = list(range(len(rows)))
    value_col, se_col, scale = _diff_value_cols(fold_change)

    if xlim is not None:
        xmax = xlim
    else:
        xmax = _diff_global_xmax(_diff_plus_se_max(diff_df, fold_change=fold_change), fold_change)

    for y, class_name in zip(y_positions, rows):
        if class_name not in by_class.index:
            continue
        row = by_class.loc[class_name]
        # Named *_pct for the default view; in fold-change mode they hold log2 units.
        diff_pct = float(row[value_col]) * scale if np.isfinite(row[value_col]) else 0.0
        se_raw = row.get(se_col, float("nan"))
        se_pct = float(se_raw) * scale if np.isfinite(se_raw) else 0.0
        color = colors.get(class_name, "#808080")
        floored = bool(fold_change and row.get("fc_floored", False))
        ax.barh(
            [y], [diff_pct], height=bar_height_frac, color=color,
            edgecolor="white" if floored else "none", linewidth=0.0,
            hatch="////" if floored else None,
        )
        if se_pct > 0:
            # One-sided: only extend further away from zero, not back toward it, so the
            # whisker doesn't double up on top of the bar / neighboring rows. Cap is drawn
            # only at the outer endpoint (not at the bar tip) via a separate marker, since
            # ax.errorbar's capsize would otherwise draw a redundant cap at both ends.
            outer_x = diff_pct + se_pct if diff_pct >= 0 else diff_pct - se_pct
            xerr = [[0.0], [se_pct]] if diff_pct >= 0 else [[se_pct], [0.0]]
            ax.errorbar(
                [diff_pct], [y], xerr=xerr, fmt="none", ecolor="black",
                elinewidth=1.0, capsize=0, zorder=3,
            )
            ax.plot(
                [outer_x], [y], marker="|", markersize=6, markeredgewidth=1.0,
                color="black", zorder=3,
            )

    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(rows, fontsize=label_fontsize)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if fold_change:
        ticks = _fold_change_ticks(xmax)
        ax.set_xticks(ticks)
        ax.set_xticklabels([_fold_change_label(t) for t in ticks])
        ax.set_xlim(-xmax, xmax)
        ax.set_xlabel("Cluster size fold change (larger / smaller)", fontsize=8)
    else:
        ax.set_xlabel("Cluster size difference (%)", fontsize=8)


def _diff_value_cols(fold_change):
    """``(value column, SE column, display scale)`` drawn by `draw_diff_barh`."""
    return ("log2_fc", "se_log2_fc", 1.0) if fold_change else ("diff", "se_diff", 100.0)


def _fold_change_label(log2_value):
    """'1×', '1.5×', '2×', ... for a log2 tick (sign only says which side, so it is dropped)."""
    fold = 2.0 ** abs(float(log2_value))
    return f"{fold:.2f}".rstrip("0").rstrip(".") + "×"


def _fold_change_ticks(xmax):
    """Symmetric log2 tick positions for a fold-change axis spanning ±``xmax``."""
    candidates = [1.25, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]
    folds = [f for f in candidates if np.log2(f) <= xmax + 1e-9]
    if len(folds) > 4:
        folds = [f for f in folds if f >= 2.0 and float(np.log2(f)).is_integer()]
        while len(folds) > 4:
            folds = folds[1::2]
    if not folds:
        folds = [2.0 ** xmax]
    pos = [float(np.log2(f)) for f in folds]
    return [-p for p in reversed(pos)] + [0.0] + pos


def _diff_global_xmax(max_abs, fold_change):
    """Shared x half-range for a grid of diff panels, from the largest |value| + SE."""
    return max(max_abs * 1.15, 1.0) if fold_change else max(max_abs * 1.35, 5.0)


def draw_grouped_value_barh(
    ax,
    class_order,
    mean_df,
    sem_df,
    group_order,
    colors,
    *,
    xlabel="Mean value",
    bar_height_frac=0.8,
    label_fontsize=8,
):
    """Horizontal grouped bar chart: one row per class (cluster/state), one bar per
    `group_order` entry (e.g. a selected contact column) within that row, bar length = mean,
    error whisker = SEM.

    `mean_df`/`sem_df` : DataFrames indexed by `class_order`, columns `group_order` (as
    returned by `compute_class_by_group_mean_sem`). class_order[0] is drawn at the top.
    """
    class_order = [str(c) for c in list(class_order)]
    group_order = [str(g) for g in list(group_order)]
    n_groups = max(1, len(group_order))
    rows = list(reversed(class_order))
    y_base = np.arange(len(rows), dtype=float)
    bar_h = float(bar_height_frac) / n_groups

    xmax = 0.0
    for group_name in group_order:
        means = mean_df[group_name].reindex(rows).to_numpy(dtype=float) if group_name in mean_df.columns else np.full(len(rows), np.nan)
        sems = sem_df[group_name].reindex(rows).to_numpy(dtype=float) if group_name in sem_df.columns else np.full(len(rows), np.nan)
        combined = means + np.nan_to_num(sems, nan=0.0)
        if np.isfinite(combined).any():
            xmax = max(xmax, float(np.nanmax(combined)))

    for i, group_name in enumerate(group_order):
        means = mean_df[group_name].reindex(rows).to_numpy(dtype=float) if group_name in mean_df.columns else np.full(len(rows), np.nan)
        sems = sem_df[group_name].reindex(rows).to_numpy(dtype=float) if group_name in sem_df.columns else np.full(len(rows), np.nan)
        offset = (i - (n_groups - 1) / 2.0) * bar_h
        y = y_base + offset
        color = colors.get(group_name, "#808080")
        means_plot = np.nan_to_num(means, nan=0.0)
        ax.barh(y, means_plot, height=bar_h * 0.92, color=color, edgecolor="none", linewidth=0.0, label=group_name)
        valid = np.isfinite(means) & np.isfinite(sems)
        if valid.any():
            ax.errorbar(
                means_plot[valid], y[valid], xerr=sems[valid], fmt="none",
                ecolor="black", elinewidth=1.0, capsize=2, zorder=3,
            )

    ax.set_yticks(y_base)
    ax.set_yticklabels(rows, fontsize=label_fontsize)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0.0, xmax * 1.15 if xmax > 0 else 1.0)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _diff_df_has_data(diff_df):
    """True if at least one class has a finite diff (i.e. both condition sides had samples)."""
    return diff_df is not None and bool(np.isfinite(diff_df["diff"].to_numpy(dtype=float)).any())


def _diff_plus_se_max(diff_df, fold_change=False):
    """Max of |diff| + se_diff (percent) across a diff_df's rows, treating a non-finite
    se_diff as 0 - matches the one-sided whisker drawn by `draw_diff_barh` so it's never
    clipped. With ``fold_change``, the same over ``log2_fc`` + ``se_log2_fc``."""
    value_col, se_col, scale = _diff_value_cols(fold_change)
    if value_col not in diff_df.columns:
        return 0.0
    diff_pct = diff_df[value_col].to_numpy(dtype=float) * scale
    se_values = diff_df[se_col].to_numpy(dtype=float) if se_col in diff_df.columns else np.zeros(len(diff_df))
    se_pct = np.nan_to_num(se_values, nan=0.0) * scale
    finite = np.isfinite(diff_pct)
    if not finite.any():
        return 0.0
    return float(np.nanmax(np.abs(diff_pct[finite]) + se_pct[finite]))


def _panel_n_label(diff_df):
    """'n=<a>      n=<b>' from a diff_df's (constant-across-rows) n_samples_a/n_samples_b
    columns, or '' if unavailable/empty."""
    if diff_df is None or len(diff_df) == 0:
        return ""
    if "n_samples_a" not in diff_df.columns or "n_samples_b" not in diff_df.columns:
        return ""
    n_a = int(diff_df["n_samples_a"].iloc[0])
    n_b = int(diff_df["n_samples_b"].iloc[0])
    return f"n={n_a}      n={n_b}"


def plot_condition_diff_grid(
    diff_stats_by_group,
    *,
    class_order,
    colors,
    title,
    out_pdf,
    out_csv=None,
    figsize_per_panel=(3.2, None),
    max_cols_per_page=4,
    label_fontsize=9,
    pdf_pages=None,
    fold_change=False,
):
    """Multi-page PDF: one row per pairwise level comparison (the same set of pairs is shared
    across every group), one column per group (or a single column if diff_stats_by_group has
    only the '(all)' key). Saves a PDF and (optionally) a merged long-form CSV.

    ``fold_change=True`` draws log2 fold changes instead of percentage-point differences (see
    `draw_diff_barh`); the CSV carries both either way.

    If ``pdf_pages`` (an open ``matplotlib.backends.backend_pdf.PdfPages``) is given, pages are
    appended to it instead of a standalone ``out_pdf`` file being created; ``out_pdf`` is still
    used as the nominal path reported in the return value.
    """
    class_order = [str(c) for c in list(class_order)]
    group_labels = list(diff_stats_by_group.keys())
    pair_keys = list(next(iter(diff_stats_by_group.values()), {}).keys())
    n_pairs = max(len(pair_keys), 1)
    panel_w = float(figsize_per_panel[0])
    panel_h = figsize_per_panel[1] if figsize_per_panel[1] is not None else _diff_panel_h(len(class_order))
    header_h = 0.35
    # A lone "(all)" group has no column header to show — don't reserve an empty row for it.
    n_header = 0 if group_labels == ["(all)"] else 1

    global_xmax = 0.0
    for pairs in diff_stats_by_group.values():
        for df in pairs.values():
            if len(df) > 0:
                global_xmax = max(global_xmax, _diff_plus_se_max(df, fold_change=fold_change))
    global_xmax = _diff_global_xmax(global_xmax, fold_change)

    out_pdf = str(out_pdf)
    long_rows = []

    with (nullcontext(pdf_pages) if pdf_pages is not None else PdfPages(out_pdf)) as pdf:
        for page_groups in _chunk_list(group_labels, max(1, int(max_cols_per_page))):
            n_cols = len(page_groups)
            fig_w = max(panel_w * n_cols, 4.0)
            page_title, top_in = _diff_grid_title_margin_in(title, fig_w)
            fig, outer, fig_h = _diff_grid_figure(
                fig_w, [header_h] * n_header + [panel_h] * n_pairs, top_in,
                ncols=n_cols, width_ratios=[panel_w] * n_cols,
            )

            for c, group_label in enumerate(page_groups if n_header else []):
                ax_ch = fig.add_subplot(outer[0, c])
                ax_ch.axis("off")
                ax_ch.text(
                    0.5, 0.5, str(group_label),
                    ha="center", va="center", fontsize=label_fontsize,
                    fontweight="bold", transform=ax_ch.transAxes,
                )

            for r, (level_a, level_b) in enumerate(pair_keys):
                for c, group_label in enumerate(page_groups):
                    ax = fig.add_subplot(outer[r + n_header, c])
                    diff_df = diff_stats_by_group[group_label].get((level_a, level_b))
                    header = _wrap_row_label(f"{level_a}  vs  {level_b}")
                    n_label = _panel_n_label(diff_df)
                    if n_label:
                        header = f"{header}\n{n_label}"
                    ax.set_title(
                        header,
                        fontsize=max(label_fontsize - 2, 6), fontweight="normal", pad=8,
                    )
                    if not _diff_df_has_data(diff_df):
                        ax.text(0.5, 0.5, "—", ha="center", va="center", fontsize=10, transform=ax.transAxes)
                        ax.axis("off")
                        continue
                    draw_diff_barh(ax, class_order, diff_df, colors, xlim=global_xmax, fold_change=fold_change)
                    if c > 0:
                        ax.set_yticklabels([])

                    df_long = diff_df.copy()
                    df_long["group"] = group_label
                    df_long["level_a"] = level_a
                    df_long["level_b"] = level_b
                    long_rows.append(df_long)

            fig.suptitle(page_title, fontsize=11, fontweight="bold", y=1.0 - 0.12 / fig_h, va="top")
            _add_diff_bar_legend(fig, y=0.06 / fig_h, fold_change=fold_change)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    csv_path = None
    if out_csv is not None:
        merged = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
        csv_path = str(out_csv)
        merged.to_csv(csv_path, index=False)

    return {"pdf_path": out_pdf, "csv_path": csv_path}


def plot_condition_diff_grid_2d(
    per_sample_class_props,
    sample_metadata,
    *,
    class_order,
    colors,
    condition_col,
    grid_axis_cols,
    extra_group_cols=None,
    title,
    out_pdf,
    out_csv=None,
    figsize_per_panel=(3.2, None),
    label_fontsize=9,
    pdf_pages=None,
    fold_change=False,
):
    """Multi-page PDF: a true 2D grid of diff-bar panels — columns = ``grid_axis_cols[0]``,
    rows = ``grid_axis_cols[1]`` — for a binary ``condition_col`` (exactly one pairwise
    comparison, e.g. "contact" vs "no_contact").

    Unlike ``plot_condition_diff_grid`` (which always dedicates the row axis to the pairwise
    condition-level comparisons and pools every group column into a single column axis), this
    variant only makes sense when there's exactly one comparison to show per cell — freeing both
    ``grid_axis_cols`` to be true grid axes instead. ``extra_group_cols``, if given, paginate into
    one full grid page per unique combination rather than adding a third grid dimension.
    """
    class_order = [str(c) for c in list(class_order)]
    extra_group_cols = [c for c in (extra_group_cols or []) if c in sample_metadata.columns]
    grid_axis_cols = [c for c in grid_axis_cols if c in sample_metadata.columns]
    if len(grid_axis_cols) != 2:
        raise ValueError("plot_condition_diff_grid_2d requires exactly 2 grid_axis_cols (group_x and group_y).")
    col_x, col_y = grid_axis_cols[0], grid_axis_cols[1]

    panel_w = float(figsize_per_panel[0])
    panel_h = figsize_per_panel[1] if figsize_per_panel[1] is not None else max(1.2 + 0.45 * len(class_order), 3.0)
    header_w = 1.6
    header_h = 0.35

    out_pdf = str(out_pdf)
    long_rows = []

    if extra_group_cols:
        page_labels = _make_group_label(sample_metadata, extra_group_cols).astype(str)
        page_keys = sorted(page_labels.dropna().unique().tolist())
    else:
        page_labels = pd.Series(["(all)"] * len(sample_metadata), index=sample_metadata.index)
        page_keys = ["(all)"]

    with (nullcontext(pdf_pages) if pdf_pages is not None else PdfPages(out_pdf)) as pdf:
        for page_key in page_keys:
            page_metadata = sample_metadata[page_labels == page_key]
            if len(page_metadata) == 0:
                continue

            diff_stats_by_facet = compute_condition_diff_stats_pairwise(
                per_sample_class_props,
                page_metadata,
                class_order=class_order,
                condition_col=condition_col,
                group_cols=grid_axis_cols,
            )
            pair_keys = list(next(iter(diff_stats_by_facet.values()), {}).keys())
            if len(pair_keys) > 1:
                raise ValueError(
                    f"plot_condition_diff_grid_2d expects a binary condition_col='{condition_col}' "
                    f"(exactly one pairwise comparison); found {len(pair_keys)}."
                )
            level_a, level_b = pair_keys[0] if pair_keys else (None, None)

            col_x_vals = sorted(page_metadata[col_x].astype(str).dropna().unique().tolist())
            col_y_vals = sorted(page_metadata[col_y].astype(str).dropna().unique().tolist())
            nrows_data = max(1, len(col_y_vals))
            ncols_data = max(1, len(col_x_vals))

            global_xmax = 0.0
            if level_a is not None:
                for pairs in diff_stats_by_facet.values():
                    d = pairs.get((level_a, level_b))
                    if d is not None and len(d) > 0:
                        global_xmax = max(global_xmax, _diff_plus_se_max(d, fold_change=fold_change))
            global_xmax = _diff_global_xmax(global_xmax, fold_change)

            page_title = title if level_a is not None else f"{title} — no {condition_col} comparison available"
            if page_key != "(all)":
                page_title += f" ({', '.join(extra_group_cols)}: {page_key})"
            fig_w = header_w + panel_w * ncols_data
            page_title, top_in = _diff_grid_title_margin_in(page_title, fig_w)
            fig, outer, fig_h = _diff_grid_figure(
                fig_w, [header_h] + [panel_h] * nrows_data, top_in,
                ncols=1 + ncols_data, width_ratios=[header_w] + [panel_w] * ncols_data,
            )
            fig.add_subplot(outer[0, 0]).axis("off")

            for c, col_x_val in enumerate(col_x_vals):
                ax_ch = fig.add_subplot(outer[0, c + 1])
                ax_ch.axis("off")
                ax_ch.text(
                    0.5, 0.5, str(col_x_val),
                    ha="center", va="center", fontsize=label_fontsize, fontweight="bold",
                    transform=ax_ch.transAxes,
                )

            for r, col_y_val in enumerate(col_y_vals):
                ax_rh = fig.add_subplot(outer[r + 1, 0])
                ax_rh.axis("off")
                ax_rh.text(
                    0.93, 0.5, _wrap_row_label(str(col_y_val)),
                    ha="right", va="center", ma="right", fontsize=label_fontsize, fontweight="bold",
                    transform=ax_rh.transAxes,
                )

                for c, col_x_val in enumerate(col_x_vals):
                    facet_label = f"{col_x_val} | {col_y_val}"
                    ax = fig.add_subplot(outer[r + 1, c + 1])
                    diff_df = None
                    if level_a is not None:
                        diff_df = diff_stats_by_facet.get(facet_label, {}).get((level_a, level_b))
                        header = f"{level_a}  vs  {level_b}"
                        n_label = _panel_n_label(diff_df)
                        if n_label:
                            header = f"{header}\n{n_label}"
                        ax.set_title(
                            header,
                            fontsize=max(label_fontsize - 2, 6), fontweight="normal", pad=8,
                        )
                    if not _diff_df_has_data(diff_df):
                        ax.text(0.5, 0.5, "—", ha="center", va="center", fontsize=10, transform=ax.transAxes)
                        ax.axis("off")
                        continue
                    draw_diff_barh(ax, class_order, diff_df, colors, xlim=global_xmax, fold_change=fold_change)
                    if c > 0:
                        ax.set_yticklabels([])

                    df_long = diff_df.copy()
                    df_long[col_x] = col_x_val
                    df_long[col_y] = col_y_val
                    if extra_group_cols:
                        for gc, gv in zip(extra_group_cols, str(page_key).split(" | ")):
                            df_long[gc] = gv
                    df_long["level_a"] = level_a
                    df_long["level_b"] = level_b
                    long_rows.append(df_long)

            fig.suptitle(page_title, fontsize=11, fontweight="bold", y=1.0 - 0.12 / fig_h, va="top")
            _add_diff_bar_legend(fig, y=0.06 / fig_h, fold_change=fold_change)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    csv_path = None
    if out_csv is not None:
        merged = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
        csv_path = str(out_csv)
        merged.to_csv(csv_path, index=False)

    return {"pdf_path": out_pdf, "csv_path": csv_path}


def _sem(x):
    """Standard error of the mean; 0.0 (not NaN) when n <= 1, so a condition backed by a
    single unit at a timepoint still draws a visible mean line with a zero-width ribbon."""
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    n = len(x)
    return float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def build_condition_time_series_raw_table(
    long_by_unit_df,
    unit_metadata,
    *,
    condition_col,
    group_cols=None,
    condition_groups=None,
    unit_col_name="comparison_unit",
    time_col="time",
    minutes_per_frame=None,
):
    """Join a per-unit long-form time-series table (as built by
    ``state_composition._build_relative_plot_data_table(relative_by_unit,
    label_col_name=unit_col_name)`` — columns ``[unit_col_name, time_col, "state_id",
    "relative_proportion"]``) with per-unit metadata (indexed by the same unit key,
    columns including ``condition_col`` + ``group_cols``) into the raw, per-unit,
    per-timepoint, per-class table exported alongside the plot.

    If ``condition_groups`` is given, raw ``condition_col`` levels are relabeled to
    their merged group first (same semantics as ``compute_condition_diff_stats_pairwise``),
    dropping rows whose level isn't in the mapping — so a user who pools levels for the
    pairwise diff-bar section sees the same pooled grouping here too.

    Adds a ``time_minutes`` column (``time_col`` * ``minutes_per_frame``) only when
    ``minutes_per_frame`` is given — its absence signals no time metadata was available.
    """
    meta_cols = [condition_col] + [c for c in (group_cols or []) if c in unit_metadata.columns]
    out = long_by_unit_df.merge(
        unit_metadata[meta_cols], left_on=unit_col_name, right_index=True, how="left",
    )
    if condition_groups:
        out[condition_col] = out[condition_col].astype(str).map(condition_groups)
        out = out.dropna(subset=[condition_col])
    if minutes_per_frame is not None:
        out["time_minutes"] = out[time_col] * float(minutes_per_frame)
    return out


def compute_condition_time_series_stats(
    raw_long_df,
    *,
    class_order,
    condition_col,
    group_cols=None,
    time_col="time",
    class_col="state_id",
    value_col="relative_proportion",
):
    """Aggregate raw per-unit rows (from ``build_condition_time_series_raw_table``) to
    mean/SEM/n per (group label, condition_col level, time_col value, class_col level).

    Returns columns: group, condition, class, time, time_unit, mean, sem, n. ``mean``/
    ``sem`` stay in [0, 1] fraction units (same scale as ``relative_proportion``) — a
    percent conversion is display-only, done by ``plot_condition_time_series_grid``.
    """
    class_order = [str(c) for c in list(class_order)]
    df = raw_long_df.copy()
    df[class_col] = df[class_col].astype(str)
    df = df[df[class_col].isin(class_order)]
    valid_group_cols = [c for c in (group_cols or []) if c in df.columns]
    df["group"] = _make_group_label(df, valid_group_cols)
    df["condition"] = df[condition_col].astype(str)

    if len(df) == 0:
        return pd.DataFrame(columns=["group", "condition", "class", "time", "time_unit", "mean", "sem", "n"])

    g = (
        df.groupby(["group", "condition", class_col, time_col], observed=True)[value_col]
        .agg(mean="mean", sem=_sem, n="count")
        .reset_index()
        .rename(columns={class_col: "class", time_col: "time"})
    )
    g["time_unit"] = "minutes" if time_col == "time_minutes" else "frame"
    return g.sort_values(["group", "class", "condition", "time"]).reset_index(drop=True)


def plot_condition_time_series_grid(
    stats_df,
    *,
    class_order,
    condition_levels,
    colors,
    title,
    out_pdf,
    out_csv=None,
    time_label="Time (frame)",
    ncols=2,
    max_rows_per_page=3,
    figsize_per_panel=(3.6, 2.6),
    pdf_pages=None,
    suppress_single_unit_sem=True,
):
    """Multi-page PDF: one page (or page-set) per ``stats_df['group']`` section, each a
    facet grid — one panel per ``class_order`` entry, ``ncols`` columns x up to
    ``max_rows_per_page`` rows per page (paginated via ``_chunk_list`` when
    ``class_order`` doesn't fit) — with one mean-%-of-cells line + shaded SE ribbon per
    ``condition_levels`` entry (any count >= 1, not just 2). The caller is expected to have
    written the underlying per-unit values to a CSV.

    ``colors`` maps ``condition_levels`` -> color (a distinct palette from cluster/class
    colors, since those are used elsewhere for bars/stacks).
    ``suppress_single_unit_sem=True`` hides a condition's ribbon at a timepoint backed by
    n<=1 units (its SEM is legitimately 0.0 there, not informative) while still drawing
    its mean line.

    If ``pdf_pages`` (an open ``PdfPages``) is given, pages are appended to it instead of
    a standalone ``out_pdf`` file being created — same passthrough as
    ``plot_condition_diff_grid``.
    """
    class_order = [str(c) for c in list(class_order)]
    condition_levels = [str(c) for c in list(condition_levels)]
    out_pdf = str(out_pdf)
    panels_per_page = max(1, int(ncols) * int(max_rows_per_page))

    with (nullcontext(pdf_pages) if pdf_pages is not None else PdfPages(out_pdf)) as pdf:
        if len(class_order) == 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(
                0.5, 0.5, "No classes available for over-time dynamics.",
                ha="center", va="center", wrap=True,
            )
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
        else:
            groups = sorted(stats_df["group"].dropna().unique().tolist()) or ["(all)"]
            for group_label in groups:
                group_df = stats_df[stats_df["group"] == group_label]
                for page_classes in _chunk_list(class_order, panels_per_page):
                    n_panels = len(page_classes)
                    n_rows = max(1, int(np.ceil(n_panels / ncols)))
                    fig, axes = plt.subplots(
                        n_rows, ncols,
                        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * n_rows),
                        squeeze=False,
                    )
                    axes_flat = axes.flatten()
                    for ax, class_name in zip(axes_flat, page_classes):
                        panel_df = group_df[group_df["class"] == class_name]
                        for level in condition_levels:
                            s = panel_df[panel_df["condition"] == level].sort_values("time")
                            if len(s) == 0:
                                continue
                            color = colors.get(level, "#808080")
                            ax.plot(s["time"], s["mean"] * 100.0, label=level, color=color, linewidth=1.8)
                            has_ribbon = (not suppress_single_unit_sem) or bool((s["n"] > 1).any())
                            if has_ribbon:
                                ax.fill_between(
                                    s["time"], (s["mean"] - s["sem"]) * 100.0, (s["mean"] + s["sem"]) * 100.0,
                                    color=color, alpha=0.2, linewidth=0,
                                )
                        ax.set_title(class_name, fontsize=9, fontweight="bold")
                        ax.set_xlabel(time_label, fontsize=8)
                        ax.set_ylabel("% of cells", fontsize=8)
                        ax.tick_params(labelsize=7)
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                    for ax in axes_flat[n_panels:]:
                        ax.axis("off")

                    handles = [Patch(facecolor=colors.get(lvl, "#808080"), label=lvl) for lvl in condition_levels]
                    legend_ncol, _, legend_margin_in = legend_layout(len(handles), base_margin_in=0.6)
                    fig.legend(handles=handles, loc="lower center", ncol=legend_ncol, frameon=False, fontsize=8)
                    page_title = title if group_label == "(all)" else f"{title} — {group_label}"
                    fig.suptitle(page_title, fontsize=11, fontweight="bold", y=0.99)
                    fig_h = figsize_per_panel[1] * n_rows
                    fig.tight_layout(rect=(0.02, legend_margin_in / fig_h, 0.98, 0.93))
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)

    csv_path = None
    if out_csv is not None:
        csv_path = str(out_csv)
        stats_df.to_csv(csv_path, index=False)
    return {"pdf_path": out_pdf, "csv_path": csv_path}
