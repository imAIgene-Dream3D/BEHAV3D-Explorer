"""UMAP scatter pages shared by the full diagnostics PDF and the UMAP-only PDF."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw_umap_pages(
    pdf,
    umap_embedding,
    *,
    labels,
    cluster_order,
    color_map,
    cluster_key,
    basis_label,
    umap_param_text,
    group_values=None,
    group_col=None,
):
    """Add the UMAP-by-cluster page (and UMAP-by-group when ``group_col`` is given) to ``pdf``."""
    label_array = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    for cluster in cluster_order:
        mask = label_array == str(cluster)
        ax.scatter(
            umap_embedding[mask, 0],
            umap_embedding[mask, 1],
            s=18,
            alpha=0.8,
            color=color_map[cluster],
            label=str(cluster),
            linewidths=0,
        )
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_title(f"{basis_label} UMAP by cluster\n({umap_param_text})")
    ax.legend(title=str(cluster_key), loc="best", frameon=False, markerscale=1.4)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    if group_col is None or group_values is None:
        return
    groups = pd.Series(group_values).astype(str)
    group_order = sorted(groups.unique().tolist())
    fig, ax = plt.subplots(figsize=(7, 6))
    gcmap = plt.get_cmap("Set2")
    gcolor_map = {grp: gcmap(i % gcmap.N) for i, grp in enumerate(group_order)}
    for grp in group_order:
        mask = groups.to_numpy() == grp
        ax.scatter(
            umap_embedding[mask, 0],
            umap_embedding[mask, 1],
            s=18,
            alpha=0.8,
            color=gcolor_map[grp],
            label=grp,
            linewidths=0,
        )
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_title(f"{basis_label} UMAP by {group_col}\n({umap_param_text})")
    ax.legend(title=str(group_col), loc="best", frameon=False, markerscale=1.4)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
