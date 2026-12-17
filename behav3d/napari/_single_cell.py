"""
BEHAV3D napari plugin – Single Cell Analysis Tab.

Provides two inner sub-tabs:

- **🔬 State Classification** — HMM-based behavioral state clustering,
  intrinsic + full cluster renaming, reports (Step 3), and inline
  backprojection (Step 4).
- **🛤️ Track Classification** — DTW-based trajectory clustering, rename,
  RF train/apply (Step 3), create plots (Step 4), and inline
  backprojection (Step 5).

Both sub-tabs show a warning banner + disable their steps when the
prerequisite file for that cell type is not found on disk. The "Apply"
sections at the top remain enabled so existing outputs can always be loaded.
"""
from __future__ import annotations

import datetime
import os
import traceback
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from behav3d.napari._analysis import CollapsibleSection, DualListGroupSelector
from behav3d.napari._background_runner import (
    BackgroundOperation,
    ProgressBarRow,
    ThreadSafeLogger,
    install_busy_guard,
    fire_extra_callback,
    guarded,
    refuse_if_busy,
    warn_if_busy,
)
from behav3d.napari._pdf_view import open_pdf_in_napari_async
from behav3d.napari._rename_dialog import RenameClusterDialog
from behav3d.napari._preview_dims import (
    clear_viewer_layers,
    close_backprojection_legend_docks,
    disconnect_all_preview_dims_listeners,
    register_preview_dims_listener,
    stop_dim_playback,
    unregister_preview_dims_listener,
)
from behav3d.core.qt_help import (
    HelpButton, make_help_row, reset_scroll_on_page_change, scroll_to_top,
    set_scroll_content_enabled,
)
from behav3d.core.utils import rmtree_ignore_missing, format_timepoints_as_time
from behav3d.core.metadata import resolve_metadata_csv_path
from behav3d.core.queue_model import Artifact
from behav3d.napari._queue_job import ReportJobMixin, beside


# ═══════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════════

def _detect_sc_cell_types(metadata_loader) -> list[str]:
    """Return immune + other cell types (non-multicolor), plus any
    ``cell_type_groups`` (yml-based, post-filtering) groups categorized as
    immune/other."""
    if metadata_loader is None or getattr(metadata_loader, "metadata", None) is None:
        return []
    try:
        from behav3d.core.metadata import (
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            detect_merged_cell_types_from_metadata,
            filter_multicolor_inputs,
        )
        from behav3d.widgets.utils import detect_cell_type_category
        from behav3d.analysis.grouping import list_cell_type_groups, group_category

        md = metadata_loader.metadata
        imm = list(filter_multicolor_inputs(detect_immune_cell_types_from_metadata(md)))
        oth = list(filter_multicolor_inputs(detect_other_cell_types_from_metadata(md)))

        for ct in detect_merged_cell_types_from_metadata(md):
            try:
                cat = detect_cell_type_category(ct, md)
            except Exception:
                cat = "immune"
            if cat == "immune" and ct not in imm:
                imm.append(ct)
            elif cat == "other" and ct not in oth:
                oth.append(ct)

        # Every group is offered here regardless of its best-effort display
        # category — groups exist specifically for Population Dynamics/Single
        # Cell use (see behav3d/analysis/grouping.py), so an "organoid"
        # category (picked from the group's first member, for icon/bucket
        # purposes only) must never cause a group to be silently dropped.
        params = getattr(metadata_loader, "behav3d_parameters", {}) or {}
        for group_id in list_cell_type_groups(params):
            cat = group_category(params, md, group_id)
            if cat == "other":
                if group_id not in oth:
                    oth.append(group_id)
            elif group_id not in imm:
                imm.append(group_id)

        return imm + oth
    except Exception:
        traceback.print_exc()
        return []


def _group_tracked_status_for(metadata_loader, cell_type):
    """Return ``{"built", "total"}`` tracked-segment status if ``cell_type``
    is a group, else ``None`` (not a group, or status can't be determined).

    Training (HMM/DTW) only needs the group's merged track-features CSV
    (already produced at group-creation time), so this is only relevant for
    gating backprojection/exemplar features, which need per-sample tracked
    zarrs built via ``create_group_tracked_segments``.
    """
    if metadata_loader is None or not cell_type:
        return None
    try:
        from behav3d.analysis.grouping import (
            group_tracked_segments_status,
            list_cell_type_groups,
        )

        params = getattr(metadata_loader, "behav3d_parameters", {}) or {}
        if cell_type not in list_cell_type_groups(params):
            return None
        output_dir = getattr(metadata_loader, "output_dir", None)
        metadata = getattr(metadata_loader, "metadata", None)
        if not output_dir or metadata is None:
            return None
        return group_tracked_segments_status(output_dir, cell_type, metadata)
    except Exception:
        return None


def _apply_group_tracked_gate(warning_label, grp_bp, metadata_loader, cell_type):
    """Disable ``grp_bp`` (Backprojection) and warn if ``cell_type`` is a
    group with no tracked segments built yet.

    Only touches the backprojection group box — training group boxes are
    left alone since training doesn't need tracked segments.
    """
    status = _group_tracked_status_for(metadata_loader, cell_type)
    if status is None or status["built"] > 0:
        return
    grp_bp.setEnabled(False)
    extra = (
        f"⚠ Tracked segments not built for group '{cell_type}' — "
        "Backprojection/Exemplar export unavailable.\n"
        "Build them from the Group Builder dialog (Analysis tab) → "
        "'Build Tracked Segments'."
    )
    # Only stack onto an already-visible warning set earlier in this same
    # prerequisite check; a hidden label may hold stale text from a
    # previous cell-type selection.
    if warning_label.isVisible() and warning_label.text():
        warning_label.setText(f"{warning_label.text()}\n\n{extra}")
    else:
        warning_label.setText(extra)
    warning_label.show()


def _log_backprojection_manifest(log_fn, manifest):
    """Log a backprojection export manifest's success/skip/error counts.

    ``manifest`` is the dict returned by
    ``export_behavioral_state_backprojection_zarrs`` (and, transitively,
    ``export_track_cluster_backprojection``): keys ``output_paths``,
    ``skipped_samples``, ``errors``. Per-sample skip/error reasons
    previously only reached ``warnings.warn`` (invisible in the GUI) — this
    surfaces them in the log instead, which matters most for a group whose
    tracked segments haven't been built for every sample yet.
    """
    if not isinstance(manifest, dict):
        log_fn("✅ Backprojection export done.")
        return
    n_ok = len(manifest.get("output_paths", {}) or {})
    skipped = manifest.get("skipped_samples", []) or []
    errors = manifest.get("errors", []) or []
    log_fn(f"✅ Backprojection export done: {n_ok} sample(s) written.")
    if skipped:
        preview = "; ".join(
            f"{s.get('sample_name', '?')} ({s.get('reason', 'unknown')})"
            for s in skipped[:5]
        )
        more = f" (+{len(skipped) - 5} more)" if len(skipped) > 5 else ""
        log_fn(f"⚠ {len(skipped)} sample(s) skipped: {preview}{more}")
    if errors:
        preview = "; ".join(
            f"{e.get('sample_name', '?')} ({e.get('error', 'unknown')})"
            for e in errors[:5]
        )
        more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        log_fn(f"❌ {len(errors)} sample(s) errored: {preview}{more}")


def _style_primary(btn: QPushButton):
    btn.setStyleSheet(
        "QPushButton { background: #28a745; color: white; font-weight: bold; "
        "border-radius: 4px; padding: 5px 10px; }"
        "QPushButton:hover { background: #218838; }"
        "QPushButton:disabled { background: #3a3a3a; color: #666; }"
    )


def _style_secondary(btn: QPushButton):
    btn.setStyleSheet(
        "QPushButton { background: #2d5a8e; color: #ddd; font-weight: bold; "
        "border-radius: 4px; padding: 5px 10px; }"
        "QPushButton:hover { background: #3a72b3; }"
        "QPushButton:disabled { background: #3a3a3a; color: #666; }"
    )


def _style_rename(btn: QPushButton):
    btn.setStyleSheet(
        "QPushButton { background: #5a3e7a; color: #ddd; font-weight: bold; "
        "border-radius: 4px; padding: 5px 10px; }"
        "QPushButton:hover { background: #7a5ea0; }"
        "QPushButton:disabled { background: #3a3a3a; color: #666; }"
    )


def _style_backprojection_box(grp: QGroupBox) -> None:
    """Style the "Backprojection" group box as a rounded accent card, matching
    the "guidedCard" look of the Reports & Plots entry (see
    ``AnalysisExplainer`` in ``_guided.py``) but red instead of orange/blue —
    Backprojection isn't a Guided-mode entry itself, so it can't reuse that
    widget directly.
    """
    grp.setObjectName("backprojectionCard")
    grp.setStyleSheet(
        "QGroupBox#backprojectionCard { background:#2a2a2e; "
        "border:1px solid #8e3b3b; border-radius:10px; margin-top:1.2em; "
        "padding-top:10px; font-weight:bold; }"
        "QGroupBox#backprojectionCard::title { subcontrol-origin: margin; "
        "subcontrol-position: top left; left:10px; padding:0 6px; "
        "color:#e57373; font-size:14px; }"
    )


class _QueueAwareMixin:
    """Lets a sub-tab know what the processing queue is going to create."""

    _queue_lookup = None

    def set_queue_lookup(self, lookup) -> None:
        """``lookup(Artifact) -> bool``, see ``ProcessingQueuePanel.will_produce``."""
        self._queue_lookup = lookup

    def _queued(self, kind: str, ct: str) -> bool:
        return bool(self._queue_lookup and self._queue_lookup(Artifact(kind, ct)))

    def _predicted_contact_columns(self, ct: str) -> list:
        """Contact columns a queued feature extraction is expected to write."""
        if not (self._queued("features", ct) or self._queued("filtered", ct)):
            return []
        from behav3d.napari._analysis import _detect_cell_types

        organoids, immune, other = _detect_cell_types(self.metadata_loader)
        return sorted(f"{c}_contact" for c in [*organoids, *immune, *other] if c != ct)


#: State clustering settings that can only be chosen once the feature file exists.
_STATE_FEATURE_KEYS = ("features", "binary_features_to_group", "log_scale_features")


def _saved_feature_choice(cfg: dict) -> dict:
    """The feature selection the State tab would show for this saved config."""
    features = cfg.get("selected_features", cfg.get("features"))
    log = cfg.get("log_scale_features")
    return {
        "features": list(_DEFAULT_TIMEPOINT_FEATURES if features is None else features),
        "binary": list(cfg.get("binary_features_to_group") or []),
        "log": list(_DEFAULT_LOG_SCALE_FEATURES if log is None else log),
    }


def _features_for_pending_run(settings: dict, csv_path, metadata) -> dict:
    """Turn settings frozen without a feature file into runnable ones (no Qt)."""
    import pandas as pd
    from behav3d.widgets.utils import excluded_non_behavior_columns

    columns = list(pd.read_csv(csv_path, nrows=0).columns)
    excluded = excluded_non_behavior_columns(columns, metadata=metadata)
    found = _scan_state_feature_columns(csv_path, [c for c in columns if c not in excluded])
    choice = settings["feature_choice"]
    features = [c for c in found["feat_cols"] if c in set(choice["features"])]
    binary = [c for c in found["bin_cols"] if c in set(choice["binary"])]
    if not (features or binary):
        raise ValueError("None of the selected features is in the feature file.")
    params = {
        k: v for k, v in settings.items() if k not in ("features_pending", "feature_choice")
    }
    return {
        **params,
        "features": features,
        "binary_features_to_group": binary,
        "log_scale_features": [c for c in features if c in set(choice["log"])],
    }


def _default_heatmap_features(out, ct, track_adata=None) -> list:
    """The features a heatmap preselects, for steps queued before any were listed."""
    from behav3d.analysis.behavior.track.visualization.plots.feature_heatmap import (
        list_track_feature_candidates,
    )
    return list(list_track_feature_candidates(str(out), ct, track_adata=track_adata)[1])


def _make_queue_btn() -> QPushButton:
    btn = QPushButton("+🛒")
    btn.setFixedSize(36, 28)
    btn.setToolTip("Add to Processing Queue")
    btn.setStyleSheet(
        "QPushButton { background: #1a1a2e; color: #ffc107; "
        "border: 1px solid #ffc107; border-radius: 4px; "
        "font-size: 11px; font-weight: bold; }"
        "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
    )
    return btn


def _make_view_btn() -> QPushButton:
    btn = QPushButton("👁")
    btn.setFixedSize(36, 28)
    btn.setToolTip("View latest result (enabled once it exists)")
    btn.setEnabled(False)
    btn.setStyleSheet(
        "QPushButton { background: #1a2e1a; color: #6dd56d; "
        "border: 1px solid #6dd56d; border-radius: 4px; "
        "font-size: 12px; font-weight: bold; }"
        "QPushButton:hover { background: #6dd56d; color: #1a2e1a; }"
        "QPushButton:disabled { background: #1a1a1a; color: #555; "
        "border: 1px solid #333; }"
    )
    return btn


def _wire_view_btn(btn: QPushButton, handler, kind: str) -> None:
    """Connect a 👁 button to *handler*, passing the button along.

    The handler needs the button so a multi-result chooser menu can be popped
    up underneath it; a bare ``QMenu.exec_()`` is equivalent to ``exec_(pos())``
    and a never-shown menu's ``pos()`` is (0, 0), i.e. the screen corner.
    """
    btn.clicked.connect(lambda: handler(kind, btn))


def _link_spinboxes(first, second) -> None:
    """Keep two spin boxes at the same value, whichever one the user changes.

    Setting a spin box to the value it already has does not re-emit, so the two
    connections cannot loop.
    """
    first.valueChanged.connect(second.setValue)
    second.valueChanged.connect(first.setValue)


def _save_renamed_in_background(owner, dlg, path, *, desc, buttons, on_saved, key_attr):
    """Write a renamed model to disk in a background job, then call ``on_saved``.

    ``dlg`` is a ``RenameClusterDialog(defer_persist=True)``. When it has nothing
    to write, ``on_saved`` runs at once. After the write the owner's cached file
    key (``key_attr``) is refreshed so the next reload recognises the file as the
    copy already in memory instead of reading it again.
    """
    if not getattr(dlg, "persist_pending", False):
        on_saved()
        return

    def _restore_buttons():
        # The job re-enables every button it was given; put each back to the
        # state the tab itself wants (e.g. "Rename full" needs a full model).
        refresh = getattr(owner, "_refresh_buttons", None)
        if callable(refresh):
            refresh()

    def _saved(_result):
        setattr(owner, key_attr, _file_key(path))
        _restore_buttons()
        on_saved()

    def _failed(err):
        _restore_buttons()
        owner._log(
            f"❌ Could not save the renamed clusters (the new names only exist in this session): {err}"
        )

    owner._bg.run(
        fn=dlg.persist,
        desc=desc,
        progress_row=owner.progress_row,
        buttons=buttons,
        viewer=owner.viewer,
        inject_progress=False,
        on_done=_saved,
        on_failed=_failed,
    )


_UMAP_ONLY_TIP = (
    "Redraws only the UMAP plots with the settings above (quick). "
    "Create Diagnostics refreshes everything: cluster counts, distance heatmap, group plots, "
    "example and medoid overviews, and saves the model. "
    "Available once trajectory clustering has been run."
)
# The PDF written by "Calculate UMAP only" (and by Create Diagnostics' UMAP pages).
_UMAP_PDF_GLOB = "*umap_plots*.pdf"


def _make_timepoint_time_label() -> QLabel:
    """Return a small muted QLabel for showing a timepoint-window's real-time equivalent."""
    lbl = QLabel("")
    lbl.setStyleSheet("color: #999; font-style: italic; font-size: 10px;")
    return lbl


def _clear_layout(layout) -> None:
    """Remove and delete everything in ``layout``, including widgets inside nested
    layouts (``takeAt`` alone only detaches a nested layout, leaving its widgets
    drawn on the parent - e.g. stacked, overlapping checkbox grids).

    Widgets are only hidden and scheduled with ``deleteLater`` - never
    ``setParent(None)``, which hands them to Python and deletes them on the spot,
    possibly while Qt is still delivering an event to them (a hard crash)."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.deleteLater()
        elif item.layout() is not None:
            _clear_layout(item.layout())
            item.layout().deleteLater()


def _make_fold_change_checkbox() -> QCheckBox:
    """'Show fold change' toggle shared by the condition comparison reports."""
    chk = QCheckBox("Show fold change (log scale)")
    chk.setToolTip(
        "Plot each cluster's fold change (larger share / smaller share, drawn towards the "
        "condition where it is larger) on a log axis instead of the difference in percentage "
        "points. Shares below 0.2% are raised to 0.2% (hatched bars). The CSV always has both."
    )
    return chk


def _make_info_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
    lbl.setAlignment(Qt.AlignLeft | Qt.AlignTop)
    return lbl


def _scan_state_feature_columns(csv_path, usable_cols, cancel_check=None) -> dict:
    """Value-based binary/non-numeric column classification over the full
    track-features CSV. Pure pandas, no Qt/``self`` access — dispatched via
    ``BackgroundOperation`` from `StateClassificationSubTab._populate_dynamic_features`
    so the full-CSV scan doesn't block the Qt main thread.

    Columns that are not binary and cannot be parsed as continuous numbers
    (e.g. "touching_27ts" holding comma-separated contact-ID lists, or
    unit/label columns) must not be offered as selectable HMM features --
    picking one silently breaks the .h5ad write later on.

    Delegates to ``classify_feature_columns``: one pass over the CSV, memoized
    per file version, and shared with ``TrajectoryFeatureSelector``. ``cancel_check``
    is polled once per chunk, so a teardown mid-scan (e.g. app quit) stops it."""
    from behav3d.core.column_detection import classify_feature_columns
    result = classify_feature_columns(Path(csv_path), usable_cols, cancel_check=cancel_check)
    if cancel_check is not None and cancel_check():
        return {"bin_cols": [], "feat_cols": []}
    return {"bin_cols": result["bin_cols"], "feat_cols": result["feat_cols"]}


def _read_h5ad_shared(path, **kwargs):
    """``anndata.read_h5ad`` under the shared HDF5 lock (see ``core/h5_access``).

    Worker threads wait for any writer to finish. The GUI thread never blocks:
    if a background task is rewriting a file it gets a clear error (which the
    calling handler surfaces) rather than a frozen window or a corrupt read.
    """
    import threading

    import anndata as ad
    from behav3d.core.h5_access import H5Busy, h5_access

    on_gui = threading.current_thread() is threading.main_thread()
    try:
        with h5_access(blocking=not on_gui):
            return ad.read_h5ad(str(path), **kwargs)
    except H5Busy:
        raise RuntimeError(
            "An .h5ad result file is currently being written by a background task. "
            "Please wait for it to finish and try again."
        ) from None


_MISSING = object()
# (kind, (path, mtime_ns, size)) -> longest track length (None = unknown).
_MAX_TRACK_LEN_CACHE: dict = {}


def _h5ad_obs_codes(f, col):
    """Integer codes (``-1`` = missing) for one obs column of an open h5ad file,
    read as numpy arrays without building per-row Python objects. Handles both
    AnnData's categorical (categories/codes) group and plain array encodings."""
    import h5py
    import numpy as np
    import pandas as pd

    node = f["obs"][col]
    if isinstance(node, h5py.Group):
        return np.asarray(node["codes"][:], dtype=np.int64)
    codes, _ = pd.factorize(node[:])
    return np.asarray(codes, dtype=np.int64)


def _longest_group_size(codes_a, codes_b):
    """Largest number of rows sharing one ``(a, b)`` pair, ignoring rows where
    either code is ``-1`` (missing). Same result as a pandas
    ``groupby([a, b]).size().max()`` that drops NaN keys."""
    import numpy as np
    import pandas as pd

    valid = (codes_a >= 0) & (codes_b >= 0)
    if not valid.any():
        return 0
    a = codes_a[valid]
    b = codes_b[valid]
    combined = a * (int(b.max()) + 1) + b
    inverse, _ = pd.factorize(combined)
    return int(np.bincount(inverse).max())


def _compute_max_track_length(kind, path, cancel_check=None):
    """Longest ``(sample_name, TrackID)`` track in the given file, or ``None``.
    Pure numpy/pandas/h5py, no Qt: runs on a ``BackgroundOperation`` worker.

    ``kind`` is ``"csv"`` (a track-features/positions CSV) or ``"h5ad"`` (the
    behavioral-states file, whose obs columns are read straight from HDF5)."""
    try:
        import pandas as pd

        if kind == "csv":
            ids = pd.read_csv(path, usecols=["sample_name", "TrackID"])
            codes_a, _ = pd.factorize(ids["sample_name"])
            codes_b, _ = pd.factorize(ids["TrackID"])
            longest = _longest_group_size(codes_a.astype("int64"), codes_b.astype("int64"))
        else:
            import h5py
            from behav3d.core.h5_access import h5_read

            with h5_read(), h5py.File(str(path), "r") as f:
                obs = f.get("obs", {})
                if "sample_name" not in obs or "TrackID" not in obs:
                    return None
                codes_a = _h5ad_obs_codes(f, "sample_name")
                codes_b = _h5ad_obs_codes(f, "TrackID")
            if len(codes_a) == 0 or len(codes_a) != len(codes_b):
                return None
            longest = _longest_group_size(codes_a, codes_b)
        return longest if longest > 0 else None
    except Exception:
        return None


# (path, mtime_ns, size) -> (preprocessing dict, var names, obs column names)
_H5AD_LIGHT_META_CACHE: dict = {}


def _read_h5ad_light_meta(path):
    """``(preprocessing, var_names, obs_columns)`` of an h5ad file, read straight
    from HDF5 *without* loading the obs table (which ``read_h5ad(backed="r")``
    does, and which is O(rows) for a multi-GB states file). Memoized per file
    version. Returns ``None`` when the file can't be read this way, so callers
    can fall back to a backed ``read_h5ad``."""
    key = _file_key(path)
    if key is None:
        return None
    hit = _H5AD_LIGHT_META_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        import h5py
        try:
            from anndata.io import read_elem
        except ImportError:  # older anndata
            from anndata.experimental import read_elem

        with h5py.File(str(path), "r") as f:
            var_names = [str(v) for v in read_elem(f["var"]).index]
            obs_columns = {
                (c.decode() if isinstance(c, bytes) else str(c))
                for c in f["obs"].attrs["column-order"]
            }
            pre = {}
            if "uns" in f and "preprocessing" in f["uns"]:
                pre = read_elem(f["uns"]["preprocessing"])
    except Exception:
        return None
    result = (pre if isinstance(pre, dict) else {}, var_names, obs_columns)
    if len(_H5AD_LIGHT_META_CACHE) >= 8:
        _H5AD_LIGHT_META_CACHE.pop(next(iter(_H5AD_LIGHT_META_CACHE)))
    _H5AD_LIGHT_META_CACHE[key] = result
    return result


def _file_key(path):
    """``(path, mtime_ns, size)`` of ``path`` or ``None``: identifies one *version*
    of a file, so loaded data can be reused until the file is rewritten."""
    if not path:
        return None
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


def _backfill_original_behav3d_backprojection(adata, path, out, cell_type, loaded_key):
    """Bring an older original-BEHAV3D track h5ad up to date (per-frame file for
    backprojection, names from earlier notebook renames) and save it once.

    Runs on the loader thread. The file is only rewritten if nobody changed it
    since it was read (`loaded_key`), so a newer clustering result is never
    overwritten. Returns the file key to remember for the loaded data; failures
    only log, the load still succeeds."""
    if not out or not cell_type:
        return loaded_key
    try:
        from behav3d.analysis.behavior.track.feature_dtw import (
            ensure_original_behav3d_backprojection_source,
        )
        from behav3d.analysis.behavior.utils import _save_adata_obs_csv
        from behav3d.core.h5_access import h5_access, prepare_adata_for_write

        if not ensure_original_behav3d_backprojection_source(adata, str(out), cell_type):
            return loaded_key
        with h5_access(write=True):
            if _file_key(path) != loaded_key:
                return loaded_key  # changed meanwhile: keep the newer file, reload later
            prepare_adata_for_write(adata).write(str(path), compression="gzip")
            new_key = _file_key(path)
        _save_adata_obs_csv(adata, path)
        return new_key
    except Exception as exc:
        print(f"[BEHAV3D] Could not update {Path(path).name}: {exc}")
        return loaded_key


class _LatestOnlyLoader:
    """Background-load one file at a time; deliver only the *latest* request.

    The state/track sub-tabs preload the whole ``.h5ad`` on every ``_reload``
    (cell-type change, tab entry). The old code simply skipped a new request while
    a load was in flight, so after A -> B in quick succession A's data finished
    and was delivered as B's model -- wrong results shown with no error. Here a
    result is handed to ``on_done`` only if its path is still the one most
    recently requested; a different pending request restarts once the in-flight
    load ends, and :meth:`invalidate` discards an in-flight result outright.
    All methods run on the GUI thread; only ``loader`` runs on the worker.
    """

    def __init__(self, bg: BackgroundOperation) -> None:
        self._bg = bg
        self._want = None
        self._inflight = None
        self._pending = None

    def invalidate(self) -> None:
        self._want = None
        self._pending = None

    def request(self, path, loader, on_done, on_failed, desc="Loading data…") -> None:
        self._want = path
        if self._bg.is_running():
            if self._inflight == path:
                return  # same file already loading: its result is what we want
            self._pending = (path, loader, on_done, on_failed, desc)
            return
        self._start(path, loader, on_done, on_failed, desc)

    def _start(self, path, loader, on_done, on_failed, desc="Loading data…") -> None:
        self._inflight = path
        self._pending = None

        def _done(result):
            self._inflight = None
            if path == self._want:
                on_done(result)
            self._drain()

        def _failed(err):
            self._inflight = None
            if path == self._want:
                on_failed(err)
            self._drain()

        self._bg.run(fn=loader, inject_progress=False, desc=desc, on_done=_done, on_failed=_failed)

    def _drain(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] == self._want:
            self._start(*pending)


def _read_state_labels_quietly(full_path, state_col) -> list:
    """State labels of ``state_col`` in a behavioral-states h5ad, [] when unreadable."""
    try:
        from behav3d.analysis.behavior.state.killing_by_state import read_state_labels
        return read_state_labels(full_path, state_col)
    except Exception:
        traceback.print_exc()
        return []


def _read_state_killing_source(out, ct, full_path, features_csv, active_killing_cfg, state_col) -> dict:
    """Everything the Killing by State controls need from disk. Worker thread: no Qt here.

    Returns the Active Killing baseline settings (None with ``error`` set when the
    killing features are missing or stale) and the labels of the chosen state column.
    """
    import pandas as pd
    baseline = error = None
    try:
        from behav3d.analysis.behavior.state.killing_by_state import (
            resolve_killing_features_csv,
            resolve_killing_settings,
        )
        table = resolve_killing_features_csv(out, ct, features_csv)
        baseline = resolve_killing_settings(
            active_killing_cfg, out, ct, pd.read_csv(table, nrows=0).columns,
        )
    except Exception as exc:
        error = str(exc)
    return {
        "baseline": baseline,
        "error": error,
        "labels": _read_state_labels_quietly(full_path, state_col),
        "state_col": state_col,
    }


def _check_data_consistency(csv_path, h5ad_sources, groupby_cols) -> list:
    """Compare track IDs between the filtered track-features CSV and the
    track/behavioral-states h5ad output(s). Reads the full CSV (restricted
    to ``groupby_cols``) and the full ``.obs`` table of each h5ad (in
    ``backed="r"`` mode, so no X matrix is loaded). Pure pandas/anndata, no
    Qt/``self`` access — dispatched via ``BackgroundOperation`` from
    `SingleCellTab._refresh_data_consistency_warning` so these full-file
    reads don't block the Qt main thread."""
    import pandas as pd
    import anndata as ad
    from behav3d.analysis.behavior.track.contact_grouping import _normalize_id_column

    def _key_set(df):
        d = df[groupby_cols].copy()
        for col in groupby_cols:
            d[col] = _normalize_id_column(d[col])
        return set(map(tuple, d.drop_duplicates().to_numpy()))

    from behav3d.core.h5_access import h5_access

    csv_keys = _key_set(pd.read_csv(csv_path, usecols=groupby_cols))
    mismatches = []
    for label, path in h5ad_sources:
        # Hold the HDF5 lock for the whole open -> read -> close: a clustering run
        # rewriting this file concurrently would corrupt a backed-mode read.
        with h5_access():
            adata = ad.read_h5ad(str(path), backed="r")
            try:
                h5ad_keys = _key_set(adata.obs[groupby_cols])
            finally:
                if getattr(adata, "isbacked", False):
                    adata.file.close()
        missing = h5ad_keys - csv_keys
        if missing:
            mismatches.append((label, len(missing)))
    return mismatches


def _fit_list_widget_height(list_widget, min_rows: int = 2, max_rows: int = 5) -> None:
    """Size a QListWidget's height to its current item count instead of a fixed box,
    so a short candidate-column list doesn't leave a lot of empty space."""
    n = max(min_rows, min(list_widget.count(), max_rows))
    row_h = list_widget.sizeHintForRow(0) if list_widget.count() else 18
    list_widget.setFixedHeight(n * row_h + 2 * list_widget.frameWidth() + 4)


def _list_widget_items(list_widget) -> list[str]:
    """A QListWidget's item texts in row order (drag-reordering changes this)."""
    return [list_widget.item(i).text() for i in range(list_widget.count())]


def _refill_list_keep_selection(list_widget, items) -> None:
    """Replace a QListWidget's items with `items`, keeping the selection of the ones still present."""
    prev = {item.text() for item in list_widget.selectedItems()}
    list_widget.clear()
    list_widget.addItems(list(items))
    for i in range(list_widget.count()):
        item = list_widget.item(i)
        if item.text() in prev:
            item.setSelected(True)



def _inject_known_metadata_cols(adata, md_snapshot) -> None:
    """Inject known metadata grouping columns (exp_nr, well, *_line_condition) from the loaded
    metadata CSV into `adata.obs` when missing (for existing h5ad files that predate Fix 1 in
    classification.py), so a "group per page" selection drawn from those columns is guaranteed
    to be present on `adata.obs` by the time a report function reads it."""
    if md_snapshot is None or "sample_name" not in md_snapshot.columns:
        return
    known_meta = ["exp_nr", "well"] + [c for c in md_snapshot.columns if c.endswith("_line_condition")]
    cols_to_inject = [c for c in known_meta if c in md_snapshot.columns and c not in adata.obs.columns]
    if not cols_to_inject:
        return
    meta_map = (
        md_snapshot[["sample_name"] + cols_to_inject]
        .drop_duplicates("sample_name")
        .set_index("sample_name")
    )
    for col in cols_to_inject:
        adata.obs[col] = adata.obs["sample_name"].map(meta_map[col]).astype(str).fillna("(unknown)")


def _condition_levels_for_column(col, *, metadata_loader=None, adata=None, h5ad_path=None) -> list[str]:
    """Cheap, synchronous discovery of the distinct values of a metadata/obs column, for
    populating a "group conditions" level picker without triggering a full h5ad load.

    Tries, in order: the already-loaded metadata.csv DataFrame (covers exp_nr, well, and
    every *_line_condition column), an already-loaded AnnData's .obs (covers columns like
    origin_cell_type once a model is loaded in memory), then a targeted h5py read of just
    that one obs column on disk (same trick as `_read_h5ad_obs_column`/
    `_max_available_track_length` use for the fast synchronous phase of `_reload()`).
    """
    if not col:
        return []
    md = getattr(metadata_loader, "metadata", None) if metadata_loader else None
    if md is not None and col in md.columns:
        return sorted(md[col].dropna().astype(str).unique().tolist())
    if adata is not None and col in adata.obs.columns:
        return sorted(adata.obs[col].dropna().astype(str).unique().tolist())
    if h5ad_path is not None:
        try:
            import h5py
            from behav3d.core.h5_access import h5_read
            with h5_read(), h5py.File(str(h5ad_path), "r") as f:
                if "obs" in f and col in f["obs"]:
                    values = TrackClassificationSubTab._read_h5ad_obs_column(f, col)
                    return sorted({str(v) for v in values if v is not None})
        except Exception:
            pass
    return []


def _add_group_axis_row(layout: QVBoxLayout, label_text: str, combo: QComboBox):
    """Adds a "Label: [combo]" row to `layout`, followed by a "Group conditions" checkbox
    and an initially-hidden DualListGroupSelector beneath it - for merging that axis's
    metadata-column levels into two custom groups. Returns (checkbox, selector); the
    caller is responsible for connecting the checkbox's `toggled` signal and populating
    the selector's levels."""
    row = QHBoxLayout()
    row.addWidget(QLabel(label_text))
    row.addWidget(combo, stretch=1)
    layout.addLayout(row)
    checkbox = QCheckBox("Group conditions")
    checkbox.setToolTip(
        "Pool this axis's levels into two custom groups (left/right), instead of one "
        "panel per level."
    )
    layout.addWidget(checkbox)
    selector = DualListGroupSelector()
    selector.setVisible(False)
    layout.addWidget(selector)
    return checkbox, selector


def _make_browse_row(
    le: QLineEdit,
    btn: QPushButton,
    help_title: str = "",
    help_desc: str = "",
) -> QHBoxLayout:
    """Return HBoxLayout: [line_edit | browse_btn | ? help]."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(le, stretch=1)
    row.addWidget(btn)
    if help_title:
        row.addWidget(HelpButton(help_title, help_desc))
    return row


def _make_chk_help_row(chk: QCheckBox, title: str, desc: str) -> QHBoxLayout:
    """Return HBoxLayout: [checkbox | ? help]."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(chk)
    row.addWidget(HelpButton(title, desc))
    row.addStretch()
    return row


# ── Default selections (used when no prior config exists) ───────────────────
_DEFAULT_TIMEPOINT_FEATURES = {"speed", "sphericity", "elongation", "extent", "solidity"}
_DEFAULT_WINDOW_FEATURES    = {"net_displacement"}
_DEFAULT_LOG_SCALE_FEATURES = {"speed"}
# Feature-based trajectory clustering, when the behavioral-state features aren't
# used (net_displacement_tracklet is ticked by default too, see
# TrajectoryFeatureSelector).
_DEFAULT_TRAJECTORY_FEATURES        = {"speed", "percentage_dead_mask"}
_DEFAULT_TRAJECTORY_BINARY_FEATURES = {"any_organoid_contact"}

_TECHNICAL_OBS_COLS = {
    "position_t", "sample_name", "TrackID",
    # Legacy names (retired) kept here too, so files written before columns
    # were consolidated never offer them as feature-selection checkboxes.
    "intrinsic_behavioral_cluster", "full_behavioral_cluster",
    "hmm_intrinsic_behavioral_state", "behavioral_state",
    "full_behavioral_state", "hmm_intrinsic_behavioral_state_raw",
    "hmm_intrinsic_behavioral_state_confidence", "full_behavioral_state_confidence",
}

_CHANNEL_COLORS = ["cyan", "yellow", "green", "red", "blue", "magenta"]


def _bp_add_raw_channels(viewer, raw_img, sample_name, saved_channels, dim_order="TCZYX"):
    """Add raw_img to viewer as one Image layer per channel. Returns list of layer names."""
    import dask.array as da
    if not isinstance(raw_img, da.Array):
        raw_img = da.from_array(raw_img)
    if dim_order != "TCZYX" and len(dim_order) == 5:
        try:
            axes = [dim_order.index(d) for d in "TCZYX"]
            raw_img = da.transpose(raw_img, axes)
        except ValueError:
            pass
    n_channels = raw_img.shape[1] if raw_img.ndim >= 5 else 1
    added = []
    for c in range(n_channels):
        ch_data = raw_img[:, c, :, :, :] if raw_img.ndim >= 5 else raw_img
        saved = saved_channels.get(c) or saved_channels.get(str(c))
        color = saved["colormap"] if saved and "colormap" in saved else _CHANNEL_COLORS[c % len(_CHANNEL_COLORS)]
        layer_name = f"{sample_name} – Ch{c}"
        add_kwargs = dict(name=layer_name, colormap=color, blending="additive", visible=True)
        if saved and "contrast_limits" in saved:
            add_kwargs["contrast_limits"] = tuple(saved["contrast_limits"])
        viewer.add_image(ch_data, **add_kwargs)
        added.append(layer_name)
    return added


def _bp_save_channel_display(viewer, metadata_loader, out_dir_fn):
    """Snapshot current channel display settings and persist to YAML."""
    params = getattr(metadata_loader, "behav3d_parameters", None)
    if not isinstance(params, dict):
        return
    from behav3d.napari._loaders import snapshot_channel_display
    snapshot_channel_display(viewer, params)
    _save_behav3d_params(metadata_loader, out_dir_fn)


def _resolve_ui_state_col(adata, choice: str) -> str:
    """Map a state-column combo box's current text to the actual adata.obs column.

    The combo boxes offer the canonical column names (FULL_STATE_COL /
    INTRINSIC_STATE_COL) as choices, but a state adata read back from a file
    written before a column rename/consolidation may only have the legacy alias
    on disk — fall back to it via resolve_full_state_col/resolve_intrinsic_state_col
    so reports and backprojection still work against old files.
    """
    from behav3d.core.state_columns import (
        FULL_STATE_COL,
        INTRINSIC_STATE_COL,
        HMM_INTRINSIC_RAW_STATE_COL,
        resolve_full_state_col,
        resolve_intrinsic_state_col,
    )
    if choice == FULL_STATE_COL:
        return resolve_full_state_col(adata) or FULL_STATE_COL
    if choice == INTRINSIC_STATE_COL:
        return resolve_intrinsic_state_col(adata) or INTRINSIC_STATE_COL
    if choice == "raw_hmm_state":
        return HMM_INTRINSIC_RAW_STATE_COL
    return choice


def _render_compact_statebar_pixmap(
    track_df, state_color_map, state_col, time_col="position_t",
    figsize=(3.2, 0.34), dpi=100,
):
    """A bare colored strip (no axis/ticks) for one track's state history —
    the compact per-row version of `render_track_statebar_image` (see
    `behav3d.analysis.behavior.track.visualization.backprojection`), which
    always draws a `position_t` axis and is left untouched since the Track
    Classification click-dock depends on that look.

    Returns ``(pixmap, (xmin, xmax))``. The caller gets the time range back
    because the image is rendered flush to its edges (no margins), so a
    pixel x-coordinate maps linearly onto ``(xmin, xmax)`` across the full
    pixmap width — used by `_StateTimelineScrubber` to turn a click/drag
    position into a timepoint."""
    from behav3d.analysis.behavior.track.visualization.plots.exemplar_track_per_cluster import (
        _compute_state_bar_segments,
    )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import pyplot as plt
    from qtpy.QtGui import QImage, QPixmap

    segments, xlim = _compute_state_bar_segments(
        track_df=track_df, state_key=str(state_col), time_key=str(time_col),
        state_color_map=state_color_map,
    )
    fig, ax = plt.subplots(figsize=figsize, dpi=int(dpi))
    for start, width, color in segments:
        ax.broken_barh([(start, width)], (0.0, 1.0), facecolors=color)
    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgb = np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[..., :3], dtype=np.uint8)
    plt.close(fig)

    height, width = rgb.shape[0], rgb.shape[1]
    fmt_rgb = getattr(QImage, "Format_RGB888", None) or QImage.Format.Format_RGB888
    qimg = QImage(rgb.data, int(width), int(height), int(3 * width), fmt_rgb).copy()
    return QPixmap.fromImage(qimg), xlim


class _BehaviorMatchRowWidget(QWidget):
    """One 'Find a Behavior' match: a compact detail line plus its state bar
    underneath, both inside one table row. `table.selectRow(...)` updates the
    real selection model even though this cell holds a widget instead of a
    QTableWidgetItem, so clicking either line still selects the match."""

    def __init__(self, table, row_index, details_text, bar_pixmap, parent=None):
        super().__init__(parent)
        self._table = table
        self._row_index = row_index
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(2)
        detail_label = QLabel(details_text)
        detail_label.setStyleSheet("font-size: 10px; color: #ccc;")
        lay.addWidget(detail_label)
        bar_label = QLabel()
        if bar_pixmap is not None:
            bar_label.setPixmap(bar_pixmap)
        else:
            bar_label.setText("(state bar unavailable)")
            bar_label.setStyleSheet("font-size: 9px; color: #777;")
        lay.addWidget(bar_label)

    def mousePressEvent(self, event):
        self._table.selectRow(self._row_index)
        super().mousePressEvent(event)


class _StateTimelineScrubber(QWidget):
    """A visualized track's full state history as a bar, with a live time
    cursor. Clicking or dragging anywhere on it seeks the viewer to that
    timepoint.

    The colored strip is rendered once (via `_render_compact_statebar_pixmap`)
    and stretched to the widget's current size on every paint; the cursor is
    drawn as a plain line on top rather than being baked into a re-rendered
    matplotlib image each time, so dragging stays smooth — re-running
    matplotlib per mouse-move would be visibly janky. Pixel<->time mapping
    only ever uses `self.width()`, not the base pixmap's native resolution,
    so no resize handling is needed.
    """

    def __init__(self, base_pixmap, xlim, on_seek, parent=None):
        super().__init__(parent)
        self._base_pixmap = base_pixmap
        self._tmin, self._tmax = float(xlim[0]), float(xlim[1])
        self._on_seek = on_seek
        self._current_time = self._tmin
        self.setMinimumHeight(48)
        self.setCursor(Qt.PointingHandCursor)

    def set_current_time(self, t):
        self._current_time = float(t)
        self.update()

    def paintEvent(self, event):
        from qtpy.QtGui import QPainter, QPen, QColor

        painter = QPainter(self)
        if self._base_pixmap is not None:
            painter.drawPixmap(self.rect(), self._base_pixmap)
        span = self._tmax - self._tmin
        frac = 0.0 if span <= 0 else (self._current_time - self._tmin) / span
        frac = min(1.0, max(0.0, frac))
        x = int(round(frac * self.width()))
        painter.setPen(QPen(QColor("white"), 2))
        painter.drawLine(x, 0, x, self.height())
        painter.end()

    def _time_from_x(self, x):
        frac = min(1.0, max(0.0, x / max(1, self.width())))
        return int(round(self._tmin + frac * (self._tmax - self._tmin)))

    def _seek_to_x(self, x):
        t = self._time_from_x(x)
        self.set_current_time(t)
        if self._on_seek is not None:
            self._on_seek(t)

    def mousePressEvent(self, event):
        self._seek_to_x(event.pos().x())

    def mouseMoveEvent(self, event):
        # Qt only delivers move events while a button is held (no
        # setMouseTracking call), so this is drag-to-scrub, not hover.
        self._seek_to_x(event.pos().x())


def _save_behav3d_params(metadata_loader, out_dir_fn):
    params = getattr(metadata_loader, "behav3d_parameters", None)
    if not isinstance(params, dict):
        return
    cfg_path = getattr(metadata_loader, "behav3d_parameters_path", None)
    if cfg_path is None:
        out = out_dir_fn()
        if out:
            cfg_path = out / "behav3d_parameters.yml"
    if cfg_path is not None:
        try:
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(params, f, sort_keys=False)
        except Exception:
            pass


def _report_widget_value(widget):
    """A report widget's current setting as a plain YAML-safe value."""
    if isinstance(widget, DualListGroupSelector):
        return {
            "group_1": widget.left_items(),
            "group_2": widget.right_items(),
            "excluded": widget.excluded_items(),
        }
    if isinstance(widget, QCheckBox):
        return bool(widget.isChecked())
    if isinstance(widget, QSpinBox):
        return int(widget.value())
    if isinstance(widget, QDoubleSpinBox):
        return float(widget.value())
    if isinstance(widget, QComboBox):
        return widget.currentText()
    if isinstance(widget, QListWidget):
        return [
            widget.item(i).text() for i in range(widget.count()) if widget.item(i).isSelected()
        ]
    return None


def _apply_report_widget_value(widget, value) -> bool:
    """Set a report widget to a saved value. Returns False while the widget can't
    fully take it yet (combo option / list items not filled in), so the caller
    retries after the next refresh."""
    if isinstance(widget, DualListGroupSelector):
        saved = {k: [str(v) for v in (value or {}).get(k) or []] for k in ("group_1", "group_2", "excluded")}
        wanted = set().union(*saved.values())
        if not wanted:
            return True
        present = set(widget.left_items() + widget.right_items() + widget.excluded_items())
        if not present:
            return False
        widget.set_membership(saved["group_1"], saved["group_2"], saved["excluded"])
        return wanted <= present
    if isinstance(widget, QCheckBox):
        widget.setChecked(bool(value))
        return True
    if isinstance(widget, QSpinBox):
        widget.setValue(int(value))
        return True
    if isinstance(widget, QDoubleSpinBox):
        widget.setValue(float(value))
        return True
    if isinstance(widget, QComboBox):
        idx = widget.findText(str(value))
        if idx < 0:
            return False
        widget.setCurrentIndex(idx)
        return True
    if isinstance(widget, QListWidget):
        wanted = {str(v) for v in value or []}
        present = set(_list_widget_items(widget))
        if wanted and not present:
            return False
        for i in range(widget.count()):
            item = widget.item(i)
            item.setSelected(item.text() in wanted)
        return wanted <= present
    return True


class NodeOrderList(QWidget):
    """Drag-to-order list of a circular diagram's nodes, active while auto-arranging is off.

    Keeps the user's order while the data refreshes: states that disappear are dropped and new
    ones go last. `Reset` returns to the saved state order, `Use last auto-arranged order` copies
    the order of the last auto-arranged report, so a layout can be fine-tuned instead of redone.
    """

    def __init__(self, item_name, parent=None):
        super().__init__(parent)
        self._saved_order = []
        self._last_auto_order = []
        self._auto_arranging = False
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.label = QLabel(
            f"Node order - drag {item_name} to reorder (untick Auto-arrange nodes to use it). "
            "The top item is node 1 at the bottom of the circle, then counter-clockwise:"
        )
        self.label.setWordWrap(True)
        self.label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout.addWidget(self.label)
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.setDragDropMode(QAbstractItemView.InternalMove)
        self.list_widget.setDefaultDropAction(Qt.MoveAction)
        layout.addWidget(self.list_widget)
        buttons = QHBoxLayout()
        self.btn_reset = QPushButton("Reset to saved order")
        self.btn_reset.clicked.connect(self.reset_to_saved_order)
        self.btn_use_auto = QPushButton("Use last auto-arranged order")
        self.btn_use_auto.clicked.connect(lambda: self.set_order(self._last_auto_order))
        buttons.addWidget(self.btn_reset)
        buttons.addWidget(self.btn_use_auto)
        layout.addLayout(buttons)
        self._update_height()
        self._update_enabled()

    def _update_height(self):
        _fit_list_widget_height(self.list_widget, max_rows=10)

    def _update_enabled(self):
        manual = not self._auto_arranging
        self.label.setEnabled(manual)
        self.list_widget.setEnabled(manual)
        self.btn_reset.setEnabled(manual)
        self.btn_use_auto.setEnabled(manual and bool(self._last_auto_order))

    def order(self):
        return _list_widget_items(self.list_widget)

    def set_labels(self, saved_order):
        """Set which nodes exist, in the saved state order."""
        self._saved_order = list(saved_order)
        current = self.order()
        if set(current) != set(saved_order):
            self.set_order(current)

    def set_order(self, order):
        """Reorder the list; labels it doesn't have are ignored, and any it has but `order` leaves
        out go last, in saved order."""
        order = [str(label) for label in order]
        known = set(self._saved_order)
        ordered = [label for label in dict.fromkeys(order) if label in known]
        ordered += [label for label in self._saved_order if label not in set(ordered)]
        self.list_widget.clear()
        self.list_widget.addItems(ordered)
        self._update_height()

    def reset_to_saved_order(self):
        self.set_order(self._saved_order)

    def set_last_auto_order(self, order):
        self._last_auto_order = [str(label) for label in order or []]
        self._update_enabled()

    def set_auto_arranging(self, auto_arranging):
        self._auto_arranging = bool(auto_arranging)
        self._update_enabled()


class _ReportSettingsMixin:
    """Saves the settings a report ran with to behav3d_parameters.yml, under
    ``<_REPORT_SECTION>.<cell type>.<report>``, and restores them on reload.

    ``_REPORT_SETTINGS`` maps report -> {yml key: widget attribute name, or a
    (getter, setter) pair of method names}. Keys are applied in order, so a
    "Group in X" combo must come before the group selector it refills.
    """

    _REPORT_SECTION = ""
    _REPORT_SETTINGS: dict = {}

    def _transition_node_order_items(self):
        return self.transition_node_order.order()

    def _restore_transition_node_order(self, order) -> bool:
        if not self.transition_node_order.order():
            return False  # the data isn't loaded yet, so there is nothing to order
        self.transition_node_order.set_order(order or [])
        return True

    def _refresh_transition_node_order(self, adata, cluster_col):
        """Offer the nodes of `adata`'s `cluster_col`, in its saved state order."""
        from behav3d.analysis.behavior.state.utils import (
            _apply_state_order,
            _get_classification_state_order,
        )
        from behav3d.analysis.behavior.utils import _natural_sort_key
        if adata is None or cluster_col is None:
            self.transition_node_order.set_labels([])
            return
        labels = {str(label).strip() for label in adata.obs[cluster_col].dropna().unique()}
        self.transition_node_order.set_labels(_apply_state_order(
            sorted(labels, key=_natural_sort_key),
            _get_classification_state_order(adata, cluster_col),
        ))

    def _persist_report_settings(self, ct, *reports):
        params = getattr(self.metadata_loader, "behav3d_parameters", None)
        if not isinstance(params, dict) or not ct:
            return
        if getattr(self, "_collecting", None) is not None and not self._report_data_loaded():
            return  # the option lists are still empty: keep what was saved
        try:
            if not isinstance(params.get(self._REPORT_SECTION), dict):
                params[self._REPORT_SECTION] = {}
            section = params[self._REPORT_SECTION]
            if not isinstance(section.get(ct), dict):
                section[ct] = {}
            pending = getattr(self, "_pending_report_settings", None) or {}
            for report in reports:
                values = {}
                for key, target in self._REPORT_SETTINGS[report].items():
                    if isinstance(target, tuple):
                        values[key] = getattr(self, target[0])()
                    else:
                        values[key] = _report_widget_value(getattr(self, target))
                section[ct][report] = values
                pending.pop(report, None)
            _save_behav3d_params(self.metadata_loader, self._out_dir)
        except Exception:
            traceback.print_exc()

    def _queue_report_settings_restore(self, ct):
        params = getattr(self.metadata_loader, "behav3d_parameters", None) if self.metadata_loader else None
        section = params.get(self._REPORT_SECTION) if isinstance(params, dict) else None
        saved = section.get(ct) if ct and isinstance(section, dict) else None
        pending = {}
        for report, values in (saved or {}).items():
            spec = self._REPORT_SETTINGS.get(report)
            if spec and isinstance(values, dict):
                pending[report] = {k: v for k, v in values.items() if k in spec}
        self._pending_report_settings = pending

    def _apply_pending_report_settings(self):
        pending = getattr(self, "_pending_report_settings", None)
        if not pending or getattr(self, "_applying_report_settings", False):
            return
        # Applying a combo/checkbox fires its handlers, which may refresh again.
        self._applying_report_settings = True
        try:
            for report in list(pending):
                values = pending[report]
                for key, target in self._REPORT_SETTINGS[report].items():
                    if key not in values:
                        continue
                    try:
                        if isinstance(target, tuple):
                            done = getattr(self, target[1])(values[key])
                        else:
                            done = _apply_report_widget_value(getattr(self, target), values[key])
                    except Exception:
                        done = True  # a value the widget can't take is dropped, not retried
                    if done:
                        values.pop(key, None)
                if not values:
                    pending.pop(report, None)
        finally:
            self._applying_report_settings = False


# ═══════════════════════════════════════════════════════════════════════════
# State Classification sub-tab
# ═══════════════════════════════════════════════════════════════════════════

class StateClassificationSubTab(ReportJobMixin, _QueueAwareMixin, _ReportSettingsMixin, QWidget):
    """Steps 1-4 for HMM-based behavioral state classification + backprojection."""

    _REPORT_SECTION = "state_reports"
    _REPORT_SETTINGS = {
        "composition": {
            "group_x": "combo_composition_group_x",
            "group_x_grouped": "chk_composition_group_x_conditions",
            "group_x_levels": "group_selector_composition_x",
            "group_y": "combo_composition_group_y",
            "group_y_grouped": "chk_composition_group_y_conditions",
            "group_y_levels": "group_selector_composition_y",
            "group_cols": "list_composition_group_cols",
            "time_bin_size": "spin_state_composition_time_bin",
        },
        "transition": {
            "min_bout_length": "spin_state_transition_min_bout",
            "min_prob_percent": "spin_state_transition_min_prob",
            "emphasis_gamma": "spin_state_transition_gamma",
            "label_style": "combo_state_transition_label_style",
            "include_transition_matrix": "chk_state_transition_include_matrix",
            "include_circular_diagram": "chk_state_transition_include_circular",
            "include_self_transitions": "chk_state_transition_include_self",
            "auto_node_order": "chk_state_transition_auto_order",
            "node_order": ("_transition_node_order_items", "_restore_transition_node_order"),
            "include_per_cluster": "chk_state_transition_include_per_cluster",
            "include_pathway_trees": "chk_state_transition_include_pathways",
            "pathway_length": "spin_state_transition_pathway_length",
            "pathway_min_prob_percent": "spin_state_transition_pathway_min_prob",
            "include_ngram_rankings": "chk_state_transition_include_ngrams",
            "include_sankey_pairs": "chk_state_transition_include_sankey",
        },
        "feature_heatmap": {
            "state_col": "combo_state_heatmap_state_col",
            "weighting": "combo_state_heatmap_weighting",
            "scaling": "combo_state_heatmap_scaling",
            "features": ("_state_heatmap_picked_items", "_restore_state_heatmap_picked"),
        },
        "condition_comparison": {
            "condition_col": "combo_comparison_condition_col",
            "group_conditions": "chk_comparison_group_conditions",
            "condition_groups": "group_selector_comparison",
            "group_x": "combo_comparison_group_x",
            "group_x_grouped": "chk_comparison_group_x_conditions",
            "group_x_levels": "group_selector_comparison_x",
            "group_cols": "list_comparison_group_cols",
            "fold_change": "chk_comparison_fold_change",
        },
        "contact_type_comparison": {
            "state_col": "combo_state_contact_type_state_col",
            "contact_cols": "list_state_contact_type_compare_cols",
            "group_cols": "list_state_contact_group_cols",
            "fold_change": "chk_state_contact_type_fold_change",
        },
        "contact_shift": {
            "contact_col": "combo_state_shift_contact_col",
            "min_bout_length": "spin_state_shift_min_bout",
            "window_mode": "combo_state_shift_window_mode",
            "fixed_window_length": "spin_state_shift_window_length",
            "state_col": "combo_state_shift_state_col",
            "group_cols": "list_state_contact_group_cols",
        },
        "killing_by_state": {
            "state_col": "combo_state_killing_state_col",
            "group_cols": "list_state_killing_group_cols",
            "solo_only": "chk_state_killing_solo",
            "full_windows_only": "chk_state_killing_full_windows",
            "states": "list_state_killing_states",
            "override": "chk_state_killing_override",
            "window": "spin_state_killing_window",
            "threshold": "spin_state_killing_threshold",
        },
    }

    def __init__(self, viewer=None, metadata_loader=None, cell_type_getter=None,
                 parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self._get_cell_type = cell_type_getter
        self._model_adata = None
        # (path, mtime, size) of the file ``_model_adata`` was read from; lets
        # ``_reload`` keep the loaded copy while the file is unchanged.
        self._model_adata_key = None
        self._hmm_model = None
        self._hmm_model_cell_type = None
        self._bg = BackgroundOperation(self)
        self._preload_bg = BackgroundOperation(self, silent=True, notify=True)
        self._preload_loader = _LatestOnlyLoader(self._preload_bg)
        # Dedicated instance for the feature-column scan dispatched from
        # `_populate_dynamic_features` — kept separate from `_preload_bg`
        # (used for the h5ad preload later in `_reload()`) so the two don't
        # collide on `BackgroundOperation`'s one-job-at-a-time guard.
        self._colscan_bg = BackgroundOperation(self, silent=True, notify=True)
        # Killing by State: the Active Killing settings and state labels are read from
        # disk in the background (the per-timepoint tables can be large). Two loaders,
        # because a labels-only refresh must not cancel the settings read.
        self._killing_bg = BackgroundOperation(self, silent=True)
        self._killing_loader = _LatestOnlyLoader(self._killing_bg)
        self._killing_labels_bg = BackgroundOperation(self, silent=True)
        self._killing_labels_loader = _LatestOnlyLoader(self._killing_labels_bg)
        self._state_killing_loading = False
        self._last_features_key: tuple = ()
        # Current-timepoint-only state backprojection preview (see
        # `_refresh_state_bp_layer`): recomputed on every dims scrub instead
        # of writing a full per-sample zarr up front.
        self._state_bp_preview: Optional[dict] = None
        self._state_bp_dims_callback = None
        # "Find a Behavior" cache: the state adata/column loaded for the
        # currently-selected combo_state_color_by, and the last search's
        # results — avoids re-reading the h5ad on every search/visualize.
        self._bp_sequence_adata = None
        self._bp_sequence_state_col: Optional[str] = None
        self._bp_sequence_color_by: Optional[str] = None
        self._bp_sequence_results = None
        # Scrubbable state-history bar shown under the viewer while a single
        # track is visualized (see _on_visualize_matched_track); torn down
        # alongside the rest of the preview in _teardown_state_bp_preview.
        self._track_scrubber = None
        self._track_scrubber_dock = None
        # Populated by _populate_dynamic_features; reused by the log-scaling
        # "Preview feature distributions" histogram button.
        self._logscale_candidate_cols: list = []
        self._logscale_csv_path: Optional[Path] = None

        self._display_save_timer = QTimer(self)
        self._display_save_timer.setSingleShot(True)
        self._display_save_timer.setInterval(1000)
        self._display_save_timer.timeout.connect(self._persist_bp_viewer_display)

        # Queue buttons (wired by _widget.py)
        self.btn_queue_state_cluster = _make_queue_btn()

        self._init_ui()

    # ── UI ──────────────────────────────────────────────────────────────

    def _init_ui(self):
        from behav3d.napari._guided import make_back_header
        from behav3d.core.state_columns import (
            FULL_STATE_COL,
            INTRINSIC_STATE_COL,
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Pinned above the stack (outside any scroll area) so it stays visible
        # regardless of how far the plotting page's content scrolls. Only
        # shown while the plotting page (outer page 1) is active.
        self._plotting_header, self._pipeline_title = make_back_header(
            on_back=self._plotting_back, label="‹ Back"
        )
        self._plotting_header.hide()
        outer.addWidget(self._plotting_header)

        # Outer per-subtab stack: page 0 = clustering settings (Steps 1/2/4 +
        # the "Generate analysis and plots" trigger), page 1 = the fully
        # isolated plotting page, reached only via that trigger. Each page owns
        # its scroll area; the stack must not sit inside a shared one, since a
        # QStackedWidget sizes to its tallest page and would pad the short
        # plotting page with page 0's height (blank space, mid-page scroll).
        self._subtab_stack = QStackedWidget()
        outer.addWidget(self._subtab_stack, stretch=1)

        self._settings_scroll = QScrollArea()
        self._settings_scroll.setWidgetResizable(True)
        self._settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        settings_page = QWidget()
        lay = QVBoxLayout(settings_page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        self._settings_scroll.setWidget(settings_page)
        self._subtab_stack.addWidget(self._settings_scroll)  # outer page 0

        # ── Warning label (prerequisite check) ──────────────────────────
        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(
            "QLabel { background: #3d2200; color: #ffaa44; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; }"
        )
        self.warning_label.hide()
        lay.addWidget(self.warning_label)

        # ── Apply Existing Checkbox ──────────────────────────────────────
        self.chk_apply_existing = QCheckBox("Apply existing behavioral state classification")
        self.chk_apply_existing.setChecked(False)
        lay.addWidget(self.chk_apply_existing)

        # ── Group: Apply Existing ────────────────────────────────────────
        self.grp_apply = QGroupBox("Apply saved HMM artifact")
        apply_lay = QVBoxLayout(self.grp_apply)
        apply_lay.setSpacing(4)

        apply_lay.addWidget(_make_info_label("Load an existing HMM deployment artifact (.pkl) to apply "
                                  "the pre-trained classification to the full dataset."))

        self.le_hmm_artifact = QLineEdit()
        self.le_hmm_artifact.setPlaceholderText("Path to saved HMM deployment artifact .pkl")
        self.btn_browse_hmm = QPushButton("Browse…")
        apply_lay.addLayout(_make_browse_row(
            self.le_hmm_artifact, self.btn_browse_hmm,
            "HMM artifact path",
            "Path to the .pkl HMM deployment artifact generated by a previous "
            "run of State Classification."
        ))

        self.btn_apply_hmm = QPushButton("▶ Apply saved HMM artifact")
        _style_primary(self.btn_apply_hmm)
        self.btn_queue_apply_hmm = _make_queue_btn()
        apply_hmm_row = QHBoxLayout()
        apply_hmm_row.addWidget(self.btn_apply_hmm, stretch=1)
        apply_hmm_row.addWidget(self.btn_queue_apply_hmm)
        apply_lay.addLayout(apply_hmm_row)
        self.grp_apply.hide()
        lay.addWidget(self.grp_apply)

        # ── Group: Behavioral state clustering (config + rename) ─────────
        # A single highlighted collapsible section (not a plain QGroupBox) so
        # its title reads as an always-visible section header, with the whole
        # configuration + rename workflow collapsing together as one unit.
        self.grp_train = CollapsibleSection("Behavioral state clustering", expanded=True, highlight=True)
        train_lay = self.grp_train.contentLayout()
        train_lay.setSpacing(4)

        # Feature Selection
        # Split into two tabs so "Timepoint features" (the primary, usually
        # much longer, category-grouped set) is never hidden below the
        # fold behind the shorter "Window features" block -- both are
        # equally reachable via the tab bar instead of one continuous
        # scrolling column. Timepoint features is tab 0 (shown by default)
        # since it's the primary feature set most configuration goes into.
        feat_sel_sec = CollapsibleSection("Select features for HMM model fitting", expanded=True)
        self.feat_sel_tabs = QTabWidget()
        self.feat_sel_tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

        # ── Tab: Timepoint features ────────────────────────────────────
        timepoint_tab = QWidget()
        timepoint_tab_lay = QVBoxLayout(timepoint_tab)
        timepoint_tab_lay.setSpacing(2)
        timepoint_tab_lay.addWidget(_make_info_label(
            "Timepoint features are per-frame measurements read directly from the "
            "track-features table (e.g. speed, sphericity, elongation) — one value per "
            "timepoint. Select which ones the HMM should cluster on."
        ))
        self.timepoint_features_lay = QVBoxLayout()
        timepoint_tab_lay.addLayout(self.timepoint_features_lay)
        timepoint_tab_lay.addStretch(1)
        self.feat_sel_tabs.addTab(timepoint_tab, "Timepoint Features")

        # ── Tab: Window features ───────────────────────────────────────
        window_tab = QWidget()
        window_tab_lay = QVBoxLayout(window_tab)
        window_tab_lay.setSpacing(2)
        window_tab_lay.addWidget(_make_info_label(
            "Window features are short-term trajectory-shape descriptors (net displacement, "
            "straightness, mean-square displacement) computed on the fly over a rolling "
            "window of consecutive timepoints, then merged in alongside the timepoint "
            "features for clustering."
        ))
        win_feat_form = QFormLayout()
        self.spin_window_size = QSpinBox()
        self.spin_window_size.setRange(1, 500)
        self.spin_window_size.setValue(5)
        win_feat_form.addRow("Window size (timepoints):", make_help_row(
            self.spin_window_size, "Window size",
            "Number of timepoints used to compute movement features such as "
            "straightness and net displacement. The line below shows the same window "
            "in real time."
        ))
        self.lbl_window_size_time = _make_timepoint_time_label()
        win_feat_form.addRow("", self.lbl_window_size_time)
        self.spin_window_size.valueChanged.connect(self._update_timepoint_time_labels)
        window_tab_lay.addLayout(win_feat_form)

        self.chk_net_disp = QCheckBox("net_displacement")
        self.chk_straight = QCheckBox("straightness")
        self.chk_msd = QCheckBox("mean_square_displacement")
        window_tab_lay.addWidget(self.chk_net_disp)
        window_tab_lay.addWidget(self.chk_straight)
        window_tab_lay.addWidget(self.chk_msd)
        window_tab_lay.addStretch(1)
        self.feat_sel_tabs.addTab(window_tab, "Window Features")

        feat_sel_sec.addWidget(self.feat_sel_tabs)
        train_lay.addWidget(feat_sel_sec)

        # Feature Processing
        feat_proc_sec = CollapsibleSection("(Optional) Process features before HMM fitting", expanded=False)
        feat_proc_content = QWidget()
        self.feat_proc_lay = QVBoxLayout(feat_proc_content)

        # Log Scaling inside Feature Processing
        log_scale_sec = CollapsibleSection("Log scaling", expanded=False)
        # Distribution preview: sits just below the "Log scaling" header and
        # above the per-feature checkboxes, so the user can inspect which
        # features are skewed (and would benefit from log scaling) first.
        self.btn_preview_distributions = QPushButton("\U0001F4CA  Preview feature distributions")
        self.btn_preview_distributions.setToolTip(
            "Show histograms of the continuous features for the selected cell "
            "type, to judge which ones benefit from log scaling before applying it."
        )
        self.btn_preview_distributions.clicked.connect(self._on_preview_feature_distributions)
        log_scale_sec.addWidget(self.btn_preview_distributions)
        self.log_scale_lay = QVBoxLayout()
        log_scale_container = QWidget()
        log_scale_container.setLayout(self.log_scale_lay)
        log_scale_sec.addWidget(log_scale_container)
        self.feat_proc_lay.addWidget(log_scale_sec)

        proc_form = QFormLayout()
        self.spin_hmm_feature_smoothing_window = QSpinBox()
        self.spin_hmm_feature_smoothing_window.setRange(1, 100)
        self.spin_hmm_feature_smoothing_window.setValue(5)
        proc_form.addRow("Smooth window (timepoints):", make_help_row(
            self.spin_hmm_feature_smoothing_window, "Feature smoothing window",
            "Number of timepoints over which features are smoothed before finding "
            "states. 1 = no smoothing. The line below shows the same window in real "
            "time."
        ))
        self.lbl_hmm_smoothing_time = _make_timepoint_time_label()
        proc_form.addRow("", self.lbl_hmm_smoothing_time)
        self.spin_hmm_feature_smoothing_window.valueChanged.connect(self._update_timepoint_time_labels)

        self.spin_quant_lo = QDoubleSpinBox()
        self.spin_quant_lo.setRange(0.0, 0.5)
        self.spin_quant_lo.setSingleStep(0.01)
        self.spin_quant_lo.setValue(0.0)
        proc_form.addRow("Low percentile cap:", make_help_row(
            self.spin_quant_lo, "Low percentile cap",
            "Quantile at which to clip the lower end of feature values (0 = no clipping)."
        ))

        self.spin_quant_hi = QDoubleSpinBox()
        self.spin_quant_hi.setRange(0.5, 1.0)
        self.spin_quant_hi.setSingleStep(0.01)
        self.spin_quant_hi.setValue(1.0)
        proc_form.addRow("High percentile cap:", make_help_row(
            self.spin_quant_hi, "High percentile cap",
            "Quantile at which to clip the upper end of feature values (0.99 = clip top 1%)."
        ))
        self.feat_proc_lay.addLayout(proc_form)

        feat_proc_sec.addWidget(feat_proc_content)
        train_lay.addWidget(feat_proc_sec)

        # Binary Group Selection
        bin_grp_sec = CollapsibleSection(
            "Assign groups based on binary features (e.g. contact, death)", expanded=False
        )
        bin_grp_content = QWidget()
        self.bin_grp_lay = QVBoxLayout(bin_grp_content)
        bin_grp_sec.addWidget(bin_grp_content)
        train_lay.addWidget(bin_grp_sec)

        # Advanced Settings
        adv_sec = CollapsibleSection("(Optional) Advanced configuration", expanded=False)
        adv_form = QFormLayout()

        # Auto state selection (BIC) and sticky HMM are development features:
        # only shown when the GUI runs in dev mode (BEHAV3D_DEV_MODE=1, set by launch_napari.py).
        self._dev_mode = os.environ.get("BEHAV3D_DEV_MODE") == "1"

        self.combo_hmm_n_states_mode = QComboBox()
        self.combo_hmm_n_states_mode.addItems(["fixed", "auto"])
        self.row_n_states_mode = QLabel("State selection mode:")
        n_states_mode_row = make_help_row(
            self.combo_hmm_n_states_mode, "State selection mode",
            "'fixed': use the number of states you set.\n"
            "\n"
            "'auto': try every number between the minimum and maximum and keep the "
            "one that fits the data best."
        )
        self.help_n_states_mode = n_states_mode_row.itemAt(1).widget()
        adv_form.addRow(self.row_n_states_mode, n_states_mode_row)

        self.spin_hmm_k_min = QSpinBox()
        self.spin_hmm_k_min.setRange(2, 50)
        self.spin_hmm_k_min.setValue(2)
        self.row_k_min = QLabel("k_min (Auto mode):")
        k_min_row = make_help_row(
            self.spin_hmm_k_min, "k_min",
            "Minimum number of states to test in auto mode."
        )
        self.help_k_min = k_min_row.itemAt(1).widget()
        adv_form.addRow(self.row_k_min, k_min_row)

        self.spin_hmm_k_max = QSpinBox()
        self.spin_hmm_k_max.setRange(2, 50)
        self.spin_hmm_k_max.setValue(8)
        self.row_k_max = QLabel("k_max (Auto mode):")
        k_max_row = make_help_row(
            self.spin_hmm_k_max, "k_max",
            "Maximum number of states to test in auto mode."
        )
        self.help_k_max = k_max_row.itemAt(1).widget()
        adv_form.addRow(self.row_k_max, k_max_row)

        self.spin_hmm_start_offset = QSpinBox()
        self.spin_hmm_start_offset.setRange(0, 100000)
        self.spin_hmm_start_offset.setValue(1)
        adv_form.addRow("Start offset:", make_help_row(
            self.spin_hmm_start_offset, "Start offset",
            "Initial timepoints per track left out of the fit. The first frame's motion "
            "features (e.g. speed) are a fabricated 0, so keep at least 1. "
            "0 = use all timepoints."
        ))

        self.combo_hmm_start_offset_fill_mode = QComboBox()
        self.combo_hmm_start_offset_fill_mode.addItems(["backfill", "leave_unassigned"])
        adv_form.addRow("Skipped frames:", make_help_row(
            self.combo_hmm_start_offset_fill_mode, "Skipped frames fill mode",
            "'backfill' assigns the first predicted state to skipped frames. "
            "'leave_unassigned' leaves them as NaN."
        ))

        self.combo_hmm_covariance_type = QComboBox()
        self.combo_hmm_covariance_type.addItems(["full", "diag", "spherical", "tied"])
        adv_form.addRow("Covariance type:", make_help_row(
            self.combo_hmm_covariance_type, "Covariance type",
            "How flexibly each behavioural state is modelled. 'full' is the most "
            "flexible; 'diag' is faster and safer with little data."
        ))

        self.spin_hmm_n_iter = QSpinBox()
        self.spin_hmm_n_iter.setRange(10, 10000)
        self.spin_hmm_n_iter.setValue(200)
        adv_form.addRow("n_iter:", make_help_row(
            self.spin_hmm_n_iter, "Max EM iterations",
            "Maximum number of Expectation-Maximisation iterations for HMM fitting."
        ))

        self.spin_hmm_tol = QDoubleSpinBox()
        self.spin_hmm_tol.setRange(1e-6, 1.0)
        self.spin_hmm_tol.setSingleStep(1e-3)
        self.spin_hmm_tol.setDecimals(6)
        self.spin_hmm_tol.setValue(1e-3)
        adv_form.addRow("tol:", make_help_row(
            self.spin_hmm_tol, "Convergence tolerance",
            "Convergence threshold for the EM algorithm. Smaller = more precise but slower."
        ))

        self.spin_hmm_min_covar = QDoubleSpinBox()
        self.spin_hmm_min_covar.setRange(1e-6, 1.0)
        self.spin_hmm_min_covar.setSingleStep(1e-3)
        self.spin_hmm_min_covar.setDecimals(6)
        self.spin_hmm_min_covar.setValue(1e-3)
        adv_form.addRow("min_covar:", make_help_row(
            self.spin_hmm_min_covar, "Minimum covariance",
            "Floor added to covariance diagonal to prevent numerical instability."
        ))

        self.chk_hmm_sticky = QCheckBox("Sticky HMM")
        sticky_row = _make_chk_help_row(
            self.chk_hmm_sticky, "Sticky HMM",
            "Adds a self-transition bias (kappa) to make the model prefer staying "
            "in the same state, producing longer, more stable behavioral bouts."
        )
        self.help_sticky = sticky_row.itemAt(1).widget()
        adv_form.addRow("", sticky_row)

        self.spin_hmm_stickiness_kappa = QDoubleSpinBox()
        self.spin_hmm_stickiness_kappa.setRange(0.0, 100.0)
        self.spin_hmm_stickiness_kappa.setValue(8.0)
        self.row_kappa = QLabel("kappa (Sticky):")
        kappa_row = make_help_row(
            self.spin_hmm_stickiness_kappa, "Stickiness kappa",
            "Self-transition bias strength. Higher = longer bouts before switching states."
        )
        self.help_kappa = kappa_row.itemAt(1).widget()
        adv_form.addRow(self.row_kappa, kappa_row)

        self.spin_hmm_transmat_alpha = QDoubleSpinBox()
        self.spin_hmm_transmat_alpha.setRange(0.0, 100.0)
        self.spin_hmm_transmat_alpha.setValue(1.0)
        self.row_alpha = QLabel("alpha (Sticky):")
        alpha_row = make_help_row(
            self.spin_hmm_transmat_alpha, "Transition matrix alpha",
            "Dirichlet prior concentration for the transition matrix in sticky HMM mode."
        )
        self.help_alpha = alpha_row.itemAt(1).widget()
        adv_form.addRow(self.row_alpha, alpha_row)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 99999)
        self.spin_seed.setValue(123)
        self.spin_seed.setMaximumWidth(90)
        adv_form.addRow("Random seed:", make_help_row(
            self.spin_seed, "Random seed",
            "Seed for reproducibility of HMM initialisation."
        ))

        if not self._dev_mode:
            for w in (self.row_n_states_mode, self.combo_hmm_n_states_mode, self.help_n_states_mode,
                      self.chk_hmm_sticky, self.help_sticky):
                w.setVisible(False)

        adv_sec.addLayout(adv_form)
        train_lay.addWidget(adv_sec)

        # n_states
        nstates_form = QFormLayout()
        self.spin_hmm_n_states = QSpinBox()
        self.spin_hmm_n_states.setRange(2, 50)
        self.spin_hmm_n_states.setValue(4)
        nstates_form.addRow("n_states:", make_help_row(
            self.spin_hmm_n_states, "Number of states",
            "Number of HMM behavioral states. "
            + ("Ignored in 'auto' mode (use k_min/k_max). " if self._dev_mode else "")
            + "Typical values: 3–8."
        ))
        train_lay.addLayout(nstates_form)

        # Configuration summary
        self.config_summary_label = QLabel("")
        self.config_summary_label.setWordWrap(True)
        self.config_summary_label.setStyleSheet(
            "QLabel { background: #1a2e2e; color: #66ddcc; border-radius: 4px; "
            "padding: 8px 10px; font-size: 11px; font-family: monospace; }"
        )
        self.config_summary_label.hide()
        train_lay.addWidget(self.config_summary_label)

        # Run button
        row_run = QHBoxLayout()
        self.btn_run_state = QPushButton("▶ Run State Clustering")
        _style_primary(self.btn_run_state)
        row_run.addWidget(self.btn_run_state, stretch=1)
        row_run.addWidget(self.btn_queue_state_cluster)
        self.btn_view_state = _make_view_btn()
        row_run.addWidget(self.btn_view_state)
        train_lay.addLayout(row_run)

        # ── Rename clusters (same collapsible card as the config above) ───
        self.rename_status_lbl = QLabel("ℹ Run state clustering first to enable renaming.")
        self.rename_status_lbl.setStyleSheet("color: #999; font-size: 11px;")
        train_lay.addWidget(self.rename_status_lbl)

        self.btn_rename_intrinsic = QPushButton(
            "✏  Rename intrinsic HMM behavioral states (e.g. morphodynamic)"
        )
        _style_rename(self.btn_rename_intrinsic)
        self.btn_rename_intrinsic.setEnabled(False)
        train_lay.addWidget(self.btn_rename_intrinsic)

        self.btn_rename_full = QPushButton(
            "✏  Rename full behavioral states (with binary features)"
        )
        _style_rename(self.btn_rename_full)
        self.btn_rename_full.setEnabled(False)
        train_lay.addWidget(self.btn_rename_full)

        lay.addWidget(self.grp_train)

        # ── Step 3: Reports (built directly into per-pipeline group boxes) ──
        self.grp_state_diagnostics = QGroupBox("Diagnostic")
        g_state_diagnostics = QVBoxLayout(self.grp_state_diagnostics)
        g_state_diagnostics.setSpacing(4)
        g_state_diagnostics.addWidget(_make_info_label(
            "Runs quality-control diagnostics on the HMM state clustering "
            "(state means, transitions, feature distributions)."
        ))
        state_diag_row = QHBoxLayout()
        self.btn_state_diagnostics = QPushButton("▶ Create Diagnostics")
        _style_secondary(self.btn_state_diagnostics)
        state_diag_row.addWidget(self.btn_state_diagnostics, stretch=1)
        self.btn_view_state_diagnostics = _make_view_btn()
        state_diag_row.addWidget(self.btn_view_state_diagnostics)
        g_state_diagnostics.addLayout(state_diag_row)

        self.grp_state_composition = QGroupBox("State Composition Report")
        g_state_composition = QVBoxLayout(self.grp_state_composition)
        g_state_composition.setSpacing(4)
        self.combo_composition_group_x = QComboBox()
        self.combo_composition_group_x.setMinimumWidth(160)
        self.combo_composition_group_x.currentTextChanged.connect(
            self._on_composition_group_x_changed
        )
        self.chk_composition_group_x_conditions, self.group_selector_composition_x = _add_group_axis_row(
            g_state_composition, "Group in X:", self.combo_composition_group_x
        )
        self.chk_composition_group_x_conditions.toggled.connect(
            self._on_composition_group_x_conditions_toggled
        )
        self.combo_composition_group_y = QComboBox()
        self.combo_composition_group_y.setMinimumWidth(160)
        self.combo_composition_group_y.currentTextChanged.connect(
            self._on_composition_group_y_changed
        )
        self.chk_composition_group_y_conditions, self.group_selector_composition_y = _add_group_axis_row(
            g_state_composition, "Group in Y:", self.combo_composition_group_y
        )
        self.chk_composition_group_y_conditions.toggled.connect(
            self._on_composition_group_y_conditions_toggled
        )
        g_state_composition.addWidget(QLabel("Group per page (Ctrl/Cmd click for multiple):"))
        self.list_composition_group_cols = QListWidget()
        self.list_composition_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_state_composition.addWidget(self.list_composition_group_cols)
        comp_bin_form = QFormLayout()
        comp_bin_form.setSpacing(3)
        self.spin_state_composition_time_bin = QSpinBox()
        self.spin_state_composition_time_bin.setRange(1, 100000)
        self.spin_state_composition_time_bin.setValue(1)
        self.spin_state_composition_time_bin.setMaximumWidth(100)
        comp_bin_form.addRow("Time bin size:", make_help_row(
            self.spin_state_composition_time_bin, "Time bin size (timepoints)",
            "Groups timepoints into buckets of this size before computing composition, "
            "to reduce visual noise. 1 = no binning (raw per-frame resolution)."
        ))
        g_state_composition.addLayout(comp_bin_form)
        g_state_composition.addWidget(_make_info_label(
            "Plots the proportion of each behavioral state per sample. Tick \"Group conditions\" "
            "under Group in X/Y to pool that axis's levels into two custom groups."
        ))
        comp_row = QHBoxLayout()
        self.btn_state_composition = QPushButton("▶ State Composition Report")
        _style_secondary(self.btn_state_composition)
        comp_row.addWidget(self.btn_state_composition, stretch=1)
        self.btn_view_composition = _make_view_btn()
        comp_row.addWidget(self.btn_view_composition)
        g_state_composition.addLayout(comp_row)

        self.grp_state_transition = QGroupBox("State Transition Report")
        g_state_transition = QVBoxLayout(self.grp_state_transition)
        g_state_transition.setSpacing(4)
        g_state_transition.addWidget(_make_info_label(
            "Plots state-to-state transition probabilities."
        ))
        trans_row = QHBoxLayout()
        self.btn_state_transition = QPushButton("▶ State Transition Report")
        _style_secondary(self.btn_state_transition)
        trans_row.addWidget(self.btn_state_transition, stretch=1)
        self.btn_view_transition = _make_view_btn()
        trans_row.addWidget(self.btn_view_transition)
        g_state_transition.addLayout(trans_row)

        adv_state_transition = CollapsibleSection("⚙ Advanced Configuration", expanded=True)
        st_trans_form = QFormLayout()
        st_trans_form.setSpacing(3)
        self.spin_state_transition_min_bout = QSpinBox()
        self.spin_state_transition_min_bout.setRange(1, 1000)
        self.spin_state_transition_min_bout.setValue(1)
        self.spin_state_transition_min_bout.setSuffix(" timepoints")
        st_trans_form.addRow("Min bout length:", make_help_row(
            self.spin_state_transition_min_bout, "Min Bout Length",
            "Bouts shorter than this are merged into the neighbouring state before "
            "transitions, n-grams and Sankey paths are counted, so brief flickers between "
            "states don't count as transitions. 1 = keep every bout."
        ))
        self.spin_state_transition_min_prob = QDoubleSpinBox()
        self.spin_state_transition_min_prob.setRange(0.0, 100.0)
        self.spin_state_transition_min_prob.setDecimals(1)
        self.spin_state_transition_min_prob.setSingleStep(0.5)
        self.spin_state_transition_min_prob.setValue(0.0)
        self.spin_state_transition_min_prob.setSuffix(" %")
        st_trans_form.addRow("Min probability cutoff:", make_help_row(
            self.spin_state_transition_min_prob, "Min Probability Cutoff",
            "In the circular transition diagram, a transition below this probability is "
            "dropped entirely (not just faded) so rare, noisy transitions don't clutter "
            "the plot."
        ))
        self.spin_state_transition_gamma = QDoubleSpinBox()
        self.spin_state_transition_gamma.setRange(0.5, 5.0)
        self.spin_state_transition_gamma.setDecimals(1)
        self.spin_state_transition_gamma.setSingleStep(0.1)
        self.spin_state_transition_gamma.setValue(1.0)
        st_trans_form.addRow("Emphasis (gamma):", make_help_row(
            self.spin_state_transition_gamma, "Emphasis Gamma",
            "How hard the circular diagram's line width/opacity fall off for weaker "
            "transitions. 1.0 is linear; higher values (e.g. 2-3) make the strongest "
            "transitions stand out much more clearly against everything else."
        ))
        self.combo_state_transition_label_style = QComboBox()
        self.combo_state_transition_label_style.addItems(["On dots", "Side legend"])
        self.combo_state_transition_label_style.setCurrentIndex(1)
        st_trans_form.addRow("Node labels:", make_help_row(
            self.combo_state_transition_label_style, "Node Labels",
            "Where the circular diagram's cluster/state names are shown: written inside "
            "each dot ('On dots'), or moved to a numbered legend beside the plot ('Side "
            "legend') - useful when names are long or there are many clusters."
        ))
        adv_state_transition.addLayout(st_trans_form)

        self.chk_state_transition_include_matrix = QCheckBox("Transition matrix heatmap")
        self.chk_state_transition_include_matrix.setChecked(True)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_matrix, "Transition Matrix Heatmap",
            "Include the transition-probability/count heatmap page(s)."
        ))
        self.chk_state_transition_include_circular = QCheckBox("Circular transition diagram")
        self.chk_state_transition_include_circular.setChecked(True)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_circular, "Circular Transition Diagram",
            "Include the circular inter-cluster transition diagram pages: one page weighted by "
            "outgoing probability (P(next | current)), then one weighted by incoming probability "
            "(P(previous | current) - for each cluster, what share of its arrivals came from "
            "each source)."
        ))
        self.chk_state_transition_include_self = QCheckBox("Include self-transitions")
        self.chk_state_transition_include_self.setChecked(False)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_self, "Include Self-Transitions",
            "Picks which probabilities the circular diagram(s) use: off (default) renormalizes "
            "over inter-cluster switches only, so the arrows show how a cluster splits between "
            "the states it switches to. On uses each transition's share of all activity, "
            "including time spent not switching - drawn as a loop beside each node - which "
            "dilutes the arrows for clusters that mostly self-transition."
        ))
        self.chk_state_transition_auto_order = QCheckBox("Auto-arrange nodes (reduce overlap)")
        self.chk_state_transition_auto_order.setChecked(True)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_auto_order, "Auto-Arrange Nodes",
            "Places the circular diagram's nodes so that arrows cross and run on top of each other "
            "as little as possible at your probability cutoff, using the same arrangement on all "
            "circular pages. The arrangement "
            "can change when you change the cutoff. Turn off to set the order yourself in the "
            "node order list below."
        ))
        self.transition_node_order = NodeOrderList("states")
        adv_state_transition.addWidget(self.transition_node_order)
        self.chk_state_transition_auto_order.toggled.connect(self.transition_node_order.set_auto_arranging)
        self.transition_node_order.set_auto_arranging(self.chk_state_transition_auto_order.isChecked())
        self.chk_state_transition_include_per_cluster = QCheckBox("Show per-cluster breakdown grid")
        self.chk_state_transition_include_per_cluster.setChecked(True)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_per_cluster, "Per-Cluster Breakdown Grid",
            "Add two pages, each with one small panel per cluster: outgoing (that cluster's own "
            "transitions to others) and incoming (that cluster's arrivals, broken down by "
            "source), arrow weight scaled to that cluster's own transitions in each case - "
            "useful when the single overlaid diagrams get too busy to read."
        ))
        self.chk_state_transition_include_pathways = QCheckBox("Pathway trees")
        self.chk_state_transition_include_pathways.setChecked(True)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_pathways, "Pathway Trees",
            "Add one page per start state showing the full routes cells take from it, bout by "
            "bout, with the probability of each route. Unlike the circular diagram, routes that "
            "share a beginning stay apart: static > scanning > engager and static > scanning > "
            "static are separate branches."
        ))
        st_pathway_form = QFormLayout()
        st_pathway_form.setSpacing(3)
        self.spin_state_transition_pathway_length = QSpinBox()
        self.spin_state_transition_pathway_length.setRange(2, 6)
        self.spin_state_transition_pathway_length.setValue(3)
        self.spin_state_transition_pathway_length.setSuffix(" states")
        st_pathway_form.addRow("Pathway length:", make_help_row(
            self.spin_state_transition_pathway_length, "Pathway Length",
            "How many consecutive states each route follows, including the start state. Longer "
            "routes split the same bouts over more branches, so each branch rests on fewer bouts."
        ))
        self.spin_state_transition_pathway_min_prob = QDoubleSpinBox()
        self.spin_state_transition_pathway_min_prob.setRange(1.0, 50.0)
        self.spin_state_transition_pathway_min_prob.setDecimals(1)
        self.spin_state_transition_pathway_min_prob.setSingleStep(0.5)
        self.spin_state_transition_pathway_min_prob.setValue(5.0)
        self.spin_state_transition_pathway_min_prob.setSuffix(" %")
        st_pathway_form.addRow("Min path probability:", make_help_row(
            self.spin_state_transition_pathway_min_prob, "Min Path Probability",
            "In the pathway trees, branches holding less than this share of the bouts in the "
            "start state are merged into one grey 'other' branch. Every route is still saved "
            "in the pathways CSV."
        ))
        adv_state_transition.addLayout(st_pathway_form)
        for pathway_spin in (
            self.spin_state_transition_pathway_length,
            self.spin_state_transition_pathway_min_prob,
        ):
            self.chk_state_transition_include_pathways.toggled.connect(pathway_spin.setEnabled)
        self.chk_state_transition_include_ngrams = QCheckBox("N-gram rankings")
        self.chk_state_transition_include_ngrams.setChecked(True)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_ngrams, "N-gram Rankings",
            "Include the top state-sequence n-gram ranking pages."
        ))
        self.chk_state_transition_include_sankey = QCheckBox("Sankey diagrams (all state pairs)")
        self.chk_state_transition_include_sankey.setChecked(False)
        adv_state_transition.addLayout(_make_chk_help_row(
            self.chk_state_transition_include_sankey, "Sankey Diagrams",
            "Include the Sankey diagrams for every pair of states - the heaviest part of "
            "this report to compute; uncheck to skip it entirely and speed up regeneration."
        ))
        g_state_transition.addWidget(adv_state_transition)

        self.grp_state_feature_heatmap = QGroupBox("State Feature Heatmap")
        g_sfheat = QVBoxLayout(self.grp_state_feature_heatmap)
        g_sfheat.setSpacing(4)
        g_sfheat.addWidget(_make_info_label(
            "Heatmap of behavioral states x features: the mean of each selected "
            "per-timepoint feature per state. The features the states were built on are "
            "preselected below; move others across from Available, then drag rows in "
            "Selected to set the order they appear in the plot. Cell labels show the "
            "unscaled state mean."
        ))
        sfheat_form = QFormLayout()
        sfheat_form.setSpacing(3)
        self.combo_state_heatmap_state_col = QComboBox()
        self.combo_state_heatmap_state_col.addItem(FULL_STATE_COL, FULL_STATE_COL)
        self.combo_state_heatmap_state_col.addItem(INTRINSIC_STATE_COL, INTRINSIC_STATE_COL)
        self.combo_state_heatmap_state_col.setMinimumWidth(200)
        sfheat_form.addRow("States:", make_help_row(
            self.combo_state_heatmap_state_col, "States",
            f"'{FULL_STATE_COL}': the final states, including the binary groups (e.g. "
            f"contact). '{INTRINSIC_STATE_COL}': the HMM states before binary groups are merged in."
        ))
        self.combo_state_heatmap_weighting = QComboBox()
        self.combo_state_heatmap_weighting.addItem("Every timepoint counts", "timepoints")
        self.combo_state_heatmap_weighting.addItem("Each track counts once", "tracks")
        self.combo_state_heatmap_weighting.setMinimumWidth(200)
        sfheat_form.addRow("Average:", make_help_row(
            self.combo_state_heatmap_weighting, "Average",
            "'Every timepoint counts': mean over all timepoints in each state. 'Each track "
            "counts once': each track is first averaged over its own timepoints in a state, "
            "then tracks are averaged, so long tracks don't dominate."
        ))
        self.combo_state_heatmap_scaling = QComboBox()
        self.combo_state_heatmap_scaling.addItems(["z-score", "min-max"])
        self.combo_state_heatmap_scaling.setMaximumWidth(130)
        sfheat_form.addRow("Colour scaling:", make_help_row(
            self.combo_state_heatmap_scaling, "Colour scaling",
            "'z-score': each feature is standardized, then averaged per state; 0 = average, "
            "red = higher, blue = lower. 'min-max': state means rescaled 0-1 per feature."
        ))
        g_sfheat.addLayout(sfheat_form)
        g_sfheat.addWidget(QLabel("Available features (click to select, then Add):"))
        self.list_state_heatmap_available = QListWidget()
        self.list_state_heatmap_available.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_sfheat.addWidget(self.list_state_heatmap_available)
        self.btn_state_heatmap_add = QPushButton("Add ▼")
        g_sfheat.addWidget(self.btn_state_heatmap_add)
        g_sfheat.addWidget(QLabel("Selected features - drag to set the plot order:"))
        self.list_state_heatmap_picked = QListWidget()
        self.list_state_heatmap_picked.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_state_heatmap_picked.setDragDropMode(QAbstractItemView.InternalMove)
        self.list_state_heatmap_picked.setDefaultDropAction(Qt.MoveAction)
        g_sfheat.addWidget(self.list_state_heatmap_picked)
        self.btn_state_heatmap_remove = QPushButton("▲ Remove")
        g_sfheat.addWidget(self.btn_state_heatmap_remove)
        sfheat_sel_row = QHBoxLayout()
        self.btn_state_heatmap_defaults = QPushButton("Select used features")
        self.btn_state_heatmap_all = QPushButton("Select all")
        self.btn_state_heatmap_clear = QPushButton("Clear")
        for _b in (self.btn_state_heatmap_defaults, self.btn_state_heatmap_all, self.btn_state_heatmap_clear):
            sfheat_sel_row.addWidget(_b)
        g_sfheat.addLayout(sfheat_sel_row)
        sfheat_row = QHBoxLayout()
        self.btn_state_feature_heatmap = QPushButton("▶ Create State Feature Heatmap")
        _style_secondary(self.btn_state_feature_heatmap)
        sfheat_row.addWidget(self.btn_state_feature_heatmap, stretch=1)
        self.btn_view_state_feature_heatmap = _make_view_btn()
        sfheat_row.addWidget(self.btn_view_state_feature_heatmap)
        g_sfheat.addLayout(sfheat_row)
        self._state_heatmap_candidates = []
        self._state_heatmap_defaults = []
        self._state_heatmap_cache_key = None

        self.grp_state_comparison = QGroupBox("Condition Comparison Report")
        g_state_comparison = QVBoxLayout(self.grp_state_comparison)
        g_state_comparison.setSpacing(4)
        g_state_comparison.addWidget(_make_info_label(
            "Condition comparison (overall proportions): each row is one pairwise "
            "comparison of \"Compare condition\"'s levels; \"Group in X\" splits it into side-by-side "
            "columns from another condition. Tick \"Group conditions\" to instead pool levels into "
            "two custom groups and compare just those."
        ))
        comparison_form = QFormLayout()
        comparison_form.setSpacing(3)
        self.combo_comparison_condition_col = QComboBox()
        self.combo_comparison_condition_col.setMinimumWidth(200)
        self.combo_comparison_condition_col.currentTextChanged.connect(
            self._on_comparison_condition_col_changed
        )
        comparison_form.addRow("Compare condition:", self.combo_comparison_condition_col)
        g_state_comparison.addLayout(comparison_form)

        self.combo_comparison_group_x = QComboBox()
        self.combo_comparison_group_x.setMinimumWidth(160)
        self.combo_comparison_group_x.currentTextChanged.connect(
            self._on_comparison_group_x_changed
        )
        self.chk_comparison_group_x_conditions, self.group_selector_comparison_x = _add_group_axis_row(
            g_state_comparison, "Group in X:", self.combo_comparison_group_x
        )
        self.chk_comparison_group_x_conditions.toggled.connect(
            self._on_comparison_group_x_conditions_toggled
        )

        self.line_comparison_group_y = QLineEdit()
        self.line_comparison_group_y.setMinimumWidth(160)
        self.line_comparison_group_y.setReadOnly(True)
        y_row = QHBoxLayout()
        y_row.addWidget(QLabel("Group in Y:"))
        y_row.addWidget(self.line_comparison_group_y, stretch=1)
        g_state_comparison.addLayout(y_row)
        self.chk_comparison_group_conditions = QCheckBox("Group conditions")
        self.chk_comparison_group_conditions.setToolTip(
            "Pool the compared column's levels into two custom groups (left/right) and run a "
            "single comparison between them, instead of every pairwise level combination."
        )
        self.chk_comparison_group_conditions.toggled.connect(
            self._on_comparison_group_conditions_toggled
        )
        g_state_comparison.addWidget(self.chk_comparison_group_conditions)
        self.group_selector_comparison = DualListGroupSelector()
        self.group_selector_comparison.setVisible(False)
        g_state_comparison.addWidget(self.group_selector_comparison)

        g_state_comparison.addWidget(QLabel("Group per page (Ctrl/Cmd click for multiple):"))
        self.list_comparison_group_cols = QListWidget()
        self.list_comparison_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_state_comparison.addWidget(self.list_comparison_group_cols)
        self.chk_comparison_fold_change = _make_fold_change_checkbox()
        g_state_comparison.addWidget(self.chk_comparison_fold_change)
        comparison_row = QHBoxLayout()
        self.btn_condition_comparison = QPushButton("▶ Condition Comparison Report")
        _style_secondary(self.btn_condition_comparison)
        comparison_row.addWidget(self.btn_condition_comparison, stretch=1)
        self.btn_view_condition_comparison = _make_view_btn()
        comparison_row.addWidget(self.btn_view_condition_comparison)
        g_state_comparison.addLayout(comparison_row)

        self.grp_state_killing = QGroupBox("Killing by State")
        g_state_killing = QVBoxLayout(self.grp_state_killing)
        g_state_killing.setSpacing(4)
        g_state_killing.addWidget(_make_info_label(
            "Killing efficiency per behavioral state, from Active Killing's per-timepoint values. "
            "Descriptive only: writes the CSVs for your own statistics, plus a PDF plot. No tests are run."
        ))
        state_killing_form = QFormLayout()
        state_killing_form.setSpacing(3)
        self.combo_state_killing_state_col = QComboBox()
        self.combo_state_killing_state_col.addItems(
            [FULL_STATE_COL, INTRINSIC_STATE_COL, "raw_hmm_state"]
        )
        state_killing_form.addRow("State column:", self.combo_state_killing_state_col)
        g_state_killing.addLayout(state_killing_form)
        g_state_killing.addWidget(_make_info_label("Group per page (Ctrl/Cmd click for multiple):"))
        self.list_state_killing_group_cols = QListWidget()
        self.list_state_killing_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_state_killing.addWidget(self.list_state_killing_group_cols)

        adv_state_killing = CollapsibleSection("⚙ Advanced Configuration", expanded=False)
        self.chk_state_killing_solo = QCheckBox("Solo contacts only")
        self.chk_state_killing_solo.setChecked(True)
        adv_state_killing.addLayout(_make_chk_help_row(
            self.chk_state_killing_solo, "Solo contacts only",
            "Leaves out timepoints where another cell touches any of this cell's targets during "
            "the observation window, so the death signal can't come from that other cell. "
            "Timepoints without a recorded target are left out too. Cells removed by Filtering "
            "are not counted as other cells."
        ))
        self.chk_state_killing_full_windows = QCheckBox("Only full windows")
        self.chk_state_killing_full_windows.setChecked(True)
        adv_state_killing.addLayout(_make_chk_help_row(
            self.chk_state_killing_full_windows, "Only full windows",
            "Leaves out timepoints closer to the end of the video than the observation window. "
            "Their window is cut short, so they had less time to show an increase in death signal."
        ))
        adv_state_killing.addWidget(_make_info_label(
            "States to include (Ctrl/Cmd click for multiple). None selected: every state with at "
            "least one timepoint in contact with a target."
        ))
        self.list_state_killing_states = QListWidget()
        self.list_state_killing_states.setSelectionMode(QAbstractItemView.ExtendedSelection)
        adv_state_killing.addWidget(self.list_state_killing_states)
        self.chk_state_killing_override = QCheckBox("Override Active Killing window and threshold")
        adv_state_killing.addLayout(_make_chk_help_row(
            self.chk_state_killing_override, "Override window and threshold",
            "Off: uses the window and threshold set on the Active Killing tab. On: killing "
            "efficiency is recomputed with your values for this report only, using Active "
            "Killing's calculation. The features table is not changed."
        ))
        state_killing_override_form = QFormLayout()
        state_killing_override_form.setSpacing(3)
        self.spin_state_killing_window = QSpinBox()
        self.spin_state_killing_window.setRange(1, 100000)
        self.spin_state_killing_window.setSuffix(" timepoints")
        self.spin_state_killing_window.setMaximumWidth(140)
        state_killing_override_form.addRow("Window:", self.spin_state_killing_window)
        self.label_state_killing_threshold = QLabel("Threshold:")
        self.spin_state_killing_threshold = QDoubleSpinBox()
        self.spin_state_killing_threshold.setRange(0.0, 1e9)
        self.spin_state_killing_threshold.setMaximumWidth(140)
        state_killing_override_form.addRow(
            self.label_state_killing_threshold, self.spin_state_killing_threshold
        )
        adv_state_killing.addLayout(state_killing_override_form)
        g_state_killing.addWidget(adv_state_killing)

        self.label_state_killing_warning = QLabel("")
        self.label_state_killing_warning.setWordWrap(True)
        self.label_state_killing_warning.setStyleSheet(
            "QLabel { background: #3d1010; color: #ff8a80; border: 1px solid #d9534f; "
            "border-radius: 4px; padding: 6px 8px; font-size: 11px; }"
        )
        self.label_state_killing_warning.hide()
        g_state_killing.addWidget(self.label_state_killing_warning)
        state_killing_row = QHBoxLayout()
        self.btn_state_killing_report = QPushButton("▶ Create Killing by State Report")
        _style_secondary(self.btn_state_killing_report)
        self.btn_state_killing_report.setEnabled(False)
        state_killing_row.addWidget(self.btn_state_killing_report, stretch=1)
        self.btn_view_state_killing_report = _make_view_btn()
        state_killing_row.addWidget(self.btn_view_state_killing_report)
        g_state_killing.addLayout(state_killing_row)
        self._state_killing_baseline = None
        self._state_killing_error = None

        self.grp_state_contact = QGroupBox("Contact Analysis")
        g_state_contact = QVBoxLayout(self.grp_state_contact)
        g_state_contact.setSpacing(4)
        g_state_contact.addWidget(_make_info_label(
            "Per-timepoint contact analysis — no track-DTW classification needed, only "
            "behavioral-state classification plus the per-timepoint tracks CSV."
        ))

        g_state_contact.addWidget(_make_info_label(
            "Group per page (Ctrl/Cmd click for multiple) — splits the reports below into "
            "one page set per group:"
        ))
        self.list_state_contact_group_cols = QListWidget()
        self.list_state_contact_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_state_contact.addWidget(self.list_state_contact_group_cols)

        g_state_contact.addWidget(_make_info_label(
            "Contact type comparison — compares contacting-state proportions between "
            "selected contact columns (e.g. healthy vs. tumor organoid contact): "
            "cluster-size difference plus stacked composition."
        ))
        state_contact_type_form = QFormLayout()
        state_contact_type_form.setSpacing(3)
        self.combo_state_contact_type_state_col = QComboBox()
        self.combo_state_contact_type_state_col.addItems(
            [FULL_STATE_COL, INTRINSIC_STATE_COL, "raw_hmm_state"]
        )
        state_contact_type_form.addRow("State column:", self.combo_state_contact_type_state_col)
        g_state_contact.addLayout(state_contact_type_form)
        g_state_contact.addWidget(_make_info_label("Contact columns to compare (Ctrl/Cmd click for 2+):"))
        self.list_state_contact_type_compare_cols = QListWidget()
        self.list_state_contact_type_compare_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_state_contact.addWidget(self.list_state_contact_type_compare_cols)
        self.chk_state_contact_type_fold_change = _make_fold_change_checkbox()
        g_state_contact.addWidget(self.chk_state_contact_type_fold_change)
        state_contact_type_row = QHBoxLayout()
        self.btn_state_contact_type_comparison = QPushButton("▶ Create Contact Type Comparison")
        _style_secondary(self.btn_state_contact_type_comparison)
        state_contact_type_row.addWidget(self.btn_state_contact_type_comparison, stretch=1)
        self.btn_view_state_contact_type_comparison = _make_view_btn()
        state_contact_type_row.addWidget(self.btn_view_state_contact_type_comparison)
        g_state_contact.addLayout(state_contact_type_row)

        # State-shift analysis is a development feature: only shown when the
        # GUI runs in dev mode (BEHAV3D_DEV_MODE=1, set by launch_napari.py).
        self.state_shift_container = QWidget()
        g_state_shift = QVBoxLayout(self.state_shift_container)
        g_state_shift.setContentsMargins(0, 0, 0, 0)
        g_state_shift.setSpacing(4)
        g_state_contact.addWidget(self.state_shift_container)
        self.state_shift_container.setVisible(os.environ.get("BEHAV3D_DEV_MODE") == "1")

        state_contact_sep = QFrame()
        state_contact_sep.setFrameShape(QFrame.HLine)
        g_state_shift.addWidget(state_contact_sep)

        g_state_shift.addWidget(QLabel("State-shift analysis (behavioral state before → after contact):"))
        state_shift_form = QFormLayout()
        state_shift_form.setSpacing(3)
        self.combo_state_shift_contact_col = QComboBox()
        self.combo_state_shift_contact_col.setMinimumWidth(200)
        state_shift_form.addRow("Contact column:", self.combo_state_shift_contact_col)
        self.spin_state_shift_min_bout = QSpinBox()
        self.spin_state_shift_min_bout.setRange(1, 100000)
        self.spin_state_shift_min_bout.setValue(5)
        self.spin_state_shift_min_bout.setMaximumWidth(100)
        state_shift_form.addRow("Min. contiguous bout:", make_help_row(
            self.spin_state_shift_min_bout, "Min. contiguous contact bout (timepoints)",
            "A track counts as 'contact' if it has at least one unbroken run of this many "
            "consecutive contact timepoints; otherwise it is 'no_contact'."
        ))
        self.combo_state_shift_window_mode = QComboBox()
        self.combo_state_shift_window_mode.addItems(["Fixed", "Full"])
        state_shift_form.addRow("Window mode:", make_help_row(
            self.combo_state_shift_window_mode, "Before/after window mode",
            "'Fixed': compare a fixed number of timepoints immediately before the contact bout "
            "starts vs. immediately after it ends. 'Full': compare everything before the bout to "
            "everything after it, within the track's full timepoint span."
        ))
        self.spin_state_shift_window_length = QSpinBox()
        self.spin_state_shift_window_length.setRange(1, 100000)
        self.spin_state_shift_window_length.setValue(10)
        self.spin_state_shift_window_length.setMaximumWidth(100)
        state_shift_form.addRow("Fixed window length:", make_help_row(
            self.spin_state_shift_window_length, "Fixed window length (timepoints)",
            "Only used in 'Fixed' window mode: number of timepoints immediately before the bout "
            "start / after the bout end to compare."
        ))
        self.combo_state_shift_state_col = QComboBox()
        self.combo_state_shift_state_col.addItems(
            [FULL_STATE_COL, INTRINSIC_STATE_COL, "raw_hmm_state"]
        )
        state_shift_form.addRow("State column:", self.combo_state_shift_state_col)
        g_state_shift.addLayout(state_shift_form)
        state_shift_row = QHBoxLayout()
        self.btn_state_contact_shift = QPushButton("▶ Run State-Shift Analysis")
        _style_secondary(self.btn_state_contact_shift)
        state_shift_row.addWidget(self.btn_state_contact_shift, stretch=1)
        self.btn_view_state_contact_shift = _make_view_btn()
        state_shift_row.addWidget(self.btn_view_state_contact_shift)
        g_state_shift.addLayout(state_shift_row)

        from behav3d.napari._guided import GuidedPanel
        from behav3d.napari.analysis_guided_copy import (
            STATE_REPORTS_ENTRY, STATE_REPORT_PIPELINES,
        )

        # Entry trigger stays inline on the clustering-settings page; Start
        # navigates to the fully isolated plotting page (outer page 1) below.
        plots_entry = GuidedPanel([STATE_REPORTS_ENTRY],
                                  start_cb=lambda _id: self._open_plotting_page())
        # Greyed out by _refresh_buttons until a behavioral clustering exists.
        self._plots_entry_btn = plots_entry.explainers[STATE_REPORTS_ENTRY["id"]].start_button
        lay.addWidget(plots_entry)

        plotting_page = QWidget()
        plotting_lay = QVBoxLayout(plotting_page)
        plotting_lay.setContentsMargins(0, 0, 0, 0)
        plotting_lay.setSpacing(0)

        # Inner stack: page 0 = report list, page 1 = a report's settings.
        self._plots_stack = QStackedWidget()

        pipeline_page = QWidget()
        pipeline_lay = QVBoxLayout(pipeline_page)
        pipeline_lay.setContentsMargins(0, 0, 0, 0)
        pipeline_lay.setSpacing(0)
        pipeline_lay.addWidget(
            GuidedPanel(STATE_REPORT_PIPELINES, start_cb=self._on_pipeline_start)
        )
        self._plots_stack.addWidget(pipeline_page)  # inner page 0

        report_settings_page = QWidget()
        report_settings_lay = QVBoxLayout(report_settings_page)
        report_settings_lay.setContentsMargins(0, 0, 0, 0)
        report_settings_lay.setSpacing(0)
        self._pipeline_scroll = QScrollArea()
        self._pipeline_scroll.setWidgetResizable(True)
        self._pipeline_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        report_settings_lay.addWidget(self._pipeline_scroll)
        self._plots_stack.addWidget(report_settings_page)  # inner page 1

        pipeline_content = QWidget()
        pipeline_content_lay = QVBoxLayout(pipeline_content)
        pipeline_content_lay.setContentsMargins(6, 6, 6, 6)
        pipeline_content_lay.setSpacing(6)
        pipeline_content_lay.addWidget(self.grp_state_diagnostics)
        pipeline_content_lay.addWidget(self.grp_state_composition)
        pipeline_content_lay.addWidget(self.grp_state_transition)
        pipeline_content_lay.addWidget(self.grp_state_feature_heatmap)
        pipeline_content_lay.addWidget(self.grp_state_comparison)
        pipeline_content_lay.addWidget(self.grp_state_contact)
        pipeline_content_lay.addWidget(self.grp_state_killing)
        pipeline_content_lay.addStretch()
        self._pipeline_scroll.setWidget(pipeline_content)
        reset_scroll_on_page_change(self._plots_stack)

        self._plots_stack.setCurrentIndex(0)
        plotting_lay.addWidget(self._plots_stack)
        # No reset_scroll_on_page_change on _subtab_stack: Back must return
        # page 0 to where the user left it; _open_plotting_page resets page 1.
        self._subtab_stack.addWidget(plotting_page)  # outer page 1

        self._subtab_stack.setCurrentIndex(0)

        # ── Step 4: Backprojection ───────────────────────────────────────
        self.grp_bp = QGroupBox("Backprojection")
        _style_backprojection_box(self.grp_bp)
        g_bp = QVBoxLayout(self.grp_bp)
        g_bp.setSpacing(6)

        # Live napari view
        grp_view = QGroupBox("Live Napari Layer Backprojection")
        g_view = QVBoxLayout(grp_view)
        g_view.setSpacing(4)

        info_bp = QLabel(
            "Loads the state adata and overlays colored state labels onto "
            "the selected sample image in napari."
        )
        info_bp.setStyleSheet("color: #999; font-size: 10px;")
        info_bp.setWordWrap(True)
        g_view.addWidget(info_bp)

        bp_form = QFormLayout()
        bp_form.setSpacing(3)

        self.sample_combo = QComboBox()
        self.sample_combo.addItem("— All samples —")
        self.sample_combo.setMinimumWidth(120)
        self.sample_combo.setToolTip(
            "Sample for backprojection. '— All samples —': Show loads "
            "the first sample; Export writes every sample."
        )
        bp_form.addRow("Sample:", self.sample_combo)

        self.combo_state_color_by = QComboBox()
        self.combo_state_color_by.addItems(
            [FULL_STATE_COL, INTRINSIC_STATE_COL, "raw_hmm_state"]
        )
        self.combo_state_color_by.setMinimumWidth(220)
        bp_form.addRow("Color by:", make_help_row(
            self.combo_state_color_by, "Color by",
            "Which clustering label to use for coloring the backprojection overlay. "
            f"'{FULL_STATE_COL}' includes binary grouping; "
            f"'{INTRINSIC_STATE_COL}' shows only the HMM states; "
            "'raw_hmm_state' shows the HMM output before any renaming."
        ))

        self.spin_state_opacity = QSpinBox()
        self.spin_state_opacity.setRange(10, 100)
        self.spin_state_opacity.setValue(80)
        self.spin_state_opacity.setSuffix(" %")
        self.spin_state_opacity.setMaximumWidth(90)
        bp_form.addRow("Opacity:", make_help_row(
            self.spin_state_opacity, "Opacity",
            "Opacity of the colored state overlay layer in napari (10–100%)."
        ))

        self.chk_show_state_trajectories = QCheckBox("Show trajectories")
        self.chk_show_state_trajectories.setChecked(True)
        bp_form.addRow("Trajectories:", _make_chk_help_row(
            self.chk_show_state_trajectories, "Show trajectories",
            "Overlay each track's full path as a line whose color changes over "
            "time to match its state at each timepoint. On by default — adds "
            "a single napari Tracks layer (all states combined)."
        ))
        g_view.addLayout(bp_form)

        view_row = QHBoxLayout()
        self.btn_show_state_bp = QPushButton("▶ Show State Backprojection in Napari")
        _style_primary(self.btn_show_state_bp)
        view_row.addWidget(self.btn_show_state_bp, stretch=1)
        g_view.addLayout(view_row)

        export_run_row = QHBoxLayout()
        self.btn_export_state_bp = QPushButton("▶ Export State Backprojection")
        _style_secondary(self.btn_export_state_bp)
        export_run_row.addWidget(self.btn_export_state_bp, stretch=1)
        g_view.addLayout(export_run_row)
        g_bp.addWidget(grp_view)

        # Find a Behavior: search tracks for a user-ordered state sequence,
        # then visualize a single matched track in isolation.
        grp_find_behavior = QGroupBox("🔎 Find a Behavior")
        g_find = QVBoxLayout(grp_find_behavior)
        g_find.setSpacing(4)

        info_find = QLabel(
            "Build an ordered sequence of states, search the whole dataset "
            "for tracks whose state history matches it, then visualize one "
            "matched track in isolation (segmentation, state mask, and a "
            "trajectory colored per timepoint by state)."
        )
        info_find.setStyleSheet("color: #999; font-size: 10px;")
        info_find.setWordWrap(True)
        g_find.addWidget(info_find)

        seq_build_row = QHBoxLayout()
        self.combo_bp_sequence_state = QComboBox()
        self.combo_bp_sequence_state.setMinimumWidth(140)
        self.combo_bp_sequence_state.setEnabled(False)
        self.btn_bp_sequence_load_states = QPushButton("🔄 Load States")
        _style_secondary(self.btn_bp_sequence_load_states)
        self.btn_bp_sequence_add = QPushButton("➕ Add")
        seq_build_row.addWidget(self.combo_bp_sequence_state, stretch=1)
        seq_build_row.addWidget(self.btn_bp_sequence_load_states)
        seq_build_row.addWidget(self.btn_bp_sequence_add)
        g_find.addLayout(seq_build_row)

        self.list_bp_sequence = QListWidget()
        self.list_bp_sequence.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_bp_sequence.setMaximumHeight(90)
        g_find.addWidget(self.list_bp_sequence)

        seq_reorder_row = QHBoxLayout()
        self.btn_bp_sequence_up = QPushButton("⬆")
        self.btn_bp_sequence_down = QPushButton("⬇")
        self.btn_bp_sequence_remove = QPushButton("✕ Remove")
        self.btn_bp_sequence_clear = QPushButton("🗑 Clear")
        for b in (
            self.btn_bp_sequence_up,
            self.btn_bp_sequence_down,
            self.btn_bp_sequence_remove,
            self.btn_bp_sequence_clear,
        ):
            seq_reorder_row.addWidget(b)
        g_find.addLayout(seq_reorder_row)

        self.chk_bp_sequence_strict = QCheckBox("Require no other state in between (strict)")
        g_find.addLayout(_make_chk_help_row(
            self.chk_bp_sequence_strict, "Strict match",
            "Unchecked (default): other states may occur between sequence "
            "steps, as long as the order holds (subsequence match). Checked: "
            "sequence steps must be immediately adjacent bouts with nothing "
            "else in between (contiguous match)."
        ))

        self.chk_bp_sequence_start = QCheckBox("Sequence must start the track")
        self.chk_bp_sequence_end = QCheckBox("Sequence must end the track")
        g_find.addWidget(self.chk_bp_sequence_start)
        g_find.addWidget(self.chk_bp_sequence_end)

        seq_bout_form = QFormLayout()
        seq_bout_form.setSpacing(3)
        self.spin_bp_sequence_min_bout = QSpinBox()
        self.spin_bp_sequence_min_bout.setRange(1, 1000)
        self.spin_bp_sequence_min_bout.setValue(1)
        self.spin_bp_sequence_min_bout.setSuffix(" timepoints")
        seq_bout_form.addRow("Min bout length:", make_help_row(
            self.spin_bp_sequence_min_bout, "Min Bout Length",
            "Bouts shorter than this are merged into the neighbouring state before searching, "
            "as in the State Transitions report, so brief flickers between states don't break "
            "or create a match. The results list and the visualized track still show the "
            "original states. 1 = keep every bout."
        ))
        g_find.addLayout(seq_bout_form)

        find_row = QHBoxLayout()
        self.btn_bp_sequence_find = QPushButton("🔎 Find Matching Tracks")
        _style_primary(self.btn_bp_sequence_find)
        find_row.addWidget(self.btn_bp_sequence_find, stretch=1)
        g_find.addLayout(find_row)

        self.lbl_bp_sequence_summary = QLabel()
        self.lbl_bp_sequence_summary.setWordWrap(True)
        self.lbl_bp_sequence_summary.setVisible(False)
        g_find.addWidget(self.lbl_bp_sequence_summary)

        # Single spanning column: each row's cell holds a _BehaviorMatchRowWidget
        # (details line + colored state bar underneath), not plain text items.
        self.tbl_bp_sequence_matches = QTableWidget(0, 1)
        self.tbl_bp_sequence_matches.horizontalHeader().setVisible(False)
        self.tbl_bp_sequence_matches.verticalHeader().setVisible(False)
        self.tbl_bp_sequence_matches.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_bp_sequence_matches.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_bp_sequence_matches.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_bp_sequence_matches.horizontalHeader().setStretchLastSection(True)
        self.tbl_bp_sequence_matches.setMaximumHeight(220)
        g_find.addWidget(self.tbl_bp_sequence_matches)

        visualize_row = QHBoxLayout()
        self.btn_bp_sequence_visualize = QPushButton("▶ Visualize This Track")
        _style_primary(self.btn_bp_sequence_visualize)
        self.btn_bp_sequence_visualize.setEnabled(False)
        visualize_row.addWidget(self.btn_bp_sequence_visualize, stretch=1)
        g_find.addLayout(visualize_row)

        g_bp.addWidget(grp_find_behavior)

        lay.addWidget(self.grp_bp)

        # ── Progress + Log ───────────────────────────────────────────────
        self.progress_row = ProgressBarRow()
        lay.addWidget(self.progress_row)

        lay.addWidget(QLabel("Log"))
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumHeight(120)
        self.log_edit.setStyleSheet(
            "background: #111; color: #ccc; font-family: monospace; font-size: 10px;"
        )
        lay.addWidget(self.log_edit)
        lay.addStretch(1)

        self.add_report_cart_buttons(_make_queue_btn)
        self._setup_signals()

    def _report_data_loaded(self) -> bool:
        return self._model_adata is not None

    def _setup_signals(self):
        self.chk_apply_existing.toggled.connect(self._toggle_apply_mode)
        self.combo_hmm_n_states_mode.currentTextChanged.connect(self._toggle_n_states_mode)
        self.chk_hmm_sticky.toggled.connect(self._toggle_sticky_hmm)
        self.btn_run_state.clicked.connect(self._on_run_state)
        _wire_view_btn(self.btn_view_state, self._on_view, "state_qc")
        self.btn_rename_intrinsic.clicked.connect(self._on_rename_intrinsic)
        self.btn_rename_full.clicked.connect(self._on_rename_full)
        self.btn_state_diagnostics.clicked.connect(self._on_state_diagnostics)
        _wire_view_btn(self.btn_view_state_diagnostics, self._on_view, "state_diagnostics")
        self.btn_state_composition.clicked.connect(self._on_state_composition)
        _wire_view_btn(self.btn_view_composition, self._on_view, "state_composition")
        self.btn_state_transition.clicked.connect(self._on_state_transition)
        _wire_view_btn(self.btn_view_transition, self._on_view, "state_transition")
        self.btn_state_feature_heatmap.clicked.connect(self._on_state_feature_heatmap)
        _wire_view_btn(self.btn_view_state_feature_heatmap, self._on_view, "state_feature_heatmap")
        self.btn_state_heatmap_defaults.clicked.connect(self._select_state_heatmap_defaults)
        self.btn_state_heatmap_all.clicked.connect(
            lambda: self._set_state_heatmap_picked(self._state_heatmap_candidates)
        )
        self.btn_state_heatmap_clear.clicked.connect(lambda: self._set_state_heatmap_picked([]))
        self.btn_state_heatmap_add.clicked.connect(self._state_heatmap_add_selected)
        self.btn_state_heatmap_remove.clicked.connect(self._state_heatmap_remove_selected)
        self.list_state_heatmap_available.itemDoubleClicked.connect(
            lambda item: self._set_state_heatmap_picked(
                _list_widget_items(self.list_state_heatmap_picked) + [item.text()]
            )
        )
        self.list_state_heatmap_picked.itemDoubleClicked.connect(
            lambda item: self._set_state_heatmap_picked(
                [c for c in _list_widget_items(self.list_state_heatmap_picked) if c != item.text()]
            )
        )
        self.btn_condition_comparison.clicked.connect(self._on_condition_comparison)
        _wire_view_btn(self.btn_view_condition_comparison, self._on_view, "state_condition_comparison")
        self.btn_state_contact_type_comparison.clicked.connect(self._on_state_contact_type_comparison)
        _wire_view_btn(
            self.btn_view_state_contact_type_comparison, self._on_view, "state_contact_type_comparison"
        )
        self.btn_state_contact_shift.clicked.connect(self._on_state_contact_shift)
        _wire_view_btn(self.btn_view_state_contact_shift, self._on_view, "state_contact_shift")
        self.btn_state_killing_report.clicked.connect(self._on_state_killing_report)
        _wire_view_btn(self.btn_view_state_killing_report, self._on_view, "state_killing_report")
        self.combo_state_killing_state_col.currentTextChanged.connect(
            lambda _text: self._refresh_state_killing_states()
        )
        self.chk_state_killing_override.toggled.connect(
            lambda _checked: self._update_state_killing_controls()
        )
        self.spin_state_killing_window.valueChanged.connect(
            lambda _value: self._update_state_killing_controls()
        )
        self.spin_state_killing_threshold.valueChanged.connect(
            lambda _value: self._update_state_killing_controls()
        )
        self.btn_browse_hmm.clicked.connect(self._browse_hmm_artifact)
        self.btn_apply_hmm.clicked.connect(self._on_apply_hmm)
        self.btn_show_state_bp.clicked.connect(self._on_show_state_bp)
        self.btn_export_state_bp.clicked.connect(self._on_export_state_bp)
        self.btn_bp_sequence_load_states.clicked.connect(self._on_bp_sequence_load_states)
        self.btn_bp_sequence_add.clicked.connect(self._on_bp_sequence_add_state)
        self.btn_bp_sequence_up.clicked.connect(self._on_bp_sequence_move_up)
        self.btn_bp_sequence_down.clicked.connect(self._on_bp_sequence_move_down)
        self.btn_bp_sequence_remove.clicked.connect(self._on_bp_sequence_remove_selected)
        self.btn_bp_sequence_clear.clicked.connect(self.list_bp_sequence.clear)
        self.btn_bp_sequence_find.clicked.connect(self._on_find_behavior_sequence)
        self.tbl_bp_sequence_matches.itemSelectionChanged.connect(
            self._on_bp_sequence_selection_changed
        )
        self.btn_bp_sequence_visualize.clicked.connect(self._on_visualize_matched_track)

        self.spin_window_size.valueChanged.connect(self._update_config_summary)
        self.chk_net_disp.toggled.connect(self._update_config_summary)
        self.chk_straight.toggled.connect(self._update_config_summary)
        self.chk_msd.toggled.connect(self._update_config_summary)
        self.chk_net_disp.toggled.connect(self._update_feature_tab_labels)
        self.chk_straight.toggled.connect(self._update_feature_tab_labels)
        self.chk_msd.toggled.connect(self._update_feature_tab_labels)
        self.spin_hmm_feature_smoothing_window.valueChanged.connect(self._update_config_summary)
        self.spin_quant_lo.valueChanged.connect(self._update_config_summary)
        self.spin_quant_hi.valueChanged.connect(self._update_config_summary)

        self._toggle_n_states_mode(self.combo_hmm_n_states_mode.currentText())
        self._toggle_sticky_hmm(self.chk_hmm_sticky.isChecked())

    # ── Prerequisite check ───────────────────────────────────────────────

    def _check_prerequisites(self) -> bool:
        """Check if track-features CSV exists; show warning and disable steps if not."""
        ct = self._cell_type()
        out = self._out_dir()
        if not ct or not out:
            self.warning_label.hide()
            return True

        csv_filtered = out / "analysis" / ct / "track_features" / f"BEHAV3D_{ct}_combined_track_features_filtered.csv"
        csv_unfiltered = out / "analysis" / ct / "track_features" / f"BEHAV3D_{ct}_combined_track_features.csv"

        if csv_filtered.exists():
            self.warning_label.hide()
            for grp in [self.grp_train, self.grp_bp]:
                grp.setEnabled(True)
            # Not _subtab_stack.setEnabled: keep its pages scrollable.
            set_scroll_content_enabled(self._subtab_stack, True)
            _apply_group_tracked_gate(self.warning_label, self.grp_bp, self.metadata_loader, ct)
            return True
        elif csv_unfiltered.exists():
            self.warning_label.setText(
                f"⚠ Filtered data not found for cell type '{ct}'.\n"
                "Run Filtering first for full functionality.\n"
                "Using unfiltered data as a fallback."
            )
            self.warning_label.show()
            for grp in [self.grp_train, self.grp_bp]:
                grp.setEnabled(True)
            # Not _subtab_stack.setEnabled: keep its pages scrollable.
            set_scroll_content_enabled(self._subtab_stack, True)
            _apply_group_tracked_gate(self.warning_label, self.grp_bp, self.metadata_loader, ct)
            return True
        elif self._queued("features", ct) or self._queued("filtered", ct):
            self.warning_label.setText(
                f"⏳ The data for '{ct}' will be created by the queued steps.\n"
                "Set the options and add the clustering with +🛒."
            )
            self.warning_label.show()
            self.grp_train.setEnabled(True)
            self.grp_bp.setEnabled(True)
            set_scroll_content_enabled(self._subtab_stack, True)
            self._refresh_state_contact_columns()
            _apply_group_tracked_gate(self.warning_label, self.grp_bp, self.metadata_loader, ct)
            return False
        else:
            self.warning_label.setText(
                f"⚠ Feature data not found for cell type '{ct}'.\n"
                "Run Filtering first, then return here."
            )
            self.warning_label.show()
            for grp in [self.grp_train, self.grp_bp]:
                grp.setEnabled(False)
            # Not _subtab_stack.setEnabled: keep its pages scrollable.
            set_scroll_content_enabled(self._subtab_stack, False)
            return False

    # ── Guided pipeline dispatch (Step 3 reports) ────────────────────────
    _STATE_PIPELINE_RUN_BUTTONS = {
        "state_diagnostics": "btn_state_diagnostics",
    }

    def _on_pipeline_start(self, pipeline_id: str):
        """Start from a pipeline card: run directly (no params) or open its settings."""
        from behav3d.napari.analysis_guided_copy import STATE_REPORT_PIPELINES
        spec = next((s for s in STATE_REPORT_PIPELINES if s["id"] == pipeline_id), None)
        if spec is not None and not spec.get("has_params", True):
            btn_name = self._STATE_PIPELINE_RUN_BUTTONS.get(pipeline_id)
            if btn_name is not None:
                getattr(self, btn_name).click()
            return
        self._focus_pipeline(pipeline_id)
        self._plots_stack.setCurrentIndex(1)
        scroll_to_top(self._pipeline_scroll)
        # Again once the shown/hidden groups have been laid out.
        QTimer.singleShot(0, lambda: scroll_to_top(self._pipeline_scroll))

    def _focus_pipeline(self, pipeline_id: str):
        """Show only the group box relevant to ``pipeline_id``, hide the rest."""
        from behav3d.napari.analysis_guided_copy import STATE_REPORT_PIPELINES
        visible = {
            "state_diagnostics": {self.grp_state_diagnostics},
            "state_composition": {self.grp_state_composition},
            "state_transition": {self.grp_state_transition},
            "state_feature_heatmap": {self.grp_state_feature_heatmap},
            "state_comparison": {self.grp_state_comparison},
            "state_contact": {self.grp_state_contact},
            "state_killing": {self.grp_state_killing},
        }.get(pipeline_id, set())
        for group in (
            self.grp_state_diagnostics, self.grp_state_composition,
            self.grp_state_transition, self.grp_state_feature_heatmap, self.grp_state_comparison,
            self.grp_state_contact, self.grp_state_killing,
        ):
            group.setVisible(group in visible)
        if pipeline_id == "state_killing":
            # Active Killing may have been re-run on another tab since the last refresh.
            self._refresh_state_killing_source()
        title = next(
            (s["title"] for s in STATE_REPORT_PIPELINES if s["id"] == pipeline_id), ""
        )
        self._pipeline_title.setText(title)

    def _open_plotting_page(self):
        """Entry card Start: jump to the isolated plotting page, reset to the
        report list."""
        self._plots_stack.setCurrentIndex(0)
        self._pipeline_title.setText("")
        self._subtab_stack.setCurrentIndex(1)
        self._plotting_header.show()
        scroll_to_top(self._plots_stack.widget(0))

    def _plotting_back(self):
        """Contextual Back inside the plotting page: report settings → report
        list; report list → clustering settings."""
        if self._plots_stack.currentIndex() == 1:
            self._plots_stack.setCurrentIndex(0)
            self._pipeline_title.setText("")
        else:
            self._subtab_stack.setCurrentIndex(0)
            self._plotting_header.hide()

    # ── Toggle helpers ───────────────────────────────────────────────────

    def _toggle_apply_mode(self, checked):
        """Hide the clustering/rename card when apply-existing mode is active."""
        self.grp_train.setVisible(not checked)
        self.grp_apply.setVisible(checked)

    def _toggle_n_states_mode(self, mode):
        auto = mode == "auto" and self._dev_mode
        self.spin_hmm_n_states.setEnabled(not auto)
        self.spin_hmm_k_min.setVisible(auto)
        self.row_k_min.setVisible(auto)
        self.help_k_min.setVisible(auto)
        self.spin_hmm_k_max.setVisible(auto)
        self.row_k_max.setVisible(auto)
        self.help_k_max.setVisible(auto)

    def _toggle_sticky_hmm(self, checked):
        checked = checked and self._dev_mode
        self.spin_hmm_stickiness_kappa.setVisible(checked)
        self.row_kappa.setVisible(checked)
        self.help_kappa.setVisible(checked)
        self.spin_hmm_transmat_alpha.setVisible(checked)
        self.row_alpha.setVisible(checked)
        self.help_alpha.setVisible(checked)

    def _update_config_summary(self):
        tp_feats = sorted(
            f for f, cb in getattr(self, "_timepoint_checkboxes", {}).items()
            if cb.isChecked()
        )
        log_feats = sorted(
            f for f, cb in getattr(self, "_logscale_checkboxes", {}).items()
            if cb.isChecked()
        )
        bin_groups = sorted(
            f for f, cb in getattr(self, "_bingrp_checkboxes", {}).items()
            if cb.isChecked()
        )
        win_feats = [
            n for n, chk in [
                ("net_displacement", self.chk_net_disp),
                ("straightness", self.chk_straight),
                ("mean_square_displacement", self.chk_msd),
            ] if chk.isChecked()
        ]
        lo = self.spin_quant_lo.value()
        hi = self.spin_quant_hi.value()
        capping = f"lower={lo:.2f}, upper={hi:.2f}" if (lo > 0 or hi < 1.0) else "none"
        lines = [
            f"Timepoint features ({len(tp_feats)}): {', '.join(tp_feats) or '—'}",
            f"Smoothing window: {self.spin_hmm_feature_smoothing_window.value()}",
            f"Window features: {', '.join(win_feats) or '—'}  |  Window size: {self.spin_window_size.value()}",
            f"Log-scaled: {', '.join(log_feats) or '—'}",
            f"Binary groups: {', '.join(bin_groups) or '—'}",
            f"Quantile capping: {capping}",
        ]
        self.config_summary_label.setText("\n".join(lines))
        self.config_summary_label.show()

    def _browse_hmm_artifact(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Select HMM Deployment Artifact", "", "Pickle Files (*.pkl)"
        )
        if fpath:
            self.le_hmm_artifact.setText(fpath)

    def _on_apply_hmm(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._bg.is_running():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        if self._state_track_features_csv_path(ct) is None:
            QMessageBox.information(self, "No data yet", "Run Feature Extraction first.")
            return
        job = self.collect_apply_hmm(ct)
        if job is None:
            return
        self._log(f"▶ Applying existing classification for '{ct}'...")
        self.run_apply_hmm(job)

    def collect_apply_hmm(self, ct: str):
        """Settings of an "apply saved HMM" run, or ``None`` if no file is chosen."""
        pkl_path = self.le_hmm_artifact.text().strip()
        if not pkl_path or not Path(pkl_path).exists():
            QMessageBox.warning(self, "Error", "Please select a valid .pkl file.")
            return None
        return {"ct": ct, "out": self._out_dir(), "artifact": Path(pkl_path)}

    def run_apply_hmm(self, job: dict, extra_callbacks=None):
        ct, out, artifact = job["ct"], job["out"], job["artifact"]
        if self._bg.is_running():
            fire_extra_callback(extra_callbacks, "on_failed", "Another operation is running.")
            return

        def _run(**kw):
            from behav3d.analysis.behavior.state.classification import apply_hmm_deployment_artifact_to_full_dataset
            apply_hmm_deployment_artifact_to_full_dataset(
                output_dir=str(out),
                cell_type=ct,
                hmm_deployment_artifact=artifact,
                verbose=True,
            )

        def _done(result):
            self._log(f"✅ Application done for '{ct}'.")
            self._reload()
            self._notify_results()
            fire_extra_callback(extra_callbacks, "on_done", result)

        def _fail(error):
            self._log(f"❌ Application failed: {error}")
            fire_extra_callback(extra_callbacks, "on_failed", error)

        self._bg.run(
            fn=_run,
            desc=f"Apply classification ({ct})...",
            progress_row=self.progress_row,
            buttons=[self.btn_apply_hmm],
            viewer=self.viewer,
            inject_progress=False,
            on_done=guarded(_done, _fail),
            on_failed=_fail,
        )

    # ── Metadata / reload ────────────────────────────────────────────────

    def on_metadata_updated(self):
        self._reload()

    def _update_timepoint_time_labels(self, *_):
        metadata = getattr(self.metadata_loader, "metadata", None)
        self.lbl_window_size_time.setText(
            format_timepoints_as_time(self.spin_window_size.value(), metadata)
        )
        self.lbl_hmm_smoothing_time.setText(
            format_timepoints_as_time(self.spin_hmm_feature_smoothing_window.value(), metadata)
        )

    def _state_track_features_csv_path(self, ct: str) -> Optional[Path]:
        """Per-timepoint tracks CSV for `ct`, preferring the filtered variant — the same file
        `_populate_dynamic_features` reads for feature listing."""
        from behav3d.analysis.behavior.state.utils import _resolve_state_paths
        out = self._out_dir()
        if not ct or not out:
            return None
        paths = _resolve_state_paths(out, ct)
        if paths.filtered_tracks_csv.exists():
            return paths.filtered_tracks_csv
        if paths.combined_tracks_csv.exists():
            return paths.combined_tracks_csv
        return None

    def _refresh_state_contact_columns(self):
        import pandas as pd
        from behav3d.analysis.behavior.track.contact_grouping import list_available_contact_columns
        ct = self._cell_type()
        contact_cols = []
        if ct:
            csv_path = self._state_track_features_csv_path(ct)
            if csv_path and csv_path.exists():
                try:
                    contact_cols = list_available_contact_columns(pd.read_csv(csv_path, nrows=0))
                except Exception:
                    contact_cols = []
        contact_cols = contact_cols or self._predicted_contact_columns(ct)

        candidate_group_cols = self._composition_candidate_columns()
        prev_group_selection = {item.text() for item in self.list_state_contact_group_cols.selectedItems()}
        self.list_state_contact_group_cols.blockSignals(True)
        self.list_state_contact_group_cols.clear()
        for col in candidate_group_cols:
            self.list_state_contact_group_cols.addItem(col)
        for i in range(self.list_state_contact_group_cols.count()):
            item = self.list_state_contact_group_cols.item(i)
            if item.text() in prev_group_selection:
                item.setSelected(True)
        self.list_state_contact_group_cols.blockSignals(False)
        _fit_list_widget_height(self.list_state_contact_group_cols)

        prev_type_selection = {item.text() for item in self.list_state_contact_type_compare_cols.selectedItems()}
        self.list_state_contact_type_compare_cols.blockSignals(True)
        self.list_state_contact_type_compare_cols.clear()
        self.list_state_contact_type_compare_cols.addItems(contact_cols)
        for i in range(self.list_state_contact_type_compare_cols.count()):
            item = self.list_state_contact_type_compare_cols.item(i)
            if item.text() in prev_type_selection:
                item.setSelected(True)
        self.list_state_contact_type_compare_cols.blockSignals(False)

        prev_shift_contact_col = self.combo_state_shift_contact_col.currentText()
        self.combo_state_shift_contact_col.blockSignals(True)
        self.combo_state_shift_contact_col.clear()
        self.combo_state_shift_contact_col.addItems(contact_cols)
        if prev_shift_contact_col in contact_cols:
            self.combo_state_shift_contact_col.setCurrentText(prev_shift_contact_col)
        self.combo_state_shift_contact_col.blockSignals(False)
        self.combo_state_shift_contact_col.setEnabled(len(contact_cols) > 0)

        full_path = self._full_adata_path(ct) if ct else None
        has_full_states = bool(full_path and full_path.exists())
        self.btn_state_contact_type_comparison.setEnabled(len(contact_cols) >= 2 and has_full_states)
        self.btn_state_contact_shift.setEnabled(len(contact_cols) > 0 and has_full_states)
        self._refresh_state_killing_source()

    def _state_killing_state_col(self) -> str:
        from behav3d.core.state_columns import HMM_INTRINSIC_RAW_STATE_COL
        choice = self.combo_state_killing_state_col.currentText()
        return HMM_INTRINSIC_RAW_STATE_COL if choice == "raw_hmm_state" else choice

    def _refresh_state_killing_source(self):
        """Re-read what the Killing by State report depends on: the extracted killing features,
        the Active Killing settings, the group columns and the state names.

        The disk reads run in the background; until they arrive the report button stays
        disabled, and the controls are filled in by ``_on_state_killing_source_read``."""
        ct = self._cell_type()
        out = self._out_dir()
        self._state_killing_baseline = None
        self._state_killing_error = None
        full_path = self._full_adata_path(ct) if ct else None
        _refill_list_keep_selection(
            self.list_state_killing_group_cols, self._composition_candidate_columns()
        )
        _fit_list_widget_height(self.list_state_killing_group_cols)
        self._update_state_killing_controls()
        if not (full_path and full_path.exists()):
            self._state_killing_loading = False
            self._killing_loader.invalidate()
            self._apply_state_killing_labels([])
            return
        params = getattr(self.metadata_loader, "behav3d_parameters", None) or {}
        active_killing_cfg = params.get("active_killing")
        features_csv = self._state_track_features_csv_path(ct)
        state_col = self._state_killing_state_col()
        self._state_killing_loading = True
        self._killing_loader.request(
            ("killing-source", ct, str(full_path)),
            lambda: _read_state_killing_source(
                out, ct, full_path, features_csv, active_killing_cfg, state_col
            ),
            self._on_state_killing_source_read,
            self._on_state_killing_source_failed,
            desc="Reading the Killing by State settings…",
        )

    def _on_state_killing_source_read(self, result):
        self._state_killing_loading = False
        self._state_killing_baseline = result["baseline"]
        self._state_killing_error = result["error"]
        # The state column may have been changed while this was reading; its own
        # labels-only refresh then supplies the right labels.
        if result["state_col"] == self._state_killing_state_col():
            self._apply_state_killing_labels(result["labels"])
        self._update_state_killing_controls()
        self._apply_pending_report_settings()

    def _on_state_killing_source_failed(self, err):
        print(f"[BEHAV3D] Could not read the Killing by State settings: {err}")
        self._state_killing_loading = False
        self._state_killing_error = str(err)
        self._update_state_killing_controls()

    def _apply_state_killing_labels(self, labels):
        _refill_list_keep_selection(self.list_state_killing_states, labels)
        _fit_list_widget_height(self.list_state_killing_states, max_rows=8)
        self._apply_pending_report_settings()

    def _refresh_state_killing_states(self):
        """Offer the labels of the chosen state column under 'States to include'."""
        ct = self._cell_type()
        full_path = self._full_adata_path(ct) if ct else None
        if not (full_path and full_path.exists()):
            self._killing_labels_loader.invalidate()
            self._apply_state_killing_labels([])
            return
        state_col = self._state_killing_state_col()
        self._killing_labels_loader.request(
            ("killing-labels", ct, str(full_path), state_col),
            lambda: _read_state_labels_quietly(full_path, state_col),
            self._apply_state_killing_labels,
            lambda err: print(f"[BEHAV3D] Could not read the state labels: {err}"),
            desc="Reading state labels…",
        )

    def _update_state_killing_controls(self):
        """Keep the override fields, the warning box and the run button in line with the settings."""
        from dataclasses import replace
        base = self._state_killing_baseline
        override = self.chk_state_killing_override.isChecked()
        self.spin_state_killing_window.setEnabled(base is not None and override)
        self.spin_state_killing_threshold.setEnabled(base is not None and override)
        self.btn_state_killing_report.setEnabled(base is not None)
        message = ""
        if base is not None:
            self.label_state_killing_threshold.setText(
                "Threshold (multiplier):" if base.threshold_mode == "multiplier" else "Threshold (absolute):"
            )
            # Same precision as the Active Killing tab: rounding here would change the threshold.
            if base.threshold_mode == "multiplier":
                decimals, step = 2, 0.1
            elif base.death_signal_column == "nr_dead_mask_pixels":
                decimals, step = 0, 1.0
            elif base.death_signal_column == "percentage_dead_mask":
                decimals, step = 4, 0.001
            else:
                decimals, step = 4, 0.01
            self.spin_state_killing_threshold.blockSignals(True)
            self.spin_state_killing_threshold.setDecimals(decimals)
            self.spin_state_killing_threshold.setSingleStep(step)
            self.spin_state_killing_threshold.blockSignals(False)
            if override:
                used = replace(
                    base,
                    window=int(self.spin_state_killing_window.value()),
                    threshold=float(self.spin_state_killing_threshold.value()),
                )
            else:
                used = base
                for spin, value in (
                    (self.spin_state_killing_window, int(base.window)),
                    (self.spin_state_killing_threshold, float(base.threshold)),
                ):
                    spin.blockSignals(True)
                    spin.setValue(value)
                    spin.blockSignals(False)
            if used.differences:
                message = (
                    "⚠ " + " ".join(used.differences) + " Killing efficiency is recomputed for "
                    "this report only; the features table is not changed."
                )
        elif self._state_killing_error:
            message = f"⚠ {self._state_killing_error}"
        self.label_state_killing_warning.setText(message)
        self.label_state_killing_warning.setVisible(bool(message))

    def _reload(self):
        try:
            self._update_timepoint_time_labels()
            ct = self._cell_type()
            self._queue_report_settings_restore(ct)
            if not ct:
                self._model_adata = None
                self._refresh_buttons()
                return

            self._populate_dynamic_features(ct)
            self._refresh_state_contact_columns()

            self._check_prerequisites()
            self._update_view_buttons()
            self._update_bp_buttons()

            path = self._model_adata_path(ct)
            if (not path or not path.exists()
                    or self._wait_for_rewrite("state_full", ct)):
                self._preload_loader.invalidate()
                self._model_adata = None
                self._model_adata_key = None
                self._refresh_buttons()
                return

            # The model h5ad can be multi-GB; re-reading it on every refresh (cell
            # type change, tab entry) is what made revisits slow. Keep the loaded
            # copy while the file on disk is the same version (a run that rewrites
            # it changes mtime/size, so it still reloads).
            key = _file_key(path)
            if self._model_adata is not None and key is not None and key == self._model_adata_key:
                self._refresh_buttons()
                return

            self._model_adata = None
            self._model_adata_key = None
            self._refresh_buttons()

            def _load():
                from behav3d.core.h5_access import read_h5ad_locked
                return read_h5ad_locked(path)

            def _on_done(result):
                self._model_adata = result
                self._model_adata_key = key
                self._refresh_buttons()

            def _on_failed(err):
                print(f"[BEHAV3D] State model adata failed to load: {err}")
                self._model_adata = None
                self._model_adata_key = None
                self._refresh_buttons()

            self._preload_loader.request(
                path, _load, _on_done, _on_failed, desc=f"Loading behavioral-state model ({ct})…"
            )
        except Exception:
            traceback.print_exc()

    def _update_feature_tab_labels(self):
        """Show a live '(N selected)' count on each Feature Selection tab so
        selections in the non-visible tab aren't overlooked."""
        tabs = getattr(self, "feat_sel_tabs", None)
        if tabs is None:
            return
        n_timepoint = sum(
            1 for cb in getattr(self, "_timepoint_checkboxes", {}).values() if cb.isChecked()
        )
        n_window = sum(
            1 for cb in (self.chk_net_disp, self.chk_straight, self.chk_msd) if cb.isChecked()
        )
        tabs.setTabText(0, f"Timepoint Features ({n_timepoint})")
        tabs.setTabText(1, f"Window Features ({n_window})")

    def _rebuild_log_scale_features(self, state=None):
        self._update_feature_tab_labels()
        _clear_layout(self.log_scale_lay)

        selected_feats = [f for f, cb in getattr(self, "_timepoint_checkboxes", {}).items() if cb.isChecked()]
        ct = self._cell_type()
        cfg = getattr(self.metadata_loader, "behav3d_parameters", {}).get("state_classification", {}).get(ct, {}) if ct else {}
        saved_log_raw = cfg.get("log_scale_features", None)
        saved_log = set(saved_log_raw) if saved_log_raw is not None else (
            _DEFAULT_LOG_SCALE_FEATURES & set(selected_feats)
        )
        prev_checked = {f for f, cb in getattr(self, "_logscale_checkboxes", {}).items() if cb.isChecked()}
        
        self._logscale_checkboxes = {}
        if not selected_feats:
            self.log_scale_lay.addWidget(QLabel("<i>No features selected.</i>"))
            self._update_config_summary()
            return

        grid_log = QGridLayout()
        for i, f in enumerate(selected_feats):
            cb = QCheckBox(f)
            if f in prev_checked or f in saved_log:
                cb.setChecked(True)
            cb.stateChanged.connect(self._update_config_summary)
            self._logscale_checkboxes[f] = cb
            grid_log.addWidget(cb, i // 3, i % 3)
        self.log_scale_lay.addLayout(grid_log)
        self._update_config_summary()

    def _on_preview_feature_distributions(self, *_):
        """Show histograms of the continuous features for the selected cell
        type so the user can judge which benefit from log scaling."""
        from behav3d.napari._pdf_view import show_matplotlib_figure
        from behav3d.widgets.utils import build_feature_distribution_figure

        ct = self._cell_type()
        csv_path = getattr(self, "_logscale_csv_path", None)
        candidates = list(getattr(self, "_logscale_candidate_cols", []) or [])
        if not csv_path or not Path(csv_path).exists() or not candidates:
            QMessageBox.information(
                self,
                "Feature distributions",
                "No feature table is loaded yet for this cell type. "
                "Select a cell type with extracted track features first.",
            )
            return

        # Prefer the features the user has actually selected (those shown in the
        # log-scaling list); fall back to all continuous candidates.
        selected = [f for f, cb in getattr(self, "_timepoint_checkboxes", {}).items()
                    if cb.isChecked() and f in candidates]
        feats = selected or candidates
        title = f"Feature distributions — {ct}"
        fig, truncated = build_feature_distribution_figure(csv_path, feats, title=title)
        if fig is None:
            QMessageBox.warning(
                self, "Feature distributions",
                f"Could not read features from:\n{csv_path}",
            )
            return
        if truncated:
            title += "  (showing first 36)"
        show_matplotlib_figure(fig, title=title, parent=self)

    def _apply_saved_state_settings(self, cfg: dict) -> None:
        """Show a cell type's saved window, processing and HMM settings."""
        # ── Window features ──────────────────────────────────────────────────
        saved_window_raw = cfg.get("additional_window_features", None)
        saved_window = set(saved_window_raw) if saved_window_raw is not None else _DEFAULT_WINDOW_FEATURES
        self.chk_net_disp.setChecked("net_displacement" in saved_window)
        self.chk_straight.setChecked("straightness" in saved_window)
        self.chk_msd.setChecked("mean_square_displacement" in saved_window)

        # ── Feature Processing ───────────────────────────────────────────────
        self.spin_window_size.setValue(int(cfg.get("window_features_window", self.spin_window_size.value())))
        self.spin_hmm_feature_smoothing_window.setValue(int(cfg.get("feature_smoothing_window", self.spin_hmm_feature_smoothing_window.value())))
        lo = cfg.get("lower_quantile_cap", None)
        self.spin_quant_lo.setValue(float(lo) if lo is not None else 0.0)
        hi = cfg.get("upper_quantile_cap", None)
        self.spin_quant_hi.setValue(float(hi) if hi is not None else 1.0)

        # ── HMM Parameters ───────────────────────────────────────────────────
        n_states_cfg = cfg.get("n_states", None)
        if isinstance(n_states_cfg, int):
            self.combo_hmm_n_states_mode.setCurrentText("fixed")
            self.spin_hmm_n_states.setValue(n_states_cfg)
        elif n_states_cfg == "auto":
            # Auto mode is dev-only; outside dev mode fall back to fixed n_states.
            self.combo_hmm_n_states_mode.setCurrentText("auto" if self._dev_mode else "fixed")
        if "k_min" in cfg:
            self.spin_hmm_k_min.setValue(int(cfg["k_min"]))
        if "k_max" in cfg:
            self.spin_hmm_k_max.setValue(int(cfg["k_max"]))
        if "start_offset" in cfg:
            self.spin_hmm_start_offset.setValue(int(cfg["start_offset"]))
        if "start_offset_fill_mode" in cfg:
            self.combo_hmm_start_offset_fill_mode.setCurrentText(cfg["start_offset_fill_mode"])
        if "covariance_type" in cfg:
            self.combo_hmm_covariance_type.setCurrentText(cfg["covariance_type"])
        if "n_iter" in cfg:
            self.spin_hmm_n_iter.setValue(int(cfg["n_iter"]))
        if "tol" in cfg:
            self.spin_hmm_tol.setValue(float(cfg["tol"]))
        if "min_covar" in cfg:
            self.spin_hmm_min_covar.setValue(float(cfg["min_covar"]))
        if "sticky" in cfg:
            # Sticky HMM is dev-only; outside dev mode it stays off.
            self.chk_hmm_sticky.setChecked(bool(cfg["sticky"]) and self._dev_mode)
        if "stickiness_kappa" in cfg:
            self.spin_hmm_stickiness_kappa.setValue(float(cfg["stickiness_kappa"]))
        if "transmat_alpha" in cfg:
            self.spin_hmm_transmat_alpha.setValue(float(cfg["transmat_alpha"]))
        if "random_state" in cfg:
            self.spin_seed.setValue(int(cfg["random_state"]))

    def _populate_dynamic_features(self, ct):
        from behav3d.widgets.utils import behav3d_calculated_features, excluded_non_behavior_columns
        from behav3d.core.utils import expand_column_patterns
        import pandas as pd
        out = self._out_dir()
        if not out:
            return

        base = out / "analysis" / ct / "track_features"
        csv_path = base / f"BEHAV3D_{ct}_combined_track_features_filtered.csv"
        if not csv_path.exists():
            csv_path = base / f"BEHAV3D_{ct}_combined_track_features.csv"

        try:
            mtime = csv_path.stat().st_mtime if csv_path.exists() else None
        except OSError:
            mtime = None
        features_key = (ct, str(csv_path), mtime)
        if features_key == self._last_features_key:
            return

        self._timepoint_checkboxes = {}
        self._logscale_checkboxes = {}
        self._bingrp_checkboxes = {}

        self.setUpdatesEnabled(False)
        try:
            for lay in [self.timepoint_features_lay, self.log_scale_lay, self.bin_grp_lay]:
                _clear_layout(lay)

            if not csv_path.exists():
                self.timepoint_features_lay.addWidget(_make_info_label(
                    "<i>No track-features CSV found for this cell type.\n Run feature extraction first.</i>"
                ))
                self.log_scale_lay.addWidget(_make_info_label(
                    "<i>No track-features CSV found.</i>"
                ))
                self.bin_grp_lay.addWidget(_make_info_label(
                    "<i>No binary columns detected yet.</i>"
                ))
                # Left usable: the file may come from a queued step.
                for w in [self.spin_window_size, self.chk_net_disp, self.chk_straight, self.chk_msd,
                          self.spin_hmm_feature_smoothing_window, self.spin_quant_lo, self.spin_quant_hi]:
                    w.setEnabled(True)
                self._apply_saved_state_settings(
                    (getattr(self.metadata_loader, "behav3d_parameters", None) or {})
                    .get("state_classification", {}).get(ct, {}))
                self._update_feature_tab_labels()
                self._last_features_key = features_key
                return

            # Read at least 5 rows so pandas can infer column dtypes properly.
            # If nrows=0, many columns default to dtype 'object'.
            for w in [self.spin_window_size, self.chk_net_disp, self.chk_straight, self.chk_msd,
                      self.spin_hmm_feature_smoothing_window, self.spin_quant_lo, self.spin_quant_hi]:
                w.setEnabled(True)

            ct = self._cell_type()
            cfg = getattr(self.metadata_loader, "behav3d_parameters", {}).get("state_classification", {}).get(ct, {})

            # ── Features ────────────────────────────────────────────────────────
            saved_features_raw = cfg.get("selected_features", cfg.get("features", None))
            saved_features = set(saved_features_raw) if saved_features_raw is not None else _DEFAULT_TIMEPOINT_FEATURES
            saved_bin = set(cfg.get("binary_features_to_group", []))

            self._apply_saved_state_settings(cfg)

            cols = list(pd.read_csv(csv_path, nrows=0).columns)
            md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
            excluded = excluded_non_behavior_columns(cols, metadata=md)
            usable_cols = [c for c in cols if c not in excluded]

            # The value-based binary/non-numeric column classification below
            # scans the *full* CSV (see behav3d.core.column_detection) and is
            # dispatched to a background thread via self._colscan_bg so it
            # doesn't block the Qt main thread. Show a placeholder until it
            # completes.
            self.timepoint_features_lay.addWidget(_make_info_label("<i>Scanning feature columns…</i>"))
            self.log_scale_lay.addWidget(_make_info_label("<i>Scanning feature columns…</i>"))
            self.bin_grp_lay.addWidget(_make_info_label("<i>Scanning feature columns…</i>"))
        finally:
            self.setUpdatesEnabled(True)

        # Live "(n/total selected)" count on each category's collapsed
        # header, so a collapsed group's selections aren't overlooked.
        def _refresh_group_header(gname, group_sec, checkboxes):
            n = sum(1 for cb in checkboxes if cb.isChecked())
            group_sec.setTitle(f"{gname} ({n}/{len(checkboxes)} selected)")

        def _current_features_key():
            try:
                cur_mtime = csv_path.stat().st_mtime if csv_path.exists() else None
            except OSError:
                cur_mtime = None
            return (self._cell_type(), str(csv_path), cur_mtime)

        def _on_scan_done(result):
            if _current_features_key() != features_key:
                # Stale — the user moved on to a different cell type/CSV
                # while this scan was running. Re-trigger for what's current.
                self._populate_dynamic_features(self._cell_type())
                return

            bin_cols = result["bin_cols"]
            feat_cols = result["feat_cols"]
            # Continuous features eligible for log scaling; reused by the
            # "Preview feature distributions" histogram button.
            self._logscale_candidate_cols = list(feat_cols)
            self._logscale_csv_path = Path(csv_path)

            self.setUpdatesEnabled(False)
            try:
                for lay in [self.timepoint_features_lay, self.bin_grp_lay]:
                    while lay.count():
                        child = lay.takeAt(0)
                        if child.widget():
                            child.widget().deleteLater()

                from copy import deepcopy
                base_groups = deepcopy(behav3d_calculated_features)
                matched = set()
                for gname, patterns in base_groups.items():
                    vals = []
                    for pat in patterns:
                        vals.extend(expand_column_patterns(pat, feat_cols))
                    clean_vals = sorted({x for x in vals if x in feat_cols})
                    if clean_vals:
                        group_sec = CollapsibleSection(gname, expanded=False)
                        group_content = QWidget()
                        grid = QGridLayout(group_content)
                        group_checkboxes = []
                        for i, f in enumerate(clean_vals):
                            cb = QCheckBox(f)
                            if f in saved_features:
                                cb.setChecked(True)
                            cb.stateChanged.connect(self._rebuild_log_scale_features)
                            self._timepoint_checkboxes[f] = cb
                            group_checkboxes.append(cb)
                            grid.addWidget(cb, i // 3, i % 3)
                        group_sec.addWidget(group_content)
                        self.timepoint_features_lay.addWidget(group_sec)
                        matched.update(clean_vals)
                        for cb in group_checkboxes:
                            cb.stateChanged.connect(
                                lambda _=None, g=gname, s=group_sec, cbs=group_checkboxes: _refresh_group_header(g, s, cbs)
                            )
                        _refresh_group_header(gname, group_sec, group_checkboxes)

                other = sorted([c for c in feat_cols if c not in matched])
                if other:
                    group_sec = CollapsibleSection("other", expanded=False)
                    group_content = QWidget()
                    grid = QGridLayout(group_content)
                    group_checkboxes = []
                    for i, f in enumerate(other):
                        cb = QCheckBox(f)
                        if f in saved_features:
                            cb.setChecked(True)
                        cb.stateChanged.connect(self._rebuild_log_scale_features)
                        self._timepoint_checkboxes[f] = cb
                        group_checkboxes.append(cb)
                        grid.addWidget(cb, i // 3, i % 3)
                    group_sec.addWidget(group_content)
                    self.timepoint_features_lay.addWidget(group_sec)
                    for cb in group_checkboxes:
                        cb.stateChanged.connect(
                            lambda _=None, g="other", s=group_sec, cbs=group_checkboxes: _refresh_group_header(g, s, cbs)
                        )
                    _refresh_group_header("other", group_sec, group_checkboxes)

                self._rebuild_log_scale_features()

                if not bin_cols:
                    self.bin_grp_lay.addWidget(QLabel("<i>No binary columns detected yet.</i>"))
                else:
                    for b in bin_cols:
                        cb = QCheckBox(b)
                        if b in saved_bin:
                            cb.setChecked(True)
                        cb.stateChanged.connect(self._update_config_summary)
                        self._bingrp_checkboxes[b] = cb
                        self.bin_grp_lay.addWidget(cb)
                    self._update_config_summary()

                self._last_features_key = features_key
            finally:
                self.setUpdatesEnabled(True)

        def _on_scan_failed(err):
            traceback.print_exc()
            if _current_features_key() != features_key:
                self._populate_dynamic_features(self._cell_type())
                return
            self.setUpdatesEnabled(False)
            try:
                for lay in [self.timepoint_features_lay, self.bin_grp_lay]:
                    while lay.count():
                        child = lay.takeAt(0)
                        if child.widget():
                            child.widget().deleteLater()
                self.timepoint_features_lay.addWidget(
                    _make_info_label(f"<i>Could not scan feature columns: {err}</i>")
                )
                self.bin_grp_lay.addWidget(_make_info_label("<i>Could not scan feature columns.</i>"))
            finally:
                self.setUpdatesEnabled(True)

        if self._colscan_bg.is_running():
            return

        self._colscan_bg.run(
            fn=_scan_state_feature_columns,
            args=(csv_path, usable_cols),
            desc=f"Scanning feature columns ({ct})…",
            inject_progress=False,
            inject_cancel_check=True,
            on_done=_on_scan_done,
            on_failed=_on_scan_failed,
        )

    def _model_adata_path(self, cell_type: str) -> Optional[Path]:
        out = self._out_dir()
        if not out:
            return None
        return (
            out / "analysis" / cell_type / "behavioral_states" / "processing"
            / f"BEHAV3D_{cell_type}_behavioral_states_modeldata.h5ad"
        )

    def _full_adata_path(self, cell_type: str) -> Optional[Path]:
        out = self._out_dir()
        if not out:
            return None
        return (
            out / "analysis" / cell_type / "behavioral_states"
            / f"BEHAV3D_{cell_type}_behavioral_states.h5ad"
        )

    def _classifier_path(self, cell_type: str, kind="full") -> Optional[Path]:
        """Deprecated: kept for view-button compatibility."""
        out = self._out_dir()
        if not out:
            return None
        return (
            out / "analysis" / cell_type / "behavioral_states" / "processing"
            / "full_behavioral_classification"
            / f"state_classification_random_forest_{kind}_{cell_type}.pkl"
        )

    def _report_path(self, cell_type: str, report: str) -> Optional[Path]:
        out = self._out_dir()
        if not out:
            return None
        state_base = out / "analysis" / cell_type / "behavioral_states"
        _REPORT_PATHS = {
            "state_composition_report": state_base / "state_composition" / "state_composition_report.pdf",
            "state_transition_report": state_base / "state_transitions" / "transition_matrix" / "transition_matrix_heatmap.pdf",
        }
        return _REPORT_PATHS.get(report)

    def _out_dir(self) -> Optional[Path]:
        od = getattr(self.metadata_loader, "output_dir", None) if self.metadata_loader else None
        return Path(str(od)).expanduser() if od else None

    def _state_run_qc_pdfs(self, ct: str) -> list:
        """The two QC PDFs written by a State Classification run itself.

        `run_hmm_state_clustering` puts these under the ``raw/`` sub-folder of
        the QC directory (see `_resolve_hmm_quality_control_outdir`), which is
        what separates them from the re-generated PDFs that the Step 3
        "Create Diagnostics" button writes to the QC folder root.
        """
        qc_dir = self._state_diagnostics_qc_dir(ct)
        if not qc_dir:
            return []
        raw = qc_dir / "raw"
        return [
            ("Clustering diagnostics", raw / "behavioral_clustering_diagnostics.pdf"),
            ("Feature distributions", raw / "behavioral_clustering_feature_distributions.pdf"),
        ]

    def _state_diagnostics_qc_dir(self, ct: str) -> Optional[Path]:
        """Path to the HMM diagnostics QC folder, without creating it."""
        out = self._out_dir()
        if not out or not ct:
            return None
        return (
            out / "analysis" / ct / "behavioral_states" / "processing"
            / "hmm_behavioral_classification" / "quality_control"
        )

    def _resolve_hmm_model_for_state_diagnostics(self, ct: str):
        """Return the cached HMM model for `ct`, or load it from the saved deployment artifact."""
        from behav3d.analysis.behavior.state.classification import (
            load_hmm_deployment_artifact,
            _resolve_hmm_deployment_artifact_path,
        )
        hmm_model = (
            getattr(self, "_hmm_model", None)
            if getattr(self, "_hmm_model_cell_type", None) == ct
            else None
        )
        if hmm_model is None:
            out = self._out_dir()
            artifact_path = _resolve_hmm_deployment_artifact_path(
                output_dir=str(out) if out else "", cell_type=ct
            )
            if artifact_path.exists():
                try:
                    stored = load_hmm_deployment_artifact(str(artifact_path))
                    hmm_model = stored.get("model")
                    self._hmm_model = hmm_model
                    self._hmm_model_cell_type = ct
                except Exception:
                    pass
        return hmm_model

    def _regenerate_state_diagnostics(self, ct: str, *, model_adata=None, verbose: bool = True,
                                      hmm_model=None):
        """(Re)generate the HMM state-classification diagnostics PDF/CSVs for `ct`.

        ``hmm_model`` lets a worker pass an already-loaded model so this does
        not unpickle the artifact again or write ``self._hmm_model`` off the
        GUI thread.
        """
        from behav3d.analysis.behavior.state.classification import (
            INTRINSIC_STATE_COL,
            save_hmm_quality_control_outputs,
            _resolve_hmm_quality_control_outdir,
            resolve_intrinsic_state_col,
        )
        adata = model_adata if model_adata is not None else self._model_adata
        if adata is None:
            raise ValueError("No model adata loaded.")
        cluster_col = resolve_intrinsic_state_col(adata) or INTRINSIC_STATE_COL
        out = self._out_dir()
        preprocessing_meta = adata.uns.get("preprocessing", {})
        if not isinstance(preprocessing_meta, dict):
            preprocessing_meta = {}
        feature_cols = preprocessing_meta.get(
            "continuous_feature_cols",
            preprocessing_meta.get("kept_features", list(adata.var_names)),
        )
        feature_cols = [] if feature_cols is None else list(feature_cols)
        feature_cols = [str(c) for c in feature_cols if str(c) in adata.var_names]
        scaler_meta = preprocessing_meta.get("scaler", {}) if isinstance(preprocessing_meta, dict) else {}
        qc_dir = _resolve_hmm_quality_control_outdir(output_dir=str(out) if out else "", cell_type=ct)
        if hmm_model is None:
            hmm_model = self._resolve_hmm_model_for_state_diagnostics(ct)
        return save_hmm_quality_control_outputs(
            adata,
            feature_cols=feature_cols,
            output_dir=qc_dir,
            model=hmm_model,
            selection_df=None,
            cluster_col=cluster_col,
            scaler_mean=scaler_meta.get("mean", None) if isinstance(scaler_meta, dict) else None,
            scaler_scale=scaler_meta.get("scale", None) if isinstance(scaler_meta, dict) else None,
            title=f"all_data | hmm | curated {cluster_col}",
            preprocessing_params=preprocessing_meta,
            verbose=verbose,
        )

    def _load_model_adata(self, path: Path):
        try:
            import anndata as ad
            self._model_adata = _read_h5ad_shared(str(path))
        except Exception:
            traceback.print_exc()
            self._model_adata = None

    # ── Button state management ──────────────────────────────────────────

    def _refresh_buttons(self):
        from behav3d.core.state_columns import (
            resolve_full_state_col,
            resolve_intrinsic_state_col,
        )

        has_model = self._model_adata is not None
        intrinsic_col = resolve_intrinsic_state_col(self._model_adata) if has_model else None
        full_col = resolve_full_state_col(self._model_adata) if has_model else None
        has_intrinsic = intrinsic_col is not None
        has_full = full_col is not None

        self.btn_rename_intrinsic.setEnabled(has_intrinsic)
        self.btn_rename_full.setEnabled(has_full)
        self.btn_state_diagnostics.setEnabled(has_intrinsic)

        # Checks the file, not the (slow, async) loaded model, so the entry
        # unlocks as soon as a clustering result is on disk.
        ct_now = self._cell_type()
        model_path = self._model_adata_path(ct_now) if ct_now else None
        has_clustering = bool(model_path and model_path.exists())
        self._plots_entry_btn.setEnabled(has_clustering)
        self._plots_entry_btn.setToolTip(
            "" if has_clustering
            else "Run Behavioral State clustering first to generate analysis and plots."
        )

        if has_intrinsic:
            n_intr = self._cluster_count(self._model_adata, intrinsic_col)
            n_full = self._cluster_count(self._model_adata, full_col) if has_full else 0
            self.rename_status_lbl.setText(
                f"✅ Model loaded: {n_intr} intrinsic clusters"
                + (f", {n_full} full clusters." if has_full else ".")
            )
        else:
            self.rename_status_lbl.setText("ℹ Run state classification first to enable renaming.")

        self._refresh_composition_group_cols()
        self._refresh_state_heatmap_features()
        self._refresh_transition_node_order(self._model_adata, full_col)
        self._apply_pending_report_settings()

    def _cluster_count(self, adata, col) -> int:
        """Number of distinct values of ``adata.obs[col]`` (as strings). Counting
        converts every row to a string, which is slow on a large model and was
        redone on every ``_refresh_buttons``; remember it per loaded adata."""
        import weakref

        cache = getattr(self, "_cluster_count_cache", None)
        if cache is None or cache[0]() is not adata:
            # Weak reference: must not keep a replaced multi-GB adata alive.
            cache = (weakref.ref(adata), {})
            self._cluster_count_cache = cache
        counts = cache[1]
        if col not in counts:
            counts[col] = int(adata.obs[col].astype(str).nunique())
        return counts[col]

    def _set_state_heatmap_picked(self, picked):
        """Set the "Selected features" list (in ``picked``'s order - the plot's row
        order) and put every other candidate back into "Available features"."""
        picked = [c for c in dict.fromkeys(picked) if c in self._state_heatmap_candidates]
        picked_set = set(picked)
        self.list_state_heatmap_picked.clear()
        self.list_state_heatmap_picked.addItems(picked)
        self.list_state_heatmap_available.clear()
        self.list_state_heatmap_available.addItems(
            [c for c in self._state_heatmap_candidates if c not in picked_set]
        )
        _fit_list_widget_height(self.list_state_heatmap_available, max_rows=10)
        _fit_list_widget_height(self.list_state_heatmap_picked, max_rows=10)

    def _state_heatmap_add_selected(self):
        chosen = [
            self.list_state_heatmap_available.item(i).text()
            for i in range(self.list_state_heatmap_available.count())
            if self.list_state_heatmap_available.item(i).isSelected()
        ]
        if chosen:
            self._set_state_heatmap_picked(_list_widget_items(self.list_state_heatmap_picked) + chosen)

    def _state_heatmap_remove_selected(self):
        remove = {
            self.list_state_heatmap_picked.item(i).text()
            for i in range(self.list_state_heatmap_picked.count())
            if self.list_state_heatmap_picked.item(i).isSelected()
        }
        if remove:
            self._set_state_heatmap_picked(
                [c for c in _list_widget_items(self.list_state_heatmap_picked) if c not in remove]
            )

    def _refresh_state_heatmap_features(self):
        """Fill the state-heatmap available/selected feature lists (state features
        preselected); keeps the user's picked list and order when nothing changed on disk."""
        ct = self._cell_type()
        out = self._out_dir()
        full_path = self._full_adata_path(ct) if ct else None
        has_states = bool(full_path and full_path.exists())
        self.btn_state_feature_heatmap.setEnabled(has_states)
        if not ct or not out or not has_states:
            self.list_state_heatmap_available.clear()
            self.list_state_heatmap_picked.clear()
            self._state_heatmap_candidates = []
            self._state_heatmap_cache_key = None
            return
        from behav3d.analysis.behavior.state.utils import _resolve_positions_csv_path
        mtimes = [full_path.stat().st_mtime]
        try:
            mtimes.append(_resolve_positions_csv_path(output_dir=str(out), cell_type=ct).stat().st_mtime)
        except Exception:
            mtimes.append(None)
        key = (str(out), ct, tuple(mtimes))
        if key == self._state_heatmap_cache_key:
            return
        from behav3d.analysis.behavior.track.visualization.plots.feature_heatmap import (
            list_track_feature_candidates,
        )
        try:
            candidates, defaults = list_track_feature_candidates(str(out), ct)
        except Exception as exc:
            self._log(f"⚠ Could not list features for the state heatmap: {exc}")
            candidates, defaults = [], []
        previous_picked = _list_widget_items(self.list_state_heatmap_picked)
        keep_previous = (
            self._state_heatmap_cache_key is not None and key[:2] == self._state_heatmap_cache_key[:2]
        )
        self._state_heatmap_cache_key = key
        self._state_heatmap_candidates = list(candidates)
        self._state_heatmap_defaults = list(defaults)
        candidate_set = set(candidates)
        picked = (
            [c for c in previous_picked if c in candidate_set]
            if keep_previous and previous_picked else list(defaults)
        )
        self._set_state_heatmap_picked(picked)

    def _state_heatmap_picked_items(self):
        return _list_widget_items(self.list_state_heatmap_picked)

    def _restore_state_heatmap_picked(self, features) -> bool:
        if not self._state_heatmap_candidates:
            return False
        self._set_state_heatmap_picked([str(f) for f in features or []])
        return True

    def _select_state_heatmap_defaults(self):
        self._set_state_heatmap_picked(self._state_heatmap_defaults)

    def _on_state_feature_heatmap(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        features = _list_widget_items(self.list_state_heatmap_picked)
        if not features and (self._collecting is None or self._state_heatmap_candidates):
            QMessageBox.warning(self, "No features", "Add at least one feature to the heatmap.")
            return
        out = self._out_dir()
        state_col_choice = self.combo_state_heatmap_state_col.currentData()
        weighting = self.combo_state_heatmap_weighting.currentData()
        scaling = "zscore" if self.combo_state_heatmap_scaling.currentText() == "z-score" else "minmax"
        self._log(
            f"▶ Creating state feature heatmap for '{ct}' ({len(features)} features, {state_col_choice}, {weighting})…"
        )

        def _run(**kw):
            import anndata as ad
            from behav3d.analysis.behavior.track.visualization.plots.feature_heatmap import (
                save_state_feature_heatmap,
            )
            adata = _read_h5ad_shared(str(full_path))
            state_col = _resolve_ui_state_col(adata, state_col_choice)
            return save_state_feature_heatmap(
                adata, str(out), ct, features or _default_heatmap_features(out, ct),
                state_col=state_col, weighting=weighting, scaling=scaling, verbose=True,
            )

        self._persist_report_settings(ct, "feature_heatmap")
        self._submit(
            fn=_run,
            desc=f"State feature heatmap ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_feature_heatmap],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ State feature heatmap done for '{ct}': {r.get('feature_heatmap_pdf')}"),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ State feature heatmap failed: {e}"),
        )

    def _composition_candidate_columns(self):
        cols = []
        added = set()

        # Prefer columns from the metadata CSV, but only surface the known
        # experimental-design grouping columns (exp_nr, well, *_line_condition).
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        if md is not None and hasattr(md, "columns"):
            for col in md.columns:
                if col in ("exp_nr", "well") or col.endswith("_line_condition"):
                    cols.append(col)
                    added.add(col)

        # Metadata CSV never carries per-cell columns like `origin_cell_type`
        # (stamped during multi-population track merging), so also check the
        # adata/h5ad obs columns for those, whether or not metadata was loaded.
        if self._model_adata is not None:
            obs_cols = list(self._model_adata.obs.columns)
        else:
            ct = self._cell_type()
            full_path = self._full_adata_path(ct) if ct else None
            if not full_path or not full_path.exists():
                return cols
            try:
                import h5py
                from behav3d.core.h5_access import h5_read
                with h5_read(), h5py.File(str(full_path), "r") as f:
                    obs_cols = list(f.get("obs", {}).keys())
            except Exception:
                return cols
        for col in obs_cols:
            if col in added or col.startswith("_") or col in _TECHNICAL_OBS_COLS:
                continue
            if col in ("exp_nr", "well", "origin_cell_type") or col.endswith("_line_condition"):
                cols.append(col)
                added.add(col)
        return cols

    def _refresh_composition_group_cols(self):
        candidate_cols = self._composition_candidate_columns()
        _refill_list_keep_selection(self.list_composition_group_cols, candidate_cols)
        _fit_list_widget_height(self.list_composition_group_cols)

        for combo in (self.combo_composition_group_x, self.combo_composition_group_y):
            prev = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(none)")
            combo.addItems(candidate_cols)
            combo.setCurrentText(prev if prev in (["(none)"] + candidate_cols) else "(none)")
            combo.blockSignals(False)
        self._refresh_composition_group_x_levels()
        self._refresh_composition_group_y_levels()

        prev_cond = self.combo_comparison_condition_col.currentText()
        self.combo_comparison_condition_col.blockSignals(True)
        self.combo_comparison_condition_col.clear()
        self.combo_comparison_condition_col.addItems(candidate_cols)
        if prev_cond in candidate_cols:
            self.combo_comparison_condition_col.setCurrentText(prev_cond)
        self.combo_comparison_condition_col.blockSignals(False)

        _refill_list_keep_selection(self.list_comparison_group_cols, candidate_cols)
        _fit_list_widget_height(self.list_comparison_group_cols)

        prev = self.combo_comparison_group_x.currentText()
        self.combo_comparison_group_x.blockSignals(True)
        self.combo_comparison_group_x.clear()
        self.combo_comparison_group_x.addItem("(none)")
        self.combo_comparison_group_x.addItems(candidate_cols)
        self.combo_comparison_group_x.setCurrentText(
            prev if prev in (["(none)"] + candidate_cols) else "(none)"
        )
        self.combo_comparison_group_x.blockSignals(False)

        self._sync_comparison_group_y_text()
        self._refresh_comparison_group_levels()
        self._refresh_comparison_group_x_levels()

    def _on_composition_group_x_changed(self, _text):
        self._refresh_composition_group_x_levels()

    def _on_composition_group_y_changed(self, _text):
        self._refresh_composition_group_y_levels()

    def _refresh_composition_group_x_levels(self):
        col = self.combo_composition_group_x.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._model_adata,
            h5ad_path=self._model_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_composition_x.set_items(levels)

    def _refresh_composition_group_y_levels(self):
        col = self.combo_composition_group_y.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._model_adata,
            h5ad_path=self._model_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_composition_y.set_items(levels)

    def _on_composition_group_x_conditions_toggled(self, checked: bool):
        self.group_selector_composition_x.setVisible(checked)
        if checked:
            self._refresh_composition_group_x_levels()

    def _on_composition_group_y_conditions_toggled(self, checked: bool):
        self.group_selector_composition_y.setVisible(checked)
        if checked:
            self._refresh_composition_group_y_levels()

    def _sync_comparison_group_y_text(self):
        self.line_comparison_group_y.setText(self.combo_comparison_condition_col.currentText())

    def _on_comparison_condition_col_changed(self, _text):
        self._sync_comparison_group_y_text()
        self._refresh_comparison_group_levels()

    def _refresh_comparison_group_levels(self):
        col = self.combo_comparison_condition_col.currentText()
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._model_adata,
            h5ad_path=self._model_adata_path(ct) if ct else None,
        )
        self.group_selector_comparison.set_items(levels)

    def _on_comparison_group_conditions_toggled(self, checked: bool):
        self.group_selector_comparison.setVisible(checked)
        if checked:
            self._refresh_comparison_group_levels()

    def _on_comparison_group_x_changed(self, _text):
        self._refresh_comparison_group_x_levels()

    def _refresh_comparison_group_x_levels(self):
        col = self.combo_comparison_group_x.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._model_adata,
            h5ad_path=self._model_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_comparison_x.set_items(levels)

    def _on_comparison_group_x_conditions_toggled(self, checked: bool):
        self.group_selector_comparison_x.setVisible(checked)
        if checked:
            self._refresh_comparison_group_x_levels()

    def _update_view_buttons(self):
        ct = self._cell_type()
        if not ct:
            for btn in (
                self.btn_view_state, self.btn_view_state_diagnostics, self.btn_view_composition,
                self.btn_view_transition, self.btn_view_condition_comparison,
                self.btn_view_state_feature_heatmap,
                self.btn_view_state_contact_type_comparison, self.btn_view_state_contact_shift,
                self.btn_view_state_killing_report,
            ):
                btn.setEnabled(False)
            return
        self.btn_view_state_feature_heatmap.setEnabled(
            len(self._get_view_candidates("state_feature_heatmap", ct)) > 0
        )
        self.btn_view_state.setEnabled(
            any(p.exists() for _lbl, p in self._state_run_qc_pdfs(ct))
        )
        qc_dir = self._state_diagnostics_qc_dir(ct)
        self.btn_view_state_diagnostics.setEnabled(
            bool(qc_dir and qc_dir.exists() and any(qc_dir.glob("*.pdf")))
        )
        comp = self._report_path(ct, "state_composition_report")
        self.btn_view_composition.setEnabled(bool(comp and comp.exists()))
        trans = self._report_path(ct, "state_transition_report")
        self.btn_view_transition.setEnabled(bool(trans and trans.exists()))
        self.btn_view_condition_comparison.setEnabled(
            len(self._get_view_candidates("state_condition_comparison", ct)) > 0
        )
        self.btn_view_state_contact_type_comparison.setEnabled(
            len(self._get_view_candidates("state_contact_type_comparison", ct)) > 0
        )
        self.btn_view_state_contact_shift.setEnabled(
            len(self._get_view_candidates("state_contact_shift", ct)) > 0
        )
        self.btn_view_state_killing_report.setEnabled(
            len(self._get_view_candidates("state_killing_report", ct)) > 0
        )

    def _update_bp_buttons(self):
        ct = self._cell_type()
        full_path = self._full_adata_path(ct) if ct else None
        model_path = self._model_adata_path(ct) if ct else None
        has_full = bool(full_path and full_path.exists())
        has_model = bool(model_path and model_path.exists())
        self.btn_show_state_bp.setEnabled(has_full or has_model)
        self.btn_export_state_bp.setEnabled(has_full)

    # ── Click handlers ───────────────────────────────────────────────────

    def _cell_type(self) -> str:
        return self._get_cell_type() if self._get_cell_type else ""

    def _sample(self) -> str:
        txt = self.sample_combo.currentText()
        return "" if txt.startswith("—") else txt

    def _log(self, msg: str):
        from behav3d.napari._background_runner import redispatch_to_gui_thread

        if redispatch_to_gui_thread(self._log, msg):
            return
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        self.log_edit.append(formatted)
        print(formatted)

    # ── Open-folder pop-up ─────────────────────────────────────────────
    def _offer_open_results_folder(self, folder: Path, what: str = "State Classification"):
        """Pop a dialog offering to open the results folder in the OS file manager.

        Silently no-ops if ``folder`` does not exist (e.g. analysis failed).
        """
        try:
            if not folder or not Path(folder).exists():
                return
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Information)
            box.setWindowTitle(f"{what} complete")
            box.setText(f"{what} analysis is complete.")
            box.setInformativeText(
                f"Results have been saved to:\n{folder}\n\n"
                "Would you like to open the results folder?"
            )
            btn_open = box.addButton("Open folder", QMessageBox.AcceptRole)
            box.addButton("Close", QMessageBox.RejectRole)
            box.setDefaultButton(btn_open)
            box.exec_()
            if box.clickedButton() is btn_open:
                from qtpy.QtCore import QUrl
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        except Exception as e:
            self._log(f"Could not show results-folder dialog: {e}")

    def _on_run_state(self):
        # Busy check first: don't show validation popups for a run that
        # would be refused anyway.
        if refuse_if_busy(self, "starting state classification"):
            return
        ct = self._cell_type()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        if self._out_dir() and self._state_track_features_csv_path(ct) is None:
            QMessageBox.information(self, "No data yet", "Run Feature Extraction first.")
            return
        self._log(f"▶ Running state classification for '{ct}'…")
        self.run_state_classification()

    def collect_queue_settings(self, ct: str):
        """Save and snapshot the settings for a queued run (GUI thread only).

        Returns ``(ok, settings)``. While the feature list cannot be shown yet,
        the saved or default selection is kept and matched to the columns when
        the step runs.
        """
        if not getattr(self, "_timepoint_checkboxes", {}):
            # No feature file yet: freeze the rest and pick the features at run time.
            params = self._collect_state_params(ct)
            frozen = {k: v for k, v in params.items() if k not in _STATE_FEATURE_KEYS}
            cfg = (getattr(self.metadata_loader, "behav3d_parameters", None) or {}).get(
                "state_classification", {}).get(ct, {})
            return True, {**frozen, "features_pending": True,
                          "feature_choice": _saved_feature_choice(cfg)}
        params = self._collect_state_params(ct)
        if not (params["features"] or params["additional_window_features"]
                or params["binary_features_to_group"]):
            QMessageBox.warning(self, "No features", "Select at least one feature.")
            return False, None
        self._persist_state_cfg(ct)
        return True, params

    def _collect_state_params(self, ct: str) -> dict:
        feats = [f for f, cb in getattr(self, "_timepoint_checkboxes", {}).items() if cb.isChecked()]
        bin_grps = [b for b, cb in getattr(self, "_bingrp_checkboxes", {}).items() if cb.isChecked()]
        log_feats = [f for f, cb in getattr(self, "_logscale_checkboxes", {}).items() if cb.isChecked()]

        # Collect window-feature checkboxes and pass under the correct backend key.
        win_feats = []
        if self.chk_net_disp.isChecked():
            win_feats.append("net_displacement")
        if self.chk_straight.isChecked():
            win_feats.append("straightness")
        if self.chk_msd.isChecked():
            win_feats.append("mean_square_displacement")

        out_dir = self._out_dir()
        lower_cap = self.spin_quant_lo.value()
        upper_cap = self.spin_quant_hi.value()
        return {
            "features": feats,
            "additional_window_features": win_feats if win_feats else None,
            "binary_features_to_group": bin_grps,
            "output_dir": str(out_dir) if out_dir else "",
            "cell_type": ct,
            "log_scale_features": log_feats,
            "window_features_window": self.spin_window_size.value(),
            "feature_smoothing_window": self.spin_hmm_feature_smoothing_window.value(),
            "lower_quantile_cap": lower_cap if lower_cap > 0 else None,
            "upper_quantile_cap": upper_cap if upper_cap < 1.0 else None,
            "n_states": (
                self.spin_hmm_n_states.value()
                if self.combo_hmm_n_states_mode.currentText() == "fixed"
                else "auto"
            ),
            "k_min": self.spin_hmm_k_min.value(),
            "k_max": self.spin_hmm_k_max.value(),
            "start_offset": self.spin_hmm_start_offset.value(),
            "start_offset_fill_mode": self.combo_hmm_start_offset_fill_mode.currentText(),
            "covariance_type": self.combo_hmm_covariance_type.currentText(),
            "n_iter": self.spin_hmm_n_iter.value(),
            "tol": self.spin_hmm_tol.value(),
            "min_covar": self.spin_hmm_min_covar.value(),
            "sticky": self.chk_hmm_sticky.isChecked(),
            "stickiness_kappa": self.spin_hmm_stickiness_kappa.value(),
            "transmat_alpha": self.spin_hmm_transmat_alpha.value(),
            "random_state": self.spin_seed.value(),
        }

    def _persist_state_cfg(self, ct: str):
        params = getattr(self.metadata_loader, "behav3d_parameters", None)
        if not isinstance(params, dict):
            return
        collected = self._collect_state_params(ct)
        collected["selected_features"] = collected.pop("features", collected.get("selected_features", []))
        params.setdefault("state_classification", {})[ct] = collected
        _save_behav3d_params(self.metadata_loader, self._out_dir)

    def _state_run_postprocess(self, ct: str, hmm_model, path, out) -> dict:
        """Worker-side tail of a state-classification run.

        Reloads the freshly written model h5ad (multi-GB for big datasets) and
        pickles the HMM deployment artifact. Both used to run in
        ``_on_state_done`` on the GUI thread, freezing napari. Touches no
        widgets; the caller publishes the returned values on the GUI thread.
        """
        path_exists = bool(path and path.exists())
        loaded = None
        if path_exists:
            try:
                loaded = _read_h5ad_shared(str(path))
            except Exception:
                traceback.print_exc()
        if hmm_model is not None and ct and out:
            from behav3d.analysis.behavior.state.classification import (
                save_hmm_deployment_artifact,
                _resolve_hmm_deployment_artifact_path,
            )
            _art_path = _resolve_hmm_deployment_artifact_path(output_dir=str(out), cell_type=ct)
            try:
                save_hmm_deployment_artifact(
                    output_path=_art_path,
                    model_adata=loaded,
                    hmm_model=hmm_model,
                    verbose=False,
                )
            except Exception:
                pass
        return {"path_exists": path_exists, "model_adata": loaded}

    def _on_state_done(self, result, interactive: bool = True, *, ct: str,
                       preloaded=None, applied=None):
        """GUI-thread completion of a state-classification run for ``ct``.

        ``preloaded`` is the dict from :meth:`_state_run_postprocess` and
        ``applied`` the one from :meth:`_apply_states_full`; both ran on the
        worker. The on-screen model is only replaced when ``ct`` is still the
        selected cell type.
        """
        self._log(f"✅ State classification complete for '{ct}'.")
        if ct == self._cell_type():
            if preloaded is not None and preloaded["path_exists"]:
                self._model_adata = preloaded["model_adata"]
        self._log_states_applied(ct, applied)
        self._refresh_buttons()
        self._update_view_buttons()
        self._update_bp_buttons()
        self._notify_results()
        if interactive:
            diagnostics_pdf = None
            try:
                diagnostics_pdf = result.uns.get("clustering", {}).get("diagnostics_pdf")
            except Exception:
                diagnostics_pdf = None
            if diagnostics_pdf:
                self._offer_open_results_folder(
                    Path(diagnostics_pdf).parent, what="State Classification"
                )

    def run_state_classification(self, interactive=True, extra_callbacks=None,
                                 *, cell_type=None, settings=None):
        """Run clustering and apply the states to the full dataset in one job.

        ``cell_type`` and ``settings`` are the values the Processing Queue froze
        when the step was added; by default both come from the widgets.
        """
        ct = cell_type or self._cell_type()
        if not ct:
            fire_extra_callback(extra_callbacks, "on_failed",
                                "No cell type selected for state classification.")
            return
        if self._bg.is_running():
            fire_extra_callback(extra_callbacks, "on_failed",
                                "BackgroundOperation already running.")
            return

        params = self._collect_state_params(ct) if settings is None else dict(settings)
        pending = bool(params.get("features_pending"))
        features_csv = self._state_track_features_csv_path(ct) if pending else None
        metadata = getattr(self.metadata_loader, "metadata", None)
        if pending and features_csv is None:
            fire_extra_callback(extra_callbacks, "on_failed",
                                f"No feature file found for '{ct}'.")
            return
        if not pending and not (params.get("features") or params.get("additional_window_features")
                                or params.get("binary_features_to_group")):
            # Saving an empty selection would overwrite the stored one.
            message = f"No features are selected for '{ct}' in the State tab."
            self._log(f"❌ {message}")
            fire_extra_callback(extra_callbacks, "on_failed", message)
            return
        if settings is None:
            self._persist_state_cfg(ct)

        # Handed back through this dict and published on the GUI thread in the
        # callback: assigning ``self._hmm_model`` and ``self._hmm_model_cell_type``
        # from the worker let the GUI observe the new model paired with the *old*
        # cell type (two non-atomic writes).
        _out = {}
        _post_path = self._model_adata_path(ct)
        _post_out = self._out_dir()

        def _run(**kw):
            from behav3d.analysis.behavior.state.classification import run_hmm_state_clustering
            run_params = (_features_for_pending_run(params, features_csv, metadata)
                          if pending else params)
            res = run_hmm_state_clustering(**run_params, verbose=True, return_details=True)
            _out["model"] = res["hmm_model"]
            # Heavy follow-up (h5ad reload + artifact pickle) stays off the GUI thread.
            _out["post"] = self._state_run_postprocess(
                ct, res["hmm_model"], _post_path, _post_out,
            )
            model_adata = _out["post"]["model_adata"]
            if model_adata is None:
                model_adata = res["model_adata"]
            # Part of this job, so "done" means the full-dataset file exists.
            try:
                _out["applied"] = self._apply_states_full(
                    ct, model_adata, res["hmm_model"], _post_out,
                )
            except Exception as exc:
                # The clustering itself succeeded, so it is still published.
                traceback.print_exc()
                _out["applied"] = {"skipped": f"⚠ Could not apply states to full dataset: {exc}"}
            return res["model_adata"]

        def _done(result):
            applied = _out.get("applied") or {}
            if ct == self._cell_type():
                self._hmm_model = _out.get("model")
                self._hmm_model_cell_type = ct
            self._on_state_done(
                result, interactive=interactive, ct=ct,
                preloaded=_out.get("post"), applied=applied,
            )
            if applied.get("skipped"):
                fire_extra_callback(extra_callbacks, "on_failed", applied["skipped"])
            else:
                fire_extra_callback(extra_callbacks, "on_done", result)

        def _fail(err):
            self._log(f"❌ State classification failed: {err}")
            fire_extra_callback(extra_callbacks, "on_failed", err)

        self._bg.run(
            fn=_run,
            desc=f"State classification ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_run_state],
            viewer=self.viewer,
            inject_progress=False,
            on_done=guarded(_done, _fail),
            on_failed=_fail,
        )

    def _on_rename_intrinsic(self):
        if warn_if_busy(self, "renaming clusters"):
            return
        ct = self._cell_type()
        if self._model_adata is None:
            QMessageBox.warning(self, "No model", "Run state classification first.")
            return
        path = self._model_adata_path(ct)
        dlg = RenameClusterDialog(
            mode="intrinsic",
            model_adata=self._model_adata,
            adata_path=path,
            parent=self,
            defer_persist=True,
        )
        dlg.clusters_renamed.connect(
            lambda mapping: self._log(f"✅ Intrinsic clusters renamed: {mapping}")
        )
        if dlg.exec_() == QDialog.Accepted:
            self._refresh_buttons()
            self._update_view_buttons()
            _save_renamed_in_background(
                self, dlg, path,
                desc=f"Saving renamed intrinsic clusters ({ct})…",
                buttons=[self.btn_rename_intrinsic, self.btn_rename_full],
                on_saved=lambda: self._apply_to_full_dataset_after_rename(ct),
                key_attr="_model_adata_key",
            )

    def _on_rename_full(self):
        if warn_if_busy(self, "renaming clusters"):
            return
        ct = self._cell_type()
        if self._model_adata is None:
            QMessageBox.warning(self, "No model", "Run state classification first.")
            return
        from behav3d.core.state_columns import resolve_full_state_col

        if resolve_full_state_col(self._model_adata) is None:
            QMessageBox.warning(
                self, "No full clusters",
                "Run intrinsic cluster renaming first (full clusters are created when "
                "intrinsic states are combined with binary groups)."
            )
            return
        path = self._model_adata_path(ct)
        dlg = RenameClusterDialog(
            mode="full",
            model_adata=self._model_adata,
            adata_path=path,
            parent=self,
            defer_persist=True,
        )
        dlg.clusters_renamed.connect(
            lambda mapping: self._log(f"✅ Full behavioral clusters renamed: {mapping}")
        )
        if dlg.exec_() == QDialog.Accepted:
            self._refresh_buttons()
            self._update_view_buttons()
            _save_renamed_in_background(
                self, dlg, path,
                desc=f"Saving renamed full clusters ({ct})…",
                buttons=[self.btn_rename_intrinsic, self.btn_rename_full],
                on_saved=lambda: self._apply_to_full_dataset_after_rename(ct),
                key_attr="_model_adata_key",
            )

    def _apply_states_full(self, ct: str, model_adata, hmm_model, out) -> dict:
        """Worker side: save the artifact and label the full dataset.

        Touches no widgets.
        """
        from behav3d.analysis.behavior.state.classification import (
            save_hmm_deployment_artifact,
            apply_hmm_deployment_artifact_to_full_dataset,
            load_hmm_deployment_artifact,
            _resolve_hmm_deployment_artifact_path,
        )

        artifact_path = _resolve_hmm_deployment_artifact_path(output_dir=str(out), cell_type=ct)
        if hmm_model is None and artifact_path.exists():
            try:
                hmm_model = load_hmm_deployment_artifact(str(artifact_path)).get("model")
            except Exception:
                traceback.print_exc()
        if hmm_model is None:
            return {"skipped": (
                "⚠ Cannot apply states to full dataset: HMM model not in memory and no saved artifact found. "
                "Re-run state clustering to regenerate."
            )}
        try:
            save_hmm_deployment_artifact(
                output_path=artifact_path,
                model_adata=model_adata,
                hmm_model=hmm_model,
                cell_type=ct,
                output_dir=str(out),
                verbose=False,
            )
        except Exception as exc:
            return {"skipped": f"⚠ Could not save updated HMM artifact: {exc}"}
        apply_hmm_deployment_artifact_to_full_dataset(
            output_dir=str(out),
            cell_type=ct,
            hmm_deployment_artifact=artifact_path,
            verbose=True,
        )
        diagnostics_warning = None
        try:
            self._regenerate_state_diagnostics(
                ct, model_adata=model_adata, verbose=True, hmm_model=hmm_model,
            )
        except Exception as exc:
            diagnostics_warning = str(exc)
        return {"diagnostics_warning": diagnostics_warning, "hmm_model": hmm_model}

    def _log_states_applied(self, ct: str, result) -> None:
        """GUI side: report the outcome of :meth:`_apply_states_full`."""
        if not isinstance(result, dict):
            return
        if result.get("skipped"):
            self._log(result["skipped"])
            return
        self._log(f"✅ State labels applied to full dataset for '{ct}'.")
        if result.get("diagnostics_warning"):
            self._log(f"⚠ Could not refresh state diagnostics: {result['diagnostics_warning']}")
        else:
            self._log("✅ State diagnostics refreshed.")

    def _apply_to_full_dataset_after_rename(self, ct: str):
        """Rebuild the pkl artifact with renamed labels and apply it to the full dataset."""
        out = self._out_dir()
        if not out or self._model_adata is None or not ct:
            return
        if self._bg.is_running():
            self._log("⚠ Background job running — skipping auto-apply to full dataset.")
            return

        # Snapshot on the GUI thread. The unpickle of the saved artifact and the
        # re-save can be slow for big models, so they run in the worker.
        cached_model = (
            getattr(self, "_hmm_model", None)
            if getattr(self, "_hmm_model_cell_type", None) == ct
            else None
        )

        # No column/color/order sync needed here: RenameClusterDialog now
        # writes renamed labels, colors and order directly onto the
        # canonical INTRINSIC_STATE_COL/FULL_STATE_COL columns, which
        # self._model_adata already holds.

        self._log(f"▶ Applying state labels to full dataset for '{ct}'…")
        model_adata = self._model_adata

        def _run(**kw):
            return self._apply_states_full(ct, model_adata, cached_model, out)

        def _on_applied(r):
            self._log_states_applied(ct, r)
            if not isinstance(r, dict) or r.get("skipped"):
                return
            # Publish a model loaded from the artifact on the GUI thread
            # (both fields together, never from the worker).
            if (
                r.get("hmm_model") is not None
                and getattr(self, "_hmm_model_cell_type", None) != ct
            ):
                self._hmm_model = r["hmm_model"]
                self._hmm_model_cell_type = ct
            self._update_bp_buttons()
            self._update_view_buttons()

        self._bg.run(
            fn=_run,
            desc=f"Apply states to full dataset ({ct})…",
            progress_row=self.progress_row,
            buttons=[],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_on_applied,
            on_failed=lambda e: self._log(f"❌ Apply to full dataset failed: {e}"),
        )

    def _on_state_diagnostics(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._model_adata):
            QMessageBox.warning(self, "No model", "Run state classification first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        self._log(f"▶ Creating state diagnostics for '{ct}'…")
        load_model = self._data_source(
            self._model_adata, lambda: self._model_adata_path(ct), _read_h5ad_shared)

        def _run(**kw):
            return self._regenerate_state_diagnostics(ct, model_adata=load_model(), verbose=True)

        self._submit(
            fn=_run,
            desc=f"State diagnostics ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_diagnostics],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Diagnostics done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Diagnostics failed: {e}"),
        )

    def _on_state_composition(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        out = self._out_dir()
        self._log(f"▶ Generating state composition report for '{ct}'…")
        time_bin_size = int(self.spin_state_composition_time_bin.value())
        selected_cols = [item.text() for item in self.list_composition_group_cols.selectedItems()]
        group_x = self.combo_composition_group_x.currentText()
        group_x = None if group_x in ("", "(none)") else group_x
        group_y = self.combo_composition_group_y.currentText()
        group_y = None if group_y in ("", "(none)") else group_y
        group_x_levels_map = None
        if self.chk_composition_group_x_conditions.isChecked():
            if not group_x or not self.group_selector_composition_x.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one Group X level into each group, or untick "
                    "\"Group conditions\" under Group in X.",
                )
                return
            left = self.group_selector_composition_x.left_items()
            right = self.group_selector_composition_x.right_items()
            group_x_levels_map = {lvl: "+".join(left) for lvl in left}
            group_x_levels_map.update({lvl: "+".join(right) for lvl in right})
        group_y_levels_map = None
        if self.chk_composition_group_y_conditions.isChecked():
            if not group_y or not self.group_selector_composition_y.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one Group Y level into each group, or untick "
                    "\"Group conditions\" under Group in Y.",
                )
                return
            left = self.group_selector_composition_y.left_items()
            right = self.group_selector_composition_y.right_items()
            group_y_levels_map = {lvl: "+".join(left) for lvl in left}
            group_y_levels_map.update({lvl: "+".join(right) for lvl in right})
        _raw_md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        md_snapshot = _raw_md.copy() if _raw_md is not None else None

        def _run(**kw):
            import anndata as ad
            from behav3d.core.state_columns import (
                FULL_STATE_COL,
                resolve_full_state_col,
            )
            from behav3d.analysis.behavior.state.utils import _resolve_state_paths
            from behav3d.analysis.behavior.state.visualization.plots.state_composition import (
                save_state_composition_report,
            )
            adata = _read_h5ad_shared(str(full_path))
            state_col = resolve_full_state_col(adata) or FULL_STATE_COL

            # Inject known metadata grouping columns from metadata CSV into obs (for
            # existing h5ad files that predate Fix 1 in classification.py).
            if md_snapshot is not None and "sample_name" in md_snapshot.columns:
                _known_meta = ["exp_nr", "well"] + [
                    c for c in md_snapshot.columns if c.endswith("_line_condition")
                ]
                cols_to_inject = [
                    c for c in _known_meta
                    if c in md_snapshot.columns and c not in adata.obs.columns
                ]
                if cols_to_inject:
                    meta_map = (
                        md_snapshot[["sample_name"] + cols_to_inject]
                        .drop_duplicates("sample_name")
                        .set_index("sample_name")
                    )
                    for col in cols_to_inject:
                        adata.obs[col] = (
                            adata.obs["sample_name"]
                            .map(meta_map[col])
                            .astype(str)
                            .fillna("(unknown)")
                        )

            from behav3d.analysis.behavior.state.utils import (
                _get_classification_state_colors,
                _get_classification_state_order,
            )
            composition_dir = _resolve_state_paths(out, ct).state_composition_outdir
            composition_dir.mkdir(parents=True, exist_ok=True)
            return save_state_composition_report(
                adata=adata,
                output_pdf_path=composition_dir / "state_composition_report.pdf",
                output_csv_path=composition_dir / "state_composition_report.csv",
                time_col="position_t",
                state_col=state_col,
                sample_col="sample_name",
                include_pooled_summary=True,
                group_cols=selected_cols,
                group_x=group_x,
                group_y=group_y,
                group_x_levels_map=group_x_levels_map,
                group_y_levels_map=group_y_levels_map,
                state_colors=_get_classification_state_colors(adata, state_col),
                state_order=_get_classification_state_order(adata, state_col),
                time_bin_size=time_bin_size,
                verbose=True,
            )

        self._persist_report_settings(ct, "composition")
        self._submit(
            fn=_run,
            desc=f"State composition report ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_composition],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Composition report done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Composition report failed: {e}"),
        )

    def _on_state_contact_type_comparison(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        contact_cols = [item.text() for item in self.list_state_contact_type_compare_cols.selectedItems()]
        if len(contact_cols) < 2:
            QMessageBox.warning(self, "Missing selection", "Select at least 2 contact columns to compare.")
            return
        csv_path = self._path_now(self._state_track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            QMessageBox.warning(self, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        state_col_choice = self.combo_state_contact_type_state_col.currentText()
        selected_extra_cols = [item.text() for item in self.list_state_contact_group_cols.selectedItems()]
        fold_change = self.chk_state_contact_type_fold_change.isChecked()
        _raw_md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        md_snapshot = _raw_md.copy() if _raw_md is not None else None
        out = self._out_dir()
        self._log(f"▶ Running state contact type comparison for '{ct}'…")

        def _run(**kw):
            import pandas as pd
            import anndata as ad
            from behav3d.analysis.behavior.state.utils import _resolve_state_paths
            from behav3d.analysis.behavior.state.visualization.plots.contact_type_report import (
                save_state_contact_type_comparison,
            )
            adata = _read_h5ad_shared(str(full_path))
            state_col = _resolve_ui_state_col(adata, state_col_choice)
            df_timepoints = pd.read_csv(csv_path or self._state_track_features_csv_path(ct))
            state_dir = _resolve_state_paths(out, ct).state_outdir
            _inject_known_metadata_cols(adata, md_snapshot)
            return save_state_contact_type_comparison(
                adata,
                df_timepoints,
                state_dir,
                contact_cols=contact_cols,
                state_col=state_col,
                extra_group_cols=selected_extra_cols or None,
                fold_change=fold_change,
                verbose=True,
            )

        self._persist_report_settings(ct, "contact_type_comparison")
        self._submit(
            fn=_run,
            desc=f"State contact type comparison ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_contact_type_comparison],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Contact type comparison done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Contact type comparison failed: {e}"),
        )

    def _on_state_killing_report(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        self._refresh_state_killing_source()
        if self._collecting is None and self._state_killing_baseline is None:
            QMessageBox.warning(
                self, "No killing efficiency",
                self._state_killing_error or "Run Active Killing first, then Filtering.",
            )
            return
        override = self.chk_state_killing_override.isChecked()
        window_override = int(self.spin_state_killing_window.value()) if override else None
        threshold_override = float(self.spin_state_killing_threshold.value()) if override else None
        solo_only = self.chk_state_killing_solo.isChecked()
        full_windows_only = self.chk_state_killing_full_windows.isChecked()
        states = [item.text() for item in self.list_state_killing_states.selectedItems()]
        state_col_choice = self.combo_state_killing_state_col.currentText()
        selected_extra_cols = [item.text() for item in self.list_state_killing_group_cols.selectedItems()]
        params = getattr(self.metadata_loader, "behav3d_parameters", None) or {}
        active_killing_cfg = dict(params.get("active_killing") or {})
        preferred_csv = self._path_now(self._state_track_features_csv_path(ct))
        _raw_md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        md_snapshot = _raw_md.copy() if _raw_md is not None else None
        out = self._out_dir()
        self._log(f"▶ Running Killing by State report for '{ct}'…")

        def _run(**kw):
            from behav3d.analysis.behavior.state.killing_by_state import (
                read_killing_table,
                resolve_killing_features_csv,
                resolve_killing_settings,
            )
            from behav3d.analysis.behavior.state.utils import _resolve_state_paths
            from behav3d.analysis.behavior.state.visualization.plots.killing_by_state_report import (
                save_state_killing_report,
            )
            adata = _read_h5ad_shared(str(full_path))
            state_col = _resolve_ui_state_col(adata, state_col_choice)
            df_table = read_killing_table(resolve_killing_features_csv(
                out, ct, preferred_csv or self._state_track_features_csv_path(ct)))
            settings = resolve_killing_settings(
                active_killing_cfg, out, ct, df_table.columns,
                window_override=window_override, threshold_override=threshold_override,
            )
            state_dir = _resolve_state_paths(out, ct).state_outdir
            _inject_known_metadata_cols(adata, md_snapshot)
            return save_state_killing_report(
                adata,
                df_table,
                state_dir,
                output_dir=out,
                cell_type=ct,
                state_col=state_col,
                settings=settings,
                states=states or None,
                solo_only=solo_only,
                full_windows_only=full_windows_only,
                extra_group_cols=selected_extra_cols or None,
                verbose=True,
            )

        self._persist_report_settings(ct, "killing_by_state")
        self._submit(
            fn=_run,
            desc=f"Killing by State report ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_killing_report],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Killing by State report done for '{ct}' ({r['counts']['used']} timepoints used)."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Killing by State report failed: {e}"),
        )

    def _on_state_contact_shift(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        contact_col = self.combo_state_shift_contact_col.currentText()
        if not contact_col:
            QMessageBox.warning(self, "Missing selection", "Select a contact column to analyze.")
            return
        csv_path = self._path_now(self._state_track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            QMessageBox.warning(self, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        min_bout_length = int(self.spin_state_shift_min_bout.value())
        window_mode = self.combo_state_shift_window_mode.currentText().lower()
        fixed_window_length = int(self.spin_state_shift_window_length.value())
        state_col_choice = self.combo_state_shift_state_col.currentText()
        selected_extra_cols = [item.text() for item in self.list_state_contact_group_cols.selectedItems()]
        _raw_md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        md_snapshot = _raw_md.copy() if _raw_md is not None else None
        out = self._out_dir()
        self._log(f"▶ Running state contact-shift analysis for '{ct}'…")

        def _run(**kw):
            import pandas as pd
            import anndata as ad
            from behav3d.analysis.behavior.state.utils import _resolve_state_paths
            from behav3d.analysis.behavior.state.visualization.plots.contact_state_shift_report import (
                save_state_contact_shift_report,
            )
            adata = _read_h5ad_shared(str(full_path))
            state_col = _resolve_ui_state_col(adata, state_col_choice)
            df_timepoints = pd.read_csv(csv_path or self._state_track_features_csv_path(ct))
            state_dir = _resolve_state_paths(out, ct).state_outdir
            _inject_known_metadata_cols(adata, md_snapshot)
            return save_state_contact_shift_report(
                df_timepoints,
                adata,
                state_dir,
                contact_col=contact_col,
                min_bout_length=min_bout_length,
                state_col=state_col,
                window_mode=window_mode,
                fixed_window_length=fixed_window_length,
                extra_group_cols=selected_extra_cols or None,
                verbose=True,
            )

        self._persist_report_settings(ct, "contact_shift")
        self._submit(
            fn=_run,
            desc=f"State contact-shift analysis ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_contact_shift],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Contact state-shift analysis done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Contact state-shift analysis failed: {e}"),
        )

    def _on_state_transition(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        out = self._out_dir()
        self._log(f"▶ Generating state transition report for '{ct}'…")

        min_bout_length = self.spin_state_transition_min_bout.value()
        circular_min_prob_to_draw = self.spin_state_transition_min_prob.value() / 100.0
        circular_emphasis_gamma = self.spin_state_transition_gamma.value()
        circular_label_style = (
            "legend" if self.combo_state_transition_label_style.currentIndex() == 1 else "on_node"
        )
        include_transition_matrix = self.chk_state_transition_include_matrix.isChecked()
        include_circular_diagram = self.chk_state_transition_include_circular.isChecked()
        circular_include_self_transitions = self.chk_state_transition_include_self.isChecked()
        circular_auto_node_order = self.chk_state_transition_auto_order.isChecked()
        circular_custom_node_order = None if circular_auto_node_order else self.transition_node_order.order()
        include_circular_diagram_per_cluster = self.chk_state_transition_include_per_cluster.isChecked()
        include_pathway_trees = self.chk_state_transition_include_pathways.isChecked()
        pathway_length = self.spin_state_transition_pathway_length.value()
        pathway_min_prob = self.spin_state_transition_pathway_min_prob.value() / 100.0
        include_ngram_rankings = self.chk_state_transition_include_ngrams.isChecked()
        include_sankey_pairs = self.chk_state_transition_include_sankey.isChecked()

        def _run(**kw):
            import anndata as ad
            from behav3d.core.state_columns import (
                FULL_STATE_COL,
                resolve_full_state_col,
            )
            from behav3d.analysis.behavior.state.utils import _resolve_state_paths
            from behav3d.analysis.behavior.state.visualization.plots.state_transitions import (
                save_state_transition_report,
            )
            from behav3d.analysis.behavior.state.utils import (
                _get_classification_state_colors,
                _get_classification_state_order,
            )
            adata = _read_h5ad_shared(str(full_path))
            state_col = resolve_full_state_col(adata) or FULL_STATE_COL
            transition_dir = _resolve_state_paths(out, ct).state_transitions_outdir
            transition_dir.mkdir(parents=True, exist_ok=True)
            return save_state_transition_report(
                adata=adata,
                output_dir=transition_dir,
                state_col=state_col,
                time_col="position_t",
                state_colors=_get_classification_state_colors(adata, state_col),
                state_order=_get_classification_state_order(adata, state_col),
                include_transition_matrix=include_transition_matrix,
                include_circular_diagram=include_circular_diagram,
                circular_min_prob_to_draw=circular_min_prob_to_draw,
                circular_emphasis_gamma=circular_emphasis_gamma,
                circular_label_style=circular_label_style,
                circular_include_self_transitions=circular_include_self_transitions,
                circular_auto_node_order=circular_auto_node_order,
                circular_custom_node_order=circular_custom_node_order,
                include_circular_diagram_per_cluster=include_circular_diagram_per_cluster,
                include_pathway_trees=include_pathway_trees,
                pathway_length=pathway_length,
                pathway_min_prob=pathway_min_prob,
                include_ngram_rankings=include_ngram_rankings,
                include_sankey_pairs=include_sankey_pairs,
                min_bout_length=min_bout_length,
                verbose=True,
            )

        self._persist_report_settings(ct, "transition")
        self._submit(
            fn=_run,
            desc=f"State transition report ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_state_transition],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Transition report done for '{ct}'."),
                circular_auto_node_order and self.transition_node_order.set_last_auto_order(
                    r.get("circular_node_order")
                ),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Transition report failed: {e}"),
        )

    def _on_condition_comparison(self):
        ct = self._cell_type()
        if not ct:
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        full_path = self._full_adata_path(ct)
        if not self._file_ready(full_path):
            QMessageBox.warning(self, "No data", "Run state classification first.")
            return
        condition_col = self.combo_comparison_condition_col.currentText()
        group_cols = [item.text() for item in self.list_comparison_group_cols.selectedItems()]
        group_x = self.combo_comparison_group_x.currentText()
        group_x = None if group_x in ("", "(none)") else group_x
        if not condition_col:
            QMessageBox.warning(self, "Missing selection", "Select a condition column to compare.")
            return
        condition_groups = None
        if self.chk_comparison_group_conditions.isChecked():
            if not self.group_selector_comparison.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one condition level into each group, or untick "
                    "\"Group conditions\".",
                )
                return
            left = self.group_selector_comparison.left_items()
            right = self.group_selector_comparison.right_items()
            condition_groups = {lvl: "+".join(left) for lvl in left}
            condition_groups.update({lvl: "+".join(right) for lvl in right})
        group_x_levels_map = None
        if self.chk_comparison_group_x_conditions.isChecked():
            if not group_x or not self.group_selector_comparison_x.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one Group X level into each group, or untick "
                    "\"Group conditions\" under Group in X.",
                )
                return
            left = self.group_selector_comparison_x.left_items()
            right = self.group_selector_comparison_x.right_items()
            group_x_levels_map = {lvl: "+".join(left) for lvl in left}
            group_x_levels_map.update({lvl: "+".join(right) for lvl in right})
        fold_change = self.chk_comparison_fold_change.isChecked()
        out = self._out_dir()
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        self._log(f"▶ Generating condition comparison report for '{ct}'…")

        def _run(**kw):
            import anndata as ad
            from behav3d.core.state_columns import (
                FULL_STATE_COL,
                resolve_full_state_col,
            )
            from behav3d.analysis.behavior.state.utils import (
                _resolve_state_paths,
                _get_classification_state_colors,
                _get_classification_state_order,
            )
            from behav3d.analysis.behavior.state.visualization.plots.state_composition import (
                save_state_condition_comparison_report,
            )
            from behav3d.analysis.behavior.utils import _sanitize_filename_token
            from behav3d.core.utils import minutes_per_frame_from_metadata
            minutes_per_frame, minutes_valid = minutes_per_frame_from_metadata(md)
            adata = _read_h5ad_shared(str(full_path))
            state_col = resolve_full_state_col(adata) or FULL_STATE_COL
            state_paths = _resolve_state_paths(out, ct)
            comp_dir = state_paths.state_composition_outdir / "behavior_proportions"
            comp_dir.mkdir(parents=True, exist_ok=True)
            cond_token = _sanitize_filename_token(condition_col, fallback="condition")
            out_pdf = comp_dir / f"condition_comparison_{cond_token}.pdf"
            return save_state_condition_comparison_report(
                adata=adata,
                output_pdf_path=out_pdf,
                output_csv_path=out_pdf.with_suffix(".csv"),
                state_col=state_col,
                sample_col="sample_name",
                condition_col=condition_col,
                group_cols=group_cols or None,
                group_x=group_x,
                group_x_levels_map=group_x_levels_map,
                condition_groups=condition_groups,
                state_colors=_get_classification_state_colors(adata, state_col),
                state_order=_get_classification_state_order(adata, state_col),
                include_over_time=True,
                minutes_per_frame=minutes_per_frame if minutes_valid else None,
                fold_change=fold_change,
                verbose=True,
            )

        self._persist_report_settings(ct, "condition_comparison")
        self._submit(
            fn=_run,
            desc=f"Condition comparison report ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_condition_comparison],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Condition comparison report done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Condition comparison report failed: {e}"),
        )

    # ── Backprojection ───────────────────────────────────────────────────

    def _on_bp_layer_display_changed(self, event=None):
        self._display_save_timer.start()

    def _persist_bp_viewer_display(self):
        _bp_save_channel_display(self.viewer, self.metadata_loader, self._out_dir)

    def _current_viewer_frame(self) -> int:
        if self.viewer is None:
            return 0
        try:
            return int(self.viewer.dims.current_step[0])
        except Exception:
            return 0

    def _teardown_state_bp_preview(self):
        if self._state_bp_dims_callback is not None and self.viewer is not None:
            try:
                self.viewer.dims.events.current_step.disconnect(self._state_bp_dims_callback)
            except Exception:
                pass
        unregister_preview_dims_listener(self.viewer, self)
        self._state_bp_dims_callback = None
        self._state_bp_preview = None
        if self._track_scrubber_dock is not None:
            try:
                self._track_scrubber_dock.close()
            except Exception:
                pass
        self._track_scrubber_dock = None
        self._track_scrubber = None

    def _connect_state_bp_dims_listener(self):
        if self._state_bp_dims_callback is not None and self.viewer is not None:
            try:
                self.viewer.dims.events.current_step.disconnect(self._state_bp_dims_callback)
            except Exception:
                pass
            unregister_preview_dims_listener(self.viewer, self)
            self._state_bp_dims_callback = None
        if self.viewer is None:
            return

        def _on_step(*_):
            self._refresh_state_bp_layer()
            if self._track_scrubber is not None:
                self._track_scrubber.set_current_time(self._current_viewer_frame())

        try:
            self.viewer.dims.events.current_step.connect(_on_step)
            self._state_bp_dims_callback = _on_step
            register_preview_dims_listener(self.viewer, self, _on_step)
        except Exception:
            self._state_bp_dims_callback = None

    def _refresh_state_bp_layer(self):
        """Recompute the state-class overlay for whichever timepoint napari's
        time slider is currently on. Mirrors the Feature Backprojection tab's
        ``_refresh_feature_layer`` (see ``behav3d.napari._feature_backprojection``)
        so opening the preview never requires writing a full per-sample zarr."""
        from behav3d.analysis.behavior.state.visualization.backprojection import (
            backproject_state_at_timepoint,
        )
        from behav3d.io.images import load_image_timepoint

        preview = self._state_bp_preview
        if preview is None or self.viewer is None:
            return

        t = self._current_viewer_frame()
        try:
            labels_frame = np.asarray(load_image_timepoint(preview["tracked_path"], t))
        except Exception as exc:
            self._log(f"❌ Could not read frame {t}: {exc}")
            return
        if labels_frame.ndim == 4:
            labels_frame = labels_frame[0]

        mapped, _ids_with_value = backproject_state_at_timepoint(
            labels_frame=labels_frame,
            state_code_lookup=preview["code_lookup"],
            time_index=t,
        )

        name = preview["layer_name"]
        try:
            layer = self.viewer.layers[name]
            layer.data = mapped
            layer.refresh()
        except (KeyError, ValueError):
            layer = self.viewer.add_labels(mapped, name=name, opacity=preview["opacity"])
            from behav3d.analysis.behavior.state.visualization.backprojection import (
                _apply_state_code_colors_to_layer,
            )
            _apply_state_code_colors_to_layer(layer, preview.get("code_colors", {}))

    def _on_show_state_bp(self):
        ct = self._cell_type()
        sample = self._sample()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        color_by = self.combo_state_color_by.currentText()
        if color_by == "raw_hmm_state":
            state_path = self._model_adata_path(ct)
            err_hint = "Model adata not found. Run State Clustering first."
        else:
            state_path = self._full_adata_path(ct)
            err_hint = f"State adata not found:\n{state_path}\n\nRun State Clustering first."
        if not state_path or not state_path.exists():
            QMessageBox.warning(self, "No state adata", err_hint)
            return
        opacity = self.spin_state_opacity.value() / 100.0
        if refuse_if_busy(self, "loading the state backprojection", bg=self._bg):
            return
        include_traj = self.chk_show_state_trajectories.isChecked()
        self._log(f"▶ Loading state backprojection for '{ct}' / sample '{sample}'…")

        def _load():
            return self._load_state_bp_data(ct, sample, color_by, state_path, include_traj)

        self._bg.run(
            fn=_load,
            desc=f"Loading state backprojection ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_show_state_bp],
            viewer=self.viewer,
            inject_progress=False,
            indeterminate=True,
            on_done=lambda data: self._apply_state_bp(data, color_by, opacity),
            on_failed=lambda err: self._log(f"❌ Backprojection failed: {err}"),
        )

    def _load_state_bp_data(self, ct, sample, color_by, state_path, include_traj):
        """Worker side of the state backprojection: reads files, no napari objects."""
        import scanpy as sc
        from behav3d.analysis.behavior.state.visualization.backprojection import (
            _resolve_raw_image_path,
            _resolve_tracked_image_path,
            _build_code_map,
            _build_state_code_color_map,
            _add_mapping_dock_widget,
            _build_state_mapping_text,
            _align_labels_to_raw_shape_for_view,
            _validate_required_obs_columns,
            prepare_state_code_lookup,
        )
        from behav3d.analysis.behavior.state.utils import (
            _get_classification_state_colors,
            _get_classification_state_order,
            _normalize_label_color_map,
        )
        from behav3d.analysis.backprojection import filter_track_image_to_ids
        from behav3d.io.images import load_image
        out_dir = self._out_dir()
        if not out_dir:
            raise ValueError("No output directory set.")
        adata = _read_h5ad_shared(str(state_path))
        if include_traj:
            try:
                from behav3d.analysis.behavior.track.visualization.plots.exemplar_coordinate_utils import (
                    ensure_exemplar_coordinate_columns,
                )
                ensure_exemplar_coordinate_columns(
                    adata, output_dir=out_dir, cell_type=ct, require_pixel_for_video=True,
                )
            except Exception as exc:
                self._log(f"⚠️ Could not prepare trajectory positions: {exc}")
        state_col = _resolve_ui_state_col(adata, color_by)
        obs_samples = adata.obs["sample_name"].astype(str)
        sample_name = sample if sample else obs_samples.iloc[0]
        sample_adata = adata[obs_samples == str(sample_name)]
        if sample_adata.n_obs == 0:
            raise ValueError(f"No rows found for sample '{sample_name}' in state adata.")
        _validate_required_obs_columns(sample_adata.obs, required_cols=["TrackID", "position_t", state_col])

        state_order = _get_classification_state_order(sample_adata, state_col)
        code_map = _build_code_map(sample_adata.obs, state_col=state_col, state_order=state_order)
        if len(code_map) == 0:
            raise ValueError(f"'{state_col}' has no non-empty labels for sample '{sample_name}'.")
        state_colors = _normalize_label_color_map(
            code_map.keys(), colors=_get_classification_state_colors(sample_adata, state_col)
        )
        code_colors = _build_state_code_color_map(code_map, state_colors=state_colors)
        label_map = {str(code): str(label) for label, code in code_map.items()}
        state_code_lookup = prepare_state_code_lookup(
            sample_adata.obs, state_col=state_col, code_map=code_map,
        )

        gui_metadata_csv_path = resolve_metadata_csv_path(self.metadata_loader)
        raw_path = _resolve_raw_image_path(
            out_dir, sample_name, verbose=False, metadata_csv_path=gui_metadata_csv_path
        )
        if raw_path is None or not Path(raw_path).exists():
            raise FileNotFoundError(f"Raw image not found for sample '{sample_name}'.")
        tracked_path = _resolve_tracked_image_path(
            out_dir, sample_name, ct, verbose=False, metadata_csv_path=gui_metadata_csv_path
        )
        if tracked_path is None or not Path(tracked_path).exists():
            raise FileNotFoundError(
                f"Tracked image not found for sample '{sample_name}', cell_type '{ct}'."
            )
        raw_img = load_image(raw_path)
        tracked_img = load_image(tracked_path)
        tracked_view = _align_labels_to_raw_shape_for_view(tracked_img, raw_img, "TrackID", verbose=False)
        keep_ids = state_code_lookup["TrackID"].unique()
        tracked_view = filter_track_image_to_ids(tracked_view, keep_ids)

        trajectory_data = None
        if include_traj:
            try:
                from behav3d.analysis.behavior.state.visualization.backprojection import (
                    prepare_state_trajectory_data,
                )
                trajectory_data = prepare_state_trajectory_data(
                    sample_adata.obs, state_col=state_col,
                )
            except Exception as exc:
                self._log(f"⚠️ Could not prepare state trajectories: {exc}")
        return {
            "sample_name": sample_name,
            "raw_img": raw_img,
            "tracked_n_frames": int(tracked_img.shape[0]),
            "tracked_view": tracked_view,
            "tracked_path": Path(tracked_path),
            "state_code_lookup": state_code_lookup,
            "state_col": state_col,
            "code_colors": code_colors,
            "label_map": label_map,
            "trajectory_data": trajectory_data,
        }

    def _apply_state_bp(self, data, color_by, opacity):
        """GUI-thread side: builds the napari layers and docks from ``data``."""
        try:
            from behav3d.analysis.behavior.state.visualization.backprojection import (
                _add_mapping_dock_widget,
                _build_state_mapping_text,
            )
            sample_name = data["sample_name"]
            raw_img = data["raw_img"]
            tracked_view = data["tracked_view"]
            tracked_path = data["tracked_path"]
            state_code_lookup = data["state_code_lookup"]
            state_col = data["state_col"]
            code_colors = data["code_colors"]
            label_map = data["label_map"]
            # Full viewer reset — not just the specific layer names this
            # preview itself uses. Whatever the Visualization tab (raw
            # channels, Segments, Tracked Segments, Tracks) or another
            # backprojection preview (Track Classification, Feature
            # Backprojection) had loaded should not linger under this
            # preview's overlay, and any of their still-connected dims
            # listeners must be dropped before we clear layers so none of
            # them can fire reentrantly mid-clear.
            self._teardown_state_bp_preview()
            stop_dim_playback(self.viewer)
            disconnect_all_preview_dims_listeners(self.viewer)
            clear_viewer_layers(self.viewer)
            saved_channels = (
                getattr(self.metadata_loader, "behav3d_parameters", {})
                .get("viewer_display", {})
                .get("channels", {})
            )
            try:
                md = self.metadata_loader.metadata
                row = md[md["sample_name"] == sample_name].iloc[0]
                dim_order = str(row.get("dimension_order", "TCZYX")).strip() or "TCZYX"
            except Exception:
                dim_order = "TCZYX"
            ch_names = _bp_add_raw_channels(self.viewer, raw_img, sample_name, saved_channels, dim_order)
            for lname in ch_names:
                try:
                    layer = self.viewer.layers[lname]
                    layer.events.contrast_limits.connect(self._on_bp_layer_display_changed)
                    layer.events.colormap.connect(self._on_bp_layer_display_changed)
                except (KeyError, IndexError):
                    pass
            self.viewer.add_labels(tracked_view, name="filtered TrackID", visible=False, opacity=opacity)

            self._state_bp_preview = {
                "tracked_path": Path(tracked_path),
                "code_lookup": state_code_lookup,
                "layer_name": color_by,
                "opacity": opacity,
                "code_colors": code_colors,
            }
            self._refresh_state_bp_layer()
            self._connect_state_bp_dims_listener()

            if data.get("trajectory_data") is not None:
                try:
                    from behav3d.analysis.behavior.track.visualization.backprojection import (
                        add_track_cluster_trajectory_layers,
                    )
                    add_track_cluster_trajectory_layers(
                        self.viewer,
                        trajectory_data=data["trajectory_data"],
                        code_colors=code_colors,
                        label_map=label_map,
                        output_col=state_col,
                        tail_length=data["tracked_n_frames"],
                        blending="opaque",
                        single_layer=True,
                    )
                except Exception as exc:
                    self._log(f"⚠️ Could not add state trajectory layers: {exc}")

            mapping_text = _build_state_mapping_text(label_map, code_colors)
            close_backprojection_legend_docks(self.viewer)
            state_mapping_dock = _add_mapping_dock_widget(
                self.viewer,
                mapping_text=mapping_text,
                label_map=label_map,
                code_colors=code_colors,
                title="State Class Mapping",
            )
            if state_mapping_dock is not None:
                state_mapping_dock.widget()._behav3d_backprojection_legend_dock = True
            self._log("✅ State backprojection loaded (current timepoint; updates as you scrub).")
        except Exception as e:
            traceback.print_exc()
            self._log(f"❌ Backprojection failed: {e}")

    # ── Find a Behavior ──────────────────────────────────────────────────

    def _sequence_state_path(self, ct, color_by):
        """The state file the Find a Behavior search reads, or ``None`` (after a warning)."""
        if color_by == "raw_hmm_state":
            state_path = self._model_adata_path(ct)
            err_hint = "Model adata not found. Run State Clustering first."
        else:
            state_path = self._full_adata_path(ct)
            err_hint = f"State adata not found:\n{state_path}\n\nRun State Clustering first."
        if not state_path or not state_path.exists():
            QMessageBox.warning(self, "No state adata", err_hint)
            return None
        return state_path

    @staticmethod
    def _read_sequence_source(state_path, color_by):
        """Worker side: read the state file and list its state labels."""
        import scanpy as sc  # noqa: F401  (preload; slow first import)
        from behav3d.analysis.behavior.state.visualization.backprojection import (
            _build_code_map,
        )
        from behav3d.analysis.behavior.state.utils import (
            _get_classification_state_order,
        )
        adata = _read_h5ad_shared(str(state_path))
        state_col = _resolve_ui_state_col(adata, color_by)
        state_order = _get_classification_state_order(adata, state_col)
        code_map = _build_code_map(adata.obs, state_col=state_col, state_order=state_order)
        return adata, state_col, list(code_map.keys())

    def _store_sequence_source(self, adata, state_col, color_by, labels):
        """GUI side: keep the loaded file and fill the state picker."""
        self._bp_sequence_adata = adata
        self._bp_sequence_state_col = state_col
        self._bp_sequence_color_by = color_by
        self.combo_bp_sequence_state.clear()
        self.combo_bp_sequence_state.addItems(list(labels))
        self.combo_bp_sequence_state.setEnabled(len(labels) > 0)

    def _on_bp_sequence_load_states(self):
        """Load the state adata for the current `combo_state_color_by`
        choice and populate `combo_bp_sequence_state`. Also warms the cache
        `_on_find_behavior_sequence` reuses, so searching never re-reads the
        h5ad unless the color-by choice has changed since. The read runs in
        the background."""
        ct = self._cell_type()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        color_by = self.combo_state_color_by.currentText()
        state_path = self._sequence_state_path(ct, color_by)
        if state_path is None:
            return
        if refuse_if_busy(self, "loading the states", bg=self._bg):
            return

        def _done(result):
            adata, state_col, labels = result
            self._store_sequence_source(adata, state_col, color_by, labels)
            self._log(f"✅ Loaded {len(labels)} state label(s) for '{state_col}'.")

        self._bg.run(
            fn=lambda: self._read_sequence_source(state_path, color_by),
            desc="Loading states…",
            progress_row=self.progress_row,
            buttons=[self.btn_bp_sequence_load_states],
            viewer=self.viewer,
            inject_progress=False,
            indeterminate=True,
            on_done=_done,
            on_failed=lambda err: self._log(f"❌ Could not load states: {err}"),
        )

    def _on_bp_sequence_add_state(self):
        label = self.combo_bp_sequence_state.currentText()
        if not label:
            return
        if self.chk_bp_sequence_strict.isChecked() and self.list_bp_sequence.count() > 0:
            last = self.list_bp_sequence.item(self.list_bp_sequence.count() - 1).text()
            if last == label:
                QMessageBox.warning(
                    self,
                    "Unmatchable sequence",
                    "Strict mode requires sequence steps to be directly adjacent "
                    "bouts; the same state can never immediately repeat in a "
                    "track's bout-collapsed history, so this sequence could never "
                    "match anything. Uncheck strict mode, or add a different state.",
                )
                return
        self.list_bp_sequence.addItem(label)

    def _on_bp_sequence_move_up(self):
        row = self.list_bp_sequence.currentRow()
        if row > 0:
            item = self.list_bp_sequence.takeItem(row)
            self.list_bp_sequence.insertItem(row - 1, item)
            self.list_bp_sequence.setCurrentRow(row - 1)

    def _on_bp_sequence_move_down(self):
        row = self.list_bp_sequence.currentRow()
        if 0 <= row < self.list_bp_sequence.count() - 1:
            item = self.list_bp_sequence.takeItem(row)
            self.list_bp_sequence.insertItem(row + 1, item)
            self.list_bp_sequence.setCurrentRow(row + 1)

    def _on_bp_sequence_remove_selected(self):
        row = self.list_bp_sequence.currentRow()
        if row >= 0:
            self.list_bp_sequence.takeItem(row)

    def _on_bp_sequence_selection_changed(self):
        # selectedItems() only ever returns QTableWidgetItems, and this table
        # has none (cell widgets replace them) — selectionModel() works at
        # the index level regardless, so table.selectRow(...) (called from
        # _BehaviorMatchRowWidget.mousePressEvent) is reflected correctly.
        self.btn_bp_sequence_visualize.setEnabled(
            self.tbl_bp_sequence_matches.selectionModel().hasSelection()
        )

    def _on_find_behavior_sequence(self):
        ct = self._cell_type()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        target_states = _list_widget_items(self.list_bp_sequence)
        if len(target_states) == 0:
            QMessageBox.warning(self, "No sequence", "Add at least one state to the sequence.")
            return
        color_by = self.combo_state_color_by.currentText()
        cached = (
            self._bp_sequence_adata if self._bp_sequence_color_by == color_by else None
        )
        state_path = None
        if cached is None:
            state_path = self._sequence_state_path(ct, color_by)
            if state_path is None:
                return
        if refuse_if_busy(self, "searching for a behavior", bg=self._bg):
            return
        match_mode = "contiguous" if self.chk_bp_sequence_strict.isChecked() else "subsequence"
        require_start = self.chk_bp_sequence_start.isChecked()
        require_end = self.chk_bp_sequence_end.isChecked()
        state_col_cached = self._bp_sequence_state_col
        min_bout_length = self.spin_bp_sequence_min_bout.value()
        self._log(
            f"🔎 Searching for sequence {target_states!r} "
            f"({match_mode}, min bout {min_bout_length} timepoints)…"
        )

        def _search():
            from behav3d.analysis.behavior.state.sequence_search import (
                count_searchable_tracks,
                find_tracks_matching_state_sequence,
            )
            loaded = None
            if cached is None:
                loaded = self._read_sequence_source(state_path, color_by)
                adata, state_col = loaded[0], loaded[1]
            else:
                adata, state_col = cached, state_col_cached
            results = find_tracks_matching_state_sequence(
                adata,
                target_states=target_states,
                state_col=state_col,
                match_mode=match_mode,
                require_track_start=require_start,
                require_track_end=require_end,
                min_bout_length=min_bout_length,
            )
            return {
                "loaded": loaded,
                "adata": adata,
                "state_col": state_col,
                "results": results,
                "n_total": count_searchable_tracks(adata, state_col=state_col),
                "bars": self._prepare_sequence_bar_data(adata, state_col, results),
            }

        def _done(out):
            if out["loaded"] is not None:
                adata, state_col, labels = out["loaded"]
                self._store_sequence_source(adata, state_col, color_by, labels)
            self._bp_sequence_results = out["results"]
            self._populate_bp_sequence_results_table(out["results"], prepared=out["bars"])
            n_matches, n_total = len(out["results"]), out["n_total"]
            if n_total > 0:
                summary = (
                    f"{n_matches} of {n_total} tracks match "
                    f"({100 * n_matches / n_total:.1f}%)"
                )
            else:
                summary = "No tracks with an assigned state to search."
            self.lbl_bp_sequence_summary.setText(summary)
            self.lbl_bp_sequence_summary.setVisible(True)
            self._log(f"✅ {summary}")

        self._bg.run(
            fn=_search,
            desc="Searching for behavior…",
            progress_row=self.progress_row,
            buttons=[self.btn_bp_sequence_find],
            viewer=self.viewer,
            inject_progress=False,
            indeterminate=True,
            on_done=_done,
            on_failed=lambda err: self._log(f"❌ Behavior sequence search failed: {err}"),
        )

    def _prepare_sequence_bar_data(self, adata, state_col, results):
        """Worker side: the colour map and per-track histories for the result rows."""
        if adata is None or state_col is None or len(results) == 0:
            return {}, {}
        from behav3d.analysis.behavior.track.visualization.plots.exemplar_track_per_cluster import (
            _build_state_color_map,
        )
        from behav3d.analysis.behavior.track.visualization.backprojection import (
            build_track_state_sequence_lookup,
        )
        try:
            _, state_color_map = _build_state_color_map(adata, state_col)
            track_lookup = build_track_state_sequence_lookup(adata, state_col=state_col)
        except Exception as exc:
            self._log(f"⚠️ Could not prepare state bars: {exc}")
            return {}, {}
        return state_color_map, track_lookup

    _SEQUENCE_ROWS_PER_SLICE = 8

    def _populate_bp_sequence_results_table(self, results, prepared=None):
        """Fill the match table. Rows are built a few at a time so a long list
        never freezes the window (each row renders a small matplotlib bar)."""
        table = self.tbl_bp_sequence_matches
        table.setRowCount(0)
        table.setRowCount(len(results))
        self.btn_bp_sequence_visualize.setEnabled(False)
        if prepared is None:
            prepared = self._prepare_sequence_bar_data(
                self._bp_sequence_adata, self._bp_sequence_state_col, results,
            )
        state_color_map, track_lookup = prepared
        state_col = self._bp_sequence_state_col
        generation = getattr(self, "_bp_sequence_fill_generation", 0) + 1
        self._bp_sequence_fill_generation = generation
        rows = list(results.iterrows())

        def _fill(start):
            if generation != self._bp_sequence_fill_generation:
                return  # a newer search replaced this table
            stop = min(start + self._SEQUENCE_ROWS_PER_SLICE, len(rows))
            for row_idx in range(start, stop):
                self._fill_sequence_row(
                    table, row_idx, rows[row_idx][1], state_color_map, track_lookup, state_col,
                )
            if stop < len(rows):
                QTimer.singleShot(0, lambda: _fill(stop))

        _fill(0)

    def _fill_sequence_row(self, table, row_idx, row, state_color_map, track_lookup, state_col):
        sample_name = str(row["sample_name"])
        track_id = int(row["TrackID"])
        start_t, end_t = int(row["start_time"]), int(row["end_time"])
        # start_t/end_t are the matched sequence's own span, not the whole
        # track's — show the track's full length alongside it so it's
        # clear how much of the track the match covers.
        details_text = f"Sample {sample_name} · TrackID {track_id} · match t {start_t}–{end_t}"
        track_df = track_lookup.get((sample_name, str(track_id)))
        if track_df is not None and len(track_df) > 0:
            import pandas as pd
            track_times = pd.to_numeric(track_df["position_t"], errors="coerce").dropna()
            if len(track_times) > 0:
                track_length = int(track_times.max()) - int(track_times.min()) + 1
                details_text += f" · track length {track_length}"
        pixmap = None
        if track_df is not None and len(state_color_map) > 0:
            try:
                pixmap, _xlim = _render_compact_statebar_pixmap(track_df, state_color_map, state_col=state_col)
            except Exception:
                pixmap = None
        table.setCellWidget(
            row_idx, 0,
            _BehaviorMatchRowWidget(table, row_idx, details_text, pixmap),
        )
        table.resizeRowToContents(row_idx)

    def _on_visualize_matched_track(self):
        row_idx = self.tbl_bp_sequence_matches.currentRow()
        if row_idx < 0 or self._bp_sequence_results is None:
            return
        match = self._bp_sequence_results.iloc[row_idx]
        sample_name = str(match["sample_name"])
        track_id = int(match["TrackID"])
        start_time = int(match["start_time"])
        end_time = int(match["end_time"])
        ct = self._cell_type()
        out_dir = self._out_dir()
        if not ct or not out_dir:
            QMessageBox.warning(self, "Missing setup", "Cell type / output directory not set.")
            return
        opacity = self.spin_state_opacity.value() / 100.0
        color_by = self.combo_state_color_by.currentText()
        adata = self._bp_sequence_adata
        state_col = self._bp_sequence_state_col
        if refuse_if_busy(self, "visualizing the matched track", bg=self._bg):
            return
        self._log(f"▶ Visualizing TrackID {track_id} in sample '{sample_name}'…")

        def _load():
            return self._load_matched_track_data(
                adata, state_col, ct, out_dir, sample_name, track_id,
            )

        self._bg.run(
            fn=_load,
            desc=f"Loading TrackID {track_id}…",
            progress_row=self.progress_row,
            buttons=[self.btn_bp_sequence_visualize],
            viewer=self.viewer,
            inject_progress=False,
            indeterminate=True,
            on_done=lambda data: self._apply_matched_track(
                data, color_by, opacity, sample_name, track_id, start_time, end_time,
            ),
            on_failed=lambda err: self._log(f"❌ Could not visualize matched track: {err}"),
        )

    def _load_matched_track_data(self, adata, state_col, ct, out_dir, sample_name, track_id):
        """Worker side of "visualize matched track": reads files, no napari objects."""
        import pandas as pd
        from behav3d.analysis.behavior.state.visualization.backprojection import (
            _resolve_raw_image_path,
            _resolve_tracked_image_path,
            _build_code_map,
            _build_state_code_color_map,
            _add_mapping_dock_widget,
            _build_state_mapping_text,
            _align_labels_to_raw_shape_for_view,
            _validate_required_obs_columns,
            prepare_state_code_lookup,
            prepare_state_trajectory_data,
        )
        # Work on a table-only copy (obs and uns, no measurements): the shared
        # search adata is read by the GUI thread (match table) while this runs,
        # and the coordinate step below adds obs columns.
        adata = adata[:, :0].copy()
        from behav3d.analysis.behavior.state.utils import (
            _get_classification_state_colors,
            _get_classification_state_order,
            _normalize_label_color_map,
        )
        from behav3d.analysis.backprojection import filter_track_image_to_ids
        from behav3d.analysis.behavior.track.visualization.backprojection import (
            add_track_cluster_trajectory_layers,
        )
        from behav3d.io.images import load_image

        try:
            from behav3d.analysis.behavior.track.visualization.plots.exemplar_coordinate_utils import (
                ensure_exemplar_coordinate_columns,
            )
            ensure_exemplar_coordinate_columns(
                adata, output_dir=out_dir, cell_type=ct, require_pixel_for_video=True,
            )
        except Exception as exc:
            self._log(f"⚠️ Could not prepare trajectory positions: {exc}")

        obs_samples = adata.obs["sample_name"].astype(str)
        sample_adata = adata[obs_samples == sample_name]
        if sample_adata.n_obs == 0:
            raise ValueError(f"No rows found for sample '{sample_name}' in state adata.")
        _validate_required_obs_columns(
            sample_adata.obs, required_cols=["TrackID", "position_t", state_col]
        )

        # Legend/colors are built from the whole sample's obs (not the
        # single-track subset below) so they stay consistent with the
        # rest of the UI rather than being whatever states this one
        # track happens to visit.
        state_order = _get_classification_state_order(sample_adata, state_col)
        code_map = _build_code_map(sample_adata.obs, state_col=state_col, state_order=state_order)
        if len(code_map) == 0:
            raise ValueError(f"'{state_col}' has no non-empty labels for sample '{sample_name}'.")
        state_colors = _normalize_label_color_map(
            code_map.keys(), colors=_get_classification_state_colors(sample_adata, state_col)
        )
        code_colors = _build_state_code_color_map(code_map, state_colors=state_colors)
        label_map = {str(code): str(label) for label, code in code_map.items()}

        track_numeric = pd.to_numeric(sample_adata.obs["TrackID"], errors="coerce")
        track_obs = sample_adata.obs[track_numeric == track_id].copy()
        if len(track_obs) == 0:
            raise ValueError(f"TrackID {track_id} not found in sample '{sample_name}'.")
        state_code_lookup = prepare_state_code_lookup(
            track_obs, state_col=state_col, code_map=code_map,
        )

        gui_metadata_csv_path = resolve_metadata_csv_path(self.metadata_loader)
        raw_path = _resolve_raw_image_path(
            out_dir, sample_name, verbose=False, metadata_csv_path=gui_metadata_csv_path
        )
        if raw_path is None or not Path(raw_path).exists():
            raise FileNotFoundError(f"Raw image not found for sample '{sample_name}'.")
        tracked_path = _resolve_tracked_image_path(
            out_dir, sample_name, ct, verbose=False, metadata_csv_path=gui_metadata_csv_path
        )
        if tracked_path is None or not Path(tracked_path).exists():
            raise FileNotFoundError(
                f"Tracked image not found for sample '{sample_name}', cell_type '{ct}'."
            )
        raw_img = load_image(raw_path)
        tracked_img = load_image(tracked_path)
        tracked_view = _align_labels_to_raw_shape_for_view(tracked_img, raw_img, "TrackID", verbose=False)
        tracked_view = filter_track_image_to_ids(tracked_view, [track_id])

        trajectory_data = None
        try:
            trajectory_data = prepare_state_trajectory_data(track_obs, state_col=state_col)
        except Exception as exc:
            self._log(f"⚠️ Could not prepare trajectory: {exc}")
        return {
            "raw_img": raw_img,
            "tracked_n_frames": int(tracked_img.shape[0]),
            "tracked_view": tracked_view,
            "tracked_path": Path(tracked_path),
            "state_code_lookup": state_code_lookup,
            "state_col": state_col,
            "state_colors": state_colors,
            "code_colors": code_colors,
            "label_map": label_map,
            "track_obs": track_obs,
            "trajectory_data": trajectory_data,
        }

    def _apply_matched_track(
        self, data, color_by, opacity, sample_name, track_id, start_time, end_time,
    ):
        """GUI-thread side: builds the napari layers and docks from ``data``."""
        try:
            from behav3d.analysis.behavior.state.visualization.backprojection import (
                _add_mapping_dock_widget,
                _build_state_mapping_text,
            )
            from behav3d.analysis.behavior.track.visualization.backprojection import (
                add_track_cluster_trajectory_layers,
            )
            raw_img = data["raw_img"]
            tracked_view = data["tracked_view"]
            tracked_path = data["tracked_path"]
            state_code_lookup = data["state_code_lookup"]
            state_col = data["state_col"]
            state_colors = data["state_colors"]
            code_colors = data["code_colors"]
            label_map = data["label_map"]
            track_obs = data["track_obs"]
            # Full viewer reset — identical pattern to _on_show_state_bp, so
            # this preview never coexists with a previous whole-sample or
            # feature backprojection preview.
            self._teardown_state_bp_preview()
            stop_dim_playback(self.viewer)
            disconnect_all_preview_dims_listeners(self.viewer)
            clear_viewer_layers(self.viewer)
            saved_channels = (
                getattr(self.metadata_loader, "behav3d_parameters", {})
                .get("viewer_display", {})
                .get("channels", {})
            )
            try:
                md = self.metadata_loader.metadata
                row = md[md["sample_name"] == sample_name].iloc[0]
                dim_order = str(row.get("dimension_order", "TCZYX")).strip() or "TCZYX"
            except Exception:
                dim_order = "TCZYX"
            ch_names = _bp_add_raw_channels(self.viewer, raw_img, sample_name, saved_channels, dim_order)
            for lname in ch_names:
                try:
                    layer = self.viewer.layers[lname]
                    layer.events.contrast_limits.connect(self._on_bp_layer_display_changed)
                    layer.events.colormap.connect(self._on_bp_layer_display_changed)
                except (KeyError, IndexError):
                    pass
            self.viewer.add_labels(tracked_view, name="filtered TrackID", visible=False, opacity=opacity)

            self._state_bp_preview = {
                "tracked_path": Path(tracked_path),
                "code_lookup": state_code_lookup,
                "layer_name": color_by,
                "opacity": opacity,
                "code_colors": code_colors,
            }
            self._refresh_state_bp_layer()
            self._connect_state_bp_dims_listener()

            trajectory_data = data["trajectory_data"]
            add_track_cluster_trajectory_layers(
                self.viewer,
                trajectory_data=trajectory_data,
                code_colors=code_colors,
                label_map=label_map,
                output_col=state_col,
                tail_length=data["tracked_n_frames"],
                blending="opaque",
                single_layer=True,
            )

            # Close stale legend/statebar/scrubber docks once, up front: the new
            # scrubber and legend below share the same cleanup tag, so calling it
            # again in between would remove the scrubber just created.
            close_backprojection_legend_docks(self.viewer)

            try:
                scrub_pixmap, scrub_xlim = _render_compact_statebar_pixmap(
                    track_obs, state_colors, state_col=state_col,
                    figsize=(8.0, 0.5), dpi=120,
                )
                self._track_scrubber = _StateTimelineScrubber(
                    scrub_pixmap, scrub_xlim, on_seek=self._on_track_scrubber_seek,
                )
                scrubber_container = QWidget()
                scrubber_layout = QVBoxLayout(scrubber_container)
                scrubber_layout.setContentsMargins(4, 2, 4, 2)
                scrubber_layout.setSpacing(2)
                scrubber_hint = QLabel("Click anywhere on the bar to jump to that timepoint.")
                scrubber_hint.setStyleSheet("color: #888; font-size: 11px;")
                scrubber_layout.addWidget(scrubber_hint)
                scrubber_layout.addWidget(self._track_scrubber)
                self._track_scrubber_dock = self.viewer.window.add_dock_widget(
                    scrubber_container, area="bottom", name="State timeline",
                )
                # Tag it the same way the state/track mapping legends are
                # tagged (see close_backprojection_legend_docks) so it closes
                # itself on tab navigation instead of lingering below the
                # viewer while the user works on an unrelated tab. Its native
                # title-bar close (x) button already lets the user dismiss it
                # directly, via the same viewer.window.remove_dock_widget
                # path — so both close routes end up destroying the same
                # QDockWidget, and the `destroyed` connection below is the
                # one place that needs to notice either of them and drop our
                # otherwise-stale references to it.
                self._track_scrubber_dock.widget()._behav3d_backprojection_legend_dock = True
                dock_ref = self._track_scrubber_dock
                dock_ref.destroyed.connect(
                    lambda *_a, _dock=dock_ref: self._on_track_scrubber_dock_destroyed(_dock)
                )
                self._track_scrubber.set_current_time(start_time)
            except Exception as exc:
                self._log(f"⚠️ Could not add state timeline scrubber: {exc}")

            mapping_text = _build_state_mapping_text(label_map, code_colors)
            state_mapping_dock = _add_mapping_dock_widget(
                self.viewer,
                mapping_text=mapping_text,
                label_map=label_map,
                code_colors=code_colors,
                title="State Class Mapping",
            )
            if state_mapping_dock is not None:
                state_mapping_dock.widget()._behav3d_backprojection_legend_dock = True

            current_step = list(self.viewer.dims.current_step)
            current_step[0] = int(start_time)
            self.viewer.dims.current_step = tuple(current_step)

            self._log(
                f"✅ Visualizing TrackID {track_id} in '{sample_name}' "
                f"(t={start_time}..{end_time})."
            )
        except Exception as e:
            traceback.print_exc()
            self._log(f"❌ Could not visualize matched track: {e}")

    def _on_track_scrubber_seek(self, t):
        """Called by `_StateTimelineScrubber` on click/drag. Jumps the viewer
        the same way `_on_visualize_matched_track` jumps to a match's start
        time; this fires napari's own `current_step` event, which loops back
        through `_connect_state_bp_dims_listener`'s callback to keep the
        state mask layer and the scrubber's own cursor in sync regardless of
        whether the user dragged this bar or napari's native slider."""
        if self.viewer is None:
            return
        current_step = list(self.viewer.dims.current_step)
        current_step[0] = int(t)
        self.viewer.dims.current_step = tuple(current_step)

    def _on_track_scrubber_dock_destroyed(self, dock):
        """The state-timeline dock was torn down — either the user closed it
        with its own title-bar (x), or `close_backprojection_legend_docks`
        closed it on tab navigation (it's tagged like the legend docks; see
        `_on_visualize_matched_track`). Either way that QDockWidget and its
        `_StateTimelineScrubber` are gone, so drop our references rather than
        leaving `_teardown_state_bp_preview` a stale dock/widget to `.close()`
        next time around, and leaving `_connect_state_bp_dims_listener`'s
        per-frame callback updating a cursor nobody can see.

        Guarded by identity (`dock` is the dock this callback was bound to
        at creation time): `_teardown_state_bp_preview` only hides the old
        dock rather than fully removing it, so a visualize-another-track
        call can leave a stale dock object whose eventual `destroyed` must
        not clear out the new one that replaced it.
        """
        if self._track_scrubber_dock is dock:
            self._track_scrubber_dock = None
            self._track_scrubber = None

    def _on_export_state_bp(self):
        ct = self._cell_type()
        sample = self._sample()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        state_path = self._full_adata_path(ct)
        if not self._file_ready(state_path):
            QMessageBox.warning(self, "No state adata", "Run State Clustering first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        color_by = self.combo_state_color_by.currentText()
        out = self._out_dir()
        logger = ThreadSafeLogger(self._log)
        self._log(f"▶ Exporting state backprojection for '{ct}'…")

        def _run(**kw):
            import scanpy as sc
            from behav3d.core.state_columns import FULL_STATE_COL
            from behav3d.analysis.behavior.state.visualization.backprojection import (
                export_behavioral_state_backprojection_zarrs,
            )
            adata = _read_h5ad_shared(str(state_path))
            state_col = _resolve_ui_state_col(adata, color_by) if color_by else FULL_STATE_COL
            sample_name = sample if sample else None
            export_adata = (
                adata[adata.obs["sample_name"].astype(str) == str(sample_name)]
                if sample_name is not None else adata
            )
            logger("▶ Writing state backprojection zarrs…")
            return export_behavioral_state_backprojection_zarrs(
                adata=export_adata,
                output_dir=out,
                cell_type=ct,
                state_col=state_col,
                enforce_time_coverage=False,
                n_workers=1,
                verbose=True,
            )

        self._submit(
            fn=_run,
            desc=f"Exporting state backprojection ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_export_state_bp, self.btn_show_state_bp],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: _log_backprojection_manifest(self._log, r),
            on_failed=lambda e: self._log(f"❌ Export failed: {e}"),
        )

    # ── View helpers ─────────────────────────────────────────────────────

    def _on_view(self, kind: str, btn: Optional[QPushButton] = None):
        ct = self._cell_type()
        if not ct:
            return
        candidates = self._get_view_candidates(kind, ct)
        existing = [(lbl, p) for lbl, p in candidates if p.exists()]
        if not existing:
            return
        if len(existing) == 1:
            self._open_pdf(existing[0][1])
        else:
            menu = QMenu(self)
            for lbl, path in existing:
                act = menu.addAction(f"👁  {lbl}")
                act.triggered.connect(lambda _=False, _p=path: self._open_pdf(_p))
            if btn is not None:
                menu.exec_(btn.mapToGlobal(btn.rect().bottomLeft()))
            else:
                menu.exec_()

    def _get_view_candidates(self, kind: str, ct: str):
        out = self._out_dir()
        if not out:
            return []
        if kind == "state_qc":
            return self._state_run_qc_pdfs(ct)
        if kind == "state_diagnostics":
            qc_dir = self._state_diagnostics_qc_dir(ct)
            if not qc_dir or not qc_dir.exists():
                return []
            return [(f.stem, f) for f in sorted(qc_dir.glob("*.pdf"))]
        if kind == "state_composition":
            p = self._report_path(ct, "state_composition_report")
            return [(f"Composition report ({ct})", p)] if p else []
        if kind == "state_transition":
            p = self._report_path(ct, "state_transition_report")
            return [(f"Transition report ({ct})", p)] if p else []
        if kind == "state_feature_heatmap":
            heat_dir = out / "analysis" / ct / "behavioral_states" / "state_feature_heatmaps"
            if not heat_dir.exists():
                return []
            return [
                (p.stem.replace("state_feature_heatmap_", "feature heatmap: "), p)
                for p in sorted(heat_dir.glob("state_feature_heatmap_*.pdf"))
            ]
        if kind == "state_condition_comparison":
            comp_dir = out / "analysis" / ct / "behavioral_states" / "state_composition" / "behavior_proportions"
            if not comp_dir.exists():
                return []
            return [
                (p.stem.replace("condition_comparison_", ""), p)
                for p in sorted(comp_dir.glob("condition_comparison_*.pdf"))
            ]
        if kind == "state_contact_type_comparison":
            comp_dir = out / "analysis" / ct / "behavioral_states" / "contact_analysis" / "contact_type_comparison"
            if not comp_dir.exists():
                return []
            return [
                (f.parent.name, f)
                for f in sorted(comp_dir.glob("*/contact_type_comparison.pdf"))
            ]
        if kind == "state_contact_shift":
            contact_dir = out / "analysis" / ct / "behavioral_states" / "contact_analysis" / "contact_state_shift"
            if not contact_dir.exists():
                return []
            return [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("*/contact_state_shift.pdf"))
            ]
        if kind == "state_killing_report":
            pdf = out / "analysis" / ct / "behavioral_states" / "killing_by_state" / "killing_by_state.pdf"
            return [("killing_by_state", pdf)] if pdf.exists() else []
        return []

    def _open_pdf(self, path: Path):
        try:
            panel = self._results_panel()
            dpi = int(panel.spin_dpi.value()) if panel else 150
            reuse = getattr(panel, "chk_reuse", None)
            reuse = reuse.isChecked() if reuse else True
            # Pages are rendered in the background; the layer is added when ready.
            open_pdf_in_napari_async(
                path, dpi=dpi, reuse=reuse,
                on_error=lambda e: self._log(f"Could not open in napari: {e}"),
            )
        except Exception as e:
            traceback.print_exc()
            self._log(f"Could not open in napari: {e}")

    def _results_panel(self):
        node = self.parent()
        while node and not hasattr(node, "results_panel"):
            node = node.parent()
        return getattr(node, "results_panel", None) if node else None

    def _notify_results(self):
        panel = self._results_panel()
        if panel:
            try:
                panel.refresh()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════
# Feature selection for trajectory clustering without behavioral states
# ═══════════════════════════════════════════════════════════════════════════

class TrajectoryFeatureSelector(QWidget):
    """Pick the per-timepoint features (and their preprocessing) for feature-based
    trajectory DTW run directly on the track-features CSV, with no behavioral states.

    Mirrors the State Classification feature selection: category-grouped timepoint
    features, optional window features, binary (0/1) columns, and processing
    (smoothing, percentile caps, log scaling, start offset). ``params()`` returns
    keyword arguments for
    ``behav3d.analysis.behavior.track.trajectory_features.build_trajectory_feature_adata``.
    """

    _WINDOW_FEATURES = ("net_displacement", "straightness", "mean_square_displacement")

    paramsChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timepoint_checkboxes: dict = {}
        self._binary_checkboxes: dict = {}
        self._logscale_checkboxes: dict = {}
        self._pending_cfg: dict = {}
        # Full-tracklet displacement: needs position_x/y/z (see _set_positions_available).
        self._positions_available = True
        self._tracklet_wanted = (True, False)
        self._loaded_key = None
        self._scanning = False
        self._scan_queued = None
        # Column classification of the whole CSV runs here, off the GUI thread.
        self._scan_bg = BackgroundOperation(self, silent=True, notify=True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        lay.addWidget(_make_info_label(
            "Features for trajectory DTW, read directly from the track-features table "
            "(no behavioral states needed). Continuous features are smoothed / capped / "
            "log-scaled as set below, then z-scored; binary columns are standardized and "
            "weighted by 'Binary weight' (Advanced Configuration)."
        ))

        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        tp_tab = QWidget()
        tp_lay = QVBoxLayout(tp_tab)
        tp_lay.setSpacing(2)
        self.timepoint_lay = QVBoxLayout()
        tp_lay.addLayout(self.timepoint_lay)
        tp_lay.addStretch(1)
        self.tabs.addTab(tp_tab, "Timepoint Features")

        win_tab = QWidget()
        win_lay = QVBoxLayout(win_tab)
        win_lay.setSpacing(2)
        win_lay.addWidget(_make_info_label(
            "Short-term trajectory-shape descriptors computed over a rolling window of "
            "consecutive timepoints (needs position_x/y/z)."
        ))
        win_form = QFormLayout()
        self.spin_window_size = QSpinBox()
        self.spin_window_size.setRange(2, 500)
        self.spin_window_size.setValue(5)
        self.spin_window_size.setMaximumWidth(90)
        self.spin_window_size.valueChanged.connect(self.paramsChanged)
        win_form.addRow("Window size (timepoints):", self.spin_window_size)
        win_lay.addLayout(win_form)
        self._window_checkboxes = {}
        for name in self._WINDOW_FEATURES:
            cb = QCheckBox(name)
            cb.stateChanged.connect(self._rebuild_logscale)
            self._window_checkboxes[name] = cb
            win_lay.addWidget(cb)

        win_lay.addWidget(_make_info_label(
            "Full-tracklet descriptors (not windowed): straight-line distance from the "
            "first timepoint of each trajectory unit -- the whole track, or each tracklet "
            "when 'Divide long tracks' is on -- back to that point at every later timepoint."
        ))
        self.chk_tracklet_net_disp = QCheckBox("net_displacement_tracklet")
        self.chk_tracklet_net_disp.setChecked(True)
        self.chk_tracklet_net_disp.stateChanged.connect(self._update_tab_labels)
        win_lay.addWidget(self.chk_tracklet_net_disp)
        self.chk_tracklet_net_disp_sq = QCheckBox("net_displacement_tracklet_squared")
        self.chk_tracklet_net_disp_sq.stateChanged.connect(self._update_tab_labels)
        win_lay.addWidget(self.chk_tracklet_net_disp_sq)

        win_lay.addStretch(1)
        self.tabs.addTab(win_tab, "Window Features")

        bin_tab = QWidget()
        bin_tab_lay = QVBoxLayout(bin_tab)
        bin_tab_lay.setSpacing(2)
        bin_tab_lay.addWidget(_make_info_label(
            "0/1 columns (e.g. contacts) to include in the DTW distance."
        ))
        self.binary_lay = QVBoxLayout()
        bin_tab_lay.addLayout(self.binary_lay)
        bin_tab_lay.addStretch(1)
        self.tabs.addTab(bin_tab, "Binary Features")

        lay.addWidget(self.tabs)

        proc = CollapsibleSection("Feature Processing", expanded=False)
        proc_form = QFormLayout()
        proc_form.setSpacing(3)
        self.spin_smoothing = QSpinBox()
        self.spin_smoothing.setRange(1, 100)
        self.spin_smoothing.setValue(1)
        self.spin_smoothing.setMaximumWidth(90)
        self.spin_smoothing.valueChanged.connect(self.paramsChanged)
        proc_form.addRow("Smooth window (timepoints):", make_help_row(
            self.spin_smoothing, "Feature smoothing window",
            "Number of timepoints over which features are smoothed before finding "
            "states. 1 = no smoothing. The line below shows the same window in real "
            "time."
        ))
        self.spin_quant_lo = QDoubleSpinBox()
        self.spin_quant_lo.setRange(0.0, 0.5)
        self.spin_quant_lo.setSingleStep(0.01)
        self.spin_quant_lo.setValue(0.0)
        self.spin_quant_lo.setMaximumWidth(90)
        self.spin_quant_lo.valueChanged.connect(self.paramsChanged)
        proc_form.addRow("Low percentile cap:", make_help_row(
            self.spin_quant_lo, "Low percentile cap",
            "Clip feature values below this quantile (0 = no clipping)."
        ))
        self.spin_quant_hi = QDoubleSpinBox()
        self.spin_quant_hi.setRange(0.5, 1.0)
        self.spin_quant_hi.setSingleStep(0.01)
        self.spin_quant_hi.setValue(1.0)
        self.spin_quant_hi.setMaximumWidth(90)
        self.spin_quant_hi.valueChanged.connect(self.paramsChanged)
        proc_form.addRow("High percentile cap:", make_help_row(
            self.spin_quant_hi, "High percentile cap",
            "Clip feature values above this quantile (1 = no clipping)."
        ))
        self.spin_start_offset = QSpinBox()
        self.spin_start_offset.setRange(0, 100)
        self.spin_start_offset.setValue(1)
        self.spin_start_offset.setMaximumWidth(90)
        self.spin_start_offset.valueChanged.connect(self.paramsChanged)
        proc_form.addRow("Start offset (timepoints):", make_help_row(
            self.spin_start_offset, "Start offset",
            "Drop each track's first N timepoints. The first frame's motion features "
            "(e.g. speed) are a fabricated 0, so 1 is recommended."
        ))
        proc_holder = QWidget()
        proc_holder.setLayout(proc_form)
        proc.addWidget(proc_holder)
        proc.addWidget(QLabel("Log scaling (log1p) of selected features:"))
        self.logscale_lay = QGridLayout()
        log_holder = QWidget()
        log_holder.setLayout(self.logscale_lay)
        proc.addWidget(log_holder)
        lay.addWidget(proc)

    # ── population ──────────────────────────────────────────────────────
    def populate(self, csv_path, metadata=None, cfg=None):
        """(Re)build the checkboxes from the track-features CSV.

        The header is read here, but the value-based binary / non-numeric column
        classification needs a pass over the whole (multi-GB) CSV, so it runs on
        a background worker (memoized per file version, and shared with the State
        tab's own scan); the checkboxes appear when it finishes."""
        import pandas as pd
        from behav3d.widgets.utils import excluded_non_behavior_columns

        cfg = dict(cfg or {})
        try:
            mtime = Path(csv_path).stat().st_mtime if csv_path and Path(csv_path).exists() else None
        except OSError:
            mtime = None
        key = (str(csv_path), mtime)
        if key == self._loaded_key:
            if cfg:
                self.set_params(cfg)
            return
        self._loaded_key = key
        self._pending_cfg = cfg

        for sub in (self.timepoint_lay, self.binary_lay):
            _clear_layout(sub)
        self._timepoint_checkboxes = {}
        self._binary_checkboxes = {}

        if not csv_path or not Path(csv_path).exists():
            self._set_positions_available(False)
            self.timepoint_lay.addWidget(_make_info_label(
                "<i>No track-features CSV found for this cell type. Run feature extraction first.</i>"
            ))
            self._rebuild_logscale()
            return

        cols = list(pd.read_csv(csv_path, nrows=0).columns)
        self._set_positions_available({"position_x", "position_y", "position_z"} <= set(cols))
        excluded = excluded_non_behavior_columns(cols, metadata=metadata)
        usable = [c for c in cols if c not in excluded]

        self.timepoint_lay.addWidget(_make_info_label("<i>Scanning feature columns…</i>"))
        self.binary_lay.addWidget(_make_info_label("<i>Scanning feature columns…</i>"))
        self._scanning = True

        def _on_scan_done(result):
            if self._loaded_key != key:
                return  # a newer populate() superseded this one and runs its own scan
            self._scanning = False
            for sub in (self.timepoint_lay, self.binary_lay):
                _clear_layout(sub)
            self._build_checkboxes(result["bin_cols"], result["feat_cols"], dict(self._pending_cfg or {}))

        def _on_scan_failed(err):
            if self._loaded_key != key:
                return
            self._scanning = False
            traceback.print_exc()
            for sub in (self.timepoint_lay, self.binary_lay):
                _clear_layout(sub)
            self.timepoint_lay.addWidget(_make_info_label(f"<i>Could not scan feature columns: {err}</i>"))
            self._rebuild_logscale()

        if self._scan_bg.is_running():
            # One scan at a time: re-run for whatever is current once it ends.
            self._scan_queued = (csv_path, metadata, cfg)
            return
        self._start_scan(key, csv_path, usable, _on_scan_done, _on_scan_failed)

    def _start_scan(self, key, csv_path, usable, on_done, on_failed):
        def _finished(result):
            on_done(result)
            self._run_queued_scan()

        def _failed(err):
            on_failed(err)
            self._run_queued_scan()

        self._scan_bg.run(
            fn=_scan_state_feature_columns,
            args=(csv_path, usable),
            desc="Scanning trajectory feature columns…",
            inject_progress=False,
            inject_cancel_check=True,
            on_done=_finished,
            on_failed=_failed,
        )

    def _run_queued_scan(self):
        queued, self._scan_queued = self._scan_queued, None
        if queued is not None:
            csv_path, metadata, cfg = queued
            self._loaded_key = None  # force populate() to rebuild for the latest request
            self.populate(csv_path, metadata=metadata, cfg=cfg)

    def _set_positions_available(self, available: bool):
        """The full-tracklet displacement features are computed from
        position_x/y/z; without them they can't be selected."""
        was_available = self._positions_available
        self._positions_available = bool(available)
        for cb in (self.chk_tracklet_net_disp, self.chk_tracklet_net_disp_sq):
            if not available:
                cb.setChecked(False)
            cb.setEnabled(available)
        if available and not was_available and self.isEnabled():
            # Positions are back (e.g. another cell type): re-apply the wanted ticks.
            self.set_tracklet_features(*self._tracklet_wanted)

    def set_tracklet_features(self, tracklet: bool, tracklet_sq: bool):
        """Tick the full-tracklet displacement features (never without positions)."""
        self._tracklet_wanted = (bool(tracklet), bool(tracklet_sq))
        self.chk_tracklet_net_disp.setChecked(bool(tracklet) and self._positions_available)
        self.chk_tracklet_net_disp_sq.setChecked(bool(tracklet_sq) and self._positions_available)

    def is_populating(self) -> bool:
        """True while the column scan behind the checkboxes is still running."""
        return bool(self._scanning)

    def _build_checkboxes(self, bin_cols, feat_cols, cfg):
        """Create the checkbox groups once the column scan is available."""
        from copy import deepcopy
        from behav3d.widgets.utils import behav3d_calculated_features
        from behav3d.core.utils import expand_column_patterns

        # Image/physical coordinates locate a cell; they don't describe its behavior.
        coord_cols = {"position_x", "position_y", "position_z"}
        feat_cols = [
            c for c in feat_cols
            if c not in coord_cols and not str(c).startswith("pixel_position_")
        ]

        saved = cfg.get("features")
        saved = set(saved) if saved is not None else set(_DEFAULT_TRAJECTORY_FEATURES)
        saved_bin = cfg.get("binary_features")
        saved_bin = set(saved_bin) if saved_bin is not None else set(_DEFAULT_TRAJECTORY_BINARY_FEATURES)

        def _add_group(title, names):
            sec = CollapsibleSection(title, expanded=False)
            content = QWidget()
            grid = QGridLayout(content)
            boxes = []
            for i, f in enumerate(names):
                cb = QCheckBox(f)
                cb.setChecked(f in saved)
                cb.stateChanged.connect(self._rebuild_logscale)
                self._timepoint_checkboxes[f] = cb
                boxes.append(cb)
                grid.addWidget(cb, i // 3, i % 3)
            sec.addWidget(content)

            def _refresh(*_):
                sec.setTitle(f"{title} ({sum(b.isChecked() for b in boxes)}/{len(boxes)} selected)")
            for cb in boxes:
                cb.stateChanged.connect(_refresh)
            _refresh()
            self.timepoint_lay.addWidget(sec)

        matched = set()
        for gname, patterns in deepcopy(behav3d_calculated_features).items():
            vals = []
            for pat in patterns:
                vals.extend(expand_column_patterns(pat, feat_cols))
            names = sorted({v for v in vals if v in feat_cols and v not in matched})
            if names:
                _add_group(gname, names)
                matched.update(names)
        other = sorted(c for c in feat_cols if c not in matched)
        if other:
            _add_group("other", other)

        if not bin_cols:
            self.binary_lay.addWidget(QLabel("<i>No binary columns detected.</i>"))
        for b in bin_cols:
            cb = QCheckBox(b)
            cb.setChecked(b in saved_bin)
            cb.stateChanged.connect(self._update_tab_labels)
            self._binary_checkboxes[b] = cb
            self.binary_lay.addWidget(cb)

        self.set_params(cfg, rebuild_checks=False)
        self._rebuild_logscale()

    def _selected_continuous(self):
        feats = [f for f, cb in self._timepoint_checkboxes.items() if cb.isChecked()]
        return feats + [f for f, cb in self._window_checkboxes.items() if cb.isChecked()]

    def _rebuild_logscale(self, *_):
        # Features already listed keep their current tick; only newly listed ones
        # take the saved / default choice.
        prev_present = set(self._logscale_checkboxes)
        prev = {f for f, cb in self._logscale_checkboxes.items() if cb.isChecked()}
        pending = set(self._pending_cfg.get("log_scale_features", []) or [])
        _clear_layout(self.logscale_lay)
        self._logscale_checkboxes = {}
        selected = self._selected_continuous()
        default_log = set(_DEFAULT_LOG_SCALE_FEATURES) if "log_scale_features" not in self._pending_cfg else set()
        for i, f in enumerate(selected):
            cb = QCheckBox(f)
            cb.setChecked(f in prev if f in prev_present else (f in pending or f in default_log))
            cb.stateChanged.connect(self.paramsChanged)
            self._logscale_checkboxes[f] = cb
            self.logscale_lay.addWidget(cb, i // 3, i % 3)
        self._update_tab_labels()

    def _update_tab_labels(self, *_):
        self.paramsChanged.emit()
        n_tp = sum(cb.isChecked() for cb in self._timepoint_checkboxes.values())
        n_win = (
            sum(cb.isChecked() for cb in self._window_checkboxes.values())
            + int(self.chk_tracklet_net_disp.isChecked())
            + int(self.chk_tracklet_net_disp_sq.isChecked())
        )
        n_bin = sum(cb.isChecked() for cb in self._binary_checkboxes.values())
        self.tabs.setTabText(0, f"Timepoint Features ({n_tp})")
        self.tabs.setTabText(1, f"Window Features ({n_win})")
        self.tabs.setTabText(2, f"Binary Features ({n_bin})")

    # ── params ──────────────────────────────────────────────────────────
    def params(self) -> dict:
        lo = float(self.spin_quant_lo.value())
        hi = float(self.spin_quant_hi.value())
        if self._scanning:
            # The checkboxes don't exist yet; report the saved selection rather
            # than an empty one, so persisting the settings while the column scan
            # is still running can never wipe what was saved.
            pending = self._pending_cfg or {}
            features = list(pending.get("features") or [])
            binary = list(pending.get("binary_features") or [])
            log_scale = list(pending.get("log_scale_features") or [])
        else:
            features = [f for f, cb in self._timepoint_checkboxes.items() if cb.isChecked()]
            binary = [b for b, cb in self._binary_checkboxes.items() if cb.isChecked()]
            log_scale = [f for f, cb in self._logscale_checkboxes.items() if cb.isChecked()]
        return {
            "features": features,
            "binary_features": binary,
            "additional_window_features": [f for f, cb in self._window_checkboxes.items() if cb.isChecked()],
            "window_features_window": int(self.spin_window_size.value()),
            "feature_smoothing_window": int(self.spin_smoothing.value()),
            "lower_quantile_cap": lo if lo > 0 else None,
            "upper_quantile_cap": hi if hi < 1 else None,
            "log_scale_features": log_scale,
            "start_offset": int(self.spin_start_offset.value()),
        }

    def set_params(self, cfg: dict, rebuild_checks: bool = True):
        cfg = dict(cfg or {})
        self._pending_cfg = cfg
        if rebuild_checks:
            if "features" in cfg:
                wanted = set(cfg["features"] or [])
                for f, cb in self._timepoint_checkboxes.items():
                    cb.setChecked(f in wanted)
            if "binary_features" in cfg:
                wanted = set(cfg["binary_features"] or [])
                for f, cb in self._binary_checkboxes.items():
                    cb.setChecked(f in wanted)
        if "additional_window_features" in cfg:
            wanted = set(cfg["additional_window_features"] or [])
            for f, cb in self._window_checkboxes.items():
                cb.setChecked(f in wanted)
        if cfg.get("window_features_window") is not None:
            self.spin_window_size.setValue(int(cfg["window_features_window"]))
        if cfg.get("feature_smoothing_window") is not None:
            self.spin_smoothing.setValue(int(cfg["feature_smoothing_window"]))
        if "lower_quantile_cap" in cfg:
            self.spin_quant_lo.setValue(float(cfg["lower_quantile_cap"] or 0.0))
        if "upper_quantile_cap" in cfg:
            self.spin_quant_hi.setValue(float(cfg["upper_quantile_cap"] or 1.0))
        if cfg.get("start_offset") is not None:
            self.spin_start_offset.setValue(int(cfg["start_offset"]))
        if rebuild_checks:
            self._logscale_checkboxes = {}
            self._rebuild_logscale()


# ═══════════════════════════════════════════════════════════════════════════
# Track Classification sub-tab
# ═══════════════════════════════════════════════════════════════════════════

class TrackClassificationSubTab(ReportJobMixin, _QueueAwareMixin, _ReportSettingsMixin, QWidget):
    """Track clustering (config + rename), classifier training, reports/plots and
    backprojection for DTW-based track trajectory classification."""

    _REPORT_SECTION = "track_reports"
    _REPORT_SETTINGS = {
        "track_composition": {
            "group_x": "combo_track_proportion_group_x",
            "group_x_grouped": "chk_track_proportion_group_x_conditions",
            "group_x_levels": "group_selector_track_proportion_x",
            "group_y": "combo_track_proportion_group_y",
            "group_y_grouped": "chk_track_proportion_group_y_conditions",
            "group_y_levels": "group_selector_track_proportion_y",
            "group_cols": "list_track_proportion_group_cols",
            "time_bin_size": "spin_track_composition_time_bin",
        },
        "feature_heatmap": {
            "scaling": "combo_feature_heatmap_scaling",
            "features": ("_feature_heatmap_picked_items", "_restore_feature_heatmap_picked"),
        },
        "transition": {
            "min_prob_percent": "spin_transanalysis_min_prob",
            "emphasis_gamma": "spin_transanalysis_gamma",
            "label_style": "combo_transanalysis_label_style",
            "include_transition_matrix": "chk_transanalysis_include_matrix",
            "include_circular_diagram": "chk_transanalysis_include_circular",
            "include_self_transitions": "chk_transanalysis_include_self",
            "auto_node_order": "chk_transanalysis_auto_order",
            "node_order": ("_transition_node_order_items", "_restore_transition_node_order"),
            "include_per_cluster": "chk_transanalysis_include_per_cluster",
            "include_window_sankey": "chk_transanalysis_include_window_sankey",
        },
        "condition_comparison": {
            "condition_col": "combo_track_comparison_condition_col",
            "group_conditions": "chk_track_comparison_group_conditions",
            "condition_groups": "group_selector_track_comparison",
            "group_x": "combo_track_comparison_group_x",
            "group_x_grouped": "chk_track_comparison_group_x_conditions",
            "group_x_levels": "group_selector_track_comparison_x",
            "group_cols": "list_track_comparison_group_cols",
            "fold_change": "chk_track_comparison_fold_change",
        },
        "exemplars": {
            "n_per_cluster": "spin_n_per_cluster",
            "overview_statebars": "chk_overview_statebars",
            "backprojection_pdf": "chk_backproj_pdf",
            "backprojection_mp4": "chk_backproj_mp4",
        },
        # Shared by every contact analysis button.
        "contact": {
            "contact_col": "combo_contact_col",
            "min_bout_length": "spin_contact_min_bout",
            "use_target_class": "chk_use_target_class",
            "target_class_source": "combo_target_class_source",
            "target_state_col": "combo_target_state_col",
            "group_x": "combo_contact_group_x",
            "group_x_grouped": "chk_contact_group_x_conditions",
            "group_x_levels": "group_selector_contact_x",
            "group_y": "combo_contact_group_y",
            "group_y_grouped": "chk_contact_group_y_conditions",
            "group_y_levels": "group_selector_contact_y",
            "group_cols": "list_contact_group_cols",
            "fold_change": "chk_contact_condition_fold_change",
        },
        "contact_duration": {
            # Unit before threshold: the unit sets the threshold's range.
            "long_contact_unit": "combo_long_contact_unit",
            "long_contact_threshold": "spin_long_contact_threshold",
            "comparisons_per_page": "spin_duration_comparisons_per_page",
        },
        "contact_type_comparison": {
            "contact_cols": "list_contact_type_compare_cols",
        },
        "contact_overview": {
            "state_col": "combo_contact_shift_state_col",
            "rows_per_page": "spin_track_overview_rows_per_page",
        },
    }

    def __init__(self, viewer=None, metadata_loader=None, cell_type_getter=None,
                 parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self._get_cell_type = cell_type_getter
        self._track_adata = None
        # (path, mtime, size) of the file ``_track_adata`` was read from; lets
        # ``_reload`` keep the loaded copy while the file is unchanged.
        self._track_adata_key = None
        self._track_adata_load_error: Optional[str] = None
        # Longest-track lookup for the Trajectory size cap (see
        # ``_apply_max_trajectory_size``); kept off ``_preload_bg`` so the two
        # don't collide on BackgroundOperation's one-job-at-a-time guard.
        self._maxlen_bg = BackgroundOperation(self, silent=True, notify=True)
        self._max_len_wanted = None
        self._bg = BackgroundOperation(self)
        self._preload_bg = BackgroundOperation(self, silent=True, notify=True)
        self._preload_loader = _LatestOnlyLoader(self._preload_bg)
        # Current-timepoint-only track-cluster backprojection preview (see
        # `_refresh_track_bp_layer`): recomputed on every dims scrub instead
        # of writing a full per-sample zarr up front.
        self._track_bp_preview: Optional[dict] = None
        self._track_bp_dims_callback = None
        # The hand-picked Trajectory Features selection that "Use features used in
        # behavioral state clustering" replaced while ticked
        # (see _on_use_state_features_preset_toggled / _picker_fallback).
        self._picker_before_preset = None

        self._display_save_timer = QTimer(self)
        self._display_save_timer.setSingleShot(True)
        self._display_save_timer.setInterval(1000)
        self._display_save_timer.timeout.connect(self._persist_bp_viewer_display)

        # Queue buttons (wired by _widget.py)
        self.btn_queue_track_cluster = _make_queue_btn()
        self.btn_queue_train_track = _make_queue_btn()
        self.btn_queue_apply_track = _make_queue_btn()

        self._init_ui()

    # ── UI ───────────────────────────────────────────────────────────────

    def _init_ui(self):
        from behav3d.napari._guided import make_back_header
        from behav3d.core.state_columns import (
            FULL_STATE_COL,
            INTRINSIC_STATE_COL,
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Pinned above the stack (outside any scroll area) so it stays visible
        # regardless of how far the plotting page's content scrolls. Only
        # shown while the plotting page (outer page 1) is active.
        self._plotting_header, self._pipeline_title = make_back_header(
            on_back=self._plotting_back, label="‹ Back"
        )
        self._plotting_header.hide()
        outer.addWidget(self._plotting_header)

        # Outer per-subtab stack: page 0 = clustering settings (track clustering,
        # train classifier, backprojection + the "Generate analysis and plots"
        # trigger), page 1 = the fully isolated plotting page, reached only via
        # that trigger. Each page owns its scroll area; the stack must not sit
        # inside a shared one, since a QStackedWidget sizes to its tallest page
        # and would pad the short plotting page with page 0's height (blank
        # space, mid-page scroll).
        self._subtab_stack = QStackedWidget()
        outer.addWidget(self._subtab_stack, stretch=1)

        self._settings_scroll = QScrollArea()
        self._settings_scroll.setWidgetResizable(True)
        self._settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        settings_page = QWidget()
        lay = QVBoxLayout(settings_page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        self._settings_scroll.setWidget(settings_page)
        self._subtab_stack.addWidget(self._settings_scroll)  # outer page 0

        # ── Warning label (prerequisite check) ──────────────────────────
        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(
            "QLabel { background: #3d2200; color: #ffaa44; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; }"
        )
        self.warning_label.hide()
        lay.addWidget(self.warning_label)

        # ── Apply Pretrained Checkbox ────────────────────────────────────
        self.chk_apply_pretrained = QCheckBox("Apply pretrained trajectory classifier")
        self.chk_apply_pretrained.setChecked(False)
        lay.addWidget(self.chk_apply_pretrained)

        # ── Group: Apply Pretrained ──────────────────────────────────────
        self.grp_apply_pretrained = QGroupBox("Apply pretrained trajectory classifier")
        ap_lay = QVBoxLayout(self.grp_apply_pretrained)
        ap_lay.setSpacing(5)

        ap_lay.addWidget(_make_info_label("Load an existing trained classifier (.pkl) and behavioral states file (.h5ad)"
                                           " to classify trajectories without running track clustering, renaming, or"
                                           " classifier training first."))

        self.le_pretrained_clf_path = QLineEdit()
        self.le_pretrained_clf_path.setPlaceholderText("Path to trained classifier .pkl")
        self.btn_browse_pretrained_clf = QPushButton("Browse…")
        ap_lay.addLayout(_make_browse_row(
            self.le_pretrained_clf_path, self.btn_browse_pretrained_clf,
            "Classifier path",
            "Path to the trained Random Forest classifier .pkl file."
        ))

        self.le_pretrained_states_path = QLineEdit()
        self.le_pretrained_states_path.setPlaceholderText("Path to behavioral states .h5ad")
        self.btn_browse_pretrained_states = QPushButton("Browse…")
        ap_lay.addLayout(_make_browse_row(
            self.le_pretrained_states_path, self.btn_browse_pretrained_states,
            "States h5ad path",
            "Path to the behavioral states .h5ad file (output of State Classification). "
            "Auto-fills if State Classification output exists for the selected cell type."
        ))

        self.btn_run_apply_pretrained = QPushButton("▶ Apply Pretrained Classifier")
        _style_primary(self.btn_run_apply_pretrained)
        self.btn_queue_apply_pretrained = _make_queue_btn()
        pretrained_row = QHBoxLayout()
        pretrained_row.addWidget(self.btn_run_apply_pretrained, stretch=1)
        pretrained_row.addWidget(self.btn_queue_apply_pretrained)
        ap_lay.addLayout(pretrained_row)
        self.grp_apply_pretrained.hide()
        lay.addWidget(self.grp_apply_pretrained)

        # ── Group: Track clustering (config + rename) ─────────────────────
        self.grp_track = CollapsibleSection("Track clustering", expanded=True, highlight=True)
        g1 = self.grp_track.contentLayout()
        g1.setSpacing(4)

        # Trajectory clustering method — the top-level choice between the
        # state-based pipelines (DTW/Bouts/state-features, chosen via Basis just
        # below once selected) and feature-based clustering (raw per-timepoint
        # features, picked via the Trajectory Features tabs below). Styled as a
        # standalone highlighted card so it reads as the first decision to make
        # here, not just another form row.
        method_frame = QFrame()
        method_frame.setObjectName("clusteringMethodCard")
        method_frame.setStyleSheet(
            "QFrame#clusteringMethodCard { background: #1b2b3a; "
            "border: 1px solid #3a6ea5; border-radius: 6px; }"
        )
        method_lay = QHBoxLayout(method_frame)
        method_lay.setContentsMargins(8, 6, 8, 6)
        method_label = QLabel("Trajectory clustering method:")
        method_label.setStyleSheet("font-weight: bold; font-size: 12px; color: #ddeeff;")
        method_lay.addWidget(method_label)
        self.combo_clustering_family = QComboBox()
        self.combo_clustering_family.addItem("State-based", "state_based")
        self.combo_clustering_family.addItem("Feature-based", "feature_based")
        self.combo_clustering_family.setStyleSheet("font-weight: bold;")
        method_lay.addWidget(self.combo_clustering_family, stretch=1)
        method_lay.addWidget(HelpButton(
            "Trajectory clustering method",
            "How tracks are grouped into clusters:\n"
            "\n"
            "• State-based: by their sequence of behavioural states. Needs State "
            "Classification first.\n"
            "• Feature-based: by how chosen features (e.g. speed) change over time. "
            "Does not need State Classification."
        ))
        g1.addWidget(method_frame)

        self._state_features_preset_frame = QFrame()
        state_features_preset_lay = QVBoxLayout(self._state_features_preset_frame)
        state_features_preset_lay.setContentsMargins(0, 0, 0, 0)
        self.chk_use_state_features_preset = QCheckBox(
            "Use features used in behavioral state clustering"
        )
        self.chk_use_state_features_preset.setChecked(False)
        state_features_preset_lay.addLayout(_make_chk_help_row(
            self.chk_use_state_features_preset, "Use features used in behavioral state clustering",
            "Reuse the exact continuous and binary features -- and the exact saved "
            "scaling/preprocessing -- the behavioral-state model was built from, "
            "instead of hand-picking and re-scaling features below. Locks the "
            "Trajectory Features selector below. Only shown once State "
            "Classification has been run for this cell type."
        ))
        self.lbl_state_features_preset = QLabel("")
        self.lbl_state_features_preset.setWordWrap(True)
        self.lbl_state_features_preset.setStyleSheet(
            "QLabel { background: #1a2e2e; color: #66ddcc; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; font-family: monospace; }"
        )
        self.lbl_state_features_preset.hide()
        state_features_preset_lay.addWidget(self.lbl_state_features_preset)
        self._state_features_preset_frame.setVisible(False)
        g1.addWidget(self._state_features_preset_frame)

        self._traj_features_section = CollapsibleSection("Trajectory Features", expanded=True)
        self.traj_feature_selector = TrajectoryFeatureSelector()
        self.traj_feature_selector.paramsChanged.connect(self._update_track_config_summary)
        self._traj_features_section.addWidget(self.traj_feature_selector)
        self._traj_features_section.setVisible(False)
        g1.addWidget(self._traj_features_section)

        # Feature-based configuration summary — which features/preprocessing were
        # chosen. Placed directly under Trajectory Features (rather than after the
        # clustering-parameter widgets below, e.g. the State Classification tab's
        # mirrored config_summary_label) so the feature selection is visible at a
        # glance before the clustering parameters that follow it.
        self.traj_config_summary_label = QLabel("")
        self.traj_config_summary_label.setWordWrap(True)
        self.traj_config_summary_label.setStyleSheet(
            "QLabel { background: #1a2e2e; color: #66ddcc; border-radius: 4px; "
            "padding: 8px 10px; font-size: 11px; font-family: monospace; }"
        )
        self.traj_config_summary_label.hide()
        g1.addWidget(self.traj_config_summary_label)

        # Shared: Trajectory size + divide-long-tracks (always visible)
        basic_form = QFormLayout()
        basic_form.setSpacing(3)
        self.spin_traj_size = QSpinBox()
        self.spin_traj_size.setRange(1, 9999)
        self.spin_traj_size.setValue(100)
        self.spin_traj_size.setMaximumWidth(120)
        basic_form.addRow("Trajectory size (timepoints):", make_help_row(
            self.spin_traj_size, "Trajectory size",
            "Number of timepoints to include per track. With the default 'last' trim mode "
            "this keeps each track's final N timepoints (the legacy BEHAV3D option always "
            "keeps the first N); "
            "tracks shorter than this are discarded. "
            "The line below shows the equivalent real time, computed from this sample's "
            "time_interval/time_unit metadata."
        ))
        self.lbl_traj_size_time = _make_timepoint_time_label()
        basic_form.addRow("", self.lbl_traj_size_time)
        self.spin_traj_size.valueChanged.connect(self._update_timepoint_time_labels)
        self.chk_split_long_tracks = QCheckBox("Divide long tracks")
        self.chk_split_long_tracks.setChecked(False)
        basic_form.addRow("", _make_chk_help_row(
            self.chk_split_long_tracks, "Divide long tracks",
            "Split tracks longer than Trajectory size into non-overlapping full-length "
            "analysis windows. Leftover timepoints are discarded. Original TrackID values "
            "are preserved for backprojection."
        ))
        g1.addLayout(basic_form)

        # N clusters — only meaningful for agglomerative clustering (Leiden's cluster
        # count is emergent, set via Leiden resolution instead below), so it lives in
        # its own frame that _apply_clustering_controls_mode hides/shows as a whole row.
        self._n_clusters_frame = QFrame()
        n_clusters_form = QFormLayout(self._n_clusters_frame)
        n_clusters_form.setSpacing(3)
        self.spin_n_clusters = QSpinBox()
        self.spin_n_clusters.setRange(2, 200)
        self.spin_n_clusters.setValue(6)
        self.spin_n_clusters.setMaximumWidth(90)
        n_clusters_form.addRow("N clusters:", make_help_row(
            self.spin_n_clusters, "N clusters",
            "Number of trajectory clusters: the cut of the agglomerative clustering of DTW "
            "distances or bout features, or the K of K-means in the legacy BEHAV3D option."
        ))
        g1.addWidget(self._n_clusters_frame)

        # Trajectory basis + clustering method — the two main choices, kept always
        # visible (not buried in Advanced Configuration) since they each gate a
        # different set of downstream parameter fields. The Basis row only applies
        # to State-based mode; the Method row applies to State-based and the new
        # (non-legacy) Feature-based pipeline, but not legacy Feature-based, which
        # is always KMeans (see _apply_clustering_family_mode).
        self._basis_method_frame = QFrame()
        basis_method_form = QFormLayout(self._basis_method_frame)
        basis_method_form.setSpacing(3)

        self._basis_row = QFrame()
        basis_row_form = QFormLayout(self._basis_row)
        basis_row_form.setContentsMargins(0, 0, 0, 0)
        basis_row_form.setSpacing(3)
        self.combo_trajectory_basis = QComboBox()
        self.combo_trajectory_basis.addItems(["dtw", "bouts"])
        self.combo_trajectory_basis.setMaximumWidth(130)
        basis_row_form.addRow("Basis:", make_help_row(
            self.combo_trajectory_basis, "Trajectory basis",
            "How tracks are compared in State-based clustering:\n"
            "\n"
            "• dtw: compares the order of states over time.\n"
            "• bouts: compares how much time each track spends in each state and how "
            "often it switches."
        ))
        basis_method_form.addRow(self._basis_row)

        self._method_row = QFrame()
        method_row_form = QFormLayout(self._method_row)
        method_row_form.setContentsMargins(0, 0, 0, 0)
        method_row_form.setSpacing(3)
        self.combo_clustering_method = QComboBox()
        self.combo_clustering_method.addItems(["agglomerative", "leiden"])
        self.combo_clustering_method.setMaximumWidth(130)
        method_row_form.addRow("Method:", make_help_row(
            self.combo_clustering_method, "Clustering method",
            "Algorithm used to group tracks from the chosen basis/features above. "
            "'agglomerative' uses a fixed cluster count (N clusters, Linkage below). "
            "'leiden' finds density-based communities instead, so the number of "
            "clusters is emergent (set via Leiden resolution below)."
        ))
        basis_method_form.addRow(self._method_row)
        g1.addWidget(self._basis_method_frame)

        # UMAP parameters (only in legacy Feature-based mode; placed into
        # Advanced Configuration's _legacy_settings_frame below, since this
        # widget must exist before that frame is built)
        self._umap_frame = QFrame()
        umap_form = QFormLayout(self._umap_frame)
        umap_form.setSpacing(3)
        self.spin_umap_neighbors = QSpinBox()
        self.spin_umap_neighbors.setRange(2, 200)
        self.spin_umap_neighbors.setValue(15)
        self.spin_umap_neighbors.setMaximumWidth(90)
        umap_form.addRow("UMAP n_neighbors:", make_help_row(
            self.spin_umap_neighbors, "UMAP n_neighbors",
            "Number of neighbours used to build the UMAP graph. Higher values capture "
            "more global structure."
        ))
        self.spin_umap_min_dist = QDoubleSpinBox()
        self.spin_umap_min_dist.setRange(0.001, 1.0)
        self.spin_umap_min_dist.setSingleStep(0.05)
        self.spin_umap_min_dist.setDecimals(3)
        self.spin_umap_min_dist.setValue(0.1)
        self.spin_umap_min_dist.setMaximumWidth(90)
        umap_form.addRow("UMAP min_dist:", make_help_row(
            self.spin_umap_min_dist, "UMAP min_dist",
            "Minimum distance between points in the UMAP embedding. Smaller values "
            "produce tighter clusters."
        ))

        # Advanced Configuration (hidden in original mode, contains "Use original" checkbox)
        self.adv1 = CollapsibleSection("⚙ Advanced Configuration", expanded=False)

        # Trim mode applies to both bases (DTW and Bouts/proportions both truncate
        # tracks to Trajectory size the same way before clustering), so it stays in a
        # plain shared form rather than a basis-toggled frame. ("Divide long tracks" is
        # shown up in the always-visible basic_form, directly under Trajectory size.)
        trim_form = QFormLayout()
        trim_form.setSpacing(3)
        self.combo_trim = QComboBox()
        self.combo_trim.addItems(["last", "first"])
        self.combo_trim.setMaximumWidth(130)
        trim_form.addRow("Trim mode:", make_help_row(
            self.combo_trim, "Trim mode",
            "How to trim each track to Trajectory size: "
            "'last' keeps each track's final N timepoints (removes leading/early ones); "
            "'first' keeps each track's first N timepoints (removes trailing/late ones). "
            "Ignored by the legacy BEHAV3D option, which always keeps the first N."
        ))
        self.adv1.addLayout(trim_form)

        # Linkage (DTW) and Bouts linkage each get their own self-contained frame —
        # not a shared QFormLayout row — so hiding one via setVisible() also hides its
        # label and help button together instead of leaving them stranded.
        self._dtw_linkage_frame = QFrame()
        dtw_linkage_form = QFormLayout(self._dtw_linkage_frame)
        dtw_linkage_form.setSpacing(3)
        self.combo_linkage = QComboBox()
        self.combo_linkage.addItems(["average", "complete", "single"])
        self.combo_linkage.setMaximumWidth(130)
        dtw_linkage_form.addRow("Linkage:", make_help_row(
            self.combo_linkage, "Linkage",
            "Agglomerative clustering linkage method. 'average' is the most commonly used; "
            "'complete' produces more compact clusters. Used with the State-based dtw basis "
            "and Feature-based, with 'agglomerative' Method."
        ))
        self.adv1.addWidget(self._dtw_linkage_frame)

        self._bouts_linkage_frame = QFrame()
        bouts_linkage_form = QFormLayout(self._bouts_linkage_frame)
        bouts_linkage_form.setSpacing(3)
        self.combo_bouts_linkage = QComboBox()
        self.combo_bouts_linkage.addItems(["ward", "complete", "average", "single"])
        self.combo_bouts_linkage.setMaximumWidth(130)
        bouts_linkage_form.addRow("Bouts linkage:", make_help_row(
            self.combo_bouts_linkage, "Bouts linkage",
            "Agglomerative clustering linkage method for the Bouts/proportions basis. "
            "'ward' (default) minimizes within-cluster variance and is the standard choice "
            "for feature vectors. Only used with the Bouts basis and 'agglomerative' Method."
        ))
        self.adv1.addWidget(self._bouts_linkage_frame)

        self._leiden_frame = QFrame()
        leiden_form = QFormLayout(self._leiden_frame)
        leiden_form.setSpacing(3)
        self.spin_leiden_neighbors = QSpinBox()
        self.spin_leiden_neighbors.setRange(2, 200)
        self.spin_leiden_neighbors.setValue(15)
        self.spin_leiden_neighbors.setMaximumWidth(90)
        leiden_form.addRow("Leiden neighbors:", make_help_row(
            self.spin_leiden_neighbors, "Leiden neighbors",
            "Number of nearest neighbours used to build the graph Leiden clusters on. "
            "Higher values smooth over noise but can merge distinct groups."
        ))
        self.spin_leiden_resolution = QDoubleSpinBox()
        self.spin_leiden_resolution.setRange(0.01, 20.0)
        self.spin_leiden_resolution.setSingleStep(0.1)
        self.spin_leiden_resolution.setDecimals(2)
        self.spin_leiden_resolution.setValue(1.0)
        self.spin_leiden_resolution.setMaximumWidth(90)
        leiden_form.addRow("Leiden resolution:", make_help_row(
            self.spin_leiden_resolution, "Leiden resolution",
            "Controls how many Leiden clusters are found: higher values produce more, "
            "smaller clusters; lower values produce fewer, larger ones."
        ))
        self.adv1.addWidget(self._leiden_frame)

        # Bouts/proportions-only feature toggles (which track-describing features feed
        # the clustering) + PCA + optional exemplar-PDF generation during Run, since the
        # bouts pipeline has no separable "diagnostics only" step like the DTW one does.
        self._bouts_frame = QFrame()
        bouts_form = QFormLayout(self._bouts_frame)
        bouts_form.setSpacing(3)

        self.chk_bouts_use_fractions = QCheckBox("State fractions")
        self.chk_bouts_use_fractions.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_use_fractions, "State fractions",
            "Include each state's fraction of total track time as a clustering feature."
        ))
        self.chk_bouts_use_bout_stats = QCheckBox("Bout stats")
        self.chk_bouts_use_bout_stats.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_use_bout_stats, "Bout stats",
            "Include per-state bout count, mean length, and max length as clustering features."
        ))
        self.chk_bouts_use_transitions = QCheckBox("Transitions")
        self.chk_bouts_use_transitions.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_use_transitions, "Transitions",
            "Include state-to-state transition probabilities as clustering features."
        ))
        self.chk_bouts_use_ngrams = QCheckBox("Bigrams/trigrams")
        self.chk_bouts_use_ngrams.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_use_ngrams, "Bigrams/trigrams",
            "Include state bigram and trigram counts as clustering features."
        ))
        self.chk_bouts_do_pca = QCheckBox("PCA before clustering")
        self.chk_bouts_do_pca.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_do_pca, "PCA before clustering",
            "Reduce the feature matrix with PCA (95% variance retained) before clustering."
        ))
        self.chk_bouts_use_clr = QCheckBox("Log-ratio transform proportions (CLR)")
        self.chk_bouts_use_clr.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_use_clr, "Log-ratio transform proportions (CLR)",
            "State fractions, bout-count shares, and each transition row sum to 1 by "
            "construction (compositional data). CLR opens them up before PCA/clustering so "
            "Euclidean distance doesn't manufacture spurious negative correlations between "
            "states purely from that sum-to-1 constraint."
        ))
        self.chk_bouts_log_bout_length = QCheckBox("Log-transform bout lengths")
        self.chk_bouts_log_bout_length.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_log_bout_length, "Log-transform bout lengths",
            "Bout/pause durations are typically heavy-tailed; log1p compresses that tail so "
            "a few very long bouts don't dominate Euclidean distance."
        ))
        self.chk_bouts_block_scaling = QCheckBox("Balance feature blocks (MFA)")
        self.chk_bouts_block_scaling.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_block_scaling, "Balance feature blocks (MFA)",
            "Fractions/bout-stats/transitions/n-grams have very different column counts. "
            "Without balancing, PCA gives more weight to whichever block simply has more "
            "columns. This divides each block by the leading singular value of its own PCA "
            "(Multiple Factor Analysis) so every block contributes comparable spread."
        ))
        self.chk_bouts_drop_redundant = QCheckBox("Drop redundant/constant features")
        self.chk_bouts_drop_redundant.setChecked(True)
        bouts_form.addRow("", _make_chk_help_row(
            self.chk_bouts_drop_redundant, "Drop redundant/constant features",
            "Drops near-constant features and one of any pair of highly correlated features "
            "(threshold 0.95) before clustering -- catches exact collinearities such as K "
            "fractions that must sum to 1."
        ))
        self.adv1.addWidget(self._bouts_frame)

        # Parallel computation / save-distance-matrix are DTW-distance-matrix-specific
        # (bouts clusters feature vectors directly, no pairwise distance matrix exists),
        # so group them in their own frame for clean hide/show.
        self._dtw_technical_frame = QFrame()
        dtw_technical_lay = QVBoxLayout(self._dtw_technical_frame)
        dtw_technical_lay.setContentsMargins(0, 0, 0, 0)
        dtw_technical_lay.setSpacing(3)

        self.chk_parallel = QCheckBox("Parallel computation")
        self.chk_parallel.setChecked(True)
        dtw_technical_lay.addLayout(_make_chk_help_row(
            self.chk_parallel, "Parallel computation",
            "Use parallel computing for DTW distance matrix calculation. "
            "Faster on multi-core machines."
        ))

        self.chk_save_dist = QCheckBox("Save distance matrix CSV")
        self.chk_save_dist.setChecked(False)
        dtw_technical_lay.addLayout(_make_chk_help_row(
            self.chk_save_dist, "Save distance matrix",
            "Save the full DTW pairwise distance matrix to a CSV file. "
            "Can be large for many tracks."
        ))
        self.adv1.addWidget(self._dtw_technical_frame)

        # Feature-DTW only: Feature-based's DTW pipeline, including when the "Use
        # features used in behavioral state clustering" preset is checked (which
        # reuses the state model's own binary grouping columns) -- how much the
        # binary (contact) columns count relative to the continuous features in
        # the DTW distance.
        self._dtw_features_frame = QFrame()
        dtw_features_form = QFormLayout(self._dtw_features_frame)
        dtw_features_form.setSpacing(3)
        self.spin_binary_weight = QDoubleSpinBox()
        self.spin_binary_weight.setRange(0.0, 10.0)
        self.spin_binary_weight.setSingleStep(0.25)
        self.spin_binary_weight.setDecimals(2)
        self.spin_binary_weight.setValue(1.0)
        self.spin_binary_weight.setMaximumWidth(90)
        dtw_features_form.addRow("Binary weight:", make_help_row(
            self.spin_binary_weight, "Binary weight",
            "Weight of the binary (e.g. contact) columns in the feature DTW distance. "
            "They are standardized like the continuous features, so 1 = each binary column "
            "counts as much as one continuous feature; 0 leaves them out; >1 makes "
            "contacts drive the clustering more."
        ))
        self.adv1.addWidget(self._dtw_features_frame)

        # QC UMAP embedding of the DTW distance matrix. Display only: these never
        # change the distance matrix or the cluster assignments.
        self._dtw_umap_frame = QFrame()
        dtw_umap_form = QFormLayout(self._dtw_umap_frame)
        dtw_umap_form.setSpacing(3)
        self.spin_dtw_umap_neighbors = QSpinBox()
        self.spin_dtw_umap_neighbors.setRange(2, 200)
        self.spin_dtw_umap_neighbors.setValue(15)
        self.spin_dtw_umap_neighbors.setMaximumWidth(90)
        dtw_umap_form.addRow("UMAP n_neighbors:", make_help_row(
            self.spin_dtw_umap_neighbors, "UMAP n_neighbors",
            "Number of neighbouring tracks used to build the UMAP graph. Lower values "
            "(5-10) emphasise local structure and can split apart tight clumps; higher "
            "values capture more global structure. Only affects the UMAP plot, not the clusters."
        ))
        self.spin_dtw_umap_min_dist = QDoubleSpinBox()
        self.spin_dtw_umap_min_dist.setRange(0.0, 3.0)
        self.spin_dtw_umap_min_dist.setSingleStep(0.05)
        self.spin_dtw_umap_min_dist.setDecimals(3)
        self.spin_dtw_umap_min_dist.setValue(0.1)
        self.spin_dtw_umap_min_dist.setMaximumWidth(90)
        dtw_umap_form.addRow("UMAP min_dist:", make_help_row(
            self.spin_dtw_umap_min_dist, "UMAP min_dist",
            "Minimum distance between points in the UMAP embedding. Raise it (0.3-0.8) "
            "if points look too compact; lower it for tighter clusters. Must be <= spread. "
            "Only affects the UMAP plot, not the clusters."
        ))
        self.spin_dtw_umap_spread = QDoubleSpinBox()
        self.spin_dtw_umap_spread.setRange(0.1, 5.0)
        self.spin_dtw_umap_spread.setSingleStep(0.25)
        self.spin_dtw_umap_spread.setDecimals(2)
        self.spin_dtw_umap_spread.setValue(1.0)
        self.spin_dtw_umap_spread.setMaximumWidth(90)
        dtw_umap_form.addRow("UMAP spread:", make_help_row(
            self.spin_dtw_umap_spread, "UMAP spread",
            "How spread out the points are in the UMAP plot. Higher values (1.5-3) "
            "spread them more. Only changes the plot, not the clusters."
        ))
        # UMAP requires min_dist <= spread; keep the controls consistent.
        self.spin_dtw_umap_spread.valueChanged.connect(self.spin_dtw_umap_min_dist.setMaximum)
        self.spin_dtw_umap_min_dist.setMaximum(self.spin_dtw_umap_spread.value())
        self.adv1.addWidget(self._dtw_umap_frame)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 99999)
        self.spin_seed.setValue(123)
        self.spin_seed.setMaximumWidth(90)
        seed_form = QFormLayout()
        seed_form.setSpacing(3)
        seed_form.addRow("Random seed:", make_help_row(
            self.spin_seed, "Random seed",
            "Keeps clustering and UMAP the same each time you run them."
        ))
        self.adv1.addLayout(seed_form)

        # Separator + Feature-based-only settings at the bottom of Advanced
        # Config: shown only when the top-level method dropdown is set to
        # Feature-based. Nested inside: the "run legacy BEHAV3D" toggle itself
        # (an advanced, rarely-used option — the default is the newer
        # DTW+Agglomerative/Leiden pipeline configured above) plus its own
        # exact-settings/UMAP sub-controls.
        self._feature_based_sep = QFrame()
        self._feature_based_sep.setFrameShape(QFrame.HLine)
        self._feature_based_sep.setStyleSheet("color: #444;")
        self._feature_based_sep.setVisible(False)
        self.adv1.addWidget(self._feature_based_sep)

        self._feature_based_frame = QFrame()
        self._feature_based_frame.setVisible(False)
        fb_lay = QVBoxLayout(self._feature_based_frame)
        fb_lay.setContentsMargins(0, 0, 0, 0)
        fb_lay.setSpacing(4)

        self.chk_run_legacy_behav3d = QCheckBox(
            "Advanced: run legacy BEHAV3D algorithm (DTW → UMAP → KMeans)"
        )
        self.chk_run_legacy_behav3d.setChecked(False)
        fb_lay.addLayout(_make_chk_help_row(
            self.chk_run_legacy_behav3d, "Run legacy BEHAV3D algorithm",
            "When unchecked (default), Feature-based clustering runs the newer pipeline: "
            "a DTW distance matrix over the features selected above, clustered directly "
            "via Agglomerative or Leiden (Method, above). When checked, it instead runs "
            "the original BEHAV3D R pipeline's algorithm: DTW distance → UMAP "
            "embedding → KMeans on the UMAP coordinates."
        ))

        self._legacy_settings_frame = QFrame()
        legacy_lay = QVBoxLayout(self._legacy_settings_frame)
        legacy_lay.setContentsMargins(0, 0, 0, 0)
        legacy_lay.setSpacing(4)

        self.chk_use_exact_original_settings = QCheckBox(
            "Use exact original BEHAV3D settings"
        )
        self.chk_use_exact_original_settings.setChecked(True)
        legacy_lay.addLayout(_make_chk_help_row(
            self.chk_use_exact_original_settings, "Use exact original BEHAV3D settings",
            "When checked, reproduces the original BEHAV3D R pipeline exactly: DTW over "
            "mean_square_displacement, speed and mean_dead_dye (quantile-scaled), plus "
            "every detected contact column (min-max scaled). Uncheck to instead use "
            "whichever features are selected in Trajectory Features above."
        ))
        legacy_lay.addWidget(self._umap_frame)
        fb_lay.addWidget(self._legacy_settings_frame)

        self.adv1.addWidget(self._feature_based_frame)

        g1.addWidget(self.adv1)

        # Run button (text changes with mode)
        run_row = QHBoxLayout()
        self.btn_run_track = QPushButton("▶ Run Track Clustering")
        _style_primary(self.btn_run_track)
        run_row.addWidget(self.btn_run_track, stretch=1)
        run_row.addWidget(self.btn_queue_track_cluster)
        g1.addLayout(run_row)

        # ── Rename clusters (same collapsible card as the config above) ───
        self.rename_track_status = QLabel("ℹ Run clustering first to enable renaming.")
        self.rename_track_status.setStyleSheet("color: #999; font-size: 11px;")
        self.rename_track_status.setWordWrap(True)
        g1.addWidget(self.rename_track_status)

        self.btn_rename_track = QPushButton("✏  Rename Track Clusters")
        _style_rename(self.btn_rename_track)
        self.btn_rename_track.setEnabled(False)
        g1.addWidget(self.btn_rename_track)

        lay.addWidget(self.grp_track)

        # ── Train Track Classifier (last step) ───────────────────────────
        self.grp3 = CollapsibleSection("Train track classifier", expanded=False)
        self.grp3._toggle.setStyleSheet(
            "QToolButton { border: 2px solid #28a745; border-radius: 5px; font-weight: bold; "
            "color: #28a745; font-size: 12px; background-color: rgba(40, 167, 69, 0.06); "
            "padding: 4px 8px; text-align: left; }"
            "QToolButton:hover { background-color: rgba(40, 167, 69, 0.12); }"
            "QToolButton:checked { border-bottom-left-radius: 0px; border-bottom-right-radius: 0px; }"
        )
        self.grp3._content.setStyleSheet(
            "QFrame { border: 2px solid #28a745; border-top: none; "
            "border-bottom-left-radius: 5px; border-bottom-right-radius: 5px; "
            "background-color: rgba(40, 167, 69, 0.06); padding: 4px; }"
        )
        g3 = self.grp3.contentLayout()
        g3.setSpacing(6)

        # Sub-section A: Train RF Classifier
        grp_train_rf = QGroupBox("Train RF Classifier on Named Clusters")
        g_train_rf = QVBoxLayout(grp_train_rf)
        g_train_rf.setSpacing(4)

        rf_form = QFormLayout()
        rf_form.setSpacing(3)

        self.spin_track_n_est = QSpinBox()
        self.spin_track_n_est.setRange(10, 2000)
        self.spin_track_n_est.setValue(300)
        self.spin_track_n_est.setMaximumWidth(90)
        rf_form.addRow("Number of trees:", make_help_row(
            self.spin_track_n_est, "Number of trees",
            "Number of decision trees in the Random Forest classifier. "
            "More trees = more stable predictions but slower training. Default: 300."
        ))

        self.spin_track_max_depth = QSpinBox()
        self.spin_track_max_depth.setRange(0, 100)
        self.spin_track_max_depth.setValue(0)
        self.spin_track_max_depth.setSpecialValueText("Unlimited (0)")
        self.spin_track_max_depth.setMaximumWidth(130)
        rf_form.addRow("Max depth:", make_help_row(
            self.spin_track_max_depth, "Max tree depth",
            "Maximum depth of each decision tree (0 = unlimited). Deeper trees fit more "
            "complex patterns but may overfit on small datasets."
        ))

        self.spin_track_test_pct = QDoubleSpinBox()
        self.spin_track_test_pct.setRange(0.0, 50.0)
        self.spin_track_test_pct.setSingleStep(5.0)
        self.spin_track_test_pct.setDecimals(1)
        self.spin_track_test_pct.setValue(20.0)
        self.spin_track_test_pct.setSuffix(" %")
        self.spin_track_test_pct.setMaximumWidth(110)
        rf_form.addRow("Test holdout %:", make_help_row(
            self.spin_track_test_pct, "Test holdout %",
            "Percentage of data held out for classifier validation (0 = OOB-only mode, "
            "no holdout). Typical value: 20%."
        ))
        g_train_rf.addLayout(rf_form)

        # Advanced RF parameters
        adv3 = CollapsibleSection("⚙ Advanced Parameters", expanded=False)
        adv3_form = QFormLayout()
        adv3_form.setSpacing(3)

        self.spin_track_min_leaf = QSpinBox()
        self.spin_track_min_leaf.setRange(1, 100)
        self.spin_track_min_leaf.setValue(2)
        self.spin_track_min_leaf.setMaximumWidth(90)
        adv3_form.addRow("Min samples leaf:", make_help_row(
            self.spin_track_min_leaf, "Min samples leaf",
            "Minimum number of samples required to be at a leaf node. Higher values "
            "regularise the tree."
        ))

        self.spin_track_min_split = QSpinBox()
        self.spin_track_min_split.setRange(2, 100)
        self.spin_track_min_split.setValue(2)
        self.spin_track_min_split.setMaximumWidth(90)
        adv3_form.addRow("Min samples split:", make_help_row(
            self.spin_track_min_split, "Min samples split",
            "Minimum number of samples required to split an internal node."
        ))

        self.combo_track_max_features = QComboBox()
        self.combo_track_max_features.addItems(["sqrt", "log2"])
        self.combo_track_max_features.setMaximumWidth(100)
        adv3_form.addRow("Max features:", make_help_row(
            self.combo_track_max_features, "Max features",
            "Number of features considered when looking for the best split: "
            "'sqrt' (recommended) or 'log2'."
        ))

        self.spin_track_n_jobs = QSpinBox()
        self.spin_track_n_jobs.setRange(-1, 64)
        self.spin_track_n_jobs.setValue(-1)
        self.spin_track_n_jobs.setSpecialValueText("All cores (-1)")
        self.spin_track_n_jobs.setMaximumWidth(130)
        adv3_form.addRow("n_jobs:", make_help_row(
            self.spin_track_n_jobs, "n_jobs",
            "Number of parallel jobs for fitting trees (-1 = use all available CPU cores)."
        ))
        adv3.addLayout(adv3_form)
        g_train_rf.addWidget(adv3)

        train_rf_run_row = QHBoxLayout()
        self.btn_train_track = QPushButton("▶ Train RF Classifier")
        _style_primary(self.btn_train_track)
        self.btn_train_track.setEnabled(False)
        train_rf_run_row.addWidget(self.btn_train_track, stretch=1)
        train_rf_run_row.addWidget(self.btn_queue_train_track)
        g_train_rf.addLayout(train_rf_run_row)
        g3.addWidget(grp_train_rf)

        # Sub-section B: Apply Classifier to New Data
        grp_apply_clf = QGroupBox("Apply Classifier to New Data")
        g_apply_clf = QVBoxLayout(grp_apply_clf)
        g_apply_clf.setSpacing(4)

        self.le_apply_clf_path = QLineEdit()
        self.le_apply_clf_path.setPlaceholderText("Path to trained classifier .pkl (auto-fills after training)")
        self.btn_browse_apply_clf = QPushButton("Browse…")
        g_apply_clf.addLayout(_make_browse_row(
            self.le_apply_clf_path, self.btn_browse_apply_clf,
            "Classifier path",
            "Path to a trained Random Forest track classifier .pkl. "
            "Auto-fills after training or when the expected output file exists on disk."
        ))

        self.le_apply_states_path = QLineEdit()
        self.le_apply_states_path.setPlaceholderText("Path to behavioral states .h5ad (auto-fills from State Classification)")
        self.btn_browse_apply_states = QPushButton("Browse…")
        g_apply_clf.addLayout(_make_browse_row(
            self.le_apply_states_path, self.btn_browse_apply_states,
            "States h5ad path",
            "Path to the behavioral states .h5ad file produced by State Classification. "
            "Auto-fills when the expected file exists for the selected cell type."
        ))

        apply_clf_run_row = QHBoxLayout()
        self.btn_apply_track = QPushButton("▶ Apply Classifier")
        _style_secondary(self.btn_apply_track)
        self.btn_apply_track.setEnabled(False)
        apply_clf_run_row.addWidget(self.btn_apply_track, stretch=1)
        apply_clf_run_row.addWidget(self.btn_queue_apply_track)
        g_apply_clf.addLayout(apply_clf_run_row)
        g3.addWidget(grp_apply_clf)

        # ── Step 3: Reports & Plots (built directly into per-pipeline group boxes) ──
        self.grp_diag = QGroupBox("Diagnostic")
        g_diag = QVBoxLayout(self.grp_diag)
        g_diag.setSpacing(4)
        g_diag.addWidget(_make_info_label(
            "Runs quality-control diagnostics on the trajectory clustering "
            "(UMAP, cluster-size and distance plots)."
        ))
        # The same three UMAP settings as in Advanced Configuration, shown next to
        # the buttons that use them. Each pair is kept in step (see _link_spinboxes).
        self._diag_umap_frame = QFrame()
        diag_umap_form = QFormLayout(self._diag_umap_frame)
        diag_umap_form.setSpacing(3)
        diag_umap_form.setContentsMargins(0, 0, 0, 0)
        self.spin_diag_umap_neighbors = QSpinBox()
        self.spin_diag_umap_neighbors.setRange(2, 200)
        self.spin_diag_umap_neighbors.setValue(self.spin_dtw_umap_neighbors.value())
        self.spin_diag_umap_neighbors.setMaximumWidth(90)
        diag_umap_form.addRow("UMAP n_neighbors:", make_help_row(
            self.spin_diag_umap_neighbors, "UMAP n_neighbors",
            "How many nearby tracks each point looks at. Lower shows small groups, "
            "higher shows the big picture."
        ))
        self.spin_diag_umap_min_dist = QDoubleSpinBox()
        self.spin_diag_umap_min_dist.setRange(0.0, 3.0)
        self.spin_diag_umap_min_dist.setSingleStep(0.05)
        self.spin_diag_umap_min_dist.setDecimals(3)
        self.spin_diag_umap_min_dist.setValue(self.spin_dtw_umap_min_dist.value())
        self.spin_diag_umap_min_dist.setMaximumWidth(90)
        diag_umap_form.addRow("UMAP min_dist:", make_help_row(
            self.spin_diag_umap_min_dist, "UMAP min_dist",
            "How close points may sit. Higher spreads them out. Cannot be above spread."
        ))
        self.spin_diag_umap_spread = QDoubleSpinBox()
        self.spin_diag_umap_spread.setRange(0.1, 5.0)
        self.spin_diag_umap_spread.setSingleStep(0.25)
        self.spin_diag_umap_spread.setDecimals(2)
        self.spin_diag_umap_spread.setValue(self.spin_dtw_umap_spread.value())
        self.spin_diag_umap_spread.setMaximumWidth(90)
        diag_umap_form.addRow("UMAP spread:", make_help_row(
            self.spin_diag_umap_spread, "UMAP spread",
            "How far apart the dots are overall."
        ))
        self.spin_diag_umap_spread.valueChanged.connect(self.spin_diag_umap_min_dist.setMaximum)
        self.spin_diag_umap_min_dist.setMaximum(self.spin_diag_umap_spread.value())
        for canonical, mirror in (
            (self.spin_dtw_umap_neighbors, self.spin_diag_umap_neighbors),
            (self.spin_dtw_umap_spread, self.spin_diag_umap_spread),
            (self.spin_dtw_umap_min_dist, self.spin_diag_umap_min_dist),
        ):
            _link_spinboxes(canonical, mirror)
        g_diag.addWidget(self._diag_umap_frame)
        # The original method uses UMAP to form its clusters, so it cannot be
        # redrawn here without re-running; say where to change it instead.
        self._diag_umap_legacy_note = _make_info_label(
            "In this method UMAP also decides the clusters. Change the UMAP settings in "
            "Advanced Configuration and run again; the saved distances make the re-run quick."
        )
        self._diag_umap_legacy_note.hide()
        g_diag.addWidget(self._diag_umap_legacy_note)
        self.btn_umap_only = QPushButton("▶ Calculate UMAP only")
        _style_secondary(self.btn_umap_only)
        self.btn_umap_only.setEnabled(False)
        self.btn_umap_only.setToolTip(_UMAP_ONLY_TIP)
        umap_row = QHBoxLayout()
        umap_row.addWidget(self.btn_umap_only, stretch=1)
        self.btn_view_umap = _make_view_btn()
        self.btn_view_umap.setToolTip("View the latest UMAP plots (enabled once they exist)")
        umap_row.addWidget(self.btn_view_umap)
        g_diag.addLayout(umap_row)
        diag_row = QHBoxLayout()
        self.btn_diagnostics = QPushButton("▶ Create Diagnostics")
        _style_secondary(self.btn_diagnostics)
        diag_row.addWidget(self.btn_diagnostics, stretch=1)
        self.btn_view_diagnostics = _make_view_btn()
        diag_row.addWidget(self.btn_view_diagnostics)
        g_diag.addLayout(diag_row)

        self.grp_track_proportions = QGroupBox("Track Composition Report")
        g_prop = QVBoxLayout(self.grp_track_proportions)
        g_prop.setSpacing(4)
        g_prop.addWidget(_make_info_label(
            "Plots how track cluster proportions vary across samples. Tick \"Group conditions\" "
            "under Group in X/Y to pool that axis's levels into two custom groups."
        ))
        self.combo_track_proportion_group_x = QComboBox()
        self.combo_track_proportion_group_x.setMinimumWidth(160)
        self.combo_track_proportion_group_x.currentTextChanged.connect(
            self._on_track_proportion_group_x_changed
        )
        self.chk_track_proportion_group_x_conditions, self.group_selector_track_proportion_x = _add_group_axis_row(
            g_prop, "Group in X:", self.combo_track_proportion_group_x
        )
        self.chk_track_proportion_group_x_conditions.toggled.connect(
            self._on_track_proportion_group_x_conditions_toggled
        )
        self.combo_track_proportion_group_y = QComboBox()
        self.combo_track_proportion_group_y.setMinimumWidth(160)
        self.combo_track_proportion_group_y.currentTextChanged.connect(
            self._on_track_proportion_group_y_changed
        )
        self.chk_track_proportion_group_y_conditions, self.group_selector_track_proportion_y = _add_group_axis_row(
            g_prop, "Group in Y:", self.combo_track_proportion_group_y
        )
        self.chk_track_proportion_group_y_conditions.toggled.connect(
            self._on_track_proportion_group_y_conditions_toggled
        )
        g_prop.addWidget(QLabel("Group per page (Ctrl/Cmd click for multiple):"))
        self.list_track_proportion_group_cols = QListWidget()
        self.list_track_proportion_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_prop.addWidget(self.list_track_proportion_group_cols)
        track_bin_form = QFormLayout()
        track_bin_form.setSpacing(3)
        self.spin_track_composition_time_bin = QSpinBox()
        self.spin_track_composition_time_bin.setRange(1, 100000)
        self.spin_track_composition_time_bin.setValue(1)
        self.spin_track_composition_time_bin.setMaximumWidth(100)
        track_bin_form.addRow("Time bin size:", make_help_row(
            self.spin_track_composition_time_bin, "Time bin size (timepoints)",
            "Groups timepoints into buckets of this size before computing composition, "
            "to reduce visual noise. 1 = no binning (raw per-frame resolution)."
        ))
        g_prop.addLayout(track_bin_form)
        prop_row = QHBoxLayout()
        self.btn_track_proportions = QPushButton("▶ Track Composition Report")
        _style_secondary(self.btn_track_proportions)
        prop_row.addWidget(self.btn_track_proportions, stretch=1)
        self.btn_view_track_proportions = _make_view_btn()
        prop_row.addWidget(self.btn_view_track_proportions)
        g_prop.addLayout(prop_row)

        self.grp_feature_heatmap = QGroupBox("Feature Heatmap")
        g_fheat = QVBoxLayout(self.grp_feature_heatmap)
        g_fheat.setSpacing(4)
        g_fheat.addWidget(_make_info_label(
            "Heatmap of trajectory clusters x features: each feature is averaged over "
            "every track's trajectory timepoints, then per cluster. The features the "
            "clustering / states used are preselected below; move others across from "
            "Available, then drag rows in Selected to set the order they appear in the "
            "plot. Cell labels show the unscaled cluster mean."
        ))
        g_fheat.addWidget(QLabel("Available features (click to select, then Add):"))
        self.list_feature_heatmap_available = QListWidget()
        self.list_feature_heatmap_available.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_fheat.addWidget(self.list_feature_heatmap_available)
        self.btn_feature_heatmap_add = QPushButton("Add ▼")
        g_fheat.addWidget(self.btn_feature_heatmap_add)
        g_fheat.addWidget(QLabel("Selected features - drag to set the plot order:"))
        self.list_feature_heatmap_picked = QListWidget()
        self.list_feature_heatmap_picked.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_feature_heatmap_picked.setDragDropMode(QAbstractItemView.InternalMove)
        self.list_feature_heatmap_picked.setDefaultDropAction(Qt.MoveAction)
        g_fheat.addWidget(self.list_feature_heatmap_picked)
        self.btn_feature_heatmap_remove = QPushButton("▲ Remove")
        g_fheat.addWidget(self.btn_feature_heatmap_remove)
        fheat_sel_row = QHBoxLayout()
        self.btn_feature_heatmap_defaults = QPushButton("Select used features")
        self.btn_feature_heatmap_all = QPushButton("Select all")
        self.btn_feature_heatmap_clear = QPushButton("Clear")
        for _b in (self.btn_feature_heatmap_defaults, self.btn_feature_heatmap_all,
                   self.btn_feature_heatmap_clear):
            fheat_sel_row.addWidget(_b)
        g_fheat.addLayout(fheat_sel_row)

        # Selected-features summary -- mirrors config_summary_label / traj_config_summary_label
        # so the current pick is visible at a glance instead of having to scroll the list above.
        self.feature_heatmap_summary_label = QLabel("")
        self.feature_heatmap_summary_label.setWordWrap(True)
        self.feature_heatmap_summary_label.setStyleSheet(
            "QLabel { background: #1a2e2e; color: #66ddcc; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; font-family: monospace; }"
        )
        self.feature_heatmap_summary_label.hide()
        g_fheat.addWidget(self.feature_heatmap_summary_label)

        fheat_form = QFormLayout()
        fheat_form.setSpacing(3)
        self.combo_feature_heatmap_scaling = QComboBox()
        self.combo_feature_heatmap_scaling.addItems(["z-score", "min-max"])
        self.combo_feature_heatmap_scaling.setMaximumWidth(130)
        fheat_form.addRow("Colour scaling:", make_help_row(
            self.combo_feature_heatmap_scaling, "Colour scaling",
            "'z-score': each feature is standardized across all tracks, then averaged per "
            "cluster; 0 = the average track, red = higher, blue = lower. 'min-max': cluster "
            "means rescaled 0-1 per feature, showing which cluster is highest/lowest."
        ))
        g_fheat.addLayout(fheat_form)
        fheat_row = QHBoxLayout()
        self.btn_feature_heatmap = QPushButton("▶ Create Feature Heatmap")
        _style_secondary(self.btn_feature_heatmap)
        fheat_row.addWidget(self.btn_feature_heatmap, stretch=1)
        self.btn_view_feature_heatmap = _make_view_btn()
        fheat_row.addWidget(self.btn_view_feature_heatmap)
        g_fheat.addLayout(fheat_row)
        self._feature_heatmap_candidates = []
        self._feature_heatmap_defaults = []
        self._feature_heatmap_cache_key = None

        self.grp_transition_analysis = QGroupBox("Track Transition Report")
        g_transanalysis = QVBoxLayout(self.grp_transition_analysis)
        g_transanalysis.setSpacing(4)
        g_transanalysis.addWidget(_make_info_label(
            "Pooled inter-cluster transition analysis: a circular diagram of how often each "
            "trajectory cluster transitions into every other cluster (window index is "
            "collapsed), plus the row-normalized transition-probability matrix. Optionally "
            "also a per-sample Sankey of how each track's cluster changes from one window "
            "to the next. Needs 'Divide long tracks' to have been used."
        ))
        transanalysis_row = QHBoxLayout()
        self.btn_transition_analysis = QPushButton("▶ Track Transition Report")
        _style_secondary(self.btn_transition_analysis)
        transanalysis_row.addWidget(self.btn_transition_analysis, stretch=1)
        self.btn_view_transition_analysis = _make_view_btn()
        transanalysis_row.addWidget(self.btn_view_transition_analysis)
        g_transanalysis.addLayout(transanalysis_row)

        adv_transition_analysis = CollapsibleSection("⚙ Advanced Configuration", expanded=True)
        transanalysis_form = QFormLayout()
        transanalysis_form.setSpacing(3)
        self.spin_transanalysis_min_prob = QDoubleSpinBox()
        self.spin_transanalysis_min_prob.setRange(0.0, 100.0)
        self.spin_transanalysis_min_prob.setDecimals(1)
        self.spin_transanalysis_min_prob.setSingleStep(0.5)
        self.spin_transanalysis_min_prob.setValue(3.0)
        self.spin_transanalysis_min_prob.setSuffix(" %")
        transanalysis_form.addRow("Min probability cutoff:", make_help_row(
            self.spin_transanalysis_min_prob, "Min Probability Cutoff",
            "In the circular transition diagram, a transition below this probability is "
            "dropped entirely (not just faded) so rare, noisy transitions don't clutter "
            "the plot."
        ))
        self.spin_transanalysis_gamma = QDoubleSpinBox()
        self.spin_transanalysis_gamma.setRange(0.5, 5.0)
        self.spin_transanalysis_gamma.setDecimals(1)
        self.spin_transanalysis_gamma.setSingleStep(0.1)
        self.spin_transanalysis_gamma.setValue(2.0)
        transanalysis_form.addRow("Emphasis (gamma):", make_help_row(
            self.spin_transanalysis_gamma, "Emphasis Gamma",
            "How hard the circular diagram's line width/opacity fall off for weaker "
            "transitions. 1.0 is linear; higher values (e.g. 2-3) make the strongest "
            "transitions stand out much more clearly against everything else."
        ))
        self.combo_transanalysis_label_style = QComboBox()
        self.combo_transanalysis_label_style.addItems(["On dots", "Side legend"])
        transanalysis_form.addRow("Node labels:", make_help_row(
            self.combo_transanalysis_label_style, "Node Labels",
            "Where the circular diagram's cluster names are shown: written inside each "
            "dot ('On dots'), or moved to a numbered legend beside the plot ('Side "
            "legend') - useful when names are long or there are many clusters."
        ))
        adv_transition_analysis.addLayout(transanalysis_form)

        self.chk_transanalysis_include_matrix = QCheckBox("Transition matrix heatmap")
        self.chk_transanalysis_include_matrix.setChecked(True)
        adv_transition_analysis.addLayout(_make_chk_help_row(
            self.chk_transanalysis_include_matrix, "Transition Matrix Heatmap",
            "Include the transition-probability/count heatmap page."
        ))
        self.chk_transanalysis_include_circular = QCheckBox("Circular transition diagram")
        self.chk_transanalysis_include_circular.setChecked(True)
        adv_transition_analysis.addLayout(_make_chk_help_row(
            self.chk_transanalysis_include_circular, "Circular Transition Diagram",
            "Include the circular inter-cluster transition diagram pages: one page weighted by "
            "outgoing probability (P(next | current)), then one weighted by incoming probability "
            "(P(previous | current) - for each cluster, what share of its arrivals came from "
            "each source)."
        ))
        self.chk_transanalysis_include_self = QCheckBox("Include self-transitions")
        self.chk_transanalysis_include_self.setChecked(False)
        adv_transition_analysis.addLayout(_make_chk_help_row(
            self.chk_transanalysis_include_self, "Include Self-Transitions",
            "Picks which probabilities the circular diagram(s) use: off (default) renormalizes "
            "over inter-cluster switches only, so the arrows show how a cluster splits between "
            "the clusters it switches to. On uses each transition's share of all activity, "
            "including windows spent not switching - drawn as a loop beside each node - which "
            "dilutes the arrows for clusters that mostly self-transition."
        ))
        self.chk_transanalysis_auto_order = QCheckBox("Auto-arrange nodes (reduce overlap)")
        self.chk_transanalysis_auto_order.setChecked(True)
        adv_transition_analysis.addLayout(_make_chk_help_row(
            self.chk_transanalysis_auto_order, "Auto-Arrange Nodes",
            "Places the circular diagram's nodes so that arrows cross and run on top of each other "
            "as little as possible at your probability cutoff, using the same arrangement on all "
            "circular pages. The arrangement "
            "can change when you change the cutoff. Turn off to set the order yourself in the "
            "node order list below."
        ))
        self.transition_node_order = NodeOrderList("clusters")
        adv_transition_analysis.addWidget(self.transition_node_order)
        self.chk_transanalysis_auto_order.toggled.connect(self.transition_node_order.set_auto_arranging)
        self.transition_node_order.set_auto_arranging(self.chk_transanalysis_auto_order.isChecked())
        self.chk_transanalysis_include_per_cluster = QCheckBox("Show per-cluster breakdown grid")
        self.chk_transanalysis_include_per_cluster.setChecked(True)
        adv_transition_analysis.addLayout(_make_chk_help_row(
            self.chk_transanalysis_include_per_cluster, "Per-Cluster Breakdown Grid",
            "Add two pages, each with one small panel per cluster: outgoing (that cluster's own "
            "transitions to others) and incoming (that cluster's arrivals, broken down by "
            "source), arrow weight scaled to that cluster's own transitions in each case - "
            "useful when the single overlaid diagrams get too busy to read."
        ))
        self.chk_transanalysis_include_window_sankey = QCheckBox("Window transition Sankey (per sample)")
        self.chk_transanalysis_include_window_sankey.setChecked(True)
        window_sankey_row = _make_chk_help_row(
            self.chk_transanalysis_include_window_sankey, "Window Transition Sankey",
            "Also write a Sankey diagram of how each track's trajectory cluster changes from "
            "one window to the next - reconnects the sub-tracks 'Divide long tracks' split a "
            "track into, back through their shared parent TrackID. One diagram per sample, "
            "plus a pooled page, saved as a separate PDF (👁 next to this option reopens it)."
        )
        self.btn_view_window_transitions = _make_view_btn()
        window_sankey_row.addWidget(self.btn_view_window_transitions)
        adv_transition_analysis.addLayout(window_sankey_row)
        g_transanalysis.addWidget(adv_transition_analysis)

        self.grp_track_comparison = QGroupBox("Condition Comparison Report")
        g_track_comparison = QVBoxLayout(self.grp_track_comparison)
        g_track_comparison.setSpacing(4)
        g_track_comparison.addWidget(_make_info_label(
            "Condition comparison (overall proportions): each row is one pairwise "
            "comparison of \"Compare condition\"'s levels; \"Group in X\" splits it into side-by-side "
            "columns from another condition. Tick \"Group conditions\" to instead pool levels into "
            "two custom groups and compare just those."
        ))
        track_comparison_form = QFormLayout()
        track_comparison_form.setSpacing(3)
        self.combo_track_comparison_condition_col = QComboBox()
        self.combo_track_comparison_condition_col.setMinimumWidth(200)
        self.combo_track_comparison_condition_col.currentTextChanged.connect(
            self._on_track_comparison_condition_col_changed
        )
        track_comparison_form.addRow("Compare condition:", self.combo_track_comparison_condition_col)
        g_track_comparison.addLayout(track_comparison_form)

        self.combo_track_comparison_group_x = QComboBox()
        self.combo_track_comparison_group_x.setMinimumWidth(160)
        self.combo_track_comparison_group_x.currentTextChanged.connect(
            self._on_track_comparison_group_x_changed
        )
        self.chk_track_comparison_group_x_conditions, self.group_selector_track_comparison_x = _add_group_axis_row(
            g_track_comparison, "Group in X:", self.combo_track_comparison_group_x
        )
        self.chk_track_comparison_group_x_conditions.toggled.connect(
            self._on_track_comparison_group_x_conditions_toggled
        )

        self.line_track_comparison_group_y = QLineEdit()
        self.line_track_comparison_group_y.setMinimumWidth(160)
        self.line_track_comparison_group_y.setReadOnly(True)
        track_y_row = QHBoxLayout()
        track_y_row.addWidget(QLabel("Group in Y:"))
        track_y_row.addWidget(self.line_track_comparison_group_y, stretch=1)
        g_track_comparison.addLayout(track_y_row)
        self.chk_track_comparison_group_conditions = QCheckBox("Group conditions")
        self.chk_track_comparison_group_conditions.setToolTip(
            "Pool the compared column's levels into two custom groups (left/right) and run a "
            "single comparison between them, instead of every pairwise level combination."
        )
        self.chk_track_comparison_group_conditions.toggled.connect(
            self._on_track_comparison_group_conditions_toggled
        )
        g_track_comparison.addWidget(self.chk_track_comparison_group_conditions)
        self.group_selector_track_comparison = DualListGroupSelector()
        self.group_selector_track_comparison.setVisible(False)
        g_track_comparison.addWidget(self.group_selector_track_comparison)

        g_track_comparison.addWidget(QLabel("Group per page (Ctrl/Cmd click for multiple):"))
        self.list_track_comparison_group_cols = QListWidget()
        self.list_track_comparison_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_track_comparison.addWidget(self.list_track_comparison_group_cols)
        self.chk_track_comparison_fold_change = _make_fold_change_checkbox()
        g_track_comparison.addWidget(self.chk_track_comparison_fold_change)
        track_comparison_row = QHBoxLayout()
        self.btn_track_condition_comparison = QPushButton("▶ Condition Comparison Report")
        _style_secondary(self.btn_track_condition_comparison)
        track_comparison_row.addWidget(self.btn_track_condition_comparison, stretch=1)
        self.btn_view_track_condition_comparison = _make_view_btn()
        track_comparison_row.addWidget(self.btn_view_track_condition_comparison)
        g_track_comparison.addLayout(track_comparison_row)

        self.grp_contact_analysis = QGroupBox("Contact analysis")
        g_contact = QVBoxLayout(self.grp_contact_analysis)
        g_contact.setSpacing(4)
        g_contact.addWidget(_make_info_label(
            "Contact-based grouping (tracks with vs. without a sufficiently long contact bout):"
        ))
        g_contact.addWidget(_make_info_label(
            "Tick \"Group conditions\" under Group in X/Y to pool that axis's levels into two "
            "custom groups."
        ))
        contact_shared_settings_note = _make_info_label(
            "⚙ The settings below (Contact column, Min. contiguous bout, target classification, "
            "Group in X/Y, Group per page) are shared: they apply to every analysis button in "
            "this section, not just the one below them."
        )
        contact_shared_settings_note.setStyleSheet(
            "QLabel { background: #1d3a52; color: #8ecbff; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; }"
        )
        g_contact.addWidget(contact_shared_settings_note)
        contact_form = QFormLayout()
        contact_form.setSpacing(3)
        self.combo_contact_col = QComboBox()
        self.combo_contact_col.setMinimumWidth(200)
        contact_form.addRow("Contact column:", self.combo_contact_col)
        self.spin_contact_min_bout = QSpinBox()
        self.spin_contact_min_bout.setRange(1, 100000)
        self.spin_contact_min_bout.setValue(5)
        self.spin_contact_min_bout.setMaximumWidth(100)
        contact_form.addRow("Min. contiguous bout:", make_help_row(
            self.spin_contact_min_bout, "Min. contiguous contact bout (timepoints)",
            "A track counts as 'contact' if it has at least one unbroken run of this many "
            "consecutive contact timepoints; otherwise it is 'no_contact'."
        ))
        self.chk_use_target_class = QCheckBox("Use contact cell classification")
        self.chk_use_target_class.setChecked(False)
        contact_form.addRow("", self.chk_use_target_class)
        self.combo_target_class_source = QComboBox()
        self.combo_target_class_source.addItem("State classification", "state")
        self.combo_target_class_source.addItem("Track classification", "track")
        contact_form.addRow("Target classification:", self.combo_target_class_source)
        self.combo_target_state_col = QComboBox()
        self.combo_target_state_col.addItems(
            [FULL_STATE_COL, INTRINSIC_STATE_COL, "raw_hmm_state"]
        )
        contact_form.addRow("Target state column:", self.combo_target_state_col)
        self.label_target_class_warning = QLabel("")
        self.label_target_class_warning.setWordWrap(True)
        self.label_target_class_warning.setStyleSheet(
            "QLabel { background: #3d2200; color: #ffaa44; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; }"
        )
        self.label_target_class_warning.hide()
        contact_form.addRow("", self.label_target_class_warning)
        g_contact.addLayout(contact_form)
        self.combo_contact_group_x = QComboBox()
        self.combo_contact_group_x.setMinimumWidth(160)
        self.combo_contact_group_x.currentTextChanged.connect(
            self._on_contact_group_x_changed
        )
        self.chk_contact_group_x_conditions, self.group_selector_contact_x = _add_group_axis_row(
            g_contact, "Group in X:", self.combo_contact_group_x
        )
        self.chk_contact_group_x_conditions.toggled.connect(
            self._on_contact_group_x_conditions_toggled
        )
        self.combo_contact_group_y = QComboBox()
        self.combo_contact_group_y.setMinimumWidth(160)
        self.combo_contact_group_y.currentTextChanged.connect(
            self._on_contact_group_y_changed
        )
        self.chk_contact_group_y_conditions, self.group_selector_contact_y = _add_group_axis_row(
            g_contact, "Group in Y:", self.combo_contact_group_y
        )
        self.chk_contact_group_y_conditions.toggled.connect(
            self._on_contact_group_y_conditions_toggled
        )
        g_contact.addWidget(_make_info_label("Group per page (Ctrl/Cmd click for multiple):"))
        self.list_contact_group_cols = QListWidget()
        self.list_contact_group_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_contact.addWidget(self.list_contact_group_cols)
        contact_shared_settings_sep = QFrame()
        contact_shared_settings_sep.setFrameShape(QFrame.HLine)
        g_contact.addWidget(contact_shared_settings_sep)

        self.btn_run_all_contact = QPushButton("▶▶ Run All Contact Analyses")
        self.btn_run_all_contact.setStyleSheet(
            "background-color: #007bff; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 10px; font-size: 14px;"
        )
        g_contact.addWidget(self.btn_run_all_contact)
        contact_run_all_sep = QFrame()
        contact_run_all_sep.setFrameShape(QFrame.HLine)
        g_contact.addWidget(contact_run_all_sep)

        g_contact.addWidget(_make_info_label(
            "Contact rate (per-sample % of tracks in contact, plus per-target-class contact "
            "fraction if 'Use contact cell classification' is on):"
        ))
        contact_rate_row = QHBoxLayout()
        self.btn_contact_rate = QPushButton("▶ Create Contact Rate Report")
        _style_secondary(self.btn_contact_rate)
        contact_rate_row.addWidget(self.btn_contact_rate, stretch=1)
        self.btn_view_contact_rate = _make_view_btn()
        contact_rate_row.addWidget(self.btn_view_contact_rate)
        g_contact.addLayout(contact_rate_row)

        g_contact.addWidget(_make_info_label(
            "Contact composition (class composition grid split by contact/no-contact, faceted by "
            "Group in X/Y/page):"
        ))
        contact_composition_row = QHBoxLayout()
        self.btn_contact_composition = QPushButton("▶ Create Contact Composition Grid")
        _style_secondary(self.btn_contact_composition)
        contact_composition_row.addWidget(self.btn_contact_composition, stretch=1)
        self.btn_view_contact_composition = _make_view_btn()
        contact_composition_row.addWidget(self.btn_view_contact_composition)
        g_contact.addLayout(contact_composition_row)

        g_contact.addWidget(_make_info_label(
            "Contact condition comparison (grid of class composition differences between "
            "contact/no-contact groups):"
        ))
        self.chk_contact_condition_fold_change = _make_fold_change_checkbox()
        g_contact.addWidget(self.chk_contact_condition_fold_change)
        contact_condition_comparison_row = QHBoxLayout()
        self.btn_contact_condition_comparison = QPushButton("▶ Create Contact Condition Comparison")
        _style_secondary(self.btn_contact_condition_comparison)
        contact_condition_comparison_row.addWidget(self.btn_contact_condition_comparison, stretch=1)
        self.btn_view_contact_condition_comparison = _make_view_btn()
        contact_condition_comparison_row.addWidget(self.btn_view_contact_condition_comparison)
        g_contact.addLayout(contact_condition_comparison_row)

        g_contact.addWidget(_make_info_label(
            "Contact cluster heatmap (contact amount per behavioral cluster of the classified "
            "population itself, heatmaps + per-track distributions):"
        ))
        cluster_heatmap_row = QHBoxLayout()
        self.btn_contact_cluster_heatmap = QPushButton("▶ Create Contact Cluster Heatmap")
        _style_secondary(self.btn_contact_cluster_heatmap)
        cluster_heatmap_row.addWidget(self.btn_contact_cluster_heatmap, stretch=1)
        self.btn_view_contact_cluster_heatmap = _make_view_btn()
        cluster_heatmap_row.addWidget(self.btn_view_contact_cluster_heatmap)
        g_contact.addLayout(cluster_heatmap_row)

        g_contact.addWidget(_make_info_label(
            "Contact duration comparison (how long tracks stay in contact with each touched class "
            "of 'Use contact cell classification', pairwise and each class vs. the rest):"
        ))
        duration_form2 = QFormLayout()
        duration_form2.setSpacing(3)
        self.spin_duration_comparisons_per_page = QSpinBox()
        self.spin_duration_comparisons_per_page.setRange(1, 100)
        self.spin_duration_comparisons_per_page.setValue(12)
        self.spin_duration_comparisons_per_page.setMaximumWidth(100)
        duration_form2.addRow("Comparisons per page:", self.spin_duration_comparisons_per_page)
        self.spin_long_contact_threshold = QDoubleSpinBox()
        self.spin_long_contact_threshold.setDecimals(1)
        self.spin_long_contact_threshold.setValue(0.0)
        self.spin_long_contact_threshold.setSpecialValueText("(off)")
        self.spin_long_contact_threshold.setMaximumWidth(100)
        duration_form2.addRow("Long contact threshold:", make_help_row(
            self.spin_long_contact_threshold, "Long contact threshold",
            "Above 0, adds a page showing, for cells that touched each cell type, how "
            "many had a long contact and how many a short one.\n"
            "\n"
            "'Percent': long means in contact for at least this % of the time.\n"
            "'Seconds' / 'Minutes' / 'Hours': long means one unbroken contact at "
            "least this long (needs time information in the metadata)."
        ))
        self.combo_long_contact_unit = QComboBox()
        self.combo_long_contact_unit.addItem("Percent of time window", "percent")
        self.combo_long_contact_unit.addItem("Seconds", "seconds")
        self.combo_long_contact_unit.addItem("Minutes", "minutes")
        self.combo_long_contact_unit.addItem("Hours", "hours")
        self.combo_long_contact_unit.setCurrentIndex(2)  # minutes by default
        self.combo_long_contact_unit.setMaximumWidth(160)
        self.combo_long_contact_unit.currentIndexChanged.connect(self._on_long_contact_unit_changed)
        duration_form2.addRow("Long contact unit:", self.combo_long_contact_unit)
        g_contact.addLayout(duration_form2)
        self._on_long_contact_unit_changed()
        duration_row = QHBoxLayout()
        self.btn_duration_comparison = QPushButton("▶ Create Contact Duration Comparison")
        _style_secondary(self.btn_duration_comparison)
        duration_row.addWidget(self.btn_duration_comparison, stretch=1)
        self.btn_view_duration_comparison = _make_view_btn()
        duration_row.addWidget(self.btn_view_duration_comparison)
        g_contact.addLayout(duration_row)

        g_contact.addWidget(_make_info_label(
            "Contact type comparison (mean contact fraction per cluster, side by side across "
            "selected contact columns — e.g. healthy vs. tumor organoid contact):"
        ))
        g_contact.addWidget(_make_info_label("Contact columns to compare (Ctrl/Cmd click for 2+):"))
        self.list_contact_type_compare_cols = QListWidget()
        self.list_contact_type_compare_cols.setSelectionMode(QAbstractItemView.ExtendedSelection)
        g_contact.addWidget(self.list_contact_type_compare_cols)
        contact_type_row = QHBoxLayout()
        self.btn_contact_type_comparison = QPushButton("▶ Create Contact Type Comparison")
        _style_secondary(self.btn_contact_type_comparison)
        contact_type_row.addWidget(self.btn_contact_type_comparison, stretch=1)
        self.btn_view_contact_type_comparison = _make_view_btn()
        contact_type_row.addWidget(self.btn_view_contact_type_comparison)
        g_contact.addLayout(contact_type_row)

        g_contact.addWidget(_make_info_label(
            "Track contact overview (full state trajectory + contact-bout markers, one page per sample):"
        ))
        overview_form = QFormLayout()
        overview_form.setSpacing(3)
        self.combo_contact_shift_state_col = QComboBox()
        self.combo_contact_shift_state_col.addItems(
            [FULL_STATE_COL, INTRINSIC_STATE_COL, "raw_hmm_state"]
        )
        overview_form.addRow("State column:", self.combo_contact_shift_state_col)
        self.spin_track_overview_rows_per_page = QSpinBox()
        self.spin_track_overview_rows_per_page.setRange(1, 100)
        self.spin_track_overview_rows_per_page.setValue(6)
        self.spin_track_overview_rows_per_page.setMaximumWidth(100)
        overview_form.addRow("Tracks per page:", self.spin_track_overview_rows_per_page)
        g_contact.addLayout(overview_form)
        overview_row = QHBoxLayout()
        self.btn_track_contact_overview = QPushButton("▶ Create Track Contact Overview")
        _style_secondary(self.btn_track_contact_overview)
        overview_row.addWidget(self.btn_track_contact_overview, stretch=1)
        self.btn_view_track_contact_overview = _make_view_btn()
        overview_row.addWidget(self.btn_view_track_contact_overview)
        g_contact.addLayout(overview_row)

        self.grp_exemplar = QGroupBox("Exemplar Tracks")
        g_exemplar = QVBoxLayout(self.grp_exemplar)
        g_exemplar.setSpacing(4)
        g_exemplar.addWidget(_make_info_label(
            "Selects and renders representative example tracks per cluster."
        ))
        ex_form = QFormLayout()
        ex_form.setSpacing(3)
        self.spin_n_per_cluster = QSpinBox()
        self.spin_n_per_cluster.setRange(1, 100)
        self.spin_n_per_cluster.setValue(10)
        self.spin_n_per_cluster.setMaximumWidth(80)
        ex_form.addRow("Exemplars / cluster:", make_help_row(
            self.spin_n_per_cluster, "Exemplars per cluster",
            "Number of exemplar tracks to select per trajectory cluster."
        ))
        g_exemplar.addLayout(ex_form)

        opts_row = QHBoxLayout()
        self.chk_overview_statebars = QCheckBox("Overview statebars")
        self.chk_overview_statebars.setChecked(True)
        opts_row.addWidget(self.chk_overview_statebars)
        opts_row.addWidget(HelpButton("Overview statebars",
            "Generate the state-bar PDFs of the exemplar tracks (overview, per cluster "
            "and per exemplar rank). Unticked, nothing is written."))

        # Backprojection PDF/MP4 exemplar outputs are a development feature: only
        # shown when the GUI runs in dev mode (BEHAV3D_DEV_MODE=1, set by launch_napari.py).
        self.exemplar_backproj_container = QWidget()
        backproj_opts_row = QHBoxLayout(self.exemplar_backproj_container)
        backproj_opts_row.setContentsMargins(0, 0, 0, 0)
        self.chk_backproj_pdf = QCheckBox("PDFs")
        self.chk_backproj_pdf.setChecked(False)
        backproj_opts_row.addWidget(self.chk_backproj_pdf)
        backproj_opts_row.addWidget(HelpButton("PDFs",
            "Generate backprojection PDFs showing exemplar tracks overlaid on raw images."))

        self.chk_backproj_mp4 = QCheckBox("MP4")
        self.chk_backproj_mp4.setChecked(False)
        backproj_opts_row.addWidget(self.chk_backproj_mp4)
        backproj_opts_row.addWidget(HelpButton("MP4",
            "Generate backprojection video (MP4) for exemplar tracks."))
        opts_row.addWidget(self.exemplar_backproj_container)
        self.exemplar_backproj_container.setVisible(os.environ.get("BEHAV3D_DEV_MODE") == "1")
        opts_row.addStretch()
        g_exemplar.addLayout(opts_row)

        exemplar_row = QHBoxLayout()
        self.btn_exemplars = QPushButton("▶ Create Exemplar PDFs")
        _style_secondary(self.btn_exemplars)
        exemplar_row.addWidget(self.btn_exemplars, stretch=1)
        self.btn_view_exemplars = _make_view_btn()
        exemplar_row.addWidget(self.btn_view_exemplars)
        g_exemplar.addLayout(exemplar_row)

        from behav3d.napari._guided import GuidedPanel
        from behav3d.napari.analysis_guided_copy import (
            TRACK_PLOTS_ENTRY, TRACK_PLOT_PIPELINES,
        )

        # Entry trigger stays inline on the clustering-settings page; Start
        # navigates to the fully isolated plotting page (outer page 1) below.
        plots_entry = GuidedPanel([TRACK_PLOTS_ENTRY],
                                  start_cb=lambda _id: self._open_plotting_page())
        # Greyed out by _refresh_buttons until a trajectory clustering exists.
        self._plots_entry_btn = plots_entry.explainers[TRACK_PLOTS_ENTRY["id"]].start_button
        lay.addWidget(plots_entry)

        plotting_page = QWidget()
        plotting_lay = QVBoxLayout(plotting_page)
        plotting_lay.setContentsMargins(0, 0, 0, 0)
        plotting_lay.setSpacing(0)

        # Inner stack: page 0 = report list, page 1 = a report's settings.
        self._plots_stack = QStackedWidget()

        pipeline_page = QWidget()
        pipeline_lay = QVBoxLayout(pipeline_page)
        pipeline_lay.setContentsMargins(0, 0, 0, 0)
        pipeline_lay.setSpacing(0)
        pipeline_lay.addWidget(
            GuidedPanel(TRACK_PLOT_PIPELINES, start_cb=self._on_pipeline_start)
        )
        self._plots_stack.addWidget(pipeline_page)  # inner page 0

        report_settings_page = QWidget()
        report_settings_lay = QVBoxLayout(report_settings_page)
        report_settings_lay.setContentsMargins(0, 0, 0, 0)
        report_settings_lay.setSpacing(0)
        self._pipeline_scroll = QScrollArea()
        self._pipeline_scroll.setWidgetResizable(True)
        self._pipeline_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        report_settings_lay.addWidget(self._pipeline_scroll)
        self._plots_stack.addWidget(report_settings_page)  # inner page 1

        pipeline_content = QWidget()
        pipeline_content_lay = QVBoxLayout(pipeline_content)
        pipeline_content_lay.setContentsMargins(6, 6, 6, 6)
        pipeline_content_lay.setSpacing(6)
        pipeline_content_lay.addWidget(self.grp_diag)
        pipeline_content_lay.addWidget(self.grp_exemplar)
        pipeline_content_lay.addWidget(self.grp_feature_heatmap)
        pipeline_content_lay.addWidget(self.grp_track_proportions)
        pipeline_content_lay.addWidget(self.grp_transition_analysis)
        pipeline_content_lay.addWidget(self.grp_track_comparison)
        pipeline_content_lay.addWidget(self.grp_contact_analysis)
        pipeline_content_lay.addStretch()
        self._pipeline_scroll.setWidget(pipeline_content)
        reset_scroll_on_page_change(self._plots_stack)

        self._plots_stack.setCurrentIndex(0)
        plotting_lay.addWidget(self._plots_stack)
        # Kept as an attribute so `_check_prerequisites` can disable *only* this
        # plotting page (create-plots) when state adata is missing, without
        # disabling the whole `_subtab_stack` — which would also grey out
        # page 0's track-clustering block (grp_track) and its "Run Original
        # BEHAV3D DTW" button.
        self._plotting_page = plotting_page
        # No reset_scroll_on_page_change on _subtab_stack: Back must return
        # page 0 to where the user left it; _open_plotting_page resets page 1.
        self._subtab_stack.addWidget(plotting_page)  # outer page 1

        self._subtab_stack.setCurrentIndex(0)

        # ── Step 4: Backprojection ───────────────────────────────────────
        self.grp_bp = QGroupBox("Backprojection")
        _style_backprojection_box(self.grp_bp)
        g_bp5 = QVBoxLayout(self.grp_bp)
        g_bp5.setSpacing(6)

        # Live napari view
        grp_track_view = QGroupBox("Live Napari Layer Backprojection")
        g_track_view = QVBoxLayout(grp_track_view)
        g_track_view.setSpacing(4)

        info_tbp = QLabel(
            "Loads the track cluster adata and overlays colored trajectory cluster "
            "labels onto the selected sample image in napari."
        )
        info_tbp.setStyleSheet("color: #999; font-size: 10px;")
        info_tbp.setWordWrap(True)
        g_track_view.addWidget(info_tbp)

        tbp_form = QFormLayout()
        tbp_form.setSpacing(3)

        self.sample_combo = QComboBox()
        self.sample_combo.addItem("— All samples —")
        self.sample_combo.setMinimumWidth(120)
        self.sample_combo.setToolTip(
            "Sample for backprojection. '— All samples —': Show loads "
            "the first sample; Export writes every sample."
        )
        tbp_form.addRow("Sample:", self.sample_combo)

        self.combo_track_color_by = QComboBox()
        # populated dynamically from actual obs columns when track adata is loaded
        self.combo_track_color_by.setMinimumWidth(220)
        tbp_form.addRow("Color by:", make_help_row(
            self.combo_track_color_by, "Color by",
            "Which track cluster label to use for coloring the backprojection overlay."
        ))

        self.spin_track_opacity = QSpinBox()
        self.spin_track_opacity.setRange(10, 100)
        self.spin_track_opacity.setValue(80)
        self.spin_track_opacity.setSuffix(" %")
        self.spin_track_opacity.setMaximumWidth(90)
        tbp_form.addRow("Opacity:", make_help_row(
            self.spin_track_opacity, "Opacity",
            "Opacity of the colored track overlay layer in napari (10–100%)."
        ))

        self.chk_show_track_trajectories = QCheckBox("Show trajectories")
        self.chk_show_track_trajectories.setChecked(True)
        tbp_form.addRow("Trajectories:", _make_chk_help_row(
            self.chk_show_track_trajectories, "Show trajectories",
            "Overlay each track's full path as a colored line, matching its class "
            "color below. On by default — adds one napari Tracks layer per class."
        ))
        g_track_view.addLayout(tbp_form)

        track_view_row = QHBoxLayout()
        self.btn_show_track_bp = QPushButton("▶ Show Track Backprojection in Napari")
        _style_primary(self.btn_show_track_bp)
        track_view_row.addWidget(self.btn_show_track_bp, stretch=1)
        g_track_view.addLayout(track_view_row)

        track_export_run_row = QHBoxLayout()
        self.btn_export_track_bp = QPushButton("▶ Export Track Backprojection")
        _style_secondary(self.btn_export_track_bp)
        track_export_run_row.addWidget(self.btn_export_track_bp, stretch=1)
        g_track_view.addLayout(track_export_run_row)
        g_bp5.addWidget(grp_track_view)
        lay.addWidget(self.grp_bp)
        lay.addWidget(self.grp3)

        # ── Progress + Log ───────────────────────────────────────────────
        self.progress_row = ProgressBarRow()
        lay.addWidget(self.progress_row)

        lay.addWidget(QLabel("Log"))
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumHeight(120)
        self.log_edit.setStyleSheet(
            "background: #111; color: #ccc; font-family: monospace; font-size: 10px;"
        )
        lay.addWidget(self.log_edit)
        lay.addStretch(1)

        self.add_report_cart_buttons(_make_queue_btn)
        self.btn_queue_all_contact = beside(self.btn_run_all_contact, _make_queue_btn())
        self._setup_signals()
        self._apply_clustering_controls_mode()

    def _report_data_loaded(self) -> bool:
        return self._track_adata is not None

    def _setup_signals(self):
        self.chk_apply_pretrained.toggled.connect(self._toggle_pretrained_mode)
        self.combo_trajectory_basis.currentTextChanged.connect(self._apply_clustering_controls_mode)
        self.combo_clustering_method.currentTextChanged.connect(self._apply_clustering_controls_mode)
        self.combo_clustering_family.currentIndexChanged.connect(self._on_clustering_family_changed)
        self.chk_run_legacy_behav3d.toggled.connect(self._on_run_legacy_toggled)
        self.chk_use_exact_original_settings.toggled.connect(self._on_exact_settings_toggled)
        self.chk_use_state_features_preset.toggled.connect(self._on_use_state_features_preset_toggled)
        self.btn_run_track.clicked.connect(self._on_run_cluster)
        self.btn_rename_track.clicked.connect(self._on_rename_track)
        self.btn_train_track.clicked.connect(self._on_train_track)
        self.btn_apply_track.clicked.connect(self._on_apply_track)
        self.btn_exemplars.clicked.connect(self._on_exemplars)
        _wire_view_btn(self.btn_view_exemplars, self._on_view, "track_exemplars")
        self.btn_diagnostics.clicked.connect(self._on_diagnostics)
        self.btn_umap_only.clicked.connect(self._on_umap_only)
        _wire_view_btn(self.btn_view_diagnostics, self._on_view, "track_diagnostics")
        _wire_view_btn(self.btn_view_umap, self._on_view, "track_umap")
        self.btn_track_proportions.clicked.connect(self._on_track_proportions)
        _wire_view_btn(self.btn_view_track_proportions, self._on_view, "track_proportions")
        self.btn_feature_heatmap.clicked.connect(self._on_feature_heatmap)
        _wire_view_btn(self.btn_view_feature_heatmap, self._on_view, "feature_heatmap")
        self.btn_feature_heatmap_defaults.clicked.connect(self._select_feature_heatmap_defaults)
        self.btn_feature_heatmap_all.clicked.connect(
            lambda: self._set_feature_heatmap_picked(self._feature_heatmap_candidates)
        )
        self.btn_feature_heatmap_clear.clicked.connect(lambda: self._set_feature_heatmap_picked([]))
        self.btn_feature_heatmap_add.clicked.connect(self._feature_heatmap_add_selected)
        self.btn_feature_heatmap_remove.clicked.connect(self._feature_heatmap_remove_selected)
        self.list_feature_heatmap_available.itemDoubleClicked.connect(
            lambda item: self._set_feature_heatmap_picked(
                _list_widget_items(self.list_feature_heatmap_picked) + [item.text()]
            )
        )
        self.list_feature_heatmap_picked.itemDoubleClicked.connect(
            lambda item: self._set_feature_heatmap_picked(
                [c for c in _list_widget_items(self.list_feature_heatmap_picked) if c != item.text()]
            )
        )
        _wire_view_btn(self.btn_view_window_transitions, self._on_view, "window_transitions")
        self.btn_transition_analysis.clicked.connect(self._on_transition_analysis)
        _wire_view_btn(self.btn_view_transition_analysis, self._on_view, "transition_analysis")
        self.btn_track_condition_comparison.clicked.connect(self._on_track_condition_comparison)
        _wire_view_btn(self.btn_view_track_condition_comparison, self._on_view, "track_condition_comparison")
        self.btn_contact_rate.clicked.connect(lambda: self._on_contact_rate_report())
        _wire_view_btn(self.btn_view_contact_rate, self._on_view, "contact_rate")
        self.btn_contact_composition.clicked.connect(lambda: self._on_contact_composition_report())
        _wire_view_btn(self.btn_view_contact_composition, self._on_view, "contact_composition")
        self.btn_contact_condition_comparison.clicked.connect(lambda: self._on_contact_condition_comparison())
        _wire_view_btn(
            self.btn_view_contact_condition_comparison, self._on_view, "contact_condition_comparison"
        )
        self.btn_contact_cluster_heatmap.clicked.connect(lambda: self._on_contact_cluster_heatmap())
        _wire_view_btn(self.btn_view_contact_cluster_heatmap, self._on_view, "contact_cluster_heatmap")
        self.combo_contact_col.currentTextChanged.connect(self._sync_contact_target_class_controls)
        self.chk_use_target_class.stateChanged.connect(self._sync_contact_target_class_controls)
        self.combo_target_class_source.currentTextChanged.connect(self._sync_contact_target_class_controls)
        self.btn_duration_comparison.clicked.connect(lambda: self._on_duration_comparison())
        _wire_view_btn(self.btn_view_duration_comparison, self._on_view, "contact_duration")
        self.btn_contact_type_comparison.clicked.connect(lambda: self._on_contact_type_comparison())
        _wire_view_btn(self.btn_view_contact_type_comparison, self._on_view, "contact_type_comparison")
        self.btn_track_contact_overview.clicked.connect(lambda: self._on_track_contact_overview())
        _wire_view_btn(self.btn_view_track_contact_overview, self._on_view, "track_contact_overview")
        self.btn_run_all_contact.clicked.connect(self._on_run_all_contact_analyses)
        self.btn_browse_pretrained_clf.clicked.connect(self._browse_pretrained_clf)
        self.btn_browse_pretrained_states.clicked.connect(self._browse_pretrained_states)
        self.btn_run_apply_pretrained.clicked.connect(self._on_apply_pretrained)
        self.btn_browse_apply_clf.clicked.connect(self._browse_apply_clf)
        self.btn_browse_apply_states.clicked.connect(self._browse_apply_states)
        self.btn_show_track_bp.clicked.connect(self._on_show_track_bp)
        self.btn_export_track_bp.clicked.connect(self._on_export_track_bp)

    # ── Prerequisite check ───────────────────────────────────────────────

    def _check_prerequisites(self) -> bool:
        """Check if behavioral states h5ad exists; conditionally enable/disable steps.

        - If state adata is absent: the track-clustering block (grp_track) stays
          enabled but is locked into 'Feature-based' mode (combo_clustering_family
          forced + disabled), since State-based clustering cannot run without it.
          The train-classifier block is disabled (it trains on state-derived
          features). The plotting page and backprojection stay enabled: their
          state-dependent buttons (exemplars, track contact overview, state
          target class) gate themselves, and backprojection falls back to the
          trajectory-features h5ad (see _per_timepoint_adata_path /
          _update_bp_buttons).
        - If state adata is present: all steps enabled; if the dropdown was previously
          force-locked, it is automatically reset to State-based and re-enabled.
        """
        ct = self._cell_type()
        out = self._out_dir()
        if not ct or not out:
            self.warning_label.hide()
            return True

        states_exist = self._behavioral_states_available(ct)
        if not states_exist and not self._queued("state_full", ct):
            self.warning_label.setText(
                f"⚠ Behavioral states not found for cell type '{ct}'.\n"
                "You can run Feature-based clustering, its reports and backprojection.\n"
                "State-based clustering, classifier training, exemplar PDFs and the "
                "track contact overview need State Classification to be run first."
            )
            self.warning_label.show()

            # Track clustering stays available, but lock into Feature-based mode.
            # Reports and backprojection stay enabled; their state-dependent
            # buttons are gated individually (_refresh_buttons, _update_bp_buttons).
            for grp in [self.grp_track, self.grp_bp]:
                grp.setEnabled(True)
            self.grp3.setEnabled(False)
            # Not _plotting_page.setEnabled: keep its lists scrollable.
            set_scroll_content_enabled(self._plotting_page, True)

            # Force the method dropdown to Feature-based and prevent switching.
            self.combo_clustering_family.blockSignals(True)
            self.combo_clustering_family.setCurrentIndex(
                self.combo_clustering_family.findData("feature_based")
            )
            self.combo_clustering_family.setEnabled(False)
            self.combo_clustering_family.blockSignals(False)
            self._apply_clustering_family_mode("feature_based")

            _apply_group_tracked_gate(self.warning_label, self.grp_bp, self.metadata_loader, ct)
            return False
        else:
            self.warning_label.hide()
            if not states_exist:
                self.warning_label.setText(
                    f"⏳ Behavioral states for '{ct}' will be created by the queued steps.\n"
                    "Set the options and add the steps with +🛒."
                )
                self.warning_label.show()
            for grp in [self.grp_track, self.grp3, self.grp_bp]:
                grp.setEnabled(True)
            if not states_exist:
                self._refresh_contact_columns()
            set_scroll_content_enabled(self._plotting_page, True)

            # Only revert to State-based if the dropdown was previously force-locked
            # (i.e. disabled because state adata was missing). Otherwise preserve the
            # user's/config's current choice.
            was_force_locked = not self.combo_clustering_family.isEnabled()
            self.combo_clustering_family.blockSignals(True)
            if was_force_locked:
                self.combo_clustering_family.setCurrentIndex(
                    self.combo_clustering_family.findData("state_based")
                )
            self.combo_clustering_family.setEnabled(True)
            self.combo_clustering_family.blockSignals(False)
            self._apply_clustering_family_mode(self.combo_clustering_family.currentData())

            _apply_group_tracked_gate(self.warning_label, self.grp_bp, self.metadata_loader, ct)
            return True

    @staticmethod
    def _read_h5ad_obs_column(f, col):
        """Read one obs column from an open h5ad file, handling both plain
        arrays and AnnData's categorical (categories/codes) group encoding."""
        import h5py
        node = f["obs"][col]
        if isinstance(node, h5py.Group):
            categories = node["categories"][:]
            categories = [c.decode() if isinstance(c, bytes) else c for c in categories]
            codes = node["codes"][:]
            return [categories[c] if c >= 0 else None for c in codes]
        data = node[:]
        return [v.decode() if isinstance(v, bytes) else v for v in data]

    def _max_track_length_source(self, ct: str):
        """``(kind, path)`` of the file the longest-track length is read from, or
        ``None``: the positions CSV in 'Directly from features' mode, otherwise
        the behavioral-states h5ad (the same file/keys the dtaidistance
        clustering step reads)."""
        if not ct:
            return None
        if self._track_input_is_features():
            try:
                from behav3d.analysis.behavior.state.utils import _resolve_positions_csv_path
                return ("csv", _resolve_positions_csv_path(output_dir=str(self._out_dir()), cell_type=ct))
            except Exception:
                return None
        states_path = self._state_adata_path(ct)
        if not states_path or not states_path.exists():
            return None
        return ("h5ad", states_path)

    def _apply_max_trajectory_size(self, ct: str):
        """Cap the Trajectory size spinbox at the longest available track,
        so a value guaranteed to filter out every track can't be selected.

        Finding the longest track means reading every row's sample/track id of a
        multi-GB file, so it never runs on the GUI thread: a cached value (per
        file version) is applied immediately, otherwise it is computed in the
        background and applied when ready. Until then the previous cap stays.
        """
        source = self._max_track_length_source(ct)
        file_key = _file_key(source[1]) if source else None
        if source is None or file_key is None:
            self.spin_traj_size.setMaximum(9999)
            self._max_len_wanted = None
            return
        key = (source[0], file_key)
        self._max_len_wanted = (key, source)
        cached = _MAX_TRACK_LEN_CACHE.get(key, _MISSING)
        if cached is not _MISSING:
            self.spin_traj_size.setMaximum(cached if cached else 9999)
            return
        self._start_max_len_scan()

    def _start_max_len_scan(self):
        wanted = getattr(self, "_max_len_wanted", None)
        if wanted is None or self._maxlen_bg.is_running():
            return  # the scan in flight re-checks what is wanted when it ends
        key, source = wanted
        kind, path = source

        def _finish(result):
            _MAX_TRACK_LEN_CACHE[key] = result
            current = getattr(self, "_max_len_wanted", None)
            if current is not None and current[0] == key:
                self.spin_traj_size.setMaximum(result if result else 9999)
            elif current is not None:
                self._apply_max_trajectory_size(self._cell_type())

        self._maxlen_bg.run(
            fn=_compute_max_track_length,
            args=(kind, str(path)),
            desc="Finding the longest track…",
            inject_progress=False,
            on_done=_finish,
            on_failed=lambda err: _finish(None),
        )

    # ── Guided pipeline dispatch (Step 3 create plots) ───────────────────
    _TRACK_PIPELINE_RUN_BUTTONS = {
        "track_diagnostics": "btn_diagnostics",
    }

    def _on_pipeline_start(self, pipeline_id: str):
        """Start from a pipeline card: run directly (no params) or open its settings."""
        from behav3d.napari.analysis_guided_copy import TRACK_PLOT_PIPELINES
        spec = next((s for s in TRACK_PLOT_PIPELINES if s["id"] == pipeline_id), None)
        if spec is not None and not spec.get("has_params", True):
            btn_name = self._TRACK_PIPELINE_RUN_BUTTONS.get(pipeline_id)
            if btn_name is not None:
                getattr(self, btn_name).click()
            return
        self._focus_pipeline(pipeline_id)
        self._plots_stack.setCurrentIndex(1)
        scroll_to_top(self._pipeline_scroll)
        # Again once the shown/hidden groups have been laid out.
        QTimer.singleShot(0, lambda: scroll_to_top(self._pipeline_scroll))

    def _focus_pipeline(self, pipeline_id: str):
        """Show only the group box relevant to ``pipeline_id``, hide the rest."""
        from behav3d.napari.analysis_guided_copy import TRACK_PLOT_PIPELINES
        visible = {
            "track_diagnostics": {self.grp_diag},
            "track_exemplars": {self.grp_exemplar},
            "track_feature_heatmap": {self.grp_feature_heatmap},
            "track_proportions": {self.grp_track_proportions},
            "track_transition_analysis": {self.grp_transition_analysis},
            "track_comparison": {self.grp_track_comparison},
            "track_contact": {self.grp_contact_analysis},
        }.get(pipeline_id, set())
        for group in (self.grp_diag, self.grp_exemplar, self.grp_feature_heatmap,
                      self.grp_track_proportions, self.grp_transition_analysis,
                      self.grp_track_comparison, self.grp_contact_analysis):
            group.setVisible(group in visible)
        title = next(
            (s["title"] for s in TRACK_PLOT_PIPELINES if s["id"] == pipeline_id), ""
        )
        self._pipeline_title.setText(title)

    def _open_plotting_page(self):
        """Entry card Start: jump to the isolated plotting page, reset to the
        report list."""
        self._plots_stack.setCurrentIndex(0)
        self._pipeline_title.setText("")
        self._subtab_stack.setCurrentIndex(1)
        self._plotting_header.show()
        scroll_to_top(self._plots_stack.widget(0))

    def _plotting_back(self):
        """Contextual Back inside the plotting page: report settings → report
        list; report list → clustering settings."""
        if self._plots_stack.currentIndex() == 1:
            self._plots_stack.setCurrentIndex(0)
            self._pipeline_title.setText("")
        else:
            self._subtab_stack.setCurrentIndex(0)
            self._plotting_header.hide()

    # ── Toggle helpers ───────────────────────────────────────────────────

    def _toggle_pretrained_mode(self, checked: bool):
        """Hide the track-clustering block and the train classifier box when
        apply-pretrained mode is active."""
        self.grp_track.setVisible(not checked)
        self.grp3.setVisible(not checked)
        self.grp_apply_pretrained.setVisible(checked)

    def _on_clustering_family_changed(self, *_args):
        """Top-level method dropdown changed by the user → apply mode."""
        self._apply_clustering_family_mode(self.combo_clustering_family.currentData())

    def _on_run_legacy_toggled(self, checked: bool):
        """'Advanced: run legacy BEHAV3D algorithm' toggled → apply mode + disclaimer."""
        self._apply_clustering_family_mode(self.combo_clustering_family.currentData())
        if checked:
            self._show_original_dtw_disclaimer()

    def _on_exact_settings_toggled(self, checked: bool):
        """'Use exact original BEHAV3D settings' toggled → show/hide the shared
        Trajectory Features selector (legacy's custom-columns path)."""
        self._apply_clustering_family_mode(self.combo_clustering_family.currentData())

    def _on_use_state_features_preset_toggled(self, checked: bool):
        """'Use features used in behavioral state clustering' toggled → locks
        (for display) the Trajectory Features selector to the state model's own
        feature columns. The actual clustering dispatch (_dispatch_track_cluster)
        bypasses this selector entirely when checked, clustering directly on the
        saved behavioral-state h5ad with its exact HMM preprocessing instead."""
        sel = self.traj_feature_selector
        sel.setEnabled(not checked)
        if checked:
            # Remember the hand-picked selection: the preset overwrites the picker.
            if self._picker_before_preset is None and not sel.is_populating():
                self._picker_before_preset = (
                    sel.params(),
                    sel.chk_tracklet_net_disp.isChecked(),
                    sel.chk_tracklet_net_disp_sq.isChecked(),
                )
            self._apply_state_features_preset()
            # position_x/y/z aren't retained in the saved behavioral-states h5ad,
            # so the full-tracklet displacement features can't be computed under
            # this preset; setEnabled(False) above already greys them out, but
            # clear them too so a stale checked state doesn't silently persist.
            self.traj_feature_selector.chk_tracklet_net_disp.setChecked(False)
            self.traj_feature_selector.chk_tracklet_net_disp_sq.setChecked(False)
        else:
            self.lbl_state_features_preset.hide()
            traj_params, tracklet, tracklet_sq = self._picker_fallback()
            self._picker_before_preset = None
            sel.set_params(traj_params)
            sel.set_tracklet_features(tracklet, tracklet_sq)

    def _picker_fallback(self, ct: str = None) -> tuple:
        """Trajectory Features selection to use while the state-features preset is
        off: the selection from before the preset was ticked, else the saved one,
        else the defaults. Returns (selector params, tracklet, tracklet_squared)."""
        if self._picker_before_preset is not None:
            return self._picker_before_preset
        ct = ct or self._cell_type()
        cfg = (
            getattr(self.metadata_loader, "behav3d_parameters", {})
            .get("track_classification", {}).get(ct, {})
        )
        traj_params = dict(cfg.get("trajectory_features") or {})
        traj_params.setdefault("features", sorted(_DEFAULT_TRAJECTORY_FEATURES))
        traj_params.setdefault("binary_features", sorted(_DEFAULT_TRAJECTORY_BINARY_FEATURES))
        return (
            traj_params,
            bool(cfg.get("include_tracklet_net_displacement", True)),
            bool(cfg.get("include_tracklet_net_displacement_squared", False)),
        )

    def _apply_state_features_preset(self):
        """Populate the (locked) Trajectory Features selector display and the
        preset label with the state model's own feature columns, for the user's
        benefit -- dispatch itself (_dispatch_track_cluster) does not read this
        selector when the preset is checked; see _behavioral_states_available /
        use_state_preset there."""
        cont_cols, binary_cols = self._state_model_feature_columns()
        self.traj_feature_selector.set_params({
            "features": cont_cols,
            "binary_features": binary_cols,
        })
        if not cont_cols and not binary_cols:
            self.lbl_state_features_preset.setText(
                "No behavioral-state feature set found for this cell type "
                "(run State Classification first)."
            )
        else:
            self.lbl_state_features_preset.setText("\n".join([
                f"Continuous features ({len(cont_cols)}): {', '.join(sorted(cont_cols)) or '—'}",
                f"Binary features ({len(binary_cols)}): {', '.join(sorted(binary_cols)) or '—'}",
            ]))
        self.lbl_state_features_preset.show()
        self._update_track_config_summary()

    def _behavioral_states_available(self, ct: Optional[str] = None) -> bool:
        """Whether a behavioral-states h5ad exists on disk for the given (or
        current) cell type -- i.e. whether State Classification has been run."""
        ct = ct if ct is not None else self._cell_type()
        if not ct:
            return False
        states_path = self._state_adata_path(ct)
        return bool(states_path and states_path.exists())

    def _state_model_feature_columns(self) -> tuple:
        """Continuous/binary feature column names the current cell type's
        behavioral-state model was built from -- what the 'Use features used in
        behavioral state clustering' checkbox (and the old, removed State-based
        'dtw features' Basis) feeds into `resolve_state_feature_matrix`, read
        directly from the saved h5ad's preprocessing metadata without loading
        the full matrix."""
        ct = self._cell_type()
        if not self._behavioral_states_available(ct):
            return [], []
        state_path = self._state_adata_path(ct)
        try:
            import anndata as ad
            from behav3d.core.h5_access import H5Busy, h5_access

            # Read what we need and close the backed handle inside the lock: left
            # open it blocks rewriting the file on Windows and is a live reader
            # while a clustering run overwrites it.
            try:
                with h5_access(blocking=False):
                    light = _read_h5ad_light_meta(state_path)
                    if light is not None:
                        pre, all_var_names, obs_columns = light
                        pre = pre or {}
                    else:
                        adata = ad.read_h5ad(str(state_path), backed="r")
                        try:
                            pre = adata.uns.get("preprocessing", {}) or {}
                            all_var_names = [str(v) for v in adata.var_names]
                            obs_columns = set(adata.obs.columns)
                        finally:
                            if getattr(adata, "isbacked", False):
                                adata.file.close()
            except H5Busy:
                return [], []  # file is being written; hint is retried on next refresh
            var_names = set(all_var_names)

            def _as_list(value):
                # Lists round-trip through h5ad as numpy arrays, whose
                # truthiness is ambiguous for more than one element -- so
                # `value or fallback` can't be used directly here (mirrors
                # dtw.resolve_state_feature_matrix's own _as_list).
                if value is None:
                    return []
                return [str(v) for v in np.atleast_1d(np.asarray(value, dtype=object)).tolist()]

            cont_source = (
                _as_list(pre.get("continuous_feature_cols"))
                or _as_list(pre.get("kept_features"))
                or all_var_names
            )
            cont_cols = [str(c) for c in cont_source if str(c) in var_names]
            binary_cols = [
                str(c) for c in _as_list(pre.get("binary_cols_to_merge"))
                if str(c) in obs_columns
            ]
            return cont_cols, binary_cols
        except Exception as exc:
            self._log(f"⚠ Could not resolve behavioral-state features: {exc}")
            return [], []

    def _apply_clustering_controls_mode(self, *_args):
        """Update visibility of basis/method-specific controls (Linkage vs Bouts
        linkage vs Leiden neighbors/resolution; DTW-only technical controls vs
        bouts feature toggles). Covers State-based and the new (non-legacy)
        Feature-based pipeline; legacy Feature-based is handled entirely by
        _apply_clustering_family_mode."""
        is_state_based = self.combo_clustering_family.currentData() == "state_based"
        is_bouts = is_state_based and self._basis() == "bouts"
        is_leiden = self.combo_clustering_method.currentText() == "leiden"

        self._n_clusters_frame.setVisible(not is_leiden)
        self._leiden_frame.setVisible(is_leiden)
        self._dtw_linkage_frame.setVisible(not is_leiden and not is_bouts)
        self._bouts_linkage_frame.setVisible(not is_leiden and is_bouts)

        # Trim mode / divide-long-tracks apply to both bases, so they stay visible
        # regardless of is_bouts. Parallel/save-distance-matrix are DTW-distance-matrix
        # specific and bouts' own feature toggles are bouts-only.
        self._dtw_technical_frame.setVisible(not is_bouts)
        self._dtw_umap_frame.setVisible(not is_bouts)
        self._dtw_features_frame.setVisible(self._track_input_is_features())
        self._bouts_frame.setVisible(is_bouts)

        self.btn_run_track.setText(
            "▶ Run Bout/Proportion Clustering" if is_bouts else "▶ Run Track Clustering"
        )
        self._update_diag_umap_mode()

    def _update_diag_umap_mode(self):
        """Show the Diagnostic UMAP settings and button where UMAP is display only.

        Hidden for bouts (no UMAP of distances). For the original method UMAP
        decides the clusters, so a note replaces the controls.
        """
        if not hasattr(self, "_diag_umap_frame"):
            return
        is_feature_based = self.combo_clustering_family.currentData() == "feature_based"
        is_legacy = is_feature_based and self.chk_run_legacy_behav3d.isChecked()
        is_bouts = (not is_feature_based) and self._basis() == "bouts"
        show_controls = not (is_legacy or is_bouts)
        self._diag_umap_frame.setVisible(show_controls)
        self.btn_umap_only.setVisible(show_controls)
        cart = getattr(self, "report_cart_buttons", {}).get("track_umap")
        if cart is not None:
            cart.setVisible(show_controls)
        self.btn_view_umap.setVisible(show_controls)
        self._diag_umap_legacy_note.setVisible(is_legacy)

    def _shows_feature_selector(self, family: Optional[str] = None) -> bool:
        """Whether the Trajectory Features selector is the active input for
        clustering: Feature-based mode, and not legacy-with-exact-settings (which
        uses a fixed, hardcoded feature set instead of the selector)."""
        family = family if family is not None else self.combo_clustering_family.currentData()
        is_feature_based = family == "feature_based"
        is_legacy = is_feature_based and self.chk_run_legacy_behav3d.isChecked()
        exact_settings = self.chk_use_exact_original_settings.isChecked()
        return is_feature_based and not (is_legacy and exact_settings)

    def _tracklet_displacement_feature_names(self):
        names = []
        if self.traj_feature_selector.chk_tracklet_net_disp.isChecked():
            names.append("net_displacement_tracklet")
        if self.traj_feature_selector.chk_tracklet_net_disp_sq.isChecked():
            names.append("net_displacement_tracklet_squared")
        return names

    def _update_track_config_summary(self):
        """Mirror StateClassificationSubTab._update_config_summary: show which
        features (and preprocessing) feed feature-based trajectory clustering,
        so the choices made in Trajectory Features are visible at a glance."""
        if not self._shows_feature_selector():
            self.traj_config_summary_label.hide()
            return
        if self.chk_use_state_features_preset.isChecked() and self._behavioral_states_available():
            cont_cols, binary_cols = self._state_model_feature_columns()
            lines = [
                "Using the behavioral-state model's own features AND its exact "
                "saved scaling (reuses the HMM preprocessing) -- capping/"
                "log-scale/window/smoothing settings below do not apply.",
                f"Continuous features ({len(cont_cols)}): {', '.join(sorted(cont_cols)) or '—'}",
                f"Binary features ({len(binary_cols)}): {', '.join(sorted(binary_cols)) or '—'}",
            ]
            self.traj_config_summary_label.setText("\n".join(lines))
            self.traj_config_summary_label.show()
            return
        p = self.traj_feature_selector.params()
        lo = p["lower_quantile_cap"]
        hi = p["upper_quantile_cap"]
        capping = (
            f"lower={lo if lo is not None else 0.0:.2f}, upper={hi if hi is not None else 1.0:.2f}"
            if (lo is not None or hi is not None) else "none"
        )
        lines = [
            f"Timepoint features ({len(p['features'])}): {', '.join(sorted(p['features'])) or '—'}",
            f"Binary features ({len(p['binary_features'])}): {', '.join(sorted(p['binary_features'])) or '—'}",
            f"Window features: {', '.join(p['additional_window_features']) or '—'}  |  "
            f"Window size: {p['window_features_window']}",
            f"Full-tracklet features: {', '.join(self._tracklet_displacement_feature_names()) or '—'}",
            f"Smoothing window: {p['feature_smoothing_window']}",
            f"Log-scaled: {', '.join(sorted(p['log_scale_features'])) or '—'}",
            f"Quantile capping: {capping}",
            f"Start offset: {p['start_offset']}",
        ]
        self.traj_config_summary_label.setText("\n".join(lines))
        self.traj_config_summary_label.show()

    def _apply_clustering_family_mode(self, family: str):
        """Update visibility of UI sections for State-based vs Feature-based mode,
        and (within Feature-based) the new DTW+Agglomerative/Leiden pipeline vs.
        the legacy DTW+UMAP+KMeans one (Advanced Configuration's "Advanced: run
        legacy BEHAV3D algorithm" toggle)."""
        is_feature_based = family == "feature_based"
        is_legacy = is_feature_based and self.chk_run_legacy_behav3d.isChecked()
        shows_feature_selector = self._shows_feature_selector(family)
        states_available = self._behavioral_states_available()
        show_state_preset = shows_feature_selector and states_available

        self._basis_row.setVisible(not is_feature_based)
        self._method_row.setVisible(not is_legacy)
        self._basis_method_frame.setVisible(not is_legacy)

        # Don't leave the preset silently "checked but hidden and pointing at
        # nothing" once its prerequisite disappears (cell type switched, states
        # cleared) -- mirrors the force-lock/reset precedent already applied to
        # combo_clustering_family in _check_prerequisites. Not blockSignals'd:
        # the toggle handler's side effects (unlock the feature selector, hide
        # its label) are wanted here.
        if shows_feature_selector and not states_available and self.chk_use_state_features_preset.isChecked():
            self.chk_use_state_features_preset.setChecked(False)

        self._state_features_preset_frame.setVisible(show_state_preset)
        self._traj_features_section.setVisible(shows_feature_selector)

        # Full-tracklet net displacement needs position_x/y/z, which the
        # state-features preset's saved h5ad doesn't retain -- keep it in sync
        # with the preset, same force-reset precedent as above.
        if show_state_preset and self.chk_use_state_features_preset.isChecked():
            self.traj_feature_selector.setEnabled(False)
            self.traj_feature_selector.chk_tracklet_net_disp.setChecked(False)
            self.traj_feature_selector.chk_tracklet_net_disp_sq.setChecked(False)
        elif shows_feature_selector:
            self.traj_feature_selector.setEnabled(True)

        self._feature_based_sep.setVisible(is_feature_based)
        self._feature_based_frame.setVisible(is_feature_based)
        self._legacy_settings_frame.setVisible(is_legacy)

        if shows_feature_selector:
            if not self._last_selector_populated_ct_matches():
                self._populate_trajectory_feature_selector()
            if show_state_preset and self.chk_use_state_features_preset.isChecked():
                self._apply_state_features_preset()

        if is_legacy:
            self._n_clusters_frame.setVisible(True)
            for frame in (
                self._dtw_linkage_frame, self._bouts_linkage_frame, self._leiden_frame,
                self._bouts_frame, self._dtw_technical_frame, self._dtw_umap_frame,
                self._dtw_features_frame,
            ):
                frame.setVisible(False)
            self.btn_run_track.setText("▶ Run Feature-based BEHAV3D Clustering")
        elif is_feature_based:
            self.btn_run_track.setText("▶ Run Track Clustering")
            self._apply_clustering_controls_mode()
        else:
            self._apply_track_input_mode()

        self._update_diag_umap_mode()
        self._update_track_config_summary()

    def _basis(self) -> str:
        """Basis code for State-based clustering: 'dtw' or 'bouts'."""
        return self.combo_trajectory_basis.currentText() or "dtw"

    def _set_basis(self, code: str) -> None:
        if code in ("dtw", "bouts"):
            self.combo_trajectory_basis.setCurrentText(code)

    @staticmethod
    def _saved_basis_code(cfg: dict):
        """State-based Basis value from a saved config (pre-merge 'features only'
        source configs are migrated separately, onto clustering_family/
        run_legacy_behav3d, in _populate_track_settings). The removed 'dtw
        features' Basis -- now covered by Feature-based's 'Use features used in
        behavioral state clustering' checkbox -- resolves to 'dtw' for backward
        compatibility with older saved configs."""
        if not cfg:
            return None
        basis = cfg.get("trajectory_basis")
        if basis == "dtw features":
            return "dtw"
        return basis if basis in ("dtw", "bouts") else None

    def _track_input_is_features(self) -> bool:
        """Whether the Trajectory Features selector feeds clustering directly:
        Feature-based mode, new (non-legacy) pipeline."""
        return (
            self.combo_clustering_family.currentData() == "feature_based"
            and not self.chk_run_legacy_behav3d.isChecked()
        )

    def _apply_track_input_mode(self, *_):
        """State-based mode: refresh basis/method-dependent visibility and the
        max trajectory size hint."""
        self._apply_clustering_controls_mode()
        self._apply_max_trajectory_size(self._cell_type())

    def _last_selector_populated_ct_matches(self) -> bool:
        return getattr(self, "_selector_ct", None) == self._cell_type()

    def _populate_trajectory_feature_selector(self):
        ct = self._cell_type()
        out = self._out_dir()
        if not ct or not out:
            return
        from behav3d.analysis.behavior.state.utils import _resolve_positions_csv_path
        try:
            csv_path = _resolve_positions_csv_path(output_dir=str(out), cell_type=ct)
        except Exception:
            csv_path = None
        cfg = (
            getattr(self.metadata_loader, "behav3d_parameters", {})
            .get("track_classification", {}).get(ct, {}).get("trajectory_features", {})
        )
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        try:
            self.traj_feature_selector.populate(csv_path, metadata=md, cfg=cfg)
        except Exception as exc:
            self._log(f"⚠ Could not list trajectory features: {exc}")
        self._selector_ct = ct

    def _model_has_states(self) -> bool:
        """Whether the loaded trajectory model was built on behavioral states."""
        if self._track_adata is None:
            return False
        meta = self._track_adata.uns.get("dtai_trajectory_clustering", {}) or {}
        return bool(meta.get("has_behavioral_states", True))

    def _per_timepoint_adata_path(self, ct: str, adata_tracks=None) -> Optional[Path]:
        """Per-timepoint h5ad the trajectories were built from: the behavioral-state
        file, or the features-only trajectory-features file."""
        adata_tracks = adata_tracks if adata_tracks is not None else self._track_adata
        if adata_tracks is not None:
            meta = adata_tracks.uns.get("dtai_trajectory_clustering", {}) or {}
            src = meta.get("source_adata_full_path")
            if src and Path(str(src)).exists():
                return Path(str(src))
        state = self._state_adata_path(ct) if ct else None
        if state and state.exists():
            return state
        out = self._out_dir()
        if out and ct:
            from behav3d.analysis.behavior.track.trajectory_features import find_trajectory_feature_adata_path
            feat = find_trajectory_feature_adata_path(str(out), ct)
            if feat.exists():
                return feat
        return state

    def _show_original_dtw_disclaimer(self):
        """Warn the user that the original BEHAV3D DTW pipeline requires equal-length tracks."""
        if getattr(self, '_hide_original_dtw_disclaimer', False):
            return

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Warning)
        msg_box.setWindowTitle("Track length requirement")
        msg_box.setText(
            "The original feature-based BEHAV3D DTW pipeline requires that all tracks "
            "be of the same length for a reliable result.\n\n"
            "If your tracks are not all the same length, please go back to the "
            "Filtering tab and filter/trim them to a uniform length before running "
            "this analysis."
        )
        
        cb = QCheckBox("Don't show again")
        msg_box.setCheckBox(cb)
        msg_box.exec_()
        
        if cb.isChecked():
            self._hide_original_dtw_disclaimer = True

    # ── Browse helpers ───────────────────────────────────────────────────

    def _browse_pretrained_clf(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Select Classifier", "", "Pickle Files (*.pkl)"
        )
        if fpath:
            self.le_pretrained_clf_path.setText(fpath)

    def _browse_pretrained_states(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Select Behavioral States", "", "H5AD Files (*.h5ad)"
        )
        if fpath:
            self.le_pretrained_states_path.setText(fpath)

    def _browse_apply_clf(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Select Classifier", "", "Pickle Files (*.pkl)"
        )
        if fpath:
            self.le_apply_clf_path.setText(fpath)

    def _browse_apply_states(self):
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Select Behavioral States", "", "H5AD Files (*.h5ad)"
        )
        if fpath:
            self.le_apply_states_path.setText(fpath)

    # ── Config persistence / restoration ────────────────────────────────────

    def _collect_track_params(self, ct: str) -> dict:
        sel = self.traj_feature_selector
        if self.chk_use_state_features_preset.isChecked():
            # The selector shows the state model's features; keep the hand-picked ones.
            traj_params, tracklet, tracklet_sq = self._picker_fallback(ct)
        else:
            traj_params = sel.params()
            tracklet = sel.chk_tracklet_net_disp.isChecked()
            tracklet_sq = sel.chk_tracklet_net_disp_sq.isChecked()
        return {
            "behavioral_trajectory_size": int(self.spin_traj_size.value()),
            "n_clusters":                 int(self.spin_n_clusters.value()),
            "trajectory_basis":           self._basis(),
            "trajectory_features":        traj_params,
            "linkage":                    self.combo_linkage.currentText(),
            "clustering_method":          self.combo_clustering_method.currentText(),
            "leiden_n_neighbors":         int(self.spin_leiden_neighbors.value()),
            "leiden_resolution":          float(self.spin_leiden_resolution.value()),
            "bouts_linkage":              self.combo_bouts_linkage.currentText(),
            "bouts_use_fractions":        self.chk_bouts_use_fractions.isChecked(),
            "bouts_use_bout_stats":       self.chk_bouts_use_bout_stats.isChecked(),
            "bouts_use_transitions":      self.chk_bouts_use_transitions.isChecked(),
            "bouts_use_ngrams":           self.chk_bouts_use_ngrams.isChecked(),
            "bouts_do_pca":               self.chk_bouts_do_pca.isChecked(),
            "bouts_use_clr":              self.chk_bouts_use_clr.isChecked(),
            "bouts_log_bout_length":      self.chk_bouts_log_bout_length.isChecked(),
            "bouts_block_scaling":        self.chk_bouts_block_scaling.isChecked(),
            "bouts_drop_redundant":       self.chk_bouts_drop_redundant.isChecked(),
            "trajectory_trim_mode":       self.combo_trim.currentText(),
            "split_long_tracks":          self.chk_split_long_tracks.isChecked(),
            "include_tracklet_net_displacement": tracklet,
            "include_tracklet_net_displacement_squared": tracklet_sq,
            "parallel":                   self.chk_parallel.isChecked(),
            "save_distance_matrix":       self.chk_save_dist.isChecked(),
            "random_state":               int(self.spin_seed.value()),
            "clustering_family":          self.combo_clustering_family.currentData(),
            "run_legacy_behav3d":         self.chk_run_legacy_behav3d.isChecked(),
            "use_state_features_preset":  self.chk_use_state_features_preset.isChecked(),
            "use_exact_original_settings": self.chk_use_exact_original_settings.isChecked(),
            "umap_n_neighbors":           int(self.spin_umap_neighbors.value()),
            "umap_min_dist":              float(self.spin_umap_min_dist.value()),
            "dtw_umap_n_neighbors":       int(self.spin_dtw_umap_neighbors.value()),
            "dtw_umap_min_dist":          float(self.spin_dtw_umap_min_dist.value()),
            "dtw_umap_spread":            float(self.spin_dtw_umap_spread.value()),
            "binary_feature_weight":      float(self.spin_binary_weight.value()),
            "rf_n_estimators":            int(self.spin_track_n_est.value()),
            "rf_max_depth":               int(self.spin_track_max_depth.value()),
            "rf_test_size_pct":           float(self.spin_track_test_pct.value()),
            "rf_min_samples_leaf":        int(self.spin_track_min_leaf.value()),
            "rf_min_samples_split":       int(self.spin_track_min_split.value()),
            "rf_max_features":            self.combo_track_max_features.currentText(),
            "rf_n_jobs":                  int(self.spin_track_n_jobs.value()),
        }

    def _persist_track_cfg(self, ct: str):
        params = getattr(self.metadata_loader, "behav3d_parameters", None)
        if not isinstance(params, dict):
            return
        params.setdefault("track_classification", {})[ct] = self._collect_track_params(ct)
        _save_behav3d_params(self.metadata_loader, self._out_dir)

    def _populate_track_settings(self, ct: str):
        cfg = getattr(self.metadata_loader, "behav3d_parameters", {}).get("track_classification", {}).get(ct, {})
        # Per cell type, with defaults when nothing is saved, so a cell type
        # without saved settings doesn't inherit the previous one's ticks.
        self._picker_before_preset = None
        self.chk_use_state_features_preset.blockSignals(True)
        self.chk_use_state_features_preset.setChecked(bool(cfg.get("use_state_features_preset", False)))
        self.chk_use_state_features_preset.blockSignals(False)
        self.traj_feature_selector.set_tracklet_features(
            cfg.get("include_tracklet_net_displacement", True),
            cfg.get("include_tracklet_net_displacement_squared", False),
        )
        if not cfg:
            return
        if "behavioral_trajectory_size" in cfg:
            self.spin_traj_size.setValue(int(cfg["behavioral_trajectory_size"]))
        if "n_clusters" in cfg:
            self.spin_n_clusters.setValue(int(cfg["n_clusters"]))
        raw_saved_basis = cfg.get("trajectory_basis")
        saved_basis = self._saved_basis_code(cfg)
        if saved_basis:
            self._set_basis(saved_basis)
            if raw_saved_basis == "dtw features":
                self._log(
                    "ℹ Saved config used the removed 'dtw features' Basis; falling back to "
                    "'dtw'. To reproduce it, switch to Feature-based and check 'Use features "
                    "used in behavioral state clustering' instead."
                )
        if "linkage" in cfg:
            self.combo_linkage.setCurrentText(cfg["linkage"])
        if "clustering_method" in cfg:
            self.combo_clustering_method.setCurrentText(cfg["clustering_method"])
        if "leiden_n_neighbors" in cfg:
            self.spin_leiden_neighbors.setValue(int(cfg["leiden_n_neighbors"]))
        if "leiden_resolution" in cfg:
            self.spin_leiden_resolution.setValue(float(cfg["leiden_resolution"]))
        if "bouts_linkage" in cfg:
            self.combo_bouts_linkage.setCurrentText(cfg["bouts_linkage"])
        if "bouts_use_fractions" in cfg:
            self.chk_bouts_use_fractions.setChecked(bool(cfg["bouts_use_fractions"]))
        if "bouts_use_bout_stats" in cfg:
            self.chk_bouts_use_bout_stats.setChecked(bool(cfg["bouts_use_bout_stats"]))
        if "bouts_use_transitions" in cfg:
            self.chk_bouts_use_transitions.setChecked(bool(cfg["bouts_use_transitions"]))
        if "bouts_use_ngrams" in cfg:
            self.chk_bouts_use_ngrams.setChecked(bool(cfg["bouts_use_ngrams"]))
        if "bouts_do_pca" in cfg:
            self.chk_bouts_do_pca.setChecked(bool(cfg["bouts_do_pca"]))
        if "bouts_use_clr" in cfg:
            self.chk_bouts_use_clr.setChecked(bool(cfg["bouts_use_clr"]))
        if "bouts_log_bout_length" in cfg:
            self.chk_bouts_log_bout_length.setChecked(bool(cfg["bouts_log_bout_length"]))
        if "bouts_block_scaling" in cfg:
            self.chk_bouts_block_scaling.setChecked(bool(cfg["bouts_block_scaling"]))
        if "bouts_drop_redundant" in cfg:
            self.chk_bouts_drop_redundant.setChecked(bool(cfg["bouts_drop_redundant"]))
        self._apply_clustering_controls_mode()
        if "trajectory_trim_mode" in cfg:
            self.combo_trim.setCurrentText(cfg["trajectory_trim_mode"])
        if "split_long_tracks" in cfg:
            self.chk_split_long_tracks.setChecked(bool(cfg["split_long_tracks"]))
        if "parallel" in cfg:
            self.chk_parallel.setChecked(bool(cfg["parallel"]))
        if "save_distance_matrix" in cfg:
            self.chk_save_dist.setChecked(bool(cfg["save_distance_matrix"]))
        if "random_state" in cfg:
            self.spin_seed.setValue(int(cfg["random_state"]))
        if "umap_n_neighbors" in cfg:
            self.spin_umap_neighbors.setValue(int(cfg["umap_n_neighbors"]))
        if "umap_min_dist" in cfg:
            self.spin_umap_min_dist.setValue(float(cfg["umap_min_dist"]))
        # Spread first: it caps min_dist's maximum.
        if "dtw_umap_spread" in cfg:
            self.spin_dtw_umap_spread.setValue(float(cfg["dtw_umap_spread"]))
        if "dtw_umap_n_neighbors" in cfg:
            self.spin_dtw_umap_neighbors.setValue(int(cfg["dtw_umap_n_neighbors"]))
        if "dtw_umap_min_dist" in cfg:
            self.spin_dtw_umap_min_dist.setValue(float(cfg["dtw_umap_min_dist"]))
        if "binary_feature_weight" in cfg:
            self.spin_binary_weight.setValue(float(cfg["binary_feature_weight"]))
        if "rf_n_estimators" in cfg:
            self.spin_track_n_est.setValue(int(cfg["rf_n_estimators"]))
        if "rf_max_depth" in cfg:
            self.spin_track_max_depth.setValue(int(cfg["rf_max_depth"]))
        if "rf_test_size_pct" in cfg:
            self.spin_track_test_pct.setValue(float(cfg["rf_test_size_pct"]))
        if "rf_min_samples_leaf" in cfg:
            self.spin_track_min_leaf.setValue(int(cfg["rf_min_samples_leaf"]))
        if "rf_min_samples_split" in cfg:
            self.spin_track_min_split.setValue(int(cfg["rf_min_samples_split"]))
        if "rf_max_features" in cfg:
            self.combo_track_max_features.setCurrentText(cfg["rf_max_features"])
        if "rf_n_jobs" in cfg:
            self.spin_track_n_jobs.setValue(int(cfg["rf_n_jobs"]))

        if "use_exact_original_settings" in cfg:
            self.chk_use_exact_original_settings.blockSignals(True)
            self.chk_use_exact_original_settings.setChecked(bool(cfg["use_exact_original_settings"]))
            self.chk_use_exact_original_settings.blockSignals(False)

        raw_family = cfg.get("clustering_family")
        if raw_family not in ("state_based", "feature_based") and "use_original" in cfg:
            # Migrate configs saved before the clustering_family dropdown existed,
            # when there was only a single "use original BEHAV3D" boolean toggle.
            raw_family = "feature_based" if bool(cfg["use_original"]) else "state_based"
            if raw_family == "feature_based":
                self.chk_use_exact_original_settings.setChecked(True)

        # Migrate configs saved before "Trajectories from" and "Trajectory
        # clustering method" were merged into a single clustering_family control.
        raw_basis = cfg.get("trajectory_basis")
        was_features_only = raw_basis == "features only" or cfg.get("trajectory_input") == "features"
        if raw_family == "feature_based":
            # Pre-merge, any Feature-based selection always meant the legacy
            # DTW+UMAP+KMeans algorithm.
            family = "feature_based"
            run_legacy = True
        elif raw_family == "state_based" and was_features_only:
            # Pre-merge "state_based" + "Trajectories from: Features only" always
            # meant the new DTW+Agglomerative/Leiden pipeline on raw features.
            family = "feature_based"
            run_legacy = False
        else:
            family = raw_family
            run_legacy = None
        if "run_legacy_behav3d" in cfg:
            # New-format config: explicit value takes precedence over the migration guess.
            run_legacy = bool(cfg["run_legacy_behav3d"])
        if run_legacy is not None:
            self.chk_run_legacy_behav3d.blockSignals(True)
            self.chk_run_legacy_behav3d.setChecked(run_legacy)
            self.chk_run_legacy_behav3d.blockSignals(False)

        if family in ("state_based", "feature_based"):
            self.combo_clustering_family.blockSignals(True)
            self.combo_clustering_family.setCurrentIndex(
                self.combo_clustering_family.findData(family)
            )
            self.combo_clustering_family.blockSignals(False)
            self._apply_clustering_family_mode(family)

    # ── Metadata / reload ────────────────────────────────────────────────

    def on_metadata_updated(self):
        self._reload()

    def _update_timepoint_time_labels(self, *_):
        metadata = getattr(self.metadata_loader, "metadata", None)
        self.lbl_traj_size_time.setText(
            format_timepoints_as_time(self.spin_traj_size.value(), metadata)
        )

    def _reload(self):
        self._update_timepoint_time_labels()
        ct = self._cell_type()
        self._queue_report_settings_restore(ct)
        if not ct:
            self._track_adata = None
            self._track_adata_load_error = None
            self._refresh_buttons()
            return

        # ── Fast synchronous phase (main thread) ──────────────────────────
        path = self._track_adata_path(ct)

        # Auto-fill classifier path if .pkl exists
        clf_path = self._track_classifier_path(ct)
        if clf_path and clf_path.exists():
            self.le_apply_clf_path.setText(str(clf_path))
            self.le_pretrained_clf_path.setText(str(clf_path))

        # Auto-fill states path from State Classification output
        states_path = self._state_adata_path(ct)
        if states_path and states_path.exists():
            self.le_apply_states_path.setText(str(states_path))
            self.le_pretrained_states_path.setText(str(states_path))

        self._selector_ct = None
        self._populate_track_settings(ct)
        self._check_prerequisites()
        if self._track_input_is_features() and not self._last_selector_populated_ct_matches():
            self._populate_trajectory_feature_selector()
        self._apply_max_trajectory_size(ct)
        self._update_view_buttons()
        self._update_bp_buttons()

        # The track h5ad can be multi-GB; re-reading it on every refresh (cell
        # type change, tab entry) is what made revisits slow. Keep the loaded copy
        # while the file on disk is the same version (a run that rewrites it
        # changes mtime/size, so it still reloads); otherwise reset it so buttons
        # reflect the "not yet loaded" state immediately.
        have_file = bool(path and path.exists())
        key = _file_key(path) if have_file else None
        reuse = (
            self._track_adata is not None and key is not None and key == self._track_adata_key
        )
        if not reuse:
            self._track_adata = None
            self._track_adata_key = None
            self._track_adata_load_error = None
        self._refresh_buttons()

        if not have_file:
            self._preload_loader.invalidate()
            return
        if reuse:
            return
        if self._wait_for_rewrite("track_model", ct):
            self._preload_loader.invalidate()
            return

        # ── Slow async phase (background thread) ──────────────────────────
        # A newer request supersedes an in-flight one (see _LatestOnlyLoader), so
        # rapid cell-type / tab switches can never deliver the wrong file.
        out = self._out_dir()

        def _load():
            import h5py
            from behav3d.core.h5_access import h5_access, read_h5ad_locked
            with h5_access():
                if not h5py.is_hdf5(str(path)):
                    raise ValueError(f"Not a valid HDF5 file: {path.name}")
                adata = read_h5ad_locked(path)
            return adata, _backfill_original_behav3d_backprojection(adata, path, out, ct, key)

        def _on_done(result):
            adata, loaded_key = result
            self._track_adata = adata
            self._track_adata_key = loaded_key
            self._refresh_buttons()
            self._update_bp_buttons()
            self._sync_track_cluster_combo(adata)

        def _on_failed(err):
            print(f"[BEHAV3D] Track adata failed to load: {err}")
            self._track_adata_load_error = err
            self._refresh_buttons()

        self._preload_loader.request(
            path, _load, _on_done, _on_failed, desc=f"Loading track classification ({ct})…"
        )

    def _autofill_paths(self, ct: str):
        """Lightweight path auto-fill called on tab switch.

        Only checks whether the states h5ad and classifier pkl exist and fills
        the corresponding line-edit fields.  Avoids the full _reload() cost
        (widget rebuild, prerequisite check, async h5ad load) that is
        unnecessary when switching tabs after a previous _reload already ran.
        """
        if not ct:
            return
        clf_path = self._track_classifier_path(ct)
        if clf_path and clf_path.exists():
            self.le_apply_clf_path.setText(str(clf_path))
            self.le_pretrained_clf_path.setText(str(clf_path))
        states_path = self._state_adata_path(ct)
        if states_path and states_path.exists():
            self.le_apply_states_path.setText(str(states_path))
            self.le_pretrained_states_path.setText(str(states_path))

    # ── Path helpers ─────────────────────────────────────────────────────

    def _out_dir(self) -> Optional[Path]:
        od = getattr(self.metadata_loader, "output_dir", None) if self.metadata_loader else None
        return Path(str(od)).expanduser() if od else None

    def _track_adata_path(self, ct: str) -> Optional[Path]:
        from behav3d.analysis.behavior.track.utils import (
            _peek_track_outfolder,
            get_dtaidistance_track_trajectories_filename,
        )
        out = self._out_dir()
        if not out:
            return None
        d = _peek_track_outfolder(out, ct)
        canonical = d / get_dtaidistance_track_trajectories_filename(ct)
        if canonical.exists():
            return canonical
        if d.exists():
            for f in sorted(d.glob("*.h5ad")):
                return f
        return None

    def _track_diagnostics_qc_dirs(self, traj_dir: Optional[Path]) -> list:
        """All possible diagnostics output folders: the shared clustering/
        folder (dtaidistance and bouts diagnostics both write here),
        clustering/raw/ (bouts clustering/diagnostics report+heatmap PDFs),
        the legacy quality_control/ folder (older dtaidistance runs, before
        diagnostics moved into clustering/), and the original-BEHAV3D
        method's own original_behav3d/ folder (root — Create Diagnostics
        writes there)."""
        if not traj_dir:
            return []
        return [
            traj_dir / "clustering",
            traj_dir / "clustering" / "raw",
            traj_dir / "quality_control",
            traj_dir / "original_behav3d",
        ]

    def _sync_track_cluster_combo(self, adata_tracks) -> None:
        """Repopulate the 'Color by' combo from actual obs columns in adata_tracks."""
        from behav3d.napari._rename_dialog import _track_cluster_col
        primary = _track_cluster_col(adata_tracks)
        if primary is None:
            return
        options = [primary]
        original_col = f"{primary}_original"
        if original_col in adata_tracks.obs.columns:
            options.append(original_col)
        current = self.combo_track_color_by.currentText()
        self.combo_track_color_by.blockSignals(True)
        self.combo_track_color_by.clear()
        self.combo_track_color_by.addItems(options)
        if current in options:
            self.combo_track_color_by.setCurrentText(current)
        self.combo_track_color_by.blockSignals(False)

    def _track_classifier_path(self, ct: str) -> Optional[Path]:
        from behav3d.analysis.behavior.track.utils import (
            _peek_track_outfolder,
            get_track_classifier_filename,
        )
        out = self._out_dir()
        if not out:
            return None
        return (
            _peek_track_outfolder(out, ct) / "classification" / get_track_classifier_filename(ct)
        )

    def _state_adata_path(self, ct: str) -> Optional[Path]:
        """Path to the behavioral states h5ad produced by State Classification."""
        out = self._out_dir()
        if not out:
            return None
        return (
            out / "analysis" / ct / "behavioral_states"
            / f"BEHAV3D_{ct}_behavioral_states.h5ad"
        )

    def _cell_type(self) -> str:
        return self._get_cell_type() if self._get_cell_type else ""

    def _sample(self) -> str:
        txt = self.sample_combo.currentText()
        return "" if txt.startswith("—") else txt

    def _log(self, msg: str):
        from behav3d.napari._background_runner import redispatch_to_gui_thread

        if redispatch_to_gui_thread(self._log, msg):
            return
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        self.log_edit.append(formatted)
        print(formatted)

    # ── Button state management ──────────────────────────────────────────

    def _refresh_buttons(self):
        has_adata = self._track_adata is not None
        self.btn_rename_track.setEnabled(has_adata)
        ct_now = self._cell_type()
        state_path = self._state_adata_path(ct_now) if ct_now else None
        has_state_file = bool(state_path and state_path.exists())
        # The track classifier is trained on state-derived track features.
        state_model = has_adata and self._model_has_states()
        self.btn_train_track.setEnabled(state_model)
        self.btn_apply_track.setEnabled(state_model)
        # Exemplar PDFs draw each track's behavioral-state bar.
        self.btn_exemplars.setEnabled(has_adata and has_state_file)
        # Explain on hover why these stay greyed out.
        state_hint = (
            "Requires behavioral state classification. "
            "Run State Classification to unlock this button."
        )
        cluster_hint = "Run State Trajectory clustering first."
        train_apply_tip = "" if state_model else (
            state_hint + " Then re-run trajectory clustering on the states."
            if has_adata else cluster_hint
        )
        self.btn_train_track.setToolTip(train_apply_tip)
        self.btn_apply_track.setToolTip(train_apply_tip)
        self.btn_exemplars.setToolTip(
            "" if (has_adata and has_state_file)
            else state_hint if not has_state_file
            else cluster_hint
        )
        self.btn_track_proportions.setEnabled(has_adata)
        self.btn_feature_heatmap.setEnabled(has_adata)
        # Checks the file, not the (slow, async) loaded adata, so the entry
        # unlocks as soon as a clustering result is on disk.
        track_path = self._track_adata_path(ct_now) if ct_now else None
        has_trajectory = bool(track_path and track_path.exists())
        self.btn_umap_only.setEnabled(has_trajectory)
        self.btn_umap_only.setToolTip(
            _UMAP_ONLY_TIP if has_trajectory
            else "Run State Trajectory clustering first; this needs the saved clustering result."
        )
        self._plots_entry_btn.setEnabled(has_trajectory)
        self._plots_entry_btn.setToolTip(
            "" if has_trajectory
            else "Run State Trajectory clustering first to generate analysis and plots."
        )
        if has_adata:
            self.rename_track_status.setText(
                f"✅ Track adata loaded: {self._track_adata.n_obs} rows."
            )
        elif self._track_adata_load_error:
            self.rename_track_status.setText(
                f"⚠ Track adata failed to load — re-run clustering. ({self._track_adata_load_error})"
            )
        else:
            self.rename_track_status.setText("ℹ Run clustering first to enable renaming.")
        self._refresh_track_proportion_group_cols()
        self._refresh_contact_columns()
        self._refresh_feature_heatmap_features()
        from behav3d.napari._rename_dialog import _track_cluster_col
        self._refresh_transition_node_order(self._track_adata, _track_cluster_col(self._track_adata))
        self._apply_pending_report_settings()

    def _set_feature_heatmap_picked(self, picked):
        """Set the "Selected features" list (in ``picked``'s order - the plot's row
        order) and put every other candidate back into "Available features", which
        stays alphabetical for browsing."""
        picked = [c for c in dict.fromkeys(picked) if c in self._feature_heatmap_candidates]
        picked_set = set(picked)
        self.list_feature_heatmap_picked.clear()
        self.list_feature_heatmap_picked.addItems(picked)
        self.list_feature_heatmap_available.clear()
        self.list_feature_heatmap_available.addItems(
            [c for c in self._feature_heatmap_candidates if c not in picked_set]
        )
        _fit_list_widget_height(self.list_feature_heatmap_available, max_rows=10)
        _fit_list_widget_height(self.list_feature_heatmap_picked, max_rows=10)
        self._update_feature_heatmap_summary()

    def _feature_heatmap_picked_items(self):
        return _list_widget_items(self.list_feature_heatmap_picked)

    def _restore_feature_heatmap_picked(self, features) -> bool:
        if not self._feature_heatmap_candidates:
            return False
        self._set_feature_heatmap_picked([str(f) for f in features or []])
        return True

    def _feature_heatmap_add_selected(self):
        chosen = [
            self.list_feature_heatmap_available.item(i).text()
            for i in range(self.list_feature_heatmap_available.count())
            if self.list_feature_heatmap_available.item(i).isSelected()
        ]
        if chosen:
            self._set_feature_heatmap_picked(_list_widget_items(self.list_feature_heatmap_picked) + chosen)

    def _feature_heatmap_remove_selected(self):
        remove = {
            self.list_feature_heatmap_picked.item(i).text()
            for i in range(self.list_feature_heatmap_picked.count())
            if self.list_feature_heatmap_picked.item(i).isSelected()
        }
        if remove:
            self._set_feature_heatmap_picked(
                [c for c in _list_widget_items(self.list_feature_heatmap_picked) if c not in remove]
            )

    def _refresh_feature_heatmap_features(self):
        """Fill the feature-heatmap available/selected lists (the clustering's own
        features preselected); keeps the user's picked list and its order when
        nothing changed on disk."""
        ct = self._cell_type()
        out = self._out_dir()
        if not ct or not out or self._track_adata is None:
            self._feature_heatmap_candidates = []
            self._feature_heatmap_cache_key = None
            self._set_feature_heatmap_picked([])
            return
        from behav3d.analysis.behavior.state.utils import _resolve_positions_csv_path
        from behav3d.analysis.behavior.track.utils import _default_behavioral_states_path
        mtimes = []
        for resolve in (
            lambda: _resolve_positions_csv_path(output_dir=str(out), cell_type=ct),
            lambda: _default_behavioral_states_path(str(out), ct),
        ):
            try:
                p = resolve()
                mtimes.append(p.stat().st_mtime if p.exists() else None)
            except Exception:
                mtimes.append(None)
        key = (str(out), ct, id(self._track_adata), tuple(mtimes))
        if key == self._feature_heatmap_cache_key:
            return
        from behav3d.analysis.behavior.track.visualization.plots.feature_heatmap import (
            list_track_feature_candidates,
        )
        try:
            candidates, defaults = list_track_feature_candidates(
                str(out), ct, track_adata=self._track_adata
            )
        except Exception as exc:
            self._log(f"⚠ Could not list features for the heatmap: {exc}")
            candidates, defaults = [], []
        previous_picked = _list_widget_items(self.list_feature_heatmap_picked)
        keep_previous = self._feature_heatmap_cache_key is not None and key[:3] == self._feature_heatmap_cache_key[:3]
        self._feature_heatmap_cache_key = key
        # Available stays alphabetical for easy browsing; Selected keeps the model's
        # own feature order, since that order is the heatmap's plot row order and the
        # user re-arranges it by dragging.
        self._feature_heatmap_candidates = sorted(candidates)
        self._feature_heatmap_defaults = list(defaults)
        candidate_set = set(self._feature_heatmap_candidates)
        picked = (
            [c for c in previous_picked if c in candidate_set]
            if keep_previous and previous_picked else list(defaults)
        )
        self._set_feature_heatmap_picked(picked)

    def _select_feature_heatmap_defaults(self):
        self._set_feature_heatmap_picked(self._feature_heatmap_defaults)

    def _update_feature_heatmap_summary(self):
        """Show which features are currently picked for the Feature Heatmap,
        mirroring config_summary_label / traj_config_summary_label."""
        if not self._feature_heatmap_candidates:
            self.feature_heatmap_summary_label.hide()
            return
        selected = sorted(_list_widget_items(self.list_feature_heatmap_picked))
        self.feature_heatmap_summary_label.setText(
            f"Selected features ({len(selected)}): {', '.join(selected) or '—'}"
        )
        self.feature_heatmap_summary_label.show()

    def _track_proportion_candidate_columns(self):
        cols = []
        added = set()
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        if md is not None and hasattr(md, "columns"):
            for col in md.columns:
                if col in ("exp_nr", "well") or col.endswith("_line_condition"):
                    cols.append(col)
                    added.add(col)
        if self._track_adata is not None:
            for col in self._track_adata.obs.columns:
                if col in added or col.startswith("_") or col in _TECHNICAL_OBS_COLS:
                    continue
                if col in ("exp_nr", "well", "origin_cell_type") or col.endswith("_line_condition"):
                    cols.append(col)
                    added.add(col)
        return cols

    def _refresh_track_proportion_group_cols(self):
        candidate_cols = self._track_proportion_candidate_columns()
        _refill_list_keep_selection(self.list_track_proportion_group_cols, candidate_cols)
        _fit_list_widget_height(self.list_track_proportion_group_cols)

        _refill_list_keep_selection(self.list_contact_group_cols, candidate_cols)
        _fit_list_widget_height(self.list_contact_group_cols)

        _refill_list_keep_selection(self.list_track_comparison_group_cols, candidate_cols)
        _fit_list_widget_height(self.list_track_comparison_group_cols)

        for combo in (
            self.combo_track_proportion_group_x, self.combo_track_proportion_group_y,
            self.combo_contact_group_x, self.combo_contact_group_y,
            self.combo_track_comparison_group_x,
        ):
            prev = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(none)")
            combo.addItems(candidate_cols)
            combo.setCurrentText(prev if prev in (["(none)"] + candidate_cols) else "(none)")
            combo.blockSignals(False)
        self._refresh_track_proportion_group_x_levels()
        self._refresh_track_proportion_group_y_levels()
        self._refresh_contact_group_x_levels()
        self._refresh_contact_group_y_levels()
        self._refresh_track_comparison_group_x_levels()

        prev_cond = self.combo_track_comparison_condition_col.currentText()
        self.combo_track_comparison_condition_col.blockSignals(True)
        self.combo_track_comparison_condition_col.clear()
        self.combo_track_comparison_condition_col.addItems(candidate_cols)
        if prev_cond in candidate_cols:
            self.combo_track_comparison_condition_col.setCurrentText(prev_cond)
        self.combo_track_comparison_condition_col.blockSignals(False)
        self._sync_track_comparison_group_y_text()
        self._refresh_track_comparison_group_levels()

    def _on_track_proportion_group_x_changed(self, _text):
        self._refresh_track_proportion_group_x_levels()

    def _on_track_proportion_group_y_changed(self, _text):
        self._refresh_track_proportion_group_y_levels()

    def _refresh_track_proportion_group_x_levels(self):
        col = self.combo_track_proportion_group_x.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._track_adata,
            h5ad_path=self._track_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_track_proportion_x.set_items(levels)

    def _refresh_track_proportion_group_y_levels(self):
        col = self.combo_track_proportion_group_y.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._track_adata,
            h5ad_path=self._track_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_track_proportion_y.set_items(levels)

    def _on_track_proportion_group_x_conditions_toggled(self, checked: bool):
        self.group_selector_track_proportion_x.setVisible(checked)
        if checked:
            self._refresh_track_proportion_group_x_levels()

    def _on_track_proportion_group_y_conditions_toggled(self, checked: bool):
        self.group_selector_track_proportion_y.setVisible(checked)
        if checked:
            self._refresh_track_proportion_group_y_levels()

    def _on_contact_group_x_changed(self, _text):
        self._refresh_contact_group_x_levels()

    def _on_contact_group_y_changed(self, _text):
        self._refresh_contact_group_y_levels()

    def _refresh_contact_group_x_levels(self):
        col = self.combo_contact_group_x.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._track_adata,
            h5ad_path=self._track_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_contact_x.set_items(levels)

    def _refresh_contact_group_y_levels(self):
        col = self.combo_contact_group_y.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._track_adata,
            h5ad_path=self._track_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_contact_y.set_items(levels)

    def _on_contact_group_x_conditions_toggled(self, checked: bool):
        self.group_selector_contact_x.setVisible(checked)
        if checked:
            self._refresh_contact_group_x_levels()

    def _on_contact_group_y_conditions_toggled(self, checked: bool):
        self.group_selector_contact_y.setVisible(checked)
        if checked:
            self._refresh_contact_group_y_levels()

    def _sync_track_comparison_group_y_text(self):
        self.line_track_comparison_group_y.setText(self.combo_track_comparison_condition_col.currentText())

    def _on_track_comparison_condition_col_changed(self, _text):
        self._sync_track_comparison_group_y_text()
        self._refresh_track_comparison_group_levels()

    def _refresh_track_comparison_group_levels(self):
        col = self.combo_track_comparison_condition_col.currentText()
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._track_adata,
            h5ad_path=self._track_adata_path(ct) if ct else None,
        )
        self.group_selector_track_comparison.set_items(levels)

    def _on_track_comparison_group_conditions_toggled(self, checked: bool):
        self.group_selector_track_comparison.setVisible(checked)
        if checked:
            self._refresh_track_comparison_group_levels()

    def _on_track_comparison_group_x_changed(self, _text):
        self._refresh_track_comparison_group_x_levels()

    def _refresh_track_comparison_group_x_levels(self):
        col = self.combo_track_comparison_group_x.currentText()
        col = None if col in ("", "(none)") else col
        ct = self._cell_type()
        levels = _condition_levels_for_column(
            col,
            metadata_loader=self.metadata_loader,
            adata=self._track_adata,
            h5ad_path=self._track_adata_path(ct) if ct else None,
        ) if col else []
        self.group_selector_track_comparison_x.set_items(levels)

    def _on_track_comparison_group_x_conditions_toggled(self, checked: bool):
        self.group_selector_track_comparison_x.setVisible(checked)
        if checked:
            self._refresh_track_comparison_group_x_levels()

    def _track_features_csv_path(self, ct: str) -> Optional[Path]:
        out = self._out_dir()
        if not out:
            return None
        base = out / "analysis" / ct / "track_features"
        filtered = base / f"BEHAV3D_{ct}_combined_track_features_filtered.csv"
        if filtered.exists():
            return filtered
        return base / f"BEHAV3D_{ct}_combined_track_features.csv"

    def _contact_target_cell_type(self) -> Optional[str]:
        from behav3d.analysis.behavior.track.contact_grouping import contact_col_target_cell_type
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            return None
        try:
            return contact_col_target_cell_type(contact_col)
        except ValueError:
            return None

    def _target_class_availability(self):
        """(available, warning_text) for the currently selected target-classification option.
        ``available`` is always True when the checkbox is unchecked (nothing to block)."""
        import pandas as pd
        from behav3d.analysis.behavior.track.contact_grouping import touching_column_name
        if not self.chk_use_target_class.isChecked():
            return True, ""

        target_ct = self._contact_target_cell_type()
        if not target_ct:
            return False, "Select a contact column first."

        ct = self._cell_type()
        csv_path = self._track_features_csv_path(ct) if ct else None
        touching_col = touching_column_name(target_ct)
        has_touching = False
        if csv_path and csv_path.exists():
            try:
                has_touching = touching_col in pd.read_csv(csv_path, nrows=0).columns
            except Exception:
                has_touching = False
        if not has_touching:
            return False, (
                f"Per-cell contact identity isn't available for '{self.combo_contact_col.currentText()}' "
                f"('{touching_col}' column missing). Recompute contact features with the pixel/mask-based "
                f"method to enable this."
            )

        if self.combo_target_class_source.currentData() == "track":
            if self._track_adata_path(target_ct) is None:
                return False, (
                    f"No track classification found for '{target_ct}'. Run Track Classification for "
                    f"'{target_ct}' first."
                )
        else:
            state_path = self._state_adata_path(target_ct)
            if not state_path or not state_path.exists():
                return False, (
                    f"No behavioral state classification found for '{target_ct}'. Run State "
                    f"Classification for '{target_ct}' first."
                )
        return True, ""

    def _sync_contact_target_class_controls(self):
        use_target = self.chk_use_target_class.isChecked()
        self.combo_target_class_source.setVisible(use_target)
        self.combo_target_state_col.setVisible(
            use_target and self.combo_target_class_source.currentData() == "state"
        )
        available, warning = self._target_class_availability()
        if use_target and warning:
            self.label_target_class_warning.setText(warning)
            self.label_target_class_warning.show()
        else:
            self.label_target_class_warning.hide()
        contact_cols_present = self.combo_contact_col.count() > 0
        contact_base_ready = (
            contact_cols_present
            and self._track_adata is not None
            and not (use_target and not available)
        )
        self.btn_contact_rate.setEnabled(contact_base_ready)
        self.btn_contact_composition.setEnabled(contact_base_ready)
        self.btn_contact_condition_comparison.setEnabled(contact_base_ready)
        self.btn_run_all_contact.setEnabled(contact_base_ready)
        self.btn_contact_cluster_heatmap.setEnabled(
            contact_cols_present and self._track_adata is not None
        )
        # Duration-by-class comparison is meaningless without a target classification to split by.
        self.btn_duration_comparison.setEnabled(
            contact_cols_present
            and self._track_adata is not None
            and use_target
            and available
        )

    def _on_long_contact_unit_changed(self, *_args):
        unit = self.combo_long_contact_unit.currentData()
        spin = self.spin_long_contact_threshold
        if unit == "percent":
            spin.setRange(0.0, 100.0)
            spin.setDecimals(1)
            spin.setSingleStep(5.0)
            spin.setSuffix(" %")
        elif unit == "seconds":
            spin.setRange(0.0, 100000.0)
            spin.setDecimals(1)
            spin.setSingleStep(5.0)
            spin.setSuffix(" s")
        elif unit == "hours":
            spin.setRange(0.0, 1000.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.5)
            spin.setSuffix(" h")
        else:  # minutes
            spin.setRange(0.0, 10000.0)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setSuffix(" min")

    def _refresh_contact_columns(self):
        import pandas as pd
        from behav3d.analysis.behavior.track.contact_grouping import list_available_contact_columns
        ct = self._cell_type()
        contact_cols = []
        if ct:
            csv_path = self._track_features_csv_path(ct)
            if csv_path and csv_path.exists():
                try:
                    contact_cols = list_available_contact_columns(pd.read_csv(csv_path, nrows=0))
                except Exception:
                    contact_cols = []
        contact_cols = contact_cols or self._predicted_contact_columns(ct)
        prev = self.combo_contact_col.currentText()
        self.combo_contact_col.blockSignals(True)
        self.combo_contact_col.clear()
        self.combo_contact_col.addItems(contact_cols)
        if prev in contact_cols:
            self.combo_contact_col.setCurrentText(prev)
        self.combo_contact_col.blockSignals(False)
        self.combo_contact_col.setEnabled(len(contact_cols) > 0)
        self._sync_contact_target_class_controls()

        prev_type_selection = {item.text() for item in self.list_contact_type_compare_cols.selectedItems()}
        self.list_contact_type_compare_cols.blockSignals(True)
        self.list_contact_type_compare_cols.clear()
        self.list_contact_type_compare_cols.addItems(contact_cols)
        for i in range(self.list_contact_type_compare_cols.count()):
            item = self.list_contact_type_compare_cols.item(i)
            if item.text() in prev_type_selection:
                item.setSelected(True)
        self.list_contact_type_compare_cols.blockSignals(False)
        self.btn_contact_type_comparison.setEnabled(len(contact_cols) >= 2 and self._track_adata is not None)

        state_adata_path = self._state_adata_path(ct) if ct else None
        has_states = bool(state_adata_path and state_adata_path.exists())
        self.btn_track_contact_overview.setEnabled(
            len(contact_cols) > 0 and self._track_adata is not None and has_states
        )

    def _update_view_buttons(self):
        ct = self._cell_type()
        if not ct:
            for btn in (
                self.btn_view_exemplars,
                self.btn_view_diagnostics, self.btn_view_umap, self.btn_view_track_proportions,
                self.btn_view_feature_heatmap, self.btn_view_window_transitions,
                self.btn_view_transition_analysis, self.btn_view_track_condition_comparison,
                self.btn_view_contact_rate, self.btn_view_contact_composition,
                self.btn_view_contact_condition_comparison,
                self.btn_view_contact_type_comparison, self.btn_view_track_contact_overview,
                self.btn_view_duration_comparison, self.btn_view_contact_cluster_heatmap,
            ):
                btn.setEnabled(False)
            return
        out = self._out_dir()
        from behav3d.analysis.behavior.track.utils import _peek_track_outfolder
        traj_dir = _peek_track_outfolder(out, ct) if out else None
        self.btn_view_exemplars.setEnabled(
            bool(traj_dir and any((traj_dir / "example_tracks").glob("**/*.pdf")))
        )
        qc_dirs = self._track_diagnostics_qc_dirs(traj_dir)
        self.btn_view_diagnostics.setEnabled(
            any(any(qc_dir.glob("*.pdf")) for qc_dir in qc_dirs)
        )
        self.btn_view_umap.setEnabled(
            any(any(qc_dir.glob(_UMAP_PDF_GLOB)) for qc_dir in qc_dirs)
        )
        proportions_dir = traj_dir / "behavior_proportions" if traj_dir else None
        self.btn_view_track_proportions.setEnabled(
            bool(
                proportions_dir
                and proportions_dir.exists()
                and any(proportions_dir.glob("*.pdf"))
            )
        )
        feature_heatmap_dir = traj_dir / "feature_heatmaps" if traj_dir else None
        self.btn_view_feature_heatmap.setEnabled(
            bool(feature_heatmap_dir and any(feature_heatmap_dir.glob("*.pdf")))
        )
        window_transitions_dir = traj_dir / "window_transitions" if traj_dir else None
        self.btn_view_window_transitions.setEnabled(
            bool(
                window_transitions_dir
                and window_transitions_dir.exists()
                and any(window_transitions_dir.glob("*.pdf"))
            )
        )
        transition_analysis_dir = traj_dir / "transition_analysis" if traj_dir else None
        self.btn_view_transition_analysis.setEnabled(
            bool(
                transition_analysis_dir
                and transition_analysis_dir.exists()
                and any(transition_analysis_dir.glob("*.pdf"))
            )
        )
        comparisons_dir = traj_dir / "behavior_comparisons" if traj_dir else None
        self.btn_view_track_condition_comparison.setEnabled(
            bool(
                comparisons_dir
                and comparisons_dir.exists()
                and any(comparisons_dir.glob("condition_comparison_*.pdf"))
            )
        )
        contact_dir = traj_dir / "contact_analysis" if traj_dir else None
        self.btn_view_contact_rate.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_rate/*/contact_rate.pdf"))
            )
        )
        self.btn_view_contact_composition.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_composition/*/contact_composition.pdf"))
            )
        )
        self.btn_view_contact_condition_comparison.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_condition_comparison/*/condition_comparison_*.pdf"))
            )
        )
        self.btn_view_contact_type_comparison.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_type_comparison/*/contact_type_comparison.pdf"))
            )
        )
        self.btn_view_track_contact_overview.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_track_overview/*/track_contact_overview.pdf"))
            )
        )
        self.btn_view_duration_comparison.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_duration_comparison/*/contact_duration_comparison.pdf"))
            )
        )
        self.btn_view_contact_cluster_heatmap.setEnabled(
            bool(
                contact_dir
                and contact_dir.exists()
                and any(contact_dir.glob("contact_cluster_heatmap/*/contact_cluster_heatmap.pdf"))
            )
        )

    def _update_bp_buttons(self):
        ct = self._cell_type()
        track_path = self._track_adata_path(ct) if ct else None
        state_path = self._state_adata_path(ct) if ct else None
        has_track = bool(track_path and track_path.exists())
        # Timepoints/positions come from the state file, or - for trajectories built
        # directly from features - from the trajectory-features file.
        tp_path = self._per_timepoint_adata_path(ct) if ct else state_path
        has_timepoints = bool(tp_path and tp_path.exists())
        enabled = has_track and has_timepoints
        if enabled:
            tip = ""
        elif not has_track:
            tip = "Run track clustering first."
        else:
            tip = "No per-frame data found for these trajectories. Re-run the clustering."
        for btn in (self.btn_show_track_bp, self.btn_export_track_bp):
            btn.setEnabled(enabled)
            btn.setToolTip(tip)

    # ── Click handlers ───────────────────────────────────────────────────

    def _on_run_cluster(self):
        """Dispatch based on the selected trajectory clustering method."""
        if (self.combo_clustering_family.currentData() == "feature_based"
                and self.chk_run_legacy_behav3d.isChecked()):
            self._on_run_original()
        elif (self.combo_clustering_family.currentData() == "state_based"
                and self._out_dir() and not self._behavioral_states_available()):
            # A run would first clear the old results, then fail.
            QMessageBox.information(self, "No data yet", "Run State Clustering first.")
        else:
            self._on_run_track()

    def _on_run_track(self):
        if refuse_if_busy(self, "starting track clustering"):
            return
        ct = self._cell_type()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        self._log(f"▶ Running track clustering (dtaidistance) for '{ct}'…")
        self._dispatch_track_cluster(ct)

    def _dtw_umap_params(self) -> dict:
        """QC UMAP settings for the DTW basis (Advanced Configuration)."""
        return {
            "umap_n_neighbors": int(self.spin_dtw_umap_neighbors.value()),
            "umap_min_dist": float(self.spin_dtw_umap_min_dist.value()),
            "umap_spread": float(self.spin_dtw_umap_spread.value()),
        }

    def _dispatch_track_cluster(self, ct: str, extra_callbacks=None):
        job = self._collect_track_cluster(ct, extra_callbacks)
        if job is not None:
            self._launch_track_cluster(job, extra_callbacks)

    def _collect_track_cluster(self, ct: str, extra_callbacks=None,
                               states_expected: bool = False):
        """Read every setting of a clustering run from the widgets.

        Returns ``None`` (after saying why) when the selection cannot run.
        ``states_expected`` is set when a queued state clustering will create
        the behavioral states first, so a tab that fell back to Feature-based
        for lack of them must not decide the method.
        """
        out = self._out_dir()
        features_only = self._track_input_is_features()
        if states_expected and not self._behavioral_states_available(ct):
            features_only = False
        # combo_trajectory_basis only matters in State-based mode; guard against a
        # stale "bouts" selection left over from a previous State-based session
        # while Feature-based is now selected.
        is_bouts = not features_only and self._basis() == "bouts"
        # When checked (and usable), Feature-based clusters directly on the saved
        # behavioral-state h5ad with its exact HMM preprocessing -- numerically
        # identical to the removed State-based "dtw features" Basis -- instead of
        # building a fresh adata from the Trajectory Features selector.
        # _behavioral_states_available() re-checks defensively even though
        # _apply_clustering_family_mode already force-unchecks/hides when state
        # adata disappears.
        use_state_preset = (
            features_only
            and self.chk_use_state_features_preset.isChecked()
            and self._behavioral_states_available()
        )
        feature_build_params = None
        if features_only and not use_state_preset and self.traj_feature_selector.is_populating():
            msg = (
                "The trajectory feature list is still being scanned in the background. "
                "Please try again in a moment."
            )
            if extra_callbacks and extra_callbacks.get("on_failed"):
                extra_callbacks["on_failed"](msg)
            else:
                QMessageBox.information(self, "Still loading", msg)
            return
        if features_only and not use_state_preset:
            feature_build_params = self.traj_feature_selector.params()
            # Full-tracklet net displacement is additive on top of this base selection --
            # build_trajectory_feature_adata itself still needs at least one timepoint/
            # window/binary feature to build adata.X from, so it doesn't count here.
            if not (feature_build_params["features"] or feature_build_params["additional_window_features"]
                    or feature_build_params["binary_features"]):
                msg = "Select at least one trajectory feature."
                if extra_callbacks and extra_callbacks.get("on_failed"):
                    extra_callbacks["on_failed"](msg)
                else:
                    QMessageBox.warning(self, "No features", msg)
                return
        elif use_state_preset:
            cont_cols, binary_cols = self._state_model_feature_columns()
            if not cont_cols and not binary_cols:
                msg = (
                    "No behavioral-state feature set found for this cell type. Run "
                    "State Classification first, or uncheck 'Use features used in "
                    "behavioral state clustering'."
                )
                if extra_callbacks and extra_callbacks.get("on_failed"):
                    extra_callbacks["on_failed"](msg)
                else:
                    QMessageBox.warning(self, "No behavioral-state features", msg)
                return

        # Full-tracklet net displacement needs position_x/y/z, which only the
        # freshly-built trajectory-feature adata retains (not the state-features
        # preset's saved behavioral-states h5ad) -- see run_categorical_
        # dtaidistance_trajectory_clustering's own ValueError guard for the case
        # this doesn't catch (e.g. a stale saved config).
        include_tracklet_disp = (
            features_only and not use_state_preset
            and self.traj_feature_selector.chk_tracklet_net_disp.isChecked()
        )
        include_tracklet_disp_sq = (
            features_only and not use_state_preset
            and self.traj_feature_selector.chk_tracklet_net_disp_sq.isChecked()
        )

        if is_bouts:
            params = {
                "output_dir": str(out) if out else "",
                "cell_type": ct,
                "behavioral_trajectory_size": int(self.spin_traj_size.value()),
                "trajectory_trim_mode": self.combo_trim.currentText(),
                "split_long_tracks": self.chk_split_long_tracks.isChecked(),
                "use_fractions": self.chk_bouts_use_fractions.isChecked(),
                "use_bout_stats": self.chk_bouts_use_bout_stats.isChecked(),
                "use_transitions": self.chk_bouts_use_transitions.isChecked(),
                "use_bigrams": self.chk_bouts_use_ngrams.isChecked(),
                "use_trigrams": self.chk_bouts_use_ngrams.isChecked(),
                "do_pca": self.chk_bouts_do_pca.isChecked(),
                "use_clr_transform": self.chk_bouts_use_clr.isChecked(),
                "log_transform_bout_lengths": self.chk_bouts_log_bout_length.isChecked(),
                "do_block_scaling": self.chk_bouts_block_scaling.isChecked(),
                "drop_highly_correlated": self.chk_bouts_drop_redundant.isChecked(),
                "drop_low_variance": self.chk_bouts_drop_redundant.isChecked(),
                "clustering_method": self.combo_clustering_method.currentText(),
                "n_clusters": int(self.spin_n_clusters.value()),
                "agglomerative_linkage": self.combo_bouts_linkage.currentText(),
                "n_neighbors": int(self.spin_leiden_neighbors.value()),
                "leiden_resolution": float(self.spin_leiden_resolution.value()),
                "cluster_key": "ClusterID",
                "plot_results": True,
                "random_state": int(self.spin_seed.value()),
            }
        else:
            params = {
                "output_dir": str(out) if out else "",
                "cell_type": ct,
                "behavioral_trajectory_size": int(self.spin_traj_size.value()),
                "n_clusters": int(self.spin_n_clusters.value()),
                "random_state": int(self.spin_seed.value()),
                "linkage": self.combo_linkage.currentText(),
                "clustering_method": self.combo_clustering_method.currentText(),
                "leiden_n_neighbors": int(self.spin_leiden_neighbors.value()),
                "leiden_resolution": float(self.spin_leiden_resolution.value()),
                **self._dtw_umap_params(),
                "sequence_source": "features" if features_only else "states",
                "binary_feature_weight": float(self.spin_binary_weight.value()),
                "include_tracklet_net_displacement": include_tracklet_disp,
                "include_tracklet_net_displacement_squared": include_tracklet_disp_sq,
                "trajectory_trim_mode": self.combo_trim.currentText(),
                "split_long_tracks": self.chk_split_long_tracks.isChecked(),
                "parallel": self.chk_parallel.isChecked(),
                "save_distance_matrix": self.chk_save_dist.isChecked(),
                "plot_results": True,
            }

        return {
            "method": "dtaidistance",
            "ct": ct,
            "out": out,
            "params": params,
            "is_bouts": is_bouts,
            "features_only": features_only,
            "use_state_preset": use_state_preset,
            "feature_build_params": feature_build_params,
            "n_per_cluster": int(self.spin_n_per_cluster.value()),
            "seed": int(self.spin_seed.value()),
        }

    def _launch_track_cluster(self, job: dict, extra_callbacks=None):
        """Run a clustering collected by :meth:`_collect_track_cluster`."""
        ct = job["ct"]
        out = job["out"]
        params = job["params"]
        is_bouts = job["is_bouts"]
        features_only = job["features_only"]
        use_state_preset = job["use_state_preset"]
        feature_build_params = job["feature_build_params"]
        on_done_ext = extra_callbacks.get("on_done") if extra_callbacks else None
        on_fail_ext = extra_callbacks.get("on_failed") if extra_callbacks else None

        def _run(**kw):
            from behav3d.analysis.behavior.track.utils import _peek_track_outfolder
            _existing_traj_dir = _peek_track_outfolder(out, ct)
            if _existing_traj_dir.exists():
                from behav3d.core.h5_access import h5_access
                with h5_access(write=True):  # no reader holds a file in it
                    rmtree_ignore_missing(_existing_traj_dir)
            # Re-resolve after clearing: with neither the canonical nor legacy
            # folder left on disk, this always lands on the canonical name,
            # matching what run_state_based_analysis/run_categorical_dtaidistance_
            # trajectory_clustering will independently resolve to below.
            _traj_dir = _peek_track_outfolder(out, ct)
            if is_bouts:
                from behav3d.core.state_columns import FULL_STATE_COL
                from behav3d.analysis.behavior.track.bouts import run_state_based_analysis
                from behav3d.analysis.behavior.track.utils import (
                    get_dtaidistance_track_trajectories_filename,
                )
                result = run_state_based_analysis(state_col=FULL_STATE_COL, verbose=True, **params)
                # Write to the same canonical path the dtaidistance branch uses so rename,
                # backprojection, exemplar training, contact analysis, etc. keep working
                # unchanged regardless of which basis produced the model.
                model_path = _traj_dir / get_dtaidistance_track_trajectories_filename(ct)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                from behav3d.core.h5_access import write_adata
                write_adata(result, model_path, compression="gzip")
                return result
            from behav3d.analysis.behavior.track.state_dtw import (
                run_categorical_dtaidistance_trajectory_clustering,
            )
            if features_only and not use_state_preset:
                # Build the per-timepoint feature file from the track-features CSV
                # (no behavioral states) and cluster on it.
                from behav3d.analysis.behavior.track.trajectory_features import (
                    build_trajectory_feature_adata,
                    trajectory_feature_adata_path,
                )
                build_trajectory_feature_adata(str(out), ct, **feature_build_params, verbose=True)
                return run_categorical_dtaidistance_trajectory_clustering(
                    **params,
                    adata_full_path=str(trajectory_feature_adata_path(str(out), ct)),
                    verbose=True,
                )
            # Plain State-based, and Feature-based with the state-features preset
            # checked: no adata_full_path override, so this defaults to the
            # behavioral-states h5ad -- sequence_source="features" then reuses the
            # state model's exact saved scaler via resolve_state_feature_matrix.
            return run_categorical_dtaidistance_trajectory_clustering(**params, verbose=True)

        def _done(r):
            if is_bouts:
                self._log(f"✅ Bout/proportion clustering done for '{ct}'.")
            else:
                umap_error = (r.uns.get("visualization", {}) or {}).get("umap_error")
                if umap_error:
                    self._log(f"⚠ Track clustering done for '{ct}', but UMAP was skipped: {umap_error}")
                else:
                    self._log(f"✅ Track clustering done for '{ct}'.")
            # A queued run saved its settings when it was added.
            if not job.get("persisted") and ct == self._cell_type():
                self._persist_track_cfg(ct)
            self._reload()
            self._notify_results()

            # Only a lightweight exemplar/medoid overview grid is auto-generated here
            # (into clustering/raw, alongside the diagnostics PDF) - the full
            # per-cluster/per-example exemplar PDFs (example_tracks/) are expensive
            # and stay manual-only, via the "Create exemplar PDFs" button.
            # Exemplar/medoid overviews draw state bars: nothing to show without states.
            has_states = bool(
                (r.uns.get("dtai_trajectory_clustering", {}) or {}).get("has_behavioral_states", True)
            ) if not is_bouts else True
            if not has_states:
                if on_done_ext:
                    on_done_ext(r)
                return

            _track_adata = r
            _n_per = job["n_per_cluster"]
            _seed = job["seed"]
            _log = self._log

            def _run_overview(**kw):
                from behav3d.analysis.behavior.track.utils import _resolve_track_paths
                _method = (_track_adata.uns.get("dtai_trajectory_clustering", {}) or {}).get("method")
                _raw_dir = _resolve_track_paths(str(out), ct).clustering_outfolder / "raw"
                _raw_dir.mkdir(parents=True, exist_ok=True)
                if _method == "bouts_feature_clustering":
                    # Bouts has no medoid-overview equivalent (its adata.X is a
                    # per-track feature matrix, not a pairwise DTW distance
                    # matrix); just the exemplar overview grid.
                    from behav3d.analysis.behavior.track.bouts import (
                        save_bouts_exemplar_overview,
                    )
                    return save_bouts_exemplar_overview(
                        _track_adata,
                        output_dir=str(out),
                        cell_type=ct,
                        n_per_cluster=_n_per,
                        seed=_seed,
                        outfolder=_raw_dir,
                        verbose=True,
                    )
                from behav3d.analysis.behavior.track.state_dtw import (
                    FEATURE_ONLY_METHODS,
                    save_dtaidistance_exemplar_overview,
                    save_dtaidistance_medoid_overview,
                )
                _result = save_dtaidistance_exemplar_overview(
                    _track_adata,
                    output_dir=str(out),
                    cell_type=ct,
                    n_per_cluster=_n_per,
                    random_state=_seed,
                    outfolder=_raw_dir,
                    verbose=True,
                )
                # Medoid selection needs a precomputed pairwise DTW distance matrix,
                # structurally unavailable for feature-based clustering.
                if _method not in FEATURE_ONLY_METHODS:
                    try:
                        save_dtaidistance_medoid_overview(
                            _track_adata,
                            output_dir=str(out),
                            cell_type=ct,
                            outfolder=_raw_dir,
                            verbose=True,
                        )
                    except Exception as _exc:
                        _log(f"⚠ Could not generate medoid overview: {_exc}")
                return _result

            # The Processing Queue is told "done" only once the overview has also
            # finished (or failed -- the clustering itself succeeded, so a failed
            # overview must not stop the queue). Signalling immediately let the
            # queue start its next step while this overview was still running on
            # the same BackgroundOperation.
            def _notify_queue():
                if on_done_ext:
                    on_done_ext(r)

            def _overview_done(_):
                _log("✅ Exemplar overview done.")
                QTimer.singleShot(0, self._update_view_buttons)
                _notify_queue()

            def _overview_failed(e):
                self._log(f"⚠ Exemplar overview failed: {e}")
                _notify_queue()

            def _start_overview():
                try:
                    self._bg.run(
                        fn=_run_overview,
                        desc=f"Exemplar overview ({ct})…",
                        progress_row=self.progress_row,
                        buttons=[],
                        viewer=self.viewer,
                        inject_progress=False,
                        on_done=_overview_done,
                        on_failed=_overview_failed,
                        # Deliberate continuation of the clustering run that just
                        # finished, not a fresh user action.
                        chained=True,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    _overview_failed(exc)
            QTimer.singleShot(0, _start_overview)

        def _fail(e):
            self._log(f"❌ Track clustering failed: {e}")
            if on_fail_ext:
                on_fail_ext(e)

        self._bg.run(
            fn=_run,
            desc=f"Track clustering ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_run_track],
            viewer=self.viewer,
            inject_progress=False,
            on_done=guarded(_done, _fail),
            on_failed=_fail,
        )

    def collect_queue_settings(self, ct: str, states_expected: bool = False):
        """Snapshot the selected method and its settings for a queued run."""
        legacy = (
            self.combo_clustering_family.currentData() == "feature_based"
            and self.chk_run_legacy_behav3d.isChecked()
        )
        job = (
            self._collect_original(ct) if legacy
            else self._collect_track_cluster(ct, states_expected=states_expected)
        )
        if job is not None:
            self._persist_track_cfg(ct)
            job["persisted"] = True
        return job

    def run_track_clustering(self, interactive=True, extra_callbacks=None, *, job=None):
        """Called from queue runner with the settings frozen at add time."""
        if self._bg.is_running():
            fire_extra_callback(extra_callbacks, "on_failed",
                                "BackgroundOperation already running.")
            return
        if job is None:
            ct = self._cell_type()
            job = self.collect_queue_settings(ct) if ct else None
        if job is None:
            fire_extra_callback(extra_callbacks, "on_failed",
                                "The track clustering settings are incomplete.")
            return
        if job["method"] == "original":
            self._launch_original(job, extra_callbacks)
        else:
            self._launch_track_cluster(job, extra_callbacks)

    def _on_run_original(self):
        if refuse_if_busy(self, "starting the original BEHAV3D clustering"):
            return
        ct = self._cell_type()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        job = self._collect_original(ct)
        if job is not None:
            self._launch_original(job)

    def _collect_original(self, ct: str):
        """Read the settings of the feature-based BEHAV3D method from the widgets."""
        exact_settings = self.chk_use_exact_original_settings.isChecked()
        feature_params = None
        if not exact_settings and self.traj_feature_selector.is_populating():
            QMessageBox.information(
                self, "Still loading",
                "The trajectory feature list is still being scanned in the background. "
                "Please try again in a moment.",
            )
            return None
        if not exact_settings:
            feature_params = self.traj_feature_selector.params()
            if not (feature_params["features"] or feature_params["additional_window_features"]
                    or feature_params["binary_features"]):
                QMessageBox.warning(
                    self, "No features selected",
                    "Select at least one feature in Trajectory Features, "
                    "or check 'Use exact original BEHAV3D settings'."
                )
                return None
        return {
            "method": "original",
            "ct": ct,
            "out": self._out_dir(),
            "exact_settings": exact_settings,
            "feature_params": feature_params,
            "n_clusters": int(self.spin_n_clusters.value()),
            "trajectory_size": int(self.spin_traj_size.value()),
            "n_neighbors": int(self.spin_umap_neighbors.value()),
            "min_dist": float(self.spin_umap_min_dist.value()),
            "seed": int(self.spin_seed.value()),
        }

    def _launch_original(self, job: dict, extra_callbacks=None):
        ct = job["ct"]
        out = job["out"]
        exact_settings = job["exact_settings"]
        feature_params = job["feature_params"]
        self._log(f"▶ Running feature-based BEHAV3D DTW for '{ct}'…")
        n_clust = job["n_clusters"]
        traj_size = job["trajectory_size"]
        n_neigh = job["n_neighbors"]
        min_dist = job["min_dist"]
        seed = job["seed"]

        def _cluster(**kw):
            from behav3d.analysis.behavior.track.utils import (
                _peek_track_outfolder,
                _resolve_track_paths,
            )
            _traj_dir = _peek_track_outfolder(out, ct)
            if _traj_dir.exists():
                from behav3d.core.h5_access import h5_access
                with h5_access(write=True):  # no reader holds a file in it
                    rmtree_ignore_missing(_traj_dir)
            from behav3d.analysis.behavior.track.feature_dtw import run_tcell_analysis
            # Resolve the legacy method's raw-output staging dir (relative to
            # analysis/<cell_type>/) through the shared resolver, so it lands
            # under the canonical "behavioral_trajectories" folder — or its
            # legacy "behavorial_trajectories" spelling if this is an older
            # project that still uses it.
            _paths = _resolve_track_paths(str(out) if out else "", ct)
            _original_subdir_name = str(
                (_paths.original_behav3d_outfolder / "raw").relative_to(_paths.analysis_outdir)
            )
            if exact_settings:
                # contact_cols left as None → the preset auto-detects every raw
                # `*_contact` column (each organoid and each other cell type) and
                # uses each as its own scaled DTW feature.
                return run_tcell_analysis(
                    output_dir=str(out) if out else "",
                    cell_type=ct,
                    nr_of_clusters=n_clust,
                    min_track_length=traj_size,
                    max_track_length=traj_size,
                    umap_n_neighbors=n_neigh,
                    umap_minimal_distance=min_dist,
                    feature_scaling_preset="original_behav3d",
                    seed=seed,
                    output_subdir_name=_original_subdir_name,
                )
            # Custom feature selection (from the shared Trajectory Features
            # selector): continuous picks (Timepoint + Window tabs) get
            # z-normalized the same way the preset's kinematic features do;
            # binary picks (Binary tab: contact, active-killing, death,
            # invasiveness) are used as raw 0/1 values, matching how the preset
            # itself treats contact columns.
            continuous_cols = feature_params["features"] + feature_params["additional_window_features"]
            binary_cols = feature_params["binary_features"]
            return run_tcell_analysis(
                output_dir=str(out) if out else "",
                cell_type=ct,
                nr_of_clusters=n_clust,
                min_track_length=traj_size,
                max_track_length=traj_size,
                umap_n_neighbors=n_neigh,
                umap_minimal_distance=min_dist,
                feature_scaling_preset=None,
                columns_to_use=continuous_cols + binary_cols,
                columns_to_normalize=continuous_cols,
                seed=seed,
                output_subdir_name=_original_subdir_name,
            )

        def _run(**kw):
            res = _cluster(**kw)
            # Building the h5ad is file I/O; keep it off the GUI thread.
            from behav3d.analysis.behavior.track.feature_dtw import _create_original_behav3d_adata
            adata_error = None
            try:
                _create_original_behav3d_adata(str(out), ct)
            except Exception as e:
                adata_error = str(e)
            return {"result": res, "adata_error": adata_error}

        def _done(r):
            if isinstance(r, dict) and r.get("adata_error"):
                self._log(
                    f"⚠ Could not create h5ad from feature-based BEHAV3D results: {r['adata_error']}"
                )
            self._log(f"✅ Feature-based BEHAV3D clustering done for '{ct}'.")
            if not job.get("persisted") and ct == self._cell_type():
                self._persist_track_cfg(ct)
            self._reload()
            self._notify_results()
            fire_extra_callback(extra_callbacks, "on_done", r)

        def _fail(err):
            self._log(f"❌ Feature-based BEHAV3D failed: {err}")
            fire_extra_callback(extra_callbacks, "on_failed", err)

        self._bg.run(
            fn=_run,
            desc=f"Feature-based BEHAV3D DTW ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_run_track],
            viewer=self.viewer,
            inject_progress=False,
            on_done=guarded(_done, _fail),
            on_failed=_fail,
        )

    def _on_rename_track(self):
        if warn_if_busy(self, "renaming clusters"):
            return
        ct = self._cell_type()
        if self._track_adata is None:
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        path = self._track_adata_path(ct)
        # The relabel happens here, in memory; the (slow) write of the model file
        # runs in a background job so the window never freezes on it.
        dlg = RenameClusterDialog(
            mode="track",
            model_adata=self._track_adata,
            adata_path=path,
            parent=self,
            defer_persist=True,
        )
        dlg.clusters_renamed.connect(
            lambda mapping: self._log(f"✅ Track clusters renamed: {mapping}")
        )
        if dlg.exec_() == QDialog.Accepted:
            self._refresh_buttons()
            self._update_view_buttons()
            if self._track_adata is not None:
                self._sync_track_cluster_combo(self._track_adata)
                _save_renamed_in_background(
                    self, dlg, path,
                    desc=f"Saving renamed track clusters ({ct})…",
                    buttons=[self.btn_rename_track],
                    on_saved=lambda: self._after_track_rename_saved(ct, path),
                    key_attr="_track_adata_key",
                )

    def _after_track_rename_saved(self, ct: str, path):
        self._update_view_buttons()
        self._regenerate_track_reports_after_rename(ct, chained=True)

    def _regenerate_track_reports_after_rename(self, ct: str, chained: bool = False):
        """Re-run diagnostics plus a lightweight exemplar/medoid overview grid so plots
        reflect the just-renamed labels/colors. Deliberately does NOT regenerate the
        behavior-proportions plot or the full per-cluster/per-example exemplar PDFs
        (example_tracks/) - those are expensive and remain manual-only, via their
        dedicated buttons. The model file itself was already saved by the rename,
        so it is not written a second time here."""
        if self._track_adata is None or self._bg.is_running():
            return
        out = self._out_dir()
        track_adata = self._track_adata
        method = (track_adata.uns.get("dtai_trajectory_clustering", {}) or {}).get("method")
        if method == "original_behav3d_feature_dtw":
            self._refresh_original_behav3d_reports_after_rename(ct, out, track_adata)
            return

        def _run(**kw):
            from behav3d.analysis.behavior.track.state_dtw import (
                save_dtaidistance_diagnostics,
                save_dtaidistance_overviews,
            )
            from behav3d.analysis.behavior.track.visualization.plots.reports import (
                generate_track_clustering_report_pdfs,
            )
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            paths = _resolve_track_paths(str(out) if out else "", ct)
            if method == "bouts_feature_clustering":
                # adata.X is a per-track feature matrix here, not a pairwise DTW
                # distance matrix - regenerate via the same generator bouts.py
                # itself uses at clustering time instead of the DTW-only path.
                # Deliberately write to clustering_outfolder itself, not its
                # "raw" subfolder - "raw" is reserved for the diagnostics PDF
                # a full clustering rerun writes, and a rename must not
                # overwrite that.
                diag = generate_track_clustering_report_pdfs(
                    adata_tracks=track_adata,
                    outfolder=paths.clustering_outfolder,
                    cluster_key=cluster_col,
                    verbose=True,
                )
            else:
                # The rename already saved the model, so do not write it again;
                # the seed is left to the model's own so its stored UMAP is reused.
                diag = save_dtaidistance_diagnostics(
                    adata_tracks=track_adata,
                    output_dir=str(out) if out else "",
                    cell_type=ct,
                    save_outputs=False,
                    verbose=True,
                )
            result = {"diagnostics": diag}
            # Note: the Sankey (window transitions) and transition-analysis (circular
            # diagram + heatmap) reports, the behavior-proportions plot, and the full
            # per-cluster/per-example exemplar PDFs are intentionally NOT regenerated
            # here - they're expensive and a rename shouldn't trigger them
            # automatically. Use the dedicated "Window Transitions" / "Track
            # Transition Report" / "Track proportions" / "Exemplar PDFs" buttons
            # instead.
            # Refresh the lightweight exemplar/medoid overview grid too, so it
            # reflects the just-renamed cluster labels/colors rather than staying
            # stale - caught locally so a failure here doesn't take down the
            # reports above, which already succeeded by this point.
            # Overviews draw state bars, so a model built without behavioral states
            # skips them instead of opening the big per-timepoint file just to fail.
            has_states = bool(
                (track_adata.uns.get("dtai_trajectory_clustering", {}) or {}).get(
                    "has_behavioral_states", True
                )
            )
            if not has_states:
                return result
            try:
                if method == "bouts_feature_clustering":
                    # Reuse the same plotting/saving logic bouts.py runs right
                    # after clustering, instead of the DTW-only reload path
                    # below - keeps renamed-cluster output looking the same as
                    # the original (just with the new labels).
                    from behav3d.analysis.behavior.track.bouts import (
                        save_bouts_exemplar_overview,
                    )
                    result["exemplar_overview"] = save_bouts_exemplar_overview(
                        track_adata,
                        output_dir=str(out) if out else "",
                        cell_type=ct,
                        verbose=True,
                    )
                else:
                    # Example and medoid overviews share one read of the big
                    # per-timepoint file (a medoid failure keeps the example PDF).
                    result.update(
                        save_dtaidistance_overviews(
                            track_adata,
                            output_dir=str(out) if out else "",
                            cell_type=ct,
                            verbose=True,
                        )
                    )
            except Exception as exc:
                result["exemplar_overview_error"] = str(exc)
            return result

        self._bg.run(
            fn=_run,
            desc=f"Refreshing track reports after rename ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_rename_track],
            viewer=self.viewer,
            inject_progress=False,
            chained=chained,
            on_done=lambda r: (
                self._log("✅ Track reports refreshed after rename."),
                self._update_view_buttons(),
            ),
            on_failed=lambda e: self._log(f"⚠ Could not refresh track reports after rename: {e}"),
        )

    def _refresh_original_behav3d_reports_after_rename(self, ct: str, out, track_adata):
        """Redraw the original-BEHAV3D diagnostics with the renamed clusters/colors.

        Only the plots outside raw/ are rewritten; raw/ keeps the first-run output."""
        output_dir = str(out) if out else ""

        def _run(**kw):
            from behav3d.analysis.behavior.track.feature_dtw import (
                _save_feature_dtw_quality_control,
            )
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            return _save_feature_dtw_quality_control(
                output_dir=output_dir,
                cell_type=ct,
                adata_tracks=track_adata,
                proportions_outfolder=_resolve_track_paths(output_dir, ct).behavior_proportions_outfolder,
            )

        self._bg.run(
            fn=_run,
            desc=f"Refreshing original BEHAV3D reports after rename ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_rename_track],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log("✅ Original BEHAV3D reports refreshed after rename."),
                self._update_view_buttons(),
            ),
            on_failed=lambda e: self._log(f"⚠ Could not refresh original BEHAV3D reports after rename: {e}"),
        )

    def _on_train_track(self):
        ct = self._cell_type()
        if self._track_adata is None:
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._bg.is_running():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        job = self.collect_train_track(ct)
        self._log(f"▶ Training track classifier for '{ct}'…")
        self.run_train_track({**job, "model_adata": self._track_adata})

    def collect_train_track(self, ct: str) -> dict:
        """Snapshot the classifier settings (GUI thread only)."""
        max_depth = int(self.spin_track_max_depth.value())
        return {
            "ct": ct,
            "out": self._out_dir(),
            "settings": {
                "classifier_n_estimators": int(self.spin_track_n_est.value()),
                "classifier_max_depth": None if max_depth == 0 else max_depth,
                "validation_test_size": float(self.spin_track_test_pct.value()) / 100.0,
                "classifier_min_samples_leaf": int(self.spin_track_min_leaf.value()),
                "classifier_min_samples_split": int(self.spin_track_min_split.value()),
                "classifier_max_features": self.combo_track_max_features.currentText(),
                "classifier_n_jobs": int(self.spin_track_n_jobs.value()),
                "random_state": int(self.spin_seed.value()),
            },
        }

    def run_train_track(self, job: dict, extra_callbacks=None):
        """Train on ``job["model_adata"]``, or on the saved clustering if absent."""
        ct, out = job["ct"], job["out"]
        if self._bg.is_running():
            fire_extra_callback(extra_callbacks, "on_failed", "Another operation is running.")
            return
        model_adata = job.get("model_adata")
        saved_path = self._track_adata_path(ct) if model_adata is None else None
        if model_adata is None and saved_path is None:
            fire_extra_callback(extra_callbacks, "on_failed", "No trajectory clustering found.")
            return

        def _run(**kw):
            from behav3d.analysis.behavior.track.state_dtw import (
                train_dtaidistance_trajectory_classifier,
            )
            from behav3d.core.h5_access import read_h5ad_locked
            return train_dtaidistance_trajectory_classifier(
                output_dir=str(out) if out else "",
                cell_type=ct,
                model_adata=(model_adata if model_adata is not None
                             else read_h5ad_locked(saved_path)),
                verbose=True,
                **job["settings"],
            )

        def _done(r):
            self._log(f"✅ Track classifier trained for '{ct}'.")
            if ct == self._cell_type():
                if not extra_callbacks:
                    self._persist_track_cfg(ct)
                # Auto-fill classifier path
                clf_path = r.get("classifier_path") if isinstance(r, dict) else None
                if not clf_path:
                    p = self._track_classifier_path(ct)
                    clf_path = str(p) if p and p.exists() else None
                if clf_path:
                    self.le_apply_clf_path.setText(str(clf_path))
                    self.le_pretrained_clf_path.setText(str(clf_path))
            self._update_view_buttons()
            self._notify_results()
            fire_extra_callback(extra_callbacks, "on_done", r)

        def _fail(e):
            self._log(f"❌ Train track failed: {e}")
            fire_extra_callback(extra_callbacks, "on_failed", e)

        self._bg.run(
            fn=_run,
            desc=f"Training track classifier ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_train_track, self.btn_apply_track],
            viewer=self.viewer,
            inject_progress=False,
            on_done=guarded(_done, _fail),
            on_failed=_fail,
        )

    def clear_project_paths(self) -> None:
        """Forget files of this project filled in for another cell type.

        Files the user browsed to elsewhere are kept.
        """
        out = self._out_dir()
        if not out:
            return
        for edit in (self.le_apply_clf_path, self.le_apply_states_path,
                     self.le_pretrained_clf_path, self.le_pretrained_states_path):
            text = edit.text().strip()
            if text and (out / "analysis") in Path(text).parents:
                edit.clear()

    def collect_apply_track(self, ct: str, source: str = "apply", *, queued: bool = True):
        """The classifier and states files to use, or ``None`` if unusable.

        ``source`` names the group the fields come from. For the queue an empty
        field means the file this project will write for ``ct``.
        """
        if source == "pretrained":
            clf_edit, states_edit = self.le_pretrained_clf_path, self.le_pretrained_states_path
        else:
            clf_edit, states_edit = self.le_apply_clf_path, self.le_apply_states_path
        files = {}
        for key, edit, default, title, message in (
            ("classifier", clf_edit, self._track_classifier_path(ct),
             "No classifier", "Select a valid classifier .pkl file first."),
            ("states", states_edit, self._state_adata_path(ct),
             "No states file", "Select a valid behavioral states .h5ad file first."),
        ):
            text = edit.text().strip()
            path = Path(text) if text else (default if queued else None)
            is_default = path is not None and default is not None and path == default
            if path is None or not (path.exists() or (queued and is_default)):
                QMessageBox.warning(self, title, message)
                return None
            # The project's own file is looked up again when the step runs.
            files[key] = None if queued and is_default else path
            files[f"needs_{key}"] = is_default
        return {"ct": ct, "out": self._out_dir(), "source": source, **files}

    def run_apply_track(self, job: dict, extra_callbacks=None):
        ct, out = job["ct"], job["out"]
        classifier = job["classifier"] or self._track_classifier_path(ct)
        states = job["states"] or self._state_adata_path(ct)
        if self._bg.is_running():
            fire_extra_callback(extra_callbacks, "on_failed", "Another operation is running.")
            return
        for path in (classifier, states):
            if path is None or not path.exists():
                message = f"File not found: {path}"
                self._log(f"❌ {message}")
                fire_extra_callback(extra_callbacks, "on_failed", message)
                return

        def _run(**kw):
            from behav3d.analysis.behavior.track.bouts import apply_track_classifier_to_subtracks
            return apply_track_classifier_to_subtracks(
                output_dir=str(out) if out else "",
                cell_type=ct,
                classifier_artifact_or_path=str(classifier),
                adata_full_path=str(states),
                verbose=True,
            )

        def _done(r):
            self._log(f"✅ Track classifier applied for '{ct}'.")
            self._reload()
            self._notify_results()
            fire_extra_callback(extra_callbacks, "on_done", r)

        def _fail(e):
            self._log(f"❌ Apply track failed: {e}")
            fire_extra_callback(extra_callbacks, "on_failed", e)

        button = (self.btn_run_apply_pretrained if job.get("source") == "pretrained"
                  else self.btn_apply_track)
        self._bg.run(
            fn=_run,
            desc=f"Applying track classifier ({ct})…",
            progress_row=self.progress_row,
            buttons=[button],
            viewer=self.viewer,
            inject_progress=False,
            on_done=guarded(_done, _fail),
            on_failed=_fail,
        )

    def _on_apply_track(self):
        self._start_apply("apply")

    def _on_apply_pretrained(self):
        """Apply a pre-trained classifier + pre-existing states file."""
        self._start_apply("pretrained")

    def _start_apply(self, source: str):
        ct = self._cell_type()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        if self._bg.is_running():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        job = self.collect_apply_track(ct, source, queued=False)
        if job is None:
            return
        self._log(f"▶ Applying track classifier for '{ct}'…")
        self.run_apply_track(job)

    def _on_exemplars(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        out = self._out_dir()
        n_per = int(self.spin_n_per_cluster.value())
        make_overview = self.chk_overview_statebars.isChecked()
        make_bp_pdf = self.chk_backproj_pdf.isChecked()
        make_bp_mp4 = self.chk_backproj_mp4.isChecked()
        self._log(f"▶ Creating exemplar PDFs for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        state_adata_path = self._state_adata_path(ct)

        def _run(**kw):
            track_adata = load_tracks()
            from pathlib import Path as _Path
            from behav3d.analysis.behavior.track.visualization.plots.exemplar_track_per_cluster import (
                plot_exemplar_tracks_by_cluster,
                save_exemplar_statebar_track_pdf_per_cluster,
                save_exemplar_statebar_backprojection_pdf,
                save_exemplar_statebar_backprojection_video_per_cluster,
            )
            from matplotlib.backends.backend_pdf import PdfPages
            import matplotlib.pyplot as plt
            import anndata as _ad
            from behav3d.core.state_columns import (
                FULL_STATE_COL,
                resolve_full_state_col,
            )
            from behav3d.napari._rename_dialog import _track_cluster_col

            cluster_col = _track_cluster_col(track_adata) or "ClusterID"

            if state_adata_path is None or not state_adata_path.exists():
                raise FileNotFoundError(
                    f"Behavioral states h5ad not found at {state_adata_path}. "
                    "Run State Clustering first."
                )
            full_adata = _read_h5ad_shared(str(state_adata_path))
            state_key = resolve_full_state_col(full_adata) or FULL_STATE_COL

            out_path = _Path(out) if out else _Path(".")
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            exemplar_root = _resolve_track_paths(str(out) if out else "", ct).example_tracks_outfolder
            exemplar_root.mkdir(parents=True, exist_ok=True)
            results = {}

            if make_overview:
                fig, _, _ = plot_exemplar_tracks_by_cluster(
                    full_adata,
                    track_adata,
                    n_per_cluster=n_per,
                    sample_key="sample_name",
                    track_key="TrackID",
                    time_key="position_t",
                    state_key=state_key,
                    cluster_key=cluster_col,
                    tmin_key="position_t_min",
                    tmax_key="position_t_max",
                )
                overview_pdf = exemplar_root / "example_tracks_overview.pdf"
                with PdfPages(overview_pdf) as pdf:
                    pdf.savefig(fig, bbox_inches="tight", dpi=300)
                plt.close(fig)
                results["overview_pdf"] = str(overview_pdf)

                statebar_out = save_exemplar_statebar_track_pdf_per_cluster(
                    adata_full=full_adata,
                    out_dir=exemplar_root,
                    adata_tracks=track_adata,
                    n_per_cluster=n_per,
                    sample_key="sample_name",
                    track_key="TrackID",
                    time_key="position_t",
                    state_key=state_key,
                    cluster_key=cluster_col,
                    tmin_key="position_t_min",
                    tmax_key="position_t_max",
                )
                results["statebar_pdfs"] = statebar_out

            if make_bp_pdf:
                bp_pdf_out = save_exemplar_statebar_backprojection_pdf(
                    full_adata,
                    output_dir=str(out_path),
                    cell_type=ct,
                    out_dir=exemplar_root / "backprojection",
                    adata_tracks=track_adata,
                    n_per_cluster=n_per,
                    sample_key="sample_name",
                    track_key="TrackID",
                    time_key="position_t",
                    state_key=state_key,
                    cluster_key=cluster_col,
                    tmin_key="position_t_min",
                    tmax_key="position_t_max",
                    verbose=True,
                )
                results["backprojection_pdf"] = bp_pdf_out

            if make_bp_mp4:
                bp_mp4_out = save_exemplar_statebar_backprojection_video_per_cluster(
                    full_adata,
                    output_dir=str(out_path),
                    cell_type=ct,
                    out_dir=exemplar_root / "backprojection",
                    adata_tracks=track_adata,
                    n_per_cluster=n_per,
                    sample_key="sample_name",
                    track_key="TrackID",
                    time_key="position_t",
                    state_key=state_key,
                    cluster_key=cluster_col,
                    tmin_key="position_t_min",
                    tmax_key="position_t_max",
                    verbose=True,
                )
                results["backprojection_mp4"] = bp_mp4_out

            return results

        self._persist_report_settings(ct, "exemplars")
        self._submit(
            fn=_run,
            desc=f"Exemplar PDFs ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_exemplars],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Exemplar PDFs done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Exemplar PDFs failed: {e}"),
        )

    def _on_diagnostics(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        out = self._out_dir()
        self._log(f"▶ Creating diagnostics for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        # Read on the main thread; lets the user re-draw the QC UMAP with new
        # settings without re-running the clustering.
        umap_params = {**self._dtw_umap_params(), "random_state": int(self.spin_seed.value())}

        def _run(**kw):
            track_adata = load_tracks()
            from behav3d.analysis.behavior.track.state_dtw import (
                save_dtaidistance_diagnostics,
                save_dtaidistance_overviews,
            )
            method = (track_adata.uns.get("dtai_trajectory_clustering", {}) or {}).get("method")
            if method == "original_behav3d_feature_dtw":
                from behav3d.analysis.behavior.track.feature_dtw import (
                    _save_feature_dtw_quality_control,
                )
                from behav3d.analysis.behavior.track.utils import _resolve_track_paths
                result = _save_feature_dtw_quality_control(
                    output_dir=str(out) if out else "",
                    cell_type=ct,
                    adata_tracks=track_adata,
                    proportions_outfolder=_resolve_track_paths(
                        str(out) if out else "", ct
                    ).behavior_proportions_outfolder,
                )
            elif method == "bouts_feature_clustering":
                # adata.X is a per-track feature matrix here, not a pairwise DTW
                # distance matrix - regenerate via the same generator bouts.py
                # itself uses at clustering time instead of the DTW-only path.
                # Deliberately write to clustering_outfolder itself, not its
                # "raw" subfolder - "raw" is reserved for the diagnostics PDF
                # a full clustering rerun writes, and a manual regeneration
                # here must not overwrite that.
                from behav3d.analysis.behavior.track.visualization.plots.reports import (
                    generate_track_clustering_report_pdfs,
                )
                from behav3d.analysis.behavior.track.utils import _resolve_track_paths
                from behav3d.napari._rename_dialog import _track_cluster_col
                paths = _resolve_track_paths(str(out) if out else "", ct)
                cluster_col = _track_cluster_col(track_adata) or "ClusterID"
                result = generate_track_clustering_report_pdfs(
                    adata_tracks=track_adata,
                    outfolder=paths.clustering_outfolder,
                    cluster_key=cluster_col,
                    verbose=True,
                )
            else:
                result = save_dtaidistance_diagnostics(
                    adata_tracks=track_adata,
                    output_dir=str(out) if out else "",
                    cell_type=ct,
                    **umap_params,
                    verbose=True,
                )
            # Exemplar overview needs a state_col/behavioral-states linkage to
            # reconstruct per-timepoint tracks - not applicable to the
            # "Original BEHAV3D" feature-DTW method, which clusters raw
            # per-frame kinematic/contact features with no such concept.
            # _save_feature_dtw_quality_control above is that method's
            # complete diagnostics/QC output. Exemplar/medoid overviews also
            # draw state bars, so a state-free DTW model (sequence_source
            # "features only") skips them too - bouts always has states.
            has_states = bool(
                (track_adata.uns.get("dtai_trajectory_clustering", {}) or {}).get("has_behavioral_states", True)
            )
            if method != "original_behav3d_feature_dtw" and has_states:
                try:
                    if method == "bouts_feature_clustering":
                        # Reuse the same plotting/saving logic bouts.py runs
                        # right after clustering, instead of the DTW-only
                        # reload path below.
                        from behav3d.analysis.behavior.track.bouts import (
                            save_bouts_exemplar_overview,
                        )
                        save_bouts_exemplar_overview(
                            track_adata,
                            output_dir=str(out) if out else "",
                            cell_type=ct,
                            verbose=True,
                        )
                    else:
                        # Example and medoid overviews share one read of the big
                        # per-timepoint file. The medoid overview needs a pairwise
                        # DTW distance matrix, which bouts and Original BEHAV3D
                        # do not have, so they never reach this branch.
                        save_dtaidistance_overviews(
                            track_adata,
                            output_dir=str(out) if out else "",
                            cell_type=ct,
                            verbose=True,
                        )
                except Exception as _exc:
                    print(f"[BEHAV3D] Could not generate example/medoid overviews: {_exc}")
            return result

        self._submit(
            fn=_run,
            desc=f"Track diagnostics ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_diagnostics],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: self._on_diagnostics_done(r, ct),
            on_failed=lambda e: self._log(f"❌ Diagnostics failed: {e}"),
        )

    def _on_diagnostics_done(self, result, ct):
        umap_error = (result or {}).get("umap_error")
        if umap_error:
            self._log(f"⚠ Diagnostics done for '{ct}', but UMAP was skipped: {umap_error}")
        else:
            self._log(f"✅ Diagnostics done for '{ct}'.")
        self._update_view_buttons()
        self._notify_results()

    def _on_umap_only(self):
        """Redraw only the UMAP pages with the current UMAP settings.

        Quick alternative to Create Diagnostics: no model rewrite and no example
        or medoid overviews. Works on the loaded model, so the finished embedding
        is reused if Create Diagnostics follows with the same settings.
        """
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(
                self, "No data",
                "The saved trajectory clustering is not loaded yet. Run track clustering "
                "first, or wait for the result to finish loading.",
            )
            return
        if self._collecting is None and refuse_if_busy(self, "calculating the UMAP"):
            return
        out = self._out_dir()
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        umap_params = {**self._dtw_umap_params(), "random_state": int(self.spin_seed.value())}
        self._log(f"▶ Calculating UMAP for '{ct}'…")

        def _run(**kw):
            track_adata = load_tracks()
            from behav3d.analysis.behavior.track.state_dtw import save_dtaidistance_umap_only
            return save_dtaidistance_umap_only(
                track_adata,
                output_dir=str(out) if out else "",
                cell_type=ct,
                **umap_params,
                verbose=True,
            )

        self._submit(
            fn=_run,
            desc=f"UMAP ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_umap_only, self.btn_diagnostics],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: self._on_umap_only_done(r, ct),
            on_failed=lambda e: self._log(f"❌ UMAP failed: {e}"),
        )

    def _on_umap_only_done(self, result, ct):
        self._log(f"✅ UMAP plots saved for '{ct}': {(result or {}).get('umap_pdf', '')}")
        self._update_view_buttons()
        self._notify_results()

    def _on_track_proportions(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        out = self._out_dir()
        self._log(f"▶ Creating track proportion plots for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        time_bin_size = int(self.spin_track_composition_time_bin.value())
        selected_cols = [item.text() for item in self.list_track_proportion_group_cols.selectedItems()]
        group_x = self.combo_track_proportion_group_x.currentText()
        group_x = None if group_x in ("", "(none)") else group_x
        group_y = self.combo_track_proportion_group_y.currentText()
        group_y = None if group_y in ("", "(none)") else group_y
        group_x_levels_map = None
        if self.chk_track_proportion_group_x_conditions.isChecked():
            if not group_x or not self.group_selector_track_proportion_x.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one Group X level into each group, or untick "
                    "\"Group conditions\" under Group in X.",
                )
                return
            left = self.group_selector_track_proportion_x.left_items()
            right = self.group_selector_track_proportion_x.right_items()
            group_x_levels_map = {lvl: "+".join(left) for lvl in left}
            group_x_levels_map.update({lvl: "+".join(right) for lvl in right})
        group_y_levels_map = None
        if self.chk_track_proportion_group_y_conditions.isChecked():
            if not group_y or not self.group_selector_track_proportion_y.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one Group Y level into each group, or untick "
                    "\"Group conditions\" under Group in Y.",
                )
                return
            left = self.group_selector_track_proportion_y.left_items()
            right = self.group_selector_track_proportion_y.right_items()
            group_y_levels_map = {lvl: "+".join(left) for lvl in left}
            group_y_levels_map.update({lvl: "+".join(right) for lvl in right})
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None

        def _run(**kw):
            track_adata = load_tracks()
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.reports import (
                save_track_class_proportions_by_sample_plot,
            )
            from behav3d.core.metadata import merge_condition_columns_into_obs
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            prop_dir = _resolve_track_paths(str(out) if out else "", ct).behavior_proportions_outfolder
            all_cols = selected_cols + [c for c in (group_x, group_y) if c]
            cols_to_merge = [c for c in all_cols if c not in track_adata.obs.columns]
            if cols_to_merge and md is not None:
                merge_condition_columns_into_obs(track_adata, md, cols_to_merge)
            return save_track_class_proportions_by_sample_plot(
                track_adata,
                prop_dir,
                sample_col="sample_name",
                class_col=cluster_col,
                group_cols=selected_cols or None,
                group_x=group_x,
                group_y=group_y,
                group_x_levels_map=group_x_levels_map,
                group_y_levels_map=group_y_levels_map,
                time_bin_size=time_bin_size,
                verbose=True,
            )

        self._persist_report_settings(ct, "track_composition")
        self._submit(
            fn=_run,
            desc=f"Track proportion plots ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_track_proportions],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Track proportion plots done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Track proportion plots failed: {e}"),
        )

    def _on_feature_heatmap(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        features = _list_widget_items(self.list_feature_heatmap_picked)
        if not features and (self._collecting is None or self._feature_heatmap_candidates):
            QMessageBox.warning(self, "No features", "Add at least one feature to the heatmap.")
            return
        out = self._out_dir()
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        scaling = "zscore" if self.combo_feature_heatmap_scaling.currentText() == "z-score" else "minmax"
        self._log(f"▶ Creating feature heatmap for '{ct}' ({len(features)} features, {scaling})…")

        def _run(**kw):
            track_adata = load_tracks()
            from behav3d.analysis.behavior.track.visualization.plots.feature_heatmap import (
                save_track_feature_heatmap,
            )
            from behav3d.napari._rename_dialog import _track_cluster_col
            return save_track_feature_heatmap(
                track_adata,
                str(out) if out else "",
                ct,
                features or _default_heatmap_features(out, ct, track_adata),
                cluster_key=_track_cluster_col(track_adata) or "ClusterID",
                scaling=scaling,
                verbose=True,
            )

        self._persist_report_settings(ct, "feature_heatmap")
        self._submit(
            fn=_run,
            desc=f"Feature heatmap ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_feature_heatmap],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Feature heatmap done for '{ct}': {r.get('feature_heatmap_pdf')}"),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Feature heatmap failed: {e}"),
        )

    def _on_transition_analysis(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._collecting is None and "trajectory_window_id" not in self._track_adata.obs.columns:
            QMessageBox.warning(
                self, "No sub-track windows",
                "This report needs tracks split into windows. Enable 'Divide long "
                "tracks' in the Track clustering section's Advanced Configuration and "
                "re-run track clustering.",
            )
            return
        include_transition_matrix = self.chk_transanalysis_include_matrix.isChecked()
        include_circular_diagram = self.chk_transanalysis_include_circular.isChecked()
        circular_include_self_transitions = self.chk_transanalysis_include_self.isChecked()
        auto_node_order = self.chk_transanalysis_auto_order.isChecked()
        custom_node_order = None if auto_node_order else self.transition_node_order.order()
        include_circular_diagram_per_cluster = self.chk_transanalysis_include_per_cluster.isChecked()
        include_window_sankey = self.chk_transanalysis_include_window_sankey.isChecked()
        include_pooled = (
            include_transition_matrix or include_circular_diagram
            or include_circular_diagram_per_cluster
        )
        if not (include_pooled or include_window_sankey):
            QMessageBox.warning(
                self, "Nothing selected",
                "Select at least one page to include in the Track Transition Report.",
            )
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        out = self._out_dir()
        self._log(f"▶ Creating transition analysis for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)

        min_prob_to_draw = self.spin_transanalysis_min_prob.value() / 100.0
        emphasis_gamma = self.spin_transanalysis_gamma.value()
        label_style = (
            "legend" if self.combo_transanalysis_label_style.currentIndex() == 1 else "on_node"
        )

        def _run(**kw):
            track_adata = load_tracks()
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            results = {}
            if include_pooled:
                from behav3d.analysis.behavior.track.visualization.plots.transition_analysis import (
                    save_window_cluster_transition_analysis,
                )
                results["transition_analysis"] = save_window_cluster_transition_analysis(
                    track_adata,
                    output_dir=str(out) if out else "",
                    cell_type=ct,
                    cluster_key=cluster_col,
                    min_prob_to_draw=min_prob_to_draw,
                    emphasis_gamma=emphasis_gamma,
                    label_style=label_style,
                    include_transition_matrix=include_transition_matrix,
                    include_circular_diagram=include_circular_diagram,
                    circular_include_self_transitions=circular_include_self_transitions,
                    auto_node_order=auto_node_order,
                    custom_node_order=custom_node_order,
                    include_circular_diagram_per_cluster=include_circular_diagram_per_cluster,
                    verbose=True,
                )
            if include_window_sankey:
                from behav3d.analysis.behavior.track.visualization.plots.window_transitions import (
                    save_window_transition_report,
                )
                results["window_transitions"] = save_window_transition_report(
                    track_adata,
                    output_dir=str(out) if out else "",
                    cell_type=ct,
                    cluster_key=cluster_col,
                    verbose=True,
                )
            return results

        self._persist_report_settings(ct, "transition")
        self._submit(
            fn=_run,
            desc=f"Transition analysis ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_transition_analysis],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Transition analysis done for '{ct}'."),
                auto_node_order and self.transition_node_order.set_last_auto_order(
                    r.get("transition_analysis", {}).get("circular_node_order")
                ),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Transition analysis failed: {e}"),
        )

    def _on_track_condition_comparison(self):
        ct = self._cell_type()
        if not ct:
            return
        if not self._have_data(self._track_adata):
            QMessageBox.warning(self, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            QMessageBox.warning(self, "Busy", "Another operation is running.")
            return
        condition_col = self.combo_track_comparison_condition_col.currentText()
        group_cols = [item.text() for item in self.list_track_comparison_group_cols.selectedItems()]
        group_x = self.combo_track_comparison_group_x.currentText()
        group_x = None if group_x in ("", "(none)") else group_x
        if not condition_col:
            QMessageBox.warning(self, "Missing selection", "Select a condition column to compare.")
            return
        condition_groups = None
        if self.chk_track_comparison_group_conditions.isChecked():
            if not self.group_selector_track_comparison.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one condition level into each group, or untick "
                    "\"Group conditions\".",
                )
                return
            left = self.group_selector_track_comparison.left_items()
            right = self.group_selector_track_comparison.right_items()
            condition_groups = {lvl: "+".join(left) for lvl in left}
            condition_groups.update({lvl: "+".join(right) for lvl in right})
        group_x_levels_map = None
        if self.chk_track_comparison_group_x_conditions.isChecked():
            if not group_x or not self.group_selector_track_comparison_x.is_configured():
                QMessageBox.warning(
                    self, "Missing selection",
                    "Move at least one Group X level into each group, or untick "
                    "\"Group conditions\" under Group in X.",
                )
                return
            left = self.group_selector_track_comparison_x.left_items()
            right = self.group_selector_track_comparison_x.right_items()
            group_x_levels_map = {lvl: "+".join(left) for lvl in left}
            group_x_levels_map.update({lvl: "+".join(right) for lvl in right})
        fold_change = self.chk_track_comparison_fold_change.isChecked()
        out = self._out_dir()
        self._log(f"▶ Creating track condition comparison plot for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None

        def _run(**kw):
            track_adata = load_tracks()
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.reports import (
                save_track_condition_comparison_report,
            )
            from behav3d.core.metadata import merge_condition_columns_into_obs
            from behav3d.core.utils import minutes_per_frame_from_metadata
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            comparison_dir = _resolve_track_paths(str(out) if out else "", ct).behavior_comparisons_outfolder
            all_cols = [condition_col] + group_cols + [c for c in (group_x,) if c]
            cols_to_merge = [c for c in all_cols if c not in track_adata.obs.columns]
            if cols_to_merge and md is not None:
                merge_condition_columns_into_obs(track_adata, md, cols_to_merge)
            minutes_per_frame, minutes_valid = minutes_per_frame_from_metadata(md)
            return save_track_condition_comparison_report(
                track_adata,
                comparison_dir,
                sample_col="sample_name",
                class_col=cluster_col,
                condition_col=condition_col,
                group_cols=group_cols or None,
                group_x=group_x,
                group_x_levels_map=group_x_levels_map,
                condition_groups=condition_groups,
                include_over_time=True,
                minutes_per_frame=minutes_per_frame if minutes_valid else None,
                fold_change=fold_change,
                verbose=True,
            )

        self._persist_report_settings(ct, "condition_comparison")
        self._submit(
            fn=_run,
            desc=f"Track condition comparison ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_track_condition_comparison],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: (
                self._log(f"✅ Track condition comparison plot done for '{ct}'."),
                self._update_view_buttons(),
                self._notify_results(),
            ),
            on_failed=lambda e: self._log(f"❌ Track condition comparison failed: {e}"),
        )

    def _contact_warn_or_skip(self, chain_next, title, message):
        """Report a validation problem: a blocking dialog for a direct button click, or a log
        line + immediate continuation when running as part of the "Run All" chain."""
        if callable(chain_next):
            self._log(f"⏭ Skipping {title}: {message}")
            chain_next()
        else:
            QMessageBox.warning(self, title, message)

    def _on_contact_rate_report(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            self._contact_warn_or_skip(chain_next, "Missing selection", "Select a contact column to group tracks by.")
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        use_target_class = self.chk_use_target_class.isChecked()
        target_available, target_warning = self._target_class_availability()
        if self._collecting is None and use_target_class and not target_available:
            self._contact_warn_or_skip(chain_next, "Target classification unavailable", target_warning)
            return
        target_ct = self._contact_target_cell_type() if use_target_class else None
        target_source = self.combo_target_class_source.currentData() if use_target_class else None
        target_state_choice = self.combo_target_state_col.currentText()
        out = self._out_dir()
        self._log(f"▶ Creating contact rate report for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            import anndata as ad
            from behav3d.analysis.behavior.track.contact_grouping import (
                touching_column_name,
                build_target_class_lookup_from_state_adata,
                build_target_class_lookup_from_track_adata,
            )
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.reports import (
                save_track_contact_rate_report,
            )
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            contact_dir = _resolve_track_paths(str(out) if out else "", ct).outfolder

            target_class_kwargs = {}
            if use_target_class:
                touching_col = touching_column_name(target_ct)
                if target_source == "track":
                    adata_target = _read_h5ad_shared(str(self._track_adata_path(target_ct)))
                    target_class_lookup = build_target_class_lookup_from_track_adata(
                        adata_target, class_col="ClusterID",
                    )
                    time_varying = False
                else:
                    adata_target = _read_h5ad_shared(str(self._state_adata_path(target_ct)))
                    state_col = _resolve_ui_state_col(adata_target, target_state_choice)
                    target_class_lookup = build_target_class_lookup_from_state_adata(
                        adata_target, state_col=state_col,
                    )
                    time_varying = True
                target_class_kwargs = dict(
                    target_class_lookup=target_class_lookup,
                    touching_col=touching_col,
                    time_varying=time_varying,
                    target_cell_type_label=target_ct,
                )

            return save_track_contact_rate_report(
                track_adata,
                df_timepoints,
                contact_dir,
                contact_col=contact_col,
                min_bout_length=min_bout_length,
                sample_col="sample_name",
                verbose=True,
                **target_class_kwargs,
            )

        def _done(r):
            self._log(f"✅ Contact rate report done for '{ct}'.")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Contact rate report failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact")
        self._submit(
            fn=_run,
            desc=f"Contact rate report ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_contact_rate],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_contact_composition_report(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            self._contact_warn_or_skip(chain_next, "Missing selection", "Select a contact column to group tracks by.")
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        use_target_class = self.chk_use_target_class.isChecked()
        target_available, target_warning = self._target_class_availability()
        if self._collecting is None and use_target_class and not target_available:
            self._contact_warn_or_skip(chain_next, "Target classification unavailable", target_warning)
            return
        target_ct = self._contact_target_cell_type() if use_target_class else None
        target_source = self.combo_target_class_source.currentData() if use_target_class else None
        target_state_choice = self.combo_target_state_col.currentText()
        selected_extra_cols = [item.text() for item in self.list_contact_group_cols.selectedItems()]
        group_x = self.combo_contact_group_x.currentText()
        group_x = None if group_x in ("", "(none)") else group_x
        group_y = self.combo_contact_group_y.currentText()
        group_y = None if group_y in ("", "(none)") else group_y
        if not selected_extra_cols and not group_x and not group_y:
            self._contact_warn_or_skip(
                chain_next, "Missing selection",
                "Set a Group in X/Y or select at least one Group-per-page column — the "
                "composition grid needs something to facet by.",
            )
            return
        group_x_levels_map = None
        if self.chk_contact_group_x_conditions.isChecked():
            if not group_x or not self.group_selector_contact_x.is_configured():
                self._contact_warn_or_skip(
                    chain_next, "Missing selection",
                    "Move at least one Group X level into each group, or untick "
                    "\"Group conditions\" under Group in X.",
                )
                return
            left = self.group_selector_contact_x.left_items()
            right = self.group_selector_contact_x.right_items()
            group_x_levels_map = {lvl: "+".join(left) for lvl in left}
            group_x_levels_map.update({lvl: "+".join(right) for lvl in right})
        group_y_levels_map = None
        if self.chk_contact_group_y_conditions.isChecked():
            if not group_y or not self.group_selector_contact_y.is_configured():
                self._contact_warn_or_skip(
                    chain_next, "Missing selection",
                    "Move at least one Group Y level into each group, or untick "
                    "\"Group conditions\" under Group in Y.",
                )
                return
            left = self.group_selector_contact_y.left_items()
            right = self.group_selector_contact_y.right_items()
            group_y_levels_map = {lvl: "+".join(left) for lvl in left}
            group_y_levels_map.update({lvl: "+".join(right) for lvl in right})
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        out = self._out_dir()
        self._log(f"▶ Creating contact composition grid for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            import anndata as ad
            from behav3d.analysis.behavior.track.contact_grouping import (
                touching_column_name,
                build_target_class_lookup_from_state_adata,
                build_target_class_lookup_from_track_adata,
            )
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.reports import (
                save_track_contact_composition_report,
            )
            from behav3d.core.metadata import merge_condition_columns_into_obs
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            contact_dir = _resolve_track_paths(str(out) if out else "", ct).outfolder
            all_extra_cols = selected_extra_cols + [c for c in (group_x, group_y) if c]
            cols_to_merge = [c for c in all_extra_cols if c not in track_adata.obs.columns]
            if cols_to_merge and md is not None:
                merge_condition_columns_into_obs(track_adata, md, cols_to_merge)

            target_class_kwargs = {}
            if use_target_class:
                touching_col = touching_column_name(target_ct)
                if target_source == "track":
                    adata_target = _read_h5ad_shared(str(self._track_adata_path(target_ct)))
                    target_class_lookup = build_target_class_lookup_from_track_adata(
                        adata_target, class_col="ClusterID",
                    )
                    time_varying = False
                else:
                    adata_target = _read_h5ad_shared(str(self._state_adata_path(target_ct)))
                    state_col = _resolve_ui_state_col(adata_target, target_state_choice)
                    target_class_lookup = build_target_class_lookup_from_state_adata(
                        adata_target, state_col=state_col,
                    )
                    time_varying = True
                target_class_kwargs = dict(
                    target_class_lookup=target_class_lookup,
                    touching_col=touching_col,
                    time_varying=time_varying,
                    target_cell_type_label=target_ct,
                )

            return save_track_contact_composition_report(
                track_adata,
                df_timepoints,
                contact_dir,
                contact_col=contact_col,
                min_bout_length=min_bout_length,
                class_col=cluster_col,
                extra_group_cols=selected_extra_cols or None,
                group_x=group_x,
                group_y=group_y,
                group_x_levels_map=group_x_levels_map,
                group_y_levels_map=group_y_levels_map,
                verbose=True,
                **target_class_kwargs,
            )

        def _done(r):
            self._log(f"✅ Contact composition grid done for '{ct}'.")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Contact composition grid failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact")
        self._submit(
            fn=_run,
            desc=f"Contact composition grid ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_contact_composition],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_contact_condition_comparison(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            self._contact_warn_or_skip(chain_next, "Missing selection", "Select a contact column to group tracks by.")
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        use_target_class = self.chk_use_target_class.isChecked()
        target_available, target_warning = self._target_class_availability()
        if self._collecting is None and use_target_class and not target_available:
            self._contact_warn_or_skip(chain_next, "Target classification unavailable", target_warning)
            return
        target_ct = self._contact_target_cell_type() if use_target_class else None
        target_source = self.combo_target_class_source.currentData() if use_target_class else None
        target_state_choice = self.combo_target_state_col.currentText()
        selected_extra_cols = [item.text() for item in self.list_contact_group_cols.selectedItems()]
        group_x = self.combo_contact_group_x.currentText()
        group_x = None if group_x in ("", "(none)") else group_x
        group_y = self.combo_contact_group_y.currentText()
        group_y = None if group_y in ("", "(none)") else group_y
        group_x_levels_map = None
        if self.chk_contact_group_x_conditions.isChecked():
            if not group_x or not self.group_selector_contact_x.is_configured():
                self._contact_warn_or_skip(
                    chain_next, "Missing selection",
                    "Move at least one Group X level into each group, or untick "
                    "\"Group conditions\" under Group in X.",
                )
                return
            left = self.group_selector_contact_x.left_items()
            right = self.group_selector_contact_x.right_items()
            group_x_levels_map = {lvl: "+".join(left) for lvl in left}
            group_x_levels_map.update({lvl: "+".join(right) for lvl in right})
        group_y_levels_map = None
        if self.chk_contact_group_y_conditions.isChecked():
            if not group_y or not self.group_selector_contact_y.is_configured():
                self._contact_warn_or_skip(
                    chain_next, "Missing selection",
                    "Move at least one Group Y level into each group, or untick "
                    "\"Group conditions\" under Group in Y.",
                )
                return
            left = self.group_selector_contact_y.left_items()
            right = self.group_selector_contact_y.right_items()
            group_y_levels_map = {lvl: "+".join(left) for lvl in left}
            group_y_levels_map.update({lvl: "+".join(right) for lvl in right})
        fold_change = self.chk_contact_condition_fold_change.isChecked()
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        out = self._out_dir()
        self._log(f"▶ Creating contact condition comparison for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            import anndata as ad
            from behav3d.analysis.behavior.track.contact_grouping import (
                touching_column_name,
                build_target_class_lookup_from_state_adata,
                build_target_class_lookup_from_track_adata,
                compute_track_contact_features,
                merge_track_contact_features_into_obs,
                compute_track_contact_target_class_features,
                merge_track_target_class_group_into_obs,
                _contact_group_col_name,
                _contact_target_class_group_col_name,
            )
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.reports import (
                save_track_condition_comparison_report,
            )
            from behav3d.analysis.behavior.utils import _contact_analysis_dir
            from behav3d.core.metadata import merge_condition_columns_into_obs
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            # Same layout as the other contact reports:
            # contact_analysis/contact_condition_comparison/{contact_col}/ (+ csv/ subfolder).
            contact_dir = _contact_analysis_dir(
                _resolve_track_paths(str(out) if out else "", ct).outfolder,
                "contact_condition_comparison", contact_col,
            )
            csv_dir = contact_dir / "csv"
            all_extra_cols = selected_extra_cols + [c for c in (group_x, group_y) if c]
            cols_to_merge = [c for c in all_extra_cols if c not in track_adata.obs.columns]
            if cols_to_merge and md is not None:
                merge_condition_columns_into_obs(track_adata, md, cols_to_merge)

            contact_features = compute_track_contact_features(
                df_timepoints, track_adata, contact_col=contact_col, min_bout_length=min_bout_length, verbose=True,
            )
            merge_track_contact_features_into_obs(
                track_adata, contact_features, contact_col=contact_col, min_bout_length=min_bout_length,
            )
            group_col = _contact_group_col_name(contact_col)

            comparison_kwargs = dict(
                sample_col="sample_name",
                class_col=cluster_col,
                group_x=group_x,
                group_y=group_y,
                group_x_levels_map=group_x_levels_map,
                group_y_levels_map=group_y_levels_map,
                group_cols=selected_extra_cols or None,
                fold_change=fold_change,
                verbose=True,
                csv_dir=csv_dir,
            )
            result = {
                "contact_vs_no_contact": save_track_condition_comparison_report(
                    track_adata, contact_dir, condition_col=group_col, **comparison_kwargs,
                ),
            }

            if use_target_class:
                touching_col = touching_column_name(target_ct)
                if target_source == "track":
                    adata_target = _read_h5ad_shared(str(self._track_adata_path(target_ct)))
                    target_class_lookup = build_target_class_lookup_from_track_adata(
                        adata_target, class_col="ClusterID",
                    )
                    time_varying = False
                else:
                    adata_target = _read_h5ad_shared(str(self._state_adata_path(target_ct)))
                    state_col = _resolve_ui_state_col(adata_target, target_state_choice)
                    target_class_lookup = build_target_class_lookup_from_state_adata(
                        adata_target, state_col=state_col,
                    )
                    time_varying = True
                _long_target_df, target_group_df = compute_track_contact_target_class_features(
                    df_timepoints, track_adata, target_class_lookup,
                    contact_col=contact_col, touching_col=touching_col, time_varying=time_varying,
                    contact_group_col=group_col, verbose=True,
                )
                merge_track_target_class_group_into_obs(track_adata, target_group_df, contact_col=contact_col)
                target_group_col = _contact_target_class_group_col_name(contact_col)
                result["by_target_class"] = save_track_condition_comparison_report(
                    track_adata, contact_dir, condition_col=target_group_col, **comparison_kwargs,
                )

            return result

        def _done(r):
            self._log(f"✅ Contact condition comparison done for '{ct}'.")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Contact condition comparison failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact")
        self._submit(
            fn=_run,
            desc=f"Contact condition comparison ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_contact_condition_comparison],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_contact_cluster_heatmap(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            self._contact_warn_or_skip(chain_next, "Missing selection", "Select a contact column to group tracks by.")
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        out = self._out_dir()
        self._log(f"▶ Running contact cluster heatmap for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.contact_cluster_heatmap import (
                save_track_contact_cluster_heatmap,
            )
            from behav3d.core.utils import minutes_per_frame_from_metadata
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            contact_dir = _resolve_track_paths(str(out) if out else "", ct).outfolder
            minutes_per_frame, minutes_valid = minutes_per_frame_from_metadata(md)

            return save_track_contact_cluster_heatmap(
                track_adata,
                df_timepoints,
                contact_dir,
                contact_col=contact_col,
                min_bout_length=min_bout_length,
                class_col=cluster_col,
                minutes_per_frame=minutes_per_frame if minutes_valid else None,
                verbose=True,
            )

        def _done(r):
            self._log(f"✅ Contact cluster heatmap done for '{ct}'.")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Contact cluster heatmap failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact")
        self._submit(
            fn=_run,
            desc=f"Contact cluster heatmap ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_contact_cluster_heatmap],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_duration_comparison(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            self._contact_warn_or_skip(chain_next, "Missing selection", "Select a contact column to group tracks by.")
            return
        if not self.chk_use_target_class.isChecked():
            self._contact_warn_or_skip(
                chain_next, "Target classification required",
                "Enable \"Use contact cell classification\" to compare durations by class.",
            )
            return
        target_available, target_warning = self._target_class_availability()
        if self._collecting is None and not target_available:
            self._contact_warn_or_skip(chain_next, "Target classification unavailable", target_warning)
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        from behav3d.core.utils import minutes_per_frame_from_metadata
        long_contact_threshold_raw = self.spin_long_contact_threshold.value()
        long_contact_unit = self.combo_long_contact_unit.currentData()
        long_contact_threshold = float(long_contact_threshold_raw) if long_contact_threshold_raw > 0 else None
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        minutes_per_frame, minutes_valid = minutes_per_frame_from_metadata(md)
        if long_contact_threshold is not None and long_contact_unit != "percent" and not minutes_valid:
            self._contact_warn_or_skip(
                chain_next, "Time metadata required",
                f"Long contact threshold in {long_contact_unit} requires time metadata "
                f"(time_interval/time_unit) — add it, or switch the unit to 'Percent of time "
                f"window'.",
            )
            return
        comparisons_per_page = int(self.spin_duration_comparisons_per_page.value())
        selected_extra_cols = [item.text() for item in self.list_contact_group_cols.selectedItems()]
        target_ct = self._contact_target_cell_type()
        target_source = self.combo_target_class_source.currentData()
        target_state_choice = self.combo_target_state_col.currentText()
        out = self._out_dir()
        self._log(f"▶ Running contact duration comparison for '{ct}'…")
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            import anndata as ad
            from behav3d.analysis.behavior.track.contact_grouping import (
                touching_column_name,
                build_target_class_lookup_from_state_adata,
                build_target_class_lookup_from_track_adata,
            )
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.contact_duration_report import (
                save_track_contact_duration_comparison,
            )
            from behav3d.core.metadata import merge_condition_columns_into_obs
            from behav3d.core.utils import minutes_per_frame_from_metadata
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            contact_dir = _resolve_track_paths(str(out) if out else "", ct).outfolder

            cols_to_merge = [
                c for c in selected_extra_cols
                if c not in track_adata.obs.columns
            ]
            if cols_to_merge and md is not None:
                merge_condition_columns_into_obs(track_adata, md, cols_to_merge)

            touching_col = touching_column_name(target_ct)
            if target_source == "track":
                adata_target = _read_h5ad_shared(str(self._track_adata_path(target_ct)))
                target_class_lookup = build_target_class_lookup_from_track_adata(
                    adata_target, class_col="ClusterID",
                )
                time_varying = False
            else:
                adata_target = _read_h5ad_shared(str(self._state_adata_path(target_ct)))
                state_col = _resolve_ui_state_col(adata_target, target_state_choice)
                target_class_lookup = build_target_class_lookup_from_state_adata(
                    adata_target, state_col=state_col,
                )
                time_varying = True

            minutes_per_frame, minutes_valid = minutes_per_frame_from_metadata(md)

            return save_track_contact_duration_comparison(
                track_adata,
                df_timepoints,
                contact_dir,
                contact_col=contact_col,
                min_bout_length=min_bout_length,
                target_class_lookup=target_class_lookup,
                touching_col=touching_col,
                time_varying=time_varying,
                target_cell_type_label=target_ct,
                minutes_per_frame=minutes_per_frame if minutes_valid else None,
                long_contact_threshold=long_contact_threshold,
                long_contact_unit=long_contact_unit,
                comparisons_per_page=comparisons_per_page,
                group_cols=selected_extra_cols or None,
                verbose=True,
            )

        def _done(r):
            self._log(f"✅ Contact duration comparison done for '{ct}' ({r.get('n_comparisons')} comparisons).")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Contact duration comparison failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact", "contact_duration")
        self._submit(
            fn=_run,
            desc=f"Contact duration comparison ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_duration_comparison],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_contact_type_comparison(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_cols = [item.text() for item in self.list_contact_type_compare_cols.selectedItems()]
        if len(contact_cols) < 2:
            self._contact_warn_or_skip(
                chain_next, "Missing selection", "Select at least 2 contact columns to compare.",
            )
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        out = self._out_dir()
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        self._log(f"▶ Running contact type comparison for '{ct}'…")

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.contact_type_report import (
                save_track_contact_type_comparison,
            )
            from behav3d.napari._rename_dialog import _track_cluster_col
            cluster_col = _track_cluster_col(track_adata) or "ClusterID"
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            contact_dir = _resolve_track_paths(str(out) if out else "", ct).outfolder
            return save_track_contact_type_comparison(
                track_adata,
                df_timepoints,
                contact_dir,
                contact_cols=contact_cols,
                min_bout_length=min_bout_length,
                class_col=cluster_col,
                verbose=True,
            )

        def _done(r):
            self._log(f"✅ Contact type comparison done for '{ct}'.")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Contact type comparison failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact", "contact_type_comparison")
        self._submit(
            fn=_run,
            desc=f"Contact type comparison ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_contact_type_comparison],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_track_contact_overview(self, chain_next: Optional[Callable[[], None]] = None):
        ct = self._cell_type()
        if not ct:
            if callable(chain_next):
                chain_next()
            return
        if not self._have_data(self._track_adata):
            self._contact_warn_or_skip(chain_next, "No data", "Run track clustering first.")
            return
        if self._report_busy():
            self._contact_warn_or_skip(chain_next, "Busy", "Another operation is running.")
            return
        contact_col = self.combo_contact_col.currentText()
        if not contact_col:
            self._contact_warn_or_skip(chain_next, "Missing selection", "Select a contact column to analyze.")
            return
        state_adata_path = self._state_adata_path(ct)
        if not self._file_ready(state_adata_path):
            self._contact_warn_or_skip(
                chain_next, "No data",
                "Behavioral states h5ad not found. Run State Clustering first.",
            )
            return
        csv_path = self._path_now(self._track_features_csv_path(ct))
        if not self._file_ready(csv_path):
            self._contact_warn_or_skip(chain_next, "No data", "Track-features CSV not found. Run feature extraction first.")
            return
        min_bout_length = int(self.spin_contact_min_bout.value())
        state_col_choice = self.combo_contact_shift_state_col.currentText()
        rows_per_page = int(self.spin_track_overview_rows_per_page.value())
        out = self._out_dir()
        load_tracks = self._data_source(
            self._track_adata, lambda: self._track_adata_path(ct), _read_h5ad_shared)
        self._log(f"▶ Creating track contact overview for '{ct}'…")

        def _run(**kw):
            track_adata = load_tracks()
            import pandas as pd
            import anndata as _ad
            from behav3d.analysis.behavior.track.utils import _resolve_track_paths
            from behav3d.analysis.behavior.track.visualization.plots.track_contact_overview_report import (
                save_track_contact_overview_report,
            )
            full_adata = _read_h5ad_shared(str(state_adata_path))
            state_col = _resolve_ui_state_col(full_adata, state_col_choice)
            df_timepoints = pd.read_csv(csv_path or self._track_features_csv_path(ct))
            contact_dir = _resolve_track_paths(str(out) if out else "", ct).outfolder
            return save_track_contact_overview_report(
                track_adata,
                df_timepoints,
                full_adata,
                contact_dir,
                contact_col=contact_col,
                min_bout_length=min_bout_length,
                state_col=state_col,
                rows_per_page=rows_per_page,
                verbose=True,
            )

        def _done(r):
            self._log(f"✅ Track contact overview done for '{ct}'.")
            self._update_view_buttons()
            self._notify_results()
            if callable(chain_next):
                chain_next()

        def _failed(e):
            self._log(f"❌ Track contact overview failed: {e}")
            if callable(chain_next):
                chain_next()

        self._persist_report_settings(ct, "contact", "contact_overview")
        self._submit(
            fn=_run,
            desc=f"Track contact overview ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_track_contact_overview],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_done,
            on_failed=_failed,
        )

    def _on_run_all_contact_analyses(self):
        if refuse_if_busy(self, "starting the contact analyses"):
            return
        steps = [
            self._on_contact_rate_report,
            self._on_contact_composition_report,
            self._on_contact_condition_comparison,
            self._on_contact_cluster_heatmap,
            self._on_duration_comparison,
            self._on_contact_type_comparison,
            self._on_track_contact_overview,
        ]
        self._log("▶▶ Running all contact analyses…")

        def _run_step(index: int):
            if index >= len(steps):
                self._log("✅ Run all contact analyses complete.")
                return
            steps[index](chain_next=lambda: _run_step(index + 1))

        _run_step(0)

    # ── Backprojection ───────────────────────────────────────────────────

    def _on_bp_layer_display_changed(self, event=None):
        self._display_save_timer.start()

    def _persist_bp_viewer_display(self):
        _bp_save_channel_display(self.viewer, self.metadata_loader, self._out_dir)

    def _current_viewer_frame(self) -> int:
        if self.viewer is None:
            return 0
        try:
            return int(self.viewer.dims.current_step[0])
        except Exception:
            return 0

    def _teardown_track_bp_preview(self):
        if self._track_bp_dims_callback is not None and self.viewer is not None:
            try:
                self.viewer.dims.events.current_step.disconnect(self._track_bp_dims_callback)
            except Exception:
                pass
        unregister_preview_dims_listener(self.viewer, self)
        self._track_bp_dims_callback = None
        self._track_bp_preview = None

    def _connect_track_bp_dims_listener(self):
        if self._track_bp_dims_callback is not None and self.viewer is not None:
            try:
                self.viewer.dims.events.current_step.disconnect(self._track_bp_dims_callback)
            except Exception:
                pass
            unregister_preview_dims_listener(self.viewer, self)
            self._track_bp_dims_callback = None
        if self.viewer is None:
            return

        def _on_step(*_):
            self._refresh_track_bp_layer()

        try:
            self.viewer.dims.events.current_step.connect(_on_step)
            self._track_bp_dims_callback = _on_step
            register_preview_dims_listener(self.viewer, self, _on_step)
        except Exception:
            self._track_bp_dims_callback = None

    def _refresh_track_bp_layer(self):
        """Recompute the track-cluster overlay for whichever timepoint napari's
        time slider is currently on. Mirrors the Feature Backprojection tab's
        ``_refresh_feature_layer`` (see ``behav3d.napari._feature_backprojection``)
        so opening the preview never requires writing a full per-sample zarr."""
        from behav3d.analysis.behavior.track.visualization.backprojection import (
            backproject_track_cluster_at_timepoint,
        )
        from behav3d.io.images import load_image_timepoint

        preview = self._track_bp_preview
        if preview is None or self.viewer is None:
            return

        t = self._current_viewer_frame()
        try:
            labels_frame = np.asarray(load_image_timepoint(preview["tracked_path"], t))
        except Exception as exc:
            self._log(f"❌ Could not read frame {t}: {exc}")
            return
        if labels_frame.ndim == 4:
            labels_frame = labels_frame[0]

        mapped, _ids_with_value = backproject_track_cluster_at_timepoint(
            labels_frame=labels_frame,
            cluster_code_lookup=preview["code_lookup"],
            time_index=t,
        )

        name = preview["layer_name"]
        try:
            layer = self.viewer.layers[name]
            layer.data = mapped
            layer.refresh()
        except (KeyError, ValueError):
            layer = self.viewer.add_labels(mapped, name=name, opacity=preview["opacity"])
            from behav3d.analysis.behavior.state.visualization.backprojection import (
                _apply_state_code_colors_to_layer,
            )
            _apply_state_code_colors_to_layer(layer, preview.get("code_colors", {}))

    def _on_show_track_bp(self):
        ct = self._cell_type()
        sample = self._sample()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        track_path = self._track_adata_path(ct)
        if not track_path or not track_path.exists():
            QMessageBox.warning(self, "No track adata", "Run Track Clustering first.")
            return
        opacity = self.spin_track_opacity.value() / 100.0
        # States file, or the trajectory-features file for features-only models.
        state_adata_path = self._per_timepoint_adata_path(ct)
        if not state_adata_path or not state_adata_path.exists():
            QMessageBox.warning(
                self, "Per-timepoint data missing",
                f"Per-timepoint data not found at:\n{state_adata_path}\n\n"
                "Run State Classification or Track Clustering first."
            )
            return
        if refuse_if_busy(self, "loading the track backprojection", bg=self._bg):
            return
        include_traj = self.chk_show_track_trajectories.isChecked()
        color_by_text = self.combo_track_color_by.currentText()
        self._log(f"▶ Loading track backprojection for '{ct}' / sample '{sample}'…")

        def _load():
            return self._load_track_bp_data(
                ct, sample, color_by_text, track_path, state_adata_path, include_traj,
            )

        self._bg.run(
            fn=_load,
            desc=f"Loading track backprojection ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_show_track_bp],
            viewer=self.viewer,
            inject_progress=False,
            indeterminate=True,
            on_done=lambda data: self._apply_track_bp(data, opacity),
            on_failed=lambda err: self._log(f"❌ Backprojection failed: {err}"),
        )

    def _load_track_bp_data(
        self, ct, sample, color_by_text, track_path, state_adata_path, include_traj,
    ):
        """Worker side of the track backprojection: reads files, no napari objects."""
        import scanpy as sc
        from behav3d.analysis.behavior.state.visualization.backprojection import (
            _resolve_raw_image_path,
            _resolve_tracked_image_path,
            _build_code_map,
            _build_state_code_color_map,
            _add_mapping_dock_widget,
            _build_state_mapping_text,
            _align_labels_to_raw_shape_for_view,
        )
        from behav3d.analysis.behavior.state.utils import (
            _get_classification_state_colors,
            _get_classification_state_order,
            _normalize_label_color_map,
        )
        from behav3d.analysis.behavior.track.visualization.backprojection import (
            build_track_cluster_frame_assignments,
            prepare_track_cluster_code_lookup,
            _add_track_statebar_click_dock,
        )
        from behav3d.analysis.backprojection import filter_track_image_to_ids
        from behav3d.io.images import load_image
        out_dir = self._out_dir()
        if not out_dir:
            raise ValueError("No output directory set.")
        adata_tracks = _read_h5ad_shared(str(track_path))
        # Same choice the GUI thread makes in ``_sync_track_cluster_combo``,
        # worked out without touching any widget.
        from behav3d.napari._rename_dialog import _track_cluster_col
        primary = _track_cluster_col(adata_tracks)
        color_by = color_by_text
        if primary is not None:
            options = [primary]
            if f"{primary}_original" in adata_tracks.obs.columns:
                options.append(f"{primary}_original")
            if color_by not in options:
                color_by = options[0]
        state_adata_path = self._per_timepoint_adata_path(ct, adata_tracks) or state_adata_path
        adata_full = _read_h5ad_shared(str(state_adata_path))
        cluster_col = color_by if color_by else "ClusterID"
        output_col = "track_behavioral_cluster"
        obs_samples = adata_tracks.obs["sample_name"].astype(str)
        sample_name = sample if sample else obs_samples.iloc[0]

        backproj_obs, _missing_windows = build_track_cluster_frame_assignments(
            adata_full=adata_full,
            adata_tracks=adata_tracks,
            cluster_col=cluster_col,
            output_col=output_col,
            sample_name=sample_name,
            verbose=False,
        )
        state_order = _get_classification_state_order(adata_tracks, cluster_col)
        code_map = _build_code_map(backproj_obs, state_col=output_col, state_order=state_order)
        if len(code_map) == 0:
            raise ValueError(f"'{cluster_col}' has no non-empty labels for sample '{sample_name}'.")
        state_colors = _normalize_label_color_map(
            code_map.keys(), colors=_get_classification_state_colors(adata_tracks, cluster_col)
        )
        code_colors = _build_state_code_color_map(code_map, state_colors=state_colors)
        label_map = {str(code): str(label) for label, code in code_map.items()}
        cluster_code_lookup = prepare_track_cluster_code_lookup(
            backproj_obs, code_map, output_col=output_col,
        )

        gui_metadata_csv_path = resolve_metadata_csv_path(self.metadata_loader)
        raw_path = _resolve_raw_image_path(
            out_dir, sample_name, verbose=False, metadata_csv_path=gui_metadata_csv_path
        )
        if raw_path is None or not Path(raw_path).exists():
            raise FileNotFoundError(f"Raw image not found for sample '{sample_name}'.")
        tracked_path = _resolve_tracked_image_path(
            out_dir, sample_name, ct, verbose=False, metadata_csv_path=gui_metadata_csv_path
        )
        if tracked_path is None or not Path(tracked_path).exists():
            raise FileNotFoundError(
                f"Tracked image not found for sample '{sample_name}', cell_type '{ct}'."
            )
        raw_img = load_image(raw_path)
        tracked_img = load_image(tracked_path)
        tracked_view = _align_labels_to_raw_shape_for_view(tracked_img, raw_img, "TrackID", verbose=False)
        keep_ids = cluster_code_lookup["TrackID"].unique()
        tracked_view = filter_track_image_to_ids(tracked_view, keep_ids)

        trajectory_data = None
        if include_traj:
            try:
                from behav3d.analysis.behavior.track.visualization.plots.exemplar_coordinate_utils import (
                    ensure_exemplar_coordinate_columns,
                )
                from behav3d.analysis.behavior.track.visualization.backprojection import (
                    prepare_track_cluster_trajectory_data,
                )
                ensure_exemplar_coordinate_columns(
                    adata_full, output_dir=out_dir, cell_type=ct, require_pixel_for_video=True,
                )
                trajectory_data = prepare_track_cluster_trajectory_data(
                    adata_full=adata_full,
                    backproj_obs=backproj_obs,
                    output_col=output_col,
                    sample_name=sample_name,
                )
            except Exception as exc:
                self._log(f"⚠️ Could not prepare trajectory data: {exc}")

        from behav3d.core.state_columns import resolve_full_state_col
        statebar_full = adata_full
        resolved_full_state_col = resolve_full_state_col(statebar_full)
        if resolved_full_state_col is None:
            # Features-only per-frame files (e.g. original BEHAV3D) carry no
            # states; use the State Classification output when it exists.
            states_path = self._state_adata_path(ct)
            if states_path and states_path.exists() and Path(states_path) != Path(state_adata_path):
                statebar_full = _read_h5ad_shared(str(states_path))
                resolved_full_state_col = resolve_full_state_col(statebar_full)
        return {
            "sample_name": sample_name,
            "adata_tracks": adata_tracks,
            "cluster_col": cluster_col,
            "output_col": output_col,
            "raw_img": raw_img,
            "tracked_n_frames": int(tracked_img.shape[0]),
            "tracked_view": tracked_view,
            "tracked_path": Path(tracked_path),
            "cluster_code_lookup": cluster_code_lookup,
            "code_colors": code_colors,
            "label_map": label_map,
            "trajectory_data": trajectory_data,
            "statebar_full": statebar_full,
            "resolved_full_state_col": resolved_full_state_col,
        }

    def _apply_track_bp(self, data, opacity):
        """GUI-thread side: builds the napari layers and docks from ``data``."""
        try:
            from behav3d.analysis.behavior.state.visualization.backprojection import (
                _add_mapping_dock_widget,
                _build_state_mapping_text,
            )
            from behav3d.analysis.behavior.track.visualization.backprojection import (
                _add_track_statebar_click_dock,
            )
            sample_name = data["sample_name"]
            adata_tracks = data["adata_tracks"]
            cluster_col = data["cluster_col"]
            output_col = data["output_col"]
            raw_img = data["raw_img"]
            tracked_view = data["tracked_view"]
            tracked_path = data["tracked_path"]
            cluster_code_lookup = data["cluster_code_lookup"]
            code_colors = data["code_colors"]
            label_map = data["label_map"]
            self._sync_track_cluster_combo(adata_tracks)
            # Full viewer reset — see the matching comment in
            # ``_on_show_state_bp`` above.
            self._teardown_track_bp_preview()
            stop_dim_playback(self.viewer)
            disconnect_all_preview_dims_listeners(self.viewer)
            clear_viewer_layers(self.viewer)
            saved_channels = (
                getattr(self.metadata_loader, "behav3d_parameters", {})
                .get("viewer_display", {})
                .get("channels", {})
            )
            try:
                md = self.metadata_loader.metadata
                row = md[md["sample_name"] == sample_name].iloc[0]
                dim_order = str(row.get("dimension_order", "TCZYX")).strip() or "TCZYX"
            except Exception:
                dim_order = "TCZYX"
            ch_names = _bp_add_raw_channels(self.viewer, raw_img, sample_name, saved_channels, dim_order)
            for lname in ch_names:
                try:
                    layer = self.viewer.layers[lname]
                    layer.events.contrast_limits.connect(self._on_bp_layer_display_changed)
                    layer.events.colormap.connect(self._on_bp_layer_display_changed)
                except (KeyError, IndexError):
                    pass
            self.viewer.add_labels(tracked_view, name="filtered TrackID", visible=False, opacity=opacity)

            self._track_bp_preview = {
                "tracked_path": Path(tracked_path),
                "code_lookup": cluster_code_lookup,
                # Coloured by trajectory cluster (the 'Color by' column), not by
                # behavioral state.
                "layer_name": "track_cluster_class",
                "opacity": opacity,
                "code_colors": code_colors,
            }
            self._refresh_track_bp_layer()
            self._connect_track_bp_dims_listener()

            if data.get("trajectory_data") is not None:
                try:
                    from behav3d.analysis.behavior.track.visualization.backprojection import (
                        add_track_cluster_trajectory_layers,
                    )
                    add_track_cluster_trajectory_layers(
                        self.viewer,
                        trajectory_data=data["trajectory_data"],
                        code_colors=code_colors,
                        label_map=label_map,
                        output_col=output_col,
                        tail_length=data["tracked_n_frames"],
                    )
                except Exception as exc:
                    self._log(f"⚠️ Could not add trajectory layers: {exc}")

            mapping_text = _build_state_mapping_text(label_map, code_colors)
            close_backprojection_legend_docks(self.viewer)
            track_mapping_dock = _add_mapping_dock_widget(
                self.viewer,
                mapping_text=mapping_text,
                label_map=label_map,
                code_colors=code_colors,
                title="Track Cluster Mapping",
            )
            if track_mapping_dock is not None:
                track_mapping_dock.widget()._behav3d_backprojection_legend_dock = True
            statebar_full = data["statebar_full"]
            resolved_full_state_col = data["resolved_full_state_col"]
            if resolved_full_state_col is not None:
                statebar_widget = _add_track_statebar_click_dock(
                    self.viewer,
                    sample_name=sample_name,
                    adata_full=statebar_full,
                    adata_tracks=adata_tracks,
                    cluster_col=cluster_col,
                    state_col=resolved_full_state_col,
                    clickable_layer_name="track_cluster_class",
                    title="Track State Bar",
                )
                if statebar_widget is not None:
                    statebar_widget._behav3d_backprojection_legend_dock = True
            self._log("✅ Track backprojection loaded (current timepoint; updates as you scrub).")
        except Exception as e:
            traceback.print_exc()
            self._log(f"❌ Backprojection failed: {e}")

    def _on_export_track_bp(self):
        if self._collecting is None and refuse_if_busy(self, "exporting the track backprojection"):
            return
        ct = self._cell_type()
        sample = self._sample()
        if not ct:
            QMessageBox.warning(self, "No cell type", "Select a cell type first.")
            return
        track_path = self._track_adata_path(ct)
        if not self._file_ready(track_path):
            QMessageBox.warning(self, "No track adata", "Run Track Clustering first.")
            return
        if self._collecting is not None:
            self._submit_queued_track_bp_export(ct, sample)
            return

        # Stage 1 (worker): import scanpy and read the track h5ad, which used to
        # block the GUI thread. Stage 2 starts from the GUI thread once the
        # "Color by" combo has been synced from the loaded adata.
        def _read(**kw):
            import scanpy as sc  # noqa: F401  (preload; slow first import)
            return _read_h5ad_shared(str(track_path))

        def _loaded(adata_tracks):
            self._sync_track_cluster_combo(adata_tracks)
            color_by = self.combo_track_color_by.currentText()
            QTimer.singleShot(
                0,
                lambda: self._run_track_bp_export(ct, sample, adata_tracks, color_by),
            )

        self._submit(
            fn=_read,
            desc=f"Loading track data ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_export_track_bp, self.btn_show_track_bp],
            viewer=self.viewer,
            inject_progress=False,
            indeterminate=True,
            on_done=_loaded,
            on_failed=lambda e: self._log(f"❌ Export failed: {e}"),
        )

    def _submit_queued_track_bp_export(self, ct, sample):
        """Both export stages in one job, with the colouring chosen now."""
        color_by = self.combo_track_color_by.currentText()
        out = self._out_dir()
        logger = ThreadSafeLogger(self._log)
        load_tracks = self._data_source(
            None, lambda: self._track_adata_path(ct), _read_h5ad_shared)

        def _export(**kw):
            return self._write_track_bp(ct, sample, load_tracks(), color_by, out, logger)

        self._submit(
            fn=_export,
            desc=f"Exporting track backprojection ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_export_track_bp, self.btn_show_track_bp],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: _log_backprojection_manifest(self._log, r),
            on_failed=lambda e: self._log(f"❌ Export failed: {e}"),
        )

    def _write_track_bp(self, ct, sample, adata_tracks, color_by, out, logger):
        """Worker-thread part of the track backprojection export."""
        from behav3d.analysis.behavior.track.visualization.backprojection import (
            export_track_cluster_backprojection as _track_bp_export,
        )
        state_adata_path = self._per_timepoint_adata_path(ct, adata_tracks)
        if not state_adata_path or not state_adata_path.exists():
            raise FileNotFoundError(
                f"Per-timepoint data not found at '{state_adata_path}'. "
                "Run State Classification or Track Clustering first."
            )
        adata_full = _read_h5ad_shared(str(state_adata_path))
        logger("▶ Writing track backprojection zarrs…")
        return _track_bp_export(
            adata_full=adata_full,
            adata_tracks=adata_tracks,
            output_dir=out,
            cell_type=ct,
            cluster_col=color_by if color_by else "ClusterID",
            sample_name=sample if sample else None,
            n_workers=1,
            verbose=True,
        )

    def _run_track_bp_export(self, ct, sample, adata_tracks, color_by):
        out = self._out_dir()
        logger = ThreadSafeLogger(self._log)
        self._log(f"▶ Exporting track backprojection for '{ct}'…")

        def _run(**kw):
            return self._write_track_bp(ct, sample, adata_tracks, color_by, out, logger)

        self._bg.run(
            fn=_run,
            desc=f"Exporting track backprojection ({ct})…",
            progress_row=self.progress_row,
            buttons=[self.btn_export_track_bp, self.btn_show_track_bp],
            viewer=self.viewer,
            inject_progress=False,
            on_done=lambda r: _log_backprojection_manifest(self._log, r),
            on_failed=lambda e: self._log(f"❌ Export failed: {e}"),
            chained=True,
        )

    # ── View helpers ─────────────────────────────────────────────────────

    def _on_view(self, kind: str, btn: Optional[QPushButton] = None):
        ct = self._cell_type()
        if not ct:
            return
        out = self._out_dir()
        from behav3d.analysis.behavior.track.utils import _peek_track_outfolder
        traj_dir = _peek_track_outfolder(out, ct) if out else None
        candidates = []
        if kind == "track_exemplars" and traj_dir:
            exemplar_dir = traj_dir / "example_tracks"
            candidates = [
                (f.relative_to(exemplar_dir).as_posix(), f)
                for f in sorted(exemplar_dir.glob("**/*.pdf"))
            ]
        elif kind == "track_diagnostics" and traj_dir:
            candidates = [
                (f.stem, f)
                for qc_dir in self._track_diagnostics_qc_dirs(traj_dir)
                for f in sorted(qc_dir.glob("*.pdf"))
            ]
        elif kind == "track_umap" and traj_dir:
            candidates = [
                (f.stem, f)
                for qc_dir in self._track_diagnostics_qc_dirs(traj_dir)
                for f in sorted(qc_dir.glob(_UMAP_PDF_GLOB))
            ]
        elif kind == "track_proportions" and traj_dir:
            proportions_dir = traj_dir / "behavior_proportions"
            candidates = [
                (f.stem, f)
                for f in sorted(proportions_dir.glob("*.pdf"))
            ]
        elif kind == "feature_heatmap" and traj_dir:
            candidates = [(f.stem, f) for f in sorted((traj_dir / "feature_heatmaps").glob("*.pdf"))]
        elif kind == "window_transitions" and traj_dir:
            wt_dir = traj_dir / "window_transitions"
            candidates = [(f.stem, f) for f in sorted(wt_dir.glob("*.pdf"))]
            candidates += [
                (f"per-sample/{f.stem}", f)
                for f in sorted(wt_dir.glob("sankey_pdf_pages/*.pdf"))
            ]
        elif kind == "transition_analysis" and traj_dir:
            ta_dir = traj_dir / "transition_analysis"
            candidates = [(f.stem, f) for f in sorted(ta_dir.glob("*.pdf"))]
        elif kind == "track_condition_comparison" and traj_dir:
            comparisons_dir = traj_dir / "behavior_comparisons"
            candidates = [
                (f.stem.replace("condition_comparison_", ""), f)
                for f in sorted(comparisons_dir.glob("condition_comparison_*.pdf"))
            ]
        elif kind == "contact_rate" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("contact_rate/*/contact_rate.pdf"))
            ]
        elif kind == "contact_composition" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("contact_composition/*/contact_composition.pdf"))
            ]
        elif kind == "contact_condition_comparison" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f"{f.parent.name}/{f.stem}", f)
                for f in sorted(contact_dir.glob("contact_condition_comparison/*/condition_comparison_*.pdf"))
            ]
        elif kind == "contact_cluster_heatmap" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("contact_cluster_heatmap/*/contact_cluster_heatmap.pdf"))
            ]
        elif kind == "contact_type_comparison" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("contact_type_comparison/*/contact_type_comparison.pdf"))
            ]
        elif kind == "track_contact_overview" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("contact_track_overview/*/track_contact_overview.pdf"))
            ]
        elif kind == "contact_duration" and traj_dir:
            contact_dir = traj_dir / "contact_analysis"
            candidates = [
                (f.parent.name, f)
                for f in sorted(contact_dir.glob("contact_duration_comparison/*/contact_duration_comparison.pdf"))
            ]

        existing = [(lbl, p) for lbl, p in candidates if p and p.exists()]
        if not existing:
            return
        if len(existing) == 1:
            self._open_result(existing[0][1])
        else:
            menu = QMenu(self)
            for lbl, path in existing:
                act = menu.addAction(f"👁  {lbl}")
                act.triggered.connect(lambda _=False, _p=path: self._open_result(_p))
            if btn is not None:
                menu.exec_(btn.mapToGlobal(btn.rect().bottomLeft()))
            else:
                menu.exec_()

    def _open_result(self, path: Path):
        if not path.suffix.lower() == ".pdf":
            try:
                from qtpy.QtCore import QUrl
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
            except Exception:
                pass
            return
        try:
            panel = self._results_panel()
            dpi = int(panel.spin_dpi.value()) if panel else 150
            reuse = getattr(panel, "chk_reuse", None)
            reuse = reuse.isChecked() if reuse else True
            # Pages are rendered in the background; the layer is added when ready.
            open_pdf_in_napari_async(
                path, dpi=dpi, reuse=reuse,
                on_error=lambda e: self._log(f"Could not open in napari: {e}"),
            )
        except Exception as e:
            traceback.print_exc()
            self._log(f"Could not open in napari: {e}")

    def _results_panel(self):
        node = self.parent()
        while node and not hasattr(node, "results_panel"):
            node = node.parent()
        return getattr(node, "results_panel", None) if node else None

    def _notify_results(self):
        panel = self._results_panel()
        if panel:
            try:
                panel.refresh()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════
# Outer SingleCellTab
# ═══════════════════════════════════════════════════════════════════════════

class SingleCellTab(QWidget):
    """Outer single-cell tab: shared cell-type + sample dropdowns + two inner sub-tabs."""

    def __init__(self, viewer=None, metadata_loader=None, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        # Dedicated instance for the data-consistency check dispatched from
        # `_refresh_data_consistency_warning` — kept separate from the
        # sub-tabs' own `_preload_bg`/`_colscan_bg` so it doesn't collide
        # with them on `BackgroundOperation`'s one-job-at-a-time guard.
        self._consistency_bg = BackgroundOperation(self, silent=True, notify=True)
        self._last_consistency_key = None

        self._init_ui()

        if metadata_loader is not None and hasattr(metadata_loader, "metadata_loaded"):
            metadata_loader.metadata_loaded.connect(self._on_metadata_updated)

        if (
            metadata_loader is not None
            and getattr(metadata_loader, "metadata", None) is not None
        ):
            self._on_metadata_updated()

    # ── UI ───────────────────────────────────────────────────────────────

    def _init_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        # ── Shared header ────────────────────────────────────────────────
        hdr_lay = QHBoxLayout()
        hdr_lay.setSpacing(6)

        hdr_lay.addWidget(QLabel("Cell type:"))
        self.cell_type_combo = QComboBox()
        self.cell_type_combo.setMinimumWidth(160)
        self.cell_type_combo.setToolTip(
            "Immune and other cell types (multicolor ones as their merged entry) "
            "and cell-type groups."
        )
        self.cell_type_combo.currentTextChanged.connect(self._on_cell_type_changed)
        hdr_lay.addWidget(self.cell_type_combo)
        hdr_lay.addStretch()

        self.status_lbl = QLabel("Load metadata to begin.")
        self.status_lbl.setStyleSheet("color: #888; font-size: 11px;")
        hdr_lay.addWidget(self.status_lbl)
        outer.addLayout(hdr_lay)

        # ── Data-consistency warning (h5ad vs. filtered CSV track IDs) ────
        self.data_consistency_warning_label = QLabel("")
        self.data_consistency_warning_label.setWordWrap(True)
        self.data_consistency_warning_label.setStyleSheet(
            "QLabel { background: #3d2200; color: #ffaa44; border-radius: 4px; "
            "padding: 6px 8px; font-size: 11px; }"
        )
        self.data_consistency_warning_label.hide()
        outer.addWidget(self.data_consistency_warning_label)

        # ── Guided overview + isolated settings pages ────────────────────
        from behav3d.napari._guided import GuidedPanel, make_back_header
        from behav3d.napari.analysis_guided_copy import (
            SINGLE_CELL_ANALYSES, GUIDED_INTRO,
        )

        self._stack = QStackedWidget()
        outer.addWidget(self._stack, stretch=1)

        # Page 0 — Guided explainers.
        self._guided_panel = GuidedPanel(
            SINGLE_CELL_ANALYSES,
            start_cb=self._on_guided_start,
            intro=GUIDED_INTRO,
        )
        self._stack.addWidget(self._guided_panel)

        # Page 1 — the existing inner sub-tabs (settings forms), with a Back
        # header above them. The tab bar is hidden so only the sub-tab
        # selected via Start is visible — this is an isolated settings view,
        # not a tab switcher between the two analyses.
        settings_page = QWidget()
        settings_lay = QVBoxLayout(settings_page)
        settings_lay.setContentsMargins(0, 0, 0, 0)
        settings_lay.setSpacing(0)
        back_bar, self._focus_title = make_back_header(
            on_back=lambda: self._stack.setCurrentIndex(0)
        )
        settings_lay.addWidget(back_bar)

        self.inner_tabs = QTabWidget()
        self.inner_tabs.tabBar().setVisible(False)
        settings_lay.addWidget(self.inner_tabs)
        self._stack.addWidget(settings_page)
        reset_scroll_on_page_change(self._stack)

        self.state_tab = StateClassificationSubTab(
            viewer=self.viewer,
            metadata_loader=self.metadata_loader,
            cell_type_getter=self._current_cell_type,
            parent=self,
        )
        # Display name only — internal SC_STATE_CLUSTER StepType / methods /
        # outputs are unchanged.
        self.inner_tabs.addTab(self.state_tab, "🔬 Behavioral State")

        self.track_tab = TrackClassificationSubTab(
            viewer=self.viewer,
            metadata_loader=self.metadata_loader,
            cell_type_getter=self._current_cell_type,
            parent=self,
        )
        # Display name only — internal SC_TRACK_CLUSTER StepType / methods /
        # outputs are unchanged.
        self.inner_tabs.addTab(self.track_tab, "🛤️ State Trajectory")

        # When switching to State Trajectory (index 1), trigger a reload
        # so the behavioral-states path auto-fills from disk if it exists.
        self.inner_tabs.currentChanged.connect(self._on_inner_tab_changed)
        reset_scroll_on_page_change(self.inner_tabs)

        # Always land on the Guided overview; a specific analysis's settings
        # are only reached via that analysis's Start button.
        self._stack.setCurrentIndex(0)

    # ── Guided overview / focused settings ──────────────────────────────────
    def _on_guided_start(self, analysis_id: str):
        """Start from a Guided card: show only that analysis's settings."""
        from behav3d.napari.analysis_guided_copy import (
            BEHAVIORAL_STATE, STATE_TRAJECTORY,
        )

        index = {"state": 0, "track": 1}.get(analysis_id)
        if index is not None:
            self.inner_tabs.setCurrentIndex(index)
        title = {
            "state": BEHAVIORAL_STATE["title"],
            "track": STATE_TRAJECTORY["title"],
        }.get(analysis_id, "")
        self._focus_title.setText(title)
        self._stack.setCurrentIndex(1)

    def _on_inner_tab_changed(self, index: int):
        """Auto-fill path fields when switching to Track Classification tab."""
        close_backprojection_legend_docks(self.viewer)
        if index == 1:  # Track Classification
            self.track_tab._autofill_paths(self._current_cell_type())
            # Re-check prerequisites too: a behavioral-states h5ad may have been
            # written (or rewritten) by the State Classification tab since the
            # last time this tab was visited, and _autofill_paths alone doesn't
            # refresh the "states not found" warning/lock state.
            self.track_tab._check_prerequisites()
            self.track_tab._apply_max_trajectory_size(self._current_cell_type())
            if (self.track_tab.combo_clustering_family.currentData() == "feature_based"
                    and self.track_tab.chk_run_legacy_behav3d.isChecked()):
                self.track_tab._show_original_dtw_disclaimer()

    # ── Metadata update ──────────────────────────────────────────────────

    def _on_metadata_updated(self, *_):
        cell_types = _detect_sc_cell_types(self.metadata_loader)
        current = self.cell_type_combo.currentText()
        self.cell_type_combo.blockSignals(True)
        self.cell_type_combo.clear()
        if cell_types:
            self.cell_type_combo.addItems(cell_types)
            saved_ct = (
                getattr(self.metadata_loader, "behav3d_parameters", {})
                .get("single_cell", {})
                .get("selected_cell_type")
            )
            if saved_ct and saved_ct in cell_types:
                self.cell_type_combo.setCurrentText(saved_ct)
            elif current in cell_types:
                self.cell_type_combo.setCurrentText(current)
            self.status_lbl.setText(f"Ready — {len(cell_types)} cell type(s) available.")
        else:
            self.status_lbl.setText("No immune/other cell types detected.")
        self.cell_type_combo.blockSignals(False)

        # Populate sample combos in sub-tabs
        md = getattr(self.metadata_loader, "metadata", None) if self.metadata_loader else None
        samples = ["— All samples —"]
        if md is not None and "sample_name" in md.columns:
            samples.extend(sorted(md["sample_name"].astype(str).unique()))
            
        for combo in (self.state_tab.sample_combo, self.track_tab.sample_combo):
            cur_s = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(samples)
            if cur_s in samples:
                combo.setCurrentText(cur_s)
            combo.blockSignals(False)

        self._propagate_metadata_update()
        self._refresh_data_consistency_warning()

    def _propagate_metadata_update(self):
        self.state_tab.on_metadata_updated()
        self.track_tab.on_metadata_updated()

    def _out_dir(self) -> Optional[Path]:
        od = getattr(self.metadata_loader, "output_dir", None) if self.metadata_loader else None
        return Path(str(od)).expanduser() if od else None

    def _on_cell_type_changed(self, text: str):
        params = getattr(self.metadata_loader, "behav3d_parameters", None)
        if isinstance(params, dict) and text:
            params.setdefault("single_cell", {})["selected_cell_type"] = text
            _save_behav3d_params(self.metadata_loader, self._out_dir)
        self.track_tab.clear_project_paths()
        self._propagate_metadata_update()
        self._refresh_data_consistency_warning()

    def _current_cell_type(self) -> str:
        return self.cell_type_combo.currentText()

    # ── Data-consistency warning ─────────────────────────────────────────

    def showEvent(self, event):
        """Fires whenever this tab becomes visible (initial show and every tab
        switch back to it) — the natural "entering Single-Cell Analysis" hook,
        so the warning reflects any h5ad/CSV drift since it was last shown."""
        super().showEvent(event)
        self._refresh_data_consistency_warning()

    def _consistency_check_inputs(self):
        """Return ``(ct, csv_path, h5ad_sources, groupby_cols, key)`` for the
        current selection, or ``None`` if the prerequisites for the check
        aren't met. ``key`` folds in each source's mtime, so it changes
        whenever the underlying files do. Used both to decide whether a
        (re)check is needed and, in the background-scan completion
        callbacks, to detect whether the user has since moved on to a
        different cell type/selection."""
        ct = self._current_cell_type()
        out = self._out_dir()
        if not ct or not out:
            return None

        csv_path = self.track_tab._track_features_csv_path(ct)
        if not csv_path or not csv_path.exists():
            return None
        h5ad_sources = [
            ("track classification h5ad", self.track_tab._track_adata_path(ct)),
            ("behavioral states h5ad", self.track_tab._state_adata_path(ct)),
        ]
        h5ad_sources = [(label, p) for label, p in h5ad_sources if p and p.exists()]
        if not h5ad_sources:
            return None

        groupby_cols = ["sample_name", "TrackID"]

        def _mtime(p):
            try:
                return p.stat().st_mtime
            except OSError:
                return None

        key = (
            ct, str(csv_path), _mtime(csv_path),
            tuple((label, str(p), _mtime(p)) for label, p in h5ad_sources),
        )
        return ct, csv_path, h5ad_sources, groupby_cols, key

    def _refresh_data_consistency_warning(self):
        """Do the filtered track-features CSV and the track/behavioral-states
        h5ad(s) for the current cell type still describe the same tracks?

        The full-CSV + full-h5ad-obs comparison (``_check_data_consistency``)
        is dispatched via ``self._consistency_bg`` (a ``BackgroundOperation``,
        same pattern as ``_colscan_bg`` elsewhere in this module) so it
        doesn't block the Qt main thread. An mtime-based staleness key
        (``self._last_consistency_key``) skips re-running the check when
        nothing on disk has changed since the last run, which also collapses
        the back-to-back ``showEvent``/``_on_metadata_updated`` triggers that
        a single tab click can produce into a single actual scan.
        """
        inputs = self._consistency_check_inputs()
        if inputs is None:
            self.data_consistency_warning_label.hide()
            return
        ct, csv_path, h5ad_sources, groupby_cols, key = inputs

        if key == self._last_consistency_key:
            return
        if self._consistency_bg.is_running():
            return

        def _on_check_done(mismatches):
            current = self._consistency_check_inputs()
            if current is None or current[4] != key:
                # Stale — the user moved on to a different cell type/selection
                # while this scan was running. Re-trigger for what's current.
                self._refresh_data_consistency_warning()
                return
            self._last_consistency_key = key
            if not mismatches:
                self.data_consistency_warning_label.hide()
                return
            details = "; ".join(f"{n} track(s) missing from {label}" for label, n in mismatches)
            self.data_consistency_warning_label.setText(
                f"⚠ Filtered track data no longer matches the behavioral-analysis h5ad output "
                f"for cell type '{ct}' ({details}). Re-run Track / State Classification to "
                f"refresh the h5ad from the current filtered data."
            )
            self.data_consistency_warning_label.show()

        def _on_check_failed(err):
            print(f"[BEHAV3D] Data-consistency check failed: {err}")
            # Remember the failure for this exact set of files too: otherwise a
            # check that cannot succeed (e.g. an obs column is missing) re-reads
            # the whole CSV and h5ad on every tab show / metadata update.
            current = self._consistency_check_inputs()
            if current is not None and current[4] == key:
                self._last_consistency_key = key

        self._consistency_bg.run(
            fn=_check_data_consistency,
            args=(csv_path, h5ad_sources, groupby_cols),
            desc=f"Checking track data consistency ({ct})…",
            inject_progress=False,
            on_done=_on_check_done,
            on_failed=_on_check_failed,
        )
