
import napari
from behav3d.core.run_plan import (
    RunPlan,
    scan_pixelclassifier_items,
    scan_segmentation_items,
)
from behav3d.napari._widgets import (
    HelpButton,
    make_help_row,
    browse_file_or_zarr,
    prompt_axis_order,
    resolve_external_path,
)
from behav3d.core.qt_help import (
    reset_scroll_on_page_change,
    _populate_device_combo,
    _seed_device_combo,
)
from behav3d.napari._preview_dims import disconnect_all_preview_dims_listeners, clear_viewer_layers
import yaml
from magicgui.widgets import create_widget
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QStackedWidget, QPushButton, QGroupBox, QFormLayout,
    QSpinBox, QDoubleSpinBox, QCheckBox, QFileDialog, QScrollArea,
    QLineEdit, QPlainTextEdit, QTextEdit, QMessageBox, QFrame, QGridLayout,
    QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QSizePolicy, QLayout,
)
from qtpy.QtCore import Qt
import pandas as pd
from pathlib import Path
import traceback

from behav3d.preprocessing.segmentation.convpaint_train import AnnotationLegendTab
import numpy as np
import dask.array as da
import shutil
import gc
import os
from functools import partial
# Scikit-learn imports for training
from sklearn.ensemble import RandomForestClassifier
import joblib


from behav3d.core.utils import convert_distance
from behav3d.napari._units import UnitGroupManager
from behav3d.napari._analysis import CollapsibleSection
from behav3d.io.images import load_image, get_image_shape, save_as_zarr, append_to_zarr, load_zarr, convert_label_file_to_zarr
from behav3d.preprocessing import zeropad_image_to_match_shape
from behav3d.preprocessing.segmentation.napari_pixelclassifier import (
    train_pixel_classifier,
    run_pixel_classifier_segmentation,
    segment_mask,
    postprocess_mask,
    make_features,
    _set_dead_mask_layer_color,
)
from behav3d.napari._background_runner import (
    any_background_work,
    BackgroundOperation,
    ProgressBarRow,
    ThreadSafeLogger,
    fire_extra_callback,
    install_busy_guard,
    refuse_if_busy,
)


# make_features is imported from napari_pixelclassifier and built per-sample
# inside _on_load_training_clicked using actual pixel sizes from metadata,
# so training and batch inference use the same physical-unit sigma values.


def _prompt_segmentation_plan(widget, md, output_dir, cell_types, *, title, name,
                              include_dead=None):
    """Ask what to do about existing APOC/ConvPaint outputs.

    Returns ``(plan, cancelled)``.  ``plan`` is ``None`` when nothing exists yet
    (the engine then simply runs everything) and ``cancelled`` is True when the
    user dismissed the dialog. ``include_dead`` (default: when the metadata has a
    dead channel and "dead" is not in ``cell_types``) adds the dead mask item;
    a cell-type-only run passes ``False``, as its backend run writes no dead mask.
    """
    from behav3d.core.metadata import has_dead_channel
    from behav3d.napari._overwrite_prompt import plan_needs_prompt, prompt_run_plan

    if include_dead is None:
        include_dead = "dead" not in cell_types and has_dead_channel(md)
    items = scan_segmentation_items(
        md, output_dir, cell_types, include_mask=True, include_dead=bool(include_dead),
    )
    if not plan_needs_prompt(items):
        return None, False
    choice, plan = prompt_run_plan(widget, title, items)
    if choice == "cancel":
        widget.log(f"{name} segmentation cancelled.")
        return None, True
    if not plan.any_work():
        widget.log(f"{name}: everything is already complete — nothing to do.")
    return plan, False


def _restore_complete_output_paths(page, cell_types, dead_mask=None):
    """A run with nothing to do still fills the empty metadata paths of complete outputs (F6).

    When every output is complete the page never calls the backend, so samples whose
    paths were never saved (the app closed during a Stop) would stay "not segmented"
    for tracking. ``cell_types`` are the run's cell types (``"dead"`` means the dead
    mask); ``dead_mask=None`` adds the dead mask when the metadata has a dead channel.
    Saves the metadata CSV and refreshes the tabs when a path was filled.
    """
    from behav3d.core.metadata import (
        has_dead_channel,
        detect_immune_cell_types_from_metadata,
        detect_organoid_types_from_metadata,
        detect_other_cell_types_from_metadata,
    )
    from behav3d.preprocessing.segmentation.segment_journal import fill_complete_output_paths

    loader = page.metadata_loader
    md = getattr(loader, "metadata", None)
    out_dir = getattr(loader, "output_dir", None)
    if md is None or not out_dir:
        return []
    try:
        prefix = {}
        for pre, detect in (("or", detect_organoid_types_from_metadata),
                            ("im", detect_immune_cell_types_from_metadata),
                            ("ot", detect_other_cell_types_from_metadata)):
            for ct in detect(md) or ():
                prefix.setdefault(str(ct), pre)
        cols = {str(ct): f"{prefix[str(ct)]}_{ct}_segments_image_path"
                for ct in cell_types if str(ct) in prefix}
        if dead_mask is None:
            dead_mask = has_dead_channel(md)
        dead_mask = bool(dead_mask or "dead" in [str(c) for c in cell_types])
        updated = md.copy()
        filled = fill_complete_output_paths(updated, out_dir, cols, dead_mask=dead_mask)
        if not filled:
            return []
        csv = (getattr(loader, "behav3d_parameters", None) or {}).get("paths", {}).get(
            "metadata_csv", "")
        if csv:
            updated.to_csv(csv, index=False)
        loader.metadata = updated
        samples = sorted({s for s, _c in filled})
        page.log(f"Restored {len(filled)} missing metadata path(s) of complete outputs "
                 f"({len(samples)} sample(s)).")
        _notify_metadata_refresh(loader, page.log, "segmentation")
        return filled
    except Exception as e:  # never let the repair break the page
        page.log(f"Warning: could not restore the metadata paths: {e}")
        return []


def _notify_metadata_refresh(metadata_loader, log_fn=None, context="segmentation"):
    """Ask the Data Preparation tab to reload metadata.csv and re-broadcast it.

    Every segmentation backend writes its new ``*_segments_path`` columns to
    the metadata CSV, but nothing told the other tabs about it — the
    Visualization tab kept the frame it was handed at load time, so results
    only appeared after a manual "Load Metadata".  Calling this at the end of
    each run closes that gap.  A ``metadata_loader`` without the method (the
    notebook widget layer) is silently ignored.
    """
    refresh = getattr(metadata_loader, "refresh_metadata_after_processing", None)
    if refresh is None:
        return
    try:
        refresh(context)
    except Exception as e:  # never let a refresh failure break a finished run
        if log_fn is not None:
            log_fn(f"⚠️ Could not refresh metadata after {context}: {e}")


def _finalize_segmentation_metadata(updated_metadata, output_dir, metadata_csv, log_fn,
                                    skip_unified=False, touched_cell_types=None,
                                    samples=None):
    """Post-segmentation housekeeping that does file I/O: multicolor cleanup + CSV write.

    Qt-free so it can run on the worker thread right after the backend returns
    (``log_fn`` must be thread-safe; the widgets' ``self.log`` is). Returns the
    cleaned metadata, or ``None`` when the backend returned nothing.

    ``samples`` (optional) limits the multicolor cleanup to those samples, the
    ones finished in this run (B4); the CSV still gets the whole table. ``None``
    cleans every sample, as before.
    """
    if updated_metadata is None:
        return None
    cleaned = run_multicolor_cleanup(
        updated_metadata, output_dir, log_fn,
        skip_unified=skip_unified, touched_cell_types=touched_cell_types,
        samples=samples,
    )
    if cleaned is None:
        cleaned = updated_metadata
    if metadata_csv:
        try:
            cleaned.to_csv(metadata_csv, index=False)
        except Exception as e:
            log_fn(f"Warning: Could not save metadata: {e}")
    return cleaned


class SegmentationTab(QWidget):
    def __init__(self, viewer: napari.Viewer, metadata_loader):
        super().__init__()
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self._init_ui()

    def _init_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        self.stack = QStackedWidget()
        self.main_layout.addWidget(self.stack)

        # -- Page 0: Placeholder --
        self.placeholder_page = QWidget()
        place_lay = QVBoxLayout(self.placeholder_page)
        self.placeholder_label = QLabel("Load metadata in the Data Preparation tab to see segmentation options.")
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setStyleSheet("color: #888; font-style: italic; font-size: 14px; padding: 20px;")
        place_lay.addWidget(self.placeholder_label)
        self.stack.addWidget(self.placeholder_page)

        # -- Page 1: Main Content --
        self.main_content = QWidget()
        layout = QVBoxLayout(self.main_content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Shared progress row used by every sub-page's Run button.  Each
        # sub-widget pulls this from its parent ``SegmentationTab`` via
        # the ``tab_progress_row`` constructor argument so all four
        # methods drive the same visual widget.  Created up-front so
        # sub-widgets can capture a reference during construction.
        self.progress_row = ProgressBarRow()

        # Method Selection: one row, no titled box (more height for the settings)
        method_group = QWidget()
        method_layout = QHBoxLayout()
        method_layout.setContentsMargins(6, 2, 6, 2)
        self.method_combo = QComboBox()

        # NOTE: this list is positionally coupled to _SEG_METHOD_MAP in
        # behav3d/napari/_queue.py — the queue maps combo index -> StepType.
        # Keep the two in the same order when adding a method.
        methods = [
            "APOC (GPU)",
            "ConvPaint (DL pixel classifier)",
            "Pixel Classifier (Random Forest)",
            "Cellpose (Deep Learning)",
            "Cellpose-SAM (zero-shot)",
            "Import segmentation",
        ]
        self.method_combo.addItems(methods)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        method_layout.addWidget(QLabel("Method:"))
        method_layout.addWidget(self.method_combo)
        method_group.setLayout(method_layout)
        layout.addWidget(method_group)

        # Stacked Widget for Method Parameters
        self.param_stack = QStackedWidget()
        
        # 0. APOC (GPU) Page  ← matches combo index 0
        self.apoc_page = APOCWidget(
            self.viewer,
            self.metadata_loader,
            log_callback=self._log,
            switch_to_visualization_callback=self._switch_to_visualization,
            tab_progress_row=self.progress_row,
        )
        self.param_stack.addWidget(self.apoc_page)

        # 1. ConvPaint Page  ← matches combo index 1
        self.convpaint_page = ConvPaintWidget(
            self.viewer,
            self.metadata_loader,
            log_callback=self._log,
            switch_to_visualization_callback=self._switch_to_visualization,
            tab_progress_row=self.progress_row,
        )
        self.param_stack.addWidget(self.convpaint_page)

        # 2. Pixel Classifier Page  ← matches combo index 2
        self.pixel_classifier_page = PixelClassifierWidget(
            self.viewer,
            self.metadata_loader,
            log_callback=self._log,
            tab_progress_row=self.progress_row,
        )
        self.param_stack.addWidget(self.pixel_classifier_page)

        # 3. Cellpose Page  ← matches combo index 3
        self.cellpose_page = CellposeWidget(
            self.viewer,
            self.metadata_loader,
            log_callback=self._log,
            tab_progress_row=self.progress_row,
        )
        self.param_stack.addWidget(self.cellpose_page)

        # 4. Cellpose-SAM Page  ← matches combo index 4
        self.cellpose_sam_page = CellposeSAMWidget(
            self.viewer,
            self.metadata_loader,
            log_callback=self._log,
            tab_progress_row=self.progress_row,
        )
        self.param_stack.addWidget(self.cellpose_sam_page)

        # 5. Import Page ← matches combo index 5
        self.import_page = ImportWidget(
            self.viewer,
            self.metadata_loader,
            log_callback=self._log,
            switch_to_data_prep_edit_callback=self._switch_to_data_prep_edit,
        )
        self.param_stack.addWidget(self.import_page)
        reset_scroll_on_page_change(self.param_stack)

        layout.addWidget(self.param_stack)
        
        # Add stretch to keep things at the top
        # layout.addStretch()

        # Add the progress row underneath the parameter stack so it sits
        # right above the log.
        layout.addWidget(self.progress_row)

        # Log Window
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(120)  # same log as the other tabs
        self.log.setStyleSheet("font-family: monospace; font-size: 11px;")
        layout.addWidget(QLabel("Log"))
        layout.addWidget(self.log)

        self.stack.addWidget(self.main_content)
        reset_scroll_on_page_change(self.stack)

        # Connect to metadata signal
        if hasattr(self.metadata_loader, "metadata_loaded"):
            self.metadata_loader.metadata_loaded.connect(self._on_metadata_loaded)
            
        # Initial state
        if self.metadata_loader.metadata is not None:
            self.stack.setCurrentIndex(1)
        else:
            self.stack.setCurrentIndex(0)

    def _on_metadata_loaded(self, metadata):
        """Metadata signal received: show options and refresh sub-widgets."""
        self.stack.setCurrentIndex(1)
        self._on_metadata_updated()

    def _on_metadata_updated(self):
        """Trigger updates in sub-widgets.

        Each sub-page's refresh is isolated in its own try/except: these
        pages are otherwise independent, so a bug in one (e.g. a stray
        numpy.bool_ handed to a Qt setter) must not silently prevent every
        page after it from ever rebuilding — that previously left the APOC/
        ConvPaint training panels stuck on their "load metadata" placeholder
        with no visible error, since a PyQt slot exception only prints to
        the console rather than the in-app log.
        """
        pages = [
            ('pixel_classifier_page', getattr(self, 'pixel_classifier_page', None)),
            ('cellpose_page', self.cellpose_page),
            ('cellpose_sam_page', getattr(self, 'cellpose_sam_page', None)),
            ('import_page', self.import_page),
            ('apoc_page', getattr(self, 'apoc_page', None)),
            ('convpaint_page', getattr(self, 'convpaint_page', None)),
        ]
        for name, page in pages:
            if page is None:
                continue
            try:
                page._on_metadata_updated()
            except Exception as e:
                traceback.print_exc()
                self._log(f"⚠️ {name} failed to refresh after metadata update: {e}")

    def _log(self, msg):
        from behav3d.napari._background_runner import redispatch_to_gui_thread

        if redispatch_to_gui_thread(self._log, msg):
            return
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.log.append(f"[{timestamp}] {msg}")
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum()
        )

    def _switch_to_data_prep_edit(self):
        """Switch the main window to the Data Preparation tab with the
        Metadata Builder already open in edit mode.

        Used by ``ImportWidget`` (the "Add a new sample or cell type"
        shortcut) so users don't need to duplicate the sample/cell-type
        editing UI here — they jump straight to it instead.
        """
        parent = self.parent()
        while parent and not hasattr(parent, 'tabs'):
            parent = parent.parent()
        if parent and hasattr(parent, 'tabs'):
            parent.tabs.setCurrentIndex(0)
            if hasattr(parent, 'data_prep_tab'):
                parent.data_prep_tab.enter_metadata_edit_mode()

    def _switch_to_visualization(self):
        """Switch the main window to the Visualization tab and load the first sample.

        Used by sub-widgets (e.g. APOCWidget) to ask the host window to
        navigate without walking the parent chain.
        """
        parent = self.parent()
        while parent and not hasattr(parent, 'tabs'):
            parent = parent.parent()
        if parent and hasattr(parent, 'tabs'):
            parent.tabs.setCurrentIndex(1)
            if hasattr(parent, 'visualization_tab'):
                self._log("  Loading first sample in Visualization Tab...")
                parent.visualization_tab.sample_combo.setCurrentIndex(0)
                parent.visualization_tab._on_load_dataset()
                for layer in self.viewer.layers:
                    if "Segments" in layer.name:
                        layer.visible = True

    def _on_method_changed(self, index):
        current_idx = self.param_stack.currentIndex()

        # If switching away from Pixel Classifier (index 2), check session
        if current_idx == 2 and self.pixel_classifier_page.is_session_active:
            from qtpy.QtWidgets import QMessageBox
            res = QMessageBox.question(
                self,
                "Switch Method?",
                "A segmentation session is active. Switching methods will clear the viewer "
                "and reset your unsaved labeling session.\n\nDo you want to proceed?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res == QMessageBox.No:
                self.method_combo.blockSignals(True)
                self.method_combo.setCurrentIndex(current_idx)
                self.method_combo.blockSignals(False)
                return
            else:
                self.cleanup_session()

        # If switching away from APOC tab (index 0), remove training layers
        elif current_idx == 0 and self.apoc_page._is_session_active:
            from qtpy.QtWidgets import QMessageBox
            res = QMessageBox.question(
                self,
                "Switch Method?",
                "APOC training layers are loaded in the viewer. Switching methods will remove them.\n\nDo you want to proceed?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res == QMessageBox.No:
                self.method_combo.blockSignals(True)
                self.method_combo.setCurrentIndex(current_idx)
                self.method_combo.blockSignals(False)
                return
            else:
                self.apoc_page.cleanup_session()

        # If switching away from ConvPaint tab (index 1), remove training layers
        elif current_idx == 1 and getattr(self.convpaint_page, "_is_session_active", False):
            from qtpy.QtWidgets import QMessageBox
            res = QMessageBox.question(
                self,
                "Switch Method?",
                "ConvPaint training layers are loaded in the viewer. Switching methods will remove them.\n\nDo you want to proceed?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res == QMessageBox.No:
                self.method_combo.blockSignals(True)
                self.method_combo.setCurrentIndex(current_idx)
                self.method_combo.blockSignals(False)
                return
            else:
                self.convpaint_page.cleanup_session()

        self.param_stack.setCurrentIndex(index)
        # A stopped/failed run's label shows only on the page that ran it (D18).
        self.progress_row.show_for(self.param_stack.currentWidget())

        # If switching to APOC tab (index 0), refresh it
        if index == 0:
            self.apoc_page._on_metadata_updated()
        elif index == 1:
            self.convpaint_page._on_metadata_updated()
        # Cellpose (index 3): re-read the channel config in case it was edited
        # from the Cellpose-SAM page since this page was built -- both pages
        # embed the same ChannelConfigPanel, writing to the same config block.
        elif index == 3:
            self.cellpose_page._on_metadata_updated()
        # Cellpose-SAM (index 4): re-probe the sidecar env in case it was set up
        # from elsewhere since this page was built, and re-read the channel
        # config in case it was edited from the Cellpose page.
        elif index == 4:
            self.cellpose_sam_page._on_metadata_updated()
        # If switching to Import tab (index 5), refresh it to avoid outdated info
        elif index == 5:
            self.import_page._on_metadata_updated()

    def request_tab_exit(self):
        """Called by the main widget when the user tries to leave this tab."""
        from qtpy.QtWidgets import QMessageBox

        # 1. Pixel Classifier Page
        if self.pixel_classifier_page.is_session_active:
            res = QMessageBox.question(
                self,
                "Leave Segmentation Tab?",
                "A segmentation session is active. Switching tabs will clear the viewer "
                "and reset your unsaved labeling session.\n\nDo you want to leave?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res == QMessageBox.No:
                return False
            save_res = QMessageBox.question(
                self, "Save Labels?",
                "Do you want to save your user labels before leaving?",
                QMessageBox.Yes | QMessageBox.No
            )
            if save_res == QMessageBox.Yes:
                # Copied now, written in the background; the layers are removed next.
                self.pixel_classifier_page._save_user_labels(allow_sync_fallback=True)
            self.cleanup_session()
            return True

        # 2. APOC Page
        if self.apoc_page._is_session_active:
            res = QMessageBox.question(
                self,
                "Leave Segmentation Tab?",
                "APOC training layers are loaded in the viewer. Leaving this tab will remove them.\n\nDo you want to leave?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res == QMessageBox.No:
                return False
            save_res = QMessageBox.question(
                self, "Save Labels?",
                "Do you want to save your user labels before leaving?",
                QMessageBox.Yes | QMessageBox.No
            )
            if save_res == QMessageBox.Yes:
                self.apoc_page._save_apoc_user_labels(allow_sync_fallback=True)
            self.apoc_page.cleanup_session()
            return True

        # 3. ConvPaint Page
        if getattr(self.convpaint_page, "_is_session_active", False):
            res = QMessageBox.question(
                self,
                "Leave Segmentation Tab?",
                "ConvPaint training layers are loaded in the viewer. Leaving this tab will remove them.\n\nDo you want to leave?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res == QMessageBox.No:
                return False
            save_res = QMessageBox.question(
                self, "Save Labels?",
                "Do you want to save your user labels before leaving?",
                QMessageBox.Yes | QMessageBox.No
            )
            if save_res == QMessageBox.Yes:
                self.convpaint_page._save_convpaint_user_labels(allow_sync_fallback=True)
            self.convpaint_page.cleanup_session()
            return True

        return True

    def cleanup_session(self):
        """Clear viewer and reset tab state (Pixel Classifier, APOC, ConvPaint)."""
        self.pixel_classifier_page.reset_ui()
        self.apoc_page.cleanup_session()
        if hasattr(self, "convpaint_page"):
            self.convpaint_page.cleanup_session()

def _cfg_get(cfg: dict, dotted_key: str, default=None):
    """Get a value from a nested dict using dotted key notation."""
    cur = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


# Layer-name patterns used by all three segmentation methods (CPU Pixel
# Classifier, APOC, ConvPaint).  Any layer whose name matches one of these
# is considered "owned" by the segmentation session and must be removed
# when the session ends, so the viewer is clean for the next tab/method.
_SEGMENTATION_LAYER_PATTERNS = (
    "Channel ",                # input channel images: "Channel 0", "Channel 1", ...
    "User Provided Labels",    # user-painted labels
    "Pixel Classification",    # CPU/APOC prediction-mask labels
    "Probability Map",         # APOC / ConvPaint probability maps
    " Segments",               # instance segmentation labels: "<CellType> Segments"
)


def _remove_segmentation_layers(viewer) -> int:
    """Remove every layer matching the shared segmentation patterns.

    Returns the number of layers removed (mostly for logging).  Safe to
    call repeatedly; missing layers are silently ignored.
    """
    if viewer is None:
        return 0
    to_remove = []
    for layer in list(viewer.layers):
        name = getattr(layer, "name", "") or ""
        for pat in _SEGMENTATION_LAYER_PATTERNS:
            if pat in name:
                to_remove.append(layer)
                break
    for layer in to_remove:
        try:
            viewer.layers.remove(layer)
        except Exception:
            pass
    return len(to_remove)


# ── "Training" / "Apply" panels pinned under a classifier page ──────────
# The pixel-classifier pages (APOC, ConvPaint, Pixel Classifier) keep their
# settings in a scroll area and their run buttons in two panels below it, so
# the buttons stay in view while scrolling through the settings. Each panel
# folds down to its main button so the settings keep most of the height.
# Cellpose-SAM has a pinned "Apply" panel of the same kind for its Run row.

_ACTION_PANEL_QSS = (
    "QFrame#actionPanel { border: 1px solid #5a5f6a; border-radius: 4px; background: #2b2e36; }"
    "QFrame#actionPanel QLabel, QFrame#actionPanel QCheckBox,"
    " QWidget#panelRow, QWidget#panelHeader { background: transparent; }"
    "QFrame#actionPanel QPushButton { border: none; border-radius: 4px; }"
)
_PANEL_BUTTON_HEIGHT = 28

# napari gives every spin box a minimum of about 124 px (min-width 70 plus padding
# and arrows); two of them on one row do not fit the ~270 px settings area.
_NARROW_SETTINGS_QSS = "QAbstractSpinBox { min-width: 36px; }"


def _panel_settings():
    """Per-user store for whether each panel is open (no experiment data).

    ``BEHAV3D_UI_SETTINGS_FILE`` points it at an ini file instead: a test hook
    (see test/conftest.py) so tests never touch the user's own settings.
    """
    from qtpy.QtCore import QSettings
    path = os.environ.get("BEHAV3D_UI_SETTINGS_FILE")
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings("BEHAV3D", "Explorer")


def _is_fixed_width(widget):
    return (widget.sizePolicy().horizontalPolicy() == QSizePolicy.Fixed
            or widget.minimumWidth() == widget.maximumWidth())


def _compact_spin(spin, width):
    """A narrow spin box without arrows (type a value or use the scroll wheel)."""
    from qtpy.QtWidgets import QAbstractSpinBox
    spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
    spin.setAlignment(Qt.AlignCenter)
    spin.setFixedWidth(width)
    spin.setStyleSheet("QSpinBox { min-width: 0px; padding: 0px 2px; }")


class _PanelRow(QWidget):
    """One row of an :class:`_ActionPanel`.

    Buttons sit side by side when their labels fit and are stacked otherwise,
    so no label is cut off. *main* rows stay visible while the panel is
    folded. The row hides itself while everything in it is hidden.
    """

    def __init__(self, *widgets, main=False, parent=None):
        super().__init__(parent)
        from qtpy.QtWidgets import QAbstractButton, QBoxLayout
        self.setObjectName("panelRow")
        self._lay = QBoxLayout(QBoxLayout.LeftToRight, self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(4)
        # The row may get narrower than its buttons side by side: it then stacks them.
        self._lay.setSizeConstraint(QLayout.SetNoConstraint)
        self.main = main
        self._panel_open = True
        self._widgets = list(widgets)
        for w in self._widgets:
            fixed = _is_fixed_width(w)
            if isinstance(w, QAbstractButton) and not fixed:
                w.setMinimumHeight(_PANEL_BUTTON_HEIGHT)
            # A fixed-size button ("+🛒") stays at the right when the row stacks.
            if fixed:
                self._lay.addWidget(w, 0, Qt.AlignRight)
            else:
                self._lay.addWidget(w, 1)
            w.installEventFilter(self)
        self._sync()

    @staticmethod
    def _shown(w):
        return not (w.isHidden() and w.testAttribute(Qt.WA_WState_ExplicitShowHide))

    def set_panel_open(self, is_open):
        self._panel_open = bool(is_open)
        self._sync()

    def detach(self):
        """Stop following the row's widgets (before the row is deleted)."""
        for w in self._widgets:
            w.removeEventFilter(self)
        self._widgets = []

    def _sync(self):
        if self.parent() is None:  # never show the row as a window of its own
            return
        has_content = any(self._shown(w) for w in self._widgets)
        self.setVisible(has_content and (self.main or self._panel_open))
        self._adapt()
        panel = self.parentWidget()
        if isinstance(panel, _ActionPanel):  # keep its "+N more" count current
            panel._refresh_summary()

    def eventFilter(self, obj, event):
        from qtpy.QtCore import QEvent
        if event.type() in (QEvent.ShowToParent, QEvent.HideToParent):
            self._sync()
        return False

    def minimumSizeHint(self):
        # As narrow as the widest single widget (the buttons then stack).
        from qtpy.QtCore import QSize
        shown = [w for w in self._widgets if self._shown(w)]
        width = max((max(w.minimumSizeHint().width(), w.minimumWidth()) for w in shown), default=0)
        return QSize(width, self._lay.minimumSize().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._adapt()

    def showEvent(self, event):
        super().showEvent(event)
        self._adapt()

    def event(self, event):
        from qtpy.QtCore import QEvent
        if event.type() == QEvent.LayoutRequest:  # e.g. a button's text changed
            self._adapt()
        return super().event(event)

    def _adapt(self):
        from qtpy.QtWidgets import QAbstractButton, QBoxLayout
        buttons = [w for w in self._widgets if isinstance(w, QAbstractButton) and self._shown(w)]
        need = sum(b.maximumWidth() if _is_fixed_width(b) else b.sizeHint().width() for b in buttons)
        need += self._lay.spacing() * (len(buttons) - 1)
        side_by_side = len(buttons) < 2 or need <= self.width()
        direction = QBoxLayout.LeftToRight if side_by_side else QBoxLayout.TopToBottom
        if self._lay.direction() != direction:
            self._lay.setDirection(direction)
            self.updateGeometry()


class _PanelHeader(QWidget):
    """The clickable header row of an :class:`_ActionPanel`."""

    def __init__(self, on_click, parent=None):
        super().__init__(parent)
        self._on_click = on_click
        self.setObjectName("panelHeader")
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self._on_click()
        super().mouseReleaseEvent(event)


class _ActionPanel(QFrame):
    """A bordered panel pinned under a page's settings, which folds to its main rows.

    Clicking the header opens or folds the panel. Text next to the title shows
    what the main button will use (see :meth:`set_summary`), or, while folded,
    how many buttons are tucked away. Whether the panel is open is remembered
    per user under *settings_key*.
    """

    def __init__(self, title, settings_key, default_open=True, parent=None):
        super().__init__(parent)
        from qtpy.QtCore import QSize
        from qtpy.QtWidgets import QToolButton
        self.setObjectName("actionPanel")
        self.setStyleSheet(_ACTION_PANEL_QSS)
        self._key = f"segmentation_panels/{settings_key}_open"
        self._rows = []
        self._summary_text = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(4)

        self._header = _PanelHeader(lambda: self.set_open(not self._open))
        header = QHBoxLayout(self._header)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        self._toggle = QToolButton()
        self._toggle.setText(title)
        self._toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle.setIconSize(QSize(10, 10))
        self._toggle.setCursor(Qt.PointingHandCursor)
        self._toggle.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; font-size: 13px; color: #e4e6ea; "
            "background: transparent; padding: 2px 0px; }"
            "QToolButton:hover { color: #ffffff; }"
        )
        self._toggle.clicked.connect(lambda: self.set_open(not self._open))
        header.addWidget(self._toggle)
        self._summary = QLabel("")
        self._summary.setStyleSheet("color: #9aa1aa; font-size: 11px;")
        self._summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header.addWidget(self._summary, 1)
        lay.addWidget(self._header)

        stored = _panel_settings().value(self._key, None)
        if stored is None:
            is_open = default_open
        else:
            is_open = str(stored).lower() in ("true", "1")
        self._open = is_open
        self._apply_open()

    def is_open(self):
        return self._open

    def set_open(self, is_open, remember=True):
        self._open = bool(is_open)
        self._apply_open()
        if remember:
            _panel_settings().setValue(self._key, self._open)

    def _apply_open(self):
        self._toggle.setArrowType(Qt.DownArrow if self._open else Qt.RightArrow)
        tip = "Click to fold this panel to its main buttons" if self._open else "Click to show all buttons"
        self._header.setToolTip(tip)
        self._toggle.setToolTip(tip)
        for row in self._rows:
            row.set_panel_open(self._open)
        self._refresh_summary()

    def _hidden_button_count(self):
        from qtpy.QtWidgets import QAbstractButton
        return sum(
            1 for row in self._rows if not row.main
            for w in row._widgets if isinstance(w, QAbstractButton) and row._shown(w)
        )

    def _refresh_summary(self):
        text, style = self._summary_text, "color: #9aa1aa; font-size: 11px;"
        if isinstance(text, tuple):
            text, style = text
        if not text and not self._open:
            n = self._hidden_button_count()
            text = f"+{n} more" if n else ""
        self._summary.setText(text)
        self._summary.setStyleSheet(style)
        self._summary.setToolTip(text)

    def set_summary(self, text, warning=False):
        """Text next to the title, e.g. the settings the main button will use."""
        self._summary_text = (text, "color: #f0ad4e; font-size: 11px;") if warning else text
        self._refresh_summary()

    def add_row(self, *widgets, main=False):
        """Add a row of widgets; *main* rows stay visible while the panel is folded."""
        row = _PanelRow(*widgets, main=main, parent=self)
        self.layout().addWidget(row)
        row.set_panel_open(self._open)
        self._rows.append(row)
        self._refresh_summary()
        return row

    def clear(self):
        """Remove and delete every row (and the widgets in it)."""
        for row in self._rows:
            row.detach()
            self.layout().removeWidget(row)
            row.hide()
            row.setParent(None)
            row.deleteLater()
        self._rows = []
        self._refresh_summary()


def _panel_heading(text):
    """A small grey sub-heading inside an action panel."""
    label = QLabel(text)
    label.setStyleSheet("color: #9aa1aa; font-size: 11px; font-weight: bold; margin-top: 2px;")
    return label


def _timepoints_workers_row(check_process_all, spin_workers, workers_tip=""):
    """The "process all timepoints" checkbox and "Workers: [n]" on one line, as one widget."""
    row = QWidget()
    row.setObjectName("panelRow")
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addWidget(check_process_all)
    lay.addSpacing(12)
    lay.addStretch(1)
    label = QLabel("Workers:")
    lay.addWidget(label)
    _compact_spin(spin_workers, 48)
    if workers_tip:
        label.setToolTip(workers_tip)
        spin_workers.setToolTip(workers_tip)
    lay.addWidget(spin_workers)
    return row


def _timepoint_range_row(spin_t_start, spin_t_end):
    """"From t: [a]  to t: [b]" as one widget (shown when not all timepoints are run)."""
    row = QWidget()
    row.setObjectName("panelRow")
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addWidget(QLabel("From t:"))
    _compact_spin(spin_t_start, 52)
    lay.addWidget(spin_t_start)
    lay.addSpacing(8)
    lay.addWidget(QLabel("to t:"))
    _compact_spin(spin_t_end, 52)
    lay.addWidget(spin_t_end)
    lay.addStretch(1)
    return row


def _bind_apply_summary(panel, check_process_all, spin_t_start, spin_t_end, spin_workers,
                        live_preview_box=None):
    """Keep the Apply panel's header showing the timepoints and workers a run will use.

    With *live_preview_box* the summary ends " · preview" while it is ticked, or
    reads just "live preview" when that is all there is to say (Cellpose-SAM,
    whose panel has no timepoint or worker controls: pass ``None`` for those).
    """
    def update(*_):
        text, warning = "", False
        if check_process_all is not None:
            n = spin_workers.value()
            workers = f"{n} worker{'s' if n != 1 else ''}"
            if check_process_all.isChecked():
                text = f"all timepoints · {workers}"
            else:
                t0, t1 = spin_t_start.value(), spin_t_end.value()
                text, warning = f"timepoints {t0}–{t1} · {workers}", t0 > t1
        if live_preview_box is not None and live_preview_box.isChecked():
            text = f"{text} · preview" if text else "live preview"
        panel.set_summary(text, warning=warning)
    if check_process_all is not None:
        check_process_all.toggled.connect(update)
        spin_t_start.valueChanged.connect(update)
        spin_t_end.valueChanged.connect(update)
        spin_workers.valueChanged.connect(update)
    if live_preview_box is not None:
        live_preview_box.toggled.connect(update)
    update()


def _make_run_controls(page, page_key, run_button, other_run_buttons=()):
    """``page.run_controls`` for an Apply panel (live preview, Run ↔ Stop, Follow latest).

    Returns the :class:`~behav3d.napari._run_controls.RunControls`; the caller puts
    its "Show live preview" box under the timepoint rows and
    :func:`_add_follow_row` under the last Run button. ``page.live_session`` is
    the run session of the current run (``None`` when idle).
    """
    from behav3d.napari._run_controls import RunControls

    controls = RunControls(page_key, run_button, other_run_buttons=other_run_buttons, parent=page)
    page.run_controls = controls
    page.live_session = None
    return controls


def _add_follow_row(panel, controls):
    """"Follow latest" under the last Run button: a main row, so it stays when the
    panel is folded; hidden (with its row) while no run goes."""
    return panel.add_row(controls.follow_box, main=True)


def _pin_panels(page_layout, scroll, *panels):
    """Put the panels under the page's scroll area; spare height goes to the settings."""
    page_layout.setSpacing(6)
    page_layout.setStretchFactor(scroll, 1)
    for panel in panels:
        page_layout.addWidget(panel)


# ── Live run wiring (build-plan interfaces 2, 8, 9) ──────────────────────────
# Each asynchronous batch run of APOC and ConvPaint gets a ``LiveRunSession``
# (``_seg_live_run``): manual-edit warning, unsaved-work question, Run -> Stop,
# live preview. Cellpose v3 uses the session for the manual-edit warning only.
def _ancestor_attr(widget, name):
    """``getattr(p, name)`` of the first of ``widget`` and its parents that has it."""
    p = widget
    while p is not None:
        value = getattr(p, name, None)
        if value is not None:
            return value
        try:
            p = p.parent()
        except (RuntimeError, TypeError):  # deleted, or not a QObject
            return None
    return None


def _segmentation_tab_of(page):
    """The ``SegmentationTab`` holding ``page`` (None for a page on its own)."""
    p = page
    while p is not None:
        if hasattr(p, "pixel_classifier_page") and hasattr(p, "apoc_page"):
            return p
        try:
            p = p.parent()
        except (RuntimeError, TypeError):
            return None
    return None


def _settle_background(bg, timeout_ms=120000):
    """Wait, pumping events, until the job on ``bg`` has finished.

    "Save and run" saves a labeling session with the page's own save, which may
    write in the background on that page's ``BackgroundOperation``; the run (on
    the same or another page) can only start once that save is done.
    """
    if bg is None:
        return
    try:
        if not bg.is_running():
            return
        bg.wait(timeout_ms)
        from behav3d.core.qt_events import pump_events

        for _ in range(3):  # deliver the queued "thread finished" call
            pump_events()
    except Exception:
        traceback.print_exc()


def _labeling_probe(page):
    """``UnsavedProbe`` for a page's labeling session (Pixel Classifier, APOC, ConvPaint)."""
    from behav3d.napari._seg_live_run import UnsavedProbe

    if isinstance(page, PixelClassifierWidget):
        label, flag, save_name, end_name = ("Pixel Classifier", "is_session_active",
                                            "_save_user_labels", "reset_ui")
    elif isinstance(page, APOCWidget):
        label, flag, save_name, end_name = ("APOC", "_is_session_active",
                                            "_save_apoc_user_labels", "cleanup_session")
    elif isinstance(page, ConvPaintWidget):
        label, flag, save_name, end_name = ("ConvPaint", "_is_session_active",
                                            "_save_convpaint_user_labels", "cleanup_session")
    else:
        return None

    def save():
        # The page's own save (D6). It may start a background write: let it
        # finish so the run can start. A missing label layer is not an error.
        getattr(page, save_name)(allow_sync_fallback=True)
        _settle_background(getattr(page, "_bg", None))
        return True

    return UnsavedProbe(label=label,
                        is_unsaved=lambda: bool(getattr(page, flag, False)),
                        save=save,
                        end=lambda: getattr(page, end_name)())


def _unsaved_probes(page):
    """Probes for every labeling session the live preview's clear would end."""
    tab = _segmentation_tab_of(page)
    if tab is None:
        pages = [page]
    else:
        pages = [getattr(tab, name, None)
                 for name in ("pixel_classifier_page", "apoc_page", "convpaint_page")]
    probes = []
    for p in pages:
        probe = _labeling_probe(p) if p is not None else None
        if probe is not None:
            probes.append(probe)
    return tuple(probes)


def _new_live_session(page, *, method, page_key, interactive, live_preview,
                      extra_callbacks, run_controls=True):
    """A ``LiveRunSession`` for one run of ``page`` (interface 9).

    ``run_controls=False`` (Cellpose v3): no Run/Stop handling, no progress row,
    no preview; the session only asks the manual-edit question and marks records.
    """
    from behav3d.napari._seg_live_run import LiveRunSession

    with_controls = bool(run_controls)
    return LiveRunSession(
        page, method=method, page_key=page_key, viewer=page.viewer,
        controls=getattr(page, "run_controls", None) if with_controls else None,
        progress_row=getattr(page, "tab_progress_row", None) if with_controls else None,
        log=page.log, interactive=bool(interactive),
        live_preview=live_preview if with_controls else False,
        extra_callbacks=extra_callbacks,
        unsaved_probes=_unsaved_probes(page) if with_controls else (),
        viz_tab=_ancestor_attr(page, "visualization_tab"),
    )


def _run_completed(ledger):
    """True when every sample with work started and finished (the backend's own count)."""
    try:
        starts = ledger.started()
        if not starts:
            return False
        if not all(ledger.is_finished(s.sample, s.cell_type) for s in starts):
            return False
        last = max(starts, key=lambda s: int(s.index))
        return int(last.index) + 1 >= int(last.n_samples)
    except Exception:
        return False


def _finish_live_session(page, session, error=None):
    """End ``session`` on the GUI thread (first thing in on_done / on_failed) and
    return its outcome; ``page.live_session`` goes back to ``None``.

    A Stop that landed during the last timepoint of the last sample came too late:
    the backend finished every sample, so the run ends as done, not stopped.
    """
    from behav3d.core.live_run import RunOutcome

    if session is None:
        return RunOutcome.FAILED if error else RunOutcome.DONE
    if error is None and session.stop.is_set() and _run_completed(session.events):
        # StopRequest has no public "withdraw"; its Event is the only state.
        event = getattr(session.stop, "_event", None)
        if event is not None:
            event.clear()
    try:
        outcome = session.finish(error)
    except Exception:
        traceback.print_exc()
        if error:
            outcome = RunOutcome.FAILED
        else:
            outcome = RunOutcome.STOPPED if session.stop.is_set() else RunOutcome.DONE
    if getattr(page, "live_session", None) is session:
        page.live_session = None
    return outcome


def _with_finished_paths(metadata, ledger):
    """A copy of ``metadata`` with the output paths of the samples ``ledger`` saw finish.

    After a failure the backend's result is lost; the samples finished before it
    still get their paths in the CSV (R-22). The paths are the label arrays each
    sample's ``sample_started`` named (``"dead mask"`` -> ``dead_mask_path``),
    where they exist on disk.
    """
    from behav3d.core.metadata import (
        detect_immune_cell_types_from_metadata,
        detect_organoid_types_from_metadata,
        detect_other_cell_types_from_metadata,
    )

    md = metadata.copy()
    if "sample_name" not in md.columns:
        return md
    prefix = {}
    for pre, detect in (("or", detect_organoid_types_from_metadata),
                        ("im", detect_immune_cell_types_from_metadata),
                        ("ot", detect_other_cell_types_from_metadata)):
        for ct in detect(md) or ():
            prefix.setdefault(str(ct), pre)
    names = md["sample_name"].astype(str).str.strip()
    for start in ledger.started():
        if not ledger.is_finished(start.sample, start.cell_type):
            continue
        rows = (names == str(start.sample).strip()).to_numpy()
        if not rows.any():
            continue
        for name, path in dict(start.label_paths or {}).items():
            if not Path(path).exists():
                continue
            if name == "dead mask":
                col = "dead_mask_path"
            elif str(name) in prefix:
                col = f"{prefix[str(name)]}_{name}_segments_image_path"
            else:
                continue
            if col not in md.columns:
                md[col] = pd.Series(pd.NA, index=md.index, dtype="object")
            elif md[col].dtype != "object":
                md[col] = md[col].astype("object")
            md.loc[rows, col] = str(path)
    return md


def _is_path_column(col):
    col = str(col)
    return col.endswith("_segments_image_path") or col == "dead_mask_path"


def _filled_path_columns(metadata):
    """``{sample: {segment path columns that hold a path}}``: a snapshot taken before a run."""
    out = {}
    if metadata is None or "sample_name" not in getattr(metadata, "columns", ()):
        return out
    cols = [c for c in metadata.columns if _is_path_column(c)]
    for _i, row in metadata.iterrows():
        filled = set()
        for c in cols:
            v = row.get(c)
            if isinstance(v, str) and v.strip():
                filled.add(c)
        out.setdefault(str(row["sample_name"]).strip(), set()).update(filled)
    return out


def _samples_with_new_paths(before, metadata):
    """Samples of ``metadata`` that hold a segment path ``before`` (``_filled_path_columns``)
    did not: the run completed them. Pixel Classifier finalises a resumed sample whose
    timepoints were all done before the run without a ``sample_finished``; it still
    belongs to the samples segmented in this run (B4)."""
    after = _filled_path_columns(metadata)
    return [s for s, cols in after.items() if cols - before.get(s, set())]


def _preview_cache_bytes(metadata, output_dir, n_label_arrays):
    """Memory the live preview's reader keeps: the newest frame and the frame on
    screen (D17), each raw (all channels) plus ``n_label_arrays`` label frames, for
    the largest sample. Read from zarr metadata only; 0 when nothing is readable.
    Label frames are counted at 4 bytes per voxel (an upper bound for uint16/uint32)."""
    try:
        from behav3d.io.formats.zarr import load_zarr
    except Exception:
        return 0
    if metadata is None or "sample_name" not in getattr(metadata, "columns", ()):
        return 0
    largest = 0
    for _i, row in metadata.iterrows():
        sample = str(row["sample_name"]).strip()
        candidates = []
        raw = row.get("raw_image_path")
        if isinstance(raw, str) and raw.strip():
            candidates.append(Path(raw.strip()))
        if output_dir is not None:
            candidates.append(Path(output_dir) / "images" / sample / f"{sample}.zarr")
        for path in candidates:
            try:
                if not path.exists():
                    continue
                arr = load_zarr(path)
                shape = tuple(int(s) for s in arr.shape)
                if len(shape) < 2:
                    continue
                elems = int(np.prod(shape[1:]))
                n_c = 1
                if len(shape) == 5:
                    order = str(row.get("dimension_order") or "TCZYX").upper()
                    n_c = shape[order.index("C")] if "C" in order and len(order) == 5 else 1
                raw_bytes = elems * int(np.dtype(arr.dtype).itemsize)
                label_bytes = (elems // max(1, n_c)) * 4 * int(n_label_arrays)
                largest = max(largest, 2 * (raw_bytes + label_bytes))
                break
            except Exception:
                continue
    return largest


class _PassNumbering:
    """``RunEvents`` in front of the session's ledger for a Cellpose-SAM run made of
    one backend call per cell type: the backend numbers cell types within its own
    call ("(1/1)" each time), so ``sample_started`` gets the cell type's place among
    the cell types of the whole run ("tcell (1/2)", "tumor (2/2)", D13). Worker
    thread, no I/O; never raises (an unknown cell type goes through unchanged)."""

    def __init__(self, events, cell_types):
        self._events = events
        self._cell_types = [str(c) for c in cell_types]

    def sample_started(self, start):
        try:
            import dataclasses

            ct = getattr(start, "cell_type", None)
            if ct is not None and str(ct) in self._cell_types:
                start = dataclasses.replace(
                    start, ct_index=self._cell_types.index(str(ct)),
                    n_cell_types=len(self._cell_types))
        except Exception:
            pass
        self._events.sample_started(start)

    def timepoint_done(self, sample, t, cell_type=None):
        self._events.timepoint_done(sample, t, cell_type=cell_type)

    def sample_finished(self, sample, cell_type=None):
        self._events.sample_finished(sample, cell_type=cell_type)


class PerClassLegendWidget(QWidget):
    """Clickable legend for Random Forest and APOC that use one layer per cell type."""
    def __init__(self, viewer, all_cell_types, has_death=False, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.all_cell_types = all_cell_types
        self.has_death = has_death

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(6)

        intro = QLabel(
            "<b>Annotation legend.</b> Click a button to select the target layer and set the active "
            "brush (Eraser, Background, or Foreground). The layers of the other classes are hidden."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(intro)

        def create_button(text, color_hex, group, label_idx):
            btn = QPushButton(text)
            text_color = "white" if color_hex not in ("none", "white", "#ffffff", "transparent") else "black"
            bg_color = "transparent" if color_hex == "none" else color_hex
            btn.setStyleSheet(f"background-color: {bg_color}; color: {text_color}; font-size: 11px; padding: 4px 3px; border: 1px solid #555; border-radius: 2px;")
            # Never narrower than its label: in a narrow dock the legend clips at its
            # right edge instead of cutting every label ("1: Background" stays readable).
            btn.setMinimumWidth(btn.sizeHint().width())
            btn.clicked.connect(lambda _, g=group, idx=label_idx: self._select_brush(g, idx))
            return btn

        # Per class: its name, then its three brushes underneath, in shared columns.
        # A class is named as in its layer names ("Tumor", "Dead").
        self.groups = (["Dead"] if self.has_death else []) + [ct.capitalize() for ct in self.all_cell_types]
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        for i, group in enumerate(self.groups):
            name = QLabel(f"<b>{group}</b>")
            if i:
                name.setContentsMargins(0, 6, 0, 0)  # reads as the heading of its own brushes
            grid.addWidget(name, 2 * i, 0, 1, 3)
            grid.addWidget(create_button("0: Eraser", "none", group, 0), 2 * i + 1, 0)
            grid.addWidget(create_button("1: Background", "#8b3a26", group, 1), 2 * i + 1, 1)
            grid.addWidget(create_button("2: Foreground", "#00ffff", group, 2), 2 * i + 1, 2)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)

        layout.addStretch()
        self.setLayout(layout)

    @staticmethod
    def _class_layer_names(group):
        """Names of the layers that belong to one class (labels, prediction, segments)."""
        return {
            f"User Provided Labels ({group})",
            f"Probability Map ({group})",
            f"Pixel Classification ({group})",
            f"{group} Segments",
        }

    def _focus_class(self, group):
        """Hide the layers of the other classes and show this class's user labels."""
        others = set()
        for other in self.groups:
            if other != group:
                others |= self._class_layer_names(other)
        own_labels = f"User Provided Labels ({group})"
        for lyr in self.viewer.layers:
            if lyr.name in others:
                lyr.visible = False
            elif lyr.name == own_labels:
                lyr.visible = True

    def _select_brush(self, group, label_idx):
        layer_name = f"User Provided Labels ({group})"
        layer = None
        for lyr in self.viewer.layers:
            if lyr.name == layer_name:
                layer = lyr
                break
        if layer is None:
            return

        self._focus_class(group)
        layer.selected_label = label_idx
        try:
            layer.mode = "paint"
        except Exception:
            pass
        try:
            self.viewer.layers.selection.active = layer
        except Exception:
            try:
                self.viewer.layers.selection = {layer}
            except Exception:
                pass


def _run_multicolor_cleanup_if_needed(metadata_loader, log_fn, skip_unified=False,
                                      touched_cell_types=None):
    """Run multicolor redundancy cleanup after segmentation (``metadata_loader`` form).

    Thin wrapper over :func:`run_multicolor_cleanup` for callers that hold the
    metadata loader. GUI thread or not, it only reads ``metadata`` / ``output_dir``.
    """
    return run_multicolor_cleanup(
        metadata_loader.metadata, metadata_loader.output_dir, log_fn,
        skip_unified=skip_unified, touched_cell_types=touched_cell_types,
    )


def run_multicolor_cleanup(metadata, output_dir, log_fn, skip_unified=False,
                           touched_cell_types=None, samples=None):
    """Run multicolor redundancy cleanup after segmentation. Qt-free.

    Safe to call from a worker thread: it touches no widgets and receives
    ``metadata`` / ``output_dir`` explicitly (``log_fn`` must itself be
    thread-safe, e.g. a :class:`ThreadSafeLogger`).

    ``touched_cell_types`` limits the work to families containing at least one of
    the cell types (re)segmented in this run; the whole family is still
    corrected, because resolving overlaps needs every member. ``None`` means the
    run covered everything.

    ``samples`` limits the work to the rows of those samples (the samples finished
    in this run, B4); their corrected paths are merged back into the full table,
    so every other row stays as it was (e.g. a stopped sample whose path the run
    cleared). ``None`` cleans every sample in ``metadata``, as before.
    """
    if skip_unified:
        log_fn(
            "Skipping multicolor cleanup: unified ConvPaint already "
            "produces mutually-exclusive per-cell-type masks."
        )
        return metadata

    if metadata is None or metadata.empty:
        return metadata

    if samples is not None:
        if "sample_name" not in metadata.columns:
            return metadata
        wanted = {str(s).strip() for s in samples}
        rows = metadata["sample_name"].astype(str).str.strip().isin(wanted).to_numpy()
        if not rows.any():
            return metadata  # no sample finished in this run: nothing to clean
        part = metadata[rows]
        cleaned_part = run_multicolor_cleanup(
            part, output_dir, log_fn, touched_cell_types=touched_cell_types,
        )
        return _merge_cleaned_rows(metadata, rows, part, cleaned_part, log_fn)

    from behav3d.core.metadata import (
        is_multicolor_celltype, 
        multicolor_base_name,
        detect_organoid_types_from_metadata,
        detect_immune_cell_types_from_metadata,
        detect_other_cell_types_from_metadata
    )
    all_cell_types = (
        detect_organoid_types_from_metadata(metadata) +
        detect_immune_cell_types_from_metadata(metadata) +
        detect_other_cell_types_from_metadata(metadata)
    )

    families = {}
    for cell_type in all_cell_types:
        if not is_multicolor_celltype(cell_type):
            continue
        base_name = multicolor_base_name(cell_type)
        families.setdefault(base_name, []).append(cell_type)

    if not families:
        return metadata

    from behav3d.preprocessing.segmentation.multicolor_segment_processing import (
        apply_multicolor_segment_correction_for_base,
    )

    touched = None if touched_cell_types is None else {str(c) for c in touched_cell_types}

    cleaned_metadata = metadata
    for base_name, family_cell_types in sorted(families.items()):
        if len(family_cell_types) < 2:
            continue
        if touched is not None and not touched.intersection(family_cell_types):
            continue  # this run did not (re)segment any member of the family
        log_fn(
            f"Running multicolor cleanup for '{base_name}' after batch segmentation: "
            f"{sorted(family_cell_types)}"
        )
        cleaned_metadata = apply_multicolor_segment_correction_for_base(
            metadata=cleaned_metadata,
            output_dir=str(output_dir),
            base_cell_type=base_name,
            n_channels=len(family_cell_types),
            overwrite=True,
            n_workers=1,
        )

    return cleaned_metadata


def _merge_cleaned_rows(full, rows, part, cleaned_part, log_fn):
    """``full`` with the rows ``rows`` (a boolean array) taken from ``cleaned_part``.

    ``cleaned_part`` is what the cleanup returned for ``part`` (``full[rows]``):
    the same rows in the same order, with corrected path columns. Only columns
    whose values changed are written back; every other row of ``full`` is kept.
    """
    if cleaned_part is None or cleaned_part is part:
        return full
    if len(cleaned_part) != len(part):
        log_fn("Warning: multicolor cleanup returned a different number of rows; "
               "the metadata paths were not updated.")
        return full
    merged = full.copy()
    for col in cleaned_part.columns:
        new = cleaned_part[col]
        if col in part.columns and new.reset_index(drop=True).equals(
                part[col].reset_index(drop=True)):
            continue
        if col not in merged.columns:
            merged[col] = pd.Series(pd.NA, index=merged.index, dtype="object")
        elif merged[col].dtype != new.dtype:
            merged[col] = merged[col].astype("object")
        merged.loc[rows, col] = new.to_numpy()
    return merged


class PixelClassifierWidget(QWidget):
    def __init__(self, viewer, metadata_loader, log_callback=None,
                 tab_progress_row=None):
        super().__init__()
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self.log = log_callback if log_callback else print
        # Background-execution infrastructure (shared progress row sits
        # on the parent SegmentationTab).
        self.tab_progress_row = tab_progress_row
        self._bg = BackgroundOperation(self)
        self._detect_cell_types()
        self._init_ui()
        self.all_images = None
        self.all_features = None
        self.is_session_active = False

    def _detect_cell_types(self):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
            is_combined_multicolor_celltype,
        )
        metadata = self.metadata_loader.metadata
        
        if metadata is None:
            self.organoid_types = []
            self.immune_types = []
            self.other_types = []
            self.has_death = False
            self.all_cell_types = []
            return

        self.organoid_types = [ct for ct in detect_organoid_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.immune_types = [ct for ct in detect_immune_cell_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.other_types = [ct for ct in detect_other_cell_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.has_death = has_dead_channel(metadata)
        self.all_cell_types = self.organoid_types + self.immune_types + self.other_types

    def _init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content_layout = QVBoxLayout()
        content_layout.setContentsMargins(4, 4, 4, 4)
        content_layout.setSpacing(4)
        content.setLayout(content_layout)
        scroll.setWidget(content)
        content.setStyleSheet(_NARROW_SETTINGS_QSS)  # narrower spin boxes: fits the dock
        layout.addWidget(scroll)

        # Read saved config values
        pc = _cfg_get(self.metadata_loader.behav3d_parameters, "pixel_classifier", {})

        # Training Configuration
        train_group = QGroupBox("1. Labeling && Training")  # "&&": a lone "&" is a shortcut marker
        train_form = QFormLayout()
        train_form.setContentsMargins(6, 6, 6, 6)
        train_form.setSpacing(4)
        train_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        
        self.spin_examples = QSpinBox()
        self.spin_examples.setValue(int(pc.get("examples_per_sample", 3)))
        self.spin_examples.setRange(1, 10)
        self.spin_examples.setMaximumWidth(70)
        train_form.addRow("Examples/sample:", make_help_row(
            self.spin_examples,
            "Examples per Sample",
            "Number of timepoints selected from each dataset for labeling and "
            "training the pixel classifier.\n\n"
            "Timepoints are chosen evenly spaced across the time series "
            "(including the first and last), not at random.\n\n"
            "More examples → better generalization but more labeling work "
            "and slower training."
        ))
        

        
        self.btn_load_training = QPushButton("Generate Training Data")
        self.btn_load_training.setToolTip("Clears viewer and loads selected timepoints for labeling")
        self.btn_load_training.setStyleSheet("background-color: #007bff; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_load_training.clicked.connect(lambda _: self._on_load_training_clicked(interactive=True))
        
        self.btn_save_labels = QPushButton("Save Labels")
        self.btn_save_labels.setToolTip("Save all user-provided label layers to disk")
        self.btn_save_labels.setStyleSheet("background-color: #fd7e14; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_save_labels.clicked.connect(self._save_user_labels)
        
        self.btn_clear_layer = QPushButton("Clear Layer")
        self.btn_clear_layer.setToolTip("Erase painted labels in the currently selected user label layer")
        self.btn_clear_layer.setStyleSheet("background-color: #dc3545; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_clear_layer.clicked.connect(self._clear_selected_user_labels)
        
        self.btn_clear_all = QPushButton("Clear All")
        self.btn_clear_all.setToolTip("Erase painted labels from ALL user label layers")
        self.btn_clear_all.setStyleSheet("background-color: #dc3545; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_clear_all.clicked.connect(self._clear_all_user_labels)
        
        self.btn_train_update = QPushButton("Train Classifier")
        self.btn_train_update.setStyleSheet("background-color: #28a745; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_train_update.clicked.connect(self._on_train_clicked)

        # +🛒 button for Train
        self.btn_queue_train = QPushButton("+🛒")
        self.btn_queue_train.setFixedSize(34, 28)
        self.btn_queue_train.setToolTip("Add Train Classifier to Processing Queue")
        self.btn_queue_train.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )
        self.btn_queue_train.setVisible(False)

        train_layout = QVBoxLayout()
        train_layout.addLayout(train_form)
        train_layout.addWidget(self.btn_load_training)

        # Instructional label for labeling
        self.instruction_label = QLabel("Select a 'User Provided Labels ...' layer and annotate your ground truth data in the left panel")
        self.instruction_label.setWordWrap(True)
        self.instruction_label.setStyleSheet("color: white; font-style: italic; margin-top: 4px;")
        self.instruction_label.setVisible(False)
        train_layout.addWidget(self.instruction_label)

        # (The Save / Clear / Train buttons sit in the pinned "Training" panel.)

        # Placeholder for dynamic legend
        self.legend_container = QWidget()
        # A wide legend clips itself instead of widening (and clipping) the whole page.
        self.legend_container.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.legend_container.setLayout(QVBoxLayout())
        self.legend_container.layout().setContentsMargins(0, 0, 0, 0)
        self.legend_container.setVisible(False)
        train_layout.addWidget(self.legend_container)

        # Hide action buttons until training data is loaded
        self.btn_save_labels.setVisible(False)
        self.btn_clear_layer.setVisible(False)
        self.btn_clear_all.setVisible(False)
        self.btn_train_update.setVisible(False)
        self.instruction_label.setVisible(False)
        
        train_group.setLayout(train_layout)
        
        content_layout.addWidget(train_group)

        # Segmentation Parameters (Dynamic)
        self.param_group = QGroupBox("2. Fine-tune Parameters (Optional)")  # short: fits a narrow dock
        self.param_layout = QVBoxLayout()
        self.param_group.setLayout(self.param_layout)

        # Workers spinner (applies to batch segmentation)
        pc = _cfg_get(self.metadata_loader.behav3d_parameters, "pixel_classifier", {})
        n_cores = os.cpu_count() or 4
        max_allowed = max(1, n_cores - 1)
        self.spin_workers = QSpinBox()
        default_workers = min(int(pc.get("workers", n_cores)), max_allowed)
        self.spin_workers.setValue(default_workers)
        self.spin_workers.setRange(1, max_allowed)
        self.spin_workers.valueChanged.connect(self._on_workers_changed)
        # (Workers sits in the "Apply" panel, next to "All timepoints".)
        workers_tip = (
            f"Number of parallel CPU threads for the batch segmentation.\n"
            f"Your machine has {n_cores} cores; use at most {max_allowed} "
            f"to keep the system responsive."
        )

        self.btn_resegment = QPushButton("Test Segmentation Parameters")
        self.btn_resegment.setToolTip("Re-segments the whole 3D volume of the currently displayed timepoint (all cell types) with the current parameters, without retraining.")
        self.btn_resegment.setStyleSheet("background-color: #17a2b8; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_resegment.clicked.connect(self._on_resegment_clicked)
        
        self.param_widgets = {} # {cell_type: {param_name: widget}}
        self._refresh_params_ui() # Populate initially
        
        content_layout.addWidget(self.param_group)
        content_layout.addStretch()
        # Settings keep their natural height and scroll instead of being squashed.
        content_layout.setSizeConstraint(QLayout.SetMinimumSize)

        # ── Pinned "Training" panel: labels, training and the timepoint preview;
        # shown while training data is loaded (the preview needs its layers).
        # Folded, it shows only Save / Clear and "Train Classifier". ──
        self.training_panel = _ActionPanel("Training", "pixel_classifier_training")
        self.training_panel.add_row(self.btn_save_labels, self.btn_clear_layer, self.btn_clear_all, main=True)
        self.training_panel.add_row(self.btn_train_update, self.btn_queue_train, main=True)
        self.training_panel.add_row(self.btn_resegment)
        self.training_panel.setVisible(False)

        # ── Pinned "Apply" panel: batch segmentation. Folded, it shows only
        # "Run Batch Segmentation"; its header lists the timepoints and workers. ──
        self.apply_panel = _ActionPanel("Apply", "pixel_classifier_apply", default_open=False)

        self.check_process_all = QCheckBox("Process ALL timepoints")
        self.check_process_all.setChecked(bool(pc.get("use_all_timepoints", True)))
        self.check_process_all.toggled.connect(self._on_process_all_toggled)
        self.apply_panel.add_row(
            _timepoints_workers_row(self.check_process_all, self.spin_workers, workers_tip)
        )
        
        use_all = bool(pc.get("use_all_timepoints", True))
        self.spin_t_start = QSpinBox()
        self.spin_t_start.setRange(0, 9999)
        self.spin_t_start.setValue(int(pc.get("tp_start", 0)))
        self.spin_t_end = QSpinBox()
        self.spin_t_end.setRange(0, 9999)
        self.spin_t_end.setValue(int(pc.get("tp_end", 0)))
        
        self.tp_widget = _timepoint_range_row(self.spin_t_start, self.spin_t_end)
        self.tp_widget.setVisible(not use_all)
        self.apply_panel.add_row(self.tp_widget)
        
        self.btn_run_segmentation = QPushButton("Run Batch Segmentation")
        self.btn_run_segmentation.setStyleSheet("background-color: #28a745; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")

        # +🛒 button for Batch Segmentation
        self.btn_queue_segment = QPushButton("+🛒")
        self.btn_queue_segment.setFixedSize(34, 28)
        self.btn_queue_segment.setToolTip("Add Batch Segmentation to Processing Queue")
        self.btn_queue_segment.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )
        self.btn_queue_segment.setVisible(False)

        # "Show live preview" under the timepoint rows; "Follow latest" under Run.
        rc = _make_run_controls(self, "pixel_classifier", self.btn_run_segmentation)
        # Connected after the run controls: Qt calls slots in connection order, so
        # during a run RunControls handles the click (Stop) and the slot ignores it.
        self.btn_run_segmentation.clicked.connect(self._on_run_segmentation_clicked)
        self.apply_panel.add_row(rc.live_preview_box)
        self.apply_panel.add_row(self.btn_run_segmentation, self.btn_queue_segment, main=True)
        _add_follow_row(self.apply_panel, rc)
        _bind_apply_summary(self.apply_panel, self.check_process_all,
                            self.spin_t_start, self.spin_t_end, self.spin_workers,
                            live_preview_box=rc.live_preview_box)

        _pin_panels(layout, scroll, self.training_panel, self.apply_panel)

    def get_queue_params(self) -> dict:
        """What a queued Pixel Classifier step takes from this page besides its run params."""
        return {"live_preview": self.run_controls.live_preview_enabled()}

    def _on_metadata_updated(self):
        self.log("Metadata updated, refreshing Segmentation Tab...")
        self._detect_cell_types()
        self._refresh_params_ui()
        # Show segmentation queue button once metadata is loaded
        self.btn_queue_segment.setVisible(True)

    def _refresh_params_ui(self):
        # Collect all items first, then process
        items = []
        while self.param_layout.count():
            items.append(self.param_layout.takeAt(0))
        
        # Delete the dynamic items
        for item in items:
            widget = item.widget()
            layout = item.layout()
            if widget:
                widget.deleteLater()
            elif layout:
                while layout.count():
                    child = layout.takeAt(0)
                    if child.widget():
                        child.widget().deleteLater()
        
        self.param_widgets = {}

        if not self.all_cell_types:
            self.param_layout.addWidget(QLabel("No cell types detected or no metadata loaded."))
            return

        # Read saved per-cell-type parameters from config
        pc = _cfg_get(self.metadata_loader.behav3d_parameters, "pixel_classifier", {})

        for cell_type in self.all_cell_types:
            ct_group = QGroupBox(f"{cell_type.capitalize()}")
            ct_form = QFormLayout()
            ct_form.setRowWrapPolicy(QFormLayout.WrapLongRows)  # field under its label when narrow
            ct_form.setContentsMargins(6, 4, 6, 4)
            ct_form.setSpacing(3)
            ct_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

            # Per-group physical(µm)/pixel unit toggle. EDT & min-size are
            # entered in the chosen unit and converted to native px/voxels
            # before running/persisting; opening stays fixed in pixels.
            unit_mgr = UnitGroupManager(self.metadata_loader.metadata, default_physical=True)
            ct_form.addRow("Units:", unit_mgr.header_row(label=""))

            # Determine defaults based on category
            if cell_type in self.organoid_types:
                def_edt, def_size, def_open, def_fill = 12.0, 1000, 3, True
            elif cell_type in self.immune_types:
                def_edt, def_size, def_open, def_fill = 2.5, 10, 0, True
            else:
                def_edt, def_size, def_open, def_fill = 1.0, 10, 0, True
            
            # Override defaults with saved config values if present
            saved_edt = pc.get(f"{cell_type}_edt_threshold", def_edt)
            saved_size = pc.get(f"{cell_type}_segment_size_min", def_size)
            saved_open = pc.get(f"{cell_type}_opening_nr_pixels", def_open)
            saved_fill = pc.get(f"{cell_type}_fill_holes", def_fill)

            w_edt = QDoubleSpinBox()
            # Range widened so physical-unit display never clamps.
            w_edt.setRange(0.0, 1000.0)
            w_edt.setSingleStep(0.5)
            w_edt.setValue(float(saved_edt))
            w_edt.setMaximumWidth(90)
            ct_form.addRow("EDT:", make_help_row(
                w_edt,
                "EDT (Distance Transform Threshold)",
                "Controls sensitivity for separating touching objects.\n\n"
                "Seeds are the parts of the mask at least this far (in-plane "
                "distance, per Z slice) from the background; an object with two "
                "or more seeds is split between them.\n\n"
                "Higher values → seeds shrink to each object's core, so touching "
                "objects are split more.\n"
                "Lower values → less splitting, objects stay merged. Values up to "
                "1 px split nothing; very high values merge again once fewer than "
                "two seeds survive.\n\n"
                "Shown in the unit selected above (µm by default; converted "
                "using the image's pixel size). Typical values in pixels:\n"
                "  • Organoids: 8–15 px\n"
                "  • Immune cells: 1.5–4.0 px\n"
                "  • No splitting: 1.0 or less (not recommended, leads to under-segmentation)"
            ))

            w_size = QSpinBox()
            w_size.setRange(1, 1000000000)
            w_size.setValue(int(saved_size))
            w_size.setMaximumWidth(90)
            ct_form.addRow("Min size:", make_help_row(
                w_size,
                "Minimum Object Size",
                "Minimum volume for a segmented object to be kept.\n\n"
                "Objects smaller than this are removed as noise.\n\n"
                "Shown in the unit selected above (µm³ by default; converted "
                "using the image's pixel size). Typical values in voxels:\n"
                "  • Organoids: 500–2000 voxels\n"
                "  • Immune cells: 5–50 voxels"
            ))

            w_open = QSpinBox()
            w_open.setRange(0, 10)
            w_open.setValue(int(saved_open))
            w_open.setMaximumWidth(60)
            ct_form.addRow("Opening:", make_help_row(
                w_open,
                "Morphological Opening (pixels)",
                "Radius (pixels) of the morphological opening applied to the "
                "mask in each Z slice, and to your painted foreground before "
                "training.\n\n"
                "Smooths edges and removes protrusions/noise narrower than about "
                "twice the radius.\n"
                "0 = no opening applied.\n\n"
                "Increase for smoother boundaries; keep low for small objects."
            ))

            w_fill = QCheckBox("Fill holes")
            w_fill.setChecked(bool(saved_fill))
            fill_row = QHBoxLayout()
            fill_row.addWidget(w_fill)
            fill_row.addWidget(HelpButton(
                "Fill Holes",
                "When checked, gaps fully enclosed by an object in each Z "
                "slice are filled (in the predicted mask and in your painted "
                "foreground).\n\n"
                "Recommended ON for most use cases."
            ))
            fill_row.addStretch()
            ct_form.addRow("", fill_row)

            # Register distance/volume spinboxes with the unit toggle so they
            # display in the chosen unit; opening/fill-holes stay native.
            unit_mgr.register(w_edt, "distance", float(saved_edt))
            unit_mgr.register(w_size, "volume", int(saved_size))

            ct_group.setLayout(ct_form)
            self.param_layout.addWidget(ct_group)

            self.param_widgets[cell_type] = {
                'edt': w_edt,
                'min_size': w_size,
                'opening': w_open,
                'fill_holes': w_fill,
                'unit_mgr': unit_mgr,
            }

        # ("Test Segmentation Parameters" sits in the pinned "Training" panel.)

    def _persist_params(self):
        """Save all segmentation widget values to behav3d_parameters.yml."""
        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        pc["examples_per_sample"] = int(self.spin_examples.value())

        pc["workers"] = int(self.spin_workers.value())
        pc["use_all_timepoints"] = bool(self.check_process_all.isChecked())
        pc["tp_start"] = int(self.spin_t_start.value())
        pc["tp_end"] = int(self.spin_t_end.value())

        # Save per-cell-type parameters
        for cell_type in self.all_cell_types:
            if cell_type in self.param_widgets:
                w = self.param_widgets[cell_type]
                mgr = w.get('unit_mgr')
                if mgr is not None:
                    # Persist canonical native (pixel/voxel) values regardless
                    # of the current display unit.
                    edt_native = mgr.get_native(w['edt'])
                    size_native = mgr.get_native(w['min_size'])
                else:
                    edt_native = float(w['edt'].value())
                    size_native = int(w['min_size'].value())
                pc[f"{cell_type}_edt_threshold"] = float(edt_native)
                pc[f"{cell_type}_segment_size_min"] = int(round(size_native))
                pc[f"{cell_type}_opening_nr_pixels"] = int(w['opening'].value())
                pc[f"{cell_type}_fill_holes"] = bool(w['fill_holes'].isChecked())

        # Write to YAML file
        out_dir = self.metadata_loader.output_dir
        if out_dir:
            params_path = Path(out_dir) / "behav3d_parameters.yml"
            try:
                with open(params_path, "w") as f:
                    yaml.safe_dump(self.metadata_loader.behav3d_parameters, f, sort_keys=False)
            except Exception as e:
                self.log(f"Warning: Could not save parameters: {e}")

    def _snapshot_user_labels(self):
        """GUI thread: copy every user-label layer into a write snapshot (see
        :func:`behav3d.napari._training_data.write_label_snapshot`)."""
        from behav3d.napari._training_data import label_item

        pixel_class_outdir = Path(self.metadata_loader.output_dir) / "images" / "PixelClassification"
        pixel_class_outdir.mkdir(parents=True, exist_ok=True)

        items = []
        if self.has_death:
            layer_name = 'User Provided Labels (Dead)'
            if layer_name in self.viewer.layers:
                items.append(label_item(
                    "Dead labels",
                    pixel_class_outdir / 'PixelClassifier_UserDeadLabels.zarr',
                    self.viewer.layers[layer_name].data,
                ))
        for cell_type in self.all_cell_types:
            layer_name = f'User Provided Labels ({cell_type.capitalize()})'
            if layer_name in self.viewer.layers:
                items.append(label_item(
                    f"{cell_type} labels",
                    pixel_class_outdir / f'PixelClassifier_User{cell_type.capitalize()}Labels.zarr',
                    self.viewer.layers[layer_name].data,
                ))
        return items

    def _save_user_labels(self, *_clicked_args, on_done=None, allow_sync_fallback=False):
        """Save all user-provided label layers to zarr, in the background.

        The layers are copied here (GUI thread) and written by a worker, so the
        viewer stays responsive. ``allow_sync_fallback`` makes the write
        synchronous if no background job can start -- used when the layers are
        about to be removed (tab exit), where skipping would lose the labels.
        Returns ``True`` if the labels were saved or a background save started.
        """
        from behav3d.napari._training_data import start_label_save, write_label_snapshot

        if not self.metadata_loader.output_dir:
            self.log("Cannot save labels: no output directory set.")
            return False

        items = self._snapshot_user_labels()
        if not items:
            self.log("No user label layers found in viewer to save.")
            return False

        if start_label_save(
            self._bg, items, self.log, progress_row=self.tab_progress_row,
            buttons=[self.btn_save_labels], viewer=self.viewer, on_done=on_done,
        ):
            return True
        if allow_sync_fallback:
            write_label_snapshot(items, self.log)
            if on_done is not None:
                on_done()
            return True
        return False

    def reset_ui(self):
        """Hide action buttons and clear session data."""
        self.btn_save_labels.setVisible(False)
        self.btn_clear_layer.setVisible(False)
        self.btn_clear_all.setVisible(False)
        self.btn_train_update.setVisible(False)
        # Delete elements inside legend_container
        while self.legend_container.layout().count():
            child = self.legend_container.layout().takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.legend_container.setVisible(False)
        self.instruction_label.setVisible(False)
        self.btn_queue_train.setVisible(False)
        self.training_panel.setVisible(False)

        self.all_images = None
        self.all_features = None
        self.is_session_active = False

        n_removed = _remove_segmentation_layers(self.viewer)
        self.log(f"Segmentation session reset ({n_removed} layers removed).")

    def _configure_user_label_layer(self, layer):
        """Configure a user label layer for simplified pixel classifier usage.
        
        - Additive blending
        - Labels restricted to 0 (Eraser), 1 (Background), 2 (Foreground)
        - Default selected label = 1 (Background)
        - Custom colors: 1=blue (background), 2=red (foreground)
        """
        import numpy as np

        # Additive blending
        layer.blending = "additive"

        # Custom color map: 0=transparent, 1=red (bg), 2=cyan (fg)
        layer.color = {
            0: (0, 0, 0, 0),       # Eraser / transparent
            1: (1.0, 0.2, 0.2, 1), # Background – red
            2: (0.0, 1.0, 1.0, 1), # Foreground – cyan
        }

        # Default selected label
        layer.selected_label = 1

        # Clamp selected_label to 0–2 whenever user changes it
        def _clamp_label(event):
            if layer.selected_label > 2:
                layer.selected_label = 2
        layer.events.selected_label.connect(_clamp_label)

    def _clear_selected_user_labels(self):
        """Zero out the currently selected user label layer."""
        import numpy as np
        import napari

        active = self.viewer.layers.selection.active
        if active is None or not isinstance(active, napari.layers.Labels):
            self.log("Please select a User Provided Labels layer first.")
            return
        if not active.name.startswith("User Provided Labels"):
            self.log(f"'{active.name}' is not a user label layer — select a 'User Provided Labels' layer.")
            return

        active.data = np.zeros_like(active.data)
        active.refresh()
        self.log(f"Cleared labels in '{active.name}'.")

    def _clear_all_user_labels(self):
        """Zero out every 'User Provided Labels' layer (keeps layers alive)."""
        import numpy as np
        from qtpy.QtWidgets import QMessageBox

        reply = QMessageBox.question(
            self, "Clear All Labels",
            "This will erase ALL painted labels in every user label layer.\n\nContinue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        cleared = 0
        for layer in self.viewer.layers:
            if layer.name.startswith("User Provided Labels"):
                layer.data = np.zeros_like(layer.data)
                layer.refresh()
                cleared += 1
        self.log(f"Cleared labels in {cleared} layer(s).")

    def _on_process_all_toggled(self, checked):
        self.tp_widget.setVisible(not checked)

    def _on_workers_changed(self, value):
        import os
        n_cores = os.cpu_count() or 4
        max_allowed = max(1, n_cores - 1)
        if value > max_allowed:
            self.spin_workers.setValue(max_allowed)
            self.log(
                f"⚠️ Workers capped to {max_allowed} (system has {n_cores} cores). "
                f"Using all cores can freeze the system."
            )

    def _on_run_segmentation_clicked(self, *_):
        """User-triggered batch — runs asynchronously. During a run the button
        reads Stop: ``run_controls`` (connected first) handles that click."""
        if self.run_controls.is_busy():
            return
        self.run_batch_segmentation(interactive=True, block=False)

    def collect_run_params(self):
        """Save and snapshot the run settings (GUI thread only).

        Returns ``None`` when the timepoint range is invalid.
        """
        self._persist_params()
        if self.check_process_all.isChecked():
            timepoint_range = None
        else:
            t_start = self.spin_t_start.value()
            t_end = self.spin_t_end.value()
            if t_start > t_end:
                self.log("Error: Start timepoint must be <= End timepoint.")
                return None
            timepoint_range = (t_start, t_end)

        per_cell_type = {}
        for cell_type in self.all_cell_types:
            ct_key = cell_type.lower()
            if ct_key in self.param_widgets:
                w = self.param_widgets[ct_key]
                mgr = w.get('unit_mgr')
                edt = float(mgr.get_native(w['edt'])) if mgr is not None else float(w['edt'].value())
                sz  = int(round(mgr.get_native(w['min_size']))) if mgr is not None else int(w['min_size'].value())
                opn = int(w['opening'].value())
                fh  = bool(w['fill_holes'].isChecked())
            else:
                if cell_type in self.organoid_types:
                    edt, sz, opn, fh = 12.0, 1000, 3, True
                elif cell_type in self.immune_types:
                    edt, sz, opn, fh = 2.5, 10, 0, True
                else:
                    edt, sz, opn, fh = 1.0, 10, 0, True
            per_cell_type[cell_type] = (edt, sz, opn, fh)

        return {
            "timepoint_range": timepoint_range,
            "per_cell_type": per_cell_type,
            "n_workers": int(self.spin_workers.value()),
        }

    def run_batch_segmentation(self, interactive=True, skip_existing=False,
                               block=True, extra_callbacks=None, plan=None,
                               run_params=None, live_preview=None):
        """Run batch segmentation.

        ``block=True`` (default, queue path) runs synchronously (no live
        preview, no Stop). ``block=False`` (GUI button, queue) executes the
        backend in a background worker with a
        :class:`~behav3d.napari._seg_live_run.LiveRunSession`: manual-edit
        warning, unsaved-work question, Run -> Stop, live preview when
        ``live_preview`` is true (``None``: the "Show live preview" box).

        When ``interactive=False``, skips overwrite + completion dialogs.

        ``extra_callbacks`` is an optional dict accepted by every public
        batch method so the processing queue can chain
        ``{"on_done": cb, "on_failed": cb, "on_stopped": cb, "on_message": cb}``
        without owning the underlying :class:`BackgroundOperation`. A stopped
        run fires only ``on_stopped`` (from the session), never ``on_done``.
        """
        if self.metadata_loader.metadata is None:
            self.log("⚠️ Cannot run segmentation: No metadata loaded.")
            fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
            return

        rc = getattr(self, "run_controls", None)
        if not block and (self._bg.is_running() or (rc is not None and rc.is_busy())):
            self.log("⚠️ A pixel-classifier segmentation run is already in progress.")
            fire_extra_callback(extra_callbacks, "on_failed", "already running")
            return

        if interactive and refuse_if_busy(
            self, "starting segmentation", bg=self._bg,
            extra_callbacks=extra_callbacks,
        ):
            return

        self.log("Starting batch segmentation...")
        if run_params is None:
            run_params = self.collect_run_params()
            if run_params is None:
                fire_extra_callback(extra_callbacks, "on_failed", "bad timepoint range")
                return
        # This engine segments every cell type of a sample together, so the plan
        # has one item per sample.
        if plan is None:
            items = scan_pixelclassifier_items(
                self.metadata_loader.metadata, Path(self.metadata_loader.output_dir),
                list(self.all_cell_types),
            )
            plan = (
                RunPlan.skip_existing(items) if skip_existing
                else RunPlan.overwrite_all(items)
            )
            if interactive:
                from behav3d.napari._overwrite_prompt import plan_needs_prompt, prompt_run_plan
                if plan_needs_prompt(items):
                    choice, plan = prompt_run_plan(
                        self, "Existing Segmentation Results", items,
                        body_prefix="Segmentation results already exist for:",
                    )
                    if choice == "cancel":
                        self.log("Segmentation cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
            if items and not plan.any_work():
                self.log("Segmentation: everything is already complete — nothing to do.")
                fire_extra_callback(extra_callbacks, "on_done", None)
                return

        timepoint_range = run_params["timepoint_range"]
        if timepoint_range is None:
            self.log("Processing ALL timepoints.")
        else:
            self.log(f"Processing timepoints: {timepoint_range[0]} - {timepoint_range[1]}")

        # Build per-category parameter dicts matching run_pixel_classifier_segmentation signature
        org_edt, org_size, org_open, org_fill = {}, {}, {}, {}
        imm_edt, imm_size, imm_open, imm_fill = {}, {}, {}, {}
        oth_edt, oth_size, oth_open, oth_fill = {}, {}, {}, {}

        for cell_type, (edt, sz, opn, fh) in run_params["per_cell_type"].items():
            if cell_type in self.organoid_types:
                org_edt[cell_type] = edt; org_size[cell_type] = sz
                org_open[cell_type] = opn; org_fill[cell_type] = fh
            elif cell_type in self.immune_types:
                imm_edt[cell_type] = edt; imm_size[cell_type] = sz
                imm_open[cell_type] = opn; imm_fill[cell_type] = fh
            else:
                oth_edt[cell_type] = edt; oth_size[cell_type] = sz
                oth_open[cell_type] = opn; oth_fill[cell_type] = fh

        # Collect classifier paths
        output_dir = Path(self.metadata_loader.output_dir)
        pixel_class_outdir = output_dir / "images" / "PixelClassification"

        clf_organoid_paths = {}
        clf_immune_paths = {}
        clf_other_paths = {}
        clf_death_path = None

        def get_clf_path(target):
             p = pixel_class_outdir / f'PixelClassifier_{target.capitalize()}.joblib'
             return p if p.exists() else None

        for ct in self.organoid_types:
            clf_organoid_paths[ct] = get_clf_path(ct)
        for ct in self.immune_types:
            clf_immune_paths[ct] = get_clf_path(ct)
        for ct in self.other_types:
            clf_other_paths[ct] = get_clf_path(ct)
        if self.has_death:
            clf_death_path = get_clf_path('Death')

        n_workers_val = run_params["n_workers"]
        log_bridge = ThreadSafeLogger(self.log)
        metadata_csv_path = self.metadata_loader.behav3d_parameters.get("paths", {}).get("metadata_csv")

        import threading

        from behav3d.core.live_run import RunLedger, RunOutcome

        # ---- Live run session (asynchronous runs): manual-edit warning (after
        # the outputs prompt), then the unsaved-work question. "Save and run"
        # may end this page's labeling session: the settings are already read.
        session = None
        preview_bytes = 0
        if not block:
            session = _new_live_session(
                self, method="Pixel Classifier", page_key="pixel_classifier",
                interactive=interactive, live_preview=live_preview,
                extra_callbacks=extra_callbacks,
            )
            plan = session.prepare(
                plan, metadata=self.metadata_loader.metadata, out_dir=output_dir,
                cell_types=list(self.all_cell_types),
                run_params={"timepoint_range": timepoint_range, "overwrite": False},
            )
            if plan is None:
                fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                return
            if session.live_preview:
                # The reader's frames are left out of the worker RAM estimate.
                preview_bytes = _preview_cache_bytes(
                    self.metadata_loader.metadata, output_dir,
                    len(self.all_cell_types) + (1 if self.has_death else 0),
                )

        # The run's events go to the session's ledger (a plain one for the
        # synchronous path): it knows which samples finished (B4, R-22).
        ledger = session.events if session is not None else RunLedger()
        stop = session.stop if session is not None else None
        metadata = self.metadata_loader.metadata
        paths_before = _filled_path_columns(metadata)
        entered = threading.Event()
        after_failure = {}

        def _segmented_samples(updated):
            # Samples segmented in this run: finished ones, plus resumed ones the
            # backend completed without a new timepoint (T12 note 4).
            samples = list(ledger.finished_samples(None))
            for s in _samples_with_new_paths(paths_before, updated):
                if s not in samples:
                    samples.append(s)
            return samples

        def _finalize(updated):
            # Multicolor cleanup (only samples segmented in this run, B4) + CSV
            # write do file I/O: keep them on this (worker) thread.
            return _finalize_segmentation_metadata(
                updated, output_dir, metadata_csv_path, self.log,
                skip_unified=False, samples=_segmented_samples(updated),
            )

        def _do_segmentation(progress_cb=None):
            entered.set()
            if session is not None:
                progress_cb = session.wrap_progress(progress_cb)
            try:
                updated_metadata = run_pixel_classifier_segmentation(
                    metadata=metadata,
                    output_dir=self.metadata_loader.output_dir,
                    organoid_edt_thresholds=org_edt or None,
                    immune_edt_thresholds=imm_edt or None,
                    other_edt_thresholds=oth_edt or None,
                    organoid_segment_size_mins=org_size or None,
                    immune_segment_size_mins=imm_size or None,
                    other_segment_size_mins=oth_size or None,
                    organoid_opening_nr_pixels=org_open or None,
                    immune_opening_nr_pixels=imm_open or None,
                    other_opening_nr_pixels=oth_open or None,
                    organoid_fill_holes=org_fill or None,
                    immune_fill_holes=imm_fill or None,
                    other_fill_holes=oth_fill or None,
                    only_segment=False,
                    n_workers=n_workers_val,
                    log_callback=log_bridge,
                    overwrite_existing=False,
                    plan=plan,
                    timepoint_range=timepoint_range,
                    clf_organoid_paths=clf_organoid_paths,
                    clf_immune_paths=clf_immune_paths,
                    clf_other_paths=clf_other_paths,
                    clf_death_path=clf_death_path,
                    progress_cb=progress_cb,
                    events=ledger,
                    stop=stop,
                    preview_cache_bytes=preview_bytes,
                )
            except Exception:
                # The samples finished before the failure keep their results (R-22).
                try:
                    after_failure["metadata"] = _finalize(_with_finished_paths(metadata, ledger))
                except Exception as e:
                    self.log(f"Warning: could not save the finished samples: {e}")
                raise
            return _finalize(updated_metadata)

        def _apply_result(updated_metadata):
            if updated_metadata is not None:
                self.metadata_loader.metadata = updated_metadata
            self.log("Batch segmentation finished successfully!")
            _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")

        def _apply_after_failure():
            if after_failure.get("metadata") is not None:
                self.metadata_loader.metadata = after_failure["metadata"]
                _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")

        if block:
            try:
                updated_metadata = _do_segmentation(progress_cb=None)
                _apply_result(updated_metadata)
                if interactive:
                    self._prompt_switch_to_viz_after_seg()
                fire_extra_callback(extra_callbacks, "on_done", updated_metadata)
            except Exception as e:
                traceback.print_exc()
                self.log(f"Error during batch segmentation: {e}")
                _apply_after_failure()
                fire_extra_callback(extra_callbacks, "on_failed", str(e))
            return

        def _on_done(updated_metadata):
            outcome = _finish_live_session(self, session)
            if outcome is RunOutcome.STOPPED:
                # Finished samples are saved; the session logged the Stop and told
                # the queue (``on_stopped``). No finished dialog (R-15).
                if updated_metadata is not None:
                    self.metadata_loader.metadata = updated_metadata
                _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
                return
            _apply_result(updated_metadata)
            if interactive:
                self._prompt_switch_to_viz_after_seg()
            fire_extra_callback(extra_callbacks, "on_done", updated_metadata)

        def _on_failed(err: str):
            self.log(f"Error during batch segmentation: {err}")
            _finish_live_session(self, session, err or "error")
            _apply_after_failure()
            fire_extra_callback(extra_callbacks, "on_failed", err)

        try:
            session.start(self.btn_run_segmentation)
            self.live_session = session
            self._bg.run(
                fn=_do_segmentation,
                desc="Pixel classifier segmentation\u2026",
                progress_row=self.tab_progress_row,
                buttons=[],  # Run -> Stop is managed by run_controls (D4)
                viewer=self.viewer,
                on_done=_on_done,
                on_failed=_on_failed,
            )
        except Exception as e:
            traceback.print_exc()
            self.log(f"Error during batch segmentation: {e}")
            if self.live_session is session and not self._bg.is_running():
                _finish_live_session(self, session, str(e) or "error")  # Stop -> Run again
            fire_extra_callback(extra_callbacks, "on_failed", str(e))
            return
        if not (self._bg.is_running() or entered.is_set()):
            # BackgroundOperation's own busy guard refused it: nothing runs.
            _finish_live_session(self, session)
            self.log("⚠️ Pixel classifier segmentation did not start: another job is running.")
            fire_extra_callback(extra_callbacks, "on_failed", "busy")

    def _prompt_switch_to_viz_after_seg(self):
        """Post-run dialog: offer to jump to the Visualization tab."""
        from qtpy.QtWidgets import QMessageBox
        res = QMessageBox.question(
            self,
            "Segmentation Finished",
            "Batch segmentation finished successfully! \n\n"
            "Do you want to switch to the Visualization Tab and see the segments?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if res == QMessageBox.Yes:
            parent = self.parent()
            while parent and not hasattr(parent, 'tabs'):
                parent = parent.parent()
            if parent and hasattr(parent, 'tabs'):
                parent.tabs.setCurrentIndex(1)
                if hasattr(parent, 'visualization_tab'):
                    self.log("  Loading first sample in Visualization Tab...")
                    parent.visualization_tab.sample_combo.setCurrentIndex(0)
                    parent.visualization_tab._on_load_dataset()
                    for layer in self.viewer.layers:
                        if "Segments" in layer.name:
                            layer.visible = True

    def _on_load_training_clicked(self, interactive=True, block=False, extra_callbacks=None):
        """Generate (or load cached) training images + features.

        Prompt and snapshot on the GUI thread; the heavy part (raw-image reads,
        feature extraction, zarr caching, label restore) on a worker
        (:func:`build_rf_training_payload`); viewer updates back on the GUI
        thread (:meth:`_apply_training_payload`). ``block=True`` runs both
        phases inline; ``extra_callbacks`` is the queue / chaining hook.
        """
        if interactive and refuse_if_busy(
            self, "loading training data", bg=getattr(self, "_bg", None),
            extra_callbacks=extra_callbacks,
        ):
            return
        try:
            if self.metadata_loader.metadata is None:
                self.log("⚠️ Cannot generate training data: No metadata loaded.")
                fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
                return

            if not block and self._bg.is_running():
                self.log("⚠️ Training data is already being generated.")
                fire_extra_callback(extra_callbacks, "on_failed", "already running")
                return

            self.log("Loading training data...")
            self._persist_params()

            if not self.metadata_loader.metadata_loaded:
                self.log("Metadata not loaded!")
                fire_extra_callback(extra_callbacks, "on_failed", "metadata not loaded")
                return

            output_dir = Path(self.metadata_loader.output_dir)
            pixel_class_outdir = output_dir / "images" / "PixelClassification"
            pixel_class_outdir.mkdir(parents=True, exist_ok=True)

            features_outpath = pixel_class_outdir / 'PixelClassifier_Features.zarr'
            image_outpath = pixel_class_outdir / 'PixelClassifier_Images.zarr'

            metadata = self.metadata_loader.metadata
            examples_per_sample = self.spin_examples.value()

            # --- CACHING: Check if cached data exists ---
            pc = _cfg_get(self.metadata_loader.behav3d_parameters, "pixel_classifier", {})
            saved_examples = pc.get("examples_per_sample", None)
            exists = features_outpath.exists() and image_outpath.exists()

            # Invalidate cache if it was built with the old multiscale_basic_features
            # extractor (no version marker) so we never load incompatible features.
            FEATURES_VERSION = "make_features_v1"
            if exists and pc.get("features_extractor_version") != FEATURES_VERSION:
                self.log(
                    "⚠️ Cached features were built with an older extractor — "
                    "regenerating to ensure training/inference compatibility."
                )
                exists = False

            load_existing = False
            if exists:
                if interactive:
                    # Read the actual number of stored training images from the zarr header
                    # Pixel Classifier saves as (T, C, Z, Y, X) → shape[0] = image count
                    try:
                        import zarr as _zarr
                        _cached = _zarr.open(str(image_outpath), mode="r")
                        saved_image_count = _cached.shape[0]
                        del _cached
                    except Exception:
                        saved_image_count = None

                    from behav3d.napari._training_data import describe_new_training_images
                    new_images = describe_new_training_images(metadata, examples_per_sample)
                    if saved_image_count is not None:
                        msg = (
                            f"Training data already exists with {saved_image_count} images.\n\n"
                            f"Currently selected: {new_images}.\n\n"
                            f"Overwrite with new training data, or load the existing data?"
                        )
                    else:
                        msg = (
                            f"Training data already exists.\n\n"
                            f"Currently selected: {new_images}.\n\n"
                            f"Overwrite with new training data, or load the existing data?"
                        )

                    from qtpy.QtWidgets import QMessageBox
                    box = QMessageBox(self)
                    box.setWindowTitle("Training Data Detected")
                    box.setText(msg)
                    btn_generate = box.addButton("Generate New", QMessageBox.AcceptRole)
                    btn_load = box.addButton("Load Existing", QMessageBox.YesRole)
                    btn_cancel = box.addButton("Cancel", QMessageBox.RejectRole)
                    box.exec_()

                    if box.clickedButton() == btn_cancel:
                        self.log("Action cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
                    elif box.clickedButton() == btn_load:
                        load_existing = True
                else:
                    # Non-interactive (Queue): default to loading existing data
                    load_existing = True

            from behav3d.napari._training_data import (
                build_rf_training_payload, run_training_data_job, training_data_key,
            )

            snap = {
                "metadata": metadata.copy(),
                "output_dir": output_dir,
                "examples_per_sample": int(examples_per_sample),
                "load_existing": load_existing,
                "exists": exists,
                "saved_examples": saved_examples,
                "all_cell_types": list(self.all_cell_types),
                "has_death": bool(self.has_death),
            }
            key_at_start = training_data_key(self.metadata_loader)

            run_training_data_job(
                self,
                desc="Loading training data…" if load_existing else "Generating training data…",
                builder=build_rf_training_payload,
                snap=snap,
                apply=self._apply_training_payload,
                extra_callbacks=extra_callbacks,
                block=block,
                buttons=[self.btn_load_training],
                stale_check=lambda: training_data_key(self.metadata_loader) != key_at_start,
                failure_prefix="Failed to load training data",
            )

        except Exception as e:
            traceback.print_exc()
            self.log(f"Failed to load training data: {e}")
            fire_extra_callback(extra_callbacks, "on_failed", str(e))

    def _apply_training_payload(self, payload):
        """GUI-thread half of Generate Training Data: viewer layers + session state.

        Returns ``False`` when nothing was applied.
        """
        from behav3d.napari._training_data import add_layer_specs

        if payload.get("empty"):
            self.log(payload["empty"])
            return False

        disconnect_all_preview_dims_listeners(self.viewer)
        clear_viewer_layers(self.viewer)  # Clear only once the new data is ready

        # Parameters learned while generating (extractor version, pixel sizes) so
        # cache invalidation and the pre-flight check work correctly.
        updates = payload.get("param_updates") or {}
        if updates:
            self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {}).update(updates)

        # --- Common path: store in memory and update config ---
        self.all_images = payload["stacked_images"]
        self.all_features = payload["stacked_features"]

        # Save the current examples_per_sample to config so we can detect changes next time
        self._persist_params()

        add_layer_specs(
            self.viewer, payload["layers"],
            configure_user_labels=self._configure_user_label_layer,
            style_dead_pred=_set_dead_mask_layer_color,
        )

        self.log("Training data loaded successfully!")

        # Show action buttons now that data is loaded
        self.btn_save_labels.setVisible(True)
        self.btn_clear_layer.setVisible(True)
        self.btn_clear_all.setVisible(True)
        self.btn_train_update.setVisible(True)

        # Update and show legend
        while self.legend_container.layout().count():
            child = self.legend_container.layout().takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        legend = PerClassLegendWidget(self.viewer, self.all_cell_types, self.has_death)
        self.legend_container.layout().addWidget(legend)
        self.legend_container.setVisible(True)

        self.instruction_label.setVisible(True)
        self.btn_queue_train.setVisible(True)  # Show queue button now that training data is loaded
        self.training_panel.setVisible(True)
        self.is_session_active = True
        return True

    def run_train(self, interactive=True, extra_callbacks=None):
        """Run classifier training. Called by queue (interactive=False) or button (interactive=True).

        Loading the training data (when no session is active yet) and the training
        itself both run on a background thread, one after the other.
        ``extra_callbacks`` is the queue's chaining hook and fires only once
        training has *actually finished* (results applied to the viewer) or
        failed -- not when this method returns, which used to let the queue start
        the segmentation step while the classifier was still being written to disk.
        """
        if self.is_session_active:
            self._start_training_chained(interactive, extra_callbacks)
            return

        self.log("Session not active. Loading training data...")

        def _after_load(_result):
            # Runs on the GUI thread once the load's worker has fully stopped, so
            # ``_bg`` is free again; the queue exempts this start from the busy guard.
            if not self.is_session_active:
                self._train_unavailable(interactive, extra_callbacks)
                return
            self._start_training_chained(interactive, extra_callbacks)

        def _load_failed(err):
            self._train_unavailable(interactive, extra_callbacks, err)

        self._on_load_training_clicked(
            interactive=interactive,
            extra_callbacks={"on_done": _after_load, "on_failed": _load_failed},
        )

    def _train_unavailable(self, interactive, extra_callbacks, reason=None):
        self.log("Error: Failed to load training data for classifier.")
        if not interactive:
            self.log("Training data not loaded. Please load training data manually first.")
        fire_extra_callback(extra_callbacks, "on_failed", reason or "no training data")

    def _start_training_chained(self, interactive, extra_callbacks):
        from contextlib import nullcontext
        from behav3d.napari._background_runner import queue_dispatch

        try:
            with (nullcontext() if interactive else queue_dispatch()):
                self._on_train_clicked(
                    on_done=lambda _r: fire_extra_callback(extra_callbacks, "on_done", None),
                    on_failed=lambda err: fire_extra_callback(extra_callbacks, "on_failed", str(err)),
                )
        except Exception as e:
            fire_extra_callback(extra_callbacks, "on_failed", str(e))
            raise


    def _on_train_clicked(self, *_clicked_args, on_done=None, on_failed=None):
        """Train classifiers, predict pixels, and segment — runs on a background thread.

        ``on_done(results)`` / ``on_failed(message)`` (keyword-only; the button's
        ``clicked(bool)`` argument is swallowed by ``*_clicked_args``) fire when
        the run has really completed or failed -- including the early exits that
        never start a worker -- so a caller such as the Processing Queue can wait
        for it.

        The work is split into three phases:
          1. Qt thread  — read viewer layers & widget values into plain NumPy arrays
                          via :meth:`_gather_train_inputs`.
          2. Worker     — RandomForestClassifier fit, batch predict, instance segment.
          3. Qt thread  — write result arrays back to viewer layers via
                          :meth:`_apply_train_results` (the ``on_done`` callback).

        The in-tab progress bar shows live per-target labels, e.g.
        ``"Training Dead… — 1/3 — ETA 0:22"``.
        """
        if self._bg.is_running():
            self.log("⚠️ Training is already in progress.")
            if on_failed is not None:
                on_failed("Training is already in progress.")
            return

        # ── Phase 1 (Qt thread): gather all data we need ────────────────
        ctx = self._gather_train_inputs()
        if ctx is None:
            # validation failed; error already logged
            if on_failed is not None:
                on_failed("Training inputs could not be prepared (see the log).")
            return

        all_features       = ctx["all_features"]
        targets            = ctx["targets"]
        label_data         = ctx["label_data"]
        label_snapshot     = ctx["label_snapshot"]
        params_by_target   = ctx["params_by_target"]
        seg_params         = ctx["seg_params"]
        all_cell_types     = ctx["all_cell_types"]
        pixel_class_outdir = ctx["pixel_class_outdir"]

        from behav3d.napari._background_runner import ThreadSafeLogger
        safe_log = ThreadSafeLogger(self.log)

        # ── Phase 2 (worker thread) ──────────────────────────────────────
        def _do_train(progress_cb=None):
            from behav3d.napari._training_data import write_label_snapshot

            if label_snapshot:
                if progress_cb:
                    progress_cb(0, 0, "Saving user labels…")
                write_label_snapshot(label_snapshot, safe_log)

            classifiers = {}
            valid_targets = [t for t in targets if t in label_data]
            n_valid = len(valid_targets)

            # 1. Train one RF per target ─────────────────────────────────
            for i, target in enumerate(valid_targets):
                if progress_cb:
                    progress_cb(i, n_valid * 2, f"Training {target}…")
                safe_log(f"  Training {target}…")

                labels  = label_data[target]
                opening = params_by_target[target]["opening"]
                fill    = params_by_target[target]["fill"]

                # Postprocess user labels
                fg_mask = (labels == 2).astype(bool)
                if np.any(fg_mask):
                    processed_fg = postprocess_mask(
                        fg_mask, fill_holes=fill, opening_nr_pixels=opening
                    )
                    labels = np.where(
                        processed_fg, 2, np.where(labels == 1, 1, 0)
                    ).astype(labels.dtype)

                # Save postprocessed labels to zarr
                labels_outpath = (
                    pixel_class_outdir / f"PixelClassifier_User{target}Labels.zarr"
                )
                if labels_outpath.exists():
                    shutil.rmtree(labels_outpath)
                save_as_zarr(labels, labels_outpath)
                safe_log(f"  Saved {target} user labels (postprocessed)")

                flat_labels   = labels.ravel()
                flat_features = all_features.reshape(-1, all_features.shape[-1])
                label_indices = np.flatnonzero(flat_labels > 0)
                if label_indices.size == 0:
                    safe_log(f"  No labeled pixels for {target}. Skipping.")
                    continue
                selected_features = flat_features[label_indices]
                selected_labels   = flat_labels[label_indices]

                nr_bg = int(np.sum(selected_labels == 1))
                nr_fg = int(np.sum(selected_labels == 2))
                total = nr_bg + nr_fg
                safe_log(f"    BG pixels: {nr_bg}, FG pixels: {nr_fg}")
                if total == 0:
                    safe_log(f"  No labeled pixels for {target}. Skipping.")
                    continue

                class_weights = {1: nr_bg / total, 2: nr_fg / total}
                clf = RandomForestClassifier(
                    n_estimators=50, n_jobs=-1, max_depth=20,
                    class_weight=class_weights,
                )
                from skimage import future
                clf = future.fit_segmenter(selected_labels, selected_features, clf)

                clf_path = pixel_class_outdir / f"PixelClassifier_{target}.joblib"
                joblib.dump(clf, clf_path)
                safe_log(f"  Saved classifier: {clf_path.name}")
                classifiers[target] = clf

            # 2. Predict all pixels ──────────────────────────────────────
            pred_masks   = {}
            n_timepoints = all_features.shape[0]

            for j, (target, clf) in enumerate(classifiers.items()):
                if progress_cb:
                    progress_cb(
                        n_valid + j, n_valid * 2,
                        f"Predicting {target} pixels…",
                    )
                safe_log(f"  Predicting {target} pixels…")
                prediction_stack = []
                for t in range(n_timepoints):
                    feat_t        = all_features[t]
                    spatial_shape = feat_t.shape[:-1]
                    X_t           = feat_t.reshape(-1, feat_t.shape[-1])
                    batch_size    = 100_000
                    y_pred_t      = np.zeros(X_t.shape[0], dtype=np.uint8)
                    for start in range(0, X_t.shape[0], batch_size):
                        y_pred_t[start : start + batch_size] = clf.predict(
                            X_t[start : start + batch_size]
                        )
                    prediction_stack.append(y_pred_t.reshape(spatial_shape))
                full_prediction = np.stack(prediction_stack)

                opening = params_by_target.get(target, {}).get("opening", 0)
                fill    = params_by_target.get(target, {}).get("fill", True)
                fg_mask = (full_prediction == 2).astype(bool)
                processed_fg = postprocess_mask(
                    fg_mask, fill_holes=fill, opening_nr_pixels=opening
                )
                full_prediction = np.where(
                    processed_fg, 2, np.where(full_prediction == 1, 1, 0)
                ).astype(np.uint8)
                pred_masks[target] = full_prediction

                pred_outpath = (
                    pixel_class_outdir
                    / f"PixelClassifier_{target}_PredictedLabels.zarr"
                )
                if pred_outpath.exists():
                    shutil.rmtree(pred_outpath)
                save_as_zarr(full_prediction, pred_outpath)

            # 3. Segment instances ───────────────────────────────────────
            seg_results = {}
            safe_log("Segmenting cell instances…")
            for cell_type in all_cell_types:
                target = cell_type.capitalize()
                if target not in pred_masks:
                    continue
                sp               = seg_params.get(cell_type, {})
                edt_threshold    = sp.get("edt_threshold", 1.0)
                segment_size_min = sp.get("segment_size_min", 10)
                safe_log(
                    f"  Segmenting {target} (EDT={edt_threshold}, "
                    f"min_size={segment_size_min})…"
                )
                pred_mask = pred_masks[target]
                segmented_timepoints = []
                for t_idx in range(pred_mask.shape[0]):
                    mask_t = (pred_mask[t_idx] == 2)
                    if int(mask_t.sum()) == 0:
                        segmented_timepoints.append(
                            np.zeros_like(mask_t, dtype=np.uint16)
                        )
                    else:
                        segmented_timepoints.append(
                            segment_mask(
                                mask=mask_t,
                                edt_thr=edt_threshold,
                                edt_thr_refined=None,
                                segment_size_min=segment_size_min,
                                use_dims=2,
                                n_workers=1,
                            ).astype(np.uint16, copy=False)
                        )
                full_seg = np.stack(segmented_timepoints, axis=0)
                safe_log(f"  {target}: max label = {int(full_seg.max())}")
                seg_results[cell_type] = full_seg

            return {"predictions": pred_masks, "segments": seg_results}

        # ── Phase 3 (Qt thread): apply results to viewer ─────────────────
        def _on_done(results):
            try:
                self._apply_train_results(results)
            except Exception as exc:
                traceback.print_exc()
                self.log(f"❌ Error applying training results: {exc}")
                if on_failed is not None:
                    on_failed(str(exc))
                return
            if on_done is not None:
                on_done(results)

        def _on_failed(err):
            self.log(f"❌ Error during training/segmentation: {err}")
            if on_failed is not None:
                on_failed(err)

        self._bg.run(
            fn=_do_train,
            desc="Training pixel classifier…",
            progress_row=self.tab_progress_row,
            buttons=[self.btn_train_update],
            viewer=self.viewer,
            on_done=_on_done,
            on_failed=_on_failed,
            inject_progress=True,
            indeterminate=False,
        )

    # ── Training helpers ─────────────────────────────────────────────────

    def _gather_train_inputs(self):
        """Phase 1 (Qt thread): read viewer layers & widget values.

        Persists params and labels, loads features, reads label layer data
        and all widget values into plain Python/NumPy objects so the worker
        thread never touches Qt widgets or napari layers directly.

        Returns a context dict on success, or ``None`` when validation fails.
        """
        self._persist_params()
        # Copy the label layers now (GUI thread); the worker writes them at the
        # start of training, so the raw labels are on disk before anything else.
        label_snapshot = self._snapshot_user_labels() if self.metadata_loader.output_dir else []

        # Load features
        if self.all_features is None:
            output_dir = Path(self.metadata_loader.output_dir)
            pixel_class_outdir = output_dir / "images" / "PixelClassification"
            features_outpath = pixel_class_outdir / "PixelClassifier_Features.zarr"
            if features_outpath.exists():
                self.log("Loading features from disk…")
                self.all_features = np.asarray(load_zarr(features_outpath))
            else:
                self.log("Error: No features found. Please load training data first.")
                return None

        output_dir = Path(self.metadata_loader.output_dir)
        pixel_class_outdir = output_dir / "images" / "PixelClassification"
        pixel_class_outdir.mkdir(parents=True, exist_ok=True)

        all_features = np.asarray(self.all_features)
        self.log(f"Features shape: {all_features.shape}")

        targets = []
        if self.has_death:
            targets.append("Dead")
        targets.extend([t.capitalize() for t in self.all_cell_types])

        # Read label layers — must be on the Qt thread
        label_data = {}
        for target in targets:
            layer_name = f"User Provided Labels ({target})"
            if layer_name not in self.viewer.layers:
                self.log(f"  Layer {layer_name} not found. Skipping.")
                continue
            labels = self.viewer.layers[layer_name].data.copy()
            if labels.max() == 0:
                self.log(f"  No labels for {target}. Skipping.")
                continue
            label_data[target] = labels

        # Read postprocessing params from widgets — must be on the Qt thread
        params_by_target = {}
        for target in targets:
            cell_type_key = target.lower()
            if cell_type_key in self.param_widgets:
                w       = self.param_widgets[cell_type_key]
                opening = int(w["opening"].value())
                fill    = bool(w["fill_holes"].isChecked())
            elif cell_type_key == "dead":
                opening, fill = 0, True
            else:
                opening, fill = 0, True
            params_by_target[target] = {"opening": opening, "fill": fill}

        # Read segmentation params from widgets — must be on the Qt thread
        seg_params = {}
        for cell_type in self.all_cell_types:
            cell_type_key = cell_type.lower()
            if cell_type_key in self.param_widgets:
                w                = self.param_widgets[cell_type_key]
                mgr              = w.get('unit_mgr')
                edt_threshold    = float(mgr.get_native(w["edt"])) if mgr is not None else float(w["edt"].value())
                segment_size_min = int(round(mgr.get_native(w["min_size"]))) if mgr is not None else int(w["min_size"].value())
            else:
                if cell_type in self.organoid_types:
                    edt_threshold, segment_size_min = 12.0, 1000
                elif cell_type in self.immune_types:
                    edt_threshold, segment_size_min = 2.5, 10
                else:
                    edt_threshold, segment_size_min = 1.0, 10
            seg_params[cell_type] = {
                "edt_threshold": edt_threshold,
                "segment_size_min": segment_size_min,
            }

        return {
            "all_features": all_features,
            "targets": targets,
            "label_data": label_data,
            "label_snapshot": label_snapshot,
            "params_by_target": params_by_target,
            "seg_params": seg_params,
            "all_cell_types": list(self.all_cell_types),
            "pixel_class_outdir": pixel_class_outdir,
        }

    def _apply_train_results(self, results):
        """Phase 3 (Qt thread): write training results back to viewer layers."""
        if results is None:
            return
        pred_masks  = results.get("predictions", {})
        seg_results = results.get("segments", {})

        for target, full_prediction in pred_masks.items():
            pred_layer_name = f"Pixel Classification ({target})"
            if pred_layer_name in self.viewer.layers:
                pred_layer = self.viewer.layers[pred_layer_name]
                pred_layer.data = full_prediction
                pred_layer.refresh()
            else:
                pred_layer = self.viewer.add_labels(
                    full_prediction, name=pred_layer_name, opacity=0.3
                )
            if target == "Dead":
                _set_dead_mask_layer_color(pred_layer)
            self.log(f"  {target} prediction updated.")

        for cell_type, full_seg in seg_results.items():
            target         = cell_type.capitalize()
            seg_layer_name = f"{target} Segments"
            if seg_layer_name in self.viewer.layers:
                self.viewer.layers[seg_layer_name].data    = full_seg
                self.viewer.layers[seg_layer_name].visible = True
                self.viewer.layers[seg_layer_name].refresh()
            else:
                self.viewer.add_labels(full_seg, name=seg_layer_name, opacity=0.7)

        self.log("Training, prediction, and segmentation complete!")


    def _on_resegment_clicked(self):
        self.log("Testing segmentation parameters on current view...")
        try:
            # 1. Identify active timepoint
            current_step = self.viewer.dims.current_step
            # Assuming (T, Z, Y, X) or (T, C, Z, Y, X)
            # We need to find T index. 
            # If dims order is standard BEHAV3D: T is 0
            t_idx = current_step[0]
            self.log(f"Current timepoint index: {t_idx}")

            # 2. Iterate over cell types
            targets = []
            if self.has_death:
                targets.append('Dead')
            targets.extend([t.capitalize() for t in self.all_cell_types])

            for target in targets:
                # Get Pixel Classification layer (Prediction)
                pred_layer_name = f'Pixel Classification ({target})'
                if pred_layer_name not in self.viewer.layers:
                    self.log(f"  Warning: Layer '{pred_layer_name}' not found. skipping {target}.")
                    continue
                
                pred_layer = self.viewer.layers[pred_layer_name]
                pred_data = pred_layer.data # (T, Z, Y, X)
                
                if t_idx >= pred_data.shape[0]:
                    self.log(f"  Error: Current timepoint {t_idx} out of range for {target}.")
                    continue

                # Get prediction for current timepoint
                # Expected shape (Z, Y, X)
                mask_t = pred_data[t_idx]

                cell_type_key = target.lower()
                if cell_type_key == 'dead':
                     # Use defaults for dead
                     edt, size, opening, fill = 2.5, 10, 0, True
                else:
                    if cell_type_key in self.param_widgets:
                        widgets = self.param_widgets[cell_type_key]
                        mgr = widgets.get('unit_mgr')
                        edt = float(mgr.get_native(widgets['edt'])) if mgr is not None else widgets['edt'].value()
                        size = int(round(mgr.get_native(widgets['min_size']))) if mgr is not None else widgets['min_size'].value()
                        opening = widgets['opening'].value()
                        fill = widgets['fill_holes'].isChecked()
                    else:
                        self.log(f"  Warning: No parameters found for {target}. Using defaults.")
                        edt, size, opening, fill = 2.5, 10, 0, True

                self.log(f"  Segmenting {target} (EDT={edt}, Size={size}, Open={opening})...")
                
                # Prediction labels: 0=background, 1=background label, 2=foreground
                fg_mask = (mask_t == 2).astype(bool)
                
                if np.any(fg_mask):
                    fg_mask = postprocess_mask(fg_mask, fill_holes=fill, opening_nr_pixels=opening)
                    
                # Now Segment
                if np.sum(fg_mask) == 0:
                    segmented = np.zeros_like(fg_mask, dtype=np.uint16)
                    self.log(f"  {target}: Empty mask.")
                else:
                    segmented = segment_mask(
                        fg_mask, 
                        edt_thr=edt, 
                        segment_size_min=size
                    )
                    self.log(f"  {target}: {segmented.max()} objects found.")

                # Update 'Segments' layer
                seg_layer_name = f'{target} Segments' # e.g. "Organoid1 Segments"

                # Dead has no Segments layer (only User Provided / Pixel Classification).
                if target == 'Dead':
                     continue 
                
                if seg_layer_name in self.viewer.layers:
                    layer = self.viewer.layers[seg_layer_name]
                    self.viewer.layers[seg_layer_name].visible = True

                    # Check shape
                    if layer.data.shape != pred_data.shape:
                        self.log(f"  Warning: Shape mismatch for {seg_layer_name}. Re-initializing layer data.")
                        layer.data = np.zeros_like(pred_data, dtype=np.uint16)
                    
                    # Update only current timepoint
                    # We need to write to the layer.data
                    # Accessing layer.data returns numpy-like (or tensorstore/dask)
                    # If it's in-memory numpy:
                    try:
                        layer.data[t_idx] = segmented
                        layer.refresh()
                    except Exception as e:
                         self.log(f"  Error updating layer {seg_layer_name}: {e}")
                else:
                    self.log(f"  Layer {seg_layer_name} not found. Creating...")
                    # Create full empty array
                    new_data = np.zeros_like(pred_data, dtype=np.uint16)
                    new_data[t_idx] = segmented
                    self.viewer.add_labels(new_data, name=seg_layer_name, opacity=0.7)

            self.log("Segmentation preview updated.")

        except Exception as e:
            traceback.print_exc()
            self.log(f"Error resegmenting: {e}")




class ChannelConfigPanel(QGroupBox):
    """Reusable 'channel index -> cell-type label' configuration panel.

    Persists to the shared ``cellpose`` config block in
    ``behav3d_parameters.yml``, so an instance embedded on the Cellpose (v3)
    page and one embedded on the Cellpose-SAM page read/write the exact same
    channel assignments -- configure once, either page picks it up. Call
    :meth:`refresh` when the page holding an instance becomes visible again,
    to pick up edits saved from the other page.
    """

    def __init__(self, metadata_loader, log_callback=None, title="Channel Configuration"):
        super().__init__(title)
        self.metadata_loader = metadata_loader
        self.log = log_callback or print
        cellpose_cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose", {}) or {}
        self._manual_n_channels = cellpose_cfg.get("manual_n_channels")
        self._detect_cell_types()
        self._init_ui()

    # ── cell-type detection ─────────────────────────────────────────────
    def _detect_cell_types(self):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
            is_combined_multicolor_celltype,
        )
        metadata = self.metadata_loader.metadata
        if metadata is None:
            self.organoid_types = []
            self.immune_types = []
            self.other_types = []
            self.has_death = False
            return
        self.organoid_types = [ct for ct in detect_organoid_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.immune_types = [ct for ct in detect_immune_cell_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.other_types = [ct for ct in detect_other_cell_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.has_death = has_dead_channel(metadata)

    def _calculate_number_of_channels(self):
        n = len(self.organoid_types) + len(self.immune_types) + len(self.other_types)
        if self.has_death:
            n += 1
        return n

    def _channel_detail_text(self):
        parts = [
            f"Organoids: {len(self.organoid_types)}",
            f"Immune: {len(self.immune_types)}",
            f"Other: {len(self.other_types)}",
        ]
        if self.has_death:
            parts.append("Dead: 1")
        if self._manual_n_channels is not None:
            parts.append(f"Manual total: {self._manual_n_channels}")
        return "  ·  ".join(parts)

    def _get_channel_options(self):
        opts = list(self.organoid_types) + list(self.immune_types) + list(self.other_types)
        if self.has_death:
            opts.append("dead")
        # Add a single "none" option when manual override adds extra channels
        if self._manual_n_channels is not None and self._manual_n_channels > len(opts):
            opts.append("none")
        return opts

    def _get_sample_names(self):
        if self.metadata_loader.metadata is None:
            return []
        return list(self.metadata_loader.metadata["sample_name"].unique())

    # ── UI ──────────────────────────────────────────────────────────────
    def _init_ui(self):
        ch_layout = QVBoxLayout()
        self.setLayout(ch_layout)

        self.n_channels = self._calculate_number_of_channels()
        # Primary: compact channel count
        self.n_channels_label = QLabel(f"<b>Detected:</b> {self.n_channels} channel(s)")
        self.n_channels_label.setWordWrap(True)
        ch_layout.addWidget(self.n_channels_label)

        # Secondary: per-type breakdown
        self.n_channels_detail_label = QLabel(self._channel_detail_text())
        self.n_channels_detail_label.setWordWrap(True)
        self.n_channels_detail_label.setStyleSheet("color: #aaa; font-size: 11px;")
        ch_layout.addWidget(self.n_channels_detail_label)

        # Manual override row
        override_row = QWidget()
        override_hl = QHBoxLayout()
        override_hl.setContentsMargins(0, 2, 0, 2)
        override_row.setLayout(override_hl)
        self.btn_override_channels = QPushButton("⚙ Set Manually")
        self.btn_override_channels.setToolTip("Manually set a higher channel count for extra unlabelled channels")
        self.btn_override_channels.setFixedWidth(110)
        self.btn_override_channels.clicked.connect(self._on_show_override)
        override_hl.addWidget(self.btn_override_channels)
        self.spin_manual_channels = QSpinBox()
        self.spin_manual_channels.setRange(1, 99)
        self.spin_manual_channels.setValue(max(1, self.n_channels))
        self._lbl_manual_ch = QLabel("Channels:")
        override_hl.addWidget(self._lbl_manual_ch)
        override_hl.addWidget(self.spin_manual_channels)
        self.btn_apply_override = QPushButton("Apply")
        self.btn_apply_override.setFixedWidth(55)
        self.btn_apply_override.clicked.connect(self._on_apply_override)
        override_hl.addWidget(self.btn_apply_override)
        self.btn_clear_override = QPushButton("↺")
        self.btn_clear_override.setFixedWidth(32)
        self.btn_clear_override.setToolTip("Clear manual override, revert to auto-detected count")
        self.btn_clear_override.clicked.connect(self._on_clear_override)
        override_hl.addWidget(self.btn_clear_override)
        override_hl.addStretch()
        ch_layout.addWidget(override_row)
        # Hide spinbox controls initially; show if a saved override exists
        _override_active = self._manual_n_channels is not None
        self.btn_override_channels.setVisible(not _override_active)
        self.spin_manual_channels.setVisible(_override_active)
        self._lbl_manual_ch.setVisible(_override_active)
        self.btn_apply_override.setVisible(_override_active)
        self.btn_clear_override.setVisible(_override_active)
        if _override_active:
            self.spin_manual_channels.setValue(self._manual_n_channels)

        # Mode selection
        from qtpy.QtWidgets import QRadioButton, QButtonGroup
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.radio_same = QRadioButton("Same for all")
        self.radio_per_sample = QRadioButton("Per sample")
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.radio_same, 0)
        self.mode_group.addButton(self.radio_per_sample, 1)
        mode_row.addWidget(self.radio_same)
        mode_row.addWidget(self.radio_per_sample)
        ch_layout.addLayout(mode_row)

        # Container for dynamic dropdowns
        self.channel_container = QWidget()
        self.channel_container_layout = QVBoxLayout()
        self.channel_container_layout.setContentsMargins(0, 0, 0, 0)
        self.channel_container.setLayout(self.channel_container_layout)
        ch_layout.addWidget(self.channel_container)

        # Save button
        self.btn_save_channels = QPushButton("💾  Save Channel Configuration")
        self.btn_save_channels.setStyleSheet(
            "QPushButton { background: #28a745; color: white; border-radius: 4px; "
            "padding: 4px 8px; font-weight: bold; }"
            "QPushButton:hover { background: #218838; }"
        )
        self.btn_save_channels.clicked.connect(self._on_save_channels)
        ch_layout.addWidget(self.btn_save_channels)

        # Load saved mode and build dropdowns
        cellpose_cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose", {})
        saved_mode = cellpose_cfg.get("labels_mode", "same_for_all") if cellpose_cfg else "same_for_all"
        if saved_mode == "per_sample":
            self.radio_per_sample.setChecked(True)
        else:
            self.radio_same.setChecked(True)

        self.channel_dropdowns = {}
        self._build_channel_dropdowns()
        self.mode_group.buttonClicked.connect(lambda _btn: self._build_channel_dropdowns())

    # ── channel dropdown builder ────────────────────────────────────────
    def _build_channel_dropdowns(self):
        """Rebuild the channel label dropdowns based on current mode."""
        # Clear existing
        while self.channel_container_layout.count():
            item = self.channel_container_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
            elif item.layout():
                while item.layout().count():
                    child = item.layout().takeAt(0)
                    if child.widget():
                        child.widget().deleteLater()

        self.channel_dropdowns = {}
        n_channels = self._manual_n_channels if self._manual_n_channels is not None else self._calculate_number_of_channels()
        channel_options = self._get_channel_options()
        auto_n = self._calculate_number_of_channels()  # channels with a real label
        if n_channels == 0:
            self.channel_container_layout.addWidget(
                QLabel('<span style="color: orange;">No channels detected. Load metadata first.</span>')
            )
            return

        cellpose_cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose", {}) or {}
        is_per_sample = self.radio_per_sample.isChecked()

        if not is_per_sample:
            # ── Same for all ──
            saved_labels = cellpose_cfg.get("channel_labels", {})
            self.channel_dropdowns["global"] = {}
            for i in range(n_channels):
                row = QHBoxLayout()
                row.addWidget(QLabel(f"Channel {i}:"))
                combo = QComboBox()
                combo.addItems(channel_options)
                saved_val = saved_labels.get(str(i), saved_labels.get(i))
                if saved_val and saved_val in channel_options:
                    combo.setCurrentText(saved_val)
                elif i < auto_n:
                    combo.setCurrentIndex(i)  # auto channel — assign by position
                elif "none" in channel_options:
                    combo.setCurrentText("none")  # extra channel — default to none
                row.addWidget(combo, stretch=1)
                self.channel_dropdowns["global"][i] = combo
                self.channel_container_layout.addLayout(row)
        else:
            # ── Per sample — same vertical layout as "same for all"
            saved_per_sample = cellpose_cfg.get("per_sample_channel_labels", {})
            for sample_name in self._get_sample_names():
                header = QLabel(f"<b>{sample_name}</b>")
                self.channel_container_layout.addWidget(header)
                self.channel_dropdowns[sample_name] = {}
                sample_saved = saved_per_sample.get(sample_name, {})
                for i in range(n_channels):
                    row = QHBoxLayout()
                    row.addWidget(QLabel(f"Channel {i}:"))
                    combo = QComboBox()
                    combo.addItems(channel_options)
                    saved_val = sample_saved.get(str(i), sample_saved.get(i))
                    if saved_val and saved_val in channel_options:
                        combo.setCurrentText(saved_val)
                    elif i < auto_n:
                        combo.setCurrentIndex(i)  # auto channel — assign by position
                    elif "none" in channel_options:
                        combo.setCurrentText("none")  # extra channel — default to none
                    row.addWidget(combo, stretch=1)
                    self.channel_dropdowns[sample_name][i] = combo
                    self.channel_container_layout.addLayout(row)

    # ── save / persist ──────────────────────────────────────────────────
    def _persist_channel_config(self):
        """Save channel configuration to behav3d_parameters.yml."""
        cellpose_cfg = self.metadata_loader.behav3d_parameters.setdefault("cellpose", {})
        cellpose_cfg["number_of_channels"] = self._manual_n_channels if self._manual_n_channels is not None else self._calculate_number_of_channels()
        if self._manual_n_channels is not None:
            cellpose_cfg["manual_n_channels"] = self._manual_n_channels
        else:
            cellpose_cfg.pop("manual_n_channels", None)

        is_per_sample = self.radio_per_sample.isChecked()
        cellpose_cfg["labels_mode"] = "per_sample" if is_per_sample else "same_for_all"

        if not is_per_sample:
            channel_labels = {}
            if "global" in self.channel_dropdowns:
                for i, combo in self.channel_dropdowns["global"].items():
                    channel_labels[i] = combo.currentText()
            cellpose_cfg["channel_labels"] = channel_labels
            cellpose_cfg["per_sample_channel_labels"] = {}
        else:
            per_sample_labels = {}
            for sample_name, combos in self.channel_dropdowns.items():
                if sample_name != "global":
                    per_sample_labels[sample_name] = {i: c.currentText() for i, c in combos.items()}
            cellpose_cfg["per_sample_channel_labels"] = per_sample_labels
            cellpose_cfg["channel_labels"] = {}

        if hasattr(self.metadata_loader, "behav3d_parameters_path"):
            yaml.safe_dump(
                self.metadata_loader.behav3d_parameters,
                self.metadata_loader.behav3d_parameters_path.open("w"),
                sort_keys=False,
            )

    def _on_save_channels(self):
        self._persist_channel_config()
        self.log("✅ Cellpose channel configuration saved.")

    # ── override channel count ──────────────────────────────────────────
    def _on_show_override(self):
        calc = self._calculate_number_of_channels()
        self.spin_manual_channels.setRange(max(1, calc), 99)
        self.spin_manual_channels.setValue(self._manual_n_channels or max(1, calc))
        self.btn_override_channels.setVisible(False)
        self._lbl_manual_ch.setVisible(True)
        self.spin_manual_channels.setVisible(True)
        self.btn_apply_override.setVisible(True)
        self.btn_clear_override.setVisible(True)

    def _on_apply_override(self):
        self._manual_n_channels = self.spin_manual_channels.value()
        self.n_channels_detail_label.setText(self._channel_detail_text())
        self._build_channel_dropdowns()
        self.log(f"✅ Channel count manually set to {self._manual_n_channels}.")

    def _on_clear_override(self):
        self._manual_n_channels = None
        self._lbl_manual_ch.setVisible(False)
        self.spin_manual_channels.setVisible(False)
        self.btn_apply_override.setVisible(False)
        self.btn_clear_override.setVisible(False)
        self.btn_override_channels.setVisible(True)
        self.n_channels_detail_label.setText(self._channel_detail_text())
        self._build_channel_dropdowns()
        self.log("↺ Channel count reset to auto-detected.")

    # ── refresh ──────────────────────────────────────────────────────────
    def refresh(self):
        """Re-detect cell types and rebuild, e.g. when metadata changes or the
        holding page becomes visible again (to pick up edits saved from the
        other page sharing this same config block)."""
        self._detect_cell_types()
        self.n_channels = self._calculate_number_of_channels()
        self.n_channels_label.setText(f"<b>Detected:</b> {self.n_channels} channel(s)")
        self.n_channels_detail_label.setText(self._channel_detail_text())
        self._build_channel_dropdowns()


class CellposeWidget(QWidget):
    """Napari widget for Cellpose channel configuration, model loading, and inference."""

    def __init__(self, viewer, metadata_loader, log_callback=None,
                 tab_progress_row=None):
        super().__init__()
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self.log = log_callback or print
        self.pretrained_model_dir = None
        # Background-execution infrastructure (shared progress row comes
        # from the parent SegmentationTab).
        self.tab_progress_row = tab_progress_row
        self._bg = BackgroundOperation(self)
        self._detect_cell_types()
        self._init_ui()

    # ── cell-type detection ─────────────────────────────────────────────
    def _detect_cell_types(self):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
            is_combined_multicolor_celltype,
        )
        metadata = self.metadata_loader.metadata
        if metadata is None:
            self.organoid_types = []
            self.immune_types = []
            self.other_types = []
            self.has_death = False
            self.all_cell_types = []
            return
        self.organoid_types = [ct for ct in detect_organoid_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.immune_types = [ct for ct in detect_immune_cell_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.other_types = [ct for ct in detect_other_cell_types_from_metadata(metadata) if not is_combined_multicolor_celltype(ct)]
        self.has_death = has_dead_channel(metadata)
        self.all_cell_types = self.organoid_types + self.immune_types + self.other_types

    # ── helpers ─────────────────────────────────────────────────────────
    def _get_prefix(self, cell_type):
        if cell_type in self.organoid_types:
            return "or"
        if cell_type in self.immune_types:
            return "im"
        return "ot"

    # ── UI ──────────────────────────────────────────────────────────────
    def _init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content_layout = QVBoxLayout()
        content_layout.setContentsMargins(4, 4, 4, 4)
        content_layout.setSpacing(4)
        content.setLayout(content_layout)
        scroll.setWidget(content)
        layout.addWidget(scroll)

        # ── Section 1: Channel Configuration ─────────────────────────
        self.channel_panel = ChannelConfigPanel(
            self.metadata_loader, log_callback=self.log, title="1. Channel Configuration",
        )
        content_layout.addWidget(self.channel_panel)

        # ── Section 2: Model & Cell Type ─────────────────────────────
        model_group = QGroupBox("2. Model & Cell Type")
        model_layout = QVBoxLayout()
        model_group.setLayout(model_layout)

        # Model path
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Model:"))
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Path to Cellpose model file…")
        path_row.addWidget(self.model_path_edit, stretch=1)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.clicked.connect(self._on_browse)
        path_row.addWidget(self.btn_browse)
        model_layout.addLayout(path_row)

        # Load model button
        self.btn_load_model = QPushButton("📂  Load Model")
        self.btn_load_model.setStyleSheet(
            "QPushButton { background: #17a2b8; color: white; border-radius: 4px; "
            "padding: 4px 8px; font-weight: bold; }"
            "QPushButton:hover { background: #138496; }"
        )
        self.btn_load_model.clicked.connect(self._on_load_model)
        model_layout.addWidget(self.btn_load_model)

        self.model_info_label = QLabel("")
        self.model_info_label.setStyleSheet("color: #aaa; font-size: 11px;")
        model_layout.addWidget(self.model_info_label)

        # Cell type selector
        ct_row = QHBoxLayout()
        ct_row.addWidget(QLabel("Cell type to segment:"))
        self.cell_type_combo = QComboBox()
        if self.all_cell_types:
            self.cell_type_combo.addItems(self.all_cell_types)
        else:
            self.cell_type_combo.addItem("(load metadata)")
        ct_row.addWidget(self.cell_type_combo, stretch=1)
        model_layout.addLayout(ct_row)

        # Timepoint range — checkbox on its own row, spinboxes on a second row
        tp_check_row = QHBoxLayout()
        self.check_process_all = QCheckBox("Process all timepoints")
        self.check_process_all.setChecked(True)
        tp_check_row.addWidget(self.check_process_all)
        tp_check_row.addStretch()
        model_layout.addLayout(tp_check_row)

        tp_range_row = QHBoxLayout()
        tp_range_row.addWidget(QLabel("  Start:"))
        self.spin_t_start = QSpinBox()
        self.spin_t_start.setRange(0, 9999)
        self.spin_t_start.setValue(0)
        self.spin_t_start.setMaximumWidth(70)
        tp_range_row.addWidget(self.spin_t_start)
        tp_range_row.addWidget(QLabel("End:"))
        self.spin_t_end = QSpinBox()
        self.spin_t_end.setRange(0, 9999)
        self.spin_t_end.setValue(0)
        self.spin_t_end.setMaximumWidth(70)
        tp_range_row.addWidget(self.spin_t_end)
        tp_range_row.addStretch()
        model_layout.addLayout(tp_range_row)

        self.check_process_all.toggled.connect(lambda on: (
            self.spin_t_start.setEnabled(not on),
            self.spin_t_end.setEnabled(not on),
        ))
        self.spin_t_start.setEnabled(False)
        self.spin_t_end.setEnabled(False)

        content_layout.addWidget(model_group)

        # ── Section 3: Run & Queue ───────────────────────────────────
        run_group = QGroupBox("3. Run")
        run_layout = QVBoxLayout()
        run_group.setLayout(run_layout)

        # Run Cellpose button (text updates with cell type)
        run_btn_row = QHBoxLayout()
        run_btn_row.setSpacing(4)
        self.btn_run_cellpose = QPushButton("▶  Run Cellpose")
        self.btn_run_cellpose.setStyleSheet(
            "QPushButton { background: #28a745; color: white; border-radius: 4px; "
            "padding: 6px; font-weight: bold; font-size: 12px; }"
            "QPushButton:hover { background: #218838; }"
        )
        self.btn_run_cellpose.clicked.connect(lambda: self.run_batch_cellpose(interactive=True, block=False))
        run_btn_row.addWidget(self.btn_run_cellpose, stretch=1)

        # +🛒 queue button
        self.btn_queue_cellpose = QPushButton("+🛒")
        self.btn_queue_cellpose.setFixedSize(36, 28)
        self.btn_queue_cellpose.setToolTip("Add Cellpose Segmentation to Processing Queue")
        self.btn_queue_cellpose.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )
        self.btn_queue_cellpose.setVisible(False)  # shown after metadata loaded
        run_btn_row.addWidget(self.btn_queue_cellpose)
        run_layout.addLayout(run_btn_row)

        # Dead mask (Otsu) button + queue button
        otsu_row = QHBoxLayout()
        otsu_row.setSpacing(4)
        self.btn_run_otsu = QPushButton("☠  Run Dead Mask (Otsu)")
        self.btn_run_otsu.setStyleSheet(
            "QPushButton { background: #6c757d; color: white; border-radius: 4px; "
            "padding: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #5a6268; }"
        )
        self.btn_run_otsu.clicked.connect(lambda: self.run_otsu_threshold(interactive=True, block=False))
        self.btn_run_otsu.setVisible(self.has_death)
        otsu_row.addWidget(self.btn_run_otsu, stretch=1)
        self.btn_queue_otsu = QPushButton("+🛒")
        self.btn_queue_otsu.setFixedSize(36, 28)
        self.btn_queue_otsu.setToolTip("Add Dead Mask (Otsu) to Processing Queue")
        self.btn_queue_otsu.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )
        self.btn_queue_otsu.setVisible(False)  # shown after metadata loaded
        otsu_row.addWidget(self.btn_queue_otsu)
        run_layout.addLayout(otsu_row)

        content_layout.addWidget(run_group)
        content_layout.addStretch()

        # Update run button label when cell type changes
        self.cell_type_combo.currentTextChanged.connect(self._update_run_button_label)

    # ── dynamic run button label ────────────────────────────────────────
    def _update_run_button_label(self, text):
        if text and text != "(load metadata)":
            self.btn_run_cellpose.setText(f"▶  Run Cellpose — {text}")
        else:
            self.btn_run_cellpose.setText("▶  Run Cellpose")

    # ── browse / load model ─────────────────────────────────────────────
    def _on_browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Cellpose Model File")
        if path:
            self.model_path_edit.setText(path)

    def _on_load_model(self):
        path = self.model_path_edit.text().strip()
        if not path:
            self.log("⚠️ Please enter or browse for a model path first.")
            return
        self.pretrained_model_dir = path
        # Parse channel order from model dirname
        try:
            channel_order = path.replace("\\", "/").split("/")[-1].split("__")[-1].split("_")
            channel_order = [ch.split("-")[-1] for ch in channel_order]
        except Exception:
            channel_order = ["Unknown"]
        self.model_info_label.setText(f"Model loaded  ·  Channels: {', '.join(channel_order)}")
        self.log(f"✅ Loaded Cellpose model from: {path}")
        self.log(f"   Channels detected: {channel_order}")

    # ── metadata update ─────────────────────────────────────────────────
    def _on_metadata_updated(self, _metadata=None):
        self._detect_cell_types()
        self.channel_panel.refresh()
        # Refresh cell type combo
        current = self.cell_type_combo.currentText()
        self.cell_type_combo.blockSignals(True)
        self.cell_type_combo.clear()
        if self.all_cell_types:
            self.cell_type_combo.addItems(self.all_cell_types)
            if current in self.all_cell_types:
                self.cell_type_combo.setCurrentText(current)
        else:
            self.cell_type_combo.addItem("(load metadata)")
        self.cell_type_combo.blockSignals(False)
        self._update_run_button_label(self.cell_type_combo.currentText())
        # Show queue & otsu buttons
        self.btn_queue_cellpose.setVisible(True)
        self.btn_run_otsu.setVisible(self.has_death)
        self.btn_queue_otsu.setVisible(self.has_death)

    # ── queue validation ────────────────────────────────────────────────
    def validate_for_queue(self):
        """Return (ok, error_msg) — checks channel config + model + cell type."""
        # 1. Channel config saved?
        cellpose_cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose", {})
        if not cellpose_cfg or not cellpose_cfg.get("channel_labels") and not cellpose_cfg.get("per_sample_channel_labels"):
            return False, "Channel configuration not saved. Please configure and save channel labels first (Section 1)."
        # 2. Model loaded?
        if not self.pretrained_model_dir:
            return False, "No Cellpose model loaded. Please load a model first (Section 2)."
        # 3. Cell type selected?
        ct = self.cell_type_combo.currentText()
        if not ct or ct == "(load metadata)":
            return False, "No cell type selected. Please select a cell type to segment (Section 2)."
        return True, ""

    def get_queue_params(self):
        """Return the params dict for a queue step."""
        return {
            "cell_type": self.cell_type_combo.currentText(),
            "model_path": self.pretrained_model_dir,
        }

    def collect_run_params(self):
        """Save and snapshot the run settings (GUI thread only).

        Returns ``None`` when the timepoint range is invalid.
        """
        self.channel_panel._persist_channel_config()
        if self.check_process_all.isChecked():
            return {"timepoint_range": None}
        t_start = self.spin_t_start.value()
        t_end = self.spin_t_end.value()
        if t_start > t_end:
            self.log("Error: Start timepoint must be <= End timepoint.")
            return None
        return {"timepoint_range": (t_start, t_end)}

    # ── run cellpose ────────────────────────────────────────────────────
    def run_batch_cellpose(self, interactive=True, skip_existing=False,
                           cell_type_override=None, model_path_override=None,
                           block=True, extra_callbacks=None, plan=None,
                           run_params=None):
        """Run Cellpose segmentation for the selected cell type.

        ``block=True`` (default, queue) runs synchronously; ``block=False``
        (GUI) executes in a background worker with sample-level progress.

        ``extra_callbacks`` is the queue's hook for chaining
        ``{"on_done": cb, "on_failed": cb}``; see
        :meth:`PixelClassifierWidget.run_batch_segmentation` for details.

        Asynchronous runs (``block=False``) go through a
        :class:`~behav3d.napari._seg_live_run.LiveRunSession` for the manual-edit
        warning only (no live preview, no Stop). Cellpose v3 sends no per-sample
        events, so the "Overwrite anyway" records are marked replaced in
        ``on_done`` on the GUI thread, for the samples the run processed (B28).
        """
        from behav3d.preprocessing.segmentation.cellpose_prediction import (
            run_cellpose_and_sync_metadata,
        )
        if self.metadata_loader.metadata is None:
            self.log("⚠️ Cannot run Cellpose: No metadata loaded.")
            fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
            return

        if not block and self._bg.is_running():
            self.log("⚠️ A cellpose run is already in progress.")
            fire_extra_callback(extra_callbacks, "on_failed", "already running")
            return

        if interactive and refuse_if_busy(
            self, "starting Cellpose", bg=self._bg,
            extra_callbacks=extra_callbacks,
        ):
            return

        cell_type = cell_type_override or self.cell_type_combo.currentText()
        model_path = model_path_override or self.pretrained_model_dir

        if not model_path:
            self.log("⚠️ Cannot run Cellpose: No model loaded.")
            fire_extra_callback(extra_callbacks, "on_failed", "no Cellpose model loaded")
            return
        if not cell_type or cell_type == "(load metadata)":
            self.log("⚠️ Cannot run Cellpose: No cell type selected.")
            fire_extra_callback(extra_callbacks, "on_failed", "no cell type selected")
            return

        if run_params is None:
            run_params = self.collect_run_params()
            if run_params is None:
                fire_extra_callback(extra_callbacks, "on_failed", "bad timepoint range")
                return

        if plan is None:
            items = scan_segmentation_items(
                self.metadata_loader.metadata, Path(self.metadata_loader.output_dir),
                [cell_type],
            )
            plan = (
                RunPlan.skip_existing(items) if skip_existing
                else RunPlan.overwrite_all(items)
            )
            if interactive:
                from behav3d.napari._overwrite_prompt import plan_needs_prompt, prompt_run_plan
                if plan_needs_prompt(items):
                    choice, plan = prompt_run_plan(
                        self, "Existing Cellpose Results", items,
                    )
                    if choice == "cancel":
                        self.log("Cellpose segmentation cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
            if items and not plan.any_work():
                self.log(f"Cellpose '{cell_type}': everything is already complete — nothing to do.")
                fire_extra_callback(extra_callbacks, "on_done", None)
                return

        timepoint_range = run_params["timepoint_range"]

        session = None
        if not block:
            # Manual-edit warning (after the outputs prompt); Skip excludes the
            # edited units from the plan, which the backend then skips (B25).
            session = _new_live_session(
                self, method="Cellpose", page_key="cellpose", interactive=interactive,
                live_preview=False, extra_callbacks=extra_callbacks, run_controls=False,
            )
            plan = session.prepare(
                plan, metadata=self.metadata_loader.metadata,
                out_dir=Path(self.metadata_loader.output_dir), cell_types=[cell_type],
                run_params={"timepoint_range": timepoint_range},
            )
            if plan is None:
                fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                return

        self.log(f"Starting Cellpose segmentation for '{cell_type}'...")

        def _do_cellpose(progress_cb=None):
            return run_cellpose_and_sync_metadata(
                output_dir=self.metadata_loader.output_dir,
                metadata_loader=self.metadata_loader,
                pretrained_model_dir=model_path,
                input_channels=[cell_type],
                label_name=cell_type,
                timepoint_range=timepoint_range,
                progress_cb=progress_cb,
                plan=plan,
            )

        def _report_summary(summary):
            n_proc = len(summary["processed"])
            n_skip = len(summary["skipped"])
            if n_skip > 0:
                self.log(f"Cellpose finished: {n_proc} processed, {n_skip} skipped.")
            else:
                self.log(f"Cellpose finished for all {n_proc} samples.")
            self.log("Metadata updated.")
            _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")

        if block:
            try:
                result = _do_cellpose(progress_cb=None)
                _, summary = result
                _report_summary(summary)
                fire_extra_callback(extra_callbacks, "on_done", result)
            except Exception as e:
                traceback.print_exc()
                self.log(f"❌ Cellpose error: {e}")
                fire_extra_callback(extra_callbacks, "on_failed", str(e))
                if not interactive:
                    raise
            return

        def _on_done(result):
            _, summary = result
            # GUI thread: mark the "Overwrite anyway" records of the samples
            # this run rewrote (never on the worker, B38).
            for sample in summary.get("processed", []) or []:
                try:
                    session.mark_replaced(str(sample), cell_type)
                except Exception:
                    traceback.print_exc()
            try:
                session.finish(None)
            except Exception:
                traceback.print_exc()
            _report_summary(summary)
            fire_extra_callback(extra_callbacks, "on_done", result)

        def _on_failed(err: str):
            # No marks: which samples were rewritten is unknown after a failure.
            self.log(f"❌ Cellpose error: {err}")
            fire_extra_callback(extra_callbacks, "on_failed", err)

        self._bg.run(
            fn=_do_cellpose,
            desc=f"Cellpose \u2014 {cell_type}\u2026",
            progress_row=self.tab_progress_row,
            buttons=[],
            viewer=self.viewer,
            on_done=_on_done,
            on_failed=_on_failed,
        )

    # ── run Otsu dead mask ──────────────────────────────────────────────
    def run_otsu_threshold(self, interactive=True, block=True,
                           extra_callbacks=None, skip_existing=False, plan=None,
                           run_params=None):
        """Run Otsu thresholding on the dead channel.

        ``block=True`` (default, queue) runs synchronously; ``block=False``
        (GUI) executes in a background worker with sample-level progress.
        ``extra_callbacks`` is the queue's chaining hook.
        """
        from behav3d.preprocessing.segmentation.cellpose_prediction import (
            run_otsu_threshold_segmentation_from_zarr,
        )
        if self.metadata_loader.metadata is None:
            self.log("⚠️ Cannot run Otsu: No metadata loaded.")
            fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
            return

        if not block and self._bg.is_running():
            self.log("⚠️ A cellpose/otsu run is already in progress.")
            fire_extra_callback(extra_callbacks, "on_failed", "already running")
            return

        if interactive and refuse_if_busy(
            self, "starting Otsu thresholding", bg=self._bg,
            extra_callbacks=extra_callbacks,
        ):
            return

        if run_params is None:
            run_params = self.collect_run_params()
            if run_params is None:
                fire_extra_callback(extra_callbacks, "on_failed", "bad timepoint range")
                return

        # ---- Overwrite check ------------------------------------------------
        if plan is None:
            items = scan_segmentation_items(
                self.metadata_loader.metadata, Path(self.metadata_loader.output_dir),
                [], include_dead=True,
            )
            plan = (
                RunPlan.skip_existing(items) if skip_existing
                else RunPlan.overwrite_all(items)
            )
            if interactive:
                from behav3d.napari._overwrite_prompt import plan_needs_prompt, prompt_run_plan
                if plan_needs_prompt(items):
                    choice, plan = prompt_run_plan(
                        self, "Existing Dead Masks", items,
                    )
                    if choice == "cancel":
                        self.log("Otsu dead mask cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
            if items and not plan.any_work():
                self.log("Otsu dead mask: everything is already complete — nothing to do.")
                fire_extra_callback(extra_callbacks, "on_done", None)
                return

        self.log("Starting Otsu dead mask segmentation...")

        timepoint_range = run_params["timepoint_range"]

        def _do_otsu(progress_cb=None):
            return run_otsu_threshold_segmentation_from_zarr(
                output_dir=self.metadata_loader.output_dir,
                metadata=self.metadata_loader.metadata,
                timepoint_range=timepoint_range,
                progress_cb=progress_cb,
                overwrite=False,
                plan=plan,
            )

        def _apply_otsu(result):
            updated_metadata, summary = result
            self.metadata_loader.metadata = updated_metadata
            csv_path = self.metadata_loader.behav3d_parameters.get("paths", {}).get("metadata_csv")
            if csv_path:
                updated_metadata.to_csv(csv_path, index=False)
            n_proc = len(summary["processed"])
            self.log(f"Otsu dead mask finished: {n_proc} samples processed.")
            _notify_metadata_refresh(self.metadata_loader, self.log, "dead-mask segmentation")

        if block:
            try:
                result = _do_otsu(progress_cb=None)
                _apply_otsu(result)
                fire_extra_callback(extra_callbacks, "on_done", result)
            except Exception as e:
                traceback.print_exc()
                self.log(f"❌ Otsu error: {e}")
                fire_extra_callback(extra_callbacks, "on_failed", str(e))
            return

        def _on_done_async(result):
            _apply_otsu(result)
            fire_extra_callback(extra_callbacks, "on_done", result)

        def _on_failed(err: str):
            self.log(f"❌ Otsu error: {err}")
            fire_extra_callback(extra_callbacks, "on_failed", err)

        self._bg.run(
            fn=_do_otsu,
            desc="Otsu dead mask\u2026",
            progress_row=self.tab_progress_row,
            buttons=[],
            viewer=self.viewer,
            on_done=_on_done_async,
            on_failed=_on_failed,
        )


class SAMChannelSelector(QGroupBox):
    """Per-cell-type channel picker for Cellpose-SAM.

    One checkbox per raw channel, for whichever cell type is currently
    selected in the owning widget's cell-type combo - "which channels feed
    this cell type", mirroring how the APOC pixel classifier lets a user pick
    channels per cell type (``apoc_train.py``'s ``CellTypeTab``). This is the
    inverse direction from the classic Cellpose :class:`ChannelConfigPanel`
    (one dropdown per channel, picking a single cell type), and stores to its
    own, separate config block - ``cellpose_sam.channel_selection:
    {cell_type: [channel_idx, ...]}`` - uniform across samples, like the
    existing ``cellpose_sam.size_filter``. Cellpose-SAM no longer shares
    channel configuration with the classic v3 path.
    """

    def __init__(self, metadata_loader, cell_type_combo, get_cell_types,
                 log_callback=None, title="Channel Selection"):
        super().__init__(title)
        self.metadata_loader = metadata_loader
        self._cell_type_combo = cell_type_combo
        self._get_cell_types = get_cell_types
        self.log = log_callback or print
        self._checkboxes = []
        self._detect_channels()
        self._init_ui()
        cell_type_combo.currentTextChanged.connect(lambda _t: self._load_for_current_cell_type())

    # ── channel count + label hints (read-only reference to classic Cellpose config) ──
    def _detect_channels(self):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
        )
        metadata = self.metadata_loader.metadata
        if metadata is None:
            self._n_channels = 0
            return

        # Prefer the true physical channel count read from a sample's raw
        # image shape + dimension_order - the checkboxes represent actual
        # raw channels, not configured cell-type metadata columns (which may
        # still be incomplete for a channel the user hasn't assigned a role
        # to yet, undercounting real channels).
        n = None
        for _, row in metadata.iterrows():
            raw_path = row.get("raw_image_path")
            dim_order = row.get("dimension_order")
            if not raw_path or pd.isna(raw_path) or not dim_order or pd.isna(dim_order):
                continue
            dim_order = str(dim_order).strip().upper()
            if "C" not in dim_order:
                continue
            try:
                shape = get_image_shape(raw_path)
            except Exception:
                continue
            if len(shape) != len(dim_order):
                continue
            n = int(shape[dim_order.index("C")])
            break

        if n is None:
            # Raw image not readable yet (e.g. before zarr conversion) -
            # fall back to the cell-type-column proxy.
            n = (len(detect_organoid_types_from_metadata(metadata))
                 + len(detect_immune_cell_types_from_metadata(metadata))
                 + len(detect_other_cell_types_from_metadata(metadata)))
            if has_dead_channel(metadata):
                n += 1

        classic_cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose", {}) or {}
        manual_n = classic_cfg.get("manual_n_channels")
        self._n_channels = manual_n if manual_n is not None else n

    # ── UI ──────────────────────────────────────────────────────────────
    def _init_ui(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        lbl_hint = QLabel(
            "Select which raw channels feed Cellpose-SAM for the cell type "
            "chosen above. Multiple channels are stacked as separate planes "
            "(up to 3)."
        )
        lbl_hint.setWordWrap(True)
        lbl_hint.setStyleSheet("color: #999; font-size: 10px; font-style: italic;")
        layout.addWidget(lbl_hint)

        self.checkbox_container = QWidget()
        self.checkbox_layout = QVBoxLayout()
        self.checkbox_layout.setContentsMargins(0, 0, 0, 0)
        self.checkbox_container.setLayout(self.checkbox_layout)
        layout.addWidget(self.checkbox_container)

        self._build_checkboxes()

    def _build_checkboxes(self):
        while self.checkbox_layout.count():
            item = self.checkbox_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._checkboxes = []

        if self._n_channels == 0:
            self.checkbox_layout.addWidget(
                QLabel('<span style="color: orange;">No channels detected. Load metadata first.</span>')
            )
            return

        self._ensure_migrated()

        for i in range(self._n_channels):
            cb = QCheckBox(f"Channel {i}")
            cb.toggled.connect(lambda _checked: self._sync_current_cell_type_to_memory())
            self.checkbox_layout.addWidget(cb)
            self._checkboxes.append(cb)

        self._load_for_current_cell_type()

    # ── config: cellpose_sam.channel_selection ────────────────────────────
    def _current_cell_type(self):
        ct = self._cell_type_combo.currentText()
        return ct if ct and ct != "(load metadata)" else None

    def _ensure_migrated(self):
        """Seed a default for any cell type that has no channel_selection
        entry yet, from classic Cellpose's single-channel assignment (if
        any) - so a working config exists immediately for users who already
        configured channel labels there, without visiting every cell type."""
        from behav3d.preprocessing.segmentation.cellpose_prediction import (
            _label_to_channel_from_stored_map,
        )
        cfg = self.metadata_loader.behav3d_parameters.setdefault("cellpose_sam", {})
        selection = cfg.setdefault("channel_selection", {})
        classic_cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose", {}) or {}
        label_to_channel = _label_to_channel_from_stored_map(classic_cfg.get("channel_labels", {}))
        for ct in self._get_cell_types():
            if ct not in selection:
                ch = label_to_channel.get(ct)
                selection[ct] = [ch] if ch is not None else []

    def _load_for_current_cell_type(self):
        cell_type = self._current_cell_type()
        if cell_type is None or not self._checkboxes:
            return
        selected = set(self.channels_for(cell_type))
        for i, cb in enumerate(self._checkboxes):
            cb.setChecked(i in selected)

    def channels_for(self, cell_type) -> list:
        """Return the persisted channel indices for *cell_type*."""
        cfg = _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose_sam", {}) or {}
        return [int(c) for c in ((cfg.get("channel_selection") or {}).get(cell_type) or [])]

    def _sync_current_cell_type_to_memory(self):
        cell_type = self._current_cell_type()
        if cell_type is None:
            return
        cfg = self.metadata_loader.behav3d_parameters.setdefault("cellpose_sam", {})
        selection = cfg.setdefault("channel_selection", {})
        selection[cell_type] = [i for i, cb in enumerate(self._checkboxes) if cb.isChecked()]

    # ── refresh ──────────────────────────────────────────────────────────
    def refresh(self):
        """Re-detect channel count/hints and rebuild - e.g. when metadata
        changes or classic Cellpose's channel config is edited elsewhere."""
        self._detect_channels()
        self._build_checkboxes()


class CellposeSAMWidget(QWidget):
    """Napari widget for Cellpose-SAM (cellpose v4) zero-shot segmentation.

    Mirrors the official Cellpose GUI's segmentation settings. Unlike the
    :class:`CellposeWidget` v3 page there is no model to load or train, so this
    page instead surfaces the sidecar environment status (cellpose v4 cannot
    share an interpreter with the pinned v3 - see
    :mod:`behav3d.preprocessing.segmentation.cpsam_env`).

    Channel selection is its own, Cellpose-SAM-specific config
    (``cellpose_sam.channel_selection``) via an embedded
    :class:`SAMChannelSelector` - a per-cell-type checkbox picker, separate
    from classic Cellpose's per-channel ``ChannelConfigPanel``.
    """

    def __init__(self, viewer, metadata_loader, log_callback=None,
                 tab_progress_row=None):
        super().__init__()
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self.log = log_callback or print
        self.tab_progress_row = tab_progress_row
        self._bg = BackgroundOperation(self)
        # Cached preview state, keyed by cell type: the unfiltered labels of one
        # ZYX volume plus its per-label voxel counts. Keeping these lets the
        # size sliders re-filter instantly instead of re-running inference on
        # every move. A preview run can cover several cell types at once (when
        # "Run all cell types in one batch" is checked), all for the same
        # sample/timepoint - recorded in _preview_key.
        self._preview_labels = {}
        self._preview_sizes = {}
        self._preview_key = None
        self._detect_cell_types()
        self._init_ui()

    # \u2500\u2500 cell-type detection (mirrors CellposeWidget) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _detect_cell_types(self):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            is_combined_multicolor_celltype,
        )
        metadata = self.metadata_loader.metadata
        if metadata is None:
            self.organoid_types = []
            self.immune_types = []
            self.other_types = []
            self.all_cell_types = []
            return
        self.organoid_types = [ct for ct in detect_organoid_types_from_metadata(metadata)
                               if not is_combined_multicolor_celltype(ct)]
        self.immune_types = [ct for ct in detect_immune_cell_types_from_metadata(metadata)
                             if not is_combined_multicolor_celltype(ct)]
        self.other_types = [ct for ct in detect_other_cell_types_from_metadata(metadata)
                            if not is_combined_multicolor_celltype(ct)]
        self.all_cell_types = self.organoid_types + self.immune_types + self.other_types

    def _cfg(self):
        return _cfg_get(self.metadata_loader.behav3d_parameters, "cellpose_sam", {}) or {}

    def _sample_names(self):
        if self.metadata_loader.metadata is None:
            return []
        return list(self.metadata_loader.metadata["sample_name"].unique())

    # \u2500\u2500 UI \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _init_ui(self):
        from behav3d.preprocessing.segmentation.cellpose_sam_prediction import CPSAM_MODELS

        cfg = self._cfg()

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content_layout = QVBoxLayout()
        content_layout.setContentsMargins(4, 4, 4, 4)
        content_layout.setSpacing(4)
        content.setLayout(content_layout)
        scroll.setWidget(content)
        layout.addWidget(scroll)

        # A single shared px/um unit toggle covers every size- or radius-like
        # field below (Section 4's diameter/sharpen/smooth/tile-norm/flow3D
        # smooth, and Section 5's min/max size filter). Persistence/backend
        # calls always read the native pixel/voxel value via get_native(),
        # regardless of what unit is currently displayed.
        self._unit_mgr = UnitGroupManager(self.metadata_loader.metadata, default_physical=True)

        # --- Section 1: Environment -----------------------------------
        env_group = QGroupBox("1. Cellpose-SAM Environment")
        env_layout = QVBoxLayout()
        env_group.setLayout(env_layout)

        self.lbl_env_status = QLabel("Checking...")
        self.lbl_env_status.setWordWrap(True)
        env_layout.addWidget(self.lbl_env_status)

        env_row = QHBoxLayout()
        self.btn_setup_env = QPushButton("Set up Cellpose-SAM environment")
        self.btn_setup_env.clicked.connect(self._on_setup_env)
        env_row.addWidget(self.btn_setup_env)
        env_row.addWidget(HelpButton(
            "Set Up Cellpose-SAM Environment",
            "Installs what Cellpose-SAM needs in a small separate environment. Your "
            "current Cellpose models are not affected.\n"
            "\n"
            "You only need to do this once, and again only after reinstalling "
            "BEHAV3D."
        ))
        env_layout.addLayout(env_row)
        content_layout.addWidget(env_group)

        # --- Section 2: What to segment ---------------------------------
        what_group = QGroupBox("2. What to Segment")
        what_layout = QVBoxLayout()
        what_group.setLayout(what_layout)

        ct_row = QHBoxLayout()
        ct_row.addWidget(QLabel("Cell type:"))
        self.cell_type_combo = QComboBox()
        self.cell_type_combo.addItems(self.all_cell_types or ["(load metadata)"])
        ct_row.addWidget(self.cell_type_combo)
        self.cell_type_combo.setToolTip(
            "Cell type to segment; determines the output filename and channel used."
        )
        ct_row.addStretch()
        what_layout.addLayout(ct_row)

        self.channel_panel = SAMChannelSelector(
            self.metadata_loader, self.cell_type_combo,
            get_cell_types=lambda: self.all_cell_types,
            log_callback=self.log, title="Channel Selection",
        )
        what_layout.addWidget(self.channel_panel)

        self.check_all_cell_types = QCheckBox("Run all cell types in one batch")
        self.check_all_cell_types.setToolTip(
            "Segment every detected cell type instead of only the one selected above."
        )
        all_ct_row = QHBoxLayout()
        all_ct_row.addWidget(self.check_all_cell_types)
        all_ct_row.addStretch()
        self.check_all_cell_types.setChecked(bool(cfg.get("all_cell_types", False)))
        self.check_all_cell_types.toggled.connect(
            lambda on: self.cell_type_combo.setEnabled(not on)
        )
        self.cell_type_combo.setEnabled(not self.check_all_cell_types.isChecked())
        what_layout.addLayout(all_ct_row)

        # Timepoint range - same pattern as the Cellpose v3 page.
        tp_check_row = QHBoxLayout()
        self.check_process_all = QCheckBox("Process all timepoints")
        self.check_process_all.setChecked(bool(cfg.get("use_all_timepoints", True)))
        self.check_process_all.setToolTip(
            "Uncheck to restrict the run to the timepoint range below."
        )
        tp_check_row.addWidget(self.check_process_all)
        tp_check_row.addStretch()
        what_layout.addLayout(tp_check_row)

        tp_range_row = QHBoxLayout()
        tp_range_row.addWidget(QLabel("From:"))
        self.spin_t_start = QSpinBox()
        self.spin_t_start.setRange(0, 9999)
        self.spin_t_start.setValue(int(cfg.get("tp_start", 0)))
        self.spin_t_start.setMaximumWidth(70)
        tp_range_row.addWidget(self.spin_t_start)
        tp_range_row.addWidget(QLabel("To:"))
        self.spin_t_end = QSpinBox()
        self.spin_t_end.setRange(0, 9999)
        self.spin_t_end.setValue(int(cfg.get("tp_end", 0)))
        self.spin_t_end.setMaximumWidth(70)
        tp_range_row.addWidget(self.spin_t_end)
        tp_range_row.addWidget(HelpButton(
            "Timepoint Range",
            "0-indexed, inclusive range of timepoints to process when "
            "'Process all timepoints' is unchecked.\n\n"
            "Timepoints outside this range keep whatever they already "
            "contain -- running a sub-range never clears other timepoints."
        ))
        tp_range_row.addStretch()
        what_layout.addLayout(tp_range_row)

        self.check_process_all.toggled.connect(lambda on: (
            self.spin_t_start.setEnabled(not on),
            self.spin_t_end.setEnabled(not on),
        ))
        self.spin_t_start.setEnabled(not self.check_process_all.isChecked())
        self.spin_t_end.setEnabled(not self.check_process_all.isChecked())
        content_layout.addWidget(what_group)

        # --- Section 3: Device ------------------------------------------
        dev_group = QGroupBox("3. Device")
        dev_layout = QVBoxLayout()
        dev_group.setLayout(dev_layout)

        gpu_row = QHBoxLayout()
        gpu_row.addWidget(QLabel("GPU Device:"))
        self.combo_gpu_device = QComboBox()
        # Reuses ConvPaint's torch/CUDA enumeration. APOC's equivalent is
        # OpenCL/pyclesperanto and does not apply to cellpose. Seeded from the
        # saved value here; the real list is probed lazily (see
        # ``_ensure_torch_devices``) so startup does not pay torch's import.
        self._torch_devices_loaded = False
        self._saved_device_pref = str(cfg.get("device", "auto"))
        _seed_device_combo(self.combo_gpu_device, self._saved_device_pref)
        gpu_row.addWidget(self.combo_gpu_device)
        self.combo_gpu_device.setToolTip(
            "CUDA device to run on (ignored if 'Force CPU-only' below is checked)."
        )
        dev_layout.addLayout(gpu_row)

        self.btn_force_cpu = QCheckBox("Force CPU-only processing")
        self.btn_force_cpu.setToolTip(
            "Hide all GPUs from Cellpose-SAM. Slower, but useful if the GPU is busy."
        )
        force_cpu_row = QHBoxLayout()
        force_cpu_row.addWidget(self.btn_force_cpu)
        force_cpu_row.addStretch()
        self.btn_force_cpu.setChecked(bool(cfg.get("force_cpu", False)))
        self.btn_force_cpu.toggled.connect(
            lambda on: self.combo_gpu_device.setEnabled(not on)
        )
        self.combo_gpu_device.setEnabled(not self.btn_force_cpu.isChecked())
        dev_layout.addLayout(force_cpu_row)
        content_layout.addWidget(dev_group)

        # --- Section 4: Segmentation settings ---------------------------
        set_group = QGroupBox("4. Segmentation Settings")
        set_outer = QVBoxLayout()
        set_group.setLayout(set_outer)

        set_form_widget = QWidget()
        set_form = QFormLayout()
        set_form.setContentsMargins(0, 0, 0, 0)
        set_form_widget.setLayout(set_form)
        set_outer.addWidget(set_form_widget)

        set_form.addRow("Units:", self._unit_mgr.header_row(
            label="", show_help=False
        ))

        self.combo_model = QComboBox()
        self.combo_model.addItems(list(CPSAM_MODELS))
        saved_model = str(cfg.get("model_name", "cpsam"))
        if saved_model in CPSAM_MODELS:
            self.combo_model.setCurrentText(saved_model)
        set_form.addRow("Model:", make_help_row(
            self.combo_model,
            "Cellpose-SAM Model",
            "'cpsam' is the original Cellpose-SAM model (April 2025).\n"
            "'cpsam_v2' is a newer version (June 2026).\n\n"
            "Both are zero-shot -- no training or annotation required for "
            "either; you can freely switch between them."
        ))

        self.spin_diameter = QDoubleSpinBox()
        self.spin_diameter.setRange(0.0, 100000.0)
        self.spin_diameter.setDecimals(2)
        set_form.addRow("Diameter (0=auto):", make_help_row(
            self.spin_diameter,
            "Diameter",
            "0 = no rescaling (Cellpose-SAM does not estimate a diameter; "
            "images are segmented at their native resolution). It was trained "
            "on object diameters 7.5-120 px (mean 30 px) and is robust to "
            "size, so leave at 0 "
            "unless your objects are far outside that range.\n\n"
            "Shown in the unit selected above (um by default; converted "
            "using this sample's pixel size)."
        ))

        self.spin_flow_threshold = QDoubleSpinBox()
        self.spin_flow_threshold.setRange(0.0, 3.0)
        self.spin_flow_threshold.setSingleStep(0.1)
        self.spin_flow_threshold.setValue(float(cfg.get("flow_threshold", 0.4)))
        self.lbl_flow_threshold = QLabel("Flow threshold:")
        set_form.addRow(self.lbl_flow_threshold, make_help_row(
            self.spin_flow_threshold,
            "Flow Threshold",
            "Maximum allowed flow error for a mask to be kept.\n\n"
            "Raise it to detect more (possibly poorly-shaped) objects; lower "
            "it to keep only cleanly-shaped ones.\n\n"
            "Ignored entirely by cellpose when 3D segmentation is on, which "
            "is why it is greyed out in that mode."
        ))

        self.spin_cellprob = QDoubleSpinBox()
        self.spin_cellprob.setRange(-6.0, 6.0)
        self.spin_cellprob.setSingleStep(0.5)
        self.spin_cellprob.setValue(float(cfg.get("cellprob_threshold", 0.0)))
        set_form.addRow("Cell prob threshold:", make_help_row(
            self.spin_cellprob,
            "Cell Probability Threshold",
            "Pixels with predicted probability above this threshold are used "
            "to build masks.\n\n"
            "Lower it to detect more/larger objects; raise it (range -6 to 6) "
            "to drop dim/uncertain detections."
        ))

        self.check_do_3d = QCheckBox("3D segmentation (do_3D)")
        do_3d_row = QHBoxLayout()
        do_3d_row.addWidget(self.check_do_3d)
        do_3d_row.addWidget(HelpButton(
            "3D Segmentation (do_3D)",
            "On: cellpose averages flows over YX/ZY/XZ slices and runs "
            "dynamics in 3D. This is the more accurate mode but is much slower "
            "(often several times slower, depending on your volume size).\n\n"
            "Off: each Z slice is segmented in 2D and stitched across slices "
            "by IoU (see 'Stitch threshold' below) -- much faster, and useful "
            "when the ZY/XZ views are unusable (e.g. very anisotropic data)."
        ))
        do_3d_row.addStretch()
        self.check_do_3d.setChecked(bool(cfg.get("do_3D", True)))
        self.check_do_3d.toggled.connect(self._on_do_3d_toggled)
        set_form.addRow(do_3d_row)

        self.spin_stitch = QDoubleSpinBox()
        self.spin_stitch.setRange(0.0, 1.0)
        self.spin_stitch.setSingleStep(0.05)
        self.spin_stitch.setValue(float(cfg.get("stitch_threshold", 0.0)))
        self.lbl_stitch = QLabel("Stitch threshold:")
        set_form.addRow(self.lbl_stitch, make_help_row(
            self.spin_stitch,
            "Stitch Threshold",
            "IoU (overlap) needed between a mask on one Z slice and the next "
            "for them to be joined into one 3D object.\n\n"
            "Only used when 3D segmentation (above) is off."
        ))

        self.spin_batch_size = QSpinBox()
        self.spin_batch_size.setRange(1, 128)
        self.spin_batch_size.setValue(int(cfg.get("batch_size", 8)))
        set_form.addRow("Batch size:", make_help_row(
            self.spin_batch_size,
            "Batch Size",
            "Number of 256x256 patches processed together per GPU pass.\n\n"
            "Reduce this first if you hit a CUDA out-of-memory error; it is "
            "the main lever for memory use."
        ))

        self.check_drop_2d = QCheckBox("Remove flat (single-slice) segments")
        drop_2d_row = QHBoxLayout()
        drop_2d_row.addWidget(self.check_drop_2d)
        drop_2d_row.addWidget(HelpButton(
            "Remove Flat (Single-Slice) Segments",
            "Cellpose leaves flat fragments on the first/last Z slice -- "
            "measured at ~100-350 voxels versus ~2400-4000 for real objects "
            "on this dataset, and most common in 2D+stitch mode. This drops "
            "any object occupying a single Z, Y or X slice.\n\n"
            "Turn off if your objects genuinely occupy only one slice."
        ))
        drop_2d_row.addStretch()
        self.check_drop_2d.setChecked(bool(cfg.get("drop_2d_segments", True)))
        set_form.addRow(drop_2d_row)

        # Advanced settings: nested inside this same section, collapsed and
        # scrollable so the long list of normalization/filter knobs doesn't
        # dominate the page until someone actually wants them.
        from behav3d.preprocessing.segmentation.cellpose_sam_prediction import (
            power_safe_settings,
        )
        self._power_safe_preset = power_safe_settings()

        adv_section = CollapsibleSection("Advanced (normalization, filters)", expanded=False)
        adv_scroll = QScrollArea()
        adv_scroll.setWidgetResizable(True)
        adv_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        adv_scroll.setMaximumHeight(280)
        adv_content = QWidget()
        adv_form = QFormLayout()
        adv_content.setLayout(adv_form)
        adv_scroll.setWidget(adv_content)
        adv_section.addWidget(adv_scroll)

        self.spin_norm_low = QDoubleSpinBox()
        self.spin_norm_low.setRange(0.0, 100.0)
        self.spin_norm_low.setValue(float(cfg.get("norm_percentile_low", 1.0)))
        self.spin_norm_high = QDoubleSpinBox()
        self.spin_norm_high.setRange(0.0, 100.0)
        self.spin_norm_high.setValue(float(cfg.get("norm_percentile_high", 99.0)))
        norm_row = QHBoxLayout()
        norm_row.addWidget(QLabel("low:"))
        norm_row.addWidget(self.spin_norm_low)
        norm_row.addWidget(QLabel("high:"))
        norm_row.addWidget(self.spin_norm_high)
        norm_tooltip = "Intensity percentiles rescaled to 0/1 before segmentation."
        self.spin_norm_low.setToolTip(norm_tooltip)
        self.spin_norm_high.setToolTip(norm_tooltip)
        adv_form.addRow("Norm percentiles:", norm_row)

        self.check_norm3d = QCheckBox("Normalize across the whole Z stack (norm3D)")
        norm3d_row = QHBoxLayout()
        norm3d_row.addWidget(self.check_norm3d)
        norm3d_row.addWidget(HelpButton(
            "Normalize Across Whole Z Stack (norm3D)",
            "On: intensity normalization is computed once for the entire 3D "
            "stack.\n\n"
            "Off: each Z slice is normalized independently -- useful if "
            "brightness drifts a lot between slices.\n\n"
            "Only takes effect in 2D + stitch mode: cellpose always "
            "normalizes the whole stack when 3D segmentation is on."
        ))
        norm3d_row.addStretch()
        self.check_norm3d.setChecked(bool(cfg.get("norm3D", True)))
        adv_form.addRow(norm3d_row)

        self.spin_niter = QSpinBox()
        self.spin_niter.setRange(0, 10000)
        self.spin_niter.setValue(int(cfg.get("niter", 0)))
        adv_form.addRow("niter dynamics:", make_help_row(
            self.spin_niter,
            "niter Dynamics",
            "Number of iterations used to run the flow dynamics.\n\n"
            "0 = automatic, proportional to the diameter. Long, thin objects "
            "may need a higher value, e.g. ~2000."
        ))

        self.spin_flow3d_smooth = QDoubleSpinBox()
        self.spin_flow3d_smooth.setRange(0.0, 100000.0)
        self.spin_flow3d_smooth.setSingleStep(0.5)
        adv_form.addRow("flow3D smooth:", make_help_row(
            self.spin_flow3d_smooth,
            "flow3D Smooth",
            "Standard deviation of a Gaussian filter applied to the 3D flows "
            "before computing dynamics. Increasing it can remove ring "
            "artifacts. 0 disables smoothing.\n\n"
            "Shown in the unit selected above."
        ))

        self.spin_sharpen = QDoubleSpinBox()
        self.spin_sharpen.setRange(0.0, 100000.0)
        adv_form.addRow("Sharpen radius:", make_help_row(
            self.spin_sharpen,
            "Sharpen Radius",
            "Applies a high-pass sharpening filter with this radius before "
            "segmentation. Recommended around 1/4-1/8 of the expected object "
            "diameter; 0 disables it.\n\n"
            "Useful for dim, blurry images. Shown in the unit selected above."
        ))

        self.spin_smooth = QDoubleSpinBox()
        self.spin_smooth.setRange(0.0, 100000.0)
        adv_form.addRow("Smooth radius:", make_help_row(
            self.spin_smooth,
            "Smooth Radius",
            "Applies a low-pass smoothing filter with this radius before "
            "segmentation. Useful for noisy images; 0 disables it.\n\n"
            "Shown in the unit selected above."
        ))

        self.spin_tile_norm = QDoubleSpinBox()
        self.spin_tile_norm.setRange(0.0, 1000000.0)
        adv_form.addRow("Tile norm blocksize:", make_help_row(
            self.spin_tile_norm,
            "Tile Norm Blocksize",
            "Computes normalization in tiles of this size across the image, "
            "rather than once for the whole frame. Brightens dark areas in "
            "unevenly-illuminated images. 0 disables tiled normalization.\n\n"
            "Shown in the unit selected above."
        ))

        self.spin_tile_norm_smooth = QDoubleSpinBox()
        self.spin_tile_norm_smooth.setRange(0.0, 100.0)
        self.spin_tile_norm_smooth.setValue(float(cfg.get("tile_norm_smooth3D", 0.0)))
        adv_form.addRow("Tile norm smooth3D:", make_help_row(
            self.spin_tile_norm_smooth,
            "Tile Norm Smooth3D",
            "Smoothing factor applied across Z when tile-based normalization "
            "(above) is enabled. Only relevant when 'Tile norm blocksize' is "
            "greater than 0."
        ))

        self.spin_max_size_fraction = QDoubleSpinBox()
        self.spin_max_size_fraction.setRange(0.0, 1.0)
        self.spin_max_size_fraction.setSingleStep(0.05)
        self.spin_max_size_fraction.setValue(float(cfg.get("max_size_fraction", 1.0)))
        adv_form.addRow("Max size fraction:", make_help_row(
            self.spin_max_size_fraction,
            "Max Size Fraction",
            "Cellpose deletes masks larger than this fraction of the image "
            "area.\n\n"
            "Cellpose's own default is 0.4, which silently removes large "
            "organoids; BEHAV3D defaults this to 1.0 (keep everything) and "
            "relies on the size filter below instead."
        ))

        self.spin_n_threads = QSpinBox()
        self.spin_n_threads.setRange(0, 256)
        self.spin_n_threads.setValue(int(cfg.get("n_threads", 0)))
        adv_form.addRow("CPU threads (0=all):", make_help_row(
            self.spin_n_threads,
            "CPU Threads",
            "Cap on CPU threads used for mask post-processing and compression. "
            "0 = use every logical core.\n\n"
            "A full Cellpose-SAM run saturates the GPU and every CPU core at "
            "once, which on some laptops draws more power than the machine's "
            "power delivery can sustain, causing an abrupt shutdown mid-run. "
            f"If that happens, try capping this around "
            f"{self._power_safe_preset['n_threads']} threads."
        ))

        self.spin_cooldown = QDoubleSpinBox()
        self.spin_cooldown.setRange(0.0, 120.0)
        self.spin_cooldown.setSingleStep(1.0)
        self.spin_cooldown.setValue(float(cfg.get("cooldown_s", 0.0)))
        adv_form.addRow("Cooldown between frames (s):", make_help_row(
            self.spin_cooldown,
            "Cooldown Between Frames",
            "Idle time inserted after each timepoint, letting the voltage "
            "regulators and battery recover between GPU bursts. 0 = no pause.\n\n"
            "Combine with a lower batch size and a capped CPU-thread count if "
            "the machine powers off part-way through a run; "
            f"{self._power_safe_preset['cooldown_s']:g}s is a reasonable "
            "starting point."
        ))

        set_outer.addWidget(adv_section)
        content_layout.addWidget(set_group)

        # --- Section 5: Size filter + preview ---------------------------
        filt_group = QGroupBox("5. Size Filter (preview before batch)")
        filt_layout = QVBoxLayout()
        filt_group.setLayout(filt_layout)

        prev_row = QHBoxLayout()
        prev_row.addWidget(QLabel("Sample:"))
        self.combo_preview_sample = QComboBox()
        self.combo_preview_sample.addItems(self._sample_names() or ["(load metadata)"])
        saved_preview_sample = str(cfg.get("preview_sample", "") or "")
        if saved_preview_sample:
            idx = self.combo_preview_sample.findText(saved_preview_sample)
            if idx >= 0:
                self.combo_preview_sample.setCurrentIndex(idx)
        prev_row.addWidget(self.combo_preview_sample)
        prev_row.addWidget(QLabel("t:"))
        self.spin_preview_t = QSpinBox()
        self.spin_preview_t.setRange(0, 9999)
        self.spin_preview_t.setValue(int(cfg.get("preview_timepoint", 0)))
        self.spin_preview_t.setMaximumWidth(70)
        prev_row.addWidget(self.spin_preview_t)
        prev_row.addWidget(HelpButton(
            "Preview Sample / Timepoint",
            "The single sample and timepoint that 'Preview segmentation' "
            "below runs on. Pick one that's representative of your data so "
            "the object-size statistics (min/median/max volume, kept/removed "
            "counts) reflect real object/artifact sizes."
        ))
        filt_layout.addLayout(prev_row)

        lbl_units = QLabel(
            "Units follow the toggle in Section 4 (Segmentation Settings) above."
        )
        lbl_units.setWordWrap(True)
        lbl_units.setStyleSheet("color: #999; font-size: 10px; font-style: italic;")
        filt_layout.addWidget(lbl_units)

        size_form = QFormLayout()
        self.spin_size_min = QSpinBox()
        self.spin_size_min.setRange(0, 2_000_000_000)
        self.spin_size_min.setSingleStep(10)
        self.spin_size_min.setToolTip(
            "Minimum object volume to keep; smaller objects are removed. 0 = no bound."
        )
        size_form.addRow("Min size:", self.spin_size_min)

        self.spin_size_max = QSpinBox()
        self.spin_size_max.setRange(0, 2_000_000_000)
        self.spin_size_max.setSingleStep(100)
        self.spin_size_max.setToolTip(
            "Maximum object volume to keep; larger objects are removed. 0 = no bound."
        )
        size_form.addRow("Max size:", self.spin_size_max)
        filt_layout.addLayout(size_form)

        self.lbl_filter_stats = QLabel("Run a preview to see object sizes.")
        self.lbl_filter_stats.setWordWrap(True)
        self.lbl_filter_stats.setStyleSheet("color: #999; font-size: 10px; font-style: italic;")
        filt_layout.addWidget(self.lbl_filter_stats)

        preview_row = QHBoxLayout()
        self.btn_preview = QPushButton("👁 Preview segmentation")
        self.btn_preview.setToolTip(
            "Segments only the sample/timepoint above, with no size "
            "filtering, and shows the result as a napari Labels layer.\n\n"
            "The Min/Max size fields above then re-filter this cached "
            "result instantly — no Cellpose-SAM re-run needed while you tune "
            "the thresholds."
        )
        self.btn_preview.setStyleSheet(
            "QPushButton{color:#1565C0;border:1px solid #90CAF9;"
            "border-radius:3px;padding:4px;}"
            "QPushButton:hover{background:#E3F2FD;}"
            "QPushButton:disabled{color:#aaa;border-color:#ddd;}"
        )
        self.btn_preview.clicked.connect(self._on_preview)
        preview_row.addWidget(self.btn_preview, stretch=1)
        filt_layout.addLayout(preview_row)
        content_layout.addWidget(filt_group)

        # --- Run: a pinned "Apply" panel under the settings (D16) ------------
        # Like the pixel-classifier pages, so Run / Stop and "Follow latest"
        # stay in view while scrolling. Folded, it shows only the Run row; its
        # header says "live preview" while that is ticked.
        self.btn_run = QPushButton("▶  Run Cellpose-SAM")
        self.btn_run.setToolTip(
            "Runs Cellpose-SAM for every sample in the loaded metadata, using "
            "all the settings configured in Sections 1-5 above (they are "
            "saved automatically when you click Run).\n\n"
            "Runs in the background so the rest of the GUI stays usable; "
            "progress is shown in the log below and the shared progress bar."
        )
        self.btn_run.setStyleSheet(
            "QPushButton { background: #28a745; color: white; border-radius: 4px; "
            "padding: 6px; font-weight: bold; font-size: 12px; }"
            "QPushButton:hover { background: #218838; }"
        )

        # +🛒 queue button
        self.btn_queue_cellpose_sam = QPushButton("+🛒")
        self.btn_queue_cellpose_sam.setFixedSize(36, 28)
        self.btn_queue_cellpose_sam.setToolTip("Add Cellpose-SAM Segmentation to Processing Queue")
        self.btn_queue_cellpose_sam.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )
        self.btn_queue_cellpose_sam.setVisible(False)  # shown after metadata loaded
        content_layout.addStretch()

        self.apply_panel = _ActionPanel("Apply", "cellpose_sam_apply")
        rc = _make_run_controls(self, "cellpose_sam", self.btn_run,
                                other_run_buttons=(self.btn_preview,))
        # Connected after the run controls: Qt calls slots in connection order, so
        # during a run RunControls handles the click (Stop) and the slot ignores it.
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.apply_panel.add_row(rc.live_preview_box)
        self.apply_panel.add_row(self.btn_run, self.btn_queue_cellpose_sam, main=True)
        _add_follow_row(self.apply_panel, rc)
        _bind_apply_summary(self.apply_panel, None, None, None, None,
                            live_preview_box=rc.live_preview_box)
        _pin_panels(layout, scroll, self.apply_panel)

        # Register the size/radius fields with the shared unit toggle. This
        # must happen after every widget above is created but before the
        # per-cell-type reload below (which uses set_native/get_native).
        self._unit_mgr.register(self.spin_diameter, "distance", float(cfg.get("diameter", 0.0)))
        self._unit_mgr.register(self.spin_flow3d_smooth, "distance", float(cfg.get("flow3D_smooth", 0.0)))
        self._unit_mgr.register(self.spin_sharpen, "distance", float(cfg.get("sharpen_radius", 0.0)))
        self._unit_mgr.register(self.spin_smooth, "distance", float(cfg.get("smooth_radius", 0.0)))
        self._unit_mgr.register(self.spin_tile_norm, "distance", float(cfg.get("tile_norm_blocksize", 0.0)))
        self._unit_mgr.register(self.spin_size_min, "volume", 0)
        self._unit_mgr.register(self.spin_size_max, "volume", 0)
        self.spin_size_min.valueChanged.connect(self._update_preview_filter)
        self.spin_size_max.valueChanged.connect(self._update_preview_filter)

        self._on_do_3d_toggled(self.check_do_3d.isChecked())
        self._load_size_filter_for_cell_type()
        self.cell_type_combo.currentTextChanged.connect(
            lambda _t: self._load_size_filter_for_cell_type()
        )
        self._refresh_env_status()
        self.channel_panel.refresh()

    # -- environment --------------------------------------------------
    def _refresh_env_status(self, refresh=False):
        from behav3d.preprocessing.segmentation.cpsam_env import cpsam_env_status

        status = cpsam_env_status(self.metadata_loader.behav3d_parameters, refresh=refresh)
        if status["available"]:
            gpus = ", ".join(status.get("gpus") or []) or "no CUDA GPU"
            self.lbl_env_status.setText(
                f"\u2705 Ready \u2014 cellpose {status['cellpose_version']}, "
                f"torch {status.get('torch_version')} ({gpus})"
            )
            self.lbl_env_status.setStyleSheet("color: #7ec699;")
            self.btn_setup_env.setEnabled(False)
            run_ok = True
        else:
            self.lbl_env_status.setText(f"\u26a0\ufe0f {status['error']}")
            self.lbl_env_status.setStyleSheet("color: #e0b070;")
            self.btn_setup_env.setEnabled(True)
            run_ok = False
        rc = getattr(self, "run_controls", None)
        if rc is None or not rc.is_busy():
            # During a run Run reads Stop and Preview is locked (D8): RunControls
            # owns both until the run ends.
            self.btn_run.setEnabled(run_ok)
            self.btn_preview.setEnabled(run_ok)
        return status

    def _on_setup_env(self):
        from behav3d.preprocessing.segmentation.cpsam_env import create_cpsam_env

        if self._bg.is_running():
            self.log("\u26a0\ufe0f An operation is already in progress.")
            return

        self.log("Setting up the Cellpose-SAM environment (this may take a minute)\u2026")

        def _do_setup(progress_cb=None):
            return create_cpsam_env(progress_cb=lambda m: self.log(f"  {m}"))

        self._bg.run(
            fn=_do_setup,
            desc="Setting up Cellpose-SAM\u2026",
            progress_row=self.tab_progress_row,
            buttons=[self.btn_setup_env],
            viewer=self.viewer,
            on_done=lambda _r: (self.log("\u2705 Cellpose-SAM environment ready."),
                                self._refresh_env_status(refresh=True)),
            on_failed=lambda e: (self.log(f"\u274c Setup failed: {e}"),
                                 self._refresh_env_status(refresh=True)),
        )

    # \u2500\u2500 small UI reactions \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _on_do_3d_toggled(self, checked):
        # cellpose ignores flow_threshold entirely when do_3D=True, so showing an
        # editable value there would be misleading.
        self.spin_flow_threshold.setEnabled(not checked)
        self.lbl_flow_threshold.setText(
            "Flow threshold (ignored in 3D):" if checked else "Flow threshold:"
        )
        self.spin_stitch.setEnabled(not checked)
        self.lbl_stitch.setEnabled(not checked)

    def _current_cell_type(self):
        return self.cell_type_combo.currentText()

    def _load_size_filter_for_cell_type(self):
        cfg = self._cfg()
        entry = (cfg.get("size_filter") or {}).get(self._current_cell_type(), {})
        # set_native() blocks signals internally while refreshing the display,
        # so switching cell type does not trigger a redundant re-filter here;
        # _update_preview_filter() is called explicitly below instead.
        self._unit_mgr.set_native(self.spin_size_min, int(entry.get("size_min", 0) or 0))
        self._unit_mgr.set_native(self.spin_size_max, int(entry.get("size_max", 0) or 0))
        self._update_preview_filter()

    # \u2500\u2500 parameter collection \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _collect_sam_params(self):
        # Diameter/sharpen/smooth/tile-norm/flow3D-smooth are registered with
        # the shared unit toggle, so get_native() is used instead of .value()
        # to always return the canonical pixel value the backend expects,
        # regardless of whether px or um is currently displayed.
        diameter = self._unit_mgr.get_native(self.spin_diameter)
        return {
            "diameter": diameter if diameter > 0 else None,
            "flow_threshold": float(self.spin_flow_threshold.value()),
            "cellprob_threshold": float(self.spin_cellprob.value()),
            "niter": int(self.spin_niter.value()),
            "do_3D": bool(self.check_do_3d.isChecked()),
            "stitch_threshold": float(self.spin_stitch.value()),
            "flow3D_smooth": self._unit_mgr.get_native(self.spin_flow3d_smooth),
            "batch_size": int(self.spin_batch_size.value()),
            "max_size_fraction": float(self.spin_max_size_fraction.value()),
            "norm_percentile_low": float(self.spin_norm_low.value()),
            "norm_percentile_high": float(self.spin_norm_high.value()),
            "norm3D": bool(self.check_norm3d.isChecked()),
            "sharpen_radius": self._unit_mgr.get_native(self.spin_sharpen),
            "smooth_radius": self._unit_mgr.get_native(self.spin_smooth),
            "tile_norm_blocksize": self._unit_mgr.get_native(self.spin_tile_norm),
            "tile_norm_smooth3D": float(self.spin_tile_norm_smooth.value()),
            "drop_2d_segments": bool(self.check_drop_2d.isChecked()),
        }

    def showEvent(self, event):
        super().showEvent(event)
        if not any_background_work():  # importing torch beside a job can crash
            self._ensure_torch_devices()

    def _ensure_torch_devices(self):
        """Fill the device combo from a real torch probe, once."""
        if self._torch_devices_loaded:
            return
        self._torch_devices_loaded = True
        try:
            _populate_device_combo(
                self.combo_gpu_device, self._saved_device_pref or "auto"
            )
        except Exception as e:  # pragma: no cover - torch/driver specific
            self.log(f"⚠️ Could not enumerate torch devices: {e}")

    def _selected_device(self):
        if self.btn_force_cpu.isChecked():
            return "cpu"
        return str(self.combo_gpu_device.currentData() or "auto")

    def _persist_params(self):
        cfg = self.metadata_loader.behav3d_parameters.setdefault("cellpose_sam", {})
        cfg.update(self._collect_sam_params())
        cfg["diameter"] = self._unit_mgr.get_native(self.spin_diameter)  # store 0 rather than None
        cfg["model_name"] = self.combo_model.currentText()
        cfg["device"] = str(self.combo_gpu_device.currentData() or "auto")
        cfg["force_cpu"] = bool(self.btn_force_cpu.isChecked())
        cfg["all_cell_types"] = bool(self.check_all_cell_types.isChecked())
        cfg["use_all_timepoints"] = bool(self.check_process_all.isChecked())
        cfg["tp_start"] = int(self.spin_t_start.value())
        cfg["tp_end"] = int(self.spin_t_end.value())
        cfg["preview_sample"] = self.combo_preview_sample.currentText()
        cfg["preview_timepoint"] = int(self.spin_preview_t.value())
        cfg["n_threads"] = int(self.spin_n_threads.value())
        cfg["cooldown_s"] = float(self.spin_cooldown.value())

        # Size filter is per cell type; get_native() returns the canonical
        # voxel count regardless of whether px/um3 is currently displayed.
        size_filter = cfg.setdefault("size_filter", {})
        size_filter[self._current_cell_type()] = {
            "size_min": int(self._unit_mgr.get_native(self.spin_size_min)),
            "size_max": int(self._unit_mgr.get_native(self.spin_size_max)),
        }

        if hasattr(self.metadata_loader, "behav3d_parameters_path"):
            yaml.safe_dump(
                self.metadata_loader.behav3d_parameters,
                self.metadata_loader.behav3d_parameters_path.open("w"),
                sort_keys=False,
            )

    # \u2500\u2500 preview \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _on_preview(self):
        self._ensure_torch_devices()
        from behav3d.preprocessing.segmentation.cellpose_sam_prediction import preview_cellpose_sam
        from behav3d.io.images import load_image

        if self.metadata_loader.metadata is None:
            self.log("\u26a0\ufe0f Cannot preview: no metadata loaded.")
            return
        if self._bg.is_running():
            self.log("\u26a0\ufe0f An operation is already in progress.")
            return

        sample_name = self.combo_preview_sample.currentText()
        if not sample_name or sample_name == "(load metadata)":
            self.log("\u26a0\ufe0f Select a sample first.")
            return

        timepoint = int(self.spin_preview_t.value())

        if self.check_all_cell_types.isChecked():
            cell_types = list(self.all_cell_types)
        else:
            cell_types = [self._current_cell_type()]
        cell_types = [ct for ct in cell_types if ct and ct != "(load metadata)"]
        if not cell_types:
            self.log("\u26a0\ufe0f Select a cell type first.")
            return

        self._persist_params()
        params = self._collect_sam_params()
        device = self._selected_device()
        force_cpu = bool(self.btn_force_cpu.isChecked())
        model_name = self.combo_model.currentText()
        output_dir = self.metadata_loader.output_dir
        metadata = self.metadata_loader.metadata
        behav3d_parameters = self.metadata_loader.behav3d_parameters
        log_bridge = ThreadSafeLogger(self.log)

        def _do_preview(progress_cb=None):
            results = {}
            n_ct = len(cell_types)
            for i, ct in enumerate(cell_types):
                if progress_cb is not None:
                    try:
                        progress_cb(i, n_ct, f"Cellpose-SAM preview: {ct}")
                    except Exception:
                        pass
                results[ct] = preview_cellpose_sam(
                    output_dir=output_dir,
                    metadata=metadata,
                    sample_name=sample_name,
                    cell_type=ct,
                    timepoint=timepoint,
                    model_name=model_name,
                    device=device,
                    force_cpu=force_cpu,
                    sam_params=params,
                    log_callback=log_bridge,
                    config=behav3d_parameters,
                )
            if progress_cb is not None:
                try:
                    progress_cb(n_ct, n_ct, "Cellpose-SAM preview done")
                except Exception:
                    pass
            return results

        def _on_done(results):
            from behav3d.preprocessing.segmentation.size_filter import compute_label_sizes

            # Every layer this preview adds is a plain (Z, Y, X) volume for a
            # single timepoint, so with nothing else in the viewer there is no
            # time slider left to imply "every timepoint got segmented".
            disconnect_all_preview_dims_listeners(self.viewer)
            clear_viewer_layers(self.viewer)
            self._preview_labels = {}
            self._preview_sizes = {}
            self._preview_key = (sample_name, timepoint, tuple(cell_types))

            raw_zarr = Path(output_dir) / "images" / str(sample_name) / f"{sample_name}.zarr"
            # Single eager read of this one timepoint's full (C, Z, Y, X)
            # frame. Preview only ever needs one timepoint \u2014 already bounded,
            # not the "whole dataset in RAM" scenario dask laziness helps
            # with \u2014 so slicing per channel from a dask-backed array here
            # just meant napari re-triggered a separate disk read + auto-
            # contrast compute for every channel layer, which was much
            # slower than reading the frame once and slicing it in memory.
            frame = np.asarray(load_image(raw_zarr)[timepoint])  # (C, Z, Y, X)

            # Show every channel of the raw frame for context, not just the
            # subset fed to the model for a given cell type \u2014 the log line
            # from preview_cellpose_sam() already states which channels were
            # actually used for each cell type's inference.
            channel_colors = ["gray", "cyan", "yellow", "red", "green", "magenta", "blue"]
            for ch_idx in range(frame.shape[0]):
                self.viewer.add_image(
                    frame[ch_idx],
                    name=f"{sample_name} t{timepoint} \u00b7 ch{ch_idx}",
                    colormap=channel_colors[ch_idx % len(channel_colors)],
                    blending="additive",
                )

            for ct, labels in results.items():
                self._preview_labels[ct] = labels
                _lbls, sizes = compute_label_sizes(labels)
                self._preview_sizes[ct] = sizes
                if sizes.size:
                    self.log(
                        f"Preview ({ct}): {sizes.size} objects, volume "
                        f"min={sizes.min()} median={int(np.median(sizes))} max={sizes.max()} voxels."
                    )
                else:
                    self.log(f"Preview ({ct}): no objects found.")
                self._show_preview_labels_layer(ct, labels)

            self._update_preview_filter()

        self._bg.run(
            fn=_do_preview,
            desc=f"Cellpose-SAM preview \u2014 {sample_name} t={timepoint}\u2026",
            progress_row=self.tab_progress_row,
            buttons=[self.btn_preview],
            viewer=self.viewer,
            on_done=_on_done,
            on_failed=lambda e: self.log(f"\u274c Preview failed: {e}"),
        )

    def _show_preview_labels_layer(self, cell_type, data):
        if self._preview_key is None:
            return
        sample_name, timepoint, _cell_types = self._preview_key
        name = f"{sample_name} t{timepoint} \u00b7 {cell_type} \u00b7 preview"
        try:
            if name in self.viewer.layers:
                self.viewer.layers[name].data = data
            else:
                self.viewer.add_labels(data, name=name, opacity=0.7)
        except Exception as exc:  # pragma: no cover - viewer state dependent
            self.log(f"\u26a0\ufe0f Could not show preview layer: {exc}")

    def _update_preview_filter(self):
        """Re-filter the currently-selected cell type's cached preview in
        place. No inference re-run. Other previewed cell types' layers are
        left as-is - the size filter is a per-cell-type setting."""
        cell_type = self._current_cell_type()
        labels = self._preview_labels.get(cell_type)
        sizes = self._preview_sizes.get(cell_type)
        if labels is None or sizes is None:
            return
        from behav3d.preprocessing.segmentation.size_filter import filter_labels_by_size

        # get_native() always returns voxels regardless of the displayed
        # unit, matching how self._preview_sizes (from compute_label_sizes)
        # is measured, so filtering is correct whichever unit is on screen.
        size_min = int(self._unit_mgr.get_native(self.spin_size_min)) or None
        size_max = int(self._unit_mgr.get_native(self.spin_size_max)) or None
        total = int(sizes.size)

        keep = np.ones(total, dtype=bool)
        if size_min:
            keep &= sizes >= size_min
        if size_max:
            keep &= sizes <= size_max
        n_keep = int(keep.sum())

        if total:
            self.lbl_filter_stats.setText(
                f"{cell_type}: {total} objects \u2192 {n_keep} kept ({total - n_keep} removed). "
                f"Volumes: min={sizes.min()} median={int(np.median(sizes))} max={sizes.max()} voxels."
            )
        else:
            self.lbl_filter_stats.setText(f"{cell_type}: no objects in the preview.")

        filtered = filter_labels_by_size(labels, size_min=size_min, size_max=size_max)
        self._show_preview_labels_layer(cell_type, filtered)

    # \u2500\u2500 queue contract \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def validate_for_queue(self):
        """Return (ok, error_msg)."""
        status = cpsam_env_status_safe(self.metadata_loader.behav3d_parameters)
        if not status["available"]:
            return False, f"Cellpose-SAM environment not ready: {status['error']}"
        if not self.check_all_cell_types.isChecked():
            ct = self.cell_type_combo.currentText()
            if not ct or ct == "(load metadata)":
                return False, "No cell type selected."
            cell_types_to_check = [ct]
        elif not self.all_cell_types:
            return False, "No cell types detected in metadata."
        else:
            cell_types_to_check = list(self.all_cell_types)
        for ct in cell_types_to_check:
            if not self.channel_panel.channels_for(ct):
                return False, (
                    f"No channels selected for '{ct}'. Configure it in the "
                    "Channel Selection panel above."
                )
        return True, ""

    def get_queue_params(self):
        """Return the params dict for a queue step."""
        return {
            "cell_type": self.cell_type_combo.currentText(),
            "all_cell_types": bool(self.check_all_cell_types.isChecked()),
            "model_name": self.combo_model.currentText(),
            "device": str(self.combo_gpu_device.currentData() or "auto"),
            "force_cpu": bool(self.btn_force_cpu.isChecked()),
            "n_threads": int(self.spin_n_threads.value()) or None,
            "cooldown_s": float(self.spin_cooldown.value()),
            "live_preview": self.run_controls.live_preview_enabled(),
        }

    def _on_metadata_updated(self, _metadata=None):
        self._detect_cell_types()
        current = self.cell_type_combo.currentText()
        self.cell_type_combo.clear()
        self.cell_type_combo.addItems(self.all_cell_types or ["(load metadata)"])
        idx = self.cell_type_combo.findText(current)
        if idx >= 0:
            self.cell_type_combo.setCurrentIndex(idx)

        current_sample = self.combo_preview_sample.currentText()
        self.combo_preview_sample.clear()
        self.combo_preview_sample.addItems(self._sample_names() or ["(load metadata)"])
        idx = self.combo_preview_sample.findText(current_sample)
        if idx >= 0:
            self.combo_preview_sample.setCurrentIndex(idx)

        # This page is built before metadata is loaded (napari constructs
        # every tab up front), so the unit toggle's resolution check runs
        # against metadata=None at __init__ time and locks itself as invalid.
        # Re-check it now that real metadata may be available.
        self._unit_mgr.refresh(self.metadata_loader.metadata)

        self.channel_panel.refresh()
        self._load_size_filter_for_cell_type()
        self._refresh_env_status()
        self.btn_queue_cellpose_sam.setVisible(True)

    # \u2500\u2500 run \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def _on_run_clicked(self, *_):
        """"▶  Run Cellpose-SAM". During a run the button reads Stop:
        ``run_controls`` (connected first) handles that click."""
        if self.run_controls.is_busy():
            return
        self.run_batch_cellpose_sam(interactive=True, block=False)

    def run_batch_cellpose_sam(self, interactive=True, skip_existing=False,
                               cell_type_override=None, block=True,
                               extra_callbacks=None, plan=None, live_preview=None):
        """Run Cellpose-SAM for the selected cell type (or all of them).

        ``block=True`` (queue) runs synchronously (no live preview, no Stop);
        ``block=False`` (GUI, queue) runs in a background worker with one
        :class:`~behav3d.napari._seg_live_run.LiveRunSession` for all cell
        types: manual-edit warning, unsaved-work question, Run -> Stop, and a
        live preview per (cell type, sample) pass when ``live_preview`` is true
        (``None``: the "Show live preview" box) (D13). ``extra_callbacks`` is
        the queue's chaining hook; a stopped run fires only ``on_stopped``
        (from the session). No finished dialog.
        """
        if interactive and refuse_if_busy(
            self, "starting Cellpose-SAM", bg=self._bg,
            extra_callbacks=extra_callbacks,
        ):
            return
        self._ensure_torch_devices()
        from behav3d.preprocessing.segmentation.cellpose_sam_prediction import (
            run_cellpose_sam_and_sync_metadata,
        )

        if self.metadata_loader.metadata is None:
            self.log("\u26a0\ufe0f Cannot run Cellpose-SAM: No metadata loaded.")
            fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
            return
        rc = getattr(self, "run_controls", None)
        if not block and (self._bg.is_running() or (rc is not None and rc.is_busy())):
            self.log("\u26a0\ufe0f A Cellpose-SAM run is already in progress.")
            fire_extra_callback(extra_callbacks, "on_failed", "already running")
            return

        ok, err = self.validate_for_queue()
        if not ok:
            self.log(f"\u26a0\ufe0f {err}")
            fire_extra_callback(extra_callbacks, "on_failed", err)
            return

        if cell_type_override:
            cell_types = [cell_type_override]
        elif self.check_all_cell_types.isChecked():
            cell_types = list(self.all_cell_types)
        else:
            cell_types = [self.cell_type_combo.currentText()]

        self._persist_params()

        if plan is None:
            items = scan_segmentation_items(
                self.metadata_loader.metadata, Path(self.metadata_loader.output_dir),
                cell_types,
            )
            plan = (
                RunPlan.skip_existing(items) if skip_existing
                else RunPlan.overwrite_all(items)
            )
            if interactive:
                from behav3d.napari._overwrite_prompt import plan_needs_prompt, prompt_run_plan
                if plan_needs_prompt(items):
                    choice, plan = prompt_run_plan(
                        self, "Existing Segmentation Results", items,
                    )
                    if choice == "cancel":
                        self.log("Cellpose-SAM segmentation cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
            if items and not plan.any_work():
                self.log("Cellpose-SAM: everything is already complete — nothing to do.")
                fire_extra_callback(extra_callbacks, "on_done", None)
                return

        if self.check_process_all.isChecked():
            timepoint_range = None
        else:
            t_start = self.spin_t_start.value()
            t_end = self.spin_t_end.value()
            if t_start > t_end:
                self.log("Error: Start timepoint must be <= End timepoint.")
                fire_extra_callback(extra_callbacks, "on_failed", "bad timepoint range")
                return
            timepoint_range = (t_start, t_end)

        # Read every Qt widget here, on the caller thread; the worker closure
        # below runs off-thread and must not touch the GUI.
        params = self._collect_sam_params()
        model_name = self.combo_model.currentText()
        device = self._selected_device()
        force_cpu = bool(self.btn_force_cpu.isChecked())
        size_filters = (self._cfg().get("size_filter") or {})
        n_threads = int(self.spin_n_threads.value()) or None
        cooldown_s = float(self.spin_cooldown.value())

        import threading

        from behav3d.core.live_run import RunOutcome

        # ---- Live run session (asynchronous runs): one for all cell types, in
        # pass order (D13). Manual-edit warning after the outputs prompt, then
        # the unsaved-work question.
        session = None
        if not block:
            session = _new_live_session(
                self, method="Cellpose-SAM", page_key="cellpose_sam",
                interactive=interactive, live_preview=live_preview,
                extra_callbacks=extra_callbacks,
            )
            plan = session.prepare(
                plan, metadata=self.metadata_loader.metadata,
                out_dir=Path(self.metadata_loader.output_dir), cell_types=cell_types,
                run_params={"timepoint_range": timepoint_range, "resume": True},
            )
            if plan is None:
                fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                return

        stop = session.stop if session is not None else None
        # Cell types with work, in run order: their place numbers the passes
        # ("tcell (1/2)"), counted over the whole run, not per backend call.
        work_cell_types = [ct for ct in cell_types if plan.for_cell_type(ct).any_work()]
        events = (_PassNumbering(session.events, work_cell_types)
                  if session is not None else None)
        entered = threading.Event()
        after_failure = {}

        self.log(f"Starting Cellpose-SAM ({model_name}) for: {', '.join(cell_types)}\u2026")
        log_bridge = ThreadSafeLogger(self.log)

        def _save_finished_passes():
            # After a failure the passes finished before it keep their paths (R-22).
            from behav3d.core.metadata import resolve_metadata_csv_path

            md = _with_finished_paths(self.metadata_loader.metadata, session.events)
            csv_path = resolve_metadata_csv_path(self.metadata_loader)
            if csv_path:
                md.to_csv(csv_path, index=False)
            return md

        def _do_run(progress_cb=None):
            entered.set()
            if session is not None:
                progress_cb = session.wrap_progress(progress_cb)
            # Each run_cellpose_sam_and_sync_metadata() call reports its own
            # 0..total_ticks range for just that cell type, which would reset
            # the bar back to 0% every time the next cell type starts. Scale
            # each cell type's fraction into its 1/n_ct slice of a single
            # combined 0..1000 bar so multi-cell-type batches show one
            # continuously advancing progress bar instead of N resets.
            n_ct = len(cell_types)

            def _make_scaled_cb(ct_index):
                def _scaled(current, total, label):
                    if progress_cb is None:
                        return
                    try:
                        frac = (ct_index + (current / total if total > 0 else 0.0)) / n_ct
                        progress_cb(int(frac * 1000), 1000, label)
                    except Exception:
                        pass
                return _scaled

            run_kwargs = {}
            if session is not None:
                run_kwargs = {"events": events, "stop": stop}
            results = []
            try:
                for i, ct in enumerate(cell_types):
                    if stop is not None and stop.is_set():
                        break  # Stop: the next cell types are not started
                    if not plan.for_cell_type(ct).any_work():
                        log_bridge(f"Cellpose-SAM {ct}: already complete — skipping.")
                        continue
                    results.append(run_cellpose_sam_and_sync_metadata(
                        output_dir=self.metadata_loader.output_dir,
                        metadata_loader=self.metadata_loader,
                        label_name=ct,
                        model_name=model_name,
                        timepoint_range=timepoint_range,
                        device=device,
                        force_cpu=force_cpu,
                        sam_params=params,
                        size_filter=size_filters.get(ct),
                        resume=True,
                        n_threads=n_threads,
                        cooldown_s=cooldown_s,
                        plan=plan,
                        progress_cb=_make_scaled_cb(i),
                        log_callback=log_bridge,
                        **run_kwargs,
                    ))
            except Exception:
                if session is not None:
                    try:
                        after_failure["metadata"] = _save_finished_passes()
                    except Exception as e:
                        log_bridge(f"Warning: could not save the finished samples: {e}")
                raise
            if progress_cb is not None and not (stop is not None and stop.is_set()):
                try:
                    progress_cb(1000, 1000, "Cellpose-SAM done")
                except Exception:
                    pass
            merged = {"processed": [], "skipped": []}
            for _md, summary in results:
                merged["processed"].extend(summary["processed"])
                merged["skipped"].extend(summary["skipped"])
            if not results:  # every cell type was already complete (or stopped first)
                return self.metadata_loader.metadata, merged
            return results[-1][0], merged

        def _report_summary(summary):
            n_proc = len(summary["processed"])
            n_skip = len(summary["skipped"])
            if n_skip:
                self.log(f"Cellpose-SAM finished: {n_proc} processed, {n_skip} skipped.")
            else:
                self.log(f"Cellpose-SAM finished: {n_proc} processed.")
            self.log("Metadata updated.")
            _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")

        if block:
            try:
                result = _do_run(progress_cb=None)
                _report_summary(result[1])
                fire_extra_callback(extra_callbacks, "on_done", result)
            except Exception as e:
                traceback.print_exc()
                self.log(f"\u274c Cellpose-SAM error: {e}")
                fire_extra_callback(extra_callbacks, "on_failed", str(e))
                if not interactive:
                    raise
            return

        def _on_done(result):
            outcome = _finish_live_session(self, session)
            if outcome is RunOutcome.STOPPED:
                # Finished passes are saved (each backend call wrote the CSV); the
                # session logged the Stop and told the queue (``on_stopped``).
                _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
                return
            _report_summary(result[1])
            fire_extra_callback(extra_callbacks, "on_done", result)

        def _on_failed(err: str):
            self.log(f"\u274c Cellpose-SAM error: {err}")
            _finish_live_session(self, session, err or "error")
            if after_failure.get("metadata") is not None:
                self.metadata_loader.metadata = after_failure["metadata"]
                _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
            fire_extra_callback(extra_callbacks, "on_failed", err)

        try:
            session.start(self.btn_run)
            self.live_session = session
            self._bg.run(
                fn=_do_run,
                desc=f"Cellpose-SAM \u2014 {', '.join(cell_types)}\u2026",
                progress_row=self.tab_progress_row,
                buttons=[],  # Run -> Stop is managed by run_controls (D4)
                viewer=self.viewer,
                on_done=_on_done,
                on_failed=_on_failed,
            )
        except Exception as e:
            traceback.print_exc()
            self.log(f"\u274c Cellpose-SAM error: {e}")
            if self.live_session is session and not self._bg.is_running():
                _finish_live_session(self, session, str(e) or "error")  # Stop -> Run again
            fire_extra_callback(extra_callbacks, "on_failed", str(e))
            return
        if not (self._bg.is_running() or entered.is_set()):
            # BackgroundOperation's own busy guard refused it: nothing runs.
            _finish_live_session(self, session)
            self.log("\u26a0\ufe0f Cellpose-SAM did not start: another job is running.")
            fire_extra_callback(extra_callbacks, "on_failed", "busy")


def cpsam_env_status_safe(config):
    """``cpsam_env_status`` that never raises, for use in validation paths."""
    try:
        from behav3d.preprocessing.segmentation.cpsam_env import cpsam_env_status
        return cpsam_env_status(config)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "available": False,
            "python": None,
            "cellpose_version": None,
            "error": str(exc) or exc.__class__.__name__,
        }


class ImportWidget(QWidget):
    """Widget to browse-in, convert, and validate pre-existing segmentation
    (and dead-mask) files.

    Shows a per-sample, per-cell-type list of editable path rows (prefilled
    from metadata when a path is already set) with live status/conversion
    actions. Newly browsed/typed paths are staged in the row's own widget —
    metadata.csv is only updated once the corresponding Convert/Save action
    actually runs (or a batch Convert/Save-All).
    """

    def __init__(self, viewer, metadata_loader, log_callback=None,
                 switch_to_data_prep_edit_callback=None):
        super().__init__()
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self.log = log_callback or print
        self._switch_to_data_prep_edit = switch_to_data_prep_edit_callback
        self.organoid_types = []
        self.immune_types = []
        self.other_types = []
        self.all_cell_types = []
        # (sample_name, cell_type) -> {"path_edit", "browse_btn",
        #  "status_container", "status_layout", "last_value", "row_idx"}
        self._rows = {}
        # sample_name -> same widget dict, for the dead-mask row
        self._dead_rows = {}
        self._init_ui()

    # ── helpers ──────────────────────────────────────────────────────────
    def _get_prefix(self, cell_type):
        """Return the metadata column prefix for a cell type."""
        if cell_type in self.organoid_types:
            return "or"
        if cell_type in self.immune_types:
            return "im"
        return "ot"

    def _seg_col(self, cell_type):
        """Full metadata column name for a cell type's segmentation path."""
        return f"{self._get_prefix(cell_type)}_{cell_type}_segments_image_path"

    def _expected_outpath(self, sample_name, cell_type):
        """Where a converted zarr would be saved (matches batch segmentation)."""
        out_dir = Path(self.metadata_loader.output_dir)
        return out_dir / "images" / sample_name / f"{sample_name}_{cell_type}_segments.zarr"

    def _expected_dead_mask_outpath(self, sample_name):
        """Where a converted dead-mask zarr would be saved."""
        out_dir = Path(self.metadata_loader.output_dir)
        return out_dir / "images" / sample_name / f"{sample_name}_mask_dead.zarr"

    def _metadata_csv_path(self):
        path = getattr(self.metadata_loader, "_loaded_csv_path", None)
        if path:
            return path
        return self.metadata_loader.behav3d_parameters.get("paths", {}).get("metadata_csv")

    def _resolve_path(self, path_str):
        """Resolve a path string, trying the metadata CSV directory if not absolute/found."""
        return resolve_external_path(path_str, self._metadata_csv_path())

    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    # ── zarr validation ─────────────────────────────────────────────────
    @staticmethod
    def _check_zarr_structure(path):
        """Check that a .zarr file matches the expected save_as_zarr structure.

        Expected: single root array (no sub-groups), chunks starting with (1, ...).
        Returns (ok: bool, reason: str).
        """
        import zarr
        try:
            store = zarr.storage.LocalStore(str(path))
            root = zarr.open(store, mode="r")
            # Must be an array at root, not a group with children
            if isinstance(root, zarr.Group):
                # Check if group contains a single array
                members = list(root.arrays())
                if len(members) == 0:
                    return False, "Zarr group contains no arrays"
                return False, "Zarr contains sub-groups instead of a root array"
            # root is zarr.Array
            if root.chunks[0] != 1:
                return False, f"First chunk dim is {root.chunks[0]}, expected 1"
            return True, "OK"
        except Exception as e:
            return False, str(e)

    # ── UI ──────────────────────────────────────────────────────────────
    def _init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        if self._switch_to_data_prep_edit is not None:
            add_row = QHBoxLayout()
            btn_add = QPushButton("➕  Add a new sample or cell type…")
            btn_add.setToolTip(
                "Jumps to the Data Preparation tab's Metadata Builder "
                "(already in edit mode) to add samples/cell types that "
                "don't exist in metadata yet."
            )
            btn_add.setStyleSheet(
                "QPushButton{background:#455A64;color:white;padding:6px 12px;"
                "border-radius:3px}"
                "QPushButton:hover{background:#546E7A}"
            )
            btn_add.clicked.connect(self._switch_to_data_prep_edit)
            add_row.addWidget(btn_add)
            add_row.addStretch()
            layout.addLayout(add_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setAlignment(Qt.AlignTop)
        scroll.setWidget(self.scroll_content)
        layout.addWidget(scroll)

        # placeholder
        self.placeholder = QLabel("Load metadata to see segmentation import status.")
        self.placeholder.setStyleSheet("color:#888; font-style:italic; padding:20px;")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.scroll_layout.addWidget(self.placeholder)

    def _on_metadata_updated(self, _metadata=None):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            is_combined_multicolor_celltype,
        )
        md = self.metadata_loader.metadata
        if md is None:
            return
        self.organoid_types = [ct for ct in detect_organoid_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
        self.immune_types = [ct for ct in detect_immune_cell_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
        self.other_types = [ct for ct in detect_other_cell_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
        self.all_cell_types = self.organoid_types + self.immune_types + self.other_types
        # The table checks every sample x cell type's files (exists / opening zarr
        # stores), which is slow on big projects or network drives. Do it only
        # when the page is on screen; otherwise remember to do it on first show.
        if self.isVisible():
            self._table_stale = False
            self._rebuild_table()
        else:
            self._table_stale = True

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_table_stale", False):
            self._table_stale = False
            self._rebuild_table()

    # ── table builder ───────────────────────────────────────────────────
    def _rebuild_table(self):
        """Clear and rebuild the entire status table from metadata."""
        self._rows = {}
        self._dead_rows = {}

        # clear old widgets
        while self.scroll_layout.count():
            item = self.scroll_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        md = self.metadata_loader.metadata
        if md is None or md.empty:
            lbl = QLabel("No metadata loaded.")
            lbl.setStyleSheet("color:#888; font-style:italic; padding:20px;")
            self.scroll_layout.addWidget(lbl)
            return

        for idx, row in md.iterrows():
            sample_name = str(row.get("sample_name", f"Row {idx+1}"))
            self._add_sample_section(sample_name, idx, row)

        # Check if ANY button was added to the scroll layout
        any_fixes_needed = False
        for i in range(self.scroll_layout.count()):
            w = self.scroll_layout.itemAt(i).widget()
            if isinstance(w, QWidget) and w.findChildren(QPushButton):
                any_fixes_needed = True
                break

        if any_fixes_needed:
            # ── global Convert All button ──
            btn_all = QPushButton("⚡  Convert / Save All Samples")
            btn_all.setStyleSheet(
                "QPushButton{background:#1565C0;color:white;padding:8px 16px;"
                "border-radius:4px;font-weight:bold;font-size:13px}"
                "QPushButton:hover{background:#1976D2}"
            )
            btn_all.clicked.connect(self._convert_all)
            self.scroll_layout.addWidget(btn_all)
        else:
            # All correct -> Show success message
            success_msg = QLabel("✨ All available segmentation files are in the correct format.")
            success_msg.setWordWrap(True)
            success_msg.setAlignment(Qt.AlignCenter)
            success_msg.setStyleSheet("color:#2E7D32; background:#E8F5E9; padding:12px; border-radius:8px; margin:5px; border:1px solid #C8E6C9; font-weight:bold;")
            self.scroll_layout.addWidget(success_msg)

        # ── Save-timing note (ALWAYS visible at the bottom) ──
        instr = QLabel(
            "Paths typed or browsed above are only written to metadata.csv "
            "once you click Convert/Save for that row (or Convert/Save All)."
        )
        instr.setWordWrap(True)
        instr.setAlignment(Qt.AlignCenter)
        instr.setStyleSheet("color:#555; background:#f9f9f9; padding:15px; border-radius:8px; margin:10px; border:1px solid #ddd;")
        self.scroll_layout.addWidget(instr)

        self.scroll_layout.addStretch()

    def _add_sample_section(self, sample_name, row_idx, row):
        """Add a grouped section for one sample: one editable row per cell
        type, plus a dead-mask row when applicable."""
        from behav3d.core.metadata import has_dead_channel

        header = QLabel(f"📁  {sample_name}")
        header.setStyleSheet("font-weight:bold; font-size:13px; padding:6px 0 2px 0;")
        self.scroll_layout.addWidget(header)

        for ct in self.all_cell_types:
            self._add_cell_type_row(sample_name, row_idx, row, ct)

        md = self.metadata_loader.metadata
        if has_dead_channel(md):
            self._add_dead_mask_row(sample_name, row_idx, row)

        # Check if any "action" buttons were added for this sample
        fixes_needed = False
        found_header = False
        for i in range(self.scroll_layout.count()):
            w = self.scroll_layout.itemAt(i).widget()
            if not found_header:
                if w is header:
                    found_header = True
                continue
            if isinstance(w, QWidget) and w.findChildren(QPushButton):
                fixes_needed = True
                break

        if fixes_needed:
            btn = QPushButton(f"⚡  Convert / Save all for {sample_name}")
            btn.setStyleSheet(
                "QPushButton{background:#2E7D32;color:white;padding:5px 12px;"
                "border-radius:3px;font-size:12px}"
                "QPushButton:hover{background:#388E3C}"
            )
            btn.clicked.connect(
                lambda _checked=False, s=sample_name, r=row_idx: self._convert_sample(s, r)
            )
            wrap = QWidget()
            wrap_lay = QHBoxLayout(wrap)
            wrap_lay.setContentsMargins(16, 2, 4, 6)
            wrap_lay.addWidget(btn)
            wrap_lay.addStretch()
            self.scroll_layout.addWidget(wrap)

        # separator
        sep = QWidget()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background:#ddd;")
        self.scroll_layout.addWidget(sep)

    def _add_cell_type_row(self, sample_name, row_idx, row, cell_type):
        """Build+register one editable segmentation-path row for one
        (sample, cell_type) pair."""
        col = self._seg_col(cell_type)
        raw_val = row.get(col) if col in row.index else None
        has_value = raw_val is not None and pd.notna(raw_val) and str(raw_val).strip() not in ("", "nan")
        initial_value = str(raw_val).strip().strip('"').strip("'") if has_value else ""

        row_widget, path_edit, browse_btn, status_layout = self._build_path_row(f"{cell_type}:", initial_value)

        key = (sample_name, cell_type)
        self._rows[key] = {
            "path_edit": path_edit,
            "browse_btn": browse_btn,
            "status_layout": status_layout,
            "last_value": initial_value,
            "row_idx": row_idx,
        }
        path_edit.editingFinished.connect(partial(self._on_row_path_edited, sample_name, cell_type))
        browse_btn.clicked.connect(partial(self._on_browse_clicked, sample_name, cell_type))

        self.scroll_layout.addWidget(row_widget)
        self._refresh_row_status(sample_name, cell_type)

    def _add_dead_mask_row(self, sample_name, row_idx, row):
        """Build+register one editable dead-mask-path row for one sample."""
        col = "dead_mask_path"
        raw_val = row.get(col) if col in row.index else None
        has_value = raw_val is not None and pd.notna(raw_val) and str(raw_val).strip() not in ("", "nan")
        initial_value = str(raw_val).strip().strip('"').strip("'") if has_value else ""

        row_widget, path_edit, browse_btn, status_layout = self._build_path_row("dead mask:", initial_value)

        self._dead_rows[sample_name] = {
            "path_edit": path_edit,
            "browse_btn": browse_btn,
            "status_layout": status_layout,
            "last_value": initial_value,
            "row_idx": row_idx,
        }
        path_edit.editingFinished.connect(partial(self._on_dead_mask_path_edited, sample_name))
        browse_btn.clicked.connect(partial(self._on_dead_mask_browse_clicked, sample_name))

        self.scroll_layout.addWidget(row_widget)
        self._refresh_dead_mask_status(sample_name)

    @staticmethod
    def _build_path_row(label_text, initial_value):
        """Build the shared visual shape of an editable path row (label,
        path field, Browse button, status container) without wiring any
        signals or registering it anywhere — callers do that."""
        row_widget = QWidget()
        row_lay = QHBoxLayout(row_widget)
        row_lay.setContentsMargins(16, 2, 4, 2)

        lbl = QLabel(label_text)
        lbl.setFixedWidth(120)
        row_lay.addWidget(lbl)

        path_edit = QLineEdit(initial_value)
        path_edit.setPlaceholderText("Path to .tif/.tiff file or .zarr directory")
        path_edit.setMinimumWidth(220)
        row_lay.addWidget(path_edit, stretch=1)

        browse_btn = QPushButton("Browse…")
        row_lay.addWidget(browse_btn)

        status_container = QWidget()
        status_layout = QHBoxLayout(status_container)
        status_layout.setContentsMargins(8, 0, 0, 0)
        row_lay.addWidget(status_container)
        row_lay.addStretch()

        return row_widget, path_edit, browse_btn, status_layout

    # ── live status refresh (reads from the widget, not metadata) ───────
    def _refresh_row_status(self, sample_name, cell_type):
        info = self._rows.get((sample_name, cell_type))
        if info is None:
            return
        self._clear_layout(info["status_layout"])

        path_str = info["path_edit"].text().strip().strip('"').strip("'")
        row_idx = info["row_idx"]

        if not path_str:
            status = QLabel("No segmentation available")
            status.setStyleSheet("color:#999; font-style:italic;")
            info["status_layout"].addWidget(status)
            return

        file_path = self._resolve_path(path_str)
        if file_path is None or not file_path.exists():
            status = QLabel("⚠️  File not found")
            status.setToolTip(str(file_path))
            status.setStyleSheet("color:#E65100;")
            info["status_layout"].addWidget(status)
            return

        if file_path.suffix == ".zarr" or file_path.is_dir():
            ok, reason = self._check_zarr_structure(file_path)
            if not ok:
                btn = QPushButton("🔄  Fix zarr format")
                btn.setToolTip(f"Issue: {reason}")
                btn.setStyleSheet(
                    "QPushButton{background:#F57C00;color:white;padding:4px 10px;"
                    "border-radius:3px}"
                    "QPushButton:hover{background:#FB8C00}"
                )
                btn.clicked.connect(
                    lambda _checked=False, s=sample_name, c=cell_type, r=row_idx: self._convert_single(s, c, r)
                )
                info["status_layout"].addWidget(btn)
                return

            # --- Dimension check against the sample's raw image ---
            dims_match = True
            try:
                md = self.metadata_loader.metadata
                raw_path_str = md.at[row_idx, "raw_image_path"] if "raw_image_path" in md.columns else ""
                raw_path = Path(str(raw_path_str)) if raw_path_str else None
                if raw_path is not None and raw_path.exists():
                    import zarr
                    raw_store = zarr.open(str(raw_path), mode='r')
                    seg_store = zarr.open(str(file_path), mode='r')
                    raw_shape = raw_store.shape
                    seg_shape = seg_store.shape
                    if len(seg_shape) < 3 or raw_shape[-3:] != seg_shape[-3:]:
                        dims_match = False
                        reason = f"Spatial mismatch: Raw {raw_shape[-3:]} vs Seg {seg_shape[-3:]}"
                    elif raw_shape[0] != seg_shape[0]:
                        dims_match = False
                        reason = f"Time mismatch: Raw {raw_shape[0]}T vs Seg {seg_shape[0]}T"
            except Exception:
                pass

            if not dims_match:
                status = QLabel("⚠️  Dimension mismatch")
                status.setToolTip(reason)
                status.setStyleSheet("color:#E65100; font-weight:bold;")
                info["status_layout"].addWidget(status)
            elif str(file_path) == info["last_value"]:
                status = QLabel("✅  Ready for tracking")
                status.setStyleSheet("color:#2E7D32; font-weight:bold;")
                info["status_layout"].addWidget(status)
            else:
                # Already a valid zarr, just not yet persisted to metadata.
                btn = QPushButton("💾  Save path to metadata")
                btn.setStyleSheet(
                    "QPushButton{background:#2E7D32;color:white;padding:4px 10px;"
                    "border-radius:3px}"
                    "QPushButton:hover{background:#388E3C}"
                )
                btn.clicked.connect(
                    lambda _checked=False, s=sample_name, c=cell_type, r=row_idx: self._convert_single(s, c, r)
                )
                info["status_layout"].addWidget(btn)

        elif file_path.suffix.lower() in (".tif", ".tiff"):
            btn = QPushButton("🔄  Convert TIFF → zarr")
            btn.setStyleSheet(
                "QPushButton{background:#1565C0;color:white;padding:4px 10px;"
                "border-radius:3px}"
                "QPushButton:hover{background:#1976D2}"
            )
            btn.clicked.connect(
                lambda _checked=False, s=sample_name, c=cell_type, r=row_idx: self._convert_single(s, c, r)
            )
            info["status_layout"].addWidget(btn)
        else:
            status = QLabel(f"⚠️  Format not supported ({file_path.suffix})")
            status.setStyleSheet("color:#E65100;")
            info["status_layout"].addWidget(status)

    def _refresh_dead_mask_status(self, sample_name):
        info = self._dead_rows.get(sample_name)
        if info is None:
            return
        self._clear_layout(info["status_layout"])

        path_str = info["path_edit"].text().strip().strip('"').strip("'")
        row_idx = info["row_idx"]

        if not path_str:
            status = QLabel("No dead mask available")
            status.setStyleSheet("color:#999; font-style:italic;")
            info["status_layout"].addWidget(status)
            return

        file_path = self._resolve_path(path_str)
        if file_path is None or not file_path.exists():
            status = QLabel("⚠️  File not found")
            status.setToolTip(str(file_path))
            status.setStyleSheet("color:#E65100;")
            info["status_layout"].addWidget(status)
            return

        if file_path.suffix == ".zarr" or file_path.is_dir():
            ok, reason = self._check_zarr_structure(file_path)
            if not ok:
                btn = QPushButton("🔄  Fix zarr format")
                btn.setToolTip(f"Issue: {reason}")
                btn.setStyleSheet(
                    "QPushButton{background:#F57C00;color:white;padding:4px 10px;"
                    "border-radius:3px}"
                    "QPushButton:hover{background:#FB8C00}"
                )
                btn.clicked.connect(
                    lambda _checked=False, s=sample_name, r=row_idx: self._convert_dead_mask(s, r)
                )
                info["status_layout"].addWidget(btn)
            elif str(file_path) == info["last_value"]:
                status = QLabel("✅  Ready")
                status.setStyleSheet("color:#2E7D32; font-weight:bold;")
                info["status_layout"].addWidget(status)
            else:
                btn = QPushButton("💾  Save path to metadata")
                btn.setStyleSheet(
                    "QPushButton{background:#2E7D32;color:white;padding:4px 10px;"
                    "border-radius:3px}"
                    "QPushButton:hover{background:#388E3C}"
                )
                btn.clicked.connect(
                    lambda _checked=False, s=sample_name, r=row_idx: self._convert_dead_mask(s, r)
                )
                info["status_layout"].addWidget(btn)
        elif file_path.suffix.lower() in (".tif", ".tiff"):
            btn = QPushButton("🔄  Convert TIFF → zarr")
            btn.setStyleSheet(
                "QPushButton{background:#1565C0;color:white;padding:4px 10px;"
                "border-radius:3px}"
                "QPushButton:hover{background:#1976D2}"
            )
            btn.clicked.connect(
                lambda _checked=False, s=sample_name, r=row_idx: self._convert_dead_mask(s, r)
            )
            info["status_layout"].addWidget(btn)
        else:
            status = QLabel(f"⚠️  Format not supported ({file_path.suffix})")
            status.setStyleSheet("color:#E65100;")
            info["status_layout"].addWidget(status)

    # ── path-field change handlers ───────────────────────────────────────
    def _on_browse_clicked(self, sample_name, cell_type):
        info = self._rows.get((sample_name, cell_type))
        if info is None:
            return
        new_path = browse_file_or_zarr(
            self, f"Select {cell_type} segmentation for {sample_name}",
            "Image files (*.tif *.tiff *.zarr);; All Files (*)",
            allow_zarr=True,
        )
        if not new_path:
            return
        self._maybe_accept_new_value(
            info, new_path,
            label=f"{cell_type} / {sample_name}",
            on_accept=lambda: self._refresh_row_status(sample_name, cell_type),
        )

    def _on_row_path_edited(self, sample_name, cell_type):
        info = self._rows.get((sample_name, cell_type))
        if info is None:
            return
        new_value = info["path_edit"].text().strip()
        self._maybe_accept_new_value(
            info, new_value,
            label=f"{cell_type} / {sample_name}",
            on_accept=lambda: self._refresh_row_status(sample_name, cell_type),
            already_in_field=True,
        )

    def _on_dead_mask_browse_clicked(self, sample_name):
        info = self._dead_rows.get(sample_name)
        if info is None:
            return
        new_path = browse_file_or_zarr(
            self, f"Select dead mask for {sample_name}",
            "Image files (*.tif *.tiff *.zarr);; All Files (*)",
            allow_zarr=True,
        )
        if not new_path:
            return
        self._maybe_accept_new_value(
            info, new_path,
            label=f"dead mask / {sample_name}",
            on_accept=lambda: self._refresh_dead_mask_status(sample_name),
        )

    def _on_dead_mask_path_edited(self, sample_name):
        info = self._dead_rows.get(sample_name)
        if info is None:
            return
        new_value = info["path_edit"].text().strip()
        self._maybe_accept_new_value(
            info, new_value,
            label=f"dead mask / {sample_name}",
            on_accept=lambda: self._refresh_dead_mask_status(sample_name),
            already_in_field=True,
        )

    def _maybe_accept_new_value(self, info, new_value, *, label, on_accept, already_in_field=False):
        """Shared change-acceptance logic for both cell-type and dead-mask
        rows: confirms overwriting an already-set metadata value, then
        (re)writes the field and refreshes that row's status."""
        new_value = str(new_value).strip()
        old_value = info["last_value"]

        if new_value != old_value and old_value:
            res = QMessageBox.question(
                self, "Replace existing path?",
                f"This will replace the existing path for {label}:\n{old_value}\n→\n{new_value}\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if res != QMessageBox.Yes:
                info["path_edit"].blockSignals(True)
                info["path_edit"].setText(old_value)
                info["path_edit"].blockSignals(False)
                return

        if not already_in_field:
            info["path_edit"].blockSignals(True)
            info["path_edit"].setText(new_value)
            info["path_edit"].blockSignals(False)

        on_accept()

    # ── conversion logic ────────────────────────────────────────────────
    def _row_action(self, info, col, dest_path, row_idx, *, save_metadata, refresh_ui, label):
        """Shared conversion engine for one row (cell-type or dead-mask):
        saves an already-valid zarr path as-is, repairs a malformed zarr, or
        converts a TIFF (with axis-order confirmation) — then writes the
        result into metadata. Returns True if metadata changed."""
        path_str = info["path_edit"].text().strip().strip('"').strip("'")
        if not path_str:
            return False
        src = self._resolve_path(path_str)
        if src is None or not src.exists():
            return False

        md = self.metadata_loader.metadata

        if src.suffix == ".zarr" or src.is_dir():
            ok, _ = self._check_zarr_structure(src)
            if ok:
                if str(src) == info["last_value"]:
                    return False  # already saved, nothing to do
                if col not in md.columns:
                    md[col] = pd.NA
                md[col] = md[col].astype("object")
                md.at[row_idx, col] = str(src)
                info["last_value"] = str(src)
                self.log(f"  {col} for {label} -> {src}")
                if save_metadata:
                    self._save_metadata(refresh_ui=refresh_ui)
                return True

            # bad zarr structure -> repair via raw save_as_zarr (unchanged behavior)
            if dest_path.exists():
                res = QMessageBox.question(
                    self, "Overwrite?",
                    f"There is a pre-existing file:\n{dest_path}\n\nDo you want to overwrite it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if res != QMessageBox.Yes:
                    self.log(f"Skipped {label} (user declined overwrite)")
                    return False
            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                self.log(f"Repairing zarr format: {src.name} → {dest_path.name} ...")
                img = load_image(src)
                if dest_path.exists():
                    shutil.rmtree(dest_path)
                save_as_zarr(img, dest_path)
            except Exception as e:
                traceback.print_exc()
                self.log(f"❌  Error repairing {label}: {e}")
                if refresh_ui:
                    QMessageBox.warning(self, "Conversion Error", str(e))
                return False

        elif src.suffix.lower() in (".tif", ".tiff"):
            if dest_path.exists():
                res = QMessageBox.question(
                    self, "Overwrite?",
                    f"There is a pre-existing file:\n{dest_path}\n\nDo you want to overwrite it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if res != QMessageBox.Yes:
                    self.log(f"Skipped {label} (user declined overwrite)")
                    return False
            axis_order = prompt_axis_order(self, src, log=self.log)
            if axis_order is None:
                self.log(f"Cancelled: no axis order selected for {label}")
                return False
            try:
                self.log(f"Converting {src.name} → {dest_path.name} ...")
                convert_label_file_to_zarr(path=src, outpath=dest_path, axis_order=axis_order, overwrite=True)
            except Exception as e:
                traceback.print_exc()
                self.log(f"❌  Error converting {label}: {e}")
                if refresh_ui:
                    QMessageBox.warning(self, "Conversion Error", str(e))
                return False
        else:
            self.log(f"⚠️  Unsupported format for {label}: {src.suffix}")
            return False

        self.log(f"✅  Saved: {dest_path}")
        if col not in md.columns:
            md[col] = pd.NA
        md[col] = md[col].astype("object")
        md.at[row_idx, col] = str(dest_path)
        info["last_value"] = str(dest_path)
        if save_metadata:
            self._save_metadata(refresh_ui=refresh_ui)
        return True

    def _convert_single(self, sample_name, cell_type, row_idx, *, save_metadata=True, refresh_ui=True):
        """Convert/save one cell type's segmentation row for one sample."""
        info = self._rows.get((sample_name, cell_type))
        if info is None:
            return False
        dest = self._expected_outpath(sample_name, cell_type)
        col = self._seg_col(cell_type)
        return self._row_action(
            info, col, dest, row_idx,
            save_metadata=save_metadata, refresh_ui=refresh_ui,
            label=f"{cell_type} / {sample_name}",
        )

    def _convert_dead_mask(self, sample_name, row_idx, *, save_metadata=True, refresh_ui=True):
        """Convert/save the dead-mask row for one sample."""
        info = self._dead_rows.get(sample_name)
        if info is None:
            return False
        dest = self._expected_dead_mask_outpath(sample_name)
        return self._row_action(
            info, "dead_mask_path", dest, row_idx,
            save_metadata=save_metadata, refresh_ui=refresh_ui,
            label=f"dead mask / {sample_name}",
        )

    def _convert_sample(self, sample_name, row_idx, *, save_metadata=True, refresh_ui=True):
        """Convert/save all actionable rows (cell types + dead mask) for one sample."""
        converted_any = False

        for ct in self.all_cell_types:
            if (sample_name, ct) in self._rows:
                # refresh_ui=False to avoid rebuilding the table mid-loop, which crashes.
                if self._convert_single(sample_name, ct, row_idx, save_metadata=False, refresh_ui=False):
                    converted_any = True

        if sample_name in self._dead_rows:
            if self._convert_dead_mask(sample_name, row_idx, save_metadata=False, refresh_ui=False):
                converted_any = True

        if converted_any:
            if save_metadata:
                self._save_metadata(refresh_ui=refresh_ui)
        elif refresh_ui:
            self.log(f"No conversions needed for {sample_name}")

        return converted_any

    def _convert_all(self):
        """Convert/save all actionable rows across all samples."""
        md = self.metadata_loader.metadata
        if md is None:
            return

        converted_any = False
        for idx, row in md.iterrows():
            sample_name = str(row.get("sample_name", f"Row {idx+1}"))
            # refresh_ui=False to avoid crash
            if self._convert_sample(sample_name, idx, save_metadata=False, refresh_ui=False):
                converted_any = True

        if converted_any:
            self._save_metadata(refresh_ui=True)
        else:
            self.log("No conversions needed.")

    def _save_metadata(self, show_popup=True, refresh_ui=True):
        """Save metadata CSV to disk and show info popup."""
        md = self.metadata_loader.metadata
        csv_path = self.metadata_loader.behav3d_parameters.get("paths", {}).get("metadata_csv", "")
        if not csv_path:
            self.log("⚠️  Cannot save metadata: CSV path unknown")
            return
        md.to_csv(csv_path, index=False)
        self.log(f"Metadata updated: {csv_path}")
        if show_popup:
            QMessageBox.information(self, "Metadata Updated",
                                    f"The metadata CSV has been updated:\n{csv_path}")
        if refresh_ui:
            self._rebuild_table()
            # Only on the final (UI-refreshing) save — the per-row calls made
            # while converting a whole batch would otherwise re-read the CSV
            # and rebuild every tab once per row.
            _notify_metadata_refresh(
                self.metadata_loader, self.log, "segmentation import"
            )


# ═══════════════════════════════════════════════════════════════════════════
# APOC Segmentation Widget — GPU-accelerated pixel classification
# ═══════════════════════════════════════════════════════════════════════════
class APOCWidget(QWidget):
    """APOC (GPU) segmentation page with embedded training and batch inference.

    All training UI (per-cell-type tabs, strategy combo, instance controls,
    per-tab strategy combos) is provided natively by
    :class:`behav3d.preprocessing.segmentation.apoc_train.APOCTrainingWidget`
    through its ``per_cell_type_strategy=True`` / ``instance_controls_mode="inline"``
    constructor flags. The plugin only wires GPU/device selection, batch run
    options, queueing, and metadata interactions on top of that widget.
    """

    # The training widget exposes its canonical list as ``APOCTrainingWidget.STRATEGIES``
    # plus the ``ADVANCED_STRATEGY`` constant. We compose both here for convenience
    # so other modules (e.g. queue helpers) keep working unchanged.
    @classmethod
    def all_strategies(cls):
        from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget as _ATW
        return list(_ATW.STRATEGIES) + [_ATW.ADVANCED_STRATEGY]

    @classmethod
    def per_tab_strategies(cls):
        from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget as _ATW
        return list(_ATW.STRATEGIES)

    def __init__(
        self,
        viewer,
        metadata_loader,
        log_callback=None,
        parent=None,
        switch_to_visualization_callback=None,
        tab_progress_row=None,
    ):
        super().__init__(parent)
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self.log = log_callback or print
        self._switch_to_visualization = switch_to_visualization_callback
        self._training_widget = None
        self._is_session_active = False
        self._organoid_types = []          # set when metadata loaded
        self.all_cell_types = []           # set when metadata loaded
        self._unify_organoids = False      # state of the unified-organoid checkbox
        self._syncing_organoids = False    # recursion guard for continuous organoid sync
        # Background-execution infrastructure (shared progress row owned
        # by the parent SegmentationTab).
        self.tab_progress_row = tab_progress_row
        self._bg = BackgroundOperation(self)
        # Reads a saved training import on a worker (see _restore_import_on_session_load).
        self._restore_bg = BackgroundOperation(self, silent=True, notify=True)
        self._init_ui()

    def _init_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # ── Info banner ─────────────────────────────────────────
        info = QLabel(
            "<b>APOC GPU Segmentation</b><br>"
            "Uses <tt>apoc</tt> + <tt>pyclesperanto</tt> for GPU-accelerated<br>"
            "pixel classification and instance segmentation."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #888; font-size: 11px; padding: 4px 0 6px 0;")
        layout.addWidget(info)

        pc = _cfg_get(self.metadata_loader.behav3d_parameters, "pixel_classifier", {}) or {}

        # List the GPUs, best first, and restore the last saved choice. The CPU
        # is only reachable through the "Force CPU-only" checkbox below.
        self._apoc_gpu_devices = self._discover_apoc_gpu_devices()

        gpu_row = QHBoxLayout()
        gpu_row.addWidget(QLabel("GPU Device:"))
        self.combo_gpu_device = QComboBox()
        self.combo_gpu_device.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        if self._apoc_gpu_devices:
            self.combo_gpu_device.addItems(self._apoc_gpu_devices)
            saved_gpu = str(pc.get("gpu_device_name", "")).strip()
            if saved_gpu and saved_gpu in self._apoc_gpu_devices:
                self.combo_gpu_device.setCurrentText(saved_gpu)
        else:
            self.combo_gpu_device.addItem("No GPU detected")
            self.combo_gpu_device.setEnabled(False)
        gpu_row.addWidget(self.combo_gpu_device, stretch=1)
        gpu_row.addStretch()
        layout.addLayout(gpu_row)

        force_cpu_row = QHBoxLayout()
        self.btn_force_cpu = QCheckBox("Force CPU-only processing")
        self.btn_force_cpu.setToolTip("Override GPU selection and run pyclesperanto on the CPU")
        # Without a GPU the CPU is the only option: tick the box and lock it.
        is_force_cpu = bool(pc.get("force_cpu", False)) or not self._apoc_gpu_devices
        self.btn_force_cpu.setChecked(is_force_cpu)
        self.btn_force_cpu.setEnabled(bool(self._apoc_gpu_devices))
        if is_force_cpu:
            self.combo_gpu_device.setEnabled(False)
        force_cpu_row.addWidget(self.btn_force_cpu)
        force_cpu_row.addWidget(HelpButton(
            "Force CPU-only Processing",
            "Run the pixel classifier on the CPU instead of the GPU. Use this if "
            "GPU processing is unstable. It is ticked automatically when no GPU is "
            "detected.\n"
            "\n"
            "It needs an OpenCL CPU runtime (e.g. Intel CPU Runtime for OpenCL); "
            "without it the setting may have no effect."
        ))
        force_cpu_row.addStretch()
        layout.addLayout(force_cpu_row)

        self.lbl_no_gpu = QLabel("⚠️ No GPU detected: APOC runs on the CPU, which is slower.")
        self.lbl_no_gpu.setWordWrap(True)
        self.lbl_no_gpu.setStyleSheet("color: #ffa500; font-size: 11px;")
        self.lbl_no_gpu.setVisible(not self._apoc_gpu_devices)
        layout.addWidget(self.lbl_no_gpu)

        # ── Training section (embedded APOCTrainingWidget) ──────
        self.training_group = QGroupBox("🎯 APOC Classifier Training")
        self.training_layout = QVBoxLayout(self.training_group)
        self.training_layout.setContentsMargins(4, 4, 4, 4)

        train_ctrl_lay = QHBoxLayout()
        train_ctrl_lay.addWidget(QLabel("Examples/sample:"))
        self.spin_examples = QSpinBox()
        self.spin_examples.setValue(int(pc.get("examples_per_sample", 3)))
        self.spin_examples.setRange(1, 10)
        self.spin_examples.setMaximumWidth(70)
        train_ctrl_lay.addWidget(self.spin_examples)
        
        self.btn_load_training = QPushButton("Generate Training Data")
        self.btn_load_training.setToolTip("Clears viewer and loads selected timepoints for labeling")
        self.btn_load_training.setStyleSheet("background-color: #007bff; color: white; font-weight: bold; border-radius: 4px; padding: 6px;")
        self.btn_load_training.clicked.connect(lambda _: self._on_load_training_clicked(interactive=True))
        train_ctrl_lay.addStretch()
        self.training_layout.addLayout(train_ctrl_lay)
        # On its own line so the page fits a narrow dock.
        self.training_layout.addWidget(self.btn_load_training)

        # ── Import Training Data row ──────────────────────────────────
        import_ctrl_lay = QHBoxLayout()
        self.btn_import_training = QPushButton("Import Training Data")
        self.btn_import_training.setToolTip(
            "Select a training bundle (.zip from 'Export Training Bundle…') or a\n"
            "training_metadata.yml from a previous BEHAV3D experiment.\n"
            "Features and sigma values will be locked to match the imported classifier."
        )
        self.btn_import_training.setStyleSheet(
            "background-color: #6f42c1; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 6px;"
        )
        self.btn_import_training.clicked.connect(self._on_import_training_data_clicked)
        self.btn_import_training.setEnabled(False)   # enabled once metadata is loaded
        self.btn_import_training.setVisible(False)   # hidden until training data is generated
        import_ctrl_lay.addWidget(self.btn_import_training)
        self._btn_import_help = HelpButton(
            "Import Training Data",
            "Reuse labelled training data from a previous BEHAV3D experiment (a .zip "
            "training bundle or a training_metadata.yml file).\n"
            "\n"
            "The feature settings are locked to match the imported data.\n"
            "\n"
            "This only adds labels. First click 'Generate Training Data' and paint a "
            "few labels for each cell type; the imported labels are added when you "
            "click Train."
        )
        self._btn_import_help.setToolTip(
            "Requires: a training bundle (.zip) or training_metadata.yml from a previous BEHAV3D experiment.\n"
            "Locks features and sigma values to match the imported classifier — because the "
            "classifier was trained on those exact features and cannot be used with different ones.\n"
            "Note: click 'Generate Training Data' first and still paint a few labels per cell type — "
            "imported pixels are added to them at training time."
        )
        self._btn_import_help.setVisible(False)
        import_ctrl_lay.addWidget(self._btn_import_help)
        import_ctrl_lay.addStretch()
        self.training_layout.addLayout(import_ctrl_lay)

        # ── Imported data info panel (hidden until import is applied) ─
        self.import_info_group = QGroupBox("📦 Imported Training Data")
        self.import_info_group.setVisible(False)
        import_info_lay = QVBoxLayout(self.import_info_group)
        import_info_lay.setContentsMargins(6, 6, 6, 6)
        import_info_lay.setSpacing(4)

        self.import_source_label = QLabel("")
        self.import_source_label.setWordWrap(True)
        self.import_source_label.setStyleSheet("color: #666; font-size: 10px;")
        import_info_lay.addWidget(self.import_source_label)

        self.import_details_label = QLabel("")
        self.import_details_label.setWordWrap(True)
        self.import_details_label.setStyleSheet(
            "color: #444; font-size: 10px; font-family: monospace;"
        )
        import_info_lay.addWidget(self.import_details_label)

        btn_clear_import = QPushButton("Clear Import")
        btn_clear_import.setToolTip("Remove the imported training data and unlock feature controls.")
        btn_clear_import.clicked.connect(self._on_clear_import_clicked)
        import_info_lay.addWidget(btn_clear_import)

        self.training_layout.addWidget(self.import_info_group)

        # ── Export Training Bundle button ─────────────────────────────
        self.btn_export_bundle = QPushButton("Export Training Bundle…")
        self.btn_export_bundle.setToolTip(
            "Copy PixelClassifier_TrainingData.zip + .cl classifier files into a shareable archive."
        )
        self.btn_export_bundle.setEnabled(False)
        self.btn_export_bundle.clicked.connect(self._on_export_training_bundle)
        self.training_layout.addWidget(self.btn_export_bundle)

        # Legend container for APOC
        self.legend_container = QWidget()
        # A wide legend clips itself instead of widening (and clipping) the whole page.
        self.legend_container.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.legend_container.setLayout(QVBoxLayout())
        self.legend_container.layout().setContentsMargins(0, 0, 0, 0)
        self.legend_container.setVisible(False)
        self.training_layout.addWidget(self.legend_container)

        self.training_placeholder = QLabel(
            "Load metadata to enable APOC classifier training."
        )
        self.training_placeholder.setWordWrap(True)
        self.training_placeholder.setStyleSheet("color:#888; font-style:italic; padding:10px;")
        self.training_layout.addWidget(self.training_placeholder)
        layout.addWidget(self.training_group)

        # ── Pinned "Training" panel: filled with the training widget's
        # Save / Train / preview buttons once it exists (see
        # _fill_training_panel); shown while training data is loaded.
        # Folded, it shows only "Save User Labels" and "▶▶ Train ALL classifiers".
        self.training_panel = _ActionPanel("Training", "apoc_training")
        self.training_panel.setVisible(False)

        # ── Pinned "Apply" panel: one timepoint range and worker count for
        # both run buttons (all cell types / the active tab's cell type).
        # Folded, it shows only the all-cell-types run; its header lists the
        # timepoints and workers. ──
        self.apply_panel = _ActionPanel("Apply", "apoc_apply", default_open=False)

        # Timepoint range
        self.check_process_all = QCheckBox("Process ALL timepoints")
        self.check_process_all.setChecked(True)

        self.spin_t_start = QSpinBox()
        self.spin_t_start.setRange(0, 99999)
        self.spin_t_start.setValue(0)
        self.spin_t_end = QSpinBox()
        self.spin_t_end.setRange(0, 99999)
        self.spin_t_end.setValue(100)
        self.tp_widget = _timepoint_range_row(self.spin_t_start, self.spin_t_end)

        def _toggle_tp(state):
            self.tp_widget.setVisible(not self.check_process_all.isChecked())
        self.check_process_all.stateChanged.connect(_toggle_tp)
        _toggle_tp(None)

        # Workers
        n_cores = os.cpu_count() or 4
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, n_cores - 1))
        self.spin_workers.setValue(1)
        self.apply_panel.add_row(_timepoints_workers_row(
            self.check_process_all, self.spin_workers,
            "Number of samples segmented in parallel by the batch run(s) below.",
        ))
        self.apply_panel.add_row(self.tp_widget)

        # Overwrite is decided by the Run confirmation dialog (interactive) or
        # by the queue's skip_existing setting -- no redundant checkbox.
        self._overwrite_existing = False

        # Run button
        self.btn_run_segmentation = QPushButton("▶ Run APOC Batch Segmentation")
        self.btn_run_segmentation.setStyleSheet(
            "QPushButton { background: #28a745; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 6px; } "
            "QPushButton:hover { background: #218838; }"
        )

        # Add-to-queue button
        self.btn_queue_apoc_segment = QPushButton("+🛒")
        self.btn_queue_apoc_segment.setFixedSize(34, 28)
        self.btn_queue_apoc_segment.setToolTip("Add APOC Segmentation to Queue")
        self.btn_queue_apoc_segment.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )

        # "▶ Run <CellType> Segmentation": the active training tab's cell type
        # only. Shown once the training widget (and so its tabs) exists.
        self._current_ct_heading = _panel_heading("Current cell type")
        self._global_run_instance_btn = QPushButton(self._global_run_btn_text(None))
        self._global_run_instance_btn.setStyleSheet(
            "background-color:#1976D2; color:white; font-weight:bold; padding:6px 12px;"
        )
        self._global_run_instance_btn.setToolTip(
            "Run the batch segmentation (all samples, with the timepoint and\n"
            "worker settings above) for the currently active cell-type tab only.\n"
            "Other cell types are not re-segmented (multicolor overlap cleanup\n"
            "still updates the whole family); the Dead tab runs only the death mask.\n"
            "Uses the strategy and parameters configured in that tab."
        )

        # "Show live preview" under the timepoint rows; "Follow latest" under
        # the last Run button. The cell-type Run is locked while a run goes.
        rc = _make_run_controls(self, "apoc", self.btn_run_segmentation,
                                other_run_buttons=(self._global_run_instance_btn,))
        # The page's own Run slots are connected after the run controls: Qt calls
        # slots in connection order, so a click on Stop is handled there first and
        # the page's slot then sees the run as busy and returns.
        self.btn_run_segmentation.clicked.connect(self._on_run_button_clicked)
        self._global_run_instance_btn.clicked.connect(self._on_global_run_instance)
        self.apply_panel.add_row(rc.live_preview_box)
        self.apply_panel.add_row(_panel_heading("All cell types"))
        self.apply_panel.add_row(self.btn_run_segmentation, self.btn_queue_apoc_segment, main=True)
        for w in (self._current_ct_heading, self._global_run_instance_btn):
            w.setVisible(False)
            self.apply_panel.add_row(w)
        _add_follow_row(self.apply_panel, rc)
        _bind_apply_summary(self.apply_panel, self.check_process_all,
                            self.spin_t_start, self.spin_t_end, self.spin_workers,
                            live_preview_box=rc.live_preview_box)

        layout.addStretch()
        scroll.setWidget(content)
        content.setStyleSheet(_NARROW_SETTINGS_QSS)  # narrower spin boxes: fits the dock

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        _pin_panels(outer, scroll, self.training_panel, self.apply_panel)

        # ── Auto-save bindings ─────────────────────────────────────
        self.spin_examples.valueChanged.connect(lambda _: self._save_apoc_params_to_yaml())
        self.spin_workers.valueChanged.connect(lambda _: self._save_apoc_params_to_yaml())
        self.combo_gpu_device.currentTextChanged.connect(self._on_gpu_device_changed)
        self.btn_force_cpu.toggled.connect(self._on_force_cpu_toggled)
        # Switching the OpenCL device is process-global: not while a job is running.
        self._gpu_busy_guards = [
            install_busy_guard(self.combo_gpu_device, owner=self, what="changing the GPU device"),
            install_busy_guard(self.btn_force_cpu, owner=self, what="changing the GPU device"),
        ]
        self.check_process_all.stateChanged.connect(lambda _: self._save_apoc_params_to_yaml())
        self.spin_t_start.valueChanged.connect(lambda _: self._save_apoc_params_to_yaml())
        self.spin_t_end.valueChanged.connect(lambda _: self._save_apoc_params_to_yaml())

        # Apply saved device immediately so training/preview runs on the intended GPU.
        self._apply_apoc_gpu_selection(log_message=False)

    def _discover_apoc_gpu_devices(self):
        """Names of the OpenCL GPUs, best first (empty if there are none)."""
        try:
            import pyclesperanto_prototype as cle
            from behav3d.core.opencl_env import device_preference
            # pyclesperanto sorts worst first.
            names = list(cle.available_device_names(
                dev_type="gpu", score_key=device_preference) or [])[::-1]
        except Exception:
            names = []

        # Keep order stable and remove duplicates.
        seen = set()
        unique = []
        for name in names:
            key = str(name)
            if key in seen:
                continue
            seen.add(key)
            unique.append(key)
        return unique

    def _on_gpu_device_changed(self, _text):
        self._save_apoc_params_to_yaml()
        self._apply_apoc_gpu_selection(log_message=True)

    def _on_force_cpu_toggled(self, checked):
        self.combo_gpu_device.setEnabled(not checked and bool(self._apoc_gpu_devices))
        self._save_apoc_params_to_yaml()
        self._apply_apoc_gpu_selection(log_message=True)

    def _selected_gpu_device_name(self):
        if not hasattr(self, 'combo_gpu_device'):
            return ""
        if not self.combo_gpu_device.isEnabled():
            return ""
        return str(self.combo_gpu_device.currentText() or "").strip()

    def _apply_apoc_gpu_selection(self, log_message=True):
        if hasattr(self, 'btn_force_cpu') and self.btn_force_cpu.isChecked():
            try:
                import pyclesperanto_prototype as cle
                # Select by type: many CPUs do not have "CPU" in their name.
                has_cpu = bool(cle.available_device_names(dev_type="cpu"))
                device = cle.select_device(dev_type="cpu") if has_cpu else cle.select_device()
                device_name = device.name if hasattr(device, 'name') else str(device)

                if log_message:
                    if has_cpu:
                        self.log(f"APOC: Forced OpenCL device '{device_name}'")
                    else:
                        self.log(f"⚠️ OpenCL CPU driver missing. Fell back to: {device_name}")
                        self.log("To run APOC on the CPU, install an OpenCL CPU runtime (e.g. Intel CPU Runtime for OpenCL).")
                return True
            except Exception as e:
                if log_message:
                    self.log(f"⚠️ Could not force CPU device: {e}")
                return False

        gpu_device = self._selected_gpu_device_name()
        if not gpu_device:
            return False
        try:
            import pyclesperanto_prototype as cle
            cle.select_device(gpu_device)
            if log_message:
                self.log(f"APOC: using OpenCL device '{gpu_device}'")
            return True
        except Exception as e:
            if log_message:
                self.log(f"⚠️ Could not select OpenCL device '{gpu_device}': {e}")
            return False

    def _update_training_controls_state(self):
        """Lock/unlock APOC training controls based on whether training data is loaded.

        Delegates to the training widget's native
        :meth:`APOCTrainingWidget.set_training_enabled`. Per-tab tuning
        widgets (feature presets, RF params, etc.) are also toggled here
        because the training widget only flips the high-impact controls.
        """
        if self._training_widget is None:
            return

        can_train = bool(self._is_session_active)
        tw = self._training_widget
        tw.set_training_enabled(can_train)

        # Lock the tuning controls that are not part of the training widget's
        # public "training-enabled" set so users can't tweak presets/RF params
        # before data is loaded but can still tune post-processing spinners.
        for tab in getattr(tw, "tabs", {}).values():
            for name in (
                "feature_combo",
                "tune_group",
                "consider_original_cb",
                "stats_btn",
                "max_depth_spin",
                "num_ensembles_spin",
            ):
                w = getattr(tab, name, None)
                if w is not None:
                    w.setEnabled(can_train)

        # Re-apply import lock for tabs whose features were locked by a previous import.
        # The enable loop above would otherwise undo locks set by apply_import().
        if can_train:
            for tab in getattr(tw, "tabs", {}).values():
                fs = getattr(tab, "_locked_feature_string", None)
                if fs:
                    tab.lock_features(fs)

        # Show/hide training parameters and import button based on session state
        if hasattr(tw, "set_classifier_params_visible"):
            tw.set_classifier_params_visible(can_train)
        else:
            tw.setVisible(can_train)
        # Its Save / Train / preview buttons all need training data.
        self.training_panel.setVisible(can_train)
        self.btn_import_training.setVisible(can_train)
        if hasattr(self, '_btn_import_help'):
            self._btn_import_help.setVisible(can_train)

        if can_train:
            self.log("APOC training controls unlocked (training data loaded).")
        else:
            self.log("APOC training controls locked. Load training data to enable classifier training.")

    def _extract_tab_config(self, apoc_params, ct):
        prefix = f"apoc_{ct}_"
        cfg = {}
        for key, value in (apoc_params or {}).items():
            if key.startswith(prefix):
                cfg[key[len(prefix):]] = value
        return cfg

    def _on_training_channels_refreshed(self, ct):
        """Slot: APOCTrainingWidget rebuilt the channel checkboxes for *ct*.

        Nothing is restored here. The tab owns its channel selection and
        re-applies it during the rebuild; re-applying the YAML value on top
        would override the trained classifier's own channel metadata, which
        is the higher-precedence source (see ``CellTypeTab.__init__``).
        """
        if self._training_widget is None:
            return
        tab = self._training_widget.tabs.get(ct)
        if tab is None:
            return
        # Keep channel inputs locked until training data is loaded.
        can_train = bool(self._is_session_active)
        for cb in getattr(tab, "channel_checkboxes", []):
            cb.setEnabled(can_train)
        # Channel checkboxes are recreated by refresh; re-wire sync handlers.
        self._wire_organoid_tab_sync_signals(ct, tab, include_channels=True, include_rf=False)
        self._wire_non_organoid_tab_channel_signals(ct, tab)

    def _collect_apoc_tab_config(self):
        """Collect flattened per-cell-type APOC config from training tabs."""
        apoc_config = {}
        tw = self._training_widget
        if tw is None:
            return apoc_config

        for ct, tab in tw.tabs.items():
            cfg = tab.get_config()
            # Only persist a selection the user actually made. ``get_config``
            # reports the *effective* channels (all of them when nothing was
            # chosen), which must never be written back as if it were a
            # deliberate choice.
            if tab.configured_channels() is None:
                cfg.pop("channels", None)
            for k, v in cfg.items():
                apoc_config[f"apoc_{ct}_{k}"] = v
        return apoc_config

    def _on_organoid_tab_input_changed(self, source_ct, *_args):
        """Persist tab params and mirror organoid settings from the edited source tab."""
        if self._syncing_organoids:
            return
        if source_ct not in self._organoid_types:
            return

        apoc_config = self._collect_apoc_tab_config()
        self._save_apoc_params_to_yaml(
            updated_apoc_params=apoc_config,
            sync_source_ct=source_ct,
        )

    def _wire_organoid_tab_sync_signals(self, ct, tab, include_channels=True, include_rf=True):
        """Wire organoid tab widgets so edits trigger immediate source-aware mirroring."""
        if ct not in self._organoid_types:
            return

        def _connect_once(widget, signal_name):
            if widget is None:
                return
            prop_name = f"_behav3d_sync_connected_{signal_name}"
            try:
                if bool(widget.property(prop_name)):
                    return
                signal = getattr(widget, signal_name, None)
                if signal is None:
                    return
                signal.connect(lambda *_args, _ct=ct: self._on_organoid_tab_input_changed(_ct))
                widget.setProperty(prop_name, True)
            except Exception:
                return

        if include_rf:
            _connect_once(getattr(tab, "max_depth_spin", None), "valueChanged")
            _connect_once(getattr(tab, "num_ensembles_spin", None), "valueChanged")

        if include_channels:
            for cb in getattr(tab, "channel_checkboxes", []):
                _connect_once(cb, "stateChanged")

    def _wire_non_organoid_tab_channel_signals(self, ct, tab):
        """Wire channel checkboxes for non-organoid tabs to immediately persist
        the selection to YAML.  Organoid tabs already do this via
        ``_wire_organoid_tab_sync_signals``; this covers immune / other tabs."""
        if ct in self._organoid_types:
            return  # already handled by organoid sync

        def _connect_once(widget, signal_name):
            if widget is None:
                return
            prop_name = f"_behav3d_persist_connected_{signal_name}"
            try:
                if bool(widget.property(prop_name)):
                    return
                signal = getattr(widget, signal_name, None)
                if signal is None:
                    return
                signal.connect(lambda *_: self._on_non_organoid_channel_changed())
                widget.setProperty(prop_name, True)
            except Exception:
                pass

        for cb in getattr(tab, "channel_checkboxes", []):
            _connect_once(cb, "stateChanged")

    def _on_non_organoid_channel_changed(self):
        """Persist all tab configs to YAML when a non-organoid channel changes."""
        apoc_config = self._collect_apoc_tab_config()
        self._save_apoc_params_to_yaml(updated_apoc_params=apoc_config)

    def _restore_training_tab_configs(self, apoc_params):
        if self._training_widget is None:
            return

        for ct, tab in self._training_widget.tabs.items():
            cfg = self._extract_tab_config(apoc_params, ct)
            if not cfg:
                continue
            # Channels are resolved once, in ``CellTypeTab.__init__``, where
            # the trained classifier's own metadata outranks this YAML
            # value. Re-applying it here would let a stale entry win.
            cfg.pop("channels", None)
            try:
                tab.apply_config(cfg)
            except Exception as e:
                self.log(f"⚠️ Could not restore APOC tab config for '{ct}': {e}")

    def _reorder_apoc_training_layers(self):
        """Enforce grouped training layer order: channels, labels, probabilities, segments."""
        try:
            layer_names = [layer.name for layer in self.viewer.layers]

            channel_names = [name for name in layer_names if name.startswith("Channel ")]
            label_names = [name for name in layer_names if name.startswith("User Provided Labels")]
            prob_names = [name for name in layer_names if name.startswith("Probability Map")]
            seg_names = [
                name for name in layer_names
                if name.endswith(" Segments") or name == "Pixel Classification (Dead)"
            ]

            grouped = channel_names + label_names + prob_names + seg_names
            grouped_unique = []
            seen = set()
            for name in grouped:
                if name in seen:
                    continue
                seen.add(name)
                grouped_unique.append(name)

            trailing = [name for name in layer_names if name not in seen]
            final_order = grouped_unique + trailing

            for target_idx, name in enumerate(final_order):
                if name not in [layer.name for layer in self.viewer.layers]:
                    continue
                current_idx = self.viewer.layers.index(name)
                if current_idx != target_idx:
                    self.viewer.layers.move(current_idx, target_idx)
        except Exception as e:
            self.log(f"⚠️ Could not reorder APOC training layers: {e}")

    def _prompt_visualize_after_apoc_segmentation(self):
        """Prompt user to switch to Visualization tab and load first sample.

        Delegates the actual tab switch to the host-supplied callback
        (``switch_to_visualization_callback``) so we don't walk the parent
        chain at runtime.
        """
        res = QMessageBox.question(
            self,
            "Segmentation Finished",
            "Batch segmentation finished successfully! \n\nDo you want to switch to the Visualization Tab and see the segments?",
            QMessageBox.Yes | QMessageBox.No,
        )

        if res != QMessageBox.Yes:
            return

        if callable(self._switch_to_visualization):
            self._switch_to_visualization()
        else:
            self.log("  Visualization tab callback unavailable.")

    # ── Load Training Data ──────────────────────────────────────
    def _on_load_training_clicked(self, interactive=True, block=False, extra_callbacks=None):
        """Generate (or load cached) APOC training data.

        Three phases so the GUI never blocks:

        1. GUI thread: validation, parameter persistence, GPU selection and the
           "Generate New / Load Existing" prompt, then a plain-data snapshot.
        2. Worker (:func:`build_apoc_training_payload`): image I/O, padding,
           stacking, contrast limits, label / prediction restore.
        3. GUI thread (:meth:`_apply_training_payload`): clear the viewer and add
           the layers, then mark the session active.

        ``block=True`` runs both phases inline; ``extra_callbacks`` is the queue /
        chaining hook (``on_done`` / ``on_failed``).
        """
        if interactive and refuse_if_busy(
            self, "loading training data", bg=getattr(self, "_bg", None),
            extra_callbacks=extra_callbacks,
        ):
            return
        try:
            if self.metadata_loader.metadata is None:
                self.log("⚠️ Cannot generate training data: No metadata loaded.")
                fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
                return

            if not block and self._bg.is_running():
                self.log("⚠️ Training data is already being generated.")
                fire_extra_callback(extra_callbacks, "on_failed", "already running")
                return

            self._apply_apoc_gpu_selection(log_message=False)
            gpu_name = self._selected_gpu_device_name() or "default OpenCL device"
            self.log(f"APOC training pipeline using GPU device: {gpu_name}")

            self.log("Loading training data...")

            # --- Save params if needed ---
            pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
            pc["examples_per_sample"] = int(self.spin_examples.value())

            output_dir = Path(self.metadata_loader.output_dir)
            if output_dir:
                params_path = Path(output_dir) / "behav3d_parameters.yml"
                try:
                    with open(params_path, "w") as f:
                        yaml.safe_dump(self.metadata_loader.behav3d_parameters, f, sort_keys=False)
                except Exception as e:
                    self.log(f"Warning: Could not save parameters: {e}")

            md = self.metadata_loader.metadata
            from behav3d.core.metadata import (
                detect_organoid_types_from_metadata,
                detect_immune_cell_types_from_metadata,
                detect_other_cell_types_from_metadata,
                is_combined_multicolor_celltype,
            )
            organoid_types = [ct for ct in detect_organoid_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
            immune_types = [ct for ct in detect_immune_cell_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
            other_types = [ct for ct in detect_other_cell_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]

            # Determine the cached data path and whether it already exists
            pixel_class_outdir = output_dir / "images" / "PixelClassification"
            image_outpath = pixel_class_outdir / 'PixelClassifier_Images.zarr'

            # Default: generate if no data exists; prompt only if data already exists
            load_existing = False
            if image_outpath.exists():
                if interactive:
                    # Read the actual number of stored training images from the zarr header
                    # APOC saves as (C, T, Z, Y, X) → shape[1] = image count
                    try:
                        import zarr as _zarr
                        _cached = _zarr.open(str(image_outpath), mode="r")
                        saved_image_count = _cached.shape[1] if len(_cached.shape) > 1 else _cached.shape[0]
                        del _cached
                    except Exception:
                        saved_image_count = None

                    examples_per_sample = self.spin_examples.value()
                    from behav3d.napari._training_data import describe_new_training_images
                    new_images = describe_new_training_images(md, examples_per_sample)
                    if saved_image_count is not None:
                        msg = (
                            f"Training data already exists with {saved_image_count} images.\n\n"
                            f"Currently selected: {new_images}.\n\n"
                            f"Overwrite with new training data, or load the existing data?"
                        )
                    else:
                        msg = (
                            f"Training data already exists.\n\n"
                            f"Currently selected: {new_images}.\n\n"
                            f"Overwrite with new training data, or load the existing data?"
                        )

                    from qtpy.QtWidgets import QMessageBox
                    box = QMessageBox(self)
                    box.setWindowTitle("Training Data Detected")
                    box.setText(msg)
                    btn_generate = box.addButton("Generate New", QMessageBox.AcceptRole)
                    btn_load = box.addButton("Load Existing", QMessageBox.YesRole)
                    btn_cancel = box.addButton("Cancel", QMessageBox.RejectRole)
                    box.exec_()
                    if box.clickedButton() == btn_cancel:
                        self.log("Action cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
                    elif box.clickedButton() == btn_load:
                        load_existing = True
                    # else: Generate New clicked → load_existing stays False
                else:
                    # Non-interactive: load existing to avoid discarding data
                    load_existing = True
            # else: no data exists → generate immediately without any dialog

            # Flush the current tab config to YAML before the viewer is rebuilt.
            # The tabs own their channel selection across the rebuild, so
            # nothing needs restoring afterwards.
            self._save_apoc_params_to_yaml(
                updated_apoc_params=self._collect_apoc_tab_config()
            )

            from behav3d.napari._training_data import (
                build_apoc_training_payload, run_training_data_job, training_data_key,
            )

            snap = {
                "metadata": md.copy(),
                "output_dir": output_dir,
                "examples_per_sample": int(self.spin_examples.value()),
                "organoid_types": organoid_types,
                "immune_types": immune_types,
                "other_types": other_types,
                "load_existing": load_existing,
            }
            # The training widget is rebuilt whenever metadata changes; a payload
            # read for an earlier one must not be applied to its replacement.
            widget_at_start = self._training_widget
            key_at_start = training_data_key(self.metadata_loader)

            def _stale():
                return (
                    self._training_widget is not widget_at_start
                    or training_data_key(self.metadata_loader) != key_at_start
                )

            run_training_data_job(
                self,
                desc="Generating APOC training data…" if not load_existing else "Loading APOC training data…",
                builder=build_apoc_training_payload,
                snap=snap,
                apply=self._apply_training_payload,
                extra_callbacks=extra_callbacks,
                block=block,
                buttons=[self.btn_load_training],
                stale_check=_stale,
            )

        except Exception as e:
            traceback.print_exc()
            self.log(f"❌ Error during training data generation: {e}")
            fire_extra_callback(extra_callbacks, "on_failed", str(e))

    def _apply_training_payload(self, payload):
        """GUI-thread half of Generate Training Data: put the prepared layers in the viewer.

        Only here does the viewer change, so a failed or abandoned load leaves
        the previous session untouched. Returns ``False`` when nothing was applied.
        """
        from behav3d.napari._training_data import add_layer_specs

        if payload.get("empty"):
            self.log(payload["empty"])
            return False

        layers = payload["layers"]
        has_death = payload["has_death"]
        all_cell_types = payload["all_cell_types"]
        channel_specs = [s for s in layers if s["tag"] == "channel"]
        other_specs = [s for s in layers if s["tag"] != "channel"]

        disconnect_all_preview_dims_listeners(self.viewer)
        clear_viewer_layers(self.viewer)

        # Channels are added one at a time and each `add_image` fires its own
        # `layers.events.inserted` event — pause the training widget's own
        # listener for the loop and refresh the training tabs' channel
        # checkboxes once afterwards, so per-tab channel selections aren't
        # rebuilt against a still-partial set of channel layers (which would
        # look like no channels matching a tab's saved selection).
        # Note: this must only block the training widget's own callback
        # (via `pause_channel_refresh`), not the whole event — napari's
        # internal layer-controls widget registration listens on the
        # same event, and blocking it desyncs the viewer UI.
        if self._training_widget is not None:
            with self._training_widget.pause_channel_refresh():
                add_layer_specs(self.viewer, channel_specs)
            self._training_widget._refresh_all_channels()
        else:
            add_layer_specs(self.viewer, channel_specs)

        add_layer_specs(
            self.viewer, other_specs,
            configure_user_labels=self._configure_user_label_layer,
            style_dead_pred=_set_dead_mask_layer_color,
        )

        self._reorder_apoc_training_layers()

        self.log("✅ Training data generated/loaded in viewer!")
        self._is_session_active = True
        if self._training_widget is not None:
            self._training_widget.status_label.setText("")  # nothing from before this session
        self._update_training_controls_state()

        # Update and show legend
        while self.legend_container.layout().count():
            child = self.legend_container.layout().takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        legend = PerClassLegendWidget(self.viewer, all_cell_types, has_death)
        self.legend_container.layout().addWidget(legend)
        self._update_apoc_legend_visibility()
        return True

    def _update_apoc_legend_visibility(self, *_args):
        """Show the legend of the classifier mode: per cell type, or the shared legend."""
        tw = self._training_widget
        active = bool(getattr(self, "_is_session_active", False))
        shared = tw is not None and tw.shared_mode()
        has_legend = self.legend_container.layout().count() > 0
        self.legend_container.setVisible(active and has_legend and not shared)
        box = getattr(tw, "shared_legend_box", None)
        if box is not None:
            box.setVisible(active and shared)
            if active and shared:
                tw.refresh_legend()  # the shared layer may have been added after the last draw

    def _configure_user_label_layer(self, layer):
        """Configure a user label layer for simplified APOC usage."""
        import numpy as np
        layer.blending = "additive"
        layer.color = {0: (0, 0, 0, 0), 1: (1.0, 0.2, 0.2, 1), 2: (0.0, 1.0, 1.0, 1)}
        layer.selected_label = 1
        def _clamp_label(event):
            if layer.selected_label > 2:
                layer.selected_label = 2
        layer.events.selected_label.connect(_clamp_label)

    def cleanup_session(self):
        """Remove all APOC layers from the viewer and reset session state.

        Removes input channels, user-painted labels, probability maps and
        instance segmentations (everything created during a training/preview
        session) so the viewer is clean when the user switches tab or
        method.  Mirrors PixelClassifierWidget.reset_ui() and
        ConvPaintWidget.cleanup_session().
        """
        n_removed = _remove_segmentation_layers(self.viewer)
        self._is_session_active = False
        self.log(f"APOC training session cleared ({n_removed} layers removed).")
        self._update_training_controls_state()
        
        # Hide legend
        while self.legend_container.layout().count():
            child = self.legend_container.layout().takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.legend_container.setVisible(False)
        self._update_apoc_legend_visibility()

    def _save_apoc_user_labels(self, allow_sync_fallback=False):
        """Save APOC user labels to disk in the background.

        The training widget copies its label layers; the write runs on this
        page's ``_bg`` (not the widget's own), because the widget is rebuilt on
        metadata changes and must not be destroyed under a running worker.
        """
        from behav3d.napari._training_data import start_label_save, write_label_snapshot

        tw = self._training_widget
        if tw is None:
            return False
        items = tw.snapshot_user_labels()
        if not items:
            self.log("No user label layers found in viewer to save.")
            return False
        if start_label_save(
            self._bg, items, self.log, progress_row=self.tab_progress_row, viewer=self.viewer,
        ):
            return True
        if allow_sync_fallback:
            write_label_snapshot(items, self.log)
            return True
        return False

    # ── Strategy changed ───────────────────────────────────────────
    def _on_training_widget_strategy_changed(self, strategy):
        """Persist the new APOC strategy when the training widget signals a change."""
        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        pc["apoc_strategy"] = str(strategy)
        out_dir = self.metadata_loader.output_dir
        if out_dir:
            params_path = Path(out_dir) / "behav3d_parameters.yml"
            try:
                with open(params_path, "w") as f:
                    yaml.safe_dump(self.metadata_loader.behav3d_parameters, f, sort_keys=False)
            except Exception:
                pass

    # ── Training widget signal slots ───────────────────────────────
    def _on_training_started(self, cell_types_to_train):
        """Log + GPU select when the training widget starts a run."""
        self._apply_apoc_gpu_selection(log_message=False)
        gpu_name = self._selected_gpu_device_name() or "default OpenCL device"
        tw = self._training_widget
        strategy_name = (
            tw.strategy_combo.currentText()
            if tw is not None and tw.strategy_combo is not None
            else ""
        )
        self.log(f"\U0001f5a5\ufe0f APOC training device: {gpu_name}")
        self.log(f"\u25b6 Starting APOC training for: {cell_types_to_train}")
        self._apoc_cli_info(
            f"training start | strategy={strategy_name} | gpu={gpu_name} | cell_types={cell_types_to_train}"
        )

    def _on_training_finished(self, cell_types_to_train, successes):
        """Reorder layers + normalize classifier headers after training."""
        self._reorder_apoc_training_layers()
        try:
            pixel_class_outdir = Path(self.metadata_loader.output_dir) / "images" / "PixelClassification"
            # Only classifiers fitted in this run: an unchanged (skipped) or failed
            # one keeps the feature specification it was trained with.
            for ct in list(successes or []):
                ok, msg = self._apoc_try_migrate_from_tab_config(pixel_class_outdir, ct)
                if not ok:
                    self.log(f"  \u26a0\ufe0f {ct}: could not normalize classifier header after training ({msg})")
                    self._apoc_cli_info(f"warning | {ct}: could not normalize classifier header ({msg})")
        except Exception as e:
            self.log(f"  \u26a0\ufe0f Could not normalize classifier headers after training: {e}")
            self._apoc_cli_info(f"warning | classifier-header normalization failed: {e}")
        self.log("\u2705 APOC training process completed.")
        self._apoc_cli_info("training complete")

    def _on_instance_preview_started(self, ct):
        """Clear stale preview layers + select GPU when the preview starts."""
        self._apply_apoc_gpu_selection(log_message=False)
        tw = self._training_widget
        strategy = tw._resolve_strategy(ct) if tw is not None else ""
        self._clear_apoc_preview_layers_for_cell_type(ct)
        if strategy == "APOC (Direct Instance Segmentation)":
            self._apoc_cli_info(
                f"instance preview skipped (direct strategy) | stale layers cleared | cell_type={ct}"
            )
        self.log(f"\U0001f50d Running instance segmentation preview for '{ct}' (strategy: {strategy})...")
        self._apoc_cli_info(f"instance preview start | cell_type={ct} | strategy={strategy}")

    def _on_instance_preview_finished(self, ct):
        """Reorder layers after a preview completes."""
        self._reorder_apoc_training_layers()
        self._apoc_cli_info(f"instance preview complete | cell_type={ct}")

    def _clear_apoc_preview_layers_for_cell_type(self, ct: str):
        """Remove stale APOC preview output layers for one cell type (GUI-side only)."""
        names = []
        if str(ct).strip().lower() == "dead":
            names = ["Pixel Classification (Dead)", "Probability Map (Dead)"]
        else:
            ctc = str(ct).capitalize()
            names = [f"{ctc} Segments", f"Probability Map ({ctc})"]

        for lname in names:
            if lname in [layer.name for layer in self.viewer.layers]:
                try:
                    self.viewer.layers.remove(self.viewer.layers[lname])
                except Exception:
                    pass

    def _apoc_cli_info(self, message: str):
        """Emit concise APOC progress info to stdout (best effort)."""
        try:
            print(f"APOC | {message}", flush=True)
        except Exception:
            pass

    # ── Metadata update ─────────────────────────────────────────
    def _on_metadata_updated(self):
        """Called when metadata is loaded/updated. Rebuild training widget."""
        md = self.metadata_loader.metadata
        if md is None:
            return

        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
            is_combined_multicolor_celltype,
        )

        org = [ct for ct in detect_organoid_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
        imm = [ct for ct in detect_immune_cell_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
        oth = [ct for ct in detect_other_cell_types_from_metadata(md) if not is_combined_multicolor_celltype(ct)]
        all_types = org + imm + oth
        has_death = has_dead_channel(md)
        self._organoid_types = list(org)   # keep for unified-organoid checkbox
        self.all_cell_types = list(all_types)

        if not all_types:
            return

        # Remove the previous training widget cleanly: ``cleanup()`` is the
        # native disconnect method exposed by APOCTrainingWidget so napari
        # layer event handlers never outlive this object.
        if self._training_widget is not None:
            try:
                self._training_widget.cleanup()
            except Exception:
                pass
            # The classifier choice and shared legend sit in this page's layout,
            # and its Save / Train / preview buttons in the "Training" panel.
            for box in (self._training_widget.mode_box, self._training_widget.shared_legend_box):
                if box is not None:
                    self.training_layout.removeWidget(box)
                    box.hide()
                    box.deleteLater()
            self.training_panel.clear()
            self.training_panel.setVisible(False)
            for w in (self._current_ct_heading, self._global_run_instance_btn):
                w.setVisible(False)
            self.training_layout.removeWidget(self._training_widget)
            self._training_widget.hide()
            self._training_widget.deleteLater()
            self._training_widget = None

        if self.training_placeholder.parent() is not None:
            self.training_layout.removeWidget(self.training_placeholder)
            self.training_placeholder.hide()

        # Create and embed APOCTrainingWidget.
        output_dir = Path(self.metadata_loader.output_dir)
        pixel_class_outdir = output_dir / "images" / "PixelClassification"
        pixel_class_outdir.mkdir(parents=True, exist_ok=True)

        from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget
        params = self.metadata_loader.behav3d_parameters
        apoc_params = dict(params.get("apoc", {}) or {})
        pc = params.get("pixel_classifier", {}) or {}

        all_strats = self.all_strategies()
        current_strategy = pc.get("apoc_strategy", "APOC Probability Map + Watershed")
        if current_strategy not in all_strats:
            current_strategy = all_strats[0]
        apoc_params["apoc_strategy"] = current_strategy

        # Optional "Unify all organoids" toolbar checkbox shown above the tab
        # widget. Built first so we can pass it via ``extra_toolbar_widgets``.
        toolbar_widgets = []
        self._check_unify_organoids = None
        if len(org) >= 2:
            unify_row = QHBoxLayout()
            self._check_unify_organoids = QCheckBox(
                "\u26d3 Apply same settings to all organoids"
            )
            self._check_unify_organoids.setChecked(self._unify_organoids)
            self._check_unify_organoids.setToolTip(
                "When checked, copies the first organoid tab's config (features,\n"
                "strategy, params) to the other organoid tabs and keeps mirroring\n"
                "later edits on any organoid tab. Uncheck to edit tabs independently."
            )
            self._check_unify_organoids.stateChanged.connect(self._on_unify_organoids_changed)
            unify_row.addWidget(self._check_unify_organoids)
            unify_row.addWidget(HelpButton(
                "Apply Same Settings to All Organoids",
                "Copy the first organoid tab's settings to all other organoid tabs. "
                "While ticked, a change on any organoid tab is copied to the others.\n"
                "\n"
                "Untick it to tune each organoid type separately. Immune and other "
                "cell types are not affected."
            ))
            unify_widget = QWidget()
            unify_widget.setLayout(unify_row)
            toolbar_widgets.append(unify_widget)

        _pc_params = params.get("pixel_classifier", {}) or {}
        _md = self.metadata_loader.metadata
        if _md is not None and "pixel_distance_xy" in _md.columns and "distance_unit" in _md.columns:
            _unit = str(_md["distance_unit"].iloc[0])
            _xy_from_md = convert_distance(float(_md["pixel_distance_xy"].iloc[0]), _unit)
            _z_from_md  = convert_distance(float(_md["pixel_distance_z"].iloc[0]),  _unit)
        else:
            _xy_from_md = None
            _z_from_md  = None
        _pixel_sizes = {
            "xy_um": _pc_params.get("pixel_size_xy") or _pc_params.get("pixel_size_xy_um") or _xy_from_md,
            "z_um":  _pc_params.get("pixel_size_z")  or _pc_params.get("pixel_size_z_um")  or _z_from_md,
        }

        self._training_widget = APOCTrainingWidget(
            viewer=self.viewer,
            pixel_class_outdir=str(pixel_class_outdir),
            all_cell_types=all_types,
            has_death=has_death,
            initial_params=apoc_params,
            on_params_changed=self._save_apoc_params_to_yaml,
            instance_controls_mode="inline",
            per_cell_type_strategy=True,
            extra_toolbar_widgets=toolbar_widgets,
            pixel_sizes=_pixel_sizes,
            scrollable=False,  # the APOC page scrolls as a whole
            external_mode_controls=True,  # placed under Export / with the legends below
            external_action_buttons=True,  # Save / Train / preview: the "Training" panel
        )
        # Pre-select the saved global strategy via the widget's combo (this
        # also propagates per-tab visibility for ``Advanced`` mode).
        if self._training_widget.strategy_combo is not None:
            self._training_widget.strategy_combo.setCurrentText(current_strategy)
        # Redirect backend internal logs to our GUI log.
        self._training_widget.set_log_fn(self.log)
        self._restore_training_tab_configs(apoc_params)

        # Wire signals: channel rebuilds restore saved channels & re-wire
        # organoid mirroring; training / preview hooks add logging, GPU
        # selection and layer reordering without monkey-patching backend
        # methods.
        tw = self._training_widget
        tw.channels_refreshed.connect(self._on_training_channels_refreshed)
        tw.training_started.connect(self._on_training_started)
        tw.training_finished.connect(self._on_training_finished)
        tw.instance_preview_started.connect(self._on_instance_preview_started)
        tw.instance_preview_finished.connect(self._on_instance_preview_finished)
        tw.strategy_changed.connect(self._on_training_widget_strategy_changed)
        tw.training_finished.connect(self._on_training_finished_update_export_btn)
        tw.import_applied.connect(self._on_import_applied)
        tw.import_cleared.connect(self._on_import_cleared)
        tw.classifier_mode_changed.connect(self._update_apoc_legend_visibility)
        if tw.mode_box is not None:
            # Classifier choice right under "Export Training Bundle…"; the shared
            # legend takes the per-cell-type legend's place in shared mode.
            layout = self.training_layout
            layout.insertWidget(layout.indexOf(self.btn_export_bundle) + 1, tw.mode_box)
            layout.insertWidget(layout.indexOf(self.legend_container) + 1, tw.shared_legend_box)

        # The training widget's Save / Train / preview buttons go in the pinned
        # "Training" panel; "▶ Run [CellType] Segmentation" (in "Apply") follows
        # the active tab.
        self._fill_training_panel(tw)
        self._global_run_instance_btn.setText(self._global_run_btn_text(tw._current_ct()))
        for w in (self._current_ct_heading, self._global_run_instance_btn):
            w.setVisible(True)
        tw.tab_widget.currentChanged.connect(self._update_global_run_btn_label)

        # Wire reactive organoid mirroring for channels + RF controls.
        for ct, tab in tw.tabs.items():
            self._wire_organoid_tab_sync_signals(ct, tab)
            self._wire_non_organoid_tab_channel_signals(ct, tab)

        self.training_layout.addWidget(self._training_widget)
        self._training_widget.setVisible(True)
        self._update_training_controls_state()
        self._update_apoc_legend_visibility()

        # Enable import button now that cell types are known
        self.btn_import_training.setEnabled(True)

        # Re-apply persisted import if available
        self._restore_import_on_session_load()

        # Enable export bundle if training bundle already exists
        self._refresh_export_btn_state()

    def _fill_training_panel(self, tw):
        """Put the training widget's Save / Train / preview buttons in the "Training" panel."""
        panel = self.training_panel
        panel.add_row(tw.save_labels_btn, main=True)
        panel.add_row(tw.train_current_btn)
        panel.add_row(tw.train_all_btn, main=True)
        panel.add_row(tw.run_instance_current_btn)
        # What Save / Train / preview is doing or just did; stays visible when folded.
        panel.add_row(tw.status_label, main=True)

    # ── Import training data ────────────────────────────────────

    def _on_import_training_data_clicked(self):
        """Pick a training bundle / metadata file, read it off the GUI thread, then
        validate and apply it (:meth:`_finish_training_import`)."""
        from behav3d.napari._background_runner import refuse_if_busy

        if self._training_widget is None:
            QMessageBox.warning(self, "No Metadata", "Load metadata first before importing training data.")
            return

        if refuse_if_busy(self, "importing training data", bg=self._bg):
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select training data bundle or metadata from source experiment",
            "",
            "BEHAV3D Training Bundle (*.zip);;YAML files (training_metadata.yml);;All files (*)",
        )
        if not path:
            return

        widget = self._training_widget

        def _on_read(payload):
            # The training widget is rebuilt on every metadata load; an import read
            # for an earlier one must not be applied to its replacement.
            if self._training_widget is not widget:
                self.log("⚠️ Training data import discarded: the dataset changed while it was loading.")
                return
            try:
                self._finish_training_import(path, payload)
            except Exception as exc:
                traceback.print_exc()
                QMessageBox.critical(self, "Import Error", f"Could not import training data:\n{exc}")

        def _on_read_failed(err):
            QMessageBox.critical(
                self, "Import Error", f"Could not read training bundle from:\n{path}\n\n{err}"
            )

        self.log(f"Reading training data from {path}…")
        self._bg.run(
            fn=self._read_import_files,
            args=(path,),
            desc="Reading imported training data…",
            progress_row=self.tab_progress_row,
            buttons=[self.btn_import_training],
            viewer=self.viewer,
            inject_progress=False,
            on_done=_on_read,
            on_failed=_on_read_failed,
        )

    def _finish_training_import(self, path, payload):
        """GUI-thread half of the import: dialogs, then apply to the training widget."""
        from behav3d.preprocessing.segmentation.apoc_train import SHARED_CLASSIFIER

        meta, data_by_celltype, imported_cts = payload
        if meta is None:
            QMessageBox.critical(self, "Import Error", f"Could not read training metadata from:\n{path}")
            return
        mode_names = {"separate": "one classifier per cell type", "shared": "one shared classifier"}
        imported_mode = meta.get("classifier_mode") or "separate"
        current_mode = self._apoc_classifier_mode()
        if imported_mode != current_mode:
            QMessageBox.warning(
                self, "Import Error",
                f"This training data was made for {mode_names.get(imported_mode, imported_mode)}, "
                f"but this experiment uses {mode_names[current_mode]}.\n\n"
                "Switch the classifier mode above the training tabs and import again."
            )
            return
        covered = set(data_by_celltype)
        if current_mode == "shared" and SHARED_CLASSIFIER in covered:
            covered |= set(meta.get("shared_segment_types") or [])
        missing = [ct for ct in imported_cts if ct not in covered]

        if not data_by_celltype:
            QMessageBox.critical(
                self, "Import Error",
                "No training data arrays found in the selected file.\n"
                "Ensure the training bundle is complete."
            )
            return

        if missing:
            QMessageBox.warning(
                self, "Partial Import",
                f"Training data not found for: {', '.join(missing)}\n"
                "The remaining cell types will still be imported."
            )

        local_cts = list(self.all_cell_types)
        if self._training_widget.has_death:
            local_cts.append("dead")

        # Build cell type mapping (imported → local)
        cell_type_mapping = self._build_celltype_mapping(imported_cts, local_cts, meta)
        if cell_type_mapping is None:
            return  # user cancelled the remap dialog
        if current_mode == "shared" and SHARED_CLASSIFIER in data_by_celltype:
            # One row for the shared data; its labels follow the cell-type mapping above.
            cell_type_mapping[SHARED_CLASSIFIER] = SHARED_CLASSIFIER

        # Check pixel size compatibility
        if not self._check_pixel_size_compatibility(meta):
            return  # user cancelled

        # Show validation preview (pixel counts) before committing
        cell_type_mapping = self._show_import_validation_dialog(meta, data_by_celltype, cell_type_mapping)
        if cell_type_mapping is None:
            return  # user cancelled

        # Apply import
        self._training_widget.apply_import(meta, data_by_celltype, cell_type_mapping, source_path=path)

        # Imported training data is usable on its own (training reads
        # directly from ``_imported_training_data``), so unlock the
        # feature-selection UI and training controls just like Generate
        # Training Data does.
        self._is_session_active = True
        self._update_training_controls_state()

        # Persist import path to YAML
        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        pc["apoc_imported_training_path"] = str(path)
        self._flush_params_to_yaml()

    def _build_celltype_mapping(self, imported_cts, local_cts, meta):
        """Return {imported_ct: local_ct | None} mapping, or None if cancelled.

        When all names match exactly, returns the identity mapping immediately.
        Otherwise shows the remap dialog.
        """
        exact = {ct: ct for ct in imported_cts if ct in local_cts}
        unmatched = [ct for ct in imported_cts if ct not in local_cts]
        if not unmatched:
            return exact

        remap = self._show_celltype_remap_dialog(imported_cts, local_cts, exact)
        return remap

    def _show_celltype_remap_dialog(self, imported_cts, local_cts, initial_mapping):
        """Show a dialog letting the user map imported cell types to local ones.

        Returns the mapping dict {imported_ct: local_ct | None}, or None if cancelled.
        """
        dlg = QDialog(self)
        dlg.setWindowTitle("Cell Type Mapping")
        dlg.setMinimumWidth(420)
        lay = QVBoxLayout(dlg)

        info = QLabel(
            "Some cell type names in the imported data do not match the current experiment.\n"
            "Please map each imported type to a local type (or '(skip)' to exclude it)."
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        combos = {}
        for imp_ct in imported_cts:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"<b>{imp_ct}</b>  →"))
            combo = QComboBox()
            options = ["(skip)"] + local_cts
            combo.addItems(options)
            default = initial_mapping.get(imp_ct, None)
            if default and default in local_cts:
                combo.setCurrentText(default)
            elif imp_ct in local_cts:
                combo.setCurrentText(imp_ct)
            row.addWidget(combo, stretch=1)
            lay.addLayout(row)
            combos[imp_ct] = combo

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec_() != QDialog.Accepted:
            return None

        result = {}
        for imp_ct, combo in combos.items():
            sel = combo.currentText()
            result[imp_ct] = None if sel == "(skip)" else sel
        return result

    def _check_pixel_size_compatibility(self, imported_meta):
        """Warn if pixel sizes differ significantly. Returns True to proceed, False to cancel."""
        img_meta = imported_meta.get("image_metadata", {})
        imp_xy = img_meta.get("pixel_size_xy_um")
        imp_z  = img_meta.get("pixel_size_z_um")
        if imp_xy is None and imp_z is None:
            return True   # no pixel size info in imported data — skip check

        pc = self.metadata_loader.behav3d_parameters.get("pixel_classifier", {}) or {}
        cur_xy = pc.get("pixel_size_xy") or pc.get("pixel_size_xy_um")
        cur_z  = pc.get("pixel_size_z")  or pc.get("pixel_size_z_um")

        mismatches = []
        if imp_xy is not None and cur_xy is not None:
            if abs(float(imp_xy) - float(cur_xy)) / max(float(imp_xy), 1e-9) > 0.10:
                mismatches.append(f"XY: imported {imp_xy} µm/px vs current {cur_xy} µm/px")
        if imp_z is not None and cur_z is not None:
            if abs(float(imp_z) - float(cur_z)) / max(float(imp_z), 1e-9) > 0.10:
                mismatches.append(f"Z: imported {imp_z} µm/px vs current {cur_z} µm/px")

        if not mismatches:
            return True

        msg = (
            "Pixel sizes differ between the imported and current experiment:\n\n"
            + "\n".join(f"  • {m}" for m in mismatches)
            + "\n\nFeatures are computed in pixel space, so the same sigma value covers "
            "a different physical scale. This may reduce classifier performance.\n\n"
            "Proceed anyway?"
        )
        reply = QMessageBox.warning(
            self, "Pixel Size Mismatch", msg,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def _show_import_validation_dialog(self, imported_meta, data_by_celltype, cell_type_mapping):
        """Show a summary of imported pixel counts before committing, with a per-row checkbox
        to opt out of importing specific cell types.

        Returns the (possibly filtered) cell_type_mapping dict to proceed, with unchecked
        rows set to None, or None if the user cancelled.
        """
        td_info = imported_meta.get("training_data", {})

        dlg = QDialog(self)
        dlg.setWindowTitle("Imported Training Data — Summary")
        dlg.setMinimumWidth(480)
        lay = QVBoxLayout(dlg)

        img_meta = imported_meta.get("image_metadata", {})
        header_lines = []
        xy = img_meta.get("pixel_size_xy_um")
        z  = img_meta.get("pixel_size_z_um")
        if xy:
            header_lines.append(f"Pixel size: xy={xy} µm, z={z} µm")
        ch_names = img_meta.get("channel_names", [])
        if ch_names:
            header_lines.append(f"Channels: {', '.join(ch_names)}")
        if header_lines:
            lbl = QLabel("\n".join(header_lines))
            lbl.setStyleSheet("color:#555; font-size:10px;")
            lay.addWidget(lbl)

        active_rows = [
            (imp_ct, local_ct)
            for imp_ct, local_ct in cell_type_mapping.items()
            if local_ct is not None and imp_ct in data_by_celltype
        ]

        table = QTableWidget(len(active_rows), 5)
        table.setHorizontalHeaderLabels(["Import", "Imported type", "→ Local type", "Total px", "Fg / Bg"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        row_checkboxes = {}
        for row_idx, (imp_ct, local_ct) in enumerate(active_rows):
            counts = td_info.get(imp_ct, {})
            n = counts.get("n_pixels", len(data_by_celltype[imp_ct][1]))
            pos = counts.get("n_positive", int(np.sum(data_by_celltype[imp_ct][1] == 2)))
            neg = counts.get("n_negative", int(np.sum(data_by_celltype[imp_ct][1] == 1)))

            checkbox = QCheckBox()
            checkbox.setChecked(True)
            cb_container = QWidget()
            cb_layout = QHBoxLayout(cb_container)
            cb_layout.addWidget(checkbox)
            cb_layout.setAlignment(Qt.AlignCenter)
            cb_layout.setContentsMargins(0, 0, 0, 0)
            table.setCellWidget(row_idx, 0, cb_container)
            row_checkboxes[imp_ct] = checkbox

            table.setItem(row_idx, 1, QTableWidgetItem(str(imp_ct)))
            table.setItem(row_idx, 2, QTableWidgetItem(str(local_ct)))
            table.setItem(row_idx, 3, QTableWidgetItem(str(n)))
            table.setItem(row_idx, 4, QTableWidgetItem(f"{pos} / {neg}"))
        lay.addWidget(table)

        note = QLabel(
            "Uncheck a row to exclude that cell type from the import.\n"
            "Checked pixels will be prepended to your new labels when you click Train.\n"
            "The combined dataset is saved so this experiment can itself be imported later."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #555; font-style: italic; font-size: 10px; padding-top: 4px;")
        lay.addWidget(note)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Proceed with Import")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec_() != QDialog.Accepted:
            return None

        filtered_mapping = dict(cell_type_mapping)
        for imp_ct, checkbox in row_checkboxes.items():
            if not checkbox.isChecked():
                filtered_mapping[imp_ct] = None
        return filtered_mapping

    def _update_import_panel(self):
        """Refresh the import info panel from the training widget's active import."""
        if self._training_widget is None:
            return
        summary = self._training_widget.get_import_summary()
        if not summary:
            self.import_info_group.setVisible(False)
            return

        meta_path = self._training_widget._imported_metadata_path
        short_path = str(meta_path)
        if len(short_path) > 60:
            short_path = "…" + short_path[-57:]
        self.import_source_label.setText(f"Source: {short_path}")
        self.import_source_label.setToolTip(str(meta_path))
        self.import_details_label.setText(summary)
        self.import_info_group.setVisible(True)

    def _on_import_applied(self):
        """Slot: update panel after import is applied."""
        self._update_import_panel()

    def _on_import_cleared(self):
        """Slot: hide panel after import is cleared."""
        self.import_info_group.setVisible(False)

    def _on_clear_import_clicked(self):
        """Clear imported training data and remove it from YAML."""
        if self._training_widget is not None:
            self._training_widget.clear_import()
        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        pc.pop("apoc_imported_training_path", None)
        self._flush_params_to_yaml()

    @staticmethod
    def _read_import_files(saved_path):
        """Read a training import from disk (``.zip`` bundle or training-data
        folder). Pure file I/O, no Qt: runs on a worker thread because the
        arrays can be large. Returns ``(meta, data_by_celltype, imported_cts)``
        with ``meta`` ``None`` when the metadata is unreadable and
        ``data_by_celltype`` possibly empty/partial, so the caller can tell the
        user exactly what is missing. Read errors propagate."""
        from behav3d.preprocessing.segmentation.apoc_train import (
            _load_training_metadata,
            _load_training_data_for_celltype,
            _load_training_bundle,
        )
        if saved_path.endswith(".zip"):
            meta, data_by_celltype = _load_training_bundle(saved_path)
            if meta is None:
                return None, {}, []
            imported_cts = list(meta.get("cell_types", []))
            if meta.get("has_death"):
                imported_cts.append("dead")
        else:
            meta = _load_training_metadata(saved_path)
            if meta is None:
                return None, {}, []
            source_td = Path(saved_path).parent
            imported_cts = list(meta.get("cell_types", []))
            if meta.get("has_death"):
                imported_cts.append("dead")
            data_by_celltype = {}
            for ct in imported_cts + ["shared"]:  # + a shared classifier's data, when trained
                X, y = _load_training_data_for_celltype(source_td, ct)
                if X is not None:
                    data_by_celltype[ct] = (X, y)
        return meta, data_by_celltype, imported_cts

    @staticmethod
    def _read_import_payload(saved_path):
        """Persisted-import variant of :meth:`_read_import_files`: ``None`` unless
        both the metadata and at least one array were read."""
        meta, data_by_celltype, imported_cts = APOCWidget._read_import_files(saved_path)
        if meta is None or not data_by_celltype:
            return None
        return meta, data_by_celltype, imported_cts

    def _restore_import_on_session_load(self):
        """Re-apply a persisted import if the YAML holds an import path.

        The training arrays are read on a background worker (they can be large
        and this runs on every metadata load); only applying them to the widget
        happens on the GUI thread."""
        if self._training_widget is None:
            return
        pc = self.metadata_loader.behav3d_parameters.get("pixel_classifier", {}) or {}
        saved_path = pc.get("apoc_imported_training_path", "")
        if not saved_path or not Path(saved_path).exists():
            return

        widget = self._training_widget

        def _apply(payload):
            # The training widget is rebuilt on every metadata load; a payload
            # read for an earlier one must not be applied to its replacement
            # (or to nothing).
            if self._training_widget is not widget:
                if self._training_widget is not None:
                    self._restore_import_on_session_load()
                return
            if payload is None:
                return
            meta, data_by_celltype, imported_cts = payload
            try:
                local_cts = list(self.all_cell_types)
                if widget.has_death:
                    local_cts.append("dead")
                cell_type_mapping = {ct: ct for ct in imported_cts if ct in local_cts}

                # Run pixel size check silently on restore (just warn, no cancel)
                self._check_pixel_size_compatibility(meta)

                widget.apply_import(
                    meta, data_by_celltype, cell_type_mapping, source_path=saved_path
                )
                # Restoring a saved import also makes the classifier trainable,
                # same as a fresh manual import — unlock the UI accordingly.
                self._is_session_active = True
                self._update_training_controls_state()
                self._update_import_panel()
                self.log(f"↩ Restored import from {saved_path}")
            except Exception as exc:
                self.log(f"⚠️ Could not restore import from {saved_path}: {exc}")

        def _failed(err):
            self.log(f"⚠️ Could not restore import from {saved_path}: {err}")

        if self._restore_bg.is_running():
            return  # a restore is already reading; the widget check above guards staleness
        self._restore_bg.run(
            fn=self._read_import_payload,
            args=(saved_path,),
            desc="Restoring saved pixel-classifier training import…",
            inject_progress=False,
            on_done=_apply,
            on_failed=_failed,
        )

    def _on_training_finished_update_export_btn(self, *_):
        """Enable the export button once training data has been saved."""
        self._refresh_export_btn_state()

    def _refresh_export_btn_state(self):
        """Enable the export button if the training bundle exists for this experiment."""
        try:
            pixel_class_outdir = (
                Path(self.metadata_loader.output_dir) / "images" / "PixelClassification"
            )
            bundle = pixel_class_outdir / "PixelClassifier_TrainingData.zip"
            self.btn_export_bundle.setEnabled(
                bool(self.metadata_loader.output_dir) and bundle.is_file()
            )
        except Exception:
            pass

    # ── Queue param snapshot ────────────────────────────────────
    def _current_global_strategy(self):
        """Return the current global strategy from the training widget's combo."""
        if (
            self._training_widget is not None
            and self._training_widget.strategy_combo is not None
        ):
            return self._training_widget.strategy_combo.currentText()
        return self.all_strategies()[0]

    def validate_for_queue(self):
        """Return ``(ok, error_msg)`` for the queue-add path.

        Mirrors :meth:`CellposeWidget.validate_for_queue`: refuses to enqueue
        a step that would immediately fail at run-time because metadata is
        missing, no output directory is set, or no trained APOC classifier
        ``.cl`` files exist yet under ``output_dir/images/PixelClassification``.
        In *Advanced* mode every expected cell type must have its classifier;
        otherwise at least one is enough since a single classifier still runs.
        """
        md = self.metadata_loader.metadata
        if md is None:
            return False, "No metadata loaded. Please load metadata first (Data Preparation tab)."

        out_dir = self.metadata_loader.output_dir
        if not out_dir:
            return False, "No output directory established. Please set it in the Data Preparation tab."

        pixel_class_outdir = Path(out_dir) / "images" / "PixelClassification"
        expected_cts = self._apoc_expected_cell_types(md)
        if not expected_cts:
            return False, "No cell types detected from metadata. APOC needs at least one cell type to segment."

        if self._apoc_classifier_mode() == "shared":
            return self._apoc_shared_ready(pixel_class_outdir, expected_cts)

        existing = [
            ct for ct in expected_cts
            if self._apoc_classifier_path(pixel_class_outdir, ct).exists()
        ]
        missing = [ct for ct in expected_cts if ct not in existing]

        if not existing:
            return False, (
                "No trained APOC classifiers found in\n"
                f"{pixel_class_outdir}\n\n"
                "Please train the classifier(s) in the legend tab before queueing."
            )

        # Advanced strategy runs a separate classifier per cell type.
        from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget as _ATW
        strategy = self._current_global_strategy()
        if strategy == _ATW.ADVANCED_STRATEGY and missing:
            return False, (
                "Advanced strategy requires a trained classifier for every cell type.\n\n"
                f"Missing classifier(s) for: {', '.join(missing)}\n\n"
                "Please train the missing classifier(s) or switch to a non-Advanced strategy."
            )
        return True, ""

    def _apoc_shared_ready(self, pixel_class_outdir, expected_cts):
        """Queue check in shared mode: the shared classifier exists and covers every cell type."""
        from behav3d.preprocessing.segmentation.apoc_header import segment_types
        from behav3d.preprocessing.segmentation.apoc_segment import SHARED_CLASSIFIER_FILENAME

        shared_path = Path(pixel_class_outdir) / SHARED_CLASSIFIER_FILENAME
        cell_types = [ct for ct in expected_cts if ct != "dead"]
        if not shared_path.exists():
            return False, (
                "No trained shared APOC classifier found in\n"
                f"{pixel_class_outdir}\n\n"
                "Train the shared classifier in the legend tab before queueing, or switch the "
                "classifier mode back to one per cell type."
            )
        trained = segment_types(shared_path)
        missing = [ct for ct in cell_types if ct not in trained]
        if missing:
            return False, (
                f"The shared classifier does not include: {', '.join(missing)}.\n\n"
                "Paint those cell types in 'User Provided Labels' and retrain the shared classifier."
            )
        return True, ""

    def get_queue_params(self) -> dict:
        """Snapshot current widget state for use by the processing queue."""
        strategy = self._current_global_strategy()
        all_strats = self.all_strategies()
        params = {
            "strategy_index": all_strats.index(strategy) if strategy in all_strats else 0,
            "strategy_name": strategy,
            "gpu_device_name": self._selected_gpu_device_name(),
            "force_cpu": self.btn_force_cpu.isChecked() if hasattr(self, 'btn_force_cpu') else False,
            "overwrite": self._overwrite_existing,
            "workers": self.spin_workers.value(),
            "process_all": self.check_process_all.isChecked(),
            "t_start": self.spin_t_start.value(),
            "t_end": self.spin_t_end.value(),
            "apoc_classifier_mode": self._apoc_classifier_mode(),
            "live_preview": self.run_controls.live_preview_enabled(),
        }
        # Collect per-cell-type params from training widget tabs
        if self._training_widget is not None:
            per_ct_params = {}
            per_ct_strategies = {}
            for ct, tab in self._training_widget.tabs.items():
                cfg = tab.get_config()
                if tab.configured_channels() is None:
                    # Never configured — let the replaying tab fall back to
                    # its own default instead of freezing in whatever layers
                    # happen to be loaded now.
                    cfg.pop("channels", None)
                per_ct_params[ct] = cfg
                per_tab_combo = getattr(tab, "_per_tab_strategy_combo", None)
                if per_tab_combo is not None:
                    per_ct_strategies[ct] = per_tab_combo.currentText()
            params["per_ct_params"] = per_ct_params
            from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget as _ATW
            if strategy == _ATW.ADVANCED_STRATEGY:
                params["per_ct_strategies"] = per_ct_strategies
        return params

    # ── Parameters Saving ───────────────────────────────────────
    def _save_apoc_params_to_yaml(self, updated_apoc_params=None, sync_source_ct=None, skip_sync=False):
        out_dir = self.metadata_loader.output_dir
        if not out_dir:
            return
        
        # Update apoc dict
        apoc = self.metadata_loader.behav3d_parameters.setdefault("apoc", {})
        if updated_apoc_params is not None:
            # Signals like stateChanged / valueChanged may pass an int or str;
            # only merge if it is actually a dict.
            if not isinstance(updated_apoc_params, dict):
                pass  # ignore non-dict args (int from checkbox, str from combo, etc.)
            else:
                apoc.update(updated_apoc_params)
            
        # Collect top-level parameters from the GUI
        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        if self._training_widget is not None and self._training_widget.strategy_combo is not None:
            pc["apoc_strategy"] = self._training_widget.strategy_combo.currentText()
        if hasattr(self, 'spin_examples') and self.spin_examples is not None:
            pc["examples_per_sample"] = self.spin_examples.value()
        # Without a GPU the CPU is forced automatically; keep the saved choice so
        # the project uses the GPU again on a computer that has one.
        if getattr(self, '_apoc_gpu_devices', None):
            if hasattr(self, 'combo_gpu_device') and self.combo_gpu_device is not None:
                pc["gpu_device_name"] = self._selected_gpu_device_name()
            if hasattr(self, 'btn_force_cpu') and self.btn_force_cpu is not None:
                pc["force_cpu"] = self.btn_force_cpu.isChecked()
            
        if hasattr(self, 'spin_workers') and hasattr(self, 'check_process_all'):
            pc["workers"] = self.spin_workers.value()
            pc["process_all"] = self.check_process_all.isChecked()
            pc["t_start"] = self.spin_t_start.value()
            pc["t_end"] = self.spin_t_end.value()

        params_path = Path(out_dir) / "behav3d_parameters.yml"
        import yaml
        try:
            with open(params_path, "w") as f:
                yaml.safe_dump(self.metadata_loader.behav3d_parameters, f, sort_keys=False)
        except Exception as e:
            self.log(f"Warning: Could not save parameters: {e}")

        # If unified mode is active, mirror organoid settings across tabs.
        if not skip_sync:
            if sync_source_ct is not None:
                self._maybe_sync_organoid_tabs(source_ct=sync_source_ct)
            else:
                self._maybe_sync_organoid_tabs()

    def _flush_params_to_yaml(self):
        """Persist current behav3d_parameters to the YAML file on disk."""
        self._save_apoc_params_to_yaml(skip_sync=True)

    # ── Export training bundle ──────────────────────────────────

    def _on_export_training_bundle(self):
        """Copy PixelClassifier_TrainingData.zip + .cl classifiers into a shareable archive."""
        import zipfile

        if not self.metadata_loader.output_dir:
            QMessageBox.warning(self, "No Output Directory", "No output directory is set.")
            return

        pixel_class_outdir = (
            Path(self.metadata_loader.output_dir) / "images" / "PixelClassification"
        )
        bundle = pixel_class_outdir / "PixelClassifier_TrainingData.zip"
        if not bundle.is_file():
            QMessageBox.warning(
                self, "No Training Data",
                "PixelClassifier_TrainingData.zip not found. Train at least one classifier first."
            )
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Training Bundle As",
            str(Path(self.metadata_loader.output_dir) / "behav3d_training_bundle.zip"),
            "ZIP archives (*.zip)",
        )
        if not save_path:
            return

        try:
            with zipfile.ZipFile(save_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(bundle, arcname=bundle.name)
                for cl_file in sorted(pixel_class_outdir.glob("*.cl")):
                    zf.write(cl_file, arcname=cl_file.name)

            QMessageBox.information(
                self, "Export Complete",
                f"Training bundle saved to:\n{save_path}"
            )
            self.log(f"📦 Training bundle exported to {save_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Could not create bundle:\n{exc}")
            self.log(f"❌ Training bundle export failed: {exc}")

    # ── APOC GUI compatibility helpers (frontend-only) ──────────
    def _apoc_normalize_feature_spec(self, feature_spec):
        spec = str(feature_spec or "").replace(",", " ").replace("\t", " ").strip()
        while "  " in spec:
            spec = spec.replace("  ", " ")
        return spec

    def _apoc_parse_feature_tokens(self, feature_spec):
        normalized = self._apoc_normalize_feature_spec(feature_spec)
        return [tok for tok in normalized.split(" ") if tok]

    def _apoc_validate_feature_spec(self, feature_spec):
        tokens = self._apoc_parse_feature_tokens(feature_spec)
        if not tokens:
            return False, "empty feature_specification"

        for tok in tokens:
            lower_tok = tok.lower()
            if "_channel" in lower_tok:
                return False, "legacy expanded token format with _channel suffix"
            if lower_tok == "original":
                continue
            if "=" not in tok:
                return False, f"invalid token without '=': {tok}"
            name, value = tok.split("=", 1)
            if not name.strip() or not value.strip():
                return False, f"invalid token format: {tok}"
            try:
                float(value)
            except ValueError:
                return False, f"non-numeric feature parameter: {tok}"
        return True, "ok"

    def _apoc_read_classifier_header_value(self, clf_path, key, default=None):
        path = Path(clf_path)
        if not path.exists():
            return default

        prefix = f"{key} = "
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                line_count = 0
                for line in f:
                    line_count += 1
                    if line_count > 120:
                        break
                    stripped = line.strip()
                    if stripped == "*/":
                        break
                    if stripped.startswith(prefix):
                        return stripped[len(prefix):].strip()
        except Exception:
            return default
        return default

    def _apoc_rewrite_classifier_feature_spec(self, clf_path, new_feature_spec):
        path = Path(clf_path)
        if not path.exists():
            return False, f"classifier file not found: {path.name}"

        normalized = self._apoc_normalize_feature_spec(new_feature_spec)
        is_valid, reason = self._apoc_validate_feature_spec(normalized)
        if not is_valid:
            return False, f"cannot rewrite invalid feature specification ({reason})"

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            lines = text.splitlines(keepends=True)
            in_header = False
            replaced = False

            for i, line in enumerate(lines):
                stripped = line.strip()
                if stripped.startswith("/*"):
                    in_header = True
                if in_header and stripped.startswith("feature_specification = "):
                    ending = "\r\n" if line.endswith("\r\n") else "\n"
                    lines[i] = f"feature_specification = {normalized}{ending}"
                    replaced = True
                    break
                if in_header and stripped == "*/":
                    break

            if not replaced:
                return False, "feature_specification header line not found"

            path.write_text("".join(lines), encoding="utf-8")
            return True, "ok"
        except Exception as e:
            return False, str(e)

    def _apoc_classifier_mode(self):
        """``"shared"`` (one classifier for all cell types) or ``"separate"`` (one per cell type)."""
        tw = self._training_widget
        if tw is not None and callable(getattr(tw, "classifier_mode", None)):
            return tw.classifier_mode()
        apoc = (self.metadata_loader.behav3d_parameters or {}).get("apoc", {}) or {}
        return "shared" if apoc.get("apoc_classifier_mode") == "shared" else "separate"

    def _apoc_classifier_path(self, pixel_class_outdir, ct):
        """The classifier file a cell type is segmented with (in shared mode: the shared one)."""
        from behav3d.preprocessing.segmentation.apoc_segment import SHARED_CLASSIFIER_FILENAME
        from behav3d.preprocessing.segmentation.apoc_train import SHARED_CLASSIFIER

        if ct == "dead":
            return Path(pixel_class_outdir) / "PixelClassifier_Death.cl"
        if ct == SHARED_CLASSIFIER or self._apoc_classifier_mode() == "shared":
            return Path(pixel_class_outdir) / SHARED_CLASSIFIER_FILENAME
        return Path(pixel_class_outdir) / f"PixelClassifier_{ct.capitalize()}.cl"

    def _apoc_expected_cell_types(self, metadata):
        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
        )
        organoid_types = detect_organoid_types_from_metadata(metadata)
        immune_types = detect_immune_cell_types_from_metadata(metadata)
        other_types = detect_other_cell_types_from_metadata(metadata)
        cell_types = organoid_types + immune_types + other_types
        if has_dead_channel(metadata):
            cell_types.append("dead")
        return cell_types

    def _apoc_try_migrate_from_tab_config(self, pixel_class_outdir, ct):
        if self._training_widget is None:
            return False, "training widget unavailable"
        tw = self._training_widget
        # In shared mode the cell types' features come from the shared classifier's panel.
        unit = tw._training_unit(ct) if callable(getattr(tw, "_training_unit", None)) else ct
        if unit not in tw.tabs:
            return False, f"no GUI tab config for '{unit}'"

        cfg = tw.tabs[unit].get_config()
        canonical_spec = self._apoc_normalize_feature_spec(cfg.get("feature_string", ""))
        ok, msg = self._apoc_rewrite_classifier_feature_spec(
            self._apoc_classifier_path(pixel_class_outdir, ct),
            canonical_spec,
        )
        if ok:
            self.log(f"  🔧 {ct}: updated classifier header feature_specification from GUI tab config")
        return ok, msg

    def _apoc_preflight_classifier_headers(self, output_dir, metadata, only_cell_types=None):
        """Validate (and migrate) classifier headers for the cell types about to run.

        ``only_cell_types`` restricts the check, and the header migration it may
        trigger, to the selected types; ``None`` checks every type plus ``dead``.
        """
        pixel_class_outdir = Path(output_dir) / "images" / "PixelClassification"
        incompatible = []

        expected = self._apoc_expected_cell_types(metadata)
        if only_cell_types is not None:
            wanted = {"dead" if str(c).lower() == "death" else str(c) for c in only_cell_types}
            expected = [ct for ct in expected if ct in wanted]

        checked = set()  # in shared mode every cell type has the same file: check it once
        for ct in expected:
            clf_path = self._apoc_classifier_path(pixel_class_outdir, ct)
            if not clf_path.exists() or clf_path in checked:
                continue
            checked.add(clf_path)

            header_spec = self._apoc_read_classifier_header_value(
                clf_path,
                "feature_specification",
                "",
            )
            is_valid, reason = self._apoc_validate_feature_spec(header_spec)

            if not is_valid:
                mig_ok, mig_msg = self._apoc_try_migrate_from_tab_config(pixel_class_outdir, ct)
                if mig_ok:
                    header_spec = self._apoc_read_classifier_header_value(clf_path, "feature_specification", "")
                    is_valid, reason = self._apoc_validate_feature_spec(header_spec)
                else:
                    reason = f"{reason}; migration failed: {mig_msg}"

            if not is_valid:
                incompatible.append((ct, clf_path.name, reason, str(header_spec or "")))
            else:
                self.log(f"  ✅ {ct}: feature_specification OK -> {header_spec}")

        return incompatible

    # ── Global Run [CellType] button helpers ────────────────────
    def _on_run_button_clicked(self, *_):
        """"▶ Run APOC Batch Segmentation". During a run the button reads Stop:
        ``run_controls`` (connected first) handles that click, so do nothing."""
        if self.run_controls.is_busy():
            return
        self._on_run_segmentation(interactive=True, block=False)

    def _on_global_run_instance(self):
        """Run batch segmentation for the currently active cell type with overwrite prompt."""
        if self.run_controls.is_busy():
            return  # the button reads Stop: ``run_controls`` handled the click
        tw = self._training_widget
        if tw is None:
            return
        if refuse_if_busy(self, "starting segmentation", bg=self._bg):
            return
        ct = tw._current_ct()
        if ct is None:
            return
        from behav3d.preprocessing.segmentation.apoc_train import SHARED_CLASSIFIER
        # The shared classifier's tab runs every cell type (one forest pass each timepoint).
        run_cts = [c for c in tw.all_cell_types] if ct == SHARED_CLASSIFIER else [ct]
        run_name = "All Cell Types" if ct == SHARED_CLASSIFIER else ct.capitalize()

        md = self.metadata_loader.metadata
        if md is None:
            self.log("⚠️ No metadata loaded.")
            return

        output_dir = Path(self.metadata_loader.output_dir)

        # Per-sample status of this cell type's outputs (the dead cell type lives in
        # ``<sn>_mask_dead.zarr``; the scan knows the naming).
        items = scan_segmentation_items(md, output_dir, run_cts, include_mask=True)
        plan = None
        from behav3d.napari._overwrite_prompt import plan_needs_prompt, prompt_run_plan
        if plan_needs_prompt(items):
            choice, plan = prompt_run_plan(
                self, f"Run {run_name} Segmentation", items,
            )
            if choice == "cancel":
                return
            if not plan.any_work():
                self.log(f"{run_name}: everything is already complete — nothing to do.")
                _restore_complete_output_paths(self, run_cts, dead_mask=False)
                return

        # Run segmentation for this cell type only.  Use the background
        # path (``block=False``) so napari remains interactive.
        self._on_run_segmentation(
            interactive=True, only_cell_types=run_cts, block=False, plan=plan,
        )

    def _update_global_run_btn_label(self, tab_index):
        """Update the global Run button label to reflect the active cell-type tab."""
        tw = self._training_widget
        btn = getattr(self, "_global_run_instance_btn", None)
        if tw is None or btn is None:
            return
        rc = getattr(self, "run_controls", None)
        if rc is not None and rc.stop_button is btn:
            return  # it reads Stop; the label is refreshed when the run ends
        btn.setText(self._global_run_btn_text(tw._current_ct()))

    @staticmethod
    def _global_run_btn_text(ct):
        from behav3d.preprocessing.segmentation.apoc_train import SHARED_CLASSIFIER

        if ct == SHARED_CLASSIFIER:
            return "▶ Run All Cell Types Segmentation"
        return f"▶ Run {(ct or '?').capitalize()} Segmentation"

    # ── Helper: unify organoid settings ────────────────────────
    def _on_unify_organoids_changed(self, *_):
        """When toggled ON, do an initial full sync from the first organoid tab."""
        self._unify_organoids = self._check_unify_organoids.isChecked()
        if not self._unify_organoids or self._training_widget is None:
            return
        # Perform initial full sync from the first organoid tab
        if self._organoid_types:
            self._maybe_sync_organoid_tabs(source_ct=self._organoid_types[0])

    def _maybe_sync_organoid_tabs(self, source_ct=None):
        """If unified mode is on, mirror the source organoid tab to all other organoid tabs.

        If *source_ct* is not given, the currently visible tab is used.
        Does nothing if it's not an organoid tab or the guard flag is set.
        """
        if not self._unify_organoids or self._syncing_organoids:
            return
        tw = self._training_widget
        if tw is None:
            return

        # Determine source cell type
        if source_ct is None:
            source_ct = tw._current_ct()
        if source_ct is None or source_ct not in self._organoid_types:
            return  # only sync when an organoid tab is the source

        source_tab = tw.tabs.get(source_ct)
        if source_tab is None:
            return

        other_org_tabs = [
            tw.tabs.get(ct) for ct in self._organoid_types
            if ct != source_ct and ct in tw.tabs
        ]
        if not other_org_tabs:
            return

        self._syncing_organoids = True
        try:
            src_cfg = source_tab.get_config()
            src_strat = getattr(
                getattr(source_tab, "_per_tab_strategy_combo", None),
                "currentText", lambda: None
            )()
            per_tab_strategies = self.per_tab_strategies()
            for tab in other_org_tabs:
                if tab is None:
                    continue
                tab.apply_config(src_cfg)
                per_combo = getattr(tab, "_per_tab_strategy_combo", None)
                if per_combo is not None and src_strat and src_strat in per_tab_strategies:
                    per_combo.blockSignals(True)
                    per_combo.setCurrentText(src_strat)
                    per_combo.blockSignals(False)
                    params_snap = self.metadata_loader.behav3d_parameters.get("apoc", {})
                    tab.rebuild_instance_controls(strategy=src_strat, initial_params=params_snap)
                # Mirror instance segmentation parameter values from source
                for attr in (
                    "prob_mask_threshold_spin", "prob_seed_threshold_spin",
                    "edt_threshold_spin", "segment_size_min_spin", "opening_nr_pixels_spin",
                ):
                    src_w = getattr(source_tab, attr, None)
                    dst_w = getattr(tab, attr, None)
                    if src_w is not None and dst_w is not None:
                        dst_w.blockSignals(True)
                        dst_w.setValue(src_w.value())
                        dst_w.blockSignals(False)
                src_fh = getattr(source_tab, "fill_holes_cb", None)
                dst_fh = getattr(tab, "fill_holes_cb", None)
                if src_fh is not None and dst_fh is not None:
                    dst_fh.blockSignals(True)
                    dst_fh.setChecked(src_fh.isChecked())
                    dst_fh.blockSignals(False)
                # Refresh preview after all updates to ensure it reflects all changes
                # (apply_config updates all config but then spinners are changed after, so we need to update preview again)
                tab._update_preview()
            # Persist mirrored destination tab values without triggering another sync cycle.
            self._save_apoc_params_to_yaml(
                updated_apoc_params=self._collect_apoc_tab_config(),
                skip_sync=True,
            )
        finally:
            self._syncing_organoids = False

    # ── Run batch segmentation ──────────────────────────────────
    def _on_run_segmentation(self, interactive=True, only_cell_types=None,
                             block=True, extra_callbacks=None, plan=None,
                             overwrite_existing=False, live_preview=None):
        """Run APOC batch segmentation.

        ``overwrite_existing`` is a per-call value (the processing queue passes
        its own); it is deliberately not read from widget state, which used to
        leak a queue run's setting into later single-cell-type runs.

        ``block=True`` (default) keeps the call synchronous so the
        processing queue and other internal callers see the original
        behaviour (no live preview, no Stop).  ``block=False`` (GUI button,
        queue) runs the work in a background worker with a
        :class:`~behav3d.napari._seg_live_run.LiveRunSession`: the manual-edit
        warning and the unsaved-work question, the Run button (the cell-type
        button for a cell-type-only run) turns into Stop, and the live preview
        when ``live_preview`` is true (``None``: the "Show live preview" box).
        ``extra_callbacks`` is the queue's chaining hook (``on_done``,
        ``on_failed``, ``on_stopped``, ``on_message``).

        Multicolor cleanup only touches the samples finished in this run, also
        after a Stop or a failure (B4).
        """
        session = None
        try:
            md = self.metadata_loader.metadata
            if md is None:
                self.log("\u26a0\ufe0f No metadata loaded.")
                fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
                return

            rc = getattr(self, "run_controls", None)
            if not block and (self._bg.is_running() or (rc is not None and rc.is_busy())):
                self.log("\u26a0\ufe0f An APOC run is already in progress.")
                fire_extra_callback(extra_callbacks, "on_failed", "already running")
                return

            if interactive and refuse_if_busy(
                self, "starting APOC segmentation", bg=self._bg,
                extra_callbacks=extra_callbacks,
            ):
                return

            import threading

            from behav3d.core.live_run import RunLedger, RunOutcome
            from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

            output_dir = Path(self.metadata_loader.output_dir)
            strategy = self._current_global_strategy()

            # ---- Overwrite check (interactive). The cell-type button asks in
            # ``_on_global_run_instance`` and passes its plan (or ``None`` when
            # nothing existed, and then this scan finds nothing to ask either).
            if plan is None and interactive:
                plan, cancelled = _prompt_segmentation_plan(
                    self, md, output_dir,
                    list(only_cell_types) if only_cell_types else list(self.all_cell_types or []),
                    title="Existing APOC Segmentations", name="APOC",
                    include_dead=False if only_cell_types else None,
                )
                if cancelled:
                    fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                    return
                if plan is not None and not plan.any_work():
                    _restore_complete_output_paths(
                        self,
                        list(only_cell_types) if only_cell_types else list(self.all_cell_types or []),
                        dead_mask=False if only_cell_types else None,
                    )
                    fire_extra_callback(extra_callbacks, "on_done", None)
                    return

            # Timepoint range (the "Apply" panel's, for all cell types and one alike)
            use_all = self.check_process_all.isChecked()
            t_start = self.spin_t_start.value()
            t_end = self.spin_t_end.value()

            if use_all:
                timepoint_range = None
            else:
                if t_start > t_end:
                    self.log("Error: Start timepoint must be <= End timepoint.")
                    fire_extra_callback(extra_callbacks, "on_failed", "bad timepoint range")
                    return
                timepoint_range = (t_start, t_end)

            # Collect APOC config from the training widget tabs (Qt thread).
            # Goes through the shared collector so an unchosen "all
            # channels" state is never written to YAML; the backend then
            # falls back to each classifier's own header metadata.
            apoc_config = self._collect_apoc_tab_config()

            # Save all parameters safely
            self._save_apoc_params_to_yaml(updated_apoc_params=apoc_config)

            # GUI-side compatibility preflight: ensure classifier headers can drive predict(image=...).
            incompatible = self._apoc_preflight_classifier_headers(
                output_dir, md, only_cell_types=only_cell_types,
            )
            if incompatible:
                self.log("❌ APOC classifier preflight failed. Incompatible classifier header(s):")
                for ct, fname, reason, header_spec in incompatible:
                    shown = header_spec if header_spec else "<empty>"
                    self.log(f"   - {ct} ({fname}): {reason}. header feature_specification='{shown}'")
                self.log("Please retrain the listed classifier(s) from the GUI and run batch segmentation again.")
                fire_extra_callback(
                    extra_callbacks, "on_failed", "incompatible APOC classifier header(s)",
                )
                return

            overwrite_val = bool(overwrite_existing)

            # ---- Live run session (asynchronous runs): manual-edit warning
            # (after the outputs prompt), then the unsaved-work question.
            if not block:
                session = _new_live_session(
                    self, method="APOC", page_key="apoc", interactive=interactive,
                    live_preview=live_preview, extra_callbacks=extra_callbacks,
                )
                plan = session.prepare(
                    plan, metadata=md, out_dir=output_dir, cell_types=None,
                    only_cell_types=only_cell_types,
                    run_params={"timepoint_range": timepoint_range, "overwrite": overwrite_val},
                )
                if plan is None:
                    fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                    return

            self.log(f"Starting APOC batch segmentation ({strategy})...")

            self._apply_apoc_gpu_selection(log_message=False)

            metadata_csv = self.metadata_loader.behav3d_parameters.get("paths", {}).get("metadata_csv", "")

            per_ct_strategies = None
            from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget as _ATW
            from behav3d.preprocessing.segmentation.apoc_train import SHARED_CLASSIFIER as _SHARED_TAB
            classifier_mode = self._apoc_classifier_mode()
            if classifier_mode == "shared":
                self.log("  Classifier mode: one shared classifier for all cell types.")
            if strategy == _ATW.ADVANCED_STRATEGY and self._training_widget is not None:
                per_ct_strategies = {}
                for ct, tab in self._training_widget.tabs.items():
                    if ct == _SHARED_TAB:
                        continue  # not a cell type: the shared classifier's settings panel
                    per_tab_combo = getattr(tab, "_per_tab_strategy_combo", None)
                    per_ct_strategies[ct] = (
                        per_tab_combo.currentText() if per_tab_combo is not None
                        else self.per_tab_strategies()[0]
                    )
                apoc_dict = self.metadata_loader.behav3d_parameters.setdefault("apoc", {})
                apoc_dict["per_ct_strategies"] = per_ct_strategies
                self._save_apoc_params_to_yaml()
                strat_summary = ", ".join(f"{k}:{v[:4]}" for k, v in per_ct_strategies.items())
                self.log(f"  Advanced strategies: {strat_summary}")

            n_workers_val = self.spin_workers.value()
            gpu_device_val = self._selected_gpu_device_name()

            # The run's events go to the session's ledger (a plain one for the
            # synchronous path): it knows which samples finished (B4, R-22).
            ledger = session.events if session is not None else RunLedger()
            stop = session.stop if session is not None else None
            entered = threading.Event()
            after_failure = {}

            def _finalize(updated):
                # Multicolor overlap cleanup (samples finished in this run only)
                # and the metadata CSV write are file I/O: keep them on the worker.
                return _finalize_segmentation_metadata(
                    updated, output_dir, metadata_csv, self.log,
                    skip_unified=False, touched_cell_types=only_cell_types,
                    samples=ledger.finished_samples(None),
                )

            def _do_apoc(progress_cb=None):
                entered.set()
                try:
                    updated = run_apoc_segmentation(
                        output_dir=str(output_dir),
                        metadata=md,
                        metadata_csv_path=metadata_csv,
                        timepoint_range=timepoint_range,
                        apoc_config=apoc_config,
                        overwrite_existing=overwrite_val,
                        plan=plan,
                        n_workers=n_workers_val,
                        gpu_device=gpu_device_val,
                        apoc_strategy=strategy,
                        per_ct_strategies=per_ct_strategies,
                        only_cell_types=only_cell_types,
                        classifier_mode=classifier_mode,
                        events=ledger,
                        stop=stop,
                    )
                except Exception:
                    # The samples finished before the failure keep their results (R-22).
                    try:
                        after_failure["metadata"] = _finalize(_with_finished_paths(md, ledger))
                    except Exception as e:
                        self.log(f"Warning: could not save the finished samples: {e}")
                    raise
                return _finalize(updated)

            def _apply_apoc_result(updated_metadata):
                if updated_metadata is not None:
                    self.metadata_loader.metadata = updated_metadata
                self.log("✅ APOC batch segmentation finished!")
                _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
                if interactive:
                    self._prompt_visualize_after_apoc_segmentation()

            def _apply_after_failure():
                if after_failure.get("metadata") is not None:
                    self.metadata_loader.metadata = after_failure["metadata"]
                    _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")

            if block:
                try:
                    result = _do_apoc(progress_cb=None)
                    _apply_apoc_result(result)
                    fire_extra_callback(extra_callbacks, "on_done", result)
                except Exception as e:
                    traceback.print_exc()
                    self.log(f"❌ Error during APOC segmentation: {e}")
                    _apply_after_failure()
                    fire_extra_callback(extra_callbacks, "on_failed", str(e))
                return

            def _on_done_async(result):
                outcome = _finish_live_session(self, session)
                self._update_global_run_btn_label(None)
                if outcome is RunOutcome.STOPPED:
                    # Finished samples are saved; the session logged the Stop and
                    # told the queue (``on_stopped``). No finished dialog (R-15).
                    if result is not None:
                        self.metadata_loader.metadata = result
                    _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
                    return
                _apply_apoc_result(result)
                fire_extra_callback(extra_callbacks, "on_done", result)

            def _on_failed(err: str):
                self.log(f"❌ Error during APOC segmentation: {err}")
                _finish_live_session(self, session, err or "error")
                self._update_global_run_btn_label(None)
                _apply_after_failure()
                fire_extra_callback(extra_callbacks, "on_failed", err)

            # The button that started the run becomes Stop (D4, D10): the
            # cell-type button for a cell-type-only run, else the batch button.
            ct_btn = self._global_run_instance_btn
            stop_btn = ct_btn if (only_cell_types and not ct_btn.isHidden()) else self.btn_run_segmentation
            session.start(stop_btn)
            self.live_session = session

            self._bg.run(
                fn=_do_apoc,
                desc=f"APOC segmentation ({strategy})\u2026",
                progress_row=self.tab_progress_row,
                buttons=[],
                viewer=self.viewer,
                on_done=_on_done_async,
                on_failed=_on_failed,
                inject_progress=False,
                indeterminate=True,
            )
            if not (self._bg.is_running() or entered.is_set()):
                # BackgroundOperation's own busy guard refused it: nothing runs.
                _finish_live_session(self, session)
                self.log("\u26a0\ufe0f APOC segmentation did not start: another job is running.")
                fire_extra_callback(extra_callbacks, "on_failed", "busy")

        except Exception as e:
            traceback.print_exc()
            self.log(f"❌ Error during APOC segmentation: {e}")
            if session is not None and self.live_session is session and not self._bg.is_running():
                _finish_live_session(self, session, str(e) or "error")  # Stop -> Run again
            fire_extra_callback(extra_callbacks, "on_failed", str(e))


class ConvPaintWidget(QWidget):
    """ConvPaint (DL pixel classifier) segmentation page.

    Mirrors :class:`APOCWidget` for the unified ConvPaint backbone:
    a single multi-class model annotated through the legend tab inside the
    embedded :class:`ConvPaintTrainingWidget` (which is built lazily after
    the user generates training data because it needs ``all_images``).

    The plugin wraps device selection, batch run options, per-cell-type
    strategy snapshots and queueing on top of the training widget — the
    training widget itself handles all label/strategy UI through its
    ``per_cell_type_strategy=True`` constructor flag.
    """

    @classmethod
    def all_strategies(cls):
        from behav3d.preprocessing.segmentation.convpaint_train import (
            ConvPaintTrainingWidget as _CTW,
        )
        return list(_CTW.STRATEGIES) + [_CTW.ADVANCED_STRATEGY]

    @classmethod
    def per_tab_strategies(cls):
        from behav3d.preprocessing.segmentation.convpaint_train import (
            ConvPaintTrainingWidget as _CTW,
        )
        return list(_CTW.STRATEGIES)

    def __init__(
        self,
        viewer,
        metadata_loader,
        log_callback=None,
        parent=None,
        switch_to_visualization_callback=None,
        tab_progress_row=None,
    ):
        super().__init__(parent)
        self.viewer = viewer
        self.metadata_loader = metadata_loader
        self.log = log_callback or print
        self._switch_to_visualization = switch_to_visualization_callback
        self._training_widget = None
        self._is_session_active = False
        self._all_images_cache = None
        self.all_cell_types = []           # set when metadata loaded
        # Background-execution infrastructure (shared progress row).
        self.tab_progress_row = tab_progress_row
        self._bg = BackgroundOperation(self)
        self._init_ui()

    # ── UI construction ──────────────────────────────────────────
    def _init_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(0)

        content = QWidget()
        content.setMinimumWidth(0)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        info = QLabel(
            "<b>ConvPaint Pixel Classifier.</b> "
            "Uses <tt>napari-convpaint</tt> + a deep feature extractor "
            "(VGG/DINOv2/...) to train a single multi-class classifier "
            "for all cell types at once."
        )
        info.setWordWrap(True)
        info.setMinimumWidth(0)
        info.setStyleSheet("color: #888; font-size: 11px; padding: 4px 0 6px 0;")
        layout.addWidget(info)

        pc = _cfg_get(self.metadata_loader.behav3d_parameters, "pixel_classifier", {}) or {}

        # ── Device selection (PyTorch / CUDA) ─────────────────────
        # Seeded from the saved value; the torch probe (and, when nothing is
        # saved, ``_default_device()``) is deferred to ``_ensure_torch_devices``
        # so building this page at startup costs no torch import.
        self._torch_devices_loaded = False
        self._saved_device_pref = str(pc.get("convpaint_device", "")).strip()
        gpu_row = QHBoxLayout()
        gpu_row.addWidget(QLabel("Device:"))
        self.combo_gpu_device = QComboBox()
        self.combo_gpu_device.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        _seed_device_combo(self.combo_gpu_device, self._saved_device_pref)
        gpu_row.addWidget(self.combo_gpu_device, stretch=1)
        gpu_row.addStretch()
        layout.addLayout(gpu_row)

        # ── Training section (embedded ConvPaintTrainingWidget) ──
        self.training_group = QGroupBox("🎯 ConvPaint Classifier Training")
        self.training_layout = QVBoxLayout(self.training_group)
        self.training_layout.setContentsMargins(4, 4, 4, 4)

        train_ctrl_lay = QHBoxLayout()
        train_ctrl_lay.addWidget(QLabel("Examples/sample:"))
        self.spin_examples = QSpinBox()
        self.spin_examples.setValue(int(pc.get("examples_per_sample", 3)))
        self.spin_examples.setRange(1, 10)
        self.spin_examples.setMaximumWidth(70)
        train_ctrl_lay.addWidget(self.spin_examples)

        self.btn_load_training = QPushButton("Generate Training Data")
        self.btn_load_training.setToolTip(
            "Clears viewer and loads selected timepoints for unified ConvPaint labeling"
        )
        self.btn_load_training.setStyleSheet(
            "background-color: #007bff; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 6px;"
        )
        self.btn_load_training.clicked.connect(
            lambda _: self._on_load_training_clicked(interactive=True)
        )
        train_ctrl_lay.addStretch()
        self.training_layout.addLayout(train_ctrl_lay)
        # On its own line so the page fits a narrow dock.
        self.training_layout.addWidget(self.btn_load_training)

        # Legend container for ConvPaint
        self.legend_container = QWidget()
        # A wide legend clips itself instead of widening (and clipping) the whole page.
        self.legend_container.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.legend_container.setLayout(QVBoxLayout())
        self.legend_container.layout().setContentsMargins(0, 0, 0, 0)
        self.legend_container.setVisible(False)
        self.training_layout.addWidget(self.legend_container)

        self.training_placeholder = QLabel(
            "Load metadata and click <b>Generate Training Data</b> to enable "
            "ConvPaint classifier training."
        )
        self.training_placeholder.setWordWrap(True)
        self.training_placeholder.setStyleSheet("color:#888; font-style:italic; padding:10px;")
        self.training_layout.addWidget(self.training_placeholder)

        layout.addWidget(self.training_group)

        # ── Pinned "Training" panel: filled with the training widget's
        # Train / Re-run preview / Save buttons once it exists ──
        # Folded, it shows only "💾 Save User Labels" and "▶ Train Classifier".
        self.training_panel = _ActionPanel("Training", "convpaint_training")
        self.training_panel.setVisible(False)

        # ── Pinned "Apply" panel: batch segmentation. Folded, it shows only the
        # run button; its header lists the timepoints and workers. ──
        self.apply_panel = _ActionPanel("Apply", "convpaint_apply", default_open=False)

        self.check_process_all = QCheckBox("Process ALL timepoints")
        self.check_process_all.setChecked(True)

        self.spin_t_start = QSpinBox()
        self.spin_t_start.setRange(0, 99999)
        self.spin_t_start.setValue(0)
        self.spin_t_end = QSpinBox()
        self.spin_t_end.setRange(0, 99999)
        self.spin_t_end.setValue(100)
        self.tp_widget = _timepoint_range_row(self.spin_t_start, self.spin_t_end)

        def _toggle_tp(_state):
            self.tp_widget.setVisible(not self.check_process_all.isChecked())
        self.check_process_all.stateChanged.connect(_toggle_tp)
        _toggle_tp(None)

        n_cores = os.cpu_count() or 4
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, n_cores - 1))
        self.spin_workers.setValue(1)
        self.apply_panel.add_row(_timepoints_workers_row(
            self.check_process_all, self.spin_workers,
            "Number of samples segmented in parallel by the batch run(s) below.",
        ))
        self.apply_panel.add_row(self.tp_widget)

        # Overwrite is decided by the Run confirmation dialog (interactive) or
        # by the queue's skip_existing setting -- no redundant checkbox.
        self._overwrite_existing = False

        self.btn_run_segmentation = QPushButton("▶ Run ConvPaint Batch Segmentation")
        self.btn_run_segmentation.setStyleSheet(
            "QPushButton { background: #007bff; color: white; font-weight: bold; "
            "font-size: 12px; border-radius: 4px; padding: 6px 3px; } "  # fits beside "+🛒"
            "QPushButton:hover { background: #0069d9; }"
        )

        self.btn_queue_segment = QPushButton("+🛒")
        self.btn_queue_segment.setFixedSize(34, 28)
        self.btn_queue_segment.setToolTip("Add ConvPaint Segmentation to Queue")
        self.btn_queue_segment.setStyleSheet(
            "QPushButton { background: #1a1a2e; color: #ffc107; border: 1px solid #ffc107; "
            "border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
        )

        # "Show live preview" under the timepoint rows; "Follow latest" under Run.
        rc = _make_run_controls(self, "convpaint", self.btn_run_segmentation)
        # Connected after the run controls, which handle a click on Stop first.
        self.btn_run_segmentation.clicked.connect(self._on_run_button_clicked)
        self.apply_panel.add_row(rc.live_preview_box)
        self.apply_panel.add_row(self.btn_run_segmentation, self.btn_queue_segment, main=True)
        _add_follow_row(self.apply_panel, rc)
        _bind_apply_summary(self.apply_panel, self.check_process_all,
                            self.spin_t_start, self.spin_t_end, self.spin_workers,
                            live_preview_box=rc.live_preview_box)

        layout.addStretch()
        scroll.setWidget(content)
        content.setStyleSheet(_NARROW_SETTINGS_QSS)  # narrower spin boxes: fits the dock

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        _pin_panels(outer, scroll, self.training_panel, self.apply_panel)

        # ── Auto-save bindings ───────────────────────────────────
        self.spin_examples.valueChanged.connect(lambda _: self._save_params_to_yaml())
        self.spin_workers.valueChanged.connect(lambda _: self._save_params_to_yaml())
        self.combo_gpu_device.currentTextChanged.connect(lambda _: self._save_params_to_yaml())
        self.check_process_all.stateChanged.connect(lambda _: self._save_params_to_yaml())
        self.spin_t_start.valueChanged.connect(lambda _: self._save_params_to_yaml())
        self.spin_t_end.valueChanged.connect(lambda _: self._save_params_to_yaml())

    # ── Helpers ──────────────────────────────────────────────────
    def showEvent(self, event):
        super().showEvent(event)
        if not any_background_work():  # importing torch beside a job can crash
            self._ensure_torch_devices()

    def _ensure_torch_devices(self):
        """Fill the device combo from a real torch probe, once.

        With no saved preference this also applies ``_default_device()`` --
        which is what the eager version used to do at construction time.
        """
        if self._torch_devices_loaded:
            return
        self._torch_devices_loaded = True
        try:
            want = self._saved_device_pref
            if not want:
                from behav3d.preprocessing.segmentation.convpaint_train import (
                    _default_device,
                )
                want = _default_device()
            _populate_device_combo(self.combo_gpu_device, want)
        except Exception as e:  # pragma: no cover - torch/driver specific
            self.log(f"⚠️ Could not enumerate torch devices: {e}")

    def _selected_device(self):
        return str(self.combo_gpu_device.currentData() or "auto")

    def _prompt_visualize_after_segmentation(self):
        res = QMessageBox.question(
            self,
            "Segmentation Finished",
            "Batch segmentation finished successfully! \n\n"
            "Do you want to switch to the Visualization Tab and see the segments?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if res != QMessageBox.Yes:
            return
        if callable(self._switch_to_visualization):
            self._switch_to_visualization()
        else:
            self.log("  Visualization tab callback unavailable.")

    # ── Training widget signal slots ─────────────────────────────
    def _on_training_started(self, cell_types_to_train):
        self._ensure_torch_devices()
        device = self._selected_device()
        self.log(f"🖥️ ConvPaint training device: {device}")
        self.log(f"▶ Starting ConvPaint training for: {cell_types_to_train}")

    def _on_training_finished(self, cell_types_to_train, _result):
        self._reorder_training_layers()
        self.log("✅ ConvPaint training process completed.")

    def _on_instance_preview_started(self, ct):
        tw = self._training_widget
        strategy = tw._resolve_strategy(ct) if tw is not None else ""
        self.log(f"🔍 Running instance segmentation preview for '{ct}' (strategy: {strategy})...")

    def _on_instance_preview_finished(self, ct):
        self._reorder_training_layers()

    def _on_training_widget_strategy_changed(self, strategy):
        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        pc["convpaint_strategy"] = str(strategy)
        self._save_params_to_yaml()

    def _reorder_training_layers(self):
        if self._training_widget is None:
            return
        try:
            from behav3d.preprocessing.segmentation.convpaint_train import (
                _reorder_convpaint_layers,
            )
            tw = self._training_widget
            _reorder_convpaint_layers(
                self.viewer,
                [ct for ct in tw._tab_cell_types if ct != "dead"],
                has_death=tw.has_death,
            )
        except Exception as e:
            self.log(f"⚠️ Could not reorder ConvPaint training layers: {e}")

    # ── Metadata update (rebuilds nothing until training data is loaded) ──
    def _on_metadata_updated(self):
        """Called when metadata is loaded/updated.

        Mirrors the APOC behaviour: build a parameter-only
        :class:`ConvPaintTrainingWidget` with ``all_images=[]`` immediately so
        the user can tune every segmentation parameter (strategy, EDT
        threshold, min segment size, …) even before training data is loaded.
        Training and preview buttons are disabled in this mode; they become
        fully active once the user clicks *Generate Training Data*.
        """
        # Tear down any existing widget (stale session or previous metadata).
        if self._training_widget is not None:
            try:
                self._training_widget.cleanup()
            except Exception:
                pass
            # Its Train / Re-run preview / Save buttons sit in the "Training" panel.
            self.training_panel.clear()
            self.training_panel.setVisible(False)
            self.training_layout.removeWidget(self._training_widget)
            self._training_widget.hide()
            self._training_widget.deleteLater()
            self._training_widget = None

        self._is_session_active = False
        self._all_images_cache = None

        md = self.metadata_loader.metadata
        if md is None:
            self.all_cell_types = []
            if self.training_placeholder.parent() is None:
                self.training_layout.addWidget(self.training_placeholder)
            self.training_placeholder.show()
            return

        from behav3d.core.metadata import (
            detect_organoid_types_from_metadata,
            detect_immune_cell_types_from_metadata,
            detect_other_cell_types_from_metadata,
            has_dead_channel,
        )
        from behav3d.preprocessing.segmentation.convpaint_train import (
            _filter_merge_types,
            ConvPaintTrainingWidget,
            DEFAULT_STRATEGY,
            _normalize_strategy,
        )

        organoid_types = _filter_merge_types(detect_organoid_types_from_metadata(md))
        immune_types   = _filter_merge_types(detect_immune_cell_types_from_metadata(md))
        other_types    = _filter_merge_types(detect_other_cell_types_from_metadata(md))
        all_cell_types = organoid_types + immune_types + other_types
        has_death      = has_dead_channel(md)
        self.all_cell_types = list(all_cell_types)

        if not all_cell_types:
            if self.training_placeholder.parent() is None:
                self.training_layout.addWidget(self.training_placeholder)
            self.training_placeholder.show()
            return

        # Hide the placeholder now that we will embed the real widget.
        if self.training_placeholder.parent() is not None:
            self.training_layout.removeWidget(self.training_placeholder)
            self.training_placeholder.hide()

        output_dir = Path(self.metadata_loader.output_dir)
        pixel_class_outdir = output_dir / "images" / "PixelClassification"
        pixel_class_outdir.mkdir(parents=True, exist_ok=True)

        params      = self.metadata_loader.behav3d_parameters
        ip          = dict(params.get("pixel_classifier", {}) or {})
        ip["convpaint_device"] = self._selected_device()
        cp_strategy = _normalize_strategy(ip.get("convpaint_strategy", DEFAULT_STRATEGY))

        if "pixel_distance_xy" in md.columns and "distance_unit" in md.columns:
            _unit = str(md["distance_unit"].iloc[0])
            _xy_from_md = convert_distance(float(md["pixel_distance_xy"].iloc[0]), _unit)
            _z_from_md  = convert_distance(float(md["pixel_distance_z"].iloc[0]),  _unit)
        else:
            _xy_from_md = None
            _z_from_md  = None
        _pixel_sizes = {
            "xy_um": ip.get("pixel_size_xy") or ip.get("pixel_size_xy_um") or _xy_from_md,
            "z_um":  ip.get("pixel_size_z")  or ip.get("pixel_size_z_um")  or _z_from_md,
        }

        self._training_widget = ConvPaintTrainingWidget(
            viewer=self.viewer,
            all_images=[],          # no training data yet — parameter-only mode
            pixel_class_outdir=str(pixel_class_outdir),
            all_cell_types=all_cell_types,
            has_death=has_death,
            initial_params=ip,
            on_params_changed=self._save_params_to_yaml,
            convpaint_strategy=cp_strategy,
            unified_input_channels=[],
            death_input_channels=[],
            pixel_sizes=_pixel_sizes,
            per_cell_type_strategy=True,
            show_device=False,
            external_log=self.log,
            external_action_buttons=True,  # Train / Re-run preview / Save: the "Training" panel
        )
        if self._training_widget.strategy_combo is not None:
            self._training_widget.strategy_combo.setCurrentText(cp_strategy)

        # Disable training/preview controls — images are not loaded yet.
        _no_data_tip = (
            "Training data not loaded. Click 'Generate Training Data' above to enable."
        )
        self._training_widget.btn_train.setEnabled(False)
        self._training_widget.btn_train.setToolTip(_no_data_tip)
        self._training_widget.btn_rerun_preview.setEnabled(False)
        self._training_widget.btn_rerun_preview.setToolTip(_no_data_tip)
        for tab in self._training_widget.tabs.values():
            if hasattr(tab, "btn_preview") and tab.btn_preview is not None:
                tab.btn_preview.setEnabled(False)
                tab.btn_preview.setToolTip(_no_data_tip)

        # Disable training-specific parameter groups (Feature Extractor,
        # Classifier, tiling) — the user only needs the segmentation
        # post-processing parameters (EDT, probability, watershed) here.
        self._training_widget.disable_training_params()

        # Wire only the parameter-persistence signal (training signals are
        # connected later in _on_load_training_clicked when images are loaded).
        self._training_widget.strategy_changed.connect(
            self._on_training_widget_strategy_changed
        )

        self.training_layout.addWidget(self._training_widget)
        self._fill_training_panel(self._training_widget)

    # ── Generate Training Data ───────────────────────────────────
    def _on_load_training_clicked(self, interactive=True, block=False, extra_callbacks=None):
        """Generate (or load cached) ConvPaint training data.

        Same three phases as :meth:`APOCWidget._on_load_training_clicked`: prompt
        and snapshot on the GUI thread, image I/O and label restore on a worker
        (:func:`build_convpaint_training_payload`), viewer / widget updates back
        on the GUI thread (:meth:`_apply_training_payload`).
        """
        if interactive and refuse_if_busy(
            self, "loading training data", bg=getattr(self, "_bg", None),
            extra_callbacks=extra_callbacks,
        ):
            return
        self._ensure_torch_devices()
        try:
            md = self.metadata_loader.metadata
            if md is None:
                self.log("⚠️ Cannot generate training data: No metadata loaded.")
                fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
                return

            if not block and self._bg.is_running():
                self.log("⚠️ Training data is already being generated.")
                fire_extra_callback(extra_callbacks, "on_failed", "already running")
                return

            self.log("Loading ConvPaint training data...")

            from behav3d.core.metadata import (
                detect_organoid_types_from_metadata,
                detect_immune_cell_types_from_metadata,
                detect_other_cell_types_from_metadata,
            )
            from behav3d.preprocessing.segmentation.convpaint_train import _filter_merge_types

            output_dir = Path(self.metadata_loader.output_dir)

            organoid_types = _filter_merge_types(
                detect_organoid_types_from_metadata(md)
            )
            immune_types = _filter_merge_types(
                detect_immune_cell_types_from_metadata(md)
            )
            other_types = _filter_merge_types(
                detect_other_cell_types_from_metadata(md)
            )

            # Persist examples/sample before loading.
            pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
            pc["examples_per_sample"] = int(self.spin_examples.value())
            self._save_params_to_yaml()

            # Decide load-existing vs regenerate via interactive prompt.
            pixel_class_outdir = output_dir / "images" / "PixelClassification"
            image_outpath = pixel_class_outdir / "PixelClassifier_Images.zarr"

            overwrite_images = False
            if image_outpath.exists():
                if interactive:
                    try:
                        import zarr as _zarr
                        _cached = _zarr.open(str(image_outpath), mode="r")
                        # ConvPaint saves as (C, T, Z, Y, X) → shape[1] = image count
                        saved_image_count = _cached.shape[1] if len(_cached.shape) > 1 else _cached.shape[0]
                        del _cached
                    except Exception:
                        saved_image_count = None

                    examples_per_sample = self.spin_examples.value()
                    from behav3d.napari._training_data import describe_new_training_images
                    new_images = describe_new_training_images(md, examples_per_sample)
                    if saved_image_count is not None:
                        msg = (
                            f"Training data already exists with {saved_image_count} images.\n\n"
                            f"Currently selected: {new_images}.\n\n"
                            "Overwrite with new training data, or load the existing data?"
                        )
                    else:
                        msg = (
                            "Training data already exists.\n\n"
                            f"Currently selected: {new_images}.\n\n"
                            "Overwrite with new training data, or load the existing data?"
                        )
                    box = QMessageBox(self)
                    box.setWindowTitle("Training Data Detected")
                    box.setText(msg)
                    btn_generate = box.addButton("Generate New", QMessageBox.AcceptRole)
                    btn_load = box.addButton("Load Existing", QMessageBox.YesRole)
                    btn_cancel = box.addButton("Cancel", QMessageBox.RejectRole)
                    box.exec_()
                    clicked = box.clickedButton()
                    if clicked is btn_cancel:
                        self.log("Action cancelled.")
                        fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                        return
                    overwrite_images = (clicked is btn_generate)
                else:
                    overwrite_images = False

            from behav3d.napari._training_data import (
                build_convpaint_training_payload, run_training_data_job, training_data_key,
            )

            snap = {
                "metadata": md.copy(),
                "output_dir": output_dir,
                "examples_per_sample": int(self.spin_examples.value()),
                "organoid_types": organoid_types,
                "immune_types": immune_types,
                "other_types": other_types,
                "overwrite_images": overwrite_images,
            }
            key_at_start = training_data_key(self.metadata_loader)

            run_training_data_job(
                self,
                desc=("Generating ConvPaint training data…" if overwrite_images
                      else "Loading ConvPaint training data…"),
                builder=build_convpaint_training_payload,
                snap=snap,
                apply=self._apply_training_payload,
                extra_callbacks=extra_callbacks,
                block=block,
                buttons=[self.btn_load_training],
                stale_check=lambda: training_data_key(self.metadata_loader) != key_at_start,
                failure_prefix="❌ Error during ConvPaint training data generation",
            )

        except Exception as e:
            traceback.print_exc()
            self.log(f"❌ Error during ConvPaint training data generation: {e}")
            fire_extra_callback(extra_callbacks, "on_failed", str(e))

    def _apply_training_payload(self, payload):
        """GUI-thread half of Generate Training Data: viewer layers + training widget.

        Returns ``False`` when nothing was applied (no images / no cell types).
        """
        from behav3d.napari._training_data import add_layer_specs
        from behav3d.preprocessing.segmentation.convpaint_train import (
            _reorder_convpaint_layers,
            ConvPaintTrainingWidget,
            DEFAULT_STRATEGY,
            _normalize_strategy,
        )

        all_cell_types = payload["all_cell_types"]
        self.all_cell_types = list(all_cell_types)
        if payload.get("empty"):
            self.log(payload["empty"])
            return False

        md = self.metadata_loader.metadata
        all_images = payload["all_images"]
        has_death = payload["has_death"]
        pixel_class_outdir = payload["pixel_class_outdir"]
        label_map = payload["label_map"]

        disconnect_all_preview_dims_listeners(self.viewer)
        clear_viewer_layers(self.viewer)

        add_layer_specs(self.viewer, payload["layers"], style_dead_pred=_set_dead_mask_layer_color)

        # Build (or rebuild) the training widget itself.
        if self._training_widget is not None:
            try:
                self._training_widget.cleanup()
            except Exception:
                pass
            # Its Train / Re-run preview / Save buttons sit in the "Training" panel.
            self.training_panel.clear()
            self.training_panel.setVisible(False)
            self.training_layout.removeWidget(self._training_widget)
            self._training_widget.hide()
            self._training_widget.deleteLater()
            self._training_widget = None

        if self.training_placeholder.parent() is not None:
            self.training_layout.removeWidget(self.training_placeholder)
            self.training_placeholder.hide()

        params = self.metadata_loader.behav3d_parameters
        ip = dict(params.get("pixel_classifier", {}) or {})
        # Keep the user-selected device in the initial params so the
        # training widget picks the same one.
        ip["convpaint_device"] = self._selected_device()
        cp_strategy = _normalize_strategy(
            ip.get("convpaint_strategy", DEFAULT_STRATEGY)
        )

        if md is not None and "pixel_distance_xy" in md.columns and "distance_unit" in md.columns:
            _unit = str(md["distance_unit"].iloc[0])
            _xy_from_md = convert_distance(float(md["pixel_distance_xy"].iloc[0]), _unit)
            _z_from_md  = convert_distance(float(md["pixel_distance_z"].iloc[0]),  _unit)
        else:
            _xy_from_md = None
            _z_from_md  = None
        _pixel_sizes = {
            "xy_um": ip.get("pixel_size_xy") or ip.get("pixel_size_xy_um") or _xy_from_md,
            "z_um":  ip.get("pixel_size_z")  or ip.get("pixel_size_z_um")  or _z_from_md,
        }

        self._training_widget = ConvPaintTrainingWidget(
            viewer=self.viewer,
            all_images=all_images,
            pixel_class_outdir=str(pixel_class_outdir),
            all_cell_types=all_cell_types,
            has_death=has_death,
            initial_params=ip,
            on_params_changed=self._save_params_to_yaml,
            convpaint_strategy=cp_strategy,
            unified_input_channels=payload["unified_input_channels"],
            death_input_channels=payload["death_input_channels"],
            pixel_sizes=_pixel_sizes,
            per_cell_type_strategy=True,
            show_device=False,
            external_log=self.log,
            external_action_buttons=True,  # Train / Re-run preview / Save: the "Training" panel
        )
        if self._training_widget.strategy_combo is not None:
            self._training_widget.strategy_combo.setCurrentText(cp_strategy)

        # Wire signals.
        tw = self._training_widget
        tw.training_started.connect(self._on_training_started)
        tw.training_finished.connect(self._on_training_finished)
        tw.instance_preview_started.connect(self._on_instance_preview_started)
        tw.instance_preview_finished.connect(self._on_instance_preview_finished)
        tw.strategy_changed.connect(self._on_training_widget_strategy_changed)

        self.training_layout.addWidget(self._training_widget)
        self._fill_training_panel(self._training_widget)
        self.training_panel.setVisible(True)

        self._all_images_cache = all_images
        self._is_session_active = True

        _reorder_convpaint_layers(self.viewer, all_cell_types, has_death=has_death)

        # Show AnnotationLegendTab
        while self.legend_container.layout().count():
            child = self.legend_container.layout().takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        legend = AnnotationLegendTab(self.viewer, label_map, has_death=has_death)
        self.legend_container.layout().addWidget(legend)
        self.legend_container.setVisible(True)

        self.log("✅ ConvPaint training data generated/loaded in viewer!")
        return True

    def _save_convpaint_user_labels(self, allow_sync_fallback=False):
        """Save ConvPaint user labels to disk in the background.

        Written on this page's ``_bg``: ``cleanup_session`` rebuilds the training
        widget right after a tab exit, which must not destroy a running worker.
        """
        from behav3d.napari._training_data import start_label_save, write_label_snapshot

        tw = self._training_widget
        if tw is None:
            return False
        items = tw.snapshot_user_labels()
        if not items:
            self.log("No user label layers found in viewer to save.")
            return False
        if start_label_save(
            self._bg, items, self.log, progress_row=self.tab_progress_row, viewer=self.viewer,
        ):
            return True
        if allow_sync_fallback:
            write_label_snapshot(items, self.log)
            return True
        return False

    def _fill_training_panel(self, tw):
        """Put the training widget's Save / Train / Re-run preview buttons in the "Training" panel.

        The panel is shown once training data is loaded (the parameter-only
        widget built before that has these buttons disabled).
        """
        panel = self.training_panel
        panel.add_row(tw.btn_save_labels, main=True)
        panel.add_row(tw.btn_train, main=True)
        panel.add_row(tw.btn_rerun_preview)
        panel.add_row(tw.status_label, main=True)

    def cleanup_session(self):
        """Remove ConvPaint training layers and tear down the training widget.

        After clearing the viewer layers the parameter-only widget is restored
        (via :meth:`_on_metadata_updated`) so the user can still tune
        segmentation parameters without reloading training data.
        """
        n_removed = _remove_segmentation_layers(self.viewer)

        self._all_images_cache = None
        self._is_session_active = False

        # Delete elements inside legend_container and hide it
        while self.legend_container.layout().count():
            child = self.legend_container.layout().takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.legend_container.setVisible(False)

        # Rebuild the parameter-only widget so parameters remain tunable.
        self._on_metadata_updated()
        self.log(f"ConvPaint training session cleared ({n_removed} layers removed).")

    # ── Queue parameter snapshot ─────────────────────────────────
    def _current_global_strategy(self):
        if (
            self._training_widget is not None
            and self._training_widget.strategy_combo is not None
        ):
            return self._training_widget.strategy_combo.currentText()
        return self.all_strategies()[0]

    def validate_for_queue(self):
        """Return ``(ok, error_msg)`` for the queue-add path.

        Mirrors :meth:`APOCWidget.validate_for_queue` /
        :meth:`CellposeWidget.validate_for_queue`: refuses to enqueue a
        ConvPaint segmentation step that would immediately fail at run-time
        because metadata is missing, no output directory is set, or the
        unified ConvPaint model has not been trained yet.
        """
        md = self.metadata_loader.metadata
        if md is None:
            return False, "No metadata loaded. Please load metadata first (Data Preparation tab)."

        out_dir = self.metadata_loader.output_dir
        if not out_dir:
            return False, "No output directory established. Please set it in the Data Preparation tab."

        from behav3d.preprocessing.segmentation.convpaint_label_map import (
            unified_model_path,
        )
        pixel_class_outdir = Path(out_dir) / "images" / "PixelClassification"
        model_path = unified_model_path(pixel_class_outdir)
        if not model_path.exists():
            return False, (
                "No trained unified ConvPaint model found at\n"
                f"{model_path}\n\n"
                "Please train the classifier in the legend tab before queueing."
            )
        return True, ""

    def get_queue_params(self) -> dict:
        """Snapshot current widget state for use by the processing queue."""
        self._ensure_torch_devices()
        strategy = self._current_global_strategy()
        all_strats = self.all_strategies()
        params = {
            "strategy_index": all_strats.index(strategy) if strategy in all_strats else 0,
            "strategy_name": strategy,
            "device": self._selected_device(),
            "overwrite": self._overwrite_existing,
            "workers": self.spin_workers.value(),
            "process_all": self.check_process_all.isChecked(),
            "t_start": self.spin_t_start.value(),
            "t_end": self.spin_t_end.value(),
            "live_preview": self.run_controls.live_preview_enabled(),
        }
        if self._training_widget is not None:
            per_ct_params = {}
            per_ct_strategies = {}
            for ct, tab in self._training_widget.tabs.items():
                try:
                    per_ct_params[ct] = tab.collect_params()
                except Exception:
                    pass
                per_combo = getattr(tab, "_per_tab_strategy_combo", None)
                if per_combo is not None:
                    per_ct_strategies[ct] = per_combo.currentText()
            params["per_ct_params"] = per_ct_params
            from behav3d.preprocessing.segmentation.convpaint_train import (
                ConvPaintTrainingWidget as _CTW,
            )
            if strategy == _CTW.ADVANCED_STRATEGY:
                params["per_ct_strategies"] = per_ct_strategies
        return params

    # ── Parameter persistence ────────────────────────────────────
    def _save_params_to_yaml(self, updated_params=None):
        """Save ConvPaint-related parameters into ``behav3d_parameters.yml``.

        Accepts an optional ``updated_params`` dict from the training widget
        (``on_params_changed`` callback) — those are merged into the
        ``pixel_classifier`` section since ConvPaint uses ``convpaint_*``
        keys at that level.
        """
        out_dir = self.metadata_loader.output_dir
        if not out_dir:
            return

        pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
        if isinstance(updated_params, dict):
            pc.update(updated_params)

        if hasattr(self, "spin_examples") and self.spin_examples is not None:
            pc["examples_per_sample"] = self.spin_examples.value()
        if hasattr(self, "combo_gpu_device") and self.combo_gpu_device is not None:
            pc["convpaint_device"] = self._selected_device()
        if (
            self._training_widget is not None
            and self._training_widget.strategy_combo is not None
        ):
            pc["convpaint_strategy"] = self._training_widget.strategy_combo.currentText()
        if hasattr(self, "spin_workers") and hasattr(self, "check_process_all"):
            pc["convpaint_workers"] = self.spin_workers.value()
            pc["convpaint_process_all"] = self.check_process_all.isChecked()
            pc["convpaint_t_start"] = self.spin_t_start.value()
            pc["convpaint_t_end"] = self.spin_t_end.value()

        params_path = Path(out_dir) / "behav3d_parameters.yml"
        try:
            with open(params_path, "w") as f:
                yaml.safe_dump(self.metadata_loader.behav3d_parameters, f, sort_keys=False)
        except Exception as e:
            self.log(f"Warning: Could not save parameters: {e}")

    # ── Run batch segmentation ───────────────────────────────────
    def _on_run_button_clicked(self, *_):
        """"▶ Run ConvPaint Batch Segmentation". During a run the button reads
        Stop: ``run_controls`` (connected first) handles that click."""
        if self.run_controls.is_busy():
            return
        self._on_run_segmentation(interactive=True, block=False)

    def _on_run_segmentation(self, interactive=True, only_cell_types=None,
                             block=True, extra_callbacks=None, plan=None,
                             overwrite_existing=False, live_preview=None):
        """Run ConvPaint batch segmentation.

        ``overwrite_existing`` is a per-call value (see the APOC counterpart).

        ``block=True`` (default) is synchronous so the processing queue
        sees unchanged behaviour (no live preview, no Stop).  ``block=False``
        (GUI button, queue) runs the work in a background worker with a
        :class:`~behav3d.napari._seg_live_run.LiveRunSession` (manual-edit
        warning, unsaved-work question, Run -> Stop, live preview when
        ``live_preview`` is true; ``None``: the "Show live preview" box).
        ``extra_callbacks`` is the queue's chaining hook (``on_done``,
        ``on_failed``, ``on_stopped``, ``on_message``). ConvPaint runs no
        multicolor cleanup (its unified model's masks are already exclusive).
        """
        if interactive and refuse_if_busy(
            self, "starting ConvPaint segmentation", bg=self._bg,
            extra_callbacks=extra_callbacks,
        ):
            return
        self._ensure_torch_devices()
        session = None
        try:
            md = self.metadata_loader.metadata
            if md is None:
                self.log("⚠️ No metadata loaded.")
                fire_extra_callback(extra_callbacks, "on_failed", "no metadata loaded")
                return

            rc = getattr(self, "run_controls", None)
            if not block and (self._bg.is_running() or (rc is not None and rc.is_busy())):
                self.log("⚠️ A ConvPaint run is already in progress.")
                fire_extra_callback(extra_callbacks, "on_failed", "already running")
                return

            import threading

            from behav3d.core.live_run import RunLedger, RunOutcome
            from behav3d.preprocessing.segmentation.convpaint_segment import (
                run_convpaint_segmentation,
            )

            output_dir = Path(self.metadata_loader.output_dir)
            pixel_class_outdir = output_dir / "images" / "PixelClassification"

            # ---- Overwrite check (batch only) ---------------------------
            if plan is None and interactive and only_cell_types is None:
                plan, cancelled = _prompt_segmentation_plan(
                    self, md, output_dir, list(self.all_cell_types or []),
                    title="Existing ConvPaint Segmentations", name="ConvPaint",
                )
                if cancelled:
                    fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                    return
                if plan is not None and not plan.any_work():
                    _restore_complete_output_paths(
                        self, list(self.all_cell_types or []), dead_mask=None,
                    )
                    fire_extra_callback(extra_callbacks, "on_done", None)
                    return

            # Quick preflight: a unified ConvPaint model must exist.
            from behav3d.preprocessing.segmentation.convpaint_label_map import (
                unified_model_path,
            )
            if not unified_model_path(pixel_class_outdir).exists():
                self.log(
                    "❌ No trained unified ConvPaint model found at "
                    f"{unified_model_path(pixel_class_outdir)}. Train the classifier first."
                )
                fire_extra_callback(extra_callbacks, "on_failed", "no trained model")
                return

            strategy = self._current_global_strategy()

            if self.check_process_all.isChecked():
                timepoint_range = None
            else:
                t_start = self.spin_t_start.value()
                t_end = self.spin_t_end.value()
                if t_start > t_end:
                    self.log("Error: Start timepoint must be <= End timepoint.")
                    fire_extra_callback(extra_callbacks, "on_failed", "bad timepoint range")
                    return
                timepoint_range = (t_start, t_end)

            # Collect convpaint_config from training widget tabs (Qt thread).
            convpaint_config = {}
            if self._training_widget is not None:
                for tab in self._training_widget.tabs.values():
                    try:
                        convpaint_config.update(tab.collect_params() or {})
                    except Exception:
                        pass

            self._save_params_to_yaml()

            per_ct_convpaint_strategies = None
            from behav3d.preprocessing.segmentation.convpaint_train import (
                ConvPaintTrainingWidget as _CTW,
            )
            if strategy == _CTW.ADVANCED_STRATEGY and self._training_widget is not None:
                per_ct_convpaint_strategies = {}
                for ct, tab in self._training_widget.tabs.items():
                    per_combo = getattr(tab, "_per_tab_strategy_combo", None)
                    per_ct_convpaint_strategies[ct] = (
                        per_combo.currentText() if per_combo is not None
                        else self.per_tab_strategies()[0]
                    )
                pc = self.metadata_loader.behav3d_parameters.setdefault("pixel_classifier", {})
                pc["per_ct_convpaint_strategies"] = per_ct_convpaint_strategies
                self._save_params_to_yaml()
                self.log(
                    "  Advanced strategies: "
                    + ", ".join(
                        f"{k}:{v[:4]}" for k, v in per_ct_convpaint_strategies.items()
                    )
                )

            overwrite_val = bool(overwrite_existing)

            # ---- Live run session (asynchronous runs): manual-edit warning
            # (after the outputs prompt), then the unsaved-work question. Ending a
            # ConvPaint labeling session there rebuilds the training widget: the
            # settings above are already collected.
            if not block:
                session = _new_live_session(
                    self, method="ConvPaint", page_key="convpaint", interactive=interactive,
                    live_preview=live_preview, extra_callbacks=extra_callbacks,
                )
                plan = session.prepare(
                    plan, metadata=md, out_dir=output_dir, cell_types=None,
                    only_cell_types=only_cell_types,
                    run_params={"timepoint_range": timepoint_range, "overwrite": overwrite_val},
                )
                if plan is None:
                    fire_extra_callback(extra_callbacks, "on_failed", "cancelled")
                    return

            self.log(f"Starting ConvPaint batch segmentation ({strategy})...")

            metadata_csv = self.metadata_loader.behav3d_parameters.get("paths", {}).get(
                "metadata_csv", ""
            )

            convpaint_config["convpaint_device"] = self._selected_device()

            n_workers_val = self.spin_workers.value()

            # The run's events go to the session's ledger (a plain one for the
            # synchronous path): it knows which samples finished (R-22).
            ledger = session.events if session is not None else RunLedger()
            stop = session.stop if session is not None else None
            entered = threading.Event()
            after_failure = {}

            def _finalize(updated):
                return _finalize_segmentation_metadata(
                    updated, output_dir, metadata_csv, self.log,
                    skip_unified=True, touched_cell_types=only_cell_types,
                    samples=ledger.finished_samples(None),
                )

            def _do_convpaint(progress_cb=None):
                entered.set()
                try:
                    updated = run_convpaint_segmentation(
                        output_dir=str(output_dir),
                        metadata=md,
                        metadata_csv_path=metadata_csv,
                        timepoint_range=timepoint_range,
                        convpaint_config=convpaint_config,
                        overwrite_existing=overwrite_val,
                        plan=plan,
                        n_workers=n_workers_val,
                        convpaint_strategy=strategy,
                        per_ct_convpaint_strategies=per_ct_convpaint_strategies,
                        only_cell_types=only_cell_types,
                        events=ledger,
                        stop=stop,
                    )
                except Exception:
                    # The samples finished before the failure keep their results (R-22).
                    try:
                        after_failure["metadata"] = _finalize(_with_finished_paths(md, ledger))
                    except Exception as e:
                        self.log(f"Warning: could not save the finished samples: {e}")
                    raise
                return _finalize(updated)

            def _apply_result(updated_metadata):
                if updated_metadata is not None:
                    self.metadata_loader.metadata = updated_metadata
                self.log("✅ ConvPaint batch segmentation finished!")
                _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
                if interactive:
                    self._prompt_visualize_after_segmentation()

            def _apply_after_failure():
                if after_failure.get("metadata") is not None:
                    self.metadata_loader.metadata = after_failure["metadata"]
                    _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")

            if block:
                try:
                    result = _do_convpaint(progress_cb=None)
                    _apply_result(result)
                    fire_extra_callback(extra_callbacks, "on_done", result)
                except Exception as e:
                    traceback.print_exc()
                    self.log(f"❌ Error during ConvPaint segmentation: {e}")
                    _apply_after_failure()
                    fire_extra_callback(extra_callbacks, "on_failed", str(e))
                return

            def _on_done_async(result):
                outcome = _finish_live_session(self, session)
                if outcome is RunOutcome.STOPPED:
                    # Finished samples are saved; the session logged the Stop and
                    # told the queue (``on_stopped``). No finished dialog (R-15).
                    if result is not None:
                        self.metadata_loader.metadata = result
                    _notify_metadata_refresh(self.metadata_loader, self.log, "segmentation")
                    return
                _apply_result(result)
                fire_extra_callback(extra_callbacks, "on_done", result)

            def _on_failed(err: str):
                self.log(f"❌ Error during ConvPaint segmentation: {err}")
                _finish_live_session(self, session, err or "error")
                _apply_after_failure()
                fire_extra_callback(extra_callbacks, "on_failed", err)

            session.start(self.btn_run_segmentation)
            self.live_session = session

            self._bg.run(
                fn=_do_convpaint,
                desc=f"ConvPaint segmentation ({strategy})\u2026",
                progress_row=self.tab_progress_row,
                buttons=[],
                viewer=self.viewer,
                on_done=_on_done_async,
                on_failed=_on_failed,
                inject_progress=False,
                indeterminate=True,
            )
            if not (self._bg.is_running() or entered.is_set()):
                # BackgroundOperation's own busy guard refused it: nothing runs.
                _finish_live_session(self, session)
                self.log("⚠️ ConvPaint segmentation did not start: another job is running.")
                fire_extra_callback(extra_callbacks, "on_failed", "busy")

        except Exception as e:
            traceback.print_exc()
            self.log(f"❌ Error during ConvPaint segmentation: {e}")
            if session is not None and self.live_session is session and not self._bg.is_running():
                _finish_live_session(self, session, str(e) or "error")  # Stop -> Run again
            fire_extra_callback(extra_callbacks, "on_failed", str(e))
