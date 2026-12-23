"""
BEHAV3D napari plugin: Processing Queue.

A collapsible bottom panel that queues pipeline and analysis steps and runs them
one after the other, in the order they were added.  The order rules live in
:mod:`behav3d.core.queue_model`, the run state machine in
:mod:`behav3d.core.queue_engine`, step set-up in ``_queue_steps`` and the code
that starts each step in ``_queue_runners``.
"""
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from qtpy.QtCore import Qt, QTimer, Signal, Slot
from qtpy.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from behav3d.core.queue_artifacts import artifact_exists
from behav3d.core.queue_engine import QueueEngine
from behav3d.core.queue_model import (
    Artifact, VerdictKind, assess, can_move, dependents_of, missing_inputs,
    Verdict,
)
from behav3d.napari import _queue_steps
from behav3d.napari._background_runner import (
    ProgressBarRow,
    queue_dispatch,
    redispatch_to_gui_thread,
    set_queue_active,
    warn_if_busy,
)
from behav3d.napari._queue_live import QueueLiveMixin
from behav3d.napari._queue_existing import PLANNED_STEP_TYPES, QueueExistingDataMixin
from behav3d.napari._queue_rows import QueueStepRow
from behav3d.napari._queue_runners import QueueRunnersMixin
from behav3d.napari._run_dialogs import ask_manual_edits
from behav3d.napari._queue_steps import (
    PER_CELL_TYPE_SEGMENT_STEPS, POPULATION_STEPS, QueueStep, StepStatus, StepType,
)

__all__ = ["ProcessingQueuePanel", "QueueStep", "StepStatus", "StepType"]

#: How each missing input is named, and the step that creates it.
_INPUTS = {
    "segments": ("segmentation", None),  # the active segmentation method
    "tracks": ("tracking", StepType.TRACK),
    "features": ("extracted features", StepType.FEATURE_EXTRACT),
    "filtered": ("filtered tracks", StepType.FILTER),
    "state_full": ("behavioral states", StepType.SC_STATE_CLUSTER),
    "track_model": ("a trajectory clustering", StepType.SC_TRACK_CLUSTER),
    "track_classifier": ("a trained track classifier", StepType.SC_TRAIN_TRACK),
    "killing": ("active killing results", StepType.ACTIVE_KILLING),
    "state_clustering": (
        "a trajectory clustering based on behavioral states", StepType.SC_TRACK_CLUSTER,
    ),
}

#: Steps that "Run Queue" runs (again). A stopped step resumes on the next run.
_WAITING = (StepStatus.PENDING, StepStatus.FAILED, StepStatus.SKIPPED, StepStatus.STOPPED)
#: Steps that "Clear finished" keeps (``QueueEngine.clear_finished``).
_UNFINISHED = (StepStatus.PENDING, StepStatus.RUNNING, StepStatus.STOPPED)

#: Row texts of a step that leaves edited samples alone (spec D23, R-30).
_SKIPPED_EDITS = "skipped: manual edits"
_SKIPPED_LATE = "skipped: edited after Run Queue"


class ProcessingQueuePanel(QueueLiveMixin, QueueExistingDataMixin, QueueRunnersMixin, QWidget):
    """Collapsible bottom panel for managing the processing queue."""

    # Emitted when queue finishes (success or with errors)
    queue_finished = Signal()
    # Emitted when steps are added, removed, reordered or change status
    queue_changed = Signal()

    # StepType.SEGMENT is a placeholder meaning "the active segmentation method".
    # _on_preset_selected replaces it at load-time with the real step type
    # (APOC_SEGMENT, CONVPAINT_SEGMENT, SEGMENT, CELLPOSE_SEGMENT) that
    # corresponds to whatever is currently selected in the method combo.
    PRESETS = {
        "Segment + Track": [StepType.SEGMENT, StepType.TRACK],
        "Segment → Filter": [StepType.SEGMENT, StepType.TRACK, StepType.FEATURE_EXTRACT, StepType.FILTER],
    }

    def __init__(self, segmentation_tab, tracking_tab, metadata_loader,
                 feature_extraction_tab=None, filtering_tab=None,
                 analysis_tab=None, parent=None):
        super().__init__(parent)
        self.segmentation_tab = segmentation_tab
        self.tracking_tab = tracking_tab
        self.metadata_loader = metadata_loader
        self.feature_extraction_tab = feature_extraction_tab
        self.filtering_tab = filtering_tab
        self.analysis_tab = analysis_tab

        self.engine = QueueEngine(
            self._launch_item,
            precheck=self._precheck,
            on_change=self._rebuild_list,
            on_finished=self._finalize_queue,
            defer=lambda fn: QTimer.singleShot(0, fn),
        )
        self._step_rows: List[QueueStepRow] = []
        self._step_plans: dict = {}
        self._skip_existing = False
        self._run_ids: set = set()
        self._active_progress_conn = None

        self._skip_existing, self._step_plans = False, {}
        self._skip_by_id, self._run_ids = {}, set()
        self._queue_flag = False
        #: Row messages a run sent for a step (``on_message``), by step id.
        self._row_messages: Dict[int, List[str]] = {}
        #: The manual-edit warning of the last "Run Queue" (D23): when its edits were
        #: read, the units each step was allowed to overwrite (by step id; a step
        #: that is not here was added later) and the open editor's unsaved units among them.
        self._edits_t0: Optional[datetime] = None
        self._edits_confirmed: Dict[int, set] = {}
        self._edits_unsaved: set = set()
        #: The plans the user chose in the existing-outputs prompt, before the cascade.
        self._plans_before_cascade: dict = {}
        self._init_ui()
        self._init_live()
        self._assert_seg_method_alignment()
        self._rebuild_list()

    @property
    def _steps(self) -> List[QueueStep]:
        return self.engine.items

    def items(self) -> List[QueueStep]:
        """The queued steps, in run order."""
        return list(self.engine.items)

    # ── UI ─────────────────────────────────────────────────────────────────

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Toggle bar ───────────────────────────────────────────────
        self.toggle_bar = QFrame()
        self.toggle_bar.setStyleSheet(
            "QFrame { background: #1a1a2e; border-top: 2px solid #16213e; }"
        )
        self.toggle_bar.setCursor(Qt.PointingHandCursor)
        bar_layout = QHBoxLayout(self.toggle_bar)
        bar_layout.setContentsMargins(10, 5, 10, 5)

        self.badge_label = QLabel("🛒 Processing Queue (0)")
        self.badge_label.setStyleSheet(
            "color: #e0e0e0; font-size: 12px; font-weight: bold;"
        )
        bar_layout.addWidget(self.badge_label)

        # Always-visible thin progress bar inside the toggle bar; hidden
        # when the queue is idle and shown for the entire queue run.
        self.toggle_progress = QProgressBar()
        self.toggle_progress.setFixedSize(80, 8)
        self.toggle_progress.setRange(0, 0)
        self.toggle_progress.setTextVisible(False)
        self.toggle_progress.setStyleSheet(
            "QProgressBar { border: 1px solid #16213e; border-radius: 2px; "
            "background: #0f1320; }"
            "QProgressBar::chunk { background: #28a745; border-radius: 2px; }"
        )
        self.toggle_progress.setVisible(False)
        bar_layout.addSpacing(8)
        bar_layout.addWidget(self.toggle_progress)

        bar_layout.addStretch()

        self.toggle_btn = QPushButton("▲")
        self.toggle_btn.setFixedSize(24, 24)
        self.toggle_btn.setStyleSheet(
            "QPushButton { background: #16213e; color: #aaa; border: none; "
            "border-radius: 4px; font-size: 12px; }"
            "QPushButton:hover { background: #0f3460; color: white; }"
        )
        bar_layout.addWidget(self.toggle_btn)

        main_layout.addWidget(self.toggle_bar)

        # ── Expandable body ──────────────────────────────────────────
        self.body = QWidget()
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(8, 2, 8, 4)
        body_layout.setSpacing(4)

        # Preset row
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_label = QLabel("Preset:")
        preset_label.setStyleSheet("color: #aaa; font-size: 11px;")
        preset_row.addWidget(preset_label)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["— Select preset —"] + list(self.PRESETS.keys()))
        self.preset_combo.setStyleSheet("font-size: 11px;")
        self.preset_combo.currentTextChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.preset_combo, stretch=1)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setFixedHeight(24)
        self.btn_clear.setStyleSheet(
            "QPushButton { background: #6c757d; color: white; border-radius: 3px; "
            "font-size: 10px; padding: 2px 8px; }"
            "QPushButton:hover { background: #5a6268; }"
        )
        self.btn_clear.clicked.connect(self.clear_queue)
        preset_row.addWidget(self.btn_clear)

        self.btn_clear_finished = QPushButton("Clear finished")
        self.btn_clear_finished.setFixedHeight(24)
        self.btn_clear_finished.setStyleSheet(self.btn_clear.styleSheet())
        self.btn_clear_finished.setToolTip("Remove the steps that have completed or did not run")
        self.btn_clear_finished.clicked.connect(lambda _c=False: self.engine.clear_finished())
        preset_row.addWidget(self.btn_clear_finished)
        body_layout.addLayout(preset_row)

        # Active segmentation indicator — updated whenever the method combo changes.
        self.active_seg_label = QLabel()
        self.active_seg_label.setStyleSheet(
            "color: #80c8ff; font-size: 10px; font-style: italic; padding-left: 4px;"
        )
        body_layout.addWidget(self.active_seg_label)
        self._refresh_active_seg_label()

        # Steps list
        self.steps_container = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_container)
        self.steps_layout.setContentsMargins(0, 0, 0, 0)
        self.steps_layout.setSpacing(1)

        self.empty_label = QLabel("Queue is empty. Add steps using the +🛒 buttons or select a preset.")
        self.empty_label.setStyleSheet("color: #666; font-style: italic; font-size: 10px;")
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.steps_layout.addWidget(self.empty_label)

        body_layout.addWidget(self.steps_container)

        # Detailed queue-level progress row inserted just above the Run
        # Queue button.  Hidden when idle.  Driven by the same
        # _on_step_progress slot as the toggle-bar mini bar and per-row
        # mini bar, so all three stay in sync.
        self.body_progress_row = ProgressBarRow()
        self.body_progress_row.finish()
        self.body_progress_row.setVisible(False)
        body_layout.addWidget(self.body_progress_row)

        # Run button
        self.btn_run = QPushButton("▶  Run Queue")
        self.btn_run.setStyleSheet(
            "QPushButton { background: #28a745; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 4px; font-size: 11px; }"
            "QPushButton:hover { background: #218838; }"
            "QPushButton:disabled { background: #555; color: #999; }"
        )
        self.btn_run.clicked.connect(self._on_run_queue)
        body_layout.addWidget(self.btn_run)

        main_layout.addWidget(self.body)
        self.body.setVisible(False)  # Start collapsed
        self.body.setMaximumHeight(290)  # Prevent inflating the Napari window
                                         # (raised slightly for the body progress row)

        # Don't let the queue panel push the window bigger when collapsed
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        # Toggle click
        self.toggle_btn.clicked.connect(self._toggle_body)
        self.toggle_bar.mousePressEvent = lambda e: self._toggle_body()

        # Keep the active-segmentation label in sync when the user changes method.
        try:
            self.segmentation_tab.method_combo.currentIndexChanged.connect(
                lambda _: self._refresh_active_seg_label()
            )
        except Exception:
            pass

    # ── Toggle ─────────────────────────────────────────────────────────

    def _toggle_body(self):
        visible = not self.body.isVisible()
        self.body.setVisible(visible)
        self.toggle_btn.setText("▼" if visible else "▲")

    # ── Badge ──────────────────────────────────────────────────────────

    def _update_badge(self):
        n = len(self._steps)
        self.badge_label.setText(f"🛒 Processing Queue ({n})")
        if n > 0:
            self.badge_label.setStyleSheet(
                "color: #ffc107; font-size: 12px; font-weight: bold;"
            )
        else:
            self.badge_label.setStyleSheet(
                "color: #e0e0e0; font-size: 12px; font-weight: bold;"
            )

    def will_produce(self, artifact: Artifact) -> bool:
        """True if a step that is still to run creates *artifact*."""
        return any(
            artifact in s.io.produces for s in self._steps
            if s.status in (StepStatus.PENDING, StepStatus.RUNNING)
        )

    # ── Dialogs ────────────────────────────────────────────────────────

    def _confirm(self, title: str, text: str, yes_label: str) -> bool:
        box = QMessageBox(QMessageBox.Question, title, text, parent=self)
        yes = box.addButton(yes_label, QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.exec_()
        return box.clickedButton() is yes

    def _inform(self, title: str, text: str) -> None:
        QMessageBox.information(self, title, text)

    # ── Adding / moving / removing steps ───────────────────────────────

    def _exists(self, artifact, *, partial: bool = False) -> bool:
        md = self.metadata_loader.metadata
        out_dir = self.metadata_loader.output_dir
        if md is None or not out_dir:
            return False
        return artifact_exists(
            artifact, out_dir, md["sample_name"].tolist(), partial=partial, metadata=md,
        )

    def add_step(self, step_type: StepType, params: dict = None) -> bool:
        """Add a step with its current settings.

        Asks the user when an input is missing or the step belongs earlier in
        the list. Returns ``True`` if the step is now in the queue.
        """
        jobs = self._manual_jobs()
        with self.engine.hold():  # the list must not move while we ask about it
            added = self._add_step(step_type, params, bool(jobs))
        if added and jobs and not self._stopped_by_user and self._manual_jobs():
            if self._prepare_run():
                self._adopt_manual_job(jobs)
        return added

    def _add_step(self, step_type: StepType, params: dict, behind_manual: bool) -> bool:
        live = self.engine.running
        try:
            step = _queue_steps.build(self, step_type, params)
        except Exception as exc:
            traceback.print_exc()
            self._inform("Cannot Add to Queue", f"The settings could not be read:\n{exc}")
            return False
        if step is None:
            return False

        self._drop_other_projects(step.context)
        # Failed and skipped rows run again next time, so they count as waiting.
        self.engine.reset_failed()
        verdict = assess(self._steps, step, self._exists, running=live)
        if verdict.kind is VerdictKind.MISSING:
            if behind_manual or self._made_by_manual_row():
                if not self._confirm(
                    "Not There Yet",
                    f"{step.display_label} needs {_INPUTS[verdict.missing[0].kind][0]}, which "
                    "is not there yet. The job now running may create it.",
                    "Add it anyway",
                ):
                    return False
                verdict = Verdict(VerdictKind.OK, index=len(self._steps))
            else:
                if not self._add_producer(step, verdict.missing[0]):
                    return False
                verdict = assess(self._steps, step, self._exists, running=live)
        if verdict.kind is not VerdictKind.DUPLICATE:
            if verdict.outdated and not self._confirm_outdated(step, verdict):
                return False
            if live and not self._prepare_live(step):
                return False
        if not self._accept(step, verdict):
            return False
        if live and verdict.kind is not VerdictKind.DUPLICATE:
            self._register_live(step)
        for row in self._steps:
            if row.id in verdict.outdated:
                row.note = "Needs to be run again."
        self._rebuild_list()

        if step_type == StepType.TRAIN and not self.has_step(StepType.SEGMENT):
            self.add_step(StepType.SEGMENT)
        self._after_adding()
        return True

    def _made_by_manual_row(self) -> bool:
        current = self.engine.current
        return current is not None and current.step_type == StepType.EXTERNAL

    def _confirm_outdated(self, step: QueueStep, verdict) -> bool:
        rows = [s for s in self._steps if s.id in verdict.outdated]
        listed = "\n".join(f"  • {s.display_label}" for s in rows)
        if not self._confirm(
            "Already Run",
            f"{step.display_label} changes data used by:\n{listed}\n\n"
            "Those would need to be run again.",
            "Add it at the end",
        ):
            return False
        return True

    def _drop_other_projects(self, context: tuple) -> None:
        stale = [s.id for s in self._steps if s.context != context]
        if stale:
            self.engine.remove(stale)
            self._inform(
                "Project Changed",
                "Steps added for the previous project settings were removed from the queue.",
            )

    def _accept(self, step: QueueStep, verdict) -> bool:
        """Insert *step* as *verdict* says, asking the user where needed."""
        kind = verdict.kind
        if kind is VerdictKind.DUPLICATE:
            return True
        if kind is VerdictKind.MISSING:
            what = _INPUTS[verdict.missing[0].kind][0]
            self._inform(
                "Cannot Add to Queue",
                f"{step.display_label} still needs {what} for {verdict.missing[0].cell_type}.",
            )
            return False
        if kind is VerdictKind.REPLACE:
            if not self._confirm(
                "Already in the Queue",
                f"{verdict.item.display_label} is already waiting. "
                "Replace it with the current settings?",
                "Replace the waiting one",
            ):
                return False
            return self._replace(step, verdict)
        if kind is VerdictKind.PLACE_BEFORE and step.step_type != StepType.TRAIN:
            blocker = verdict.item.display_label
            reason = (
                f"{blocker} replaces data that {step.display_label} needs, so "
                f"{step.display_label} has to run first."
                if verdict.destroys else
                f"{blocker} uses the result of {step.display_label}. Running it "
                f"afterwards would leave {blocker} outdated."
            )
            if not self._confirm(
                "Order of Steps",
                reason,
                f"Place it before {verdict.item.step_type.label}",
            ):
                return False
        self.engine.add(step, verdict.index)
        return True

    def _replace(self, step: QueueStep, verdict) -> bool:
        """Swap the waiting step for *step*, still obeying the order rules."""
        others = [s for s in self._steps if s is not verdict.item]
        check = assess(others, step, self._exists)
        if check.kind is VerdictKind.MISSING:
            return self._accept(step, check)
        index = verdict.index
        if check.kind is VerdictKind.PLACE_BEFORE:
            index = min(index, check.index)
        if missing_inputs(others[:index], step, self._exists):
            index = check.index
        self.engine.remove([verdict.item.id])
        self.engine.add(step, index)
        return True

    def _add_producer(self, step: QueueStep, artifact) -> bool:
        """Offer to queue the step that creates the missing *artifact*."""
        what, producer = _INPUTS[artifact.kind]
        params = None
        if producer is None:
            producer, params = self._active_segment_step()
        elif producer in _queue_steps.SINGLE_CELL_STEPS:
            params = {"cell_type": artifact.cell_type}
        elif producer == StepType.ACTIVE_KILLING:
            params = {"immune_type": artifact.cell_type}
        if producer is None:
            self._inform(
                "Missing Input",
                f"{step.display_label} needs {what}, and the selected segmentation "
                "method cannot be queued.",
            )
            return False
        if (producer in PER_CELL_TYPE_SEGMENT_STEPS and not params.get("all_cell_types")
                and params.get("cell_type") != artifact.cell_type):
            self._inform(
                "Missing Input",
                f"{step.display_label} needs {what} for {artifact.cell_type}. "
                "Add it from the Segmentation tab first.",
            )
            return False
        if not self._confirm(
            "Missing Input",
            f"{step.display_label} needs {what}, and there is none yet. Add it first?",
            "Add it first",
        ):
            return False
        return self.add_step(producer, params)

    def _after_adding(self) -> None:
        if not self.body.isVisibleTo(self):
            self._toggle_body()
        self._reset_preset_combo()

    def _reset_preset_combo(self) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)

    def has_step(self, step_type: StepType) -> bool:
        return any(s.step_type == step_type for s in self._steps)

    def move_step(self, step: QueueStep, delta: int) -> None:
        if self.engine.running:
            return
        reason = can_move(self._steps, step.id, delta, self._exists)
        if reason is None:
            self.engine.move(step.id, delta)
        else:
            self._inform("Cannot Move Step", reason)

    def remove_step(self, step: QueueStep) -> None:
        """Remove a step (deferred so the row's own click handler can return)."""
        if not self.engine.running:
            QTimer.singleShot(0, lambda: self._do_remove_step(step))

    def _do_remove_step(self, step: QueueStep) -> None:
        if self.engine.get(step.id) is not step:
            return
        ids = {step.id}
        if step.step_type == StepType.SEGMENT:
            ids |= {s.id for s in self._steps if s.step_type == StepType.TRAIN}
        dependents = dependents_of(self._steps, step.id, self._exists)
        if dependents:
            listed = "\n".join(f"  • {d.display_label}" for d in dependents)
            if self._confirm(
                "Remove Dependent Steps",
                f"These steps need the result of {step.display_label}:\n{listed}\n\n"
                "Remove them too?",
                "Remove them too",
            ):
                ids |= {d.id for d in dependents}
        self.engine.remove(ids)

    def clear_queue(self) -> None:
        """Remove all steps."""
        self.engine.clear()
        self._reset_preset_combo()

    def _rebuild_list(self) -> None:
        """Rebuild the visual step rows from the data model."""
        for row in self._step_rows:
            self.steps_layout.removeWidget(row)
            row.hide()
            row.setParent(None)
        self._step_rows = []

        running = self.engine.running
        for step in self._steps:
            row = QueueStepRow(step)
            row.remove_requested.connect(lambda _s=step: self.remove_step(_s))
            row.move_requested.connect(
                lambda delta, _s=step: QTimer.singleShot(0, lambda: self.move_step(_s, delta))
            )
            if running:
                for button in (row.btn_up, row.btn_down, row.btn_remove):
                    button.setEnabled(False)
            self.steps_layout.addWidget(row)
            self._step_rows.append(row)

        self.empty_label.setVisible(not self._steps)
        self._update_badge()
        self._refresh_run_buttons()
        self.queue_changed.emit()

    def _refresh_run_buttons(self) -> None:
        running = self.engine.running
        stopping = self.engine.stop_requested
        if not running:
            self.btn_run.setText("▶  Run Queue")
            self.btn_run.setEnabled(any(s.status in _WAITING for s in self._steps))
        else:
            self.btn_run.setText(
                "⏹  Stopping after this step…" if stopping else "⏹  Stop after current step"
            )
            self.btn_run.setEnabled(not stopping)
        self.btn_clear.setEnabled(not running)
        self.preset_combo.setEnabled(not running)
        self.btn_clear_finished.setEnabled(
            not running and any(s.status not in _UNFINISHED for s in self._steps)
        )

    # ── Presets ────────────────────────────────────────────────────────

    def _on_preset_selected(self, text):
        if text not in self.PRESETS or self.engine.running:
            return
        seg_type, seg_params = self._active_segment_step()
        steps = []
        for step_type in self.PRESETS[text]:
            params = None
            if step_type == StepType.SEGMENT:
                # Resolve to the currently active segmentation method.
                if seg_type is None:
                    self._inform(
                        "Cannot Apply Preset",
                        "The currently selected segmentation method cannot be queued.\n"
                        "Please select a different method in the Segmentation tab first.",
                    )
                    self._reset_preset_combo()
                    return
                step_type, params = seg_type, seg_params
            try:
                step = _queue_steps.build(self, step_type, params)
            except Exception as exc:
                traceback.print_exc()
                self._inform("Cannot Apply Preset", f"The settings could not be read:\n{exc}")
                step = None
            if step is None:
                self._reset_preset_combo()
                return
            steps.append(step)

        self.engine.clear()
        for step in steps:
            self.engine.add(step)
        if not self.body.isVisibleTo(self):
            self._toggle_body()

    # ── Segmentation method resolution ─────────────────────────────────────

    # Maps method_combo index → (StepType, page_attr_name).
    # Positionally coupled to the `methods` list in _segmentation.py — keep both
    # in the same order. _assert_seg_method_alignment() checks this at runtime.
    _SEG_METHOD_MAP = [
        (StepType.APOC_SEGMENT,         "apoc_page"),
        (StepType.CONVPAINT_SEGMENT,    "convpaint_page"),
        (StepType.SEGMENT,              "pixel_classifier_page"),
        (StepType.CELLPOSE_SEGMENT,     "cellpose_page"),
        (StepType.CELLPOSE_SAM_SEGMENT, "cellpose_sam_page"),
        (None,                          None),   # Import — not queueable
    ]

    _SEG_METHOD_LABELS = [
        "APOC (GPU)",
        "ConvPaint",
        "Pixel Classifier (CPU)",
        "Cellpose",
        "Cellpose-SAM",
        "Import (not queueable)",
    ]

    def _assert_seg_method_alignment(self):
        """Warn if the method combo and _SEG_METHOD_MAP have drifted apart.

        These two lists live in different files and are coupled only by index, so
        a method added to one and not the other silently queues the wrong step.
        """
        try:
            n_combo = self.segmentation_tab.method_combo.count()
        except Exception:
            return
        if n_combo != len(self._SEG_METHOD_MAP):
            print(
                f"⚠️ Segmentation method lists are out of sync: method_combo has "
                f"{n_combo} entries, _SEG_METHOD_MAP has {len(self._SEG_METHOD_MAP)}. "
                "Queued segmentation steps may map to the wrong method."
            )

    def _active_segment_step(self) -> "tuple[StepType | None, dict]":
        """Return (StepType, params) for the currently selected segmentation method."""
        seg_tab = self.segmentation_tab
        idx = 0
        try:
            idx = seg_tab.method_combo.currentIndex()
        except Exception:
            pass
        if idx < 0 or idx >= len(self._SEG_METHOD_MAP):
            return None, {}
        step_type, page_attr = self._SEG_METHOD_MAP[idx]
        if step_type is None or page_attr is None:
            return None, {}
        params = {}
        try:
            page = getattr(seg_tab, page_attr, None)
            if page is not None and hasattr(page, "get_queue_params"):
                params = page.get_queue_params() or {}
        except Exception:
            pass
        return step_type, params

    def _refresh_active_seg_label(self):
        """Update the indicator label to show the current segmentation method."""
        try:
            idx = self.segmentation_tab.method_combo.currentIndex()
        except Exception:
            idx = -1
        if 0 <= idx < len(self._SEG_METHOD_LABELS):
            name = self._SEG_METHOD_LABELS[idx]
            step_type, _ = self._active_segment_step()
            if step_type is None:
                self.active_seg_label.setText(f"📍 Segmentation: {name} — cannot be queued")
            else:
                self.active_seg_label.setText(f"📍 Segmentation preset will use: {name}")
        else:
            self.active_seg_label.setText("")

    def _build_step_plans(self, step_items: Dict[int, list], coarse: List[str], labels=None):
        """Ask the user what to do about existing data; return ``(skip_existing, plans)``.

        ``plans`` maps step index to a :class:`RunPlan` (empty when nothing existing
        was found).  Returns ``None`` if the user cancels.
        """
        from behav3d.core.run_plan import Action, RunPlan, Status, cascade_plans
        from behav3d.napari._overwrite_prompt import prompt_queue_plans

        if labels is None:
            labels = {idx: f"{idx + 1}. {self._steps[idx].display_label}" for idx in step_items}
        shown = [
            (idx, labels[idx], [it for it in items if it.status is not Status.MISSING])
            for idx, items in step_items.items()
        ]
        shown = [row for row in shown if row[2]]
        if not shown:
            skip = self._legacy_prompt(coarse)
            return None if skip is None else (skip, {})

        extra = ""
        if coarse:
            extra = "Also existing (handled by their own steps):\n" + "\n".join(
                f"  • {w}" for w in coarse
            )
        choice, chosen = prompt_queue_plans(
            self, "Existing Data", shown, extra_text=extra,
        )
        if choice == "cancel":
            return None

        plans: Dict[int, RunPlan] = {}
        for idx, items in step_items.items():
            visible_plan = chosen.get(idx)
            actions = {}
            for it in items:
                if it.status is Status.MISSING or visible_plan is None:
                    actions[it.key] = Action.RUN
                else:
                    actions[it.key] = visible_plan.action(it.sample, it.cell_type)
            plans[idx] = RunPlan.custom(items, actions)
        # Kept so "Skip edited samples" can cascade again from the user's choice (D23).
        self._plans_before_cascade = dict(plans)

        order = sorted(plans)
        members = self.tracking_tab.plan_members() if self.tracking_tab is not None else {}
        cascaded, notes = cascade_plans([plans[i] for i in order], members)
        for note in notes:
            print(f"  ↻ {note}", file=sys.stderr)
        return (choice != "overwrite"), dict(zip(order, cascaded))

    def _legacy_prompt(self, existing: List[str]):
        """Overwrite All / Skip Existing / Cancel for steps that are not planned per item."""
        if not existing:
            return False
        from behav3d.napari._overwrite_prompt import prompt_overwrite_batch

        choice = prompt_overwrite_batch(self, "Overwrite Existing Data?", existing)
        if choice == "cancel":
            return None
        return choice == "skip"

    # ── Run queue ──────────────────────────────────────────────────────
    #
    # The engine picks the next waiting step and calls :meth:`_launch_item`,
    # which starts it in the background; the run reports back through the
    # ``on_done`` / ``on_failed`` callbacks.

    def _on_run_queue(self):
        if self.engine.running:
            self._stopped_by_user = True
            self.engine.request_stop()
            return
        # Don't start a queue on top of a manual run that is still going.
        if warn_if_busy(self, "starting the queue"):
            return
        self._stopped_by_user = False
        if not self._prepare_run():
            return
        set_queue_active(True)
        self._queue_flag = True
        self._show_progress("Queue: starting…")
        print("\n" + "=" * 60, file=sys.stderr)
        print("  🛒 BEHAV3D Processing Queue: starting", file=sys.stderr)
        print("=" * 60, file=sys.stderr)

        self.engine.start()
        # Starting cleared the old text of the re-queued steps; show this run's again.
        for step in self._steps:
            if step.status is StepStatus.PENDING and self._row_messages.get(step.id):
                self._show_row_messages(step)

    def _prepare_run(self) -> bool:
        """Check the waiting steps, ask about existing data, then about manual edits."""
        from behav3d.core.run_plan import RunPlan

        self._skip_existing, self._step_plans = False, {}
        self._skip_by_id, self._run_ids = {}, set()
        self._row_messages = {}
        self._drop_finished_manual_rows()
        indices = [i for i, s in enumerate(self._steps) if s.status in _WAITING]
        if not indices:
            return False

        if self.metadata_loader.metadata is None:
            QMessageBox.warning(self, "No Metadata", "Please load metadata first.")
            return False

        # Block conflicting segmentation strategies in the same queue run.
        waiting = [self._steps[i] for i in indices]
        step_types = {s.step_type for s in waiting}
        if StepType.SEGMENT in step_types and StepType.APOC_SEGMENT in step_types:
            QMessageBox.critical(
                self,
                "Queue Conflict: Segmentation Steps",
                "❌ The queue contains both:\n"
                "  • 🦠 Batch Segmentation (CPU Pixel Classifier)\n"
                "  • ⚡ APOC\n\n"
                "These are two different segmentation strategies and cannot run together.\n\n"
                "Please remove one of the two segmentation steps before starting the queue.",
            )
            return False

        step_items = self._collect_step_items(set(indices))
        coarse = self._check_existing_data(exclude_types=PLANNED_STEP_TYPES, steps=waiting)
        self._plans_before_cascade = {}
        planned = self._build_step_plans(step_items, coarse)
        if planned is None:
            return False
        self._skip_existing, plans = planned
        chosen = dict(self._plans_before_cascade or plans)
        # Every planned step gets a plan, so a manual-edit exclusion always has
        # somewhere to go (B26). Without one, nothing existed yet: everything runs.
        for idx, items in step_items.items():
            if idx not in plans:
                plans[idx] = chosen[idx] = RunPlan.custom(items, {})
        plans = self._confirm_queue_edits(indices, plans, chosen)
        if plans is None:
            return False
        self._step_plans = {self._steps[i].id: plan for i, plan in plans.items()}
        self._run_ids = {s.id for s in waiting}
        return True

    def _drop_finished_manual_rows(self) -> None:
        """A job started by hand can't be started by the queue: drop its old row.

        Its row only stood for the job while the queue waited behind it; once
        that job has ended (also when it was stopped or failed) there is
        nothing left for the queue to run in its place.
        """
        old = [s.id for s in self._steps
               if s.step_type == StepType.EXTERNAL and s.status is not StepStatus.RUNNING]
        if old:
            self.engine.remove(old)

    # ── Manual edits (spec D23, R-30) ──────────────────────────────────
    #
    # "Run Queue" asks once, after the existing-outputs prompt, about every edited
    # tracked file a waiting step would replace or make stale. Each step checks
    # again when it starts: edits saved after that question, and the edits a step
    # added later would touch, are skipped without asking.

    def _visualization_tab(self):
        """The Visualization tab of the main widget that holds the queue (or None)."""
        for start in (self, self.segmentation_tab):
            p = start
            while p is not None:
                viz = getattr(p, "visualization_tab", None)
                if viz is not None:
                    return viz
                parent = getattr(p, "parent", None)
                if not callable(parent):  # not a widget (a stand-in object)
                    break
                try:
                    p = parent()
                except (RuntimeError, TypeError):  # already deleted
                    break
        return None

    def _editor_unsaved_unit(self):
        """``(sample, cell_type, tracked_path)`` of the open Segment editor's unsaved work (B10)."""
        get = getattr(self._visualization_tab(), "editor_unsaved_unit", None)
        if not callable(get):
            return None
        try:
            return get()
        except Exception:
            traceback.print_exc()
            return None

    def _confirm_queue_edits(self, indices, plans: dict, chosen: dict):
        """The manual-edit warning of "Run Queue" (D23); the plans to run, or ``None`` (Cancel).

        One dialog lists every edited (sample, cell type) the waiting steps
        (``indices``) touch once, with the names of those steps. "Skip edited
        samples" excludes them in every step and runs the cascade again from the
        user's choice in the existing-outputs prompt (``chosen``); "Overwrite
        anyway" keeps ``plans``.
        """
        from behav3d.core.manual_edits import apply_skip, describe_units, queue_units
        from behav3d.core.run_plan import RunPlan, cascade_plans

        # Edits saved from now on are "after Run Queue" (records are read below).
        self._edits_t0 = datetime.now(timezone.utc)
        self._edits_confirmed = {self._steps[i].id: set() for i in indices}
        self._edits_unsaved = set()
        unsaved = self._editor_unsaved_unit()
        listed = {}  # step index -> its edited units
        for idx in indices:
            step = self._steps[idx]
            if not _queue_steps.touches_edits(step):
                continue
            try:
                units = _queue_steps.edit_units(
                    self, step, plans.get(idx), overwrite=not self._skip_existing, unsaved=unsaved)
            except Exception:
                traceback.print_exc()  # not confirmed: the step skips its edits when it starts
                continue
            if units:
                listed[idx] = units
        if not listed:
            return plans

        units = queue_units([(_queue_steps.edit_step_name(self._steps[i]), u)
                             for i, u in listed.items()])
        answer = ask_manual_edits(self, "queue", units)
        names = describe_units(units)
        if answer == "overwrite":
            print(f"⚠ Overwriting manual edits: {names}", file=sys.stderr)
            for idx, step_units in listed.items():
                self._edits_confirmed[self._steps[idx].id] = {u.key for u in step_units}
            self._edits_unsaved = {u.key for u in units if u.unsaved}
            return plans
        if answer != "skip":
            print("Queue not started: cancelled at the manual-edit warning.", file=sys.stderr)
            return None

        print(f"Skipping edited samples (manual edits): {names}", file=sys.stderr)
        skipped = dict(chosen)
        for idx in listed:
            skipped.setdefault(idx, RunPlan.custom([], {}))  # a step that has no item list
        for idx in sorted(skipped):
            step = self._steps[idx]
            if not _queue_steps.touches_edits(step):
                continue
            before = skipped[idx]
            skipped[idx] = apply_skip(before, units, _queue_steps.edit_method(step))
            newly = [it for it in before.items
                     if skipped[idx].is_excluded(it.key) and not before.is_excluded(it.key)]
            if idx in listed or newly:
                self.add_row_message(step.id, _SKIPPED_EDITS)
        order = sorted(skipped)
        tracking = self.tracking_tab
        members = getattr(tracking, "plan_members", dict)() if tracking is not None else {}
        cascaded, notes = cascade_plans([skipped[i] for i in order], members)
        for note in notes:
            print(f"  ↻ {note}", file=sys.stderr)
        return dict(zip(order, cascaded))

    def _plan_at_start(self, step: QueueStep):
        """The plan *step* starts with: one for every planned step (B26), with the
        edited units it may not touch any more excluded (D23)."""
        from behav3d.core.manual_edits import apply_skip, describe_units
        from behav3d.core.run_plan import RunPlan

        plan = self._step_plans.get(step.id)
        if plan is None and step.step_type in PLANNED_STEP_TYPES:
            items = self._plan_items(step)
            if items is not None:
                plan = RunPlan.custom(items, {})
        if _queue_steps.touches_edits(step):
            late = self._edits_not_confirmed(step, plan)
            if late:
                plan = apply_skip(plan if plan is not None else RunPlan.custom([], {}), late,
                                  _queue_steps.edit_method(step))
                print(f"⚠ {step.display_label}: skipping samples edited after Run Queue: "
                      f"{describe_units(late)}", file=sys.stderr)
                self.add_row_message(step.id, _SKIPPED_LATE)
        if plan is not None:
            self._step_plans[step.id] = plan
        return plan

    def _edits_not_confirmed(self, step: QueueStep, plan) -> list:
        """Edited units *step* would touch that "Run Queue" did not let it overwrite.

        Those are units saved after the warning, unsaved editor edits not listed
        in it, and every edited unit of a step added later (or one the warning
        did not list for this step).
        """
        from behav3d.core.manual_edits import edited_after

        skip = self._skip_by_id.get(step.id, self._skip_existing)
        units = _queue_steps.edit_units(
            self, step, plan, overwrite=not skip, unsaved=self._editor_unsaved_unit())
        confirmed = self._edits_confirmed.get(step.id, set())
        late = []
        for unit in units:
            if unit.key not in confirmed:
                late.append(unit)
            elif unit.unsaved and unit.key not in self._edits_unsaved:
                late.append(unit)
            elif self._edits_t0 is not None and edited_after(unit, self._edits_t0):
                late.append(unit)
        return late

    def _show_progress(self, text: str) -> None:
        self.toggle_progress.setVisible(True)
        self.toggle_progress.setRange(0, 0)  # busy until first sample-level tick
        self.body_progress_row.setVisible(True)
        self.body_progress_row.start(text)

    def _precheck(self, step: QueueStep):
        """Why *step* cannot run any more, or ``None``."""
        if step.context != _queue_steps.project_context(self.metadata_loader):
            return "The project changed after this step was added. Add it again."
        missing = missing_inputs([], step, lambda a: self._exists(a, partial=True))
        if step.io.requires and len(missing) == len(step.io.requires):
            return f"There is no {_INPUTS[missing[0].kind][0]} to work on."
        return None

    def _position(self, step_id: int) -> str:
        index = next(i for i, s in enumerate(self._steps) if s.id == step_id)
        return f"{index + 1}/{len(self._steps)}"

    def _launch_item(self, step: QueueStep) -> None:
        self._disconnect_active_progress()
        label = f"Queue {self._position(step.id)}: {step.display_label}"
        self.body_progress_row.start(label)
        self.toggle_progress.setRange(0, 0)
        print(f"\n▶ {label}...", file=sys.stderr)

        callbacks = {
            "on_done": lambda result=None, i=step.id: self._on_step_done(i, result),
            "on_failed": lambda error="", i=step.id: self._on_step_failed(i, error),
            # A page Stop ends the step part-way and stops the whole queue (D10).
            "on_stopped": lambda message="", i=step.id: self._on_step_stopped(i, message),
            # Text for the step's row, e.g. "no live preview: unsaved work" (R-4).
            "on_message": lambda text="", i=step.id: self.add_row_message(i, text),
        }
        try:
            plan = self._plan_at_start(step)  # may skip edited units (D23, B26)
            self._show_row_messages(step)  # the engine cleared the message at the start
            with queue_dispatch():
                widget = _queue_steps.launch(
                    self, step,
                    plan=plan,
                    skip_existing=self._skip_by_id.get(step.id, self._skip_existing),
                    callbacks=callbacks,
                )
        except Exception:
            traceback.print_exc()
            raise  # the engine marks the step as failed
        if self.engine.current is step:
            self._connect_active_progress(widget)

    def _on_step_done(self, step_id: int, result=None) -> None:
        step = self.engine.get(step_id)
        if step is None:
            return
        nothing_done = step.step_type in POPULATION_STEPS and result is False
        self.engine.complete(
            step_id, "Nothing to analyse (see the log)." if nothing_done else None,
        )
        if step.status is StepStatus.DONE:
            self._show_row_messages(step)  # completing clears the message

    def _on_step_failed(self, step_id: int, error: str) -> None:
        print(f"❌ Queue step failed: {error}", file=sys.stderr)
        self.engine.fail(step_id, error)

    def _on_step_stopped(self, step_id: int, message: str = "") -> None:
        """The step's page was stopped: the step is STOPPED and the queue stops.

        The steps after it stay waiting; the next "Run Queue" runs the stopped
        step again (the existing-outputs prompt offers Skip & Resume).
        """
        if redispatch_to_gui_thread(self._on_step_stopped, step_id, message):
            return
        step = self.engine.get(step_id)
        if step is None or self.engine.current is not step:
            return  # late or repeated report
        print("⏹ Queue step stopped; the queue stops after it.", file=sys.stderr)
        self._stopped_by_user = True  # additions then wait for Run Queue
        self.engine.stop_item(step_id, message or "Stopped.")
        if step.status is StepStatus.STOPPED:
            self._show_row_messages(step, step.message)

    def add_row_message(self, step_id: int, text: str) -> None:
        """Show *text* in the row of step *step_id* (its tooltip), once.

        Kept for the rest of this queue run, also after the step finishes.
        """
        if redispatch_to_gui_thread(self.add_row_message, step_id, text):
            return
        text = str(text or "").strip()
        step = self.engine.get(step_id)
        if not text or step is None:
            return
        messages = self._row_messages.setdefault(step_id, [])
        if text not in messages:
            messages.append(text)
        self._show_row_messages(step)

    def _show_row_messages(self, step: QueueStep, outcome: str = "") -> None:
        lines = list(self._row_messages.get(step.id, ()))
        if outcome and outcome not in lines:
            lines.append(outcome)
        message = "\n".join(lines)
        if step.message == message:
            return
        step.message = message
        for row in self._step_rows:
            if row.step is step:
                row.refresh()

    def _connect_active_progress(self, widget) -> None:
        """Subscribe to the running widget's progress signal (if any)."""
        bg = getattr(widget, "_bg", None)
        if bg is None:
            return
        try:
            bg.progress.connect(self._on_step_progress)
            self._active_progress_conn = bg.progress
        except Exception:
            traceback.print_exc()

    def _disconnect_active_progress(self) -> None:
        """Detach from the previous step's progress signal, if any."""
        signal, self._active_progress_conn = self._active_progress_conn, None
        if signal is not None:
            try:
                signal.disconnect(self._on_step_progress)
            except (TypeError, RuntimeError):
                pass  # already disconnected or the widget is gone

    @Slot(int, int, str)
    def _on_step_progress(self, current: int, total: int, label: str) -> None:
        """Drive the toggle-bar, body and row progress bars together."""
        step = self.engine.current
        if step is None or total <= 0:
            return
        index = self._steps.index(step)
        scale = 1000  # sub-units per step, for a smooth overall percentage
        done = index * scale + int(max(0.0, min(current / total, 1.0)) * scale)
        grand = len(self._steps) * scale
        if self.toggle_progress.maximum() != grand:
            self.toggle_progress.setRange(0, grand)
        self.toggle_progress.setValue(done)
        text = f"Queue {self._position(step.id)}: {step.display_label}"
        self.body_progress_row.update(done, grand, f"{text}: {label}" if label else text)
        self._step_rows[index].update_progress(int(current), int(total))

    def _finalize_queue(self) -> None:
        """Release the busy state, report problems, emit ``queue_finished``."""
        if self._queue_flag:
            set_queue_active(False)
            self._queue_flag = False
        self._disconnect_active_progress()
        self.toggle_progress.setVisible(False)
        self.toggle_progress.setRange(0, 0)
        self.body_progress_row.finish()
        self.body_progress_row.setVisible(False)
        self._refresh_run_buttons()
        print(f"\n{'=' * 60}\n  🛒 Queue finished\n{'=' * 60}\n", file=sys.stderr)
        self.queue_finished.emit()

        # A stopped step is not listed: the user stopped it, and it runs again
        # on the next "Run Queue".
        problems = [
            f"  • {s.display_label}: {s.message}"
            for s in self._steps
            if s.id in self._run_ids and s.status in (StepStatus.FAILED, StepStatus.SKIPPED)
        ]
        if problems:
            self._inform("Queue Finished", "These steps did not run:\n" + "\n".join(problems))
