"""Adding to a queue that is running, or behind a job started with a Run button."""

from __future__ import annotations

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication

from behav3d.core.queue_model import Artifact, ItemStatus, StepIO
from behav3d.core.run_plan import RunPlan, cascade_plans
from behav3d.napari import _queue_steps
from behav3d.napari._background_runner import (
    background_work_descriptions,
    failure_count,
    set_queue_active,
)
from behav3d.napari._queue_existing import PLANNED_STEP_TYPES
from behav3d.napari._queue_job import set_rewrite_probe
from behav3d.napari._queue_steps import QueueStep, StepType

#: How often a job started by hand is checked. It has ended after two idle checks,
#: so a follow-up job it starts is not mistaken for the end.
_SETTLE_MS = 400

#: The Segmentation tab's pages with a "⏹  Stop after this timepoint" button.
_STOP_PAGES = ("apoc_page", "convpaint_page", "pixel_classifier_page", "cellpose_sam_page")


def _open_dialog():
    return QApplication.activeModalWidget()


class QueueLiveMixin:
    """For :class:`ProcessingQueuePanel`."""

    def _init_live(self) -> None:
        #: Set by "Stop after current step": additions then wait for Run Queue.
        self._stopped_by_user = False
        #: A page Stop was clicked while the queue waited behind a job started by hand.
        self._external_stopped = False
        self._watched_stops: list = []
        set_rewrite_probe(self.is_rewriting)

    def is_rewriting(self, kind: str, cell_type: str) -> bool:
        current = self.engine.current
        if current is None:
            return False
        artifact = Artifact(kind, cell_type)
        return artifact in current.io.rewrites or artifact in current.io.deletes

    def _manual_jobs(self) -> list:
        """What is running that the queue did not start."""
        if self.engine.running:
            return []
        return background_work_descriptions(include_queue=False)

    def _prepare_live(self, step: QueueStep) -> bool:
        """Ask now about existing data and conflicts; nothing is asked mid-run."""
        types = {s.step_type for s in self._steps if s.status is not ItemStatus.DONE}
        pair = {StepType.SEGMENT, StepType.APOC_SEGMENT}
        if step.step_type in pair and pair <= types | {step.step_type}:
            self._inform("Queue Conflict", "The queue already has the other segmentation "
                                           "method. Only one of the two can run.")
            return False
        items = self._plan_items(step)
        coarse = self._check_existing_data(
            exclude_types=PLANNED_STEP_TYPES, steps=[step])
        planned = self._build_step_plans(
            {} if items is None else {0: items}, coarse, labels={0: step.display_label})
        if planned is None:
            return False
        skip_existing, plans = planned
        if items and 0 not in plans:
            choose = RunPlan.skip_existing if skip_existing else RunPlan.overwrite_all
            plans = {0: choose(items)}
        self._live_choice = skip_existing, plans
        return True

    def _register_live(self, step: QueueStep) -> None:
        skip_existing, plans = self._live_choice
        if 0 in plans:
            self._step_plans[step.id] = plans[0]
        self._skip_by_id[step.id] = skip_existing
        self._run_ids.add(step.id)
        self._recascade()

    def _recascade(self) -> None:
        """A step added mid-run can make a later step's "keep existing" stale."""
        ids = [s.id for s in self._steps if s.id in self._step_plans
               and s.status in (ItemStatus.PENDING, ItemStatus.RUNNING)]
        tracking = self.tracking_tab
        members = getattr(tracking, "plan_members", dict)() if tracking is not None else {}
        plans, _ = cascade_plans([self._step_plans[i] for i in ids], members)
        self._step_plans.update(zip(ids, plans))

    def _adopt_manual_job(self, jobs: list) -> None:
        """Show the running job as the first row; the waiting steps follow it."""
        step = QueueStep(
            id=0, step_id=StepType.EXTERNAL.value, params={"desc": jobs[0]}, io=StepIO(),
            context=_queue_steps.project_context(self.metadata_loader),
        )
        self.engine.adopt(step)
        self._failures_before = failure_count()
        self._watch_page_stops()
        self._show_progress("Queue: waiting for the running job…")
        QTimer.singleShot(_SETTLE_MS, self._check_external)

    def _check_external(self, idle_before: bool = False) -> None:
        current = self.engine.current
        if current is None or current.step_type != StepType.EXTERNAL:
            return
        # A dialog of the finished job may still have work to do when closed.
        idle = not background_work_descriptions(include_queue=False) and _open_dialog() is None
        if not (idle and idle_before):
            QTimer.singleShot(_SETTLE_MS, lambda: self._check_external(idle))
            return
        stopped = self._external_stopped
        self._unwatch_page_stops()
        if failure_count() > self._failures_before:
            self._stopped_by_user = True  # nothing more starts until Run Queue
            self.engine.request_stop()
            self.engine.fail(current.id, "The job failed.")
            self._inform("Queue Not Started",
                         "The job started by hand failed, so the waiting steps were not run.")
            return
        if stopped:
            # Like a failure: the queue stops and the waiting steps stay waiting (D10).
            self._stopped_by_user = True  # nothing more starts until Run Queue
            self.engine.stop_item(
                current.id, "Stopped on its page, so the waiting steps were not run.")
            return
        set_queue_active(True)
        self._queue_flag = True
        self.engine.complete(current.id)

    # ── a page Stop during a job started by hand ───────────────────────────

    def _stop_controls(self) -> list:
        """The ``RunControls`` of the Segmentation tab's pages (interface 5)."""
        tab = getattr(self, "segmentation_tab", None)
        found = []
        for name in _STOP_PAGES:
            controls = getattr(getattr(tab, name, None), "run_controls", None)
            if controls is not None and all(controls is not c for c in found):
                found.append(controls)
        return found

    def _watch_page_stops(self) -> None:
        """Note a page Stop while the queue waits behind a job started by hand."""
        self._unwatch_page_stops()
        self._external_stopped = self._a_page_is_stopping()
        for controls in self._stop_controls():
            signal = getattr(controls, "stop_requested", None)
            try:
                signal.connect(self._on_page_stop)
            except (AttributeError, TypeError, RuntimeError):
                continue
            self._watched_stops.append(signal)

    def _unwatch_page_stops(self) -> None:
        signals, self._watched_stops = self._watched_stops, []
        for signal in signals:
            try:
                signal.disconnect(self._on_page_stop)
            except (TypeError, RuntimeError):
                pass  # already disconnected or the page is gone

    def _on_page_stop(self) -> None:
        current = self.engine.current
        if current is not None and current.step_type == StepType.EXTERNAL:
            self._external_stopped = True

    def _a_page_is_stopping(self) -> bool:
        """Stop was clicked before the queue took the job over."""
        tab = getattr(self, "segmentation_tab", None)
        for name in _STOP_PAGES:
            session = getattr(getattr(tab, name, None), "live_session", None)
            try:
                if session is not None and session.stop.is_set() is True:
                    return True
            except Exception:
                continue  # not a run session
        return False

    def add_from_notice(self, add) -> None:
        """*add* queues a step; start it if there is nothing left to wait for."""
        before = {s.id for s in self._steps}
        add()
        added = any(s.id not in before for s in self._steps)
        if added and not self.engine.running and not self._stopped_by_user \
                and not background_work_descriptions(include_queue=False):
            self._on_run_queue()
