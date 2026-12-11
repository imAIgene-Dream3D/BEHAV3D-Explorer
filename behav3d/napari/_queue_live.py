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


def _open_dialog():
    return QApplication.activeModalWidget()


class QueueLiveMixin:
    """For :class:`ProcessingQueuePanel`."""

    def _init_live(self) -> None:
        #: Set by "Stop after current step": additions then wait for Run Queue.
        self._stopped_by_user = False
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
        if failure_count() > self._failures_before:
            self._stopped_by_user = True  # nothing more starts until Run Queue
            self.engine.request_stop()
            self.engine.fail(current.id, "The job failed.")
            self._inform("Queue Not Started",
                         "The job started by hand failed, so the waiting steps were not run.")
            return
        set_queue_active(True)
        self._queue_flag = True
        self.engine.complete(current.id)

    def add_from_notice(self, add) -> None:
        """*add* queues a step; start it if there is nothing left to wait for."""
        before = {s.id for s in self._steps}
        add()
        added = any(s.id not in before for s in self._steps)
        if added and not self.engine.running and not self._stopped_by_user \
                and not background_work_descriptions(include_queue=False):
            self._on_run_queue()
