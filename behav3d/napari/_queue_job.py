"""Reports and exports that can run now or be put in the Processing Queue.

A report handler reads its widgets, builds a ``_run`` function holding plain
values and hands it to :meth:`ReportJobMixin._submit`.  The Run button starts it
straight away.  The cart button calls the same handler in collecting mode, which
skips the "data is not there yet" checks and returns the job instead, so the
settings are those on screen when the step was added.  A collected job loads its
data itself when it runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from qtpy.QtCore import QEvent, QObject, Qt, QTimer
from qtpy.QtWidgets import QHBoxLayout, QMessageBox, QPushButton, QWidget

from behav3d.napari._background_runner import (
    any_background_work,
    fire_extra_callback,
    guarded,
)
from behav3d.napari._run_controls import is_stop_button


@dataclass(frozen=True)
class ReportSpec:
    """One queueable report: the Run button, its handler and what it reads."""

    label: str
    button: str
    handler: str
    needs: Tuple[str, ...]
    #: Tables read besides *needs*; whatever rewrites them has to run first.
    uses: Tuple[str, ...] = ()


_TABLES = ("filtered", "features")


def _state(label, button, handler, uses=()):
    return ReportSpec(label, button, handler, ("state_full",), uses)


def _track(label, button, handler, needs=("track_model",), uses=()):
    return ReportSpec(label, button, handler, needs, uses)


REPORTS: Dict[str, ReportSpec] = {
    "state_diagnostics": _state(
        "State Diagnostics", "btn_state_diagnostics", "_on_state_diagnostics"),
    "state_composition": _state(
        "State Composition", "btn_state_composition", "_on_state_composition"),
    "state_transition": _state(
        "State Transitions", "btn_state_transition", "_on_state_transition"),
    "state_heatmap": _state(
        "State Feature Heatmap", "btn_state_feature_heatmap", "_on_state_feature_heatmap"),
    "state_conditions": _state(
        "State Condition Comparison", "btn_condition_comparison", "_on_condition_comparison"),
    "state_killing": _state(
        "Killing by State", "btn_state_killing_report", "_on_state_killing_report",
        _TABLES + ("killing",)),
    "state_contact_type": _state(
        "State Contact Types", "btn_state_contact_type_comparison",
        "_on_state_contact_type_comparison", _TABLES),
    "state_shift": _state(
        "State Shift on Contact", "btn_state_contact_shift", "_on_state_contact_shift",
        _TABLES),
    "state_export": _state(
        "State Backprojection Export", "btn_export_state_bp", "_on_export_state_bp"),
    "track_diagnostics": _track("Track Diagnostics", "btn_diagnostics", "_on_diagnostics"),
    "track_umap": _track("Track UMAP", "btn_umap_only", "_on_umap_only"),
    "track_composition": _track(
        "Track Composition", "btn_track_proportions", "_on_track_proportions"),
    "track_heatmap": _track(
        "Track Feature Heatmap", "btn_feature_heatmap", "_on_feature_heatmap"),
    "track_transitions": _track(
        "Track Transitions", "btn_transition_analysis", "_on_transition_analysis"),
    "track_conditions": _track(
        "Track Condition Comparison", "btn_track_condition_comparison",
        "_on_track_condition_comparison"),
    "track_exemplars": _track(
        "Track Exemplars", "btn_exemplars", "_on_exemplars", ("track_model", "state_full")),
    "track_export": _track(
        "Track Backprojection Export", "btn_export_track_bp", "_on_export_track_bp"),
    "contact_rate": _track(
        "Contact Rate", "btn_contact_rate", "_on_contact_rate_report", uses=_TABLES),
    "contact_composition": _track(
        "Contact Composition", "btn_contact_composition", "_on_contact_composition_report",
        uses=_TABLES),
    "contact_conditions": _track(
        "Contact Condition Comparison", "btn_contact_condition_comparison",
        "_on_contact_condition_comparison", uses=_TABLES),
    "contact_heatmap": _track(
        "Contact Cluster Heatmap", "btn_contact_cluster_heatmap", "_on_contact_cluster_heatmap",
        uses=_TABLES),
    "contact_duration": _track(
        "Contact Duration", "btn_duration_comparison", "_on_duration_comparison",
        uses=_TABLES),
    "contact_types": _track(
        "Contact Types", "btn_contact_type_comparison", "_on_contact_type_comparison",
        uses=_TABLES),
    "contact_overview": _track(
        "Contact Overview", "btn_track_contact_overview", "_on_track_contact_overview",
        ("track_model", "state_full"), _TABLES),
}

#: The reports behind "Run All" in the contact section, in the order they run.
CONTACT_REPORTS = tuple(r for r in REPORTS if r.startswith("contact_"))


def _plain(value: Any):
    """*value* as comparable plain data, or ``Ellipsis`` if it is not."""
    if value is None or isinstance(value, (bool, int, float, str, Path)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_plain(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(str(v) for v in value))
    if isinstance(value, dict):
        return tuple(sorted((str(k), _plain(v)) for k, v in value.items()))
    return ...


def settings_of(fn: Callable) -> tuple:
    """The plain values *fn* closes over, used to spot an identical queued step."""
    names = getattr(getattr(fn, "__code__", None), "co_freevars", ())
    cells = getattr(fn, "__closure__", None) or ()
    values = ((n, _plain(c.cell_contents)) for n, c in zip(names, cells))
    return tuple((n, v) for n, v in values if v is not ...)


@dataclass(frozen=True)
class ReportJob:
    """A prepared report.  Two jobs are equal if they would do the same thing."""

    desc: str
    settings: tuple
    call: dict = field(compare=False)

    def __deepcopy__(self, memo):
        return self  # holds buttons and callbacks, and is never changed


def report_inputs(report_id: str, job: ReportJob) -> dict:
    """What a queued report reads, as queue step parameters."""
    spec = REPORTS[report_id]
    inputs = {"needs": list(spec.needs), "uses": list(spec.uses)}
    settings = dict(job.settings)
    target = settings.get("target_ct")
    if target:
        kind = "track_model" if settings.get("target_source") == "track" else "state_full"
        inputs["target"] = [kind, target]
    return inputs


class ReportJobMixin:
    """For tabs that own ``_bg``, ``progress_row`` and ``viewer``."""

    #: A list while the cart button is collecting a job, otherwise ``None``.
    _collecting: Optional[list] = None
    #: ``(kind, cell_type)`` whose data is awaited, see :meth:`_wait_for_rewrite`.
    _rewrite_wait: Optional[tuple] = None

    def _wait_for_rewrite(self, kind: str, cell_type: str) -> bool:
        """True if the data cannot be loaded yet; it is loaded once it can be."""
        if not being_rewritten(kind, cell_type):
            return False
        if self._rewrite_wait != (kind, cell_type):
            self._rewrite_wait = (kind, cell_type)
            self._log(f"⏳ The results for '{cell_type}' are being rewritten by the queue.")
            QTimer.singleShot(2000, self._poll_rewrite)
        return True

    def _poll_rewrite(self) -> None:
        """Only look; reloading on every check would reset the settings on screen."""
        if self._rewrite_wait is None:
            return
        kind, cell_type = self._rewrite_wait
        if cell_type == self._cell_type() and being_rewritten(kind, cell_type):
            QTimer.singleShot(2000, self._poll_rewrite)
            return
        self._rewrite_wait = None
        if cell_type == self._cell_type():
            self._reload()

    def _submit(self, **call) -> None:
        if self._collecting is None:
            self._bg.run(**call)
        else:
            self._collecting.append(
                ReportJob(call["desc"], settings_of(call["fn"]), call)
            )

    def collect_report(self, report_id: str, **kwargs) -> Optional[ReportJob]:
        """Run the report's handler without starting it.  ``None`` if it refused."""
        self._collecting = []
        try:
            getattr(self, REPORTS[report_id].handler)(**kwargs)
            return self._collecting[0] if self._collecting else None
        finally:
            self._collecting = None

    def run_report_job(self, job: ReportJob, extra_callbacks=None) -> None:
        if self._bg.is_running():
            fire_extra_callback(extra_callbacks, "on_failed", "Another operation is running.")
            return
        call = dict(job.call)
        done, failed = call["on_done"], call["on_failed"]

        def _failed(error):
            failed(error)
            fire_extra_callback(extra_callbacks, "on_failed", error)

        def _done(result):
            done(result)
            fire_extra_callback(extra_callbacks, "on_done", result)

        call.update(on_done=guarded(_done, _failed), on_failed=_failed)
        self._bg.run(**call)

    # ── checks that only matter when the report runs now ────────────────

    def _report_busy(self) -> bool:
        return self._collecting is None and self._bg.is_running()

    def _have_data(self, data) -> bool:
        return self._collecting is not None or data is not None

    def _file_ready(self, path) -> bool:
        return self._collecting is not None or bool(path and path.exists())

    def _path_now(self, path):
        """``None`` while collecting, so the job looks the file up when it runs."""
        return None if self._collecting is not None else path

    def _data_source(self, data, path_of: Callable[[], Optional[Path]],
                     read: Callable[[str], Any]) -> Callable[[], Any]:
        """A loader for the job: the loaded data now, or the saved file later."""
        if self._collecting is None:
            return lambda: data

        def _load():
            path = path_of()
            if path is None or not Path(path).exists():
                raise FileNotFoundError(f"Saved result not found: {path}")
            return read(str(path))

        return _load

    # ── cart buttons ───────────────────────────────────────────────────

    def add_report_cart_buttons(self, make_button: Callable[[], QPushButton]) -> None:
        """Put a cart button next to the Run button of every report this tab has."""
        self.report_cart_buttons = {}
        for report_id, spec in REPORTS.items():
            run_button = getattr(self, spec.button, None)
            if run_button is not None:
                cart = beside(run_button, make_button())
                cart.setVisible(not run_button.isHidden())
                offer_queue(run_button, cart)
                self.report_cart_buttons[report_id] = cart


#: Set by the queue panel: called with a function that queues one step.
_queue_offer: Optional[Callable[[Callable[[], None]], None]] = None


def set_queue_offer(handler) -> None:
    global _queue_offer
    _queue_offer = handler


def _ask_add_to_queue(parent) -> bool:
    box = QMessageBox(parent)
    box.setWindowTitle("Something is still running")
    box.setText("Something is still running. You can add this step to the queue "
                "and it will run afterwards.")
    add = box.addButton("Add to queue", QMessageBox.AcceptRole)
    box.addButton(QMessageBox.Cancel)
    box.exec_()
    return box.clickedButton() is add


class _QueueOffer(QObject):
    """While work runs, a press on a Run button offers to queue the step instead.

    A disabled button still passes its events to this filter, so the offer is
    also there on a Run button that a running job has disabled. The exception
    is a segmentation page's Run button while it reads "⏹  Stop after this
    timepoint" (or "Stopping…"): that press belongs to ``RunControls`` and must
    stop the run, so it is let through (:func:`is_stop_button`).
    """

    def __init__(self, run_button: QPushButton, cart: QPushButton) -> None:
        super().__init__(run_button)
        self._run_button, self._cart = run_button, cart
        run_button.installEventFilter(self)

    def _offer(self) -> None:
        if _queue_offer is not None and _ask_add_to_queue(self._run_button.window()):
            _queue_offer(self._cart.click)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        kind = event.type()
        pressed = (
            (kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick)
             and event.button() == Qt.LeftButton)
            or (kind == QEvent.KeyPress and event.key() == Qt.Key_Space)
        )
        if not pressed or _queue_offer is None or not any_background_work():
            return False
        if is_stop_button(self._run_button):
            return False  # it is the Stop button of the running job: let RunControls stop it
        if self._cart.isHidden() or not self._cart.isEnabled():
            return False  # it cannot be queued: the usual notice applies
        QTimer.singleShot(0, self._offer)
        return True


def offer_queue(run_button: QPushButton, cart: QPushButton) -> None:
    _QueueOffer(run_button, cart)


#: Set by the queue panel: ``(kind, cell_type) -> bool``.
_rewrite_probe: Optional[Callable[[str, str], bool]] = None


def set_rewrite_probe(probe) -> None:
    global _rewrite_probe
    _rewrite_probe = probe


def being_rewritten(kind: str, cell_type: str) -> bool:
    """True while the running queue step writes or deletes that data."""
    return _rewrite_probe is not None and _rewrite_probe(kind, cell_type)


def make_cart_button() -> QPushButton:
    button = QPushButton("+🛒")
    button.setFixedSize(36, 28)
    button.setToolTip("Add to Processing Queue")
    button.setStyleSheet(
        "QPushButton { background: #1a1a2e; color: #ffc107; "
        "border: 1px solid #ffc107; border-radius: 4px; "
        "font-size: 11px; font-weight: bold; }"
        "QPushButton:hover { background: #ffc107; color: #1a1a2e; }"
    )
    return button


def beside(widget: QWidget, extra: QWidget) -> QWidget:
    """Place *extra* on the same row as *widget*, where *widget* already is."""
    box = QWidget()
    widget.parentWidget().layout().replaceWidget(widget, box)
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(widget, stretch=1)
    row.addWidget(extra)
    return extra
