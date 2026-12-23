"""One segmentation run with live preview, on the GUI side (build-plan interface 9).

A segmentation page makes a :class:`LiveRunSession` for each run (interactive or queued) and
drives it like this::

    session = LiveRunSession(page, method="APOC", page_key="apoc", viewer=viewer,
                             controls=page.run_controls, progress_row=tab.progress_row,
                             log=tab._log, interactive=True, live_preview=None,
                             extra_callbacks=extra_callbacks, unsaved_probes=probes,
                             viz_tab=viz_tab)
    plan = session.prepare(plan, metadata=md, out_dir=out, cell_types=cts, run_params=params)
    if plan is None:
        return                                  # cancelled, or nothing left to run
    session.start()                             # Run -> Stop, Follow latest, reader, preview
    backend(..., plan=plan, events=session.events, stop=session.stop)   # worker thread
    outcome = session.finish(error)             # GUI thread, after the backend returned

What the session does (spec D6, D7, D9, D14, D18, D20, D22; R-2 … R-4, R-7, R-8, R-14, R-15,
R-18, R-19, R-21, R-22, R-24, R-27, R-28):

* :meth:`~LiveRunSession.prepare` (GUI thread), after the page's existing-outputs prompt:
  the manual-edit warning (D22; the open Segment editor's unsaved unit is included, also with
  the preview off, B10), then the unsaved-work question (D6) when the run would clear the
  viewer. A queue run (``interactive=False``) shows neither: the queue asked already (D23) and
  unsaved work turns the preview off at the first sample.
* The backend's events go to a :class:`~behav3d.core.live_run.RunLedger` on the worker thread.
  The session's listener only records, hands the frame to the
  :class:`~behav3d.napari._live_preview_reader.PreviewReader` (non-blocking) and queues work to
  the GUI thread with ``redispatch_to_gui_thread``: no file I/O on the backend's hook (B27).
  Without a GUI thread nothing is queued, so no mark is written on a worker thread (B38).
* First sample with work (GUI thread): an interactive run checks unsaved work again, closes a
  clean Segment editor and clears the viewer; a queue run clears it only when
  :func:`~behav3d.napari._live_preview.viewer_is_free` (D7). Otherwise the run goes on without
  preview, with a log line and the label suffix " · no preview (see log)".
* ``segments_replaced_at`` is written (``mark_segments_replaced``) on the GUI thread when an
  "Overwrite anyway" unit's sample starts, never at the click (B9).
* The progress row shows "<sample> (i/n) · k/T timepoints — NN% — ETA" (D9); the bar counts the
  timepoints this run does over every pass with work.
* :meth:`~LiveRunSession.finish` sets the outcome (done, stopped, failed), its row label and
  log text (D18, R-15, R-22) and puts the Run buttons back.

Additions to interface 9 (keyword-only and optional; nothing renamed): ``start(button=None)``,
``outcome``, ``live_preview``, ``overwritten_units``, ``skipped_units``,
``wrap_progress(progress_cb)``, ``mark_replaced(sample, cell_type=None)`` (Cellpose v3, which
sends no events), ``expect_overwrite(units)`` and ``finished_samples(cell_type=...)``.

This module never imports ``_segmentation.py``: the page passes callables and
:class:`UnsavedProbe` objects.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from behav3d.core.live_run import (
    NO_PREVIEW_SUFFIX,
    RunLedger,
    RunOutcome,
    StopRequest,
    failed_label,
    progress_text,
    stop_log_message,
    stopped_label,
)
from behav3d.core.manual_edits import (
    EditedUnit,
    RecordNotWritable,
    apply_skip,
    describe_units,
    format_row,
    mark_segments_replaced,
    units_for_segmentation,
)
from behav3d.core.run_plan import (
    ALL_CELL_TYPES,
    Action,
    RunPlan,
    Status,
    scan_pixelclassifier_items,
    scan_segmentation_items,
    segmentation_output_path,
    zarr_n_timepoints,
)
from behav3d.napari._background_runner import fire_extra_callback, redispatch_to_gui_thread
from behav3d.napari._run_dialogs import MAX_ROWS, ask_manual_edits, ask_unsaved_work

__all__ = ["LiveRunSession", "UnsavedProbe"]

_log = logging.getLogger(__name__)

_DOT = " \u00b7 "
_DEAD = "dead"

#: Methods whose Stop log mentions 'Generate Training Data' (trained classifiers).
_TRAINED = frozenset({"apoc", "convpaint", "pixel_classifier"})

_METHOD_KEYS = {
    "apoc": "apoc",
    "convpaint": "convpaint",
    "pixel_classifier": "pixel_classifier",
    "pixelclassifier": "pixel_classifier",
    "cellpose_sam": "cellpose_sam",
    "cpsam": "cellpose_sam",
    "cellpose": "cellpose",
    "cellpose_v3": "cellpose",
}


def _method_key(*names) -> Optional[str]:
    """The manual-edits method key of the first name that is known (page key, then method)."""
    for name in names:
        if not name:
            continue
        key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        if key in _METHOD_KEYS:
            return _METHOD_KEYS[key]
    return None


def _join_and(names: Sequence[str]) -> str:
    names = [str(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


@dataclass(frozen=True)
class UnsavedProbe:
    """One source of unsaved work on a segmentation page (spec D6).

    ``label`` is the page's method name ("Pixel Classifier", "APOC", …), used in "ends your
    labeling session on the <label> page". ``is_unsaved()`` says whether a labeling session is
    active; ``save()`` saves its labels (False = failed); ``end()`` ends the session.
    """

    label: str
    is_unsaved: Callable[[], bool]
    save: Callable[[], bool]
    end: Callable[[], None]


class _Listener:
    """The session's :class:`~behav3d.core.live_run.RunEvents` listener (worker thread).

    Kept tiny: no file I/O, no widgets. Everything else is queued to the GUI thread.
    """

    def __init__(self, session: "LiveRunSession") -> None:
        self._s = session

    def sample_started(self, start) -> None:
        s = self._s
        if s._closed:
            return
        s._to_gui(s._gui_sample_started, start)  # queued before any frame of this pass
        reader = s._reader
        if reader is not None:
            reader.begin(start)

    def timepoint_done(self, sample, t, cell_type=None) -> None:
        s = self._s
        if s._closed:
            return
        reader = s._reader
        if reader is not None:
            reader.post(sample, t)
        s._request_progress()

    def sample_finished(self, sample, cell_type=None) -> None:
        s = self._s
        if not s._closed:
            s._request_progress()


class LiveRunSession:
    """Run session for one segmentation run of one page (interface 9).

    Parameters
    ----------
    page
        The page widget: parent of the dialogs and owner of the progress-row outcome. Only
        ``page.metadata_loader.behav3d_parameters`` is read (saved raw display settings).
    method
        Display name ("APOC", "ConvPaint", "Pixel Classifier", "Cellpose-SAM", "Cellpose").
    page_key
        ``RunControls`` page key ("apoc", "convpaint", "pixel_classifier", "cellpose_sam"), or
        "cellpose" for Cellpose v3 (manual-edit warning only, no preview).
    viewer
        The napari viewer (or ``ViewerModel``).
    controls
        The page's ``RunControls`` (``None``: no Run/Stop handling and no preview).
    progress_row
        The tab's ``ProgressBarRow`` (or ``None``).
    log
        ``callable(message)``, called on the GUI thread.
    interactive
        False for queue runs: no dialogs; unsaved work or a viewer in use turns the preview off.
    live_preview
        Whether this run shows the preview; ``None`` reads "Show live preview".
    extra_callbacks
        The run's ``extra_callbacks``; the session fires ``on_message`` (queue row text) and
        ``on_stopped`` (Stop log text). ``on_done`` / ``on_failed`` stay the page's.
    unsaved_probes
        :class:`UnsavedProbe` for every page whose labeling session the clear would end.
    viz_tab
        The ``VisualizationTab`` (Segment editor state), or ``None``.
    """

    def __init__(self, page, *, method: str, page_key: str, viewer, controls, progress_row,
                 log: Callable[[str], Any], interactive: bool, live_preview: Optional[bool],
                 extra_callbacks: Optional[Mapping[str, Callable]] = None,
                 unsaved_probes: Iterable[UnsavedProbe] = (), viz_tab=None) -> None:
        self.page = page
        self.method = str(method)
        self.page_key = str(page_key)
        self.viewer = viewer
        self.controls = controls
        self.progress_row = progress_row
        self._log_fn = log
        self.interactive = bool(interactive)
        self.extra_callbacks = extra_callbacks
        self.unsaved_probes: Tuple[UnsavedProbe, ...] = tuple(unsaved_probes or ())
        self.viz_tab = viz_tab

        if live_preview is None:
            try:
                live_preview = bool(controls.live_preview_enabled()) if controls is not None else False
            except Exception:
                live_preview = False
        self._method_key = _method_key(page_key, method)
        # Cellpose v3 has no events: never a preview
        self._preview_on = bool(live_preview) and controls is not None and viewer is not None \
            and self._method_key != "cellpose"

        self._stop = StopRequest()
        self._listener = _Listener(self)
        self._ledger = RunLedger([self._listener])

        # prepare()
        self._plan: Optional[RunPlan] = None
        self._metadata = None
        self._out_dir: Optional[Path] = None
        self._cell_types: Optional[List[str]] = None
        self._only_cell_types: Optional[List[str]] = None
        self._run_params: Dict[str, Any] = {}
        self._overwrite_units: List[EditedUnit] = []
        self._skipped_units: List[EditedUnit] = []

        # run state
        self._lock = threading.Lock()
        self._started = False
        self._finished = False
        self._closed = False  # set by finish(): the listener does nothing afterwards
        self._outcome: Optional[RunOutcome] = None
        self._lp = None
        self._reader = None
        self._stop_connected = False
        self._decided = False  # the first-sample preview decision was made
        self._off_suffix = False  # " · no preview (see log)" for the rest of the run
        self._unavailable: Optional[str] = None  # sample of the GUI's current pass without preview
        self._handled: Set[Tuple[Optional[str], str]] = set()  # passes whose start the GUI handled
        self._marked: Set[int] = set()  # indexes into _overwrite_units already marked
        self._progress_pending = False
        # planned passes with work (GUI thread writes, any thread reads under _lock)
        self._order: List[Tuple[Optional[str], str]] = []
        self._estimates: Dict[Tuple[Optional[str], str], int] = {}
        self._extra: Dict[Optional[str], int] = {}
        self._sample_rank: Dict[str, int] = {}

    # ── interface ───────────────────────────────────────────────────────────
    @property
    def events(self) -> RunLedger:
        """The ``RunEvents`` to pass to the backend (a :class:`RunLedger`)."""
        return self._ledger

    @property
    def stop(self) -> StopRequest:
        """The ``StopRequest`` to pass to the backend; set by the Stop button."""
        return self._stop

    @property
    def outcome(self) -> Optional[RunOutcome]:
        """How the run ended (None until :meth:`finish`)."""
        return self._outcome

    @property
    def live_preview(self) -> bool:
        """Whether this run (still) shows the live preview."""
        return self._preview_on

    @property
    def overwritten_units(self) -> List[EditedUnit]:
        """Units the user chose "Overwrite anyway" for (their records are marked at sample start)."""
        return list(self._overwrite_units)

    @property
    def skipped_units(self) -> List[EditedUnit]:
        """Units "Skip edited samples" excluded from the plan."""
        return list(self._skipped_units)

    def prepare(self, plan: Optional[RunPlan], *, metadata, out_dir, cell_types,
                families=None, only_cell_types=None, run_params=None) -> Optional[RunPlan]:
        """Manual-edit warning (D22), then the unsaved-work question (D6). GUI thread.

        Call after the page's existing-outputs prompt with the plan it produced (``None`` when
        nothing existed). ``metadata`` should hold the rows the backend will process. Returns
        the plan to run (a ``RunPlan.custom`` one when ``plan`` was ``None``), or ``None`` when
        the user cancelled or nothing is left to run.
        """
        self._metadata = metadata
        self._out_dir = Path(out_dir) if out_dir is not None else None
        self._cell_types = [str(c) for c in cell_types] if cell_types is not None else None
        self._only_cell_types = [str(c) for c in only_cell_types] if only_cell_types else None
        self._run_params = dict(run_params or {})
        self._overwrite_units = []
        self._skipped_units = []

        editor_unit = None
        if self.viz_tab is not None:
            try:
                editor_unit = self.viz_tab.editor_unsaved_unit()
            except Exception:
                _log.debug("live run: editor state not readable", exc_info=True)

        units: List[EditedUnit] = []
        if self._method_key is not None and metadata is not None and out_dir is not None:
            try:
                units = list(units_for_segmentation(
                    self._method_key, plan, metadata, out_dir, self._cell_types, families=families,
                    only_cell_types=self._only_cell_types, run_params=self._run_params,
                    unsaved=editor_unit))
            except Exception as exc:
                _log.warning("live run: manual-edit check failed", exc_info=True)
                self._log(f"Could not check for manual edits ({type(exc).__name__}); "
                          "the run goes on without that check.")

        if plan is None:
            plan = self._custom_plan()

        if units and not self.interactive:
            # The queue asked already (D23): every unit that still runs was confirmed.
            self._overwrite_units = units
        elif units:
            rows = [format_row(u) for u in units]
            answer = ask_manual_edits(self.page, "segmentation", rows)
            if answer == "cancel":
                self._log(f"{self.method} segmentation cancelled (manual edits).")
                return None
            if len(rows) > MAX_ROWS:
                self._log("Edited tracked segments:\n" + "\n".join(f"  {r}" for r in rows))
            if answer == "skip":
                plan = apply_skip(plan, units, self._method_key)
                self._skipped_units = units
                self._log(f"Skipping edited samples (manual edits): {describe_units(units)}")
                if not self._any_work(plan):
                    self._log("Nothing to run: all selected samples have manual edits")
                    return None
            else:
                self._overwrite_units = units
                self._log(f"Overwriting manual edits: {describe_units(units)}")

        if self.interactive and self._preview_on:
            if not self._ask_unsaved_work():
                self._overwrite_units = []
                return None

        self._plan = plan
        return plan

    def start(self, button=None) -> None:
        """The run starts (GUI thread, right before the backend): Run -> Stop (``button``,
        default the batch Run button), Follow latest when previewing, reader and preview ready.
        """
        if self._started:
            return
        self._started = True
        self._ensure_gui_invoker()
        try:
            self._plan_passes()
        except Exception:
            _log.debug("live run: planning the progress bar failed", exc_info=True)
        if self._preview_on:
            try:
                self._make_preview()
            except Exception as exc:
                _log.warning("live run: live preview could not start", exc_info=True)
                self._close_preview()
                self._preview_on = False
                self._log(f"Live preview could not start ({type(exc).__name__}); the run goes on without it.")
        if self.controls is not None:
            try:
                self.controls.set_running(button, follow=self._preview_on)
                self.controls.stop_requested.connect(self._on_stop_clicked)
                self._stop_connected = True
            except Exception:
                _log.warning("live run: run controls not updated", exc_info=True)
        row = self.progress_row
        if row is not None:
            try:
                row.set_owner(self.page)
                row.set_outcome(None)
            except Exception:
                _log.debug("live run: progress row not reset", exc_info=True)

    def finish(self, error: Optional[str] = None) -> RunOutcome:
        """The backend returned (``error`` None) or raised (``error`` its message); GUI thread.

        Returns the outcome: FAILED with an error, else STOPPED after Stop, else DONE. Safe to
        call more than once (the first outcome stays).
        """
        if self._finished or self._outcome is not None:
            return self._outcome
        if error:
            outcome = RunOutcome.FAILED
        elif self._stop.is_set():
            outcome = RunOutcome.STOPPED
        else:
            outcome = RunOutcome.DONE
        self._outcome = outcome
        if not self._on_gui_thread():
            self._to_gui(self._finish_gui, outcome)
            return outcome
        self._finish_gui(outcome)
        return outcome

    def finished_samples(self, cell_type: Any = ...) -> List[str]:
        """Samples that got ``sample_finished`` in this run, in finish order.

        By default over every pass (a Cellpose-SAM sample is listed once, when any of its cell
        types finished); ``cell_type=`` (``None`` for the other methods) limits it to one.
        """
        if cell_type is not ...:
            return self._ledger.finished_samples(cell_type)
        out: List[str] = []
        for start in self._ledger.started():
            if self._ledger.is_finished(start.sample, start.cell_type) and start.sample not in out:
                out.append(start.sample)
        return out

    # ── helpers for the pages (additive) ────────────────────────────────────
    def wrap_progress(self, progress_cb: Optional[Callable]) -> Optional[Callable]:
        """``progress_cb`` for the backend: the backend's own numbers until the first sample
        starts (model loading …), then the session's (D9), so the row never flips between two
        texts. Thread-safe; ``None`` stays ``None``."""
        if progress_cb is None:
            return None

        def _cb(current, total, label=""):
            numbers = None if self._closed else self._progress_numbers()
            if numbers is None:
                return progress_cb(current, total, label)
            value, total_, text = numbers
            return progress_cb(value, total_ if value > 0 else 0, text)

        return _cb

    def mark_replaced(self, sample: str, cell_type: Optional[str] = None) -> int:
        """Mark the "Overwrite anyway" units of ``sample`` (and ``cell_type``) as replaced, on
        the GUI thread, for backends without events (Cellpose v3, B28). Returns how many."""
        if not self._on_gui_thread():
            return 0  # never on a worker thread (B38)
        return self._mark(str(sample), cell_type)

    def expect_overwrite(self, units: Iterable[EditedUnit]) -> None:
        """Add units confirmed elsewhere (e.g. the queue's dialog) to be marked at sample start."""
        for u in units or ():
            if u not in self._overwrite_units:
                self._overwrite_units.append(u)

    # ── prepare() parts ─────────────────────────────────────────────────────
    def _ask_unsaved_work(self) -> bool:
        """D6 question when the clear would lose unsaved work. False = cancelled."""
        sessions = [p for p in self.unsaved_probes if self._probe_unsaved(p)]
        editor = bool(self._editor_state())
        if not sessions and not editor:
            return True
        parts: List[str] = []
        method = self.method
        if len(sessions) == 1:
            method = str(sessions[0].label)
            parts.append("session")
        elif sessions:
            parts.append("ends your labeling sessions on the "
                         f"{_join_and([p.label for p in sessions])} pages")
        if editor:
            parts.append("editor")
        answer = ask_unsaved_work(self.page, method, parts)
        if answer == "cancel":
            self._log(f"{self.method} segmentation cancelled (unsaved work in the viewer).")
            return False
        if answer == "no_preview":
            self._preview_on = False
            self._log("Running without live preview: your layers and unsaved work stay.")
            return True
        failed: List[str] = []
        for probe in sessions:
            try:
                ok = probe.save()
            except Exception as exc:
                _log.warning("live run: saving the %s labels failed", probe.label, exc_info=True)
                ok = False
                failed.append(f"{probe.label} labels ({type(exc).__name__})")
            else:
                if ok is False:
                    failed.append(f"{probe.label} labels")
            if ok is not False:
                try:
                    probe.end()
                except Exception:
                    _log.warning("live run: ending the %s session failed", probe.label, exc_info=True)
        if editor:
            try:
                ok = bool(self.viz_tab.save_editor_edits())
            except Exception as exc:
                _log.warning("live run: saving the segment edits failed", exc_info=True)
                ok = False
                failed.append(f"segment edits ({type(exc).__name__})")
            else:
                if not ok:
                    failed.append("segment edits")
        if failed:
            text = (f"Could not save: {', '.join(failed)}. Nothing was run; "
                    "save your work and run again.")
            self._log(f"{self.method} segmentation cancelled. {text}")
            try:
                from qtpy.QtWidgets import QMessageBox

                QMessageBox.warning(self.page, "Could not save", text)
            except Exception:
                _log.debug("live run: warning box not shown", exc_info=True)
            return False
        saved = [f"{p.label} labels" for p in sessions] + (["segment edits"] if editor else [])
        self._log(f"Saved before the run: {', '.join(saved)}.")
        return True

    def _run_cell_types(self) -> List[str]:
        if self._only_cell_types:
            return list(self._only_cell_types)
        if self._cell_types is not None:
            return list(self._cell_types)
        return _metadata_cell_types(self._metadata)

    def _custom_plan(self) -> Optional[RunPlan]:
        """``RunPlan.custom`` over the scanned items when the page had no plan (D22)."""
        md, out = self._metadata, self._out_dir
        if md is None or out is None:
            return RunPlan.custom([], {})
        cts = self._run_cell_types()
        try:
            if self._method_key == "pixel_classifier":
                items = scan_pixelclassifier_items(md, out, cts)
            elif self._method_key in ("apoc", "convpaint"):
                from behav3d.core.metadata import has_dead_channel

                items = scan_segmentation_items(md, out, cts, include_mask=True,
                                                include_dead=(_DEAD not in cts and has_dead_channel(md)))
            else:
                items = scan_segmentation_items(md, out, cts)
        except Exception:
            _log.debug("live run: scanning outputs failed", exc_info=True)
            items = []
        act = Action.OVERWRITE if self._run_params.get("overwrite") else Action.RUN
        return RunPlan.custom(items, {it.key: act for it in items})

    @staticmethod
    def _any_work(plan: RunPlan) -> bool:
        """True when a non-dead item of ``plan`` is still run or overwritten."""
        items = [it for it in plan.items if it.cell_type != _DEAD]
        if not items:
            return plan.any_work()
        return any(plan.action(it.sample, it.cell_type) is not Action.SKIP for it in items)

    # ── start() parts ───────────────────────────────────────────────────────
    @staticmethod
    def _ensure_gui_invoker() -> None:
        """``redispatch_to_gui_thread`` needs its GUI-thread invoker; a run that is not a
        ``BackgroundOperation`` (e.g. in tests) has not made it yet."""
        try:
            from behav3d.napari import _background_runner as bg

            ensure = getattr(bg, "_ensure_gui_invoker", None)
            if ensure is not None:
                ensure()
        except Exception:
            _log.debug("live run: GUI invoker not created", exc_info=True)

    def _make_preview(self) -> None:
        from behav3d.napari._live_preview import LivePreview
        from behav3d.napari._live_preview_reader import PreviewReader

        controls = self.controls
        self._lp = LivePreview(self.viewer, log=self._log, follow=controls.follow_box,
                               display_settings=self._display_settings,
                               on_unavailable=self._on_unavailable,
                               on_follow_hint=controls.set_follow_hint)
        self._reader = PreviewReader(
            lambda bundle: self._to_gui(self._gui_frame, bundle),
            on_error=lambda err: self._to_gui(self._gui_unavailable, err))

    def _display_settings(self):
        """Visualization's saved raw display (``viewer_display.channels``), read per sample."""
        loader = getattr(self.page, "metadata_loader", None)
        params = getattr(loader, "behav3d_parameters", None) or {}
        try:
            return (params.get("viewer_display") or {}).get("channels") or None
        except Exception:
            return None

    def _plan_passes(self) -> None:
        """Passes with work in run order and their timepoint estimates (progress bar total)."""
        md, plan = self._metadata, self._plan
        if md is None or plan is None or "sample_name" not in getattr(md, "columns", ()):
            return
        mk = self._method_key
        if mk is None or mk == "cellpose":
            return
        samples = [str(s) for s in md["sample_name"].dropna().unique()]
        self._sample_rank = {s: i for i, s in enumerate(samples)}
        status = {it.key: it.status for it in plan.items}
        overwrite_flag = bool(self._run_params.get("overwrite"))

        def work(sample: str, ct: str) -> Tuple[bool, Action]:
            act = plan.action(sample, ct)
            if act is Action.SKIP:
                return False, act
            if act is Action.OVERWRITE:
                return True, act
            st = status.get((sample, ct))
            if st is None and overwrite_flag:
                return True, Action.OVERWRITE
            return st is not Status.COMPLETE, act  # Run on a complete item resumes nothing

        rows = {}
        try:
            for _i, row in md.iterrows():
                rows.setdefault(str(row["sample_name"]), row)
        except Exception:
            rows = {}
        order: List[Tuple[Optional[str], str]] = []
        estimates: Dict[Tuple[Optional[str], str], int] = {}
        cts = self._run_cell_types()
        if mk == "cellpose_sam":
            for ct in cts:
                for s in samples:
                    has, act = work(s, ct)
                    if has:
                        order.append((ct, s))
                        estimates[(ct, s)] = self._estimate(rows.get(s), s, [ct], act)
        else:
            for s in samples:
                if mk == "pixel_classifier":
                    keys = [ALL_CELL_TYPES]
                else:
                    keys = [it.cell_type for it in plan.items if it.sample == s] or list(cts)
                acts = [work(s, ct) for ct in keys]
                if any(has for has, _a in acts):
                    overwrite = all(a is Action.OVERWRITE for has, a in acts if has)
                    seg_cts = [ct for ct, (has, _a) in zip(keys, acts) if has and ct not in (_DEAD, ALL_CELL_TYPES)]
                    if mk == "pixel_classifier" or not seg_cts:
                        seg_cts = list(cts)
                    order.append((None, s))
                    estimates[(None, s)] = self._estimate(
                        rows.get(s), s, seg_cts, Action.OVERWRITE if overwrite else Action.RUN)
        with self._lock:
            self._order = order
            self._estimates = estimates
            self._extra = {}

    def _estimate(self, row, sample: str, cell_types: Sequence[str], act: Action) -> int:
        """Timepoints the backend is expected to segment for one pass (before it starts)."""
        out = self._out_dir
        n_t = None
        candidates = []
        if row is not None:
            try:
                raw = row.get("raw_image_path")
                if isinstance(raw, str) and raw.strip():
                    candidates.append(Path(raw.strip()))
            except Exception:
                pass
        if out is not None:
            candidates.append(out / "images" / sample / f"{sample}.zarr")
        for path in candidates:
            n_t = zarr_n_timepoints(path)
            if n_t:
                break
        if not n_t:
            return 1
        tr = self._run_params.get("timepoint_range")
        if tr is None:
            wanted = set(range(n_t))
        else:
            try:
                first, last = int(tr[0]), int(tr[1])
                wanted = {t for t in range(first, last + 1) if 0 <= t < n_t}
            except Exception:
                wanted = set(range(n_t))
        if act is Action.OVERWRITE or out is None:
            return len(wanted)
        return len(wanted - self._done_before(sample, cell_types))

    def _done_before(self, sample: str, cell_types: Sequence[str]) -> Set[int]:
        out = self._out_dir
        if self._method_key == "pixel_classifier":
            img_dir = out / "images" / sample
            if not (img_dir / ".seg_processing").exists():
                return set()
            done = set()
            for marker in img_dir.glob(".seg_done_*"):
                try:
                    done.add(int(marker.name[len(".seg_done_"):]))
                except ValueError:
                    continue
            return done
        try:
            from behav3d.preprocessing.segmentation.segment_journal import journal_path, read_journal
        except Exception:
            return set()
        done: Optional[Set[int]] = None
        for ct in cell_types:
            journal = read_journal(journal_path(segmentation_output_path(out, sample, ct))) or {}
            ts = {int(t) for t in journal.get("done", []) or []}
            done = ts if done is None else (done & ts)
        return done or set()

    # ── worker → GUI ────────────────────────────────────────────────────────
    @staticmethod
    def _on_gui_thread() -> bool:
        try:
            from qtpy.QtCore import QCoreApplication, QThread

            app = QCoreApplication.instance()
            return app is not None and QThread.currentThread() == app.thread()
        except Exception:
            return False

    @staticmethod
    def _to_gui(fn, *args) -> None:
        """Run ``fn(*args)`` on the GUI thread: at once when already there, queued from a
        worker thread, dropped when there is no GUI thread (B38)."""
        try:
            from qtpy.QtCore import QCoreApplication, QThread

            app = QCoreApplication.instance()
            if app is None:
                return
            if QThread.currentThread() == app.thread():
                fn(*args)
                return
        except Exception:
            _log.debug("live run: GUI hand-off failed", exc_info=True)
            return
        redispatch_to_gui_thread(fn, *args)

    def _request_progress(self) -> None:
        """Coalesced progress refresh (worker thread): one queued render at a time."""
        if self._progress_pending:
            return
        self._progress_pending = True
        self._to_gui(self._gui_progress)

    # ── GUI thread ──────────────────────────────────────────────────────────
    def _gui_progress(self) -> None:
        self._progress_pending = False
        if not self._finished:
            self._render_progress()

    def _gui_frame(self, bundle) -> None:
        lp = self._lp
        if lp is not None and not self._finished:
            lp.frame_ready(bundle)

    def _gui_unavailable(self, error) -> None:
        lp = self._lp
        if lp is not None and not self._finished:
            lp.preview_unavailable(error)

    def _on_unavailable(self, sample) -> None:
        """LivePreview stopped the preview of ``sample`` (R-19): label suffix for that pass."""
        cur = self._ledger.current
        if cur is not None and cur.sample == str(sample):
            self._unavailable = str(sample)
            self._render_progress()

    def _on_stop_clicked(self) -> None:
        self._stop.request()

    def _gui_sample_started(self, start) -> None:
        if self._finished:
            return
        key = (start.cell_type, start.sample)
        if not self._decided:
            self._decided = True
            try:
                self._decide_preview()
            except Exception as exc:
                _log.warning("live run: live preview could not start", exc_info=True)
                self._preview_off(f"{self.method}: no live preview: it could not start "
                                  f"({type(exc).__name__}); the run goes on.")
        if key not in self._handled:
            self._handled.add(key)
            self._mark(start.sample, start.cell_type)
        self._unavailable = None
        if self._lp is not None:
            self._lp.begin_sample(start)
        try:
            self._update_passes(start)
        except Exception:
            _log.debug("live run: progress plan not updated", exc_info=True)
        self._render_progress()

    def _decide_preview(self) -> None:
        """First sample with work: clear the viewer, or go on without preview (D6, D7)."""
        if not self._preview_on or self._lp is None:
            return
        unsaved = self._unsaved_now()
        if unsaved:
            what = _join_and(unsaved)
            if self.interactive:
                self._preview_off(f"{self.method}: no live preview: unsaved work ({what}) appeared "
                                  "after Run; the run goes on and your layers stay.")
            else:
                self._preview_off(f"{self.method} (queue): no live preview: unsaved work ({what}); "
                                  "the run goes on and your layers stay.",
                                  message="no live preview: unsaved work")
            return
        if not self.interactive:
            from behav3d.napari._live_preview import viewer_is_free

            if not viewer_is_free(self.viewer):
                self._preview_off(f"{self.method} (queue): no live preview: viewer in use; "
                                  "the run goes on and your layers stay.",
                                  message="no live preview: viewer in use")
                return
        if self.viz_tab is not None:
            try:
                closed = bool(self.viz_tab.close_editor_for_run())
            except Exception as exc:
                _log.warning("live run: closing the segment editor failed", exc_info=True)
                closed = False
                reason = f"it could not be closed ({type(exc).__name__})"
            else:
                reason = "it has unsaved or running edits"
            if not closed:
                self._preview_off(f"{self.method}: no live preview: the Segment editor stays open "
                                  f"because {reason}; the run goes on and your layers stay.",
                                  message=None if self.interactive else "no live preview: segment editor open")
                return
        from behav3d.napari._live_preview import cleared_message

        n = self._lp.clear_viewer()
        if self.interactive or n:
            self._log(cleared_message(n))
        if not self.interactive:
            hint = f"Live preview: Stop and Follow latest are on the {self.method} page (Segmentation tab)"
            self._log(hint)
            self._message(hint)

    def _preview_off(self, text: str, message: Optional[str] = None) -> None:
        self._preview_on = False
        self._off_suffix = True
        self._close_preview()
        if self.controls is not None:
            try:
                self.controls.follow_box.setVisible(False)
            except Exception:
                pass
        self._log(text)
        if message:
            self._message(message)

    def _close_preview(self) -> None:
        reader, self._reader = self._reader, None
        if reader is not None:
            try:
                reader.close()
            except Exception:
                _log.debug("live run: reader close failed", exc_info=True)
        lp, self._lp = self._lp, None
        if lp is not None:
            try:
                lp.close()
            except Exception:
                _log.debug("live run: preview close failed", exc_info=True)

    def _unsaved_now(self) -> List[str]:
        """What a clear would lose right now (probes and Segment editor)."""
        parts = [f"labeling session on the {p.label} page" for p in self.unsaved_probes
                 if self._probe_unsaved(p)]
        state = self._editor_state()
        if "in_progress" in state:
            parts.append("a segment edit in progress")
        elif state:
            parts.append("unsaved segment edits")
        return parts

    @staticmethod
    def _probe_unsaved(probe: UnsavedProbe) -> bool:
        try:
            return bool(probe.is_unsaved())
        except Exception:
            _log.debug("live run: unsaved probe %r failed", probe.label, exc_info=True)
            return True  # unknown counts as unsaved: never clear over it

    def _editor_state(self) -> Set[str]:
        if self.viz_tab is None:
            return set()
        try:
            return set(self.viz_tab.editor_unsaved_state() or ())
        except Exception:
            _log.debug("live run: editor state not readable", exc_info=True)
            return {"unknown"}

    def _mark(self, sample: str, cell_type: Optional[str]) -> int:
        """``segments_replaced_at`` for the "Overwrite anyway" units this pass rewrites (B9).
        GUI thread only."""
        n = 0
        for i, unit in enumerate(self._overwrite_units):
            if i in self._marked or unit.sample != sample:
                continue
            if cell_type is not None and not self._unit_in_pass(unit, cell_type):
                continue
            self._marked.add(i)
            try:
                mark_segments_replaced(unit.tracked_path)
                n += 1
            except RecordNotWritable as exc:
                self._log(f"Could not mark the edit record of {unit.name} as replaced ({exc}); "
                          "the next segmentation run warns again.")
            except Exception as exc:
                _log.warning("live run: marking %s failed", unit.name, exc_info=True)
                self._log(f"Could not mark the edit record of {unit.name} as replaced "
                          f"({type(exc).__name__}); the next segmentation run warns again.")
        return n

    @staticmethod
    def _unit_in_pass(unit: EditedUnit, cell_type: str) -> bool:
        if unit.items:
            return any(s == unit.sample and c in (cell_type, ALL_CELL_TYPES) for s, c in unit.items)
        return unit.cell_type == cell_type

    def _update_passes(self, start) -> None:
        """A pass started: drop planned passes the backend skipped, and trust its count."""
        key = (start.cell_type, start.sample)
        group = start.cell_type
        started = {(s.cell_type, s.sample) for s in self._ledger.started()}
        with self._lock:
            order = list(self._order)
            if key in order:
                # planned passes before this one that never started were skipped by the backend
                pos = order.index(key)
                order = [k for i, k in enumerate(order) if i >= pos or k in started]
                pos = order.index(key)
                later = [k for k in order[pos + 1:] if k[0] == group and k not in started]
            else:
                later = [k for k in order if k[0] == group and k not in started]
            try:  # the backend knows how many passes of this group have work: trust it
                expected = max(0, int(start.n_samples) - int(start.index) - 1)
            except Exception:
                expected = len(later)
            if len(later) > expected:
                drop = set(later[expected:])
                order = [k for k in order if k not in drop]
                self._extra[group] = 0
            else:
                self._extra[group] = (expected - len(later)) * int(start.n_timepoints)
            self._order = order

    def _progress_numbers(self) -> Optional[Tuple[int, int, str]]:
        """(bar value, bar total, label text) for the current pass; None before any sample."""
        cur = self._ledger.current
        if cur is None:
            return None
        k, _n = self._ledger.progress(cur.sample, cur.cell_type)
        suffixes = [NO_PREVIEW_SUFFIX] if (self._off_suffix or self._unavailable == cur.sample) else []
        text = progress_text(cur, k, suffixes)
        value = self._ledger.n_done_this_run()
        started = self._ledger.started()
        keys = {(s.cell_type, s.sample) for s in started}
        total = sum(max(0, s.n_timepoints - sum(1 for t in s.done if s.in_range(t))) for s in started)
        with self._lock:
            total += sum(self._estimates.get(k_, 0) for k_ in self._order if k_ not in keys)
            total += sum(self._extra.values())
        return value, max(total, value), text

    def _render_progress(self) -> None:
        row = self.progress_row
        if row is None or self._finished:
            return
        numbers = self._progress_numbers()
        if numbers is None:
            return
        value, total, text = numbers
        try:
            if value <= 0:
                row.set_busy(text)
            else:
                row.update(value, total, text)
        except Exception:
            _log.debug("live run: progress row not updated", exc_info=True)

    def _finish_gui(self, outcome: RunOutcome) -> None:
        if self._finished:
            return
        # passes whose start the GUI has not handled yet still get their mark
        for start in self._ledger.started():
            key = (start.cell_type, start.sample)
            if key not in self._handled:
                self._handled.add(key)
                self._mark(start.sample, start.cell_type)
        self._finished = True
        self._closed = True
        reader, self._reader = self._reader, None
        lp, self._lp = self._lp, None
        # The reader's latest-only hand-off may still hold the last done timepoints (a request
        # not served, a frame being read, a bundle queued behind this call): take them as lazy
        # bundles before closing it, so every done timepoint ends on screen (R-6, R-11).
        final = ()
        if reader is not None and lp is not None:
            try:
                final = reader.final_bundles()
            except Exception:
                _log.debug("live run: final preview frames not collected", exc_info=True)
        if lp is not None:
            try:
                lp.finish(outcome, final)
            except Exception:
                _log.warning("live run: preview finish failed", exc_info=True)
            try:
                lp.close()
            except Exception:
                _log.debug("live run: preview close failed", exc_info=True)
        if reader is not None:  # after finish: its caches serve the frame on screen until here
            try:
                reader.close()
            except Exception:
                _log.debug("live run: reader close failed", exc_info=True)
        if self.controls is not None:
            if self._stop_connected:
                try:
                    self.controls.stop_requested.disconnect(self._on_stop_clicked)
                except Exception:
                    pass
                self._stop_connected = False
            try:
                self.controls.set_idle()
            except Exception:
                _log.debug("live run: run controls not reset", exc_info=True)
        row = self.progress_row
        cur = self._ledger.current
        if outcome is RunOutcome.FAILED:
            if cur is None:
                label = failed_label(None)
                text = "Finished timepoints are kept. Run again and choose 'Skip & Resume' to continue."
            else:
                label = failed_label(cur.sample, self._ledger.next_pending(cur.sample, cur.cell_type),
                                     cur.cell_type)
                parts = ["Finished timepoints are kept."]
                if not self._ledger.is_complete(cur.sample, cur.cell_type):
                    where = cur.sample if cur.cell_type is None else f"{cur.sample} ({cur.cell_type})"
                    parts.append(f"{where} is not shown in Visualization until it is complete.")
                parts.append("Run again and choose 'Skip & Resume' to continue.")
                text = " ".join(parts)
            self._log(text)
            self._set_outcome(row, "failed", label)
        elif outcome is RunOutcome.STOPPED:
            sam = self._method_key == "cellpose_sam"
            message = stop_log_message(self._ledger, self._samples_with_work(),
                                       trained=self._method_key in _TRAINED,
                                       cell_types=self._run_cell_types() if sam else None)
            self._log(message)
            if cur is None:
                label = stopped_label(None)
            else:
                k, n = self._ledger.progress(cur.sample, cur.cell_type)
                label = stopped_label(cur.sample, k, n, cur.cell_type)
            self._set_outcome(row, "stopped", label)
            fire_extra_callback(self.extra_callbacks, "on_stopped", message)
        elif row is not None:
            try:
                row.finish()
            except Exception:
                _log.debug("live run: progress row not hidden", exc_info=True)

    @staticmethod
    def _set_outcome(row, kind: str, label: str) -> None:
        if row is None:
            return
        try:
            row.set_outcome(kind, label)
        except Exception:
            _log.debug("live run: outcome label not set", exc_info=True)

    def _samples_with_work(self) -> List[str]:
        """Samples the run had work for, in run order (for the Stop log, R-15)."""
        seen: List[str] = []
        with self._lock:
            keys = list(self._order)
        for start in self._ledger.started():
            keys.append((start.cell_type, start.sample))
        for _ct, s in keys:
            if s not in seen:
                seen.append(s)
        rank = self._sample_rank
        return sorted(seen, key=lambda s: (rank.get(s, len(rank)), seen.index(s)))

    def _message(self, text: str) -> None:
        fire_extra_callback(self.extra_callbacks, "on_message", text)

    def _log(self, message: str) -> None:
        try:
            self._log_fn(message)
        except Exception:
            _log.debug("live run: log callback failed", exc_info=True)


def _metadata_cell_types(metadata) -> List[str]:
    """Every cell type the metadata names (organoid, immune, other)."""
    if metadata is None:
        return []
    try:
        from behav3d.core.metadata import (
            detect_immune_cell_types_from_metadata,
            detect_organoid_types_from_metadata,
            detect_other_cell_types_from_metadata,
        )

        out: List[str] = []
        for fn in (detect_organoid_types_from_metadata, detect_immune_cell_types_from_metadata,
                   detect_other_cell_types_from_metadata):
            for ct in fn(metadata) or ():
                if str(ct) not in out:
                    out.append(str(ct))
        return out
    except Exception:
        return []
