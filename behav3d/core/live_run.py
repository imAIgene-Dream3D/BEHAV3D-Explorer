"""Run contract shared by the segmentation backends, the live preview and the pages.

Qt-free (standard library only), so the backends can import it without pulling in a GUI.

* :class:`StopRequest` is how the page asks a running backend to stop after the
  timepoint(s) in progress. The backend checks it and returns normally.
* :class:`RunEvents` is what a backend reports while it runs: a sample starts (with
  work in this run), a timepoint is fully written, a sample is finished. The
  calls come on the worker thread, return quickly and never raise.
  :data:`NULL_EVENTS` is the do-nothing default.
* :class:`RunLedger` is a thread-safe :class:`RunEvents` that remembers what was
  done and passes every event on to its listeners (the preview, the run session).
* The text helpers build the progress label (D9), the stopped/failed labels (D18)
  and the log message after Stop (R-15) from what the ledger recorded.

``SampleStart.index`` and ``SampleStart.ct_index`` are 0-based; the texts show
them 1-based.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    runtime_checkable,
)

__all__ = [
    "AXIS_ORDERS",
    "NO_PREVIEW_SUFFIX",
    "NULL_EVENTS",
    "RunEvents",
    "RunLedger",
    "RunOutcome",
    "SampleStart",
    "StopRequest",
    "failed_label",
    "format_t_ranges",
    "progress_text",
    "stop_log_message",
    "stopped_label",
]

_log = logging.getLogger(__name__)

#: Axis orders a raw image can be stored in.
AXIS_ORDERS = ("TCZYX", "TZCYX")

#: State suffix for the progress label when a sample has no preview (D6, R-19).
NO_PREVIEW_SUFFIX = "no preview (see log)"

_SEP = " \u00b7 "  # " · "
_DASH = "\u2013"  # en dash in ranges: "t 0–3"
_EM = "\u2014"  # em dash before "see log"

Key = Tuple[Optional[str], str]  # (cell type or None, sample)


# ─────────────────────────────────────────────────────────────────────────────
# Stop request and outcome
# ─────────────────────────────────────────────────────────────────────────────
class StopRequest:
    """A request to stop the run after the timepoint(s) in progress.

    Wraps a :class:`threading.Event`: the GUI thread calls :meth:`request`, the
    backend's worker checks :meth:`is_set` (or waits on it with :meth:`wait`).
    Setting it never interrupts anything by itself.
    """

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = threading.Event()

    def request(self) -> None:
        """Ask the run to stop. Safe to call from any thread, more than once."""
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until a stop is requested or ``timeout`` seconds pass; True if requested."""
        return self._event.wait(timeout)

    def __repr__(self) -> str:
        return f"StopRequest(set={self.is_set()})"


class RunOutcome(str, Enum):
    """How a run ended."""

    DONE = "done"
    STOPPED = "stopped"
    FAILED = "failed"


# ─────────────────────────────────────────────────────────────────────────────
# Sample start
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SampleStart:
    """What a backend reports when it starts a sample that has work in this run.

    ``t_range`` is (first, last), inclusive, in real timepoints. ``label_paths``
    maps the cell types the run writes (plus ``"dead mask"``) to their label zarrs.
    ``done`` are the timepoints already done before this run (resume).
    ``index``/``n_samples`` place the sample among the samples with work;
    for a Cellpose-SAM pass ``cell_type``/``ct_index``/``n_cell_types`` name the
    cell type of this pass. Both indices are 0-based.
    """

    sample: str
    raw_path: Path
    axis_order: str
    t_range: Tuple[int, int]
    label_paths: Dict[str, Path] = field(default_factory=dict, hash=False)
    done: FrozenSet[int] = frozenset()
    index: int = 0
    n_samples: int = 1
    cell_type: Optional[str] = None
    ct_index: int = 0
    n_cell_types: int = 1

    def __post_init__(self) -> None:
        # Normalise types only (frozen: set through object.__setattr__). Nothing is
        # rejected here, so a backend never fails over a preview detail: an axis order
        # outside AXIS_ORDERS is the preview reader's "preview unavailable" case (R-19).
        first, last = (int(v) for v in self.t_range)
        object.__setattr__(self, "sample", str(self.sample))
        object.__setattr__(self, "raw_path", Path(self.raw_path))
        object.__setattr__(self, "axis_order", str(self.axis_order))
        object.__setattr__(self, "t_range", (first, last))
        object.__setattr__(self, "label_paths", {str(k): Path(v) for k, v in self.label_paths.items()})
        object.__setattr__(self, "done", frozenset(int(t) for t in self.done))

    @property
    def key(self) -> Key:
        """(cell type or None, sample): the ledger's key for this pass."""
        return (self.cell_type, self.sample)

    @property
    def n_timepoints(self) -> int:
        """Number of requested timepoints (T in the labels)."""
        return max(0, self.t_range[1] - self.t_range[0] + 1)

    def in_range(self, t: int) -> bool:
        return self.t_range[0] <= int(t) <= self.t_range[1]


# ─────────────────────────────────────────────────────────────────────────────
# Events
# ─────────────────────────────────────────────────────────────────────────────
@runtime_checkable
class RunEvents(Protocol):
    """What a backend reports while it runs.

    Called on the backend's worker thread; every call returns within 5 ms and
    never raises. ``sample_started`` is sent only for a sample that has work in
    this run; ``timepoint_done`` after every array of ``t`` (all cell types and
    the death mask) is written. ``cell_type`` is set only by Cellpose-SAM passes.
    """

    def sample_started(self, start: SampleStart) -> None: ...

    def timepoint_done(self, sample: str, t: int, cell_type: Optional[str] = None) -> None: ...

    def sample_finished(self, sample: str, cell_type: Optional[str] = None) -> None: ...


class _NullEvents:
    """:class:`RunEvents` that does nothing (the backends' default)."""

    __slots__ = ()

    def sample_started(self, start: SampleStart) -> None:
        return None

    def timepoint_done(self, sample: str, t: int, cell_type: Optional[str] = None) -> None:
        return None

    def sample_finished(self, sample: str, cell_type: Optional[str] = None) -> None:
        return None

    def __repr__(self) -> str:
        return "NULL_EVENTS"


NULL_EVENTS: RunEvents = _NullEvents()


class RunLedger:
    """Thread-safe record of a run, and a :class:`RunEvents` that fans out to listeners.

    Records per (cell type, sample): the :class:`SampleStart`, the done set (the
    start's already-done timepoints plus every ``timepoint_done``), and whether
    the pass finished; the order in which passes started; and the current pass
    (the last one started). The backend's worker thread writes, any thread reads;
    every query returns a copy.

    Each event is recorded first and then passed on, in the order of
    registration, to the listeners. A listener that raises is logged and skipped,
    so the ledger itself never raises into the backend.
    """

    def __init__(self, listeners: Iterable[RunEvents] = ()) -> None:
        self._lock = threading.Lock()
        self._listeners: List[RunEvents] = list(listeners)
        self._starts: Dict[Key, SampleStart] = {}
        self._order: List[Key] = []
        self._done: Dict[Key, Set[int]] = {}
        self._new: Dict[Key, Set[int]] = {}
        self._finished: List[Key] = []
        self._current: Optional[SampleStart] = None

    # listeners ----------------------------------------------------------------
    def add_listener(self, listener: RunEvents) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: RunEvents) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _forward(self, name: str, *args, **kwargs) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                getattr(listener, name)(*args, **kwargs)
            except Exception:  # a listener must never break the run
                _log.warning("live run listener %r failed in %s", listener, name, exc_info=True)

    # RunEvents ----------------------------------------------------------------
    def sample_started(self, start: SampleStart) -> None:
        key = (start.cell_type, start.sample)
        with self._lock:
            if key not in self._starts:
                self._order.append(key)
            self._starts[key] = start
            self._done.setdefault(key, set()).update(start.done)
            self._new.setdefault(key, set())
            self._current = start
        self._forward("sample_started", start)

    def timepoint_done(self, sample: str, t: int, cell_type: Optional[str] = None) -> None:
        key = (cell_type, str(sample))
        t = int(t)
        with self._lock:
            done = self._done.setdefault(key, set())
            if t not in done:
                done.add(t)
                self._new.setdefault(key, set()).add(t)
        self._forward("timepoint_done", sample, t, cell_type=cell_type)

    def sample_finished(self, sample: str, cell_type: Optional[str] = None) -> None:
        key = (cell_type, str(sample))
        with self._lock:
            if key not in self._finished:
                self._finished.append(key)
        self._forward("sample_finished", sample, cell_type=cell_type)

    # queries ------------------------------------------------------------------
    @property
    def current(self) -> Optional[SampleStart]:
        """The pass started last, or None before any sample started."""
        with self._lock:
            return self._current

    def start_of(self, sample: str, cell_type: Optional[str] = None) -> Optional[SampleStart]:
        with self._lock:
            return self._starts.get((cell_type, sample))

    def started(self) -> List[SampleStart]:
        """Every pass that started, in start order."""
        with self._lock:
            return [self._starts[k] for k in self._order]

    def done(self, sample: str, cell_type: Optional[str] = None) -> FrozenSet[int]:
        """Timepoints done for the pass: done before this run plus done in it."""
        with self._lock:
            return frozenset(self._done.get((cell_type, sample), ()))

    def done_this_run(self, sample: str, cell_type: Optional[str] = None) -> FrozenSet[int]:
        """Timepoints this run finished for the pass (not counting earlier runs)."""
        with self._lock:
            return frozenset(self._new.get((cell_type, sample), ()))

    def n_done_this_run(self) -> int:
        """Timepoints finished in this run over all passes (the progress bar's value)."""
        with self._lock:
            return sum(len(v) for v in self._new.values())

    def progress(self, sample: str, cell_type: Optional[str] = None) -> Tuple[int, int]:
        """(k, T): done timepoints inside the requested range, and the range's length.

        (0, 0) for a pass that never started.
        """
        with self._lock:
            start = self._starts.get((cell_type, sample))
            if start is None:
                return (0, 0)
            done = self._done.get((cell_type, sample), set())
            k = sum(1 for t in done if start.in_range(t))
            return (k, start.n_timepoints)

    def next_pending(self, sample: str, cell_type: Optional[str] = None) -> Optional[int]:
        """Smallest requested timepoint of the pass not done yet; None if none or not started."""
        with self._lock:
            start = self._starts.get((cell_type, sample))
            if start is None:
                return None
            done = self._done.get((cell_type, sample), set())
            first, last = start.t_range
            for t in range(first, last + 1):
                if t not in done:
                    return t
            return None

    def is_finished(self, sample: str, cell_type: Optional[str] = None) -> bool:
        """True after ``sample_finished`` for the pass."""
        with self._lock:
            return (cell_type, sample) in self._finished

    def is_complete(self, sample: str, cell_type: Optional[str] = None) -> bool:
        """Finished, or every requested timepoint of the pass is done."""
        with self._lock:
            return self._complete_locked((cell_type, sample))

    def _complete_locked(self, key: Key) -> bool:
        if key in self._finished:
            return True
        start = self._starts.get(key)
        if start is None:
            return False
        done = self._done.get(key, set())
        first, last = start.t_range
        return all(t in done for t in range(first, last + 1))

    def finished_samples(self, cell_type: Optional[str] = None) -> List[str]:
        """Samples that got ``sample_finished`` for ``cell_type``, in finish order."""
        with self._lock:
            return [s for ct, s in self._finished if ct == cell_type]

    def progress_text(self, suffixes: Sequence[str] = ()) -> str:
        """:func:`progress_text` for the current pass ("" before any sample started)."""
        start = self.current
        if start is None:
            return ""
        k, _total = self.progress(start.sample, start.cell_type)
        return progress_text(start, k, suffixes=suffixes)

    def __repr__(self) -> str:
        with self._lock:
            return (f"RunLedger(started={len(self._order)}, finished={len(self._finished)}, "
                    f"listeners={len(self._listeners)})")


# ─────────────────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────────────────
def format_t_ranges(timepoints: Iterable[int]) -> str:
    """Timepoints as ranges: ``{0, 1, 3}`` -> ``"t 0–1, 3"``; ``""`` when empty."""
    ts = sorted({int(t) for t in timepoints})
    if not ts:
        return ""
    parts: List[str] = []
    lo = prev = ts[0]
    for t in ts[1:] + [None]:  # type: ignore[list-item]
        if t is not None and t == prev + 1:
            prev = t
            continue
        parts.append(str(lo) if lo == prev else f"{lo}{_DASH}{prev}")
        if t is not None:
            lo = prev = t
    return "t " + ", ".join(parts)


def progress_text(start: SampleStart, k: int, suffixes: Sequence[str] = ()) -> str:
    """Progress label before ProgressBarRow's "— NN% — ETA" (D9, R-18).

    ``"<sample> (i/n) · k/T timepoints"``; a Cellpose-SAM pass starts with
    ``"<ct> (j/m) · "``. ``k`` counts every done timepoint of the sample, also
    those done before this run; with none done yet the text reads
    ``"… · segmenting first timepoint…"``. Each suffix (e.g.
    :data:`NO_PREVIEW_SUFFIX`) is appended after ``" · "``.
    """
    head = f"{start.sample} ({start.index + 1}/{start.n_samples})"
    if start.cell_type is not None:
        head = f"{start.cell_type} ({start.ct_index + 1}/{start.n_cell_types}){_SEP}{head}"
    k = int(k)
    body = "segmenting first timepoint\u2026" if k <= 0 else f"{k}/{start.n_timepoints} timepoints"
    text = f"{head}{_SEP}{body}"
    for suffix in suffixes:
        suffix = str(suffix).strip()
        if suffix.startswith("\u00b7"):
            suffix = suffix[1:].strip()
        if suffix:
            text += _SEP + suffix
    return text


def _where(sample: str, cell_type: Optional[str]) -> str:
    return f"{cell_type}{_SEP}{sample}" if cell_type else sample


def stopped_label(sample: Optional[str], k: int = 0, total: int = 0,
                  cell_type: Optional[str] = None) -> str:
    """Grey label after Stop (D18): ``"Stopped at <ct> · <sample> (k of T timepoints) — see log"``.

    Without a sample (stopped before any sample started): ``"Stopped — see log"``.
    """
    if not sample:
        return f"Stopped {_EM} see log"
    return f"Stopped at {_where(sample, cell_type)} ({int(k)} of {int(total)} timepoints) {_EM} see log"


def failed_label(sample: Optional[str], t: Optional[int] = None,
                 cell_type: Optional[str] = None) -> str:
    """Red label after a failure (D18): ``"Failed at <ct> · <sample> t <t> — see log"``.

    Without ``t`` the timepoint part is left out; without a sample: ``"Failed — see log"``.
    """
    if not sample:
        return f"Failed {_EM} see log"
    at = _where(sample, cell_type)
    if t is not None:
        at += f" t {int(t)}"
    return f"Failed at {at} {_EM} see log"


def _done_phrase(k: int, total: int, done_in_range: Iterable[int]) -> str:
    text = f"{k} of {total} timepoints done"
    ranges = format_t_ranges(done_in_range)
    return f"{text} ({ranges})" if ranges else text


def stop_log_message(ledger: RunLedger, samples: Sequence[str], *, trained: bool,
                     cell_types: Optional[Sequence[str]] = None) -> str:
    """Log message after Stop (R-15), built from the ledger's done sets.

    ``samples`` are the samples the run had work for, in run order (leave out the
    ones the plan skipped, or they are listed as not started). ``cell_types`` is
    given for Cellpose-SAM, whose passes run per (cell type, sample); the message
    then has one part per cell type, e.g. ``"tcell: s1, s2 complete"`` and
    ``"tumor: s1 partial, 1 of 6 timepoints done (t 0); s2 not started"``.
    Otherwise it names the finished samples, each partial sample as
    ``"<sample>: k of T timepoints done (t 0–3)"`` and the samples not started.
    A sample is complete when it finished or every requested timepoint is done.
    ``trained`` adds the 'Generate Training Data' hint (APOC, ConvPaint, Pixel Classifier).
    """
    samples = [str(s) for s in samples]
    parts: List[str] = ["Stopped by user."]
    any_partial = False

    def split(cell_type: Optional[str]) -> Tuple[List[str], List[Tuple[str, str]], List[str]]:
        complete: List[str] = []
        partial: List[Tuple[str, str]] = []
        not_started: List[str] = []
        for s in samples:
            start = ledger.start_of(s, cell_type)
            if start is None:
                not_started.append(s)
            elif ledger.is_complete(s, cell_type):
                complete.append(s)
            else:
                done = [t for t in ledger.done(s, cell_type) if start.in_range(t)]
                partial.append((s, _done_phrase(len(done), start.n_timepoints, done)))
        return complete, partial, not_started

    if cell_types:
        for ct in cell_types:
            complete, partial, not_started = split(str(ct))
            bits: List[str] = []
            if complete:
                bits.append(f"{', '.join(complete)} complete")
            for s, phrase in partial:
                bits.append(f"{s} partial, {phrase}")
            if not_started:
                bits.append(f"{', '.join(not_started)} not started")
            any_partial = any_partial or bool(partial)
            parts.append(f"{ct}: {'; '.join(bits) if bits else 'nothing to do'}.")
        if any_partial:
            parts.append("Partial samples are not shown in Visualization until they are complete.")
    else:
        complete, partial, not_started = split(None)
        if complete:
            parts.append(f"Finished: {', '.join(complete)}.")
        if partial:
            any_partial = True
            listed = "; ".join(f"{s}: {phrase}" for s, phrase in partial)
            if len(partial) == 1:
                parts.append(f"{listed}; it is not shown in Visualization until it is complete.")
            else:
                parts.append(f"{listed}; they are not shown in Visualization until they are complete.")
        if not complete and not partial:
            parts.append("No timepoint was segmented.")
        if not_started:
            parts.append(f"Not started: {', '.join(not_started)}.")

    hint = "Run again and choose 'Skip & Resume' to continue"
    if trained:
        hint += (", or use 'Generate Training Data' to improve the training "
                 "(saved labels load again)")
    parts.append(hint + ".")
    return " ".join(parts)
