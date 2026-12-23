"""Live-preview reader: reads finished frames off the GUI thread (spec D17, R-9, R-10, R-13).

Qt-free: this module imports no ``qtpy`` and no ``napari``. ``on_frame`` is called on the
reader's own thread (named ``behav3d-preview-reader``); the caller hands the bundle to the
GUI thread itself (e.g. ``redispatch_to_gui_thread``).

How it is used (build-plan interface 3)::

    reader = PreviewReader(on_frame)   # on_frame(FrameBundle), called on the reader thread
    reader.begin(start)                # a sample (or Cellpose-SAM pass) starts; cheap, no I/O
    reader.post(sample, t)             # timepoint t is fully written; non-blocking, latest-only
    reader.show(sample, t)             # the GUI now shows frame t: load it into the on-screen slot
    reader.final_bundles()             # the run ended: no more reads; lazy bundles of all done frames
    reader.close()                     # stop the thread (joins for at most 1 s)

``start`` is duck-typed (B5): any object with ``sample``, ``raw_path``, ``axis_order``,
``t_range`` (first, last; inclusive), ``label_paths`` (name -> path) and ``done`` (timepoints
already done before this run). ``cell_type`` is read when present.

What the reader guarantees:

* **Latest-only hand-off.** ``post`` only records ``t`` in the sample's done set and replaces
  the pending request; the backend's hook never waits for a read. If several timepoints finish
  while the reader is busy, only the newest one is read and handed on.
* **Each done frame is read once** (raw chunk and every label frame) for the newest frame.
  Older frames are read lazily, only when the GUI displays them.
* **Two cached frames** at most: the *newest* frame (the highest done ``t`` read for the
  current sample) and the *on-screen* frame (the one the GUI displayed last, or asked for with
  ``show``). When a newer frame arrives, the previous newest frame stays cached as the on-screen
  frame if the GUI was displaying it, so the array swap that follows re-reads nothing.
* **Layer arrays are small lazy frame stacks, not dask arrays (F7).** ``FrameBundle.raw_layers``
  and ``label_layers`` are :class:`_FrameStack` objects: indexing one computes only the frames
  asked for, each from the reader's caches (else from disk), and returns numpy. No dask
  scheduler, graph or callback runs when napari slices a preview layer on the GUI thread: under a
  backend that keeps Python's GIL busy (APOC), each GIL hand-back that dask's threaded scheduler
  needs cost about 1 ms, i.e. ~100 ms per update. The channel layers share one frame block per
  timepoint (each takes a view of its channel, never a copy), so one raw read serves every
  channel and extending a layer re-reads nothing. Nothing is cached per array, so a new bundle
  never shows a stale label frame.
* **One read per frame item.** A raw or label frame that the reader thread is reading right now
  is not read a second time by the GUI thread (or the other way round): the second caller waits
  for that read (at most :data:`INFLIGHT_WAIT_S`) and takes its result.
* **The GUI thread only swaps arrays (F1).** A bundle covers frames up to its ``t_end`` only when
  frame ``t_end`` has been read (on the reader thread); a done event that arrives during the
  read waits for the next bundle. A bundle keeps the frames it shows in memory (``held``) while
  it is alive, so a bundle the GUI handles late, after the reader moved on, still shows its
  newest frame without a disk read on the GUI thread.
* **No label frame (and no raw frame) is read before its done event.** The lazy arrays return
  zeros for a timepoint that is not done, without touching the disk.
* A preview problem never fails the run: every error is caught on the reader thread. A raw
  image that cannot be read is reported once per sample through ``on_error`` (a
  :class:`PreviewUnavailable`, also called on the reader thread); that sample then gets no
  bundles.

Additions beyond the fixed interface (all optional, so the interface is unchanged):
``PreviewReader(..., on_error=None)``; the extra :class:`FrameBundle` fields after ``labels``;
:func:`label_stack_from_disk` for the final re-read (R-11), which bypasses every cache (a dask
array, as before F7: the labels become editable after the run);
:meth:`PreviewReader.final_bundles` for the end of a run (T9-fix): the latest-only hand-off can
still hold the last done timepoints when the run returns, so the session asks for one lazy
bundle per sample covering every done timepoint before it closes the reader.
"""

from __future__ import annotations

import functools
import logging
import operator
import threading
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:  # duck-typed at run time (B5)
    from behav3d.core.live_run import SampleStart  # noqa: F401

__all__ = [
    "THREAD_NAME",
    "FrameBundle",
    "PreviewReader",
    "PreviewUnavailable",
    "label_stack_from_disk",
]

_log = logging.getLogger(__name__)

#: Name of the reader thread.
THREAD_NAME = "behav3d-preview-reader"

#: ``close()`` waits at most this long for the thread to end. A read already in progress
#: is not interrupted; the (daemon) thread then ends after it without handing anything on.
JOIN_TIMEOUT_S = 1.0

#: A frame item (raw frame or one label frame) that another thread is reading already is waited
#: for at most this long; after that the caller reads it itself (a stuck read must not hang the GUI).
INFLIGHT_WAIT_S = 10.0

_FROM_DONE = object()  # _bundle(): take the end from the done set

_LABEL_KEY_PREFIX = "behav3d-preview-labels-"  # dask keys of label_stack_from_disk (final re-read)


# ─────────────────────────────────────────────────────────────────────────────
# Public data types
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)  # compared by identity: it holds arrays
class FrameBundle:
    """One frame read by the reader, handed to ``on_frame``.

    The first four fields are the fixed interface. The rest describe the layers to swap in:

    * ``done``: every done timepoint of the sample known when the bundle was made (incl. the
      ones done before this run).
    * ``t_first`` / ``t_end``: the layers cover ``t_first … t_end``, the unbroken run of done
      timepoints from the first timepoint of the range (``t_end`` is None while ``t_first``
      itself is not done; the layers are then empty).
    * ``raw_layers``: one lazy ``(n, Z, Y, X)`` :class:`_FrameStack` per channel,
      ``n = t_end - t_first + 1``, sharing one frame block per timepoint.
    * ``label_layers``: one lazy ``(n, Z, Y, X)`` :class:`_FrameStack` per label name.
    * ``on_screen``: True when the bundle answers ``show()`` (no new timepoint is done).
    * ``held``: the reader's frames this bundle shows (frame ``t`` and frame ``t_end``). Holding
      them keeps them in memory while the bundle waits for, or is handled by, the GUI thread, so
      displaying them reads nothing even when the reader has moved on (F1). Not for callers.
    """

    sample: str
    t: int
    raw: np.ndarray  # (C, Z, Y, X) frame t
    labels: Dict[str, np.ndarray]  # name -> (Z, Y, X) frame t
    done: FrozenSet[int] = frozenset()
    t_first: int = 0
    t_end: Optional[int] = None
    raw_layers: Tuple[Any, ...] = ()
    label_layers: Dict[str, Any] = field(default_factory=dict)
    on_screen: bool = False
    cell_type: Optional[str] = None
    held: Tuple[Any, ...] = field(default=(), repr=False)


class PreviewUnavailable(Exception):
    """The preview cannot read a sample's data. ``str()`` is the log line (R-19)."""

    def __init__(self, sample: str, path: Optional[Path], reason: str):
        self.sample = str(sample)
        self.path = Path(path) if path is not None else None
        self.reason = str(reason)
        name = self.path.name if self.path is not None else "?"
        super().__init__(f"Live preview unavailable for {self.sample}: {self.reason} ({name})")


class _AxisOrderError(ValueError):
    """The run's axis order does not fit the raw image (message names no path)."""


class _ReadError(Exception):
    """A read of ``path`` failed on the reader thread."""

    def __init__(self, path: Path, cause: BaseException):
        super().__init__(type(cause).__name__)
        self.path = Path(path)
        self.cause = cause


# ─────────────────────────────────────────────────────────────────────────────
# zarr access
# ─────────────────────────────────────────────────────────────────────────────
def _open_zarr(path: Path):
    """Open a zarr array read-only, the way ``behav3d.io.formats.zarr`` picks the store."""
    import zarr

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path.name)
    if path.name.endswith(".zip"):
        store = zarr.storage.ZipStore(path, mode="r")
    else:
        store = zarr.storage.LocalStore(path, read_only=True)
    return zarr.open_array(store=store, mode="r")


def _label_frame_shape(array_shape) -> Tuple[int, ...]:
    """Shape of one label frame as handed on: (Z, Y, X)."""
    shape = tuple(int(s) for s in array_shape[1:])
    while len(shape) > 3 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) == 2:
        shape = (1,) + shape
    return shape


def _label_frame(arr, t: int) -> np.ndarray:
    frame = np.asarray(arr[int(t)])
    while frame.ndim > 3 and frame.shape[0] == 1:
        frame = frame[0]
    if frame.ndim == 2:
        frame = frame[np.newaxis]
    return frame


def _run_end(first: int, last: Optional[int], done) -> Optional[int]:
    """Last timepoint of the unbroken run of done timepoints that starts at ``first``."""
    if first not in done:
        return None
    t = first
    while (last is None or t + 1 <= last) and (t + 1) in done:
        t += 1
    return t


class _FrameStack:
    """Lazy ``(T,) + frame_shape`` array of frames for napari; frame ``i`` is ``blocks[i]()[0]``
    (each block function returns a ``(1,) + frame_shape`` numpy array).

    Replaces a dask array for the preview layers (F7): napari slices it with a plain getitem and
    no dask scheduler, task graph or callback runs on the GUI thread. Under a backend that keeps
    Python's GIL busy (APOC), dask's thread-pool hand-offs and per-compute bookkeeping released and
    re-took the GIL hundreds of times per update at ~1 ms each.

    Indexing (numpy semantics): a bare slice on the time axis gives a shorter ``_FrameStack``
    (lazy); any other key gives numpy and computes only the frames it selects. ``chunks`` is one
    frame per chunk (zarr style), so napari's full-volume histogram samples it frame by frame.
    ``np.asarray`` of the whole stack (``__array__``) computes every frame, as ``np.asarray`` of a
    dask array would; napari's preview updates never call it (tested).
    """

    __slots__ = ("_blocks", "shape", "dtype", "ndim", "size", "chunks", "__weakref__")

    def __init__(self, blocks, frame_shape, dtype):
        self._blocks = tuple(blocks)
        frame_shape = tuple(int(s) for s in frame_shape)
        self.dtype = np.dtype(dtype)
        self.shape = (len(self._blocks),) + frame_shape
        self.ndim = len(self.shape)
        self.size = int(np.prod(self.shape, dtype=np.int64))
        self.chunks = (1,) + frame_shape

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"<_FrameStack shape={self.shape} dtype={self.dtype}>"

    def _frame(self, i: int) -> np.ndarray:
        return np.asarray(self._blocks[i]())[0]

    def _frame_index(self, i) -> int:
        n = self.shape[0]
        i = operator.index(i)
        if not -n <= i < n:
            raise IndexError(f"index {i} is out of bounds for axis 0 with size {n}")
        return i + n if i < 0 else i

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _FrameStack(self._blocks[key], self.shape[1:], self.dtype)
        key = key if isinstance(key, tuple) else (key,)
        if any(k is None for k in key):
            raise IndexError("_FrameStack does not support np.newaxis")
        n_ell = sum(1 for k in key if k is Ellipsis)
        if n_ell > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if n_ell:
            i = next(n for n, k in enumerate(key) if k is Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1:]
        if not key:
            key = (slice(None),)
        if len(key) > self.ndim:
            raise IndexError(f"too many indices: array is {self.ndim}-dimensional, but {len(key)} were indexed")
        first, rest = key[0], key[1:]
        if isinstance(first, (int, np.integer)):
            return self._frame(self._frame_index(first))[rest]
        if isinstance(first, slice):
            idx = list(range(self.shape[0])[first])
        else:
            if any(not isinstance(k, (int, np.integer, slice)) for k in rest):
                raise IndexError("_FrameStack: advanced indexing only on the first axis")
            sel = np.asarray(first)
            if sel.dtype == bool:
                if sel.shape != (self.shape[0],):
                    raise IndexError("boolean index does not match the first axis")
                idx = [int(i) for i in np.flatnonzero(sel)]
            elif sel.ndim == 1 and np.issubdtype(sel.dtype, np.integer):
                idx = [self._frame_index(i) for i in sel]
            else:
                raise IndexError(f"_FrameStack: unsupported index {first!r}")
        if not idx:
            empty = np.broadcast_to(np.zeros((), dtype=self.dtype), self.shape[1:])[rest]  # no allocation
            return np.zeros((0,) + empty.shape, dtype=self.dtype)
        return np.stack([self._frame(i)[rest] for i in idx])

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("_FrameStack cannot be converted to an array without copying")
        out = np.empty(self.shape, dtype=self.dtype if dtype is None else dtype)
        for i in range(self.shape[0]):  # one frame at a time: peak = the stack + one frame
            out[i] = self._frame(i)
        return out


def _stack(blocks, frame_shape, dtype) -> _FrameStack:
    """A lazy stack of ``len(blocks)`` frames; frame i is computed by ``blocks[i]()``."""
    return _FrameStack(blocks, frame_shape, dtype)


def _channel_view(block, c: int):
    """Channel ``c`` of a (1, C, Z, Y, X) raw block as (1, Z, Y, X): a view, never a copy."""
    return block[:, c]


def _channel_block(block_fn, c: int):
    return _channel_view(block_fn(), c)


def _channel_stack(stack: _FrameStack, c: int) -> _FrameStack:
    """Lazy (T, Z, Y, X) channel ``c`` of the raw ``stack``: each frame is a view of channel ``c``
    of the stack's (shared) frame block, never a copy of the channel (F1, K-13b)."""
    blocks = [functools.partial(_channel_block, fn, c) for fn in stack._blocks]
    return _FrameStack(blocks, stack.shape[2:], stack.dtype)


def _read_label_block(arr, t: int):
    return _label_frame(arr, t)[np.newaxis]


def label_stack_from_disk(path, t_first: int, t_end: int):
    """Lazy ``(t_end - t_first + 1, Z, Y, X)`` label array read straight from disk.

    New dask keys on every call and no reader cache, so it always shows what is on disk now
    (the final re-read at the end of a run, R-11). Only frames the GUI displays are read. A dask
    array (as before F7), not a :class:`_FrameStack`: the labels become editable after the run.
    """
    import dask.array as da
    from dask.highlevelgraph import HighLevelGraph

    path = Path(path)
    arr = _open_zarr(path)
    frame_shape = _label_frame_shape(arr.shape)
    key = _LABEL_KEY_PREFIX + uuid.uuid4().hex
    zeros = (0,) * len(frame_shape)
    dsk = {(key, i) + zeros: (_read_label_block, arr, t) for i, t in enumerate(range(int(t_first), int(t_end) + 1))}
    chunks = ((1,) * len(dsk),) + tuple((int(s),) for s in frame_shape)
    graph = HighLevelGraph.from_collections(key, dsk, dependencies=())
    return da.Array(graph, key, chunks, dtype=arr.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Internals
# ─────────────────────────────────────────────────────────────────────────────
class _Source:
    """One ``begin(start)``: a sample (or a Cellpose-SAM pass) and its files.

    ``done`` is guarded by the reader's lock. The zarr handles are opened on the reader
    thread (raw at begin, labels at their first read) and outlive ``close()``, so the layers
    left in the viewer after the run can still read older frames lazily.
    """

    def __init__(self, start):
        self.sample = str(start.sample)
        self.cell_type = getattr(start, "cell_type", None)
        self.raw_path = Path(start.raw_path)
        self.axis_order = str(start.axis_order).upper()
        t_range = getattr(start, "t_range", None)
        if t_range is None:
            self.t_first, self.t_last = 0, None
        else:
            self.t_first, self.t_last = int(t_range[0]), int(t_range[1])
        self.label_paths: Dict[str, Path] = {str(k): Path(v) for k, v in dict(start.label_paths).items()}
        self.done = set(int(t) for t in (start.done or ()))
        self.raw_key = (str(self.raw_path), self.axis_order)
        self.failed: Optional[PreviewUnavailable] = None
        self.stack = None  # lazy (T, C, Z, Y, X) raw _FrameStack, one block per timepoint
        self.channels: Tuple[Any, ...] = ()  # per channel: lazy (T, Z, Y, X) view of the stack
        self.n_t = 0
        self.frame_shape: Tuple[int, ...] = ()
        self.dtype = None
        self._raw = None
        self._t_axis = 0
        self._n_missing = 0
        self._perm: Tuple[int, ...] = (0, 1, 2, 3)
        self._labels: Dict[str, Any] = {}
        self._open_lock = threading.Lock()

    # raw ---------------------------------------------------------------------
    def open_raw(self) -> None:
        order = self.axis_order
        arr = _open_zarr(self.raw_path)
        if (len(order) != arr.ndim or len(set(order)) != len(order) or set(order) - set("TCZYX")
                or not {"T", "Y", "X"} <= set(order)):
            raise _AxisOrderError(f"axis order {order} does not fit a {arr.ndim}-D image")
        t_axis = order.index("T")
        rest = order.replace("T", "")
        missing = "".join(a for a in "CZYX" if a not in rest)
        ext = rest + missing
        sizes = dict(zip(rest, (s for i, s in enumerate(arr.shape) if i != t_axis)))
        sizes.update({a: 1 for a in missing})
        self._t_axis = t_axis
        self._n_missing = len(missing)
        self._perm = tuple(ext.index(a) for a in "CZYX")
        self.frame_shape = tuple(int(sizes[a]) for a in "CZYX")
        self.n_t = int(arr.shape[t_axis])
        self.dtype = arr.dtype
        if self.t_last is None:
            self.t_last = self.n_t - 1
        self._raw = arr

    @property
    def is_open(self) -> bool:
        return self._raw is not None

    def read_raw(self, t: int) -> np.ndarray:
        """Frame t as (C, Z, Y, X); one chunk read for chunks (1, C, Z, Y, X)."""
        index = [slice(None)] * self._raw.ndim
        index[self._t_axis] = int(t)
        frame = np.asarray(self._raw[tuple(index)])
        if self._n_missing:
            frame = frame.reshape(frame.shape + (1,) * self._n_missing)
        if self._perm != (0, 1, 2, 3):
            frame = frame.transpose(self._perm)
        return frame

    # labels ------------------------------------------------------------------
    def label_array(self, name: str):
        """The label zarr, or None while it does not exist (that cell type is not written)."""
        arr = self._labels.get(name)
        if arr is not None:
            return arr
        with self._open_lock:
            arr = self._labels.get(name)
            if arr is None:
                path = self.label_paths[name]
                if not path.exists():
                    return None
                arr = _open_zarr(path)
                self._labels[name] = arr
        return arr

    def read_label(self, name: str, t: int) -> np.ndarray:
        return _label_frame(self.label_array(name), t)


class _Frame:
    """A cached frame: the raw frame and label frames (keyed by label path) of one t."""

    __slots__ = ("sample", "raw_key", "t", "raw", "labels", "__weakref__")

    def __init__(self, sample, raw_key, t, raw=None, labels=None):
        self.sample = sample
        self.raw_key = raw_key
        self.t = int(t)
        self.raw = raw
        self.labels: Dict[Path, np.ndarray] = dict(labels or {})

    def same(self, src: _Source, t: int) -> bool:
        return self.t == int(t) and self.sample == src.sample and self.raw_key == src.raw_key

    def merge(self, other: "_Frame") -> None:
        if self.raw is None:
            self.raw = other.raw
        for k, v in other.labels.items():
            self.labels.setdefault(k, v)


# ─────────────────────────────────────────────────────────────────────────────
# The reader
# ─────────────────────────────────────────────────────────────────────────────
class PreviewReader:
    """Reads newly done frames on its own thread and hands them to ``on_frame`` (D17)."""

    def __init__(self, on_frame: Callable[[FrameBundle], None], *,
                 on_error: Optional[Callable[[PreviewUnavailable], None]] = None):
        self._on_frame = on_frame
        self._on_error = on_error
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._sources: Dict[str, _Source] = {}  # sample -> the last source begun for it
        self._to_open: list = []
        self._pending_posts: Dict[_Source, int] = {}  # latest t per source, oldest source first
        self._pending_show: Optional[Tuple[_Source, int]] = None
        self._newest: Optional[_Frame] = None
        self._on_screen: Optional[_Frame] = None
        self._shown: Optional[Tuple[str, int]] = None  # (sample, t) the GUI displayed last
        self._closed = False
        self._ending = False  # final_bundles() was called: no new reads, nothing handed on
        self._thread: Optional[threading.Thread] = None
        # (sample, raw_key, t) -> frame held by a bundle still alive (queued for, or being
        # handled by, the GUI thread); looked up after the two slots, never keeps a frame alive
        self._held: "weakref.WeakValueDictionary[Tuple[str, Any, int], _Frame]" = weakref.WeakValueDictionary()
        # the frame the reader thread is reading now (filled item by item; found by _slot), and
        # every frame item being read by any thread: (sample, raw_key, t, path or None) -> Event
        self._reading: Optional[_Frame] = None
        self._inflight: Dict[Tuple[str, Any, int, Optional[Path]], threading.Event] = {}

    # interface ----------------------------------------------------------------
    def begin(self, start: "SampleStart") -> None:
        """A sample (or a Cellpose-SAM pass) starts. Cheap: the files are opened on the reader
        thread. If timepoints from the first one on are already done (resumed sample), their
        newest frame is handed on without waiting for a ``post``."""
        try:
            src = _Source(start)
        except Exception:  # a malformed start must not reach the backend's hook
            _log.exception("live preview: unusable sample start")
            return
        with self._lock:
            if self._closed or self._ending:
                return
            self._sources[src.sample] = src
            self._to_open.append(src)
            end = _run_end(src.t_first, src.t_last, src.done)
            if end is not None:
                self._pending_posts[src] = end
            self._ensure_thread()
            self._wake.notify()

    def post(self, sample: str, t: int) -> None:
        """Timepoint ``t`` of ``sample`` is done (all cell types + death). Non-blocking and
        latest-only: it records ``t`` and replaces any request not yet served."""
        t = int(t)
        with self._lock:
            src = self._sources.get(str(sample))
            if self._closed or self._ending or src is None:
                return
            src.done.add(t)
            self._pending_posts.pop(src, None)
            self._pending_posts[src] = t
            self._wake.notify()

    def show(self, sample: str, t: int) -> None:
        """The GUI shows frame ``t`` of ``sample``: load it (raw + labels) into the on-screen
        slot and hand on a bundle with ``on_screen=True``. Ignored for a frame not done."""
        with self._lock:
            src = self._sources.get(str(sample))
            if self._closed or self._ending or src is None:
                return
            self._pending_show = (src, int(t))
            self._ensure_thread()
            self._wake.notify()

    def final_bundles(self) -> List[FrameBundle]:
        """The run ended (done, stopped or failed): start no further read and hand nothing more
        to ``on_frame``; return, per sample begun (its last pass), one bundle whose layers cover
        the unbroken run of its done timepoints. Call :meth:`close` afterwards.

        The latest-only hand-off may still hold the last done timepoints when the run returns
        (a request not served yet, a frame being read, or a bundle not yet handled by the GUI),
        so the GUI asks for them here instead of waiting for the thread. Called on the GUI
        thread; never waits for a read and reads no pixel: the arrays are the same lazy arrays
        as in the run (a frame is read when the GUI displays it, from the caches while they last).
        Only for a source the thread had not opened yet is the raw zarr's metadata opened here.
        A read in progress is not interrupted; its frame is cached but not handed on.
        ``raw`` / ``labels`` hold frame ``t_end`` when it is cached, else are None / empty.
        Samples whose first timepoint is not done, or whose data could not be read, are left out.
        """
        with self._lock:
            if self._closed:
                return []
            self._ending = True
            self._pending_posts.clear()
            self._pending_show = None
            self._to_open.clear()
            sources = list(self._sources.values())
        out: List[FrameBundle] = []
        for src in sources:
            try:
                bundle = self._final_bundle(src)
            except Exception:  # a preview problem must not fail the end of the run
                _log.debug("live preview: final bundle of %s not built", src.sample, exc_info=True)
                continue
            if bundle is not None:
                out.append(bundle)
        return out

    def close(self) -> None:
        """Stop the reader: nothing is handed on afterwards; the caches are dropped. Joins the
        thread for at most :data:`JOIN_TIMEOUT_S`. Layers built from earlier bundles keep
        working (they read from disk)."""
        with self._lock:
            self._closed = True
            self._sources.clear()
            self._pending_posts.clear()
            self._pending_show = None
            self._to_open.clear()
            self._newest = None
            self._on_screen = None
            self._reading = None
            self._held.clear()
            self._wake.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=JOIN_TIMEOUT_S)

    @property
    def closed(self) -> bool:
        return self._closed

    # thread -------------------------------------------------------------------
    def _ensure_thread(self) -> None:
        """Start the thread on first use. Called with the lock held."""
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                while not (self._closed or self._to_open or self._pending_posts or self._pending_show):
                    self._wake.wait()
                if self._closed:
                    return
                opens, self._to_open = self._to_open, []
                show, self._pending_show = self._pending_show, None
                posts = list(self._pending_posts.items())
                self._pending_posts.clear()
            for src in opens:
                self._guarded(src, self._open, src)
            if show is not None:
                self._guarded(show[0], self._serve_show, *show)
            for src, t in posts:
                self._guarded(src, self._serve_post, src, t)

    def _guarded(self, src: _Source, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as exc:  # never let a preview problem end the thread
            self._fail(src, exc)

    def _fail(self, src: _Source, exc: BaseException) -> None:
        """Report once per source; the source gets no more bundles. The reason names no
        folder (only the file name goes into the message)."""
        if src.failed is not None:
            return
        cause = exc.cause if isinstance(exc, _ReadError) else exc
        path = exc.path if isinstance(exc, _ReadError) else src.raw_path
        what = "raw image" if path == src.raw_path else "segmentation"
        if isinstance(cause, FileNotFoundError):
            reason = f"{what} not found"
        elif isinstance(cause, _AxisOrderError):
            reason = str(cause)
        else:
            reason = f"{what} could not be read ({type(cause).__name__})"
        err = PreviewUnavailable(src.sample, path, reason)
        err.__cause__ = cause
        src.failed = err
        if self._closed or self._ending:
            return
        if self._on_error is None:
            _log.warning("%s", err)
            return
        try:
            self._on_error(err)
        except Exception:
            _log.exception("live preview: on_error callback failed")

    def _deliver(self, bundle: FrameBundle) -> None:
        if self._closed or self._ending:
            return
        try:
            self._on_frame(bundle)
        except Exception:
            _log.exception("live preview: on_frame callback failed")

    # work on the reader thread -------------------------------------------------
    def _open(self, src: _Source) -> None:
        # under the source's lock: final_bundles() may open a source on the GUI thread
        with src._open_lock:
            if src.stack is not None or src.failed is not None:
                return
            if not src.is_open:
                src.open_raw()
            blocks = [functools.partial(self._raw_block, src, t) for t in range(src.n_t)]
            stack = _stack(blocks, src.frame_shape, src.dtype)
            src.channels = tuple(_channel_stack(stack, c) for c in range(src.frame_shape[0]))
            src.stack = stack

    def _final_bundle(self, src: _Source) -> Optional[FrameBundle]:
        """Lazy bundle of every done timepoint of ``src`` (see :meth:`final_bundles`)."""
        if src.failed is not None:
            return None
        with self._lock:
            if src.t_first not in src.done:
                return None
        self._open(src)
        if src.stack is None:
            return None
        with self._lock:
            end = _run_end(src.t_first, src.t_last, src.done)
            if end is None:
                return None
            end = min(end, src.n_t - 1)
            slot = self._slot(src, end)
            raw = slot.raw if slot is not None else None
            cached = dict(slot.labels) if slot is not None else {}
        frame = _Frame(src.sample, src.raw_key, end, raw, cached)
        names = []
        for name in src.label_paths:
            try:
                if src.label_array(name) is not None:  # metadata only; None while not written
                    names.append(name)
            except Exception:
                _log.debug("live preview: label zarr %s not opened", name, exc_info=True)
        return self._bundle(src, frame, on_screen=False, label_names=names)

    def _serve_post(self, src: _Source, t: int) -> None:
        if src.failed is not None or not src.is_open:
            return
        frame = self._read_frame(src, t)
        if frame is None:
            return
        self._remember_newest(frame)
        # The bundle's end is fixed here, and its frame is in memory before the hand-off: the
        # GUI moves to it (Follow latest). A done event that arrives during these reads must not
        # stretch the bundle to a frame nobody read (that read would then run on the GUI
        # thread); it is a pending post, and the next bundle covers it (F1).
        with self._lock:
            end = _run_end(src.t_first, src.t_last, src.done)
        if end is not None:
            end = min(end, src.n_t - 1)
        end_frame = frame if end == frame.t else None
        if end is not None and end_frame is None:
            cached = self._has_frame(src, end)
            end_frame = self._read_frame(src, end)  # reads only what the caches lack
            if end_frame is not None and not cached:
                self._remember_newest(end_frame, force=True)
        self._deliver(self._bundle(src, frame, on_screen=False, end=end, end_frame=end_frame))

    def _serve_show(self, src: _Source, t: int) -> None:
        if src.failed is not None or not src.is_open:
            return
        frame = self._read_frame(src, t)
        if frame is None:
            return
        with self._lock:
            if self._closed:
                return
            if self._newest is not None and self._newest.same(src, t):
                self._newest.merge(frame)
            elif self._on_screen is not None and self._on_screen.same(src, t):
                self._on_screen.merge(frame)
            else:
                self._on_screen = frame
            self._shown = (src.sample, int(t))
        self._deliver(self._bundle(src, frame, on_screen=True))

    def _read_frame(self, src: _Source, t: int) -> Optional[_Frame]:
        """Frame t (raw + every existing label), from the cache where possible. None if t is
        not done (never read before the done event) or outside the image."""
        t = int(t)
        with self._lock:
            if t not in src.done or not 0 <= t < src.n_t:
                return None
            cached = self._slot(src, t)
            work = _Frame(src.sample, src.raw_key, t, cached.raw if cached is not None else None,
                          dict(cached.labels) if cached is not None else {})
            # visible to the lazy arrays while it is filled: the GUI takes what is read already
            # and waits for an item being read instead of reading it a second time
            self._reading = work
        try:
            if work.raw is None:
                try:
                    self._fetch(src, t, None, functools.partial(src.read_raw, t), work=work)
                except Exception as exc:
                    raise _ReadError(src.raw_path, exc) from exc
            for name, path in src.label_paths.items():
                if path in work.labels:
                    continue
                try:
                    if src.label_array(name) is None:
                        continue
                    self._fetch(src, t, path, functools.partial(src.read_label, name, t), work=work)
                except Exception as exc:
                    raise _ReadError(path, exc) from exc
        finally:
            with self._lock:
                if self._reading is work:
                    self._reading = None
        return work

    def _bundle(self, src: _Source, frame: _Frame, on_screen: bool,
                label_names: Optional[List[str]] = None, end: Any = _FROM_DONE,
                end_frame: Optional[_Frame] = None) -> FrameBundle:
        """``label_names``: the label layers to build (default: the labels read for ``frame``).
        ``end``: the layers' last timepoint as fixed by the caller (default: the end of the
        unbroken done run now); ``end_frame``: that frame, held by the bundle with ``frame``."""
        with self._lock:
            done = frozenset(src.done)
        if end is _FROM_DONE:
            end = _run_end(src.t_first, src.t_last, done)
            if end is not None:
                end = min(end, src.n_t - 1)
        labels = {name: frame.labels[path] for name, path in src.label_paths.items() if path in frame.labels}
        raw_layers: Tuple[Any, ...] = ()
        label_layers: Dict[str, Any] = {}
        if end is not None and end >= src.t_first:
            raw_layers = tuple(ch[src.t_first:end + 1] for ch in src.channels)
            for name in (labels if label_names is None else label_names):
                label_layers[name] = self._label_stack(src, name, src.t_first, end)
        held = (frame,) if end_frame is None or end_frame.t == frame.t else (frame, end_frame)
        with self._lock:
            if not self._closed:
                for f in held:
                    self._held[(f.sample, f.raw_key, f.t)] = f
        return FrameBundle(src.sample, frame.t, frame.raw, labels, done=done, t_first=src.t_first,
                           t_end=end, raw_layers=raw_layers, label_layers=label_layers,
                           on_screen=on_screen, cell_type=src.cell_type, held=held)

    def _label_stack(self, src: _Source, name: str, t_first: int, t_end: int):
        arr = src.label_array(name)
        blocks = [functools.partial(self._label_block, src, name, t) for t in range(t_first, t_end + 1)]
        return _stack(blocks, _label_frame_shape(arr.shape), arr.dtype)

    # cache --------------------------------------------------------------------
    def _slot(self, src: _Source, t: int) -> Optional[_Frame]:
        """The cached frame for (src, t), or None: the newest and on-screen slots, the frame the
        reader thread is reading now, then a frame held by a bundle that is still alive. Called
        with the lock held."""
        for slot in (self._newest, self._on_screen, self._reading):
            if slot is not None and slot.same(src, t):
                return slot
        held = self._held.get((src.sample, src.raw_key, int(t)))
        if held is not None and held.same(src, t):
            return held
        return None

    def _keep_on_screen(self, slot: _Frame) -> None:
        """The GUI displays ``slot`` now: a frame only a bundle held becomes the on-screen frame,
        so the swap that follows the next bundle (it re-slices this frame) reads nothing.
        Called with the lock held."""
        if slot is not self._newest and slot is not self._on_screen:
            self._on_screen = slot

    def _has_frame(self, src: _Source, t: int) -> bool:
        with self._lock:
            slot = self._slot(src, t)
            return slot is not None and slot.raw is not None

    def _remember_newest(self, frame: _Frame, force: bool = False) -> None:
        """Newest slot: the highest done t of the current sample (``force``: this frame).
        The frame it replaces stays cached as the on-screen frame if the GUI shows it."""
        with self._lock:
            if self._closed:
                return
            old = self._newest
            if old is not None and old.sample == frame.sample and old.raw_key == frame.raw_key \
                    and old.t == frame.t:
                old.merge(frame)
                return
            newer = (old is None or force or old.sample != frame.sample or old.raw_key != frame.raw_key
                     or frame.t > old.t)
            if not newer:
                return  # an older frame (out-of-order run): handed on, not cached
            self._newest = frame
            if old is not None and self._shown == (old.sample, old.t):
                self._on_screen = old

    def _fetch(self, src: _Source, t: int, path: Optional[Path], read: Callable[[], np.ndarray],
               work: Optional[_Frame] = None) -> np.ndarray:
        """Raw frame (``path`` None) or label frame ``t``, read from disk at most once.

        From the caches when they hold it. Else, when another thread is reading this item right
        now, wait for that read (at most :data:`INFLIGHT_WAIT_S`) and take its result. Else read it
        with ``read()``. ``work``: the reader thread's frame being filled (the result goes into
        it); None for the lazy arrays (the GUI displays frame ``t``: a hit marks it shown, and a
        frame read here becomes the on-screen frame). After :meth:`close` the lazy arrays read
        from disk without any cache.
        """
        gui = work is None
        key = (src.sample, src.raw_key, int(t), path)
        timed_out = False
        while True:
            with self._lock:
                closed = gui and self._closed
            if closed:  # the reader is gone: plain disk read, no cache
                return read()
            with self._lock:
                slot = self._slot(src, t)
                value = None if slot is None else (slot.raw if path is None else slot.labels.get(path))
                if value is not None:
                    if gui:
                        self._shown = (src.sample, int(t))
                        self._keep_on_screen(slot)
                    else:
                        self._put(work, path, value)
                    return value
                event = self._inflight.get(key)
                if event is None:
                    event = self._inflight[key] = threading.Event()
                    mine = True
                    break
                if timed_out:  # the other read is stuck: read it here, without the marker
                    mine = False
                    break
            if not event.wait(INFLIGHT_WAIT_S):
                timed_out = True
            # else look again: the value is cached now (or that read failed: read it here)
        try:
            value = read()
            with self._lock:
                if work is not None:
                    self._put(work, path, value)
                elif not self._closed:
                    self._store(src, t, path, value)
        finally:
            if mine:
                with self._lock:
                    if self._inflight.get(key) is event:
                        del self._inflight[key]
                event.set()
        return value

    @staticmethod
    def _put(frame: _Frame, path: Optional[Path], value: np.ndarray) -> None:
        if path is None:
            frame.raw = value
        else:
            frame.labels[path] = value

    def _store(self, src: _Source, t: int, path: Optional[Path], value: np.ndarray) -> None:
        """Keep a frame the GUI just read from disk: it is the on-screen frame now. Called with
        the lock held."""
        slot = self._slot(src, t)
        if slot is None:
            slot = _Frame(src.sample, src.raw_key, t)
        self._keep_on_screen(slot)
        if path is None:
            if slot.raw is None:
                slot.raw = value
        else:
            slot.labels.setdefault(path, value)
        self._shown = (src.sample, int(t))

    def _is_done(self, src: _Source, t: int) -> bool:
        with self._lock:
            return int(t) in src.done

    # lazy blocks (called by the _FrameStacks when the GUI displays a frame) ------
    def _raw_block(self, src: _Source, t: int) -> np.ndarray:
        if not self._is_done(src, t):
            return np.broadcast_to(np.zeros((), dtype=src.dtype), (1,) + src.frame_shape)
        frame = self._fetch(src, t, None, functools.partial(src.read_raw, t))
        return frame[np.newaxis]

    def _label_block(self, src: _Source, name: str, t: int) -> np.ndarray:
        arr = src.label_array(name)  # open: a label stack is built only from an open array
        if not self._is_done(src, t):
            return np.broadcast_to(np.zeros((), dtype=arr.dtype), (1,) + _label_frame_shape(arr.shape))
        path = src.label_paths[name]
        frame = self._fetch(src, t, path, functools.partial(src.read_label, name, t))
        return frame[np.newaxis]
