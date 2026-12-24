"""In-memory editing buffer for ``T x Z x Y x X`` tracked-segment volumes.

The buffer wraps a zarr-backed dask array (the on-disk
``*_tracked.zarr``) and:

* Loads frames lazily into a small per-frame numpy cache.
* Stages every primitive's output as a dirty frame in memory.
* On :meth:`save` writes only the dirty frames back to the original
  zarr (via :func:`behav3d.io.formats.zarr.write_zarr_parallel`) and
  regenerates the matching tracks CSV via
  :func:`behav3d.preprocessing.tracking.convert_tracked_image_to_csv`.
* After the frames are on disk, adds the save to the zarr's edit record
  (:func:`behav3d.core.manual_edits.record_save`), so later runs can warn
  before they replace the edits.

.. note::
    Undo/redo has been intentionally removed to minimise RAM usage.
    The :meth:`discard` method reverts **all** unsaved edits back to
    the on-disk state, which is the recommended recovery path.

The on-disk file is touched **only** by :meth:`save`; until then every
edit lives in memory and can be discarded with :meth:`discard`.

Thread safety: the editor builds the lifetime index in a background thread
(:meth:`EditBuffer.build_lifetime_index`) while the user keeps editing on the
GUI thread. One re-entrant lock guards the frame cache, the dirty frames, the
array reference and the lifetime / max-label caches; slow reads and scans run
outside the lock. :meth:`save` and :meth:`discard` bump a generation counter,
so a read or scan that started before them never stores its (stale) result.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import dask.array as da
import numpy as np

from behav3d.core.manual_edits import record_save
from behav3d.io.formats.zarr import load_zarr, write_zarr_parallel
from behav3d.preprocessing.tracking import convert_tracked_image_to_csv
from behav3d.editing.tracked_segments import OpResult


# ---------------------------------------------------------------------------
# EditBuffer
# ---------------------------------------------------------------------------
class EditBuffer:
    """Lazy, committable view of a tracked-segment 4D zarr.

    Parameters
    ----------
    zarr_path:
        Path to the original ``*_tracked.zarr`` (writable).
    csv_path:
        Path to the matching ``*_tracks.csv`` (regenerated on save).
    pixel_size_xy, pixel_size_z:
        Used by :func:`convert_tracked_image_to_csv` when regenerating
        the CSV; usually pulled from the metadata row.
    cache_size:
        Maximum number of un-edited frames kept hot in memory.  Edited
        frames are always kept regardless.
    """

    def __init__(
        self,
        zarr_path: Path,
        csv_path: Optional[Path] = None,
        pixel_size_xy: float = 1.0,
        pixel_size_z: float = 1.0,
        cache_size: int = 4,
        # Kept for backward-compat — ignored (undo/redo removed).
        max_history: int = 30,
        max_undoable_frames: int = 50,
    ) -> None:
        self.zarr_path = Path(zarr_path)
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.pixel_size_xy = float(pixel_size_xy)
        self.pixel_size_z = float(pixel_size_z)
        self.cache_size = int(cache_size)

        self._darr: da.Array = load_zarr(self.zarr_path)
        if self._darr.ndim != 4:
            raise ValueError(
                f"Tracked segments zarr must be 4D (T,Z,Y,X); got shape {self._darr.shape}"
            )
        self.shape: Tuple[int, ...] = tuple(int(x) for x in self._darr.shape)
        self.dtype = np.dtype(self._darr.dtype)

        # Mutated frames (kept in memory until save).
        self._dirty: Dict[int, np.ndarray] = {}
        # Hot cache of frames freshly read from disk.
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        # Listeners that get notified whenever frames are mutated.
        self._listeners: List[Callable[[List[int]], None]] = []

        # --- Performance caches ------------------------------------------
        # Maximum non-zero label ID seen across the whole volume.  None means
        # "not yet computed"; populated lazily by max_label().  Maintained
        # incrementally by commit() so that subsequent splits never rescan the
        # full volume.  Reset to None by save/discard (full reload).
        self._max_label: Optional[int] = None
        # Per-label lifetime cache: label_id → (t_first, t_last).  Populated
        # lazily by get_lifetime() or eagerly by build_lifetime_index();
        # invalidated for affected labels whenever frames change.
        self._lifetime_cache: Dict[int, Tuple[int, int]] = {}

        # Why the edit record of the last save could not be written, or None
        # when it was written (set by save()).
        self.last_record_error: Optional[str] = None

        # --- Thread safety (see module docstring) -------------------------
        # Guards _cache, _dirty, _darr, _lifetime_cache, _max_label, _gen and
        # the scan bookkeeping below. Re-entrant, because commit() and save()
        # may be called while the same thread is inside peek().
        self._lock = threading.RLock()
        # Bumped by save()/discard() in the same locked section that clears
        # the caches and swaps _darr. A read or scan only stores its result
        # if the generation is unchanged.
        self._gen: int = 0
        # Number of cache-filling scans running, and the labels invalidated
        # (by commit()/invalidate_lifetime()) while any of them ran; a scan
        # does not write those labels.
        self._scans_running: int = 0
        self._invalidated_during_scan: set = set()
        # Highest label in any frame committed since the last save/discard.
        # Folded into scan results, so a commit that races a max-label scan
        # can never make max_label() too low.
        self._dirty_max: int = 0

    # ------------------------------------------------------------------
    # Listener / observer API
    # ------------------------------------------------------------------
    def add_frames_changed_listener(self, fn: Callable[[List[int]], None]) -> None:
        self._listeners.append(fn)

    def _emit(self, frames: List[int]) -> None:
        for fn in list(self._listeners):
            try:
                fn(list(frames))
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------
    def peek(self, t: int) -> np.ndarray:
        """Return the current state of frame ``t`` (dirty or on-disk)."""
        t = int(t)
        with self._lock:
            if t in self._dirty:
                return self._dirty[t]
            if t in self._cache:
                self._cache.move_to_end(t)
                return self._cache[t]
            gen, darr = self._gen, self._darr
        # Slow disk read outside the lock.
        frame = np.asarray(darr[t])
        with self._lock:
            if t in self._dirty:
                return self._dirty[t]
            if self._gen != gen:
                # save()/discard() ran during the read: the frame may be
                # stale, so return it without caching.
                return frame
            self._cache[t] = frame
            self._cache.move_to_end(t)
            if len(self._cache) > self.cache_size:
                # Drop oldest unmutated frame.
                self._cache.popitem(last=False)
        return frame

    def _begin_scan(self) -> int:
        """Register a cache-filling scan; return the generation it started in."""
        with self._lock:
            self._scans_running += 1
            return self._gen

    def _end_scan(self) -> None:
        with self._lock:
            self._scans_running -= 1
            if self._scans_running == 0:
                self._invalidated_during_scan.clear()

    def unique_labels(self) -> np.ndarray:
        """Return the set of unique non-zero labels across the whole volume.

        Cached frames + dirty frames are read from memory; all other
        frames stream through dask.
        """
        seen: set = set()
        T = int(self.shape[0])
        for t in range(T):
            frame = self.peek(t)
            ids = np.unique(frame)
            seen.update(int(x) for x in ids if int(x) != 0)
        return np.array(sorted(seen), dtype=self.dtype)

    def max_label(self) -> int:
        """Return the maximum non-zero label ID in the volume.

        The result is cached after the first (full) scan and maintained
        incrementally by :meth:`commit` so that repeated calls — e.g. once
        per split — are O(1) instead of O(T × Z × Y × X).

        The cache is cleared by :meth:`save` / :meth:`discard`.
        """
        with self._lock:
            if self._max_label is not None:
                return self._max_label
        # First call: full scan (outside the lock).
        gen = self._begin_scan()
        try:
            T = int(self.shape[0])
            cur_max = 0
            for t in range(T):
                frame = self.peek(t)
                if frame.size:
                    cur_max = max(cur_max, int(frame.max()))
            with self._lock:
                cur_max = max(cur_max, self._dirty_max)
                if self._max_label is not None:
                    cur_max = max(cur_max, self._max_label)
                if self._gen == gen:
                    self._max_label = cur_max
            return cur_max
        finally:
            self._end_scan()

    # ------------------------------------------------------------------
    # Lifetime cache helpers
    # ------------------------------------------------------------------
    def get_lifetime(self, label_id: int) -> Tuple[Optional[int], Optional[int]]:
        """Return ``(t_first, t_last)`` for ``label_id``, using the cache.

        On a cache miss the full O(T) scan is performed and the result is
        stored.  On subsequent calls (including from different primitives in
        the same editing session) the lookup is O(1).

        Call :meth:`build_lifetime_index` on editor start to pre-populate
        the cache for all labels in a single pass, avoiding O(T) per-label
        scans on first use.
        """
        label_id = int(label_id)
        with self._lock:
            if label_id in self._lifetime_cache:
                return self._lifetime_cache[label_id]
        # Cache miss: full scan (outside the lock).
        gen = self._begin_scan()
        try:
            T = int(self.shape[0])
            first: Optional[int] = None
            last: Optional[int] = None
            for t in range(T):
                frame = self.peek(t)
                if (frame == label_id).any():
                    if first is None:
                        first = t
                    last = t
            with self._lock:
                if (first is not None and self._gen == gen
                        and label_id not in self._invalidated_during_scan):
                    self._lifetime_cache[label_id] = (first, last)  # type: ignore[assignment]
            return first, last
        finally:
            self._end_scan()

    def build_lifetime_index(
        self,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        is_interrupted: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Scan the entire volume once and populate the lifetime cache.

        After this call, :meth:`get_lifetime` is O(1) for every label
        present in the volume.  Also pre-computes :meth:`max_label`.

        This is called in a background thread when the editor opens so
        the user does not block on first label click.

        Edits made while the scan runs are safe: labels touched by
        :meth:`commit` / :meth:`invalidate_lifetime` are not written, and
        nothing is written at all if :meth:`save` or :meth:`discard` ran.

        Parameters
        ----------
        progress_cb:
            Optional ``(current_frame, total_frames)`` callback invoked
            after each timepoint is processed.
        is_interrupted:
            Optional callback returning True if the scan should abort early;
            checked before each timepoint. An interrupted scan writes
            nothing.
        """
        gen = self._begin_scan()
        try:
            T = int(self.shape[0])
            # first_seen[label] → t_first, last_seen[label] → t_last
            first_seen: Dict[int, int] = {}
            last_seen: Dict[int, int] = {}
            cur_max = 0

            for t in range(T):
                if is_interrupted is not None and is_interrupted():
                    return
                frame = self.peek(t)
                if frame.size:
                    cur_max = max(cur_max, int(frame.max()))
                for lbl in np.unique(frame):
                    lbl = int(lbl)
                    if lbl == 0:
                        continue
                    if lbl not in first_seen:
                        first_seen[lbl] = t
                    last_seen[lbl] = t
                if progress_cb is not None:
                    progress_cb(t + 1, T)

            with self._lock:
                if self._gen != gen:
                    # save()/discard() ran during the scan: its results
                    # describe frames that no longer exist.
                    return
                # Bulk-write to cache (don't overwrite entries that were
                # already re-populated, or invalidated by edits that raced
                # with the scan).
                for lbl, t_first in first_seen.items():
                    if (lbl not in self._lifetime_cache
                            and lbl not in self._invalidated_during_scan):
                        self._lifetime_cache[lbl] = (t_first, last_seen[lbl])
                if self._max_label is None:
                    self._max_label = max(cur_max, self._dirty_max)
        finally:
            self._end_scan()

    def invalidate_lifetime(self, label_id: int) -> None:
        """Remove ``label_id`` from the lifetime cache.

        Called by :meth:`commit` for every label touched by an operation
        so that the next :meth:`get_lifetime` call performs a fresh scan.
        A scan running at the same time will not write this label.
        """
        label_id = int(label_id)
        with self._lock:
            self._lifetime_cache.pop(label_id, None)
            if self._scans_running:
                self._invalidated_during_scan.add(label_id)

    # ------------------------------------------------------------------
    # Commit
    # ------------------------------------------------------------------
    def commit(self, op: OpResult) -> None:
        """Apply an :class:`OpResult` from a primitive to the dirty set.

        No undo snapshot is stored, so RAM usage scales with the number of
        dirty frames, not the number of operations. To recover from an
        unwanted edit, use :meth:`discard` to revert all unsaved changes.

        Empty ops (``op.new_frames`` is empty) are ignored.
        """
        if not op.new_frames:
            return

        changed: List[int] = []
        with self._lock:
            for t, post_frame in op.new_frames.items():
                t = int(t)
                self._dirty[t] = np.asarray(post_frame).astype(self.dtype, copy=False)
                self._cache.pop(t, None)
                changed.append(t)

            # --- Update performance caches -------------------------------
            for frame in op.new_frames.values():
                if frame.size:
                    fmax = int(np.asarray(frame).max())
                    self._dirty_max = max(self._dirty_max, fmax)
                    if self._max_label is not None:
                        self._max_label = max(self._max_label, fmax)
            for label_id in op.affected_labels:
                self.invalidate_lifetime(label_id)

        self._emit(changed)

    # backward-compat alias so callers using the old name still work
    def apply(self, op: OpResult) -> None:  # noqa: D401
        """Alias for :meth:`commit` (backward-compatibility)."""
        self.commit(op)

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------
    def is_dirty(self) -> bool:
        return bool(self._dirty)

    def dirty_count(self) -> int:
        return len(self._dirty)

    # ------------------------------------------------------------------
    # Save / discard
    # ------------------------------------------------------------------
    def save(self, regenerate_csv: bool = True) -> Tuple[int, Optional[Path]]:
        """Persist dirty frames to the original zarr and, optionally,
        rewrite the tracks CSV.

        After the frames are on disk the save is added to the zarr's edit
        record (frames edited, cumulative; number of saves; save time). If the
        record cannot be written the frames stay saved and
        :attr:`last_record_error` holds the reason; otherwise it is ``None``.

        Returns a tuple ``(n_frames_written, csv_path_or_None)``.
        """
        with self._lock:
            n, saved_frames = self._write_dirty_locked()
        if n == 0:
            return 0, None

        # The frames are on disk, so the edits exist: record them before the
        # CSV is regenerated (a CSV failure must not leave them unrecorded).
        # A record failure never undoes or hides the saved frames.
        try:
            record_save(self.zarr_path, saved_frames)
        except Exception as exc:  # noqa: BLE001  (RecordNotWritable or anything else)
            self.last_record_error = str(exc) or type(exc).__name__

        out_csv: Optional[Path] = None
        if regenerate_csv and self.csv_path is not None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            convert_tracked_image_to_csv(
                img_path=self.zarr_path,
                outpath=self.csv_path,
                element_size_x=self.pixel_size_xy,
                element_size_y=self.pixel_size_xy,
                element_size_z=self.pixel_size_z,
            )
            out_csv = self.csv_path
        return n, out_csv

    def _write_dirty_locked(self) -> Tuple[int, List[int]]:
        """Write the dirty frames to disk and reset the caches (lock held).

        Returns ``(n_frames_written, saved_frames)``; ``(0, [])`` when nothing
        was dirty.
        """
        if not self._dirty:
            return 0, []
        self.last_record_error = None
        # Captured before the dirty set is cleared: the record lists these.
        saved_frames = sorted(int(t) for t in self._dirty)

        # Open the zarr array ONCE so all per-frame writes share the same
        # store handle.  Closing the store at the end flushes any internal
        # write buffers (important on Windows where per-call open/close can
        # leave chunks unlocked before the OS has flushed them).
        import zarr as _zarr
        try:
            arr = _zarr.open_array(str(self.zarr_path), mode="r+")
        except Exception:
            # Fallback: write frame-by-frame via the helper (pre-existing path).
            for t in sorted(self._dirty):
                write_zarr_parallel(self.zarr_path, index=t, data=self._dirty[t])
            arr = None

        n = 0
        if arr is not None:
            for t in sorted(self._dirty):
                arr[int(t)] = np.asarray(self._dirty[t])
                n += 1
            try:
                arr.store.close()
            except Exception:
                pass
        else:
            n = len(self._dirty)

        # The dirty data is now on disk: clear in-memory mutations and
        # refresh the underlying dask view so subsequent peek()s read
        # the new bytes.
        self._reset_locked()
        return n, saved_frames

    def _reset_locked(self) -> None:
        """Clear all frame caches, swap in a fresh array, bump the generation.

        Caller holds the lock; this is one section, so no reader can see the
        new array with the old generation or vice versa.
        """
        self._dirty.clear()
        self._cache.clear()
        self._max_label = None
        self._dirty_max = 0
        self._lifetime_cache.clear()
        self._darr = load_zarr(self.zarr_path)
        self._gen += 1

    def discard(self) -> None:
        """Drop every staged edit; the next :meth:`peek` re-reads disk."""
        with self._lock:
            self._reset_locked()
        self._emit(list(range(int(self.shape[0]))))
