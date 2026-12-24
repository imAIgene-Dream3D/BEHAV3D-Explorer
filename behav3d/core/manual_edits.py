"""
Manual-edit records and "which edited tracked files would this action touch" (Qt-free).

The Segment editor saves hand edits into a tracked zarr. Each save adds an *edit
record* to that zarr's attributes (:data:`RECORD_KEY`), so later actions can warn
before they replace the edits (tracking, import, "Rebuild merged") or make them
stale (segmentation rewrites the segments they were made from). See spec D20-D23.

Record: a JSON object stored under :data:`RECORD_KEY` with exactly these keys::

    frames                sorted list of every frame index ever saved (cumulative)
    saves                 number of saves
    last_saved            ISO 8601 time of the last save, with UTC offset
    segments_replaced_at  ISO 8601 time a segmentation run rewrote the segments
                          after "Overwrite anyway", or null (a new save clears it)

It holds no user or host name. Only directory ``.zarr`` stores get a record.

Units: the ``units_for_*`` functions list the edited tracked files (as
:class:`EditedUnit`) an action would touch, following the table "What each action
replaces" (spec D21). Whether a segmentation run rewrites segments follows each
backend's own decision; where that decision is a function it is called
(``segment_journal.plan_output``), where it is inline code it is mirrored here
(:func:`sam_unit_rewrites`, :func:`pc_cell_types_rewritten`) so the backends can call
the same function. Filling only missing timepoints (Skip & Resume) never counts.

Imports stay lazy and this module never imports ``behav3d.preprocessing.tracking``
(its ``__init__`` imports napari): it must import without Qt or napari.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from behav3d.core.run_plan import (
    ALL_CELL_TYPES,
    ALL_ORGANOIDS,
    Action,
    RunPlan,
    segmentation_output_path,
    tracking_paths,
)

#: Attribute key of the edit record in a tracked zarr.
RECORD_KEY = "behav3d_manual_edits"

# Every read-modify-write of a record (save, mark, strip) holds this lock, so a
# save in the editor and a mark from a run can never lose each other's update.
_RECORD_LOCK = threading.RLock()

_RECORD_FIELDS = ("frames", "saves", "last_saved", "segments_replaced_at")


class RecordNotWritable(OSError):
    """The edit record could not be written (not a directory ``.zarr`` store, or a write error)."""


class _Unreadable:
    """Sentinel type for a record that exists but cannot be parsed."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNREADABLE"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


#: Returned by :func:`read_record` for a record that is present but unreadable.
#: It counts as "edited, details unknown", never as "not edited".
UNREADABLE = _Unreadable()


@dataclass(frozen=True)
class EditRecord:
    """The edit record of one tracked zarr (fields as stored, see module docstring)."""

    frames: List[int]
    saves: int
    last_saved: str
    segments_replaced_at: Optional[str] = None

    def to_json(self) -> dict:
        return {
            "frames": [int(f) for f in self.frames],
            "saves": int(self.saves),
            "last_saved": self.last_saved,
            "segments_replaced_at": self.segments_replaced_at,
        }

    @property
    def last_saved_time(self) -> Optional[datetime]:
        return _parse_time(self.last_saved)


# ─────────────────────────────────────────────────────────────────────────────
# Record read / write
# ─────────────────────────────────────────────────────────────────────────────
def _iso_now(now: Optional[datetime]) -> str:
    """ISO 8601 in UTC with offset (ms precision); a naive ``now`` is local time."""
    when = datetime.now(timezone.utc) if now is None else now
    if when.tzinfo is None:
        when = when.astimezone()
    return when.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _parse_time(text) -> Optional[datetime]:
    if not isinstance(text, str) or not text:
        return None
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_record(raw):
    """``EditRecord``, :data:`UNREADABLE` or ``None`` for an attribute value."""
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return UNREADABLE
    if not isinstance(raw, dict):
        return UNREADABLE
    frames, saves = raw.get("frames"), raw.get("saves")
    last, replaced = raw.get("last_saved"), raw.get("segments_replaced_at")
    if not isinstance(frames, list) or not all(_is_int(f) and f >= 0 for f in frames):
        return UNREADABLE
    if not _is_int(saves) or saves < 0:
        return UNREADABLE
    if _parse_time(last) is None:
        return UNREADABLE
    if replaced is not None and _parse_time(replaced) is None:
        return UNREADABLE
    return EditRecord(sorted(set(frames)), saves, last, replaced)


def _is_dir_zarr(path: Path) -> bool:
    return path.suffix == ".zarr" and path.is_dir()


def _raw_mentions_record(path: Path) -> bool:
    """For a store zarr cannot open: does its attribute file name the record?"""
    for name in ("zarr.json", ".zattrs"):
        f = path / name
        try:
            if f.is_file() and RECORD_KEY in f.read_text(encoding="utf-8", errors="replace"):
                return True
        except OSError:
            return True  # cannot even look: count it as edited, never as "not edited"
    return False


def read_record(tracked_path):
    """The edit record of ``tracked_path``.

    Returns an :class:`EditRecord`, :data:`UNREADABLE` (present but invalid), or
    ``None`` (no record, missing file, or not a directory ``.zarr`` store).
    Reads zarr metadata only.
    """
    path = Path(tracked_path)
    if not _is_dir_zarr(path):
        return None
    import zarr

    with _RECORD_LOCK:
        try:
            attrs = dict(zarr.open(str(path), mode="r").attrs)
        except Exception:
            return UNREADABLE if _raw_mentions_record(path) else None
    return _parse_record(attrs.get(RECORD_KEY))


def _open_for_write(path: Path):
    import zarr

    return zarr.open(str(path), mode="r+")


def record_save(tracked_path, frames, now: Optional[datetime] = None) -> EditRecord:
    """Add one save to the record of ``tracked_path`` and return the new record.

    ``frames`` (the frames written by this save) are added to the cumulative list,
    ``saves`` goes up by one, ``last_saved`` becomes ``now`` and the
    ``segments_replaced_at`` mark is cleared. An unreadable record is replaced by a
    fresh one. Raises :class:`RecordNotWritable` for anything but a directory
    ``.zarr`` store, or when the attribute cannot be written.
    """
    path = Path(tracked_path)
    if not _is_dir_zarr(path):
        raise RecordNotWritable(f"only directory .zarr stores get an edit record ({path.name})")
    try:
        new_frames = {int(f) for f in frames}
    except (TypeError, ValueError) as exc:
        raise RecordNotWritable(f"invalid frame numbers ({exc})") from exc
    if any(f < 0 for f in new_frames):
        raise RecordNotWritable("invalid frame numbers (negative)")
    stamp = _iso_now(now)
    with _RECORD_LOCK:
        try:
            arr = _open_for_write(path)
            old = _parse_record(arr.attrs.get(RECORD_KEY))
            if isinstance(old, EditRecord):
                record = EditRecord(sorted(set(old.frames) | new_frames), old.saves + 1, stamp, None)
            else:
                record = EditRecord(sorted(new_frames), 1, stamp, None)
            arr.attrs[RECORD_KEY] = record.to_json()
        except Exception as exc:
            raise RecordNotWritable(f"{type(exc).__name__}: {exc}") from exc
    return record


def mark_segments_replaced(tracked_path, now: Optional[datetime] = None):
    """Set ``segments_replaced_at`` on an existing record (the segments were rewritten).

    Returns the updated :class:`EditRecord`; ``None`` when there is no record (nothing
    to mark); :data:`UNREADABLE` unchanged for an unreadable record (it keeps warning).
    Raises :class:`RecordNotWritable` when the attribute cannot be written.
    """
    path = Path(tracked_path)
    if not _is_dir_zarr(path):
        return None
    stamp = _iso_now(now)
    with _RECORD_LOCK:
        try:
            arr = _open_for_write(path)
            old = _parse_record(arr.attrs.get(RECORD_KEY))
            if not isinstance(old, EditRecord):
                return old
            record = EditRecord(list(old.frames), old.saves, old.last_saved, stamp)
            arr.attrs[RECORD_KEY] = record.to_json()
        except Exception as exc:
            raise RecordNotWritable(f"{type(exc).__name__}: {exc}") from exc
    return record


def strip_record(tracked_path) -> bool:
    """Remove the record from ``tracked_path``. True when one was removed.

    Raises :class:`RecordNotWritable` when the attributes cannot be written.
    """
    path = Path(tracked_path)
    if not _is_dir_zarr(path):
        return False
    with _RECORD_LOCK:
        try:
            arr = _open_for_write(path)
            if RECORD_KEY not in arr.attrs:
                return False
            del arr.attrs[RECORD_KEY]
        except Exception as exc:
            raise RecordNotWritable(f"{type(exc).__name__}: {exc}") from exc
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Units and rows
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class EditedUnit:
    """One edited tracked file an action would replace or make stale.

    ``record`` is an :class:`EditRecord`, :data:`UNREADABLE`, or ``None`` (an open
    editor's unsaved edits on a file without a record). ``steps`` names the queue
    steps that touch it (empty outside the queue). ``unsaved`` marks the open Segment
    editor's unit. ``items`` are the plan keys "Skip edited samples" excludes for it
    (:func:`apply_skip`); empty means "derive them from the method".
    """

    sample: str
    cell_type: str
    tracked_path: Path
    record: object = field(hash=False)
    steps: Tuple[str, ...] = ()
    unsaved: bool = False
    items: Tuple[Tuple[str, str], ...] = ()

    @property
    def key(self) -> Tuple[str, str]:
        return (self.sample, self.cell_type)

    @property
    def name(self) -> str:
        """``"<sample> · <cell type>"`` as used in log lines."""
        return f"{self.sample} · {self.cell_type}"


def format_row(unit: EditedUnit, tz=None) -> str:
    """Dialog row: ``"<s> · <ct> tracked segments · <n> frames edited · saved <local time>"``.

    Unsaved editor edits end in ``" · unsaved edits"``, an unreadable record in
    ``" · edit record unreadable"``; queue units add ``" · <step>, <step>"``. The time is
    shown in ``tz`` (default: the local zone) as ``YYYY-MM-DD HH:MM``. Plain spaces:
    the dialog makes them non-breaking.
    """
    parts = [str(unit.sample), f"{unit.cell_type} tracked segments"]
    rec = unit.record
    if unit.unsaved:
        parts.append("unsaved edits")
    elif rec is UNREADABLE:
        parts.append("edit record unreadable")
    elif isinstance(rec, EditRecord):
        n = len(rec.frames)
        parts.append(f"{n} frame{'' if n == 1 else 's'} edited")
        when = rec.last_saved_time
        if when is not None:
            parts.append(f"saved {when.astimezone(tz).strftime('%Y-%m-%d %H:%M')}")
    if unit.steps:
        parts.append(", ".join(unit.steps))
    return " · ".join(parts)


def describe_units(units: Iterable[EditedUnit]) -> str:
    """``"s2 · tcell, s3 · tumor"`` for log lines such as "Overwriting manual edits: …"."""
    return ", ".join(u.name for u in units)


def tracked_path_for(row, cell_type: str, out_dir) -> Path:
    """Tracked zarr of ``cell_type`` for one metadata row (D20).

    The path in the metadata (``{or|im|ot}_<ct>_tracks_image_path``, then
    ``<ct>_tracks_image_path``), else the conventional ``images/<s>/<s>_<ct>_tracked.zarr``.
    """
    import pandas as pd

    for col in (f"or_{cell_type}_tracks_image_path", f"im_{cell_type}_tracks_image_path",
                f"ot_{cell_type}_tracks_image_path", f"{cell_type}_tracks_image_path"):
        if col in row.index:
            value = row[col]
            if pd.notna(value) and str(value).strip():
                return Path(str(value).strip()).expanduser()
    return tracking_paths(out_dir, _sample_name(row), cell_type)[0]


def _sample_name(row) -> str:
    return str(row.get("sample_name", "unknown")).strip()


def _sample_rows(metadata):
    """``[(sample_name, row)]``, first row per sample, in metadata order."""
    import pandas as pd

    out, seen = [], set()
    if metadata is None or "sample_name" not in metadata.columns:
        return out
    for _, row in metadata.iterrows():
        value = row.get("sample_name")
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            continue
        name = str(value).strip()
        if name and name not in seen:
            seen.add(name)
            out.append((name, row))
    return out


def _same_path(a, b) -> bool:
    if a is None or b is None:
        return False
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except OSError:
        return str(a) == str(b)


class _Touched:
    """Ordered ``(sample, cell type) -> (tracked path, plan keys)`` the action touches."""

    def __init__(self):
        self._data: Dict[Tuple[str, str], Tuple[Path, List[Tuple[str, str]]]] = {}

    def add(self, sample, cell_type, path, keys):
        key = (str(sample), str(cell_type))
        if key not in self._data:
            self._data[key] = (Path(path), [])
        known = self._data[key][1]
        for k in keys:
            k = (str(k[0]), str(k[1]))
            if k not in known:
                known.append(k)

    def units(self, unsaved=None, honour_mark=False) -> List[EditedUnit]:
        """Edited units among the touched files (records read here).

        ``honour_mark``: a record with ``segments_replaced_at`` is already stale, so a
        segmentation run does not list it again (D20); unsaved edits are always listed.
        """
        out = []
        for (s, ct), (path, keys) in self._data.items():
            is_unsaved = _matches_unsaved(unsaved, s, ct, path)
            u_path = _unsaved_parts(unsaved)[2] if is_unsaved else None
            if u_path is not None:
                path = Path(u_path)
            rec = read_record(path)
            if not is_unsaved:
                if rec is None:
                    continue
                if honour_mark and isinstance(rec, EditRecord) and rec.segments_replaced_at:
                    continue
            out.append(EditedUnit(s, ct, path, rec, (), is_unsaved, tuple(keys)))
        return out


def _unsaved_parts(unsaved):
    """``(sample, cell_type, tracked_path)`` of the open editor's unit, padded with None."""
    return (tuple(unsaved or ()) + (None, None, None))[:3]


def _matches_unsaved(unsaved, sample, cell_type, path) -> bool:
    if not unsaved:
        return False
    u_sample, u_ct, u_path = _unsaved_parts(unsaved)
    if (str(u_sample), str(u_ct)) == (str(sample), str(cell_type)):
        return True
    return _same_path(u_path, path)


# ─────────────────────────────────────────────────────────────────────────────
# Mirrors of backend decisions that are inline code (B8)
# ─────────────────────────────────────────────────────────────────────────────
def _zarr_shape(path) -> Optional[Tuple[int, ...]]:
    """Shape of a zarr array from its metadata only; ``None`` if not a readable zarr."""
    if path is None:
        return None
    path = Path(str(path)).expanduser()
    if not path.exists():
        return None
    try:
        import zarr

        if str(path).endswith(".zarr.zip"):
            store = zarr.storage.ZipStore(str(path), mode="r")
            try:
                return tuple(int(s) for s in zarr.open(store, mode="r").shape)
            finally:
                store.close()
        if path.suffix != ".zarr":
            return None
        return tuple(int(s) for s in zarr.open(str(path), mode="r").shape)
    except Exception:
        return None


def sam_unit_rewrites(out_zarr, shape, overwrite, timepoint_range, resume, fingerprint) -> bool:
    """Would a Cellpose-SAM unit rewrite existing segments? Mirror of
    ``cellpose_sam_prediction.py:541-575`` (call it there, B8).

    For a unit the run does not skip: ``shape`` is ``(T, Z, Y, X)`` of the output (from
    the raw zarr; ``None`` = unknown, no shape check), ``overwrite``/``resume`` are the
    unit's flags (plan OVERWRITE → ``True``/``False``, RUN → ``False``/``True``),
    ``fingerprint`` the run's settings fingerprint (``None`` = assume it matches).

    True when the array is created or recreated (absent, mis-shaped, unreadable, or a
    full-range overwrite) and when existing frames are written again: no resume, or a
    resume without a journal (the journal-less RUN rewrites every requested frame).
    False for a resume from a journal (only frames not done are written) and when the
    backend refuses to resume (journal fingerprint differs).
    """
    import numpy as np

    out = Path(out_zarr)
    recreate = bool(overwrite) and timepoint_range is None and not resume
    if not out.exists():
        return True
    try:
        import zarr

        existing = zarr.open(str(out), mode="r")
        if shape is not None and tuple(existing.shape) != tuple(shape):
            return True
        if np.dtype(existing.dtype) != np.uint16:
            return True
    except Exception:
        return True
    if recreate:
        return True

    from behav3d.preprocessing.segmentation.segment_journal import journal_path, read_journal

    journal = read_journal(journal_path(out))
    if journal is not None and fingerprint is not None and journal.get("fingerprint") != fingerprint:
        if resume:
            return False  # the backend raises "Cannot resume" before writing
        journal = None
    if resume and journal is not None:
        return False  # resume: frames the journal vouches for are kept
    return True


def pc_cell_types_rewritten(
    sample_paths: Mapping[str, object],
    shape,
    overwrite: bool,
    resuming: bool,
    markers: bool,
    *,
    timepoint_range=None,
    metadata_paths: Optional[Mapping[str, object]] = None,
    only_segment: bool = False,
) -> Set[str]:
    """Cell types whose segments a Pixel Classifier run rewrites in one sample. Mirror of
    ``napari_pixelclassifier.py:1776-1813`` and ``:2040-2105`` (call it there, B8).

    For a sample the plan does not skip: ``sample_paths`` maps each cell type the run
    segments to its ``*_segments.zarr``; ``shape`` is the full output shape
    ``(T_total, Z, Y, X)`` (``None`` = unknown, no shape check); ``overwrite`` = sample
    action OVERWRITE; ``resuming`` = ``.seg_processing`` exists; ``markers`` = stale
    ``.seg_done_*`` markers exist. ``metadata_paths`` are the segment paths in the
    metadata row (the full-range skip accepts either), ``timepoint_range`` the run's
    range (``None`` = all), ``only_segment`` the "Only Segment" mode.

    Includes cell types whose segments do not exist yet (they are created).
    """
    cts = list(sample_paths)
    paths = {ct: Path(str(p)) for ct, p in sample_paths.items()}
    if overwrite:
        return set(cts)  # every output is deleted and recomputed
    if only_segment:
        if resuming or markers:
            return set()  # the backend raises before touching anything
        return set(cts)  # segments are recreated from the masks
    if resuming:
        # Interrupted run: existing arrays are reused and only frames without a
        # done marker are written; a missing array is created.
        return {ct for ct in cts if not paths[ct].exists()}
    if timepoint_range is None and not markers:
        meta = metadata_paths or {}

        def _present(ct):
            m = meta.get(ct)
            if m is not None and str(m).strip() and str(m).lower() != "nan" and Path(str(m)).exists():
                return True
            return paths[ct].exists()

        if all(_present(ct) for ct in cts):
            return set()  # sample already segmented: skipped
    out = set()
    for ct in cts:
        p = paths[ct]
        if not p.exists() or markers:
            out.add(ct)
            continue
        if shape is not None:
            got = _zarr_shape(p)
            if got is None or tuple(got) != tuple(shape):
                out.add(ct)  # wrong shape: deleted and recomputed
    return out


# ─────────────────────────────────────────────────────────────────────────────
# What each action touches (D21)
# ─────────────────────────────────────────────────────────────────────────────
_METHOD_ALIASES = {
    "apoc": "apoc",
    "convpaint": "convpaint",
    "pixel_classifier": "pixel_classifier",
    "pixelclassifier": "pixel_classifier",
    "cellpose_sam": "cellpose_sam",
    "cpsam": "cellpose_sam",
    "cellpose": "cellpose",
    "cellpose_v3": "cellpose",
}

#: Methods whose page runs multicolor cleanup after segmentation. ConvPaint passes
#: ``skip_unified=True`` (``_segmentation.py:9202``), so its cleanup is a no-op;
#: Cellpose v3 and Cellpose-SAM never call it.
CLEANUP_METHODS = frozenset({"apoc", "pixel_classifier"})


def _method(method: str) -> str:
    key = str(method).strip().lower().replace("-", "_").replace(" ", "_")
    if key in _METHOD_ALIASES:
        return _METHOD_ALIASES[key]
    raise ValueError(f"unknown segmentation method: {method!r}")


def _all_cell_types(metadata) -> List[str]:
    from behav3d.core.metadata import (
        detect_immune_cell_types_from_metadata,
        detect_organoid_types_from_metadata,
        detect_other_cell_types_from_metadata,
    )

    return (detect_organoid_types_from_metadata(metadata)
            + detect_immune_cell_types_from_metadata(metadata)
            + detect_other_cell_types_from_metadata(metadata))


def _merged_name(cell_type: str) -> Optional[str]:
    from behav3d.core.metadata import is_multicolor_celltype, multicolor_base_name

    if is_multicolor_celltype(cell_type):
        return f"{multicolor_base_name(cell_type)}_merged"
    return None


def _families(metadata, cell_types, families) -> Dict[str, List[str]]:
    """Multicolor families ``{base: [channel, …]}`` (as ``run_multicolor_cleanup`` builds them)."""
    if families is not None:
        return {str(b): [str(c) for c in m] for b, m in families.items()}
    from behav3d.core.metadata import is_multicolor_celltype, multicolor_base_name

    out: Dict[str, List[str]] = {}
    for ct in list(_all_cell_types(metadata)) + list(cell_types):
        if is_multicolor_celltype(ct):
            members = out.setdefault(multicolor_base_name(ct), [])
            if ct not in members:
                members.append(ct)
    return out


def _requested_timepoints(n_timepoints: int, timepoint_range) -> List[int]:
    """As ``apoc_segment._requested_timepoints``: ``(start, end)`` is inclusive."""
    if timepoint_range is None:
        return list(range(n_timepoints))
    if isinstance(timepoint_range, (range, list)):
        return list(timepoint_range)
    start, end = timepoint_range
    return list(range(int(start), int(end) + 1))


def _journal_output_plan(path, shape, overwrite, timepoint_range, requested):
    """``segment_journal.plan_output`` for one array, or ``None`` if it would refuse.

    The run's fingerprint needs the classifier, so the journal's own fingerprint is
    passed: a mismatch only matters for a partial array the run resumes into, and the
    backend then refuses to run, which writes nothing either way.
    """
    from behav3d.preprocessing.segmentation.segment_journal import (
        journal_path, plan_output, read_journal,
    )

    journal = read_journal(journal_path(path))
    fingerprint = journal.get("fingerprint", "") if journal else ""
    try:
        return plan_output(path, shape, "uint16", fingerprint, str(path),
                           overwrite_existing=overwrite, timepoint_range=timepoint_range,
                           requested_timepoints=requested)
    except RuntimeError:
        return None


def _journal_unit(action, seg_path, mask_path, out_shape, timepoint_range, only_segment):
    """``(has_work, rewrites)`` for one APOC/ConvPaint (sample, cell type).

    Mirrors ``apoc_segment.py:741-776`` / ``convpaint_segment.py:617-647`` and the
    frame loop (``need_seg = t not in done``): the cell type is skipped when its
    segments and mask are complete; otherwise every requested frame not vouched for
    by the segments journal is written. Rewriting counts when the array is
    (re)created, or when the written frames hold earlier output (no journal, or
    overwrite); resuming a partial journal only fills missing frames.
    """
    if action is Action.SKIP:
        return False, False
    overwrite = action is Action.OVERWRITE
    shape = out_shape
    if shape is None:
        shape = _zarr_shape(seg_path) or ()
    n_t = int(shape[0]) if shape else 0
    requested = _requested_timepoints(n_t, timepoint_range)
    seg = _journal_output_plan(seg_path, shape, overwrite, timepoint_range, requested)
    if seg is None:
        return False, False
    if only_segment:
        mask_complete = True
    else:
        mask = _journal_output_plan(mask_path, shape, overwrite, timepoint_range, requested)
        if mask is None:
            return False, False
        mask_complete = mask.complete
    if seg.complete and mask_complete:
        return False, False
    if seg.recreate:
        return True, True
    to_write = set(requested) - set(seg.done)
    if not to_write:
        return True, False
    return True, bool(seg.legacy or overwrite)


def _segment_action(plan, overwrite, sample, cell_type) -> Action:
    if plan is not None:
        return plan.action(sample, cell_type)
    return Action.OVERWRITE if overwrite else Action.RUN


def units_for_segmentation(
    method: str,
    plan: Optional[RunPlan],
    metadata,
    out_dir,
    cell_types: Optional[Sequence[str]],
    families: Optional[Mapping[str, Sequence[str]]] = None,
    only_cell_types: Optional[Sequence[str]] = None,
    run_params: Optional[Mapping[str, object]] = None,
    unsaved=None,
) -> List[EditedUnit]:
    """Edited tracked files a segmentation run would make stale (D21, first row).

    ``method``: ``apoc``, ``convpaint``, ``pixel_classifier``, ``cellpose_sam`` or
    ``cellpose`` (v3); display names such as "Pixel Classifier" work too.
    ``cell_types``: the cell types of the run (``None`` = all in the metadata), narrowed
    by ``only_cell_types`` (cell-type-only runs). ``families``: multicolor families
    ``{base: [channels]}`` (``None`` = from the metadata). ``run_params`` (all optional):
    ``timepoint_range`` (``(start, end)`` inclusive), ``overwrite`` (used without a
    plan), ``only_segment``; Cellpose-SAM without a plan: ``skip_existing``,
    ``resume``; Cellpose-SAM ``fingerprint``. ``unsaved``: the open editor's
    ``(sample, cell_type, tracked_path)``.

    For each sample: the tracked file of every cell type whose segments are rewritten
    (incl. segments that don't exist yet), ``<s>_<base>_merged`` when it is a multicolor
    channel, and with multicolor cleanup (:data:`CLEANUP_METHODS`) the tracked and merged
    files of every member of each family the cleanup reaches in that sample. A record
    already marked ``segments_replaced_at`` is not listed again.
    """
    m = _method(method)
    params = dict(run_params or {})
    out_dir = Path(out_dir)
    timepoint_range = params.get("timepoint_range")
    overwrite_flag = bool(params.get("overwrite", False))
    only_segment = bool(params.get("only_segment", False))

    cts = [str(c) for c in (cell_types if cell_types is not None else _all_cell_types(metadata))]
    if only_cell_types is not None:
        wanted = {str(c) for c in only_cell_types}
        cts = [c for c in cts if c in wanted]
    from behav3d.core.metadata import is_combined_multicolor_celltype

    # The dead mask has no tracked file; merged/grouped outputs are never segmented.
    cts = [c for c in cts if c not in ("dead", "death") and not is_combined_multicolor_celltype(c)]
    fams = _families(metadata, cts, families)
    cleanup_touched = None
    if m == "apoc" and only_cell_types is not None:
        cleanup_touched = {str(c) for c in only_cell_types}

    touched = _Touched()
    for sample, row in _sample_rows(metadata):
        work_keys: List[Tuple[str, str]] = []
        rewritten: Dict[str, Tuple[str, str]] = {}  # cell type -> plan key that rewrites it

        if m in ("apoc", "convpaint"):
            raw = row.get("raw_image_path")
            raw_ok = isinstance(raw, (str, Path)) and str(raw).strip() and Path(str(raw)).exists()
            raw_shape = _zarr_shape(raw) if raw_ok else None
            out_shape = (raw_shape[0],) + tuple(raw_shape[2:]) if raw_shape and len(raw_shape) >= 3 else None
            for ct in cts:
                if not raw_ok:
                    break
                act = _segment_action(plan, overwrite_flag, sample, ct)
                work, rewrites = _journal_unit(
                    act, segmentation_output_path(out_dir, sample, ct),
                    segmentation_output_path(out_dir, sample, ct, "mask"),
                    out_shape, timepoint_range, only_segment,
                )
                if work:
                    work_keys.append((sample, ct))
                if rewrites:
                    rewritten[ct] = (sample, ct)

        elif m == "pixel_classifier":
            key = (sample, ALL_CELL_TYPES)
            act = _segment_action(plan, overwrite_flag, sample, ALL_CELL_TYPES)
            if act is not Action.SKIP and cts:
                from behav3d.core.run_plan import segments_path_for

                img_dir = out_dir / "images" / sample
                raw = img_dir / f"{sample}.zarr"
                raw_shape = _zarr_shape(raw if raw.exists() else row.get("raw_image_path"))
                shape = (raw_shape[0],) + tuple(raw_shape[2:]) if raw_shape and len(raw_shape) >= 3 else None
                overwrite = act is Action.OVERWRITE
                done_markers = any(img_dir.glob(".seg_done_*")) if img_dir.is_dir() else False
                result = pc_cell_types_rewritten(
                    {ct: segmentation_output_path(out_dir, sample, ct) for ct in cts},
                    shape, overwrite,
                    resuming=(not overwrite) and (img_dir / ".seg_processing").exists(),
                    markers=done_markers,
                    timepoint_range=timepoint_range,
                    metadata_paths={ct: segments_path_for(row, ct) for ct in cts},
                    only_segment=only_segment,
                )
                work_keys.append(key)
                for ct in result:
                    rewritten[ct] = key

        elif m == "cellpose_sam":
            raw = out_dir / "images" / sample / f"{sample}.zarr"
            raw_shape = _zarr_shape(raw)
            shape = None
            if raw_shape and len(raw_shape) == 5:
                shape = (raw_shape[0],) + tuple(raw_shape[2:])
            for ct in cts:
                out = segmentation_output_path(out_dir, sample, ct)
                if plan is None:
                    u_skip = bool(params.get("skip_existing", False))
                    u_over = bool(params.get("overwrite", True))
                    u_resume = bool(params.get("resume", True))
                else:
                    act = plan.action(sample, ct)
                    u_skip = act is Action.SKIP
                    u_over = act is Action.OVERWRITE
                    u_resume = act is Action.RUN
                if u_skip and (out.exists() or (plan is not None and plan.is_excluded((sample, ct)))):
                    continue
                if not raw.exists():
                    continue  # skipped: no zarr
                if sam_unit_rewrites(out, shape, u_over, timepoint_range, u_resume,
                                     params.get("fingerprint")):
                    rewritten[ct] = (sample, ct)

        elif m == "cellpose":
            raw = out_dir / "images" / sample / f"{sample}.zarr"
            if raw.exists():
                for ct in cts:
                    out = segmentation_output_path(out_dir, sample, ct)
                    if plan is not None:
                        act = plan.action(sample, ct)
                        if act is Action.SKIP and (out.exists() or plan.is_excluded((sample, ct))):
                            continue
                    rewritten[ct] = (sample, ct)  # any other action deletes and recreates

        for ct, key in rewritten.items():
            touched.add(sample, ct, tracked_path_for(row, ct, out_dir), [key])
            merged = _merged_name(ct)
            if merged:
                touched.add(sample, merged, tracked_path_for(row, merged, out_dir), [key])

        if m in CLEANUP_METHODS and rewritten:
            # Cleanup reaches every family the run touches (APOC: only_cell_types;
            # Pixel Classifier: all) in each sample segmented in this run, and
            # rewrites the members in place. Skipping it needs all of the sample's work.
            for base, members in fams.items():
                if len(members) < 2:
                    continue
                if cleanup_touched is not None and not cleanup_touched.intersection(members):
                    continue
                for member in members:
                    touched.add(sample, member, tracked_path_for(row, member, out_dir), work_keys)
                merged = f"{base}_merged"
                touched.add(sample, merged, tracked_path_for(row, merged, out_dir), work_keys)

    return touched.units(unsaved=unsaved, honour_mark=True)


def _tracking_replaces(action: Action, zarr_path, csv_path, segments_path) -> bool:
    """Single cell type tracking (``tracking/__init__.py::prepare_tracking_sample``)."""
    if action is Action.OVERWRITE:
        return True
    if action is Action.SKIP:
        return False
    from behav3d.core.run_plan import Status, tracking_status_for_paths

    probe = tracking_status_for_paths(zarr_path, csv_path, segments_path)
    return not (probe.status is Status.COMPLETE or probe.csv_only)


def _organoid_segments(row, organoid_types) -> Dict[str, Path]:
    """As ``propagation_tracking_all_organoids._resolve_organoid_segments``."""
    import pandas as pd

    out = {}
    for ct in organoid_types:
        value = row.get(f"or_{ct}_segments_image_path")
        if value is None or (not isinstance(value, (str, Path)) and pd.isna(value)):
            continue
        p = Path(str(value))
        if p.exists():
            out[ct] = p
    return out


def units_for_tracking(
    kind: str,
    plan: Optional[RunPlan],
    metadata,
    out_dir,
    cell_types: Sequence[str] = (),
    *,
    overwrite: bool = False,
    merged_name: Optional[str] = None,
    unsaved=None,
) -> List[EditedUnit]:
    """Edited tracked files a tracking run would replace (D21).

    ``kind``:

    * ``"cell_type"``: tracking of each of ``cell_types``; the tracked file of (s, ct) is
      replaced on Overwrite, or on Run of an item whose tracked zarr is missing, short
      or unreadable (not on a complete item or one missing only its CSV). Skip key (s, ct).
    * ``"all_organoids"``: ``cell_types`` are the organoid types; on the same rule (from
      the joint group's status) the split file of every type that has segments is
      replaced. Skip key (s, ``ALL_ORGANOIDS``).
    * ``"multicolor"``: ``cell_types`` are the channels; each channel as ``"cell_type"``,
      and ``merged_name`` (default ``<base>_merged``) on any non-Skip action after
      :func:`merge_plan_for_multicolor`. Skip keys (s, channel) and (s, merged).

    ``overwrite`` stands in for the action when ``plan`` is ``None``.
    """
    from behav3d.core.run_plan import (
        Status, all_organoids_status, merge_plan_for_multicolor, segments_path_for,
    )

    kind = str(kind).strip().lower().replace("-", "_").replace(" ", "_")
    out_dir = Path(out_dir)
    cts = [str(c) for c in cell_types]
    touched = _Touched()

    def act(sample, ct):
        return _segment_action(plan, overwrite, sample, ct)

    if kind in ("cell_type", "single", "tracking"):
        for sample, row in _sample_rows(metadata):
            for ct in cts:
                z, c = tracking_paths(out_dir, sample, ct)
                if _tracking_replaces(act(sample, ct), z, c, segments_path_for(row, ct)):
                    touched.add(sample, ct, tracked_path_for(row, ct, out_dir), [(sample, ct)])

    elif kind == "all_organoids":
        for sample, row in _sample_rows(metadata):
            segs = _organoid_segments(row, cts)
            if not segs:
                continue
            a = act(sample, ALL_ORGANOIDS)
            if a is Action.SKIP:
                continue
            if a is not Action.OVERWRITE:
                probe = all_organoids_status(out_dir, sample, list(segs), segs)
                if probe.status is Status.COMPLETE or probe.csv_only:
                    continue
            for ct in segs:
                touched.add(sample, ct, tracked_path_for(row, ct, out_dir), [(sample, ALL_ORGANOIDS)])

    elif kind == "multicolor":
        if not cts:
            return []
        merged = merged_name or _merged_name(cts[0]) or f"{cts[0]}_merged"
        merge_plan = merge_plan_for_multicolor(plan, cts, merged) if plan is not None else None
        for sample, row in _sample_rows(metadata):
            for ct in cts:
                z, c = tracking_paths(out_dir, sample, ct)
                if _tracking_replaces(act(sample, ct), z, c, segments_path_for(row, ct)):
                    touched.add(sample, ct, tracked_path_for(row, ct, out_dir), [(sample, ct)])
            if merge_plan is not None:
                rebuilt = merge_plan.action(sample, merged) is not Action.SKIP
            else:
                rebuilt = bool(overwrite)  # without a plan, an existing merge only goes on overwrite
            if rebuilt:
                touched.add(sample, merged, tracked_path_for(row, merged, out_dir), [(sample, merged)])
    else:
        raise ValueError(f"unknown tracking kind: {kind!r}")

    return touched.units(unsaved=unsaved)


def units_for_rebuild_merged(metadata, out_dir, bases: Sequence[str], unsaved=None) -> List[EditedUnit]:
    """Edited ``<s>_<base>_merged`` files Visualization's "Rebuild merged" replaces.

    Every sample in the metadata, for each base (B2). Skip key (s, ``<base>_merged``).
    """
    out_dir = Path(out_dir)
    touched = _Touched()
    for sample, row in _sample_rows(metadata):
        for base in bases:
            base = str(base)
            merged = base if base.endswith("_merged") else f"{base}_merged"
            touched.add(sample, merged, tracked_path_for(row, merged, out_dir), [(sample, merged)])
    return touched.units(unsaved=unsaved)


def units_for_import(target, metadata, out_dir, unsaved=None) -> List[EditedUnit]:
    """Edited files a tracked-zarr import replaces or makes stale (D21, B17).

    ``target``: ``(sample, cell_type)`` or ``(sample, cell_type, dest_path)``, or a list
    of those ("Process all"). The import replaces ``dest_path`` (default: the
    conventional tracked zarr); when the metadata points at another edited file, that
    one is listed instead (it is repointed away from). A channel target also makes
    ``<s>_<base>_merged`` stale (not listed again once marked ``segments_replaced_at``).
    Skip key: (s, cell_type) of the import.
    """
    out_dir = Path(out_dir)
    targets = [target] if target and isinstance(target[0], str) else list(target or ())
    rows = dict(_sample_rows(metadata))
    replaced, stale = _Touched(), _Touched()
    for t in targets:
        sample, ct = str(t[0]), str(t[1])
        dest = Path(t[2]) if len(t) > 2 and t[2] is not None else tracking_paths(out_dir, sample, ct)[0]
        row = rows.get(sample)
        path = dest
        if row is not None and read_record(dest) is None:
            meta = tracked_path_for(row, ct, out_dir)
            if not _same_path(meta, dest) and read_record(meta) is not None:
                path = meta
        replaced.add(sample, ct, path, [(sample, ct)])
        merged = _merged_name(ct)
        if merged:
            mpath = (tracked_path_for(row, merged, out_dir) if row is not None
                     else tracking_paths(out_dir, sample, merged)[0])
            stale.add(sample, merged, mpath, [(sample, ct)])
    return replaced.units(unsaved=unsaved) + stale.units(unsaved=unsaved, honour_mark=True)


# ─────────────────────────────────────────────────────────────────────────────
# Applying the answer
# ─────────────────────────────────────────────────────────────────────────────
def _default_keys(unit: EditedUnit, method) -> List[Tuple[str, str]]:
    m = str(method or "").strip().lower().replace("-", "_").replace(" ", "_")
    if _METHOD_ALIASES.get(m) == "pixel_classifier":
        return [(unit.sample, ALL_CELL_TYPES)]
    if m == "all_organoids":
        return [(unit.sample, ALL_ORGANOIDS)]
    return [(unit.sample, unit.cell_type)]


def apply_skip(plan: RunPlan, units: Iterable[EditedUnit], method=None) -> RunPlan:
    """``plan`` with the items of ``units`` excluded ("Skip edited samples").

    Each unit excludes its ``items`` (set by the ``units_for_*`` functions), else a key
    derived from ``method`` (Pixel Classifier: the sample's item; ``"all_organoids"``:
    the joint item; otherwise (sample, cell type)). A ``(sample, ALL_CELL_TYPES)`` key
    and an item keyed ``ALL_CELL_TYPES`` cover every cell type of that sample, so a
    queue unit skipped by a Pixel Classifier step is skipped in every later step too
    (R-30). Build a plan with ``RunPlan.custom(items, {})`` when the page has none.
    """
    if plan is None:
        raise ValueError("apply_skip needs a plan: build one with RunPlan.custom(items, {})")
    keys: Set[Tuple[str, str]] = set()
    for u in units:
        keys.update(u.items or _default_keys(u, method))
    whole = {s for s, c in keys if c == ALL_CELL_TYPES}
    samples = {s for s, _c in keys}
    for it in plan.items:
        if it.sample in whole or (it.cell_type == ALL_CELL_TYPES and it.sample in samples):
            keys.add(it.key)
    return plan.excluding(keys)


def queue_units(steps) -> List[EditedUnit]:
    """One unit per edited (sample, cell type) across queue steps, naming the steps.

    ``steps``: ``[(step_name, units), …]`` in queue order, or a mapping. Steps, plan
    keys and the unsaved flag of the same (sample, cell type) are merged.
    """
    pairs = steps.items() if isinstance(steps, Mapping) else steps
    merged: Dict[Tuple[str, str], dict] = {}
    for step_name, units in pairs:
        for u in units:
            d = merged.setdefault(u.key, {"unit": u, "steps": [], "items": [], "unsaved": False})
            for name in tuple(u.steps) + ((str(step_name),) if step_name else ()):
                if name not in d["steps"]:
                    d["steps"].append(name)
            for k in u.items:
                if k not in d["items"]:
                    d["items"].append(k)
            d["unsaved"] = d["unsaved"] or u.unsaved
            if d["unit"].record is None and u.record is not None:
                d["unit"] = u
    out = []
    for d in merged.values():
        u = d["unit"]
        out.append(EditedUnit(u.sample, u.cell_type, u.tracked_path, u.record,
                              tuple(d["steps"]), d["unsaved"], tuple(d["items"])))
    return out


def _as_utc(t0) -> datetime:
    if isinstance(t0, (int, float)):
        return datetime.fromtimestamp(float(t0), tz=timezone.utc)
    if t0.tzinfo is None:
        t0 = t0.astimezone()
    return t0.astimezone(timezone.utc)


def edited_after(unit: EditedUnit, t0) -> bool:
    """True when the unit's tracked file was saved in the editor after ``t0``.

    ``t0`` is the time of the queue's manual-edit dialog (aware or local naive
    ``datetime``, or a POSIX timestamp). The record is read again from disk. An
    unreadable record counts when its attribute file changed after ``t0``.
    """
    t0 = _as_utc(t0)
    rec = read_record(unit.tracked_path)
    if isinstance(rec, EditRecord):
        when = rec.last_saved_time
        return when is not None and when.astimezone(timezone.utc) > t0
    if rec is UNREADABLE:
        path = Path(unit.tracked_path)
        for name in ("zarr.json", ".zattrs"):
            f = path / name
            try:
                if f.is_file() and datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc) > t0:
                    return True
            except OSError:
                return True
    return False
