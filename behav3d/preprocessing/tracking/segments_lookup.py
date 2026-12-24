"""Find the segmentation a tracking run needs, and say so clearly when it is missing.

Qt-free and light: imports nothing heavy, so the tracking page and every tracking
backend share one lookup.  A metadata row stores a cell type's segmentation under
``or_`` / ``im_`` / ``ot_`` ``<cell_type>_segments_image_path`` (older projects: the
unprefixed ``<cell_type>_segments_image_path``).  A value that is absent, NaN, empty or
blank counts as "no segmentation".  A recorded path whose file or folder is not on disk
is reported separately ("segmentation file missing"); that check is a plain ``stat``, so it
is cheap enough for the GUI thread (no zarr is opened).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

PREFIXES: Tuple[str, ...] = ("or", "im", "ot")
MAX_SAMPLES_LISTED = 8

_HOW_TO_FIX = (
    "Run segmentation for {them} first (Segmentation tab). If segmentation already "
    "finished for {them}, run it again and choose to keep existing results; that "
    "restores the missing paths without recomputing."
)


_FILE_MISSING_HEADER = "Segmentation file missing (recorded in the metadata but not found on disk):"
_HOW_TO_FIX_FILE = (
    "Run segmentation for {them} again. If you moved the project folder, the recorded "
    "paths may point to the old location."
)


class MissingSegmentationError(ValueError):
    """A sample has no segmentation (or its recorded file is gone) for the cell type to track."""


def _present(value) -> bool:
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return value is not None and bool(str(value).strip())


def segments_columns(cell_type: str) -> List[str]:
    """Candidate metadata columns, in lookup order (prefixed first, then unprefixed)."""
    return [f"{p}_{cell_type}_segments_image_path" for p in PREFIXES] + [
        f"{cell_type}_segments_image_path"
    ]


def find_segments(sample, cell_type: str) -> Optional[Tuple[str, object]]:
    """``(column, value)`` of the first filled segmentation column, or ``None``."""
    for col in segments_columns(cell_type):
        if col in sample.index and _present(sample[col]):
            return col, sample[col]
    return None


def _sample_name(sample) -> str:
    return str(sample.get("sample_name", "unknown"))


def _skipped_by_plan(plan, sample, cell_type: str) -> bool:
    if plan is None:
        return False
    from behav3d.core.run_plan import Action

    return plan.action(_sample_name(sample), cell_type) is Action.SKIP


def file_exists(value) -> bool:
    """Whether the recorded segmentation path exists on disk (a single ``stat``)."""
    try:
        return Path(str(value).strip()).exists()
    except OSError:
        return False


def missing_message(cell_type: str, sample_name: str) -> str:
    """The one-line error text for a sample with no recorded segmentation."""
    return (
        f"No segmentation found for cell type '{cell_type}' in sample '{sample_name}'. "
        + _HOW_TO_FIX.format(them="this sample")
    )


def missing_file_message(cell_type: str, sample_name: str, path) -> str:
    """The one-line error text for a recorded segmentation path that is not on disk."""
    return (
        f"Segmentation file for cell type '{cell_type}' in sample '{sample_name}' is missing: "
        f"recorded in the metadata but not found on disk ({path}). "
        + _HOW_TO_FIX_FILE.format(them="this sample")
    )


def resolve_segments(sample, cell_type: str, *, plan=None,
                     plan_cell_type: Optional[str] = None) -> Tuple[Optional[str], Optional[object]]:
    """``(column, path)`` of the segmentation of ``cell_type`` for one metadata row.

    Raises :class:`MissingSegmentationError` when there is none, or when the recorded path
    does not exist on disk.  With a run ``plan`` that skips this sample (already complete,
    or excluded by the user) it returns ``(None, None)`` instead: that sample is not
    tracked, so it needs no segmentation.  ``plan_cell_type`` is the plan's key when it
    differs from ``cell_type`` (the joint all-organoids run is planned as one item per
    sample, ``ALL_ORGANOIDS``).
    """
    found = find_segments(sample, cell_type)
    if found is not None and file_exists(found[1]):
        return found
    if _skipped_by_plan(plan, sample, plan_cell_type or cell_type):
        return None, None
    if found is None:
        raise MissingSegmentationError(missing_message(cell_type, _sample_name(sample)))
    raise MissingSegmentationError(
        missing_file_message(cell_type, _sample_name(sample), found[1])
    )


def _gaps(metadata, cell_types, plan, joint_types):
    """Yield ``(cell_type, sample_name, recorded_path_or_None)`` for every gap of a run."""
    from behav3d.core.run_plan import ALL_ORGANOIDS

    if metadata is None:
        return
    for group, key in ((list(cell_types), None), (list(joint_types), ALL_ORGANOIDS)):
        for ct in group:
            for _, row in metadata.iterrows():
                found = find_segments(row, ct)
                if found is not None and file_exists(found[1]):
                    continue
                if _skipped_by_plan(plan, row, key or ct):
                    continue
                yield ct, _sample_name(row), (None if found is None else str(found[1]))


def find_missing_segmentation(metadata, cell_types: Iterable[str], plan=None,
                              joint_types: Iterable[str] = ()) -> Dict[str, List[str]]:
    """``{cell_type: [sample names]}`` of the samples a run would track without any recorded segmentation.

    ``joint_types`` are the organoid types tracked together in one joint run; the plan
    keeps one item per sample for that whole group (``ALL_ORGANOIDS``), and every type of
    the group needs a segmentation.  Items the ``plan`` skips are left out.  Cell types
    with nothing missing are omitted.  Recorded paths that are not on disk are listed by
    :func:`find_missing_files`.
    """
    out: Dict[str, List[str]] = {}
    for ct, name, path in _gaps(metadata, cell_types, plan, joint_types):
        if path is None:
            out.setdefault(ct, []).append(name)
    return out


def find_missing_files(metadata, cell_types: Iterable[str], plan=None,
                       joint_types: Iterable[str] = ()) -> Dict[str, List[Tuple[str, str]]]:
    """``{cell_type: [(sample name, recorded path)]}`` where the recorded file is not on disk."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    for ct, name, path in _gaps(metadata, cell_types, plan, joint_types):
        if path is not None:
            out.setdefault(ct, []).append((name, path))
    return out


def _bullet(ct: str, entries: List[str]) -> str:
    shown = ", ".join(entries[:MAX_SAMPLES_LISTED])
    extra = len(entries) - MAX_SAMPLES_LISTED
    if extra > 0:
        shown += f", \u2026 and {extra} more"
    return f"  \u2022 {ct}: {shown}"


def format_missing_report(missing: Dict[str, List[str]],
                          files: Optional[Dict[str, List[Tuple[str, str]]]] = None) -> str:
    """Multi-line message for the tracking page.

    One block for samples with no segmentation and one for recorded files that are not on
    disk: cell types, samples (max 8 per cell type), and what to do.
    """
    files = files or {}
    lines: List[str] = []
    if missing:
        lines += ["No segmentation found. Nothing was tracked.", ""]
        lines += [_bullet(ct, names) for ct, names in missing.items()]
        lines += ["", _HOW_TO_FIX.format(them="these samples")]
    if files:
        if missing:
            lines.append("")
        else:
            lines += ["Nothing was tracked.", ""]
        lines.append(_FILE_MISSING_HEADER)
        lines += [_bullet(ct, [f"{n} ({p})" for n, p in items]) for ct, items in files.items()]
        lines += ["", _HOW_TO_FIX_FILE.format(them="these samples")]
    return "\n".join(lines)


def one_line(text: str) -> str:
    """Collapse whitespace so a message reads as a single queue-row text."""
    return " ".join(str(text).split())
