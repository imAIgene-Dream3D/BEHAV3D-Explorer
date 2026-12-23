"""Find the segmentation a tracking run needs, and say so clearly when it is missing.

Qt-free and light: imports nothing heavy, so the tracking page and every tracking
backend share one lookup.  A metadata row stores a cell type's segmentation under
``or_`` / ``im_`` / ``ot_`` ``<cell_type>_segments_image_path`` (older projects: the
unprefixed ``<cell_type>_segments_image_path``).  A value that is absent, NaN, empty or
blank counts as "no segmentation".
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

PREFIXES: Tuple[str, ...] = ("or", "im", "ot")
MAX_SAMPLES_LISTED = 8

_HOW_TO_FIX = (
    "Run segmentation for {them} first (Segmentation tab). If segmentation already "
    "finished for {them}, run it again and choose to keep existing results; that "
    "restores the missing paths without recomputing."
)


class MissingSegmentationError(ValueError):
    """A sample has no segmentation for the cell type that should be tracked."""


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


def missing_message(cell_type: str, sample_name: str) -> str:
    """The one-line error text for a single sample."""
    return (
        f"No segmentation found for cell type '{cell_type}' in sample '{sample_name}'. "
        + _HOW_TO_FIX.format(them="this sample")
    )


def resolve_segments(sample, cell_type: str, *, plan=None,
                     plan_cell_type: Optional[str] = None) -> Tuple[Optional[str], Optional[object]]:
    """``(column, path)`` of the segmentation of ``cell_type`` for one metadata row.

    Raises :class:`MissingSegmentationError` when there is none.  With a run ``plan``
    that skips this sample (already complete, or excluded by the user) it returns
    ``(None, None)`` instead: that sample is not tracked, so it needs no segmentation.
    ``plan_cell_type`` is the plan's key when it differs from ``cell_type`` (the joint
    all-organoids run is planned as one item per sample, ``ALL_ORGANOIDS``).
    """
    found = find_segments(sample, cell_type)
    if found is not None:
        return found
    if _skipped_by_plan(plan, sample, plan_cell_type or cell_type):
        return None, None
    raise MissingSegmentationError(missing_message(cell_type, _sample_name(sample)))


def find_missing_segmentation(metadata, cell_types: Iterable[str], plan=None,
                              joint_types: Iterable[str] = ()) -> Dict[str, List[str]]:
    """``{cell_type: [sample names]}`` of the samples a run would track without segmentation.

    ``joint_types`` are the organoid types tracked together in one joint run; the plan
    keeps one item per sample for that whole group (``ALL_ORGANOIDS``), and every type of
    the group needs a segmentation.  Items the ``plan`` skips are left out.  Cell types
    with nothing missing are omitted.
    """
    from behav3d.core.run_plan import ALL_ORGANOIDS

    out: Dict[str, List[str]] = {}
    if metadata is None:
        return out
    for group, key in ((list(cell_types), None), (list(joint_types), ALL_ORGANOIDS)):
        for ct in group:
            names = [
                _sample_name(row)
                for _, row in metadata.iterrows()
                if find_segments(row, ct) is None and not _skipped_by_plan(plan, row, key or ct)
            ]
            if names:
                out[ct] = names
    return out


def format_missing_report(missing: Dict[str, List[str]]) -> str:
    """Multi-line message for the tracking page: cell types, samples (max 8 each), what to do."""
    lines = ["No segmentation found. Nothing was tracked.", ""]
    for ct, names in missing.items():
        shown = ", ".join(names[:MAX_SAMPLES_LISTED])
        extra = len(names) - MAX_SAMPLES_LISTED
        if extra > 0:
            shown += f", … and {extra} more"
        lines.append(f"  • {ct}: {shown}")
    lines += ["", _HOW_TO_FIX.format(them="these samples")]
    return "\n".join(lines)


def one_line(text: str) -> str:
    """Collapse whitespace so a message reads as a single queue-row text."""
    return " ".join(str(text).split())
