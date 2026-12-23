"""Tests for ``behav3d.core.manual_edits`` (task T3; spec R-28, R-29, R-30, D20-D23).

Synthetic data only, generated here: small label zarrs and a metadata table with samples
s1-s3. Every row of the D21 table ("What each action replaces") has a case, and so does
every K-28 / K-29 case at the function level (the dialogs and pages are other tasks).
"""
import getpass
import json
import platform
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import zarr

from behav3d.core import manual_edits as me
from behav3d.core.manual_edits import (
    RECORD_KEY,
    UNREADABLE,
    EditedUnit,
    EditRecord,
    RecordNotWritable,
    apply_skip,
    edited_after,
    format_row,
    mark_segments_replaced,
    pc_cell_types_rewritten,
    queue_units,
    read_record,
    record_save,
    sam_unit_rewrites,
    strip_record,
    units_for_import,
    units_for_rebuild_merged,
    units_for_segmentation,
    units_for_tracking,
)
from behav3d.core.run_plan import (
    ALL_CELL_TYPES,
    ALL_ORGANOIDS,
    Action,
    RunPlan,
    all_organoids_paths,
    scan_all_organoids_items,
    scan_pixelclassifier_items,
    scan_segmentation_items,
    scan_tracking_items,
    tracking_paths,
)

S3 = ("s1", "s2", "s3")
CTS = (("tumor", "or"), ("tcell", "im"))
MC = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))
WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)
AMS = ZoneInfo("Europe/Amsterdam")
ROW = "s2 · tcell tracked segments · 2 frames edited · saved 2026-12-20 14:32"
T, ZYX = 5, (4, 8, 8)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic project
# ─────────────────────────────────────────────────────────────────────────────
def _labels(path, t=T, zyx=ZYX, value=3, dtype="uint16"):
    arr = zarr.open(str(path), mode="w", shape=(t,) + tuple(zyx), dtype=dtype,
                    chunks=(1,) + tuple(zyx))
    frame = np.zeros(zyx, dtype)
    frame[:2, :2, :2] = value
    for i in range(t):
        arr[i] = frame
    return Path(path)


def _set(md, sample, col, value):
    if col not in md.columns:
        md[col] = None
    md[col] = md[col].astype("object")
    md.loc[md["sample_name"] == sample, col] = str(value)


class Proj:
    """Output folder + metadata: raw zarr per sample in ``images/<s>/<s>.zarr`` (TCZYX)."""

    def __init__(self, root, samples=S3, cts=CTS, t=T):
        self.root, self.cts, self.t = Path(root), dict(cts), t
        rows = []
        for s in samples:
            raw = self.root / "images" / s / f"{s}.zarr"
            raw.parent.mkdir(parents=True, exist_ok=True)
            zarr.open(str(raw), mode="w", shape=(t, 2) + ZYX, dtype="uint16", chunks=(1, 2) + ZYX)
            row = {"sample_name": s, "raw_image_path": str(raw), "dimension_order": "TCZYX",
                   "pixel_distance_xy": 1.0, "pixel_distance_z": 1.0}
            for ct, p in cts:
                row[f"{p}_{ct}_line_condition"] = "a"
            rows.append(row)
        self.md = pd.DataFrame(rows)

    def seg(self, s, ct, journal="complete", t=None, zyx=ZYX, kind="segments"):
        """Segments (or mask) zarr; ``journal`` complete / partial (t 0-1) / None (legacy)."""
        from behav3d.preprocessing.segmentation.segment_journal import (
            journal_path, new_journal, write_journal,
        )

        t = self.t if t is None else t
        p = self.root / "images" / s / f"{s}_{ct}_{kind}.zarr"
        _labels(p, t, zyx)
        if journal:
            done = range(t) if journal == "complete" else range(2)
            write_journal(journal_path(p), new_journal("synthetic", (t,) + tuple(zyx), "uint16", done=done))
        if kind == "segments":
            _set(self.md, s, f"{self.cts.get(ct, 'im')}_{ct}_segments_image_path", p)
        return p

    def seg_all(self, cts=None, mask=True, journal="complete"):
        for s in self.md["sample_name"]:
            for ct in cts or self.cts:
                self.seg(s, ct, journal)
                if mask:
                    self.seg(s, ct, journal, kind="mask")

    def tracked(self, s, ct, t=None, prefix=None, in_md=True, csv=True):
        z, c = tracking_paths(self.root, s, ct)
        _labels(z, self.t if t is None else t, value=7)
        if csv:
            c.parent.mkdir(parents=True, exist_ok=True)
            c.write_text("TrackID,SegmentID,Time\n1,7,0\n")
        if in_md:
            p = prefix or self.cts.get(ct, "im")
            _set(self.md, s, f"{p}_{ct}_tracks_image_path", z)
            _set(self.md, s, f"{p}_{ct}_tracks_csv_path", c)
        return z

    def edit(self, s, ct, frames=(1, 3), when=WHEN, **kw):
        z = self.tracked(s, ct, **kw)
        record_save(z, list(frames), now=when)
        return z


def _rows(units):
    return [format_row(u, tz=AMS) for u in units]


def _keys(units):
    return [(u.sample, u.cell_type) for u in units]


@pytest.fixture
def proj(tmp_path):
    p = Proj(tmp_path)
    p.seg_all()
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Record (R-27 storage, D20)
# ─────────────────────────────────────────────────────────────────────────────
def test_record_save_is_cumulative_and_has_no_user_or_host(tmp_path):
    z = _labels(tmp_path / "s1_tcell_tracked.zarr")
    rec = record_save(z, [3, 1], now=WHEN)
    assert rec == EditRecord([1, 3], 1, "2026-12-20T13:32:00.000+00:00", None)
    rec = record_save(z, [3, 4])
    assert rec.frames == [1, 3, 4] and rec.saves == 2
    when = datetime.fromisoformat(rec.last_saved)
    assert when.tzinfo is not None and abs((datetime.now(timezone.utc) - when).total_seconds()) < 5
    stored = dict(zarr.open(str(z), mode="r").attrs)[RECORD_KEY]
    assert isinstance(stored, dict) and set(stored) == {"frames", "saves", "last_saved", "segments_replaced_at"}
    text = json.dumps(stored)
    for secret in {getpass.getuser(), platform.node(), platform.node().split(".")[0]}:
        if secret and len(secret) >= 3:
            assert secret not in text
    assert read_record(z) == rec


def test_record_save_keeps_other_attributes_and_naive_time_is_local(tmp_path):
    z = _labels(tmp_path / "t.zarr")
    zarr.open(str(z), mode="r+").attrs["other"] = 5
    rec = record_save(z, [0], now=datetime(2026, 12, 20, 14, 32))  # naive = local time
    assert dict(zarr.open(str(z), mode="r").attrs)["other"] == 5
    assert datetime.fromisoformat(rec.last_saved) == datetime(2026, 12, 20, 14, 32).astimezone()


def test_record_save_only_for_directory_zarr(tmp_path):
    zipped = tmp_path / "s1_tcell_tracked.zarr.zip"
    zipped.write_bytes(b"PK")
    for p in (zipped, tmp_path / "missing.zarr", tmp_path / "plain.txt"):
        with pytest.raises(RecordNotWritable):
            record_save(p, [1])
        assert read_record(p) is None
        assert mark_segments_replaced(p) is None
        assert strip_record(p) is False
    assert issubclass(RecordNotWritable, OSError)


def test_record_save_write_error_raises_record_not_writable(tmp_path, monkeypatch):
    z = _labels(tmp_path / "t.zarr")

    def boom(path):
        raise PermissionError("read-only store")

    monkeypatch.setattr(me, "_open_for_write", boom)
    with pytest.raises(RecordNotWritable, match="read-only store"):
        record_save(z, [1])
    with pytest.raises(RecordNotWritable):
        mark_segments_replaced(z)
    with pytest.raises(RecordNotWritable):
        strip_record(z)


@pytest.mark.parametrize("raw", [
    "{not json", "[]", 5,
    {"frames": [1, "a"], "saves": 1, "last_saved": "2026-12-20T13:32:00+00:00"},
    {"frames": [1], "saves": -1, "last_saved": "2026-12-20T13:32:00+00:00"},
    {"frames": [1], "saves": True, "last_saved": "2026-12-20T13:32:00+00:00"},
    {"frames": [1], "saves": 1, "last_saved": "yesterday"},
    {"frames": [1], "saves": 1, "last_saved": "2026-12-20T13:32:00"},  # no offset
    {"frames": [1], "saves": 1, "last_saved": "2026-12-20T13:32:00+00:00", "segments_replaced_at": 3},
])
def test_unreadable_record(tmp_path, raw):
    z = _labels(tmp_path / "t.zarr")
    zarr.open(str(z), mode="r+").attrs[RECORD_KEY] = raw
    assert read_record(z) is UNREADABLE
    unit = EditedUnit("s2", "tcell", z, read_record(z), ())
    assert format_row(unit) == "s2 · tcell tracked segments · edit record unreadable"
    # a save replaces an unreadable record with a fresh one
    rec = record_save(z, [2])
    assert rec.frames == [2] and rec.saves == 1


def test_record_stored_as_json_text_is_read(tmp_path):
    z = _labels(tmp_path / "t.zarr")
    zarr.open(str(z), mode="r+").attrs[RECORD_KEY] = json.dumps(
        {"frames": [3, 1], "saves": 2, "last_saved": "2026-12-20T13:32:00+00:00", "segments_replaced_at": None})
    assert read_record(z) == EditRecord([1, 3], 2, "2026-12-20T13:32:00+00:00", None)


def test_unopenable_zarr_with_record_text_is_unreadable(tmp_path):
    z = _labels(tmp_path / "t.zarr")
    record_save(z, [1], now=WHEN)
    meta = z / "zarr.json" if (z / "zarr.json").exists() else z / ".zattrs"
    meta.write_text(meta.read_text()[:-20])  # truncated metadata
    assert read_record(z) is UNREADABLE
    z2 = _labels(tmp_path / "u.zarr")
    meta2 = z2 / "zarr.json" if (z2 / "zarr.json").exists() else z2 / ".zarray"
    meta2.write_text("{")
    assert read_record(z2) is None


def test_mark_and_strip(tmp_path):
    z = _labels(tmp_path / "t.zarr")
    assert mark_segments_replaced(z) is None  # nothing to mark
    assert read_record(z) is None
    record_save(z, [1, 3], now=WHEN)
    rec = mark_segments_replaced(z, now=WHEN + timedelta(hours=1))
    assert rec.frames == [1, 3] and rec.saves == 1 and rec.last_saved.startswith("2026-12-20T13:32")
    assert rec.segments_replaced_at.startswith("2026-12-20T14:32")
    assert record_save(z, [4]).segments_replaced_at is None  # a new save clears the mark
    zarr.open(str(z), mode="r+").attrs["keep"] = 1
    assert strip_record(z) is True and strip_record(z) is False
    attrs = dict(zarr.open(str(z), mode="r").attrs)
    assert RECORD_KEY not in attrs and attrs["keep"] == 1
    zarr.open(str(z), mode="r+").attrs[RECORD_KEY] = "{not json"
    assert mark_segments_replaced(z) is UNREADABLE
    assert zarr.open(str(z), mode="r").attrs[RECORD_KEY] == "{not json"


def test_concurrent_writes_lose_nothing(tmp_path):
    """B27: every record write is one locked read-modify-write."""
    z = _labels(tmp_path / "t.zarr")
    record_save(z, [0], now=WHEN)
    n = 12
    barrier = threading.Barrier(n + 1)
    errors = []

    def save(i):
        barrier.wait()
        try:
            record_save(z, [i + 1])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=save, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    barrier.wait()
    mark_segments_replaced(z)
    for t in threads:
        t.join()
    assert not errors
    rec = read_record(z)
    assert rec.frames == list(range(n + 1)) and rec.saves == n + 1


def test_mark_after_editor_save_keeps_frames_and_mark(tmp_path):
    """K-28 B27 at function level: save during the run, then the sample-start mark."""
    z = _labels(tmp_path / "t.zarr")
    record_save(z, [1, 3], now=WHEN)
    record_save(z, [2])
    mark_segments_replaced(z)
    rec = read_record(z)
    assert rec.frames == [1, 2, 3] and rec.segments_replaced_at


def test_module_imports_without_qt_or_napari():
    code = ("import sys, behav3d.core.manual_edits, behav3d.core.run_plan; "
            "bad=[m for m in sys.modules if m.split('.')[0] in "
            "('qtpy','napari','PyQt5','PyQt6','PySide2','PySide6','vispy')] "
            "+[m for m in sys.modules if m.startswith('behav3d.preprocessing.tracking')]; "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PATH": ""})
    assert out.stdout.strip() == ""


# ─────────────────────────────────────────────────────────────────────────────
# Rows
# ─────────────────────────────────────────────────────────────────────────────
def test_format_row_variants(tmp_path):
    z = _labels(tmp_path / "t.zarr")
    rec = record_save(z, [1, 3], now=WHEN)
    assert format_row(EditedUnit("s2", "tcell", z, rec, ()), tz=AMS) == ROW
    assert format_row(EditedUnit("s2", "tcell", z, rec, ()), tz=timezone.utc).endswith("saved 2026-12-20 13:32")
    one = EditRecord([4], 1, "2026-07-01T10:00:00+00:00")
    assert format_row(EditedUnit("s1", "tumor", z, one, ()), tz=AMS) == \
        "s1 · tumor tracked segments · 1 frame edited · saved 2026-07-01 12:00"
    assert format_row(EditedUnit("s2", "tcell", z, None, (), unsaved=True)) == \
        "s2 · tcell tracked segments · unsaved edits"
    assert format_row(EditedUnit("s2", "tcell", z, rec, (), unsaved=True)) == \
        "s2 · tcell tracked segments · unsaved edits"
    q = EditedUnit("s2", "tcell", z, rec, ("APOC segmentation", "Tracking"))
    assert format_row(q, tz=AMS) == ROW + " · APOC segmentation, Tracking"
    assert me.describe_units([q, EditedUnit("s3", "tumor", z, rec, ())]) == "s2 · tcell, s3 · tumor"


def test_format_row_default_zone_is_local(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("TZ", "Europe/Amsterdam")
    time.tzset()
    try:
        z = _labels(tmp_path / "t.zarr")
        unit = EditedUnit("s2", "tcell", z, record_save(z, [1, 3], now=WHEN), ())
        assert format_row(unit) == ROW
    finally:
        monkeypatch.undo()
        time.tzset()


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation (D21 row 1, R-28 / K-28)
# ─────────────────────────────────────────────────────────────────────────────
def _seg_items(p, cts=None):
    return scan_segmentation_items(p.md, p.root, list(cts or p.cts))


def test_apoc_overwrite_lists_the_edited_unit(proj):
    proj.edit("s2", "tcell")
    proj.tracked("s1", "tcell")  # tracked but not edited: not listed
    plan = RunPlan.overwrite_all(_seg_items(proj))
    units = units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts))
    assert _rows(units) == [ROW]
    assert units[0].items == (("s2", "tcell"),)
    assert units[0].tracked_path == tracking_paths(proj.root, "s2", "tcell")[0]


def test_apoc_only_tumor_and_skip_and_resume_no_unit(proj):
    proj.edit("s2", "tcell")
    plan = RunPlan.overwrite_all(_seg_items(proj))
    assert units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts),
                                  only_cell_types=["tumor"]) == []
    resume = RunPlan.skip_existing(_seg_items(proj))
    assert units_for_segmentation("apoc", resume, proj.md, proj.root, list(proj.cts)) == []


def test_apoc_cell_type_only_run(proj):
    proj.edit("s2", "tcell")
    plan = RunPlan.overwrite_all(_seg_items(proj, ["tcell"]))
    units = units_for_segmentation("APOC", plan, proj.md, proj.root, ["tumor", "tcell"], only_cell_types=["tcell"])
    assert _rows(units) == [ROW]


def test_apoc_journal_rules(tmp_path):
    """Resume of a partial journal does not count; a legacy array counts only for a sub-range
    (full range: complete), an overwrite always; mis-shaped and missing arrays are (re)created."""
    def case(journal=None, mask=True, action=Action.RUN, trange=None, seg=True, zyx=ZYX, mask_journal="same"):
        root = tmp_path / f"c{len(list(tmp_path.iterdir()))}"
        p = Proj(root, samples=("s2",))
        if seg:
            p.seg("s2", "tcell", journal, zyx=zyx)
        if mask:
            p.seg("s2", "tcell", journal if mask_journal == "same" else mask_journal, kind="mask", zyx=zyx)
        p.edit("s2", "tcell")
        plan = RunPlan.custom(_seg_items(p, ["tcell"]), {("s2", "tcell"): action})
        return bool(units_for_segmentation("apoc", plan, p.md, p.root, ["tcell"],
                                           run_params={"timepoint_range": trange}))

    assert case("complete") is False                        # RUN on complete: skipped
    assert case("partial") is False                         # Skip & Resume of a partial journal
    assert case("partial", trange=(0, 3)) is False
    assert case(None) is False                              # legacy, full range: complete
    assert case(None, trange=(1, 3)) is True                # legacy, sub-range: rewrites frames
    assert case("complete", action=Action.OVERWRITE) is True
    assert case("complete", action=Action.OVERWRITE, trange=(1, 2)) is True
    assert case(seg=False, mask=False) is True              # segments that don't exist yet
    assert case("complete", zyx=(4, 8, 9)) is True          # mis-shaped: recreated
    assert case("complete", mask=False) is False            # journal vouches for every frame
    assert case(None, mask=False) is True                   # legacy + missing mask: done = {} → rewritten
    assert case("complete", action=Action.SKIP) is False


def test_apoc_only_segment_ignores_the_mask(tmp_path):
    p = Proj(tmp_path, samples=("s2",))
    p.seg("s2", "tcell", None)  # legacy segments, no mask
    p.edit("s2", "tcell")
    plan = RunPlan.custom(_seg_items(p, ["tcell"]), {("s2", "tcell"): Action.RUN})
    assert units_for_segmentation("apoc", plan, p.md, p.root, ["tcell"], run_params={"only_segment": True}) == []


def test_apoc_without_plan_uses_overwrite_flag(proj):
    proj.edit("s2", "tcell")
    assert units_for_segmentation("apoc", None, proj.md, proj.root, ["tcell"]) == []
    assert _keys(units_for_segmentation("apoc", None, proj.md, proj.root, ["tcell"],
                                        run_params={"overwrite": True})) == [("s2", "tcell")]


def test_missing_raw_image_means_no_run(proj):
    proj.edit("s2", "tcell")
    proj.md.loc[proj.md["sample_name"] == "s2", "raw_image_path"] = str(proj.root / "gone.zarr")
    plan = RunPlan.overwrite_all(_seg_items(proj))
    assert units_for_segmentation("convpaint", plan, proj.md, proj.root, list(proj.cts)) == []


def test_unreadable_record_counts_as_edited(proj):
    z = proj.edit("s2", "tcell")
    zarr.open(str(z), mode="r+").attrs[RECORD_KEY] = "{not json"
    plan = RunPlan.overwrite_all(_seg_items(proj))
    assert _rows(units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts))) == \
        ["s2 · tcell tracked segments · edit record unreadable"]


def test_all_edited_skip_leaves_nothing_to_run(proj):
    for s in S3:
        for ct in proj.cts:
            proj.edit(s, ct)
    plan = RunPlan.overwrite_all(_seg_items(proj))
    units = units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts))
    assert len(units) == 6
    assert not apply_skip(plan, units, "apoc").any_work()


def test_skip_excludes_missing_segments_item(tmp_path):
    """B3: segments deleted, tracked zarr edited, no outputs prompt: the plan is custom."""
    p = Proj(tmp_path)
    p.edit("s2", "tcell")
    items = _seg_items(p)
    plan = RunPlan.custom(items, {})
    units = units_for_segmentation("apoc", plan, p.md, p.root, list(p.cts))
    assert _rows(units) == [ROW]
    skipped = apply_skip(plan, units, "apoc")
    assert skipped.action("s2", "tcell") is Action.SKIP and skipped.action("s2", "tumor") is Action.RUN
    assert skipped.action("s1", "tcell") is Action.RUN


def test_segments_replaced_mark_silences_segmentation_until_next_save(proj):
    z = proj.edit("s2", "tcell")
    plan = RunPlan.overwrite_all(_seg_items(proj))
    mark_segments_replaced(z)
    assert units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts)) == []
    # tracking still warns
    tplan = RunPlan.overwrite_all(scan_tracking_items(proj.md, proj.root, ["tcell"]))
    assert _keys(units_for_tracking("cell_type", tplan, proj.md, proj.root, ["tcell"])) == [("s2", "tcell")]
    record_save(z, [4])
    assert len(units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts))) == 1


def test_tracked_path_from_metadata_else_conventional(proj):
    custom = proj.root / "elsewhere" / "s2_tcell_tracked.zarr"
    _labels(custom)
    record_save(custom, [2], now=WHEN)
    _set(proj.md, "s2", "im_tcell_tracks_image_path", custom)
    plan = RunPlan.overwrite_all(_seg_items(proj))
    units = units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts))
    assert [u.tracked_path for u in units] == [custom]
    row = proj.md[proj.md["sample_name"] == "s1"].iloc[0]
    assert me.tracked_path_for(row, "tcell", proj.root) == tracking_paths(proj.root, "s1", "tcell")[0]


def test_unsaved_editor_unit(proj):
    """B10: an open editor with unsaved edits counts, with or without a record."""
    z = proj.tracked("s2", "tcell")
    plan = RunPlan.overwrite_all(_seg_items(proj))
    units = units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts), unsaved=("s2", "tcell", z))
    assert _rows(units) == ["s2 · tcell tracked segments · unsaved edits"] and units[0].unsaved
    # by path only (a different label for the same file)
    units = units_for_segmentation("apoc", plan, proj.md, proj.root, list(proj.cts), unsaved=("x", "y", z))
    assert _keys(units) == [("s2", "tcell")] and units[0].unsaved
    # a unit the run does not touch is not listed
    assert units_for_segmentation("apoc", plan, proj.md, proj.root, ["tumor"], unsaved=("s2", "tcell", z)) == []
    # marked record + unsaved edits: still listed
    record_save(z, [1], now=WHEN)
    mark_segments_replaced(z)
    assert _keys(units_for_segmentation("apoc", plan, proj.md, proj.root, ["tcell"],
                                        unsaved=("s2", "tcell", z))) == [("s2", "tcell")]


def _mc_proj(tmp_path, journal="complete"):
    p = Proj(tmp_path, cts=MC)
    p.seg_all(journal=journal)
    return p


def test_multicolor_family_member_with_cleanup(tmp_path):
    """APOC re-segments red: cleanup rewrites green too (family member listed)."""
    p = _mc_proj(tmp_path)
    p.edit("s2", "rg_2_multicolor")
    plan = RunPlan.overwrite_all(_seg_items(p))
    units = units_for_segmentation("apoc", plan, p.md, p.root, list(p.cts), only_cell_types=["rg_1_multicolor"])
    assert _keys(units) == [("s2", "rg_2_multicolor")]
    assert format_row(units[0], tz=AMS).startswith("s2 · rg_2_multicolor tracked segments · 2 frames edited")
    skipped = apply_skip(plan, units, "apoc")
    assert skipped.action("s2", "rg_1_multicolor") is Action.SKIP  # no work in s2: no cleanup there
    assert skipped.action("s1", "rg_1_multicolor") is Action.OVERWRITE


def test_multicolor_family_member_pixel_classifier(tmp_path):
    p = _mc_proj(tmp_path)
    p.edit("s2", "rg_2_multicolor")
    plan = RunPlan.overwrite_all(scan_pixelclassifier_items(p.md, p.root, list(p.cts)))
    units = units_for_segmentation("pixel_classifier", plan, p.md, p.root, list(p.cts))
    assert _keys(units) == [("s2", "rg_2_multicolor")]
    assert units[0].items == (("s2", ALL_CELL_TYPES),)


def test_convpaint_has_no_cleanup(tmp_path):
    """ConvPaint passes skip_unified=True: re-segmenting red leaves green alone."""
    p = _mc_proj(tmp_path)
    p.edit("s2", "rg_2_multicolor")
    plan = RunPlan.overwrite_all(_seg_items(p))
    assert units_for_segmentation("convpaint", plan, p.md, p.root, list(p.cts),
                                  only_cell_types=["rg_1_multicolor"]) == []


def test_merged_file_stale_on_channel_segmentation(tmp_path):
    """B1: <s>_<base>_merged is made stale by re-segmenting one channel (any method)."""
    p = _mc_proj(tmp_path)
    merged = p.edit("s2", "rg_merged", in_md=False)
    for method in ("apoc", "convpaint", "cellpose_sam", "cellpose"):
        plan = RunPlan.overwrite_all(_seg_items(p))
        units = units_for_segmentation(method, plan, p.md, p.root, list(p.cts), only_cell_types=["rg_1_multicolor"])
        assert _keys(units) == [("s2", "rg_merged")], method
        assert units[0].tracked_path == merged
        assert format_row(units[0], tz=AMS).startswith("s2 · rg_merged tracked segments")
        skipped = apply_skip(plan, units, method)
        assert skipped.action("s2", "rg_1_multicolor") is Action.SKIP, method
        assert skipped.action("s1", "rg_1_multicolor") is Action.OVERWRITE, method


def test_cleanup_only_on_samples_run_now(tmp_path):
    """B4: APOC re-segments red in s1 only; s2 (green edited) is not reached."""
    p = _mc_proj(tmp_path)
    p.edit("s2", "rg_2_multicolor")
    plan = RunPlan.custom(_seg_items(p), {("s1", "rg_1_multicolor"): Action.OVERWRITE})
    assert units_for_segmentation("apoc", plan, p.md, p.root, list(p.cts),
                                  only_cell_types=["rg_1_multicolor"]) == []


def test_cleanup_skip_excludes_all_work_of_the_sample(tmp_path):
    """Full APOC run: tumor rewritten in s2 → the rg family is cleaned in s2 (touched = all)."""
    p = Proj(tmp_path, cts=CTS + MC)
    p.seg_all()
    p.edit("s2", "rg_2_multicolor")
    items = _seg_items(p)
    plan = RunPlan.custom(items, {it.key: Action.SKIP for it in items} | {("s2", "tumor"): Action.OVERWRITE})
    units = units_for_segmentation("apoc", plan, p.md, p.root, list(p.cts))
    assert _keys(units) == [("s2", "rg_2_multicolor")]
    assert units[0].items == (("s2", "tumor"),)
    assert not apply_skip(plan, units, "apoc").any_work()
    # a cell-type-only run of tumor does not reach the rg family
    assert units_for_segmentation("apoc", plan, p.md, p.root, list(p.cts), only_cell_types=["tumor"]) == []


def test_pixel_classifier_rows_and_whole_sample_skip(proj):
    proj.edit("s2", "tcell")
    plan = RunPlan.overwrite_all(scan_pixelclassifier_items(proj.md, proj.root, list(proj.cts)))
    units = units_for_segmentation("Pixel Classifier", plan, proj.md, proj.root, list(proj.cts))
    assert _rows(units) == [ROW] and units[0].items == (("s2", ALL_CELL_TYPES),)
    skipped = apply_skip(plan, units, "pixel_classifier")
    assert skipped.action("s2", ALL_CELL_TYPES) is Action.SKIP
    assert skipped.action("s1", ALL_CELL_TYPES) is Action.OVERWRITE


def test_pixel_classifier_stale_markers_and_resume(proj):
    proj.edit("s2", "tcell")
    items = scan_pixelclassifier_items(proj.md, proj.root, list(proj.cts))
    run = RunPlan.custom(items, {it.key: Action.SKIP for it in items} | {("s2", ALL_CELL_TYPES): Action.RUN})
    assert units_for_segmentation("pixel_classifier", run, proj.md, proj.root, list(proj.cts)) == []
    d = proj.root / "images" / "s2"
    (d / ".seg_done_000000").write_text("")
    assert _keys(units_for_segmentation("pixel_classifier", run, proj.md, proj.root,
                                        list(proj.cts))) == [("s2", "tcell")]
    (d / ".seg_processing").write_text("")  # interrupted run: resumed, existing arrays kept
    assert units_for_segmentation("pixel_classifier", run, proj.md, proj.root, list(proj.cts)) == []


def test_pc_cell_types_rewritten_mirror(tmp_path):
    a = _labels(tmp_path / "a_segments.zarr")
    b = tmp_path / "b_segments.zarr"
    paths = {"a": a, "b": b}
    shape = (T,) + ZYX
    assert pc_cell_types_rewritten(paths, shape, True, False, False) == {"a", "b"}
    assert pc_cell_types_rewritten(paths, shape, False, True, False) == {"b"}      # resume: creates b
    assert pc_cell_types_rewritten(paths, shape, False, False, False) == {"b"}     # full range: b missing
    assert pc_cell_types_rewritten({"a": a}, shape, False, False, False) == set()  # skipped
    assert pc_cell_types_rewritten({"a": a}, shape, False, False, True) == {"a"}   # stale markers
    assert pc_cell_types_rewritten({"a": a}, (T, 4, 8, 9), False, False, False) == set()  # full range: no shape check
    assert pc_cell_types_rewritten({"a": a}, (T, 4, 8, 9), False, False, False, timepoint_range=(1, 2)) == {"a"}
    assert pc_cell_types_rewritten({"a": a}, shape, False, False, False, timepoint_range=(1, 2)) == set()
    assert pc_cell_types_rewritten({"b": b}, shape, False, False, False, metadata_paths={"b": a}) == set()
    assert pc_cell_types_rewritten(paths, shape, False, False, False, only_segment=True) == {"a", "b"}
    assert pc_cell_types_rewritten(paths, shape, False, True, False, only_segment=True) == set()


def test_cellpose_sam_rules(proj):
    proj.edit("s2", "tcell")
    items = _seg_items(proj)
    run_s2 = RunPlan.custom(items, {it.key: Action.SKIP for it in items} | {("s2", "tcell"): Action.RUN})
    # complete journal, RUN: resume → nothing rewritten
    assert units_for_segmentation("cellpose_sam", run_s2, proj.md, proj.root, list(proj.cts)) == []
    # journal-less RUN (B8): rewrites every requested frame
    from behav3d.preprocessing.segmentation.segment_journal import journal_path

    journal_path(proj.root / "images" / "s2" / "s2_tcell_segments.zarr").unlink()
    assert _rows(units_for_segmentation("Cellpose-SAM", run_s2, proj.md, proj.root, list(proj.cts))) == [ROW]
    over = RunPlan.overwrite_all(items)
    assert _rows(units_for_segmentation("cellpose_sam", over, proj.md, proj.root, list(proj.cts))) == [ROW]


def test_cellpose_sam_excluded_missing_and_no_zarr(proj):
    """B25 at function level: an excluded unit with missing segments is not run."""
    import shutil

    proj.edit("s2", "tcell")
    shutil.rmtree(proj.root / "images" / "s2" / "s2_tcell_segments.zarr")
    items = _seg_items(proj)
    plan = RunPlan.skip_existing(items)  # missing → RUN: segments would be created
    units = units_for_segmentation("cellpose_sam", plan, proj.md, proj.root, list(proj.cts))
    assert _keys(units) == [("s2", "tcell")]
    excl = apply_skip(plan, units, "cellpose_sam")
    assert excl.action("s2", "tcell") is Action.SKIP
    assert units_for_segmentation("cellpose_sam", excl, proj.md, proj.root, list(proj.cts)) == []
    shutil.rmtree(proj.root / "images" / "s2" / "s2.zarr")  # no raw zarr: the unit is skipped
    assert units_for_segmentation("cellpose_sam", plan, proj.md, proj.root, list(proj.cts)) == []


def test_sam_unit_rewrites_mirror(tmp_path):
    from behav3d.preprocessing.segmentation.segment_journal import journal_path, new_journal, write_journal

    out = _labels(tmp_path / "s_tcell_segments.zarr")
    shape = (T,) + ZYX
    assert sam_unit_rewrites(tmp_path / "missing.zarr", shape, False, None, True, None) is True
    assert sam_unit_rewrites(out, (T, 4, 8, 9), False, None, True, None) is True       # mis-shaped
    assert sam_unit_rewrites(out, shape, True, None, False, None) is True              # overwrite
    assert sam_unit_rewrites(out, shape, False, None, True, None) is True              # journal-less RUN
    write_journal(journal_path(out), new_journal("fp", shape, done=[0, 1]))
    assert sam_unit_rewrites(out, shape, False, None, True, "fp") is False             # resume
    assert sam_unit_rewrites(out, shape, False, (0, 2), True, "fp") is False
    assert sam_unit_rewrites(out, shape, False, None, True, "other") is False          # backend refuses
    assert sam_unit_rewrites(out, shape, False, None, False, "fp") is True             # no resume
    assert sam_unit_rewrites(out, shape, True, (0, 2), False, "fp") is True            # sub-range overwrite
    f32 = _labels(tmp_path / "f.zarr", dtype="float32")
    assert sam_unit_rewrites(f32, shape, False, None, True, None) is True              # wrong dtype


def test_cellpose_v3_rules(proj):
    """Cellpose v3 deletes and recreates on any non-Skip action (B8)."""
    import shutil

    proj.edit("s2", "tcell")
    items = _seg_items(proj, ["tcell"])
    run = RunPlan.custom(items, {("s2", "tcell"): Action.RUN})
    assert _rows(units_for_segmentation("cellpose", run, proj.md, proj.root, ["tcell"])) == [ROW]
    skip = RunPlan.skip_existing(items)
    assert units_for_segmentation("cellpose", skip, proj.md, proj.root, ["tcell"]) == []
    shutil.rmtree(proj.root / "images" / "s2" / "s2_tcell_segments.zarr")
    excl = RunPlan.overwrite_all(_seg_items(proj, ["tcell"])).excluding({("s2", "tcell")})
    assert units_for_segmentation("cellpose", excl, proj.md, proj.root, ["tcell"]) == []
    assert _keys(units_for_segmentation("cellpose_v3", None, proj.md, proj.root, ["tcell"])) == [("s2", "tcell")]


def test_unknown_method_raises(proj):
    with pytest.raises(ValueError):
        units_for_segmentation("otsu", None, proj.md, proj.root, ["tcell"])


# ─────────────────────────────────────────────────────────────────────────────
# Tracking (D21 rows 2-4, R-29 / K-29)
# ─────────────────────────────────────────────────────────────────────────────
def test_tracking_overwrite_skip_and_resume(proj):
    for s in S3:
        proj.tracked(s, "tcell")
    proj.edit("s2", "tcell")
    items = scan_tracking_items(proj.md, proj.root, ["tcell"])
    units = units_for_tracking("cell_type", RunPlan.overwrite_all(items), proj.md, proj.root, ["tcell"])
    assert _rows(units) == [ROW] and units[0].items == (("s2", "tcell"),)
    assert units_for_tracking("cell_type", RunPlan.skip_existing(items), proj.md, proj.root, ["tcell"]) == []
    # CSV-only missing: rebuilt from the zarr, the zarr is kept
    tracking_paths(proj.root, "s2", "tcell")[1].unlink()
    items = scan_tracking_items(proj.md, proj.root, ["tcell"])
    assert units_for_tracking("cell_type", RunPlan.skip_existing(items), proj.md, proj.root, ["tcell"]) == []
    # no plan: the overwrite flag decides
    assert units_for_tracking("cell_type", None, proj.md, proj.root, ["tcell"]) == []
    assert len(units_for_tracking("cell_type", None, proj.md, proj.root, ["tcell"], overwrite=True)) == 1


def test_tracking_short_zarr_is_replaced_unless_excluded(proj):
    proj.edit("s2", "tcell", t=3)  # segments have 5 timepoints: short
    items = scan_tracking_items(proj.md, proj.root, ["tcell"])
    plan = RunPlan.skip_existing(items)
    units = units_for_tracking("cell_type", plan, proj.md, proj.root, ["tcell"])
    assert _keys(units) == [("s2", "tcell")]
    skipped = apply_skip(plan, units, "tracking")
    assert skipped.action("s2", "tcell") is Action.SKIP and skipped.is_excluded(("s2", "tcell"))
    assert units_for_tracking("cell_type", skipped, proj.md, proj.root, ["tcell"]) == []


def _org_proj(tmp_path, t=T):
    p = Proj(tmp_path, cts=(("or", "or"), ("tumor", "or"), ("tcell", "im")))
    for s in S3:
        p.seg(s, "or")
        p.seg(s, "tumor")
        p.tracked(s, ALL_ORGANOIDS, t=t, in_md=False)
        all_organoids_paths(p.root, s, ["or", "tumor"])["combined_csv"].parent.mkdir(parents=True, exist_ok=True)
        all_organoids_paths(p.root, s, ["or", "tumor"])["combined_csv"].write_text("TrackID\n")
        for ct in ("or", "tumor"):
            p.tracked(s, ct, t=t)
    return p


def test_all_organoids_split_files(tmp_path):
    p = _org_proj(tmp_path)
    p.edit("s2", "or")
    orgs = ["or", "tumor"]
    items = scan_all_organoids_items(p.md, p.root, orgs)
    units = units_for_tracking("all_organoids", RunPlan.overwrite_all(items), p.md, p.root, orgs)
    assert _keys(units) == [("s2", "or")] and units[0].items == (("s2", ALL_ORGANOIDS),)
    assert format_row(units[0], tz=AMS).startswith("s2 · or tracked segments")
    skipped = apply_skip(RunPlan.overwrite_all(items), units, "all_organoids")
    assert skipped.action("s2", ALL_ORGANOIDS) is Action.SKIP
    assert units_for_tracking("all_organoids", RunPlan.skip_existing(items), p.md, p.root, orgs) == []


def test_all_organoids_only_types_with_segments(tmp_path):
    """B19: a split file of a type without segments is not replaced."""
    import shutil

    p = _org_proj(tmp_path)
    p.edit("s2", "tumor")
    shutil.rmtree(p.root / "images" / "s2" / "s2_tumor_segments.zarr")
    orgs = ["or", "tumor"]
    plan = RunPlan.overwrite_all(scan_all_organoids_items(p.md, p.root, orgs))
    assert units_for_tracking("all_organoids", plan, p.md, p.root, orgs) == []


def test_all_organoids_short_group_rerun(tmp_path):
    p = _org_proj(tmp_path, t=3)
    p.edit("s2", "or", t=3)
    orgs = ["or", "tumor"]
    plan = RunPlan.skip_existing(scan_all_organoids_items(p.md, p.root, orgs))
    assert _keys(units_for_tracking("all_organoids", plan, p.md, p.root, orgs)) == [("s2", "or")]
    excl = plan.excluding({("s2", ALL_ORGANOIDS)})
    assert units_for_tracking("all_organoids", excl, p.md, p.root, orgs) == []


def _mc_tracked(tmp_path):
    p = _mc_proj(tmp_path)
    for s in S3:
        for ct in p.cts:
            p.tracked(s, ct)
        p.tracked(s, "rg_merged")
    return p


def test_multicolor_tracking_channels_and_merged(tmp_path):
    p = _mc_tracked(tmp_path)
    p.edit("s2", "rg_merged")
    p.edit("s1", "rg_2_multicolor")
    chans = list(p.cts)
    items = scan_tracking_items(p.md, p.root, chans + ["rg_merged"])
    plan = RunPlan.overwrite_all(items)
    units = units_for_tracking("multicolor", plan, p.md, p.root, chans)
    assert _keys(units) == [("s1", "rg_2_multicolor"), ("s2", "rg_merged")]
    assert units[1].items == (("s2", "rg_merged"),)
    # everything complete, Skip & Resume: no merge, no unit
    assert units_for_tracking("multicolor", RunPlan.skip_existing(items), p.md, p.root, chans) == []
    # one channel partial: the merged file is rebuilt (B7)
    tracking_paths(p.root, "s2", "rg_1_multicolor")[0].joinpath("zarr.json").unlink(missing_ok=True)
    import shutil

    shutil.rmtree(tracking_paths(p.root, "s2", "rg_1_multicolor")[0])
    items = scan_tracking_items(p.md, p.root, chans + ["rg_merged"])
    assert _keys(units_for_tracking("multicolor", RunPlan.skip_existing(items), p.md, p.root, chans)) == \
        [("s2", "rg_merged")]
    # excluded merged: kept while the channel runs (B25)
    excl = apply_skip(RunPlan.skip_existing(items), units_for_tracking(
        "multicolor", RunPlan.skip_existing(items), p.md, p.root, chans), "multicolor")
    assert units_for_tracking("multicolor", excl, p.md, p.root, chans) == []


def test_unknown_tracking_kind_raises(proj):
    with pytest.raises(ValueError):
        units_for_tracking("btrack", None, proj.md, proj.root, ["tcell"])


# ─────────────────────────────────────────────────────────────────────────────
# Rebuild merged and import (D21 rows 5-6)
# ─────────────────────────────────────────────────────────────────────────────
def test_rebuild_merged_lists_every_sample(tmp_path):
    p = _mc_tracked(tmp_path)
    p.edit("s1", "rg_merged")
    p.edit("s2", "rg_merged")
    units = units_for_rebuild_merged(p.md, p.root, ["rg"])
    assert _keys(units) == [("s1", "rg_merged"), ("s2", "rg_merged")]
    assert [u.items for u in units] == [(("s1", "rg_merged"),), (("s2", "rg_merged"),)]
    plan = RunPlan.custom([], {})
    skipped = apply_skip(plan, units[:1], "rebuild_merged")
    assert skipped.action("s1", "rg_merged") is Action.SKIP and skipped.action("s2", "rg_merged") is Action.RUN
    assert _keys(units_for_rebuild_merged(p.md, p.root, ["rg_merged"])) == _keys(units)


def test_import_target_and_merged_stale(tmp_path):
    p = _mc_tracked(tmp_path)
    p.edit("s2", "rg_1_multicolor")
    p.edit("s2", "rg_merged")
    units = units_for_import(("s2", "rg_1_multicolor"), p.md, p.root)
    assert _keys(units) == [("s2", "rg_1_multicolor"), ("s2", "rg_merged")]
    assert all(u.items == (("s2", "rg_1_multicolor"),) for u in units)
    # process all: one call for every sample
    units = units_for_import([("s1", "rg_1_multicolor"), ("s2", "rg_1_multicolor")], p.md, p.root)
    assert _keys(units) == [("s2", "rg_1_multicolor"), ("s2", "rg_merged")]
    # nothing edited on s1
    assert units_for_import(("s1", "rg_1_multicolor"), p.md, p.root) == []
    # an explicit destination
    other = _labels(tmp_path / "dest.zarr")
    assert units_for_import(("s1", "rg_1_multicolor", other), p.md, p.root) == []
    record_save(other, [0], now=WHEN)
    assert [u.tracked_path for u in units_for_import(("s1", "rg_1_multicolor", other), p.md, p.root)] == [other]


def test_import_metadata_points_elsewhere(proj):
    custom = proj.root / "elsewhere" / "s2_tcell_tracked.zarr"
    _labels(custom)
    record_save(custom, [2], now=WHEN)
    _set(proj.md, "s2", "im_tcell_tracks_image_path", custom)
    units = units_for_import(("s2", "tcell"), proj.md, proj.root)
    assert [u.tracked_path for u in units] == [custom]


def test_import_unsaved(proj):
    z = proj.tracked("s2", "tcell")
    units = units_for_import(("s2", "tcell"), proj.md, proj.root, unsaved=("s2", "tcell", z))
    assert [u.unsaved for u in units] == [True]


# ─────────────────────────────────────────────────────────────────────────────
# Queue (R-30 / K-30) and "edited after"
# ─────────────────────────────────────────────────────────────────────────────
def test_queue_units_aggregate_with_step_names(proj):
    for s in S3:
        proj.tracked(s, "tcell")
    proj.edit("s2", "tcell")
    seg = units_for_segmentation("apoc", RunPlan.overwrite_all(_seg_items(proj)), proj.md, proj.root,
                                 list(proj.cts))
    trk = units_for_tracking("cell_type", RunPlan.overwrite_all(scan_tracking_items(proj.md, proj.root, ["tcell"])),
                             proj.md, proj.root, ["tcell"])
    rows = queue_units([("APOC segmentation", seg), ("Tracking", trk)])
    assert len(rows) == 1 and rows[0].steps == ("APOC segmentation", "Tracking")
    assert format_row(rows[0], tz=AMS) == ROW + " · APOC segmentation, Tracking"
    assert queue_units({"APOC segmentation": seg, "Tracking": trk}) == rows
    assert queue_units([("A", []), ("B", [])]) == []


def test_queue_skip_in_every_step_incl_cascade(proj):
    """K-30 cascade case at function level: Pixel Classifier + tcell and tumor tracking,
    s2 tcell edited, Skip → s2 skipped in all three steps, no forced overwrite."""
    from behav3d.core.run_plan import cascade_plans

    for s in S3:
        for ct in proj.cts:
            proj.tracked(s, ct)
    proj.edit("s2", "tcell")
    pc = RunPlan.overwrite_all(scan_pixelclassifier_items(proj.md, proj.root, list(proj.cts)))
    tc = RunPlan.overwrite_all(scan_tracking_items(proj.md, proj.root, ["tcell"]))
    tu = RunPlan.skip_existing(scan_tracking_items(proj.md, proj.root, ["tumor"]))
    rows = queue_units([
        ("Pixel Classifier segmentation", units_for_segmentation("pixel_classifier", pc, proj.md, proj.root,
                                                                 list(proj.cts))),
        ("Tracking tcell", units_for_tracking("cell_type", tc, proj.md, proj.root, ["tcell"])),
        ("Tracking tumor", units_for_tracking("cell_type", tu, proj.md, proj.root, ["tumor"])),
    ])
    assert len(rows) == 1 and rows[0].steps == ("Pixel Classifier segmentation", "Tracking tcell")
    plans = [apply_skip(pc, rows, "pixel_classifier"), apply_skip(tc, rows, "tracking"),
             apply_skip(tu, rows, "tracking")]
    out, notes = cascade_plans(plans)
    assert [pl.action("s2", ct) for pl, ct in zip(out, (ALL_CELL_TYPES, "tcell", "tumor"))] == [Action.SKIP] * 3
    assert out[2].action("s1", "tumor") is Action.OVERWRITE  # s1 re-segmented: its tracking goes stale
    assert not any("s2" in n for n in notes)


def test_queue_skip_apoc_and_tracking(proj):
    for s in S3:
        proj.tracked(s, "tcell")
    proj.edit("s2", "tcell")
    seg_plan = RunPlan.overwrite_all(_seg_items(proj))
    trk_plan = RunPlan.overwrite_all(scan_tracking_items(proj.md, proj.root, ["tcell"]))
    rows = queue_units([
        ("APOC segmentation", units_for_segmentation("apoc", seg_plan, proj.md, proj.root, list(proj.cts))),
        ("Tracking", units_for_tracking("cell_type", trk_plan, proj.md, proj.root, ["tcell"])),
    ])
    a, b = apply_skip(seg_plan, rows, "apoc"), apply_skip(trk_plan, rows, "tracking")
    assert a.action("s2", "tcell") is Action.SKIP and a.action("s2", "tumor") is Action.OVERWRITE
    assert b.action("s2", "tcell") is Action.SKIP and b.action("s1", "tcell") is Action.OVERWRITE


def test_apply_skip_defaults_and_requires_a_plan(proj):
    z = proj.tracked("s2", "tcell")
    unit = EditedUnit("s2", "tcell", z, None, (), True)
    plan = RunPlan.custom(_seg_items(proj), {})
    assert apply_skip(plan, [unit], "apoc").is_excluded(("s2", "tcell"))
    pc = RunPlan.custom(scan_pixelclassifier_items(proj.md, proj.root, list(proj.cts)), {})
    assert apply_skip(pc, [unit], "pixel_classifier").action("s2", ALL_CELL_TYPES) is Action.SKIP
    org = RunPlan.custom([], {})
    assert apply_skip(org, [unit], "all_organoids").action("s2", ALL_ORGANOIDS) is Action.SKIP
    with pytest.raises(ValueError):
        apply_skip(None, [unit], "apoc")


def test_edited_after(tmp_path):
    z = _labels(tmp_path / "t.zarr")
    unit = EditedUnit("s1", "tcell", z, None, ())
    t0 = datetime.now(timezone.utc)
    assert edited_after(unit, t0) is False  # no record
    record_save(z, [1], now=t0 - timedelta(minutes=5))
    assert edited_after(unit, t0) is False
    record_save(z, [2], now=t0 + timedelta(seconds=1))
    assert edited_after(unit, t0) is True
    assert edited_after(unit, t0.timestamp()) is True
    assert edited_after(unit, (t0 + timedelta(minutes=5)).astimezone().replace(tzinfo=None)) is False
    mark_segments_replaced(z, now=t0 + timedelta(hours=1))  # a mark is not an edit
    assert edited_after(unit, t0 + timedelta(minutes=5)) is False
    zarr.open(str(z), mode="r+").attrs[RECORD_KEY] = "{not json"
    assert edited_after(unit, t0 - timedelta(hours=1)) is True
    assert edited_after(unit, datetime.now(timezone.utc) + timedelta(hours=1)) is False


def test_edited_unit_is_hashable_and_unreadable_is_a_singleton(tmp_path):
    import copy

    z = _labels(tmp_path / "t.zarr")
    u = EditedUnit("s2", "tcell", z, record_save(z, [1], now=WHEN), ())
    assert len({u, u}) == 1 and u.key == ("s2", "tcell")
    assert copy.deepcopy(UNREADABLE) is UNREADABLE and copy.copy(UNREADABLE) is UNREADABLE
    assert repr(UNREADABLE) == "UNREADABLE" and bool(UNREADABLE)
