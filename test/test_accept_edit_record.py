"""Acceptance check for the edit record written on every Segment-editor save (spec R-27, D20).

A real ``TrackedSegmentEditor`` on a synthetic tracked zarr (T=5) in a ``ViewerModel``; edits go
through ``buffer.commit(OpResult(...))`` as the editor's own tools do. "Save and run" is driven
through a ``LiveRunSession`` directly (no page run, B12) with a real ``VisualizationTab`` holding the
editor. The failure case patches ``record_save`` (and ``RecordNotWritable``, interface 7), so the
editor must route the attribute write through it. Record fields follow assumption 2 (``frames``, ``saves``, ``last_saved``,
``segments_replaced_at``). New modules are imported inside the test.
"""
import getpass
import json
import socket
from datetime import datetime, timezone

import numpy as np

import _live_preview_synth as syn

LAYER = f"s1 {syn.NDASH} tcell tracked segments"
LOG_LINE = "edit record could not be written"


def _frame(v, zyx=(4, 8, 8)):
    f = np.zeros(zyx, np.uint16)
    f[0, 0, 0] = v
    f[1:3, 1:3, 1:3] = 7
    return f


def _edit(editor, t, v):
    from behav3d.editing.tracked_segments import OpResult

    editor.buffer.commit(OpResult(name="synthetic edit", new_frames={int(t): _frame(v)}, affected_labels=[7]))


def _editor(loader, viewer, zpath):
    from behav3d.io.formats.zarr import load_zarr
    from behav3d.napari._segment_editor import TrackedSegmentEditor

    if LAYER in viewer.layers:
        viewer.layers.remove(LAYER)
    viewer.add_labels(load_zarr(zpath), name=LAYER)
    return TrackedSegmentEditor(viewer, loader, LAYER)


def _click_in_exec(monkeypatch, label):
    from qtpy.QtWidgets import QMessageBox

    def fake_exec(self, *a, **k):
        for b in self.buttons():
            if b.text().replace("&", "") == label:
                b.click()
                return 0
        raise AssertionError(f"no button {label!r} in {[b.text() for b in self.buttons()]}")

    monkeypatch.setattr(QMessageBox, "exec_", fake_exec, raising=False)
    monkeypatch.setattr(QMessageBox, "exec", fake_exec, raising=False)


def _record(zpath):
    from behav3d.core.manual_edits import read_record

    return read_record(zpath)


def _stored(zpath):
    raw = syn.raw_record(zpath)
    if isinstance(raw, str):
        raw = json.loads(raw)
    return raw


def _attrs_json(path):
    import zarr

    return json.dumps(dict(zarr.open(str(path), mode="r").attrs), sort_keys=True, default=str)


def _patch_record_failure(monkeypatch):
    import importlib

    from behav3d.core import manual_edits

    def boom(*a, **k):
        raise getattr(manual_edits, "RecordNotWritable", OSError)("synthetic write failure")

    monkeypatch.setattr(manual_edits, "record_save", boom)
    for mod in ("behav3d.editing.edit_buffer", "behav3d.napari._segment_editor"):
        m = importlib.import_module(mod)
        if hasattr(m, "record_save"):
            monkeypatch.setattr(m, "record_save", boom)


def test_k27_edit_record(tmp_path, monkeypatch):
    """K-27 · R-27 (A-6): edit 1 and 3 + Save, edit 3 + "Save and close" → record frames [1, 3],
    saves 2, last save within 5 s, no user or host name; segments attributes unchanged; "Save and
    run" (session) updates it; a failing record write keeps the frames and logs "edit record could
    not be written" on both save paths (``.zarr.zip`` editing is out of scope: user decision
    2026-12-22). Fails on a record in the wrong zarr or on a replaced (not added-to) frames list."""
    from napari.components import ViewerModel

    from behav3d.core.manual_edits import RECORD_KEY  # noqa: F401  (import first)

    syn.qapp()
    syn.guard_modals(monkeypatch)
    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    loader = syn.project(tmp_path / "p", samples=("s1",), T=5)
    zpath = syn.make_tracked(loader.output_dir, "s1", "tcell", T=5, md=loader.metadata)
    seg = syn.make_segments(loader.output_dir, "s1", "tcell", T=5, md=loader.metadata)
    seg_attrs0 = _attrs_json(seg)
    viewer = ViewerModel()

    # ── Save button, then "Save and close" ──────────────────────────────────
    ed = _editor(loader, viewer, zpath)
    _edit(ed, 1, 11)
    _edit(ed, 3, 13)
    ed._on_save()
    rec = _record(zpath)
    check(syn.rec_field(rec, "frames") == [1, 3], f"after Save: frames {syn.rec_field(rec, 'frames')}")
    check(syn.rec_field(rec, "saves") == 1, f"after Save: saves {syn.rec_field(rec, 'saves')}")
    _edit(ed, 3, 23)
    _click_in_exec(monkeypatch, "Save and close")
    check(ed.request_exit() is True, "Save and close returns True")
    rec = _record(zpath)
    check(syn.rec_field(rec, "frames") == [1, 3], f"after Save and close: frames {syn.rec_field(rec, 'frames')}")
    check(syn.rec_field(rec, "saves") == 2, f"after Save and close: saves {syn.rec_field(rec, 'saves')}")
    last = syn.rec_field(rec, "last_saved")
    try:
        when = datetime.fromisoformat(str(last))
        check(when.tzinfo is not None, f"last_saved {last!r} has no UTC offset")
        check(abs((datetime.now(timezone.utc) - when).total_seconds()) <= 5, f"last_saved {last!r} not within 5 s")
    except (TypeError, ValueError):
        failures.append(f"last_saved {last!r} is not ISO 8601")
    stored = _stored(zpath)
    check(isinstance(stored, dict) and stored.get("frames") == [1, 3], f"stored record {stored!r}")
    text = json.dumps(stored, default=str)
    for secret in {getpass.getuser(), socket.gethostname(), socket.gethostname().split(".")[0]}:
        if secret and len(secret) >= 3:
            check(secret not in text, "the record must not contain the OS user or host name")
    check(_attrs_json(seg) == seg_attrs0, "the segments zarr's attributes must not change")
    check(np.asarray(syn.read_frame(zpath, 3))[0, 0, 0] == 23, "frame 3 saved by Save and close")

    # ── "Save and run" through a LiveRunSession with the real VisualizationTab ──
    try:
        from behav3d.napari._visualization import VisualizationTab

        answers = syn.patch_answers(monkeypatch, manual="overwrite", unsaved="save")
        viz = VisualizationTab(viewer, loader)
        ed2 = _editor(loader, viewer, zpath)
        viz._editor = ed2
        _edit(ed2, 2, 12)
        tab = syn.seg_tab(monkeypatch, loader, viewer)
        page = syn.ready_page(tab, "apoc")
        from behav3d.core.run_plan import RunPlan, scan_segmentation_items

        session = syn.make_session(page, tab, viewer, viz_tab=viz)
        items = scan_segmentation_items(loader.metadata, loader.output_dir, ["tumor"])
        session.prepare(RunPlan.custom(items, {}), metadata=loader.metadata, out_dir=loader.output_dir,
                        cell_types=["tumor"])
        check(len(answers.unsaved) == 1, f"the unsaved-work dialog is asked once ({len(answers.unsaved)})")
        rec = _record(zpath)
        check(syn.rec_field(rec, "frames") == [1, 2, 3], f"after Save and run: frames {syn.rec_field(rec, 'frames')}")
        check(syn.rec_field(rec, "saves") == 3, f"after Save and run: saves {syn.rec_field(rec, 'saves')}")
        try:
            session.finish(None)
        except Exception:
            pass
    except Exception as e:  # noqa: BLE001
        failures.append(f"Save and run: {type(e).__name__}: {e}")

    # ── record write fails: frames still saved, log line, on both paths ──────
    try:
        z2 = syn.make_tracked(loader.output_dir, "s1", "tcell", T=5, md=loader.metadata)
        _patch_record_failure(monkeypatch)
        ed3 = _editor(loader, viewer, z2)
        _edit(ed3, 1, 31)
        ed3._on_save()
        check(np.asarray(syn.read_frame(z2, 1))[0, 0, 0] == 31, "Save: frame 1 on disk equals the edit")
        check(LOG_LINE in ed3.log.toPlainText(), f"Save: editor log lacks {LOG_LINE!r}")
        check(getattr(ed3.buffer, "last_record_error", None), "EditBuffer.last_record_error is set")
        _edit(ed3, 1, 41)
        ed3.log.clear()
        _click_in_exec(monkeypatch, "Save and close")
        ed3.request_exit()
        check(np.asarray(syn.read_frame(z2, 1))[0, 0, 0] == 41, "Save and close: frame 1 on disk equals the edit")
        check(LOG_LINE in ed3.log.toPlainText(), f"Save and close: editor log lacks {LOG_LINE!r}")
    except Exception as e:  # noqa: BLE001
        failures.append(f"write failure: {type(e).__name__}: {e}")
    monkeypatch.undo()
    syn.guard_modals(monkeypatch)

    assert not failures, "\n".join(failures)
