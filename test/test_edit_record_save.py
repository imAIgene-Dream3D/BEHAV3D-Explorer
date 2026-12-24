"""Edit record written on every Segment-editor save (spec R-27, D20) and the
``VisualizationTab`` editor API for runs (build-plan interface 11).

Synthetic tracked zarrs only (``_live_preview_synth``), written under ``tmp_path``.
"""
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import _live_preview_synth as syn

LAYER = f"s1 {syn.NDASH} tcell tracked segments"
LOG_LINE = "⚠ Edits saved, but the edit record could not be written"


def _frame(v, zyx=(4, 8, 8)):
    f = np.zeros(zyx, np.uint16)
    f[0, 0, 0] = v
    f[1:3, 1:3, 1:3] = 7
    return f


def _op(frames):
    from behav3d.editing.tracked_segments import OpResult

    return OpResult(name="synthetic edit", new_frames={int(t): _frame(v) for t, v in frames.items()},
                    affected_labels=[7])


def _tracked(tmp_path, T=5):
    loader = syn.project(tmp_path / "p", samples=("s1",), T=T)
    zpath = syn.make_tracked(loader.output_dir, "s1", "tcell", T=T, md=loader.metadata)
    return loader, zpath


def _fail_record(monkeypatch):
    from behav3d.core import manual_edits
    from behav3d.editing import edit_buffer

    def boom(*a, **k):
        raise manual_edits.RecordNotWritable("synthetic write failure")

    monkeypatch.setattr(manual_edits, "record_save", boom)
    monkeypatch.setattr(edit_buffer, "record_save", boom)


# ─────────────────────────────────────────────────────────────────────────────
# EditBuffer.save
# ─────────────────────────────────────────────────────────────────────────────
def test_save_adds_to_record_cumulatively(tmp_path):
    from behav3d.core.manual_edits import mark_segments_replaced, read_record
    from behav3d.editing.edit_buffer import EditBuffer

    _, zpath = _tracked(tmp_path)
    buf = EditBuffer(zpath)
    assert buf.save() == (0, None) and read_record(zpath) is None, "nothing to save, no record"

    buf.commit(_op({1: 11, 3: 13}))
    assert buf.save()[0] == 2
    rec = read_record(zpath)
    assert rec.frames == [1, 3] and rec.saves == 1 and buf.last_record_error is None
    when = datetime.fromisoformat(rec.last_saved)
    assert when.tzinfo is not None and abs((datetime.now(timezone.utc) - when).total_seconds()) < 5

    mark_segments_replaced(zpath)
    assert read_record(zpath).segments_replaced_at is not None
    buf.commit(_op({0: 20, 3: 23}))
    buf.save()
    rec = read_record(zpath)
    assert rec.frames == [0, 1, 3], "frames are added to, not replaced"
    assert rec.saves == 2 and rec.segments_replaced_at is None, "a new save clears the mark"
    assert int(syn.read_frame(zpath, 3)[0, 0, 0]) == 23


def test_record_failure_keeps_frames(tmp_path, monkeypatch):
    from behav3d.core.manual_edits import read_record
    from behav3d.editing.edit_buffer import EditBuffer

    _, zpath = _tracked(tmp_path)
    buf = EditBuffer(zpath)
    with monkeypatch.context() as m:
        _fail_record(m)
        buf.commit(_op({2: 42}))
        assert buf.save()[0] == 1
    assert int(syn.read_frame(zpath, 2)[0, 0, 0]) == 42, "the frame is saved anyway"
    assert not buf.is_dirty()
    assert "synthetic write failure" in buf.last_record_error
    assert read_record(zpath) is None

    buf.commit(_op({4: 44}))
    buf.save()
    assert buf.last_record_error is None, "reset on the next save"
    assert read_record(zpath).frames == [4]


def test_record_written_before_csv(tmp_path, monkeypatch):
    """A failing CSV rewrite still leaves the saved frames recorded."""
    from behav3d.core.manual_edits import read_record
    from behav3d.editing import edit_buffer

    _, zpath = _tracked(tmp_path)
    buf = edit_buffer.EditBuffer(zpath, csv_path=tmp_path / "tracks.csv")

    def csv_boom(**k):
        raise RuntimeError("synthetic csv failure")

    monkeypatch.setattr(edit_buffer, "convert_tracked_image_to_csv", csv_boom)
    buf.commit(_op({1: 5}))
    with pytest.raises(RuntimeError):
        buf.save()
    assert read_record(zpath).frames == [1]


# ─────────────────────────────────────────────────────────────────────────────
# Segment editor log line (both save paths) and the Visualization relay
# ─────────────────────────────────────────────────────────────────────────────
def _editor(loader, viewer, zpath):
    from behav3d.io.formats.zarr import load_zarr
    from behav3d.napari._segment_editor import TrackedSegmentEditor

    if LAYER in viewer.layers:
        viewer.layers.remove(LAYER)
    viewer.add_labels(load_zarr(zpath), name=LAYER)
    return TrackedSegmentEditor(viewer, loader, LAYER)


def _answer_exit(monkeypatch, label):
    from qtpy.QtWidgets import QMessageBox

    def fake_exec(self, *a, **k):
        for b in self.buttons():
            if b.text().replace("&", "") == label:
                b.click()
                return 0
        raise AssertionError(label)

    monkeypatch.setattr(QMessageBox, "exec_", fake_exec, raising=False)
    monkeypatch.setattr(QMessageBox, "exec", fake_exec, raising=False)


def test_editor_logs_record_failure_on_both_paths(tmp_path, monkeypatch):
    from napari.components import ViewerModel

    from behav3d.napari._visualization import VisualizationTab

    syn.qapp()
    syn.guard_modals(monkeypatch)
    loader, zpath = _tracked(tmp_path)
    viewer = ViewerModel()
    ed = _editor(loader, viewer, zpath)

    ed._on_save()  # clean: no record line
    assert LOG_LINE not in ed.log.toPlainText()
    ed.buffer.commit(_op({1: 9}))
    ed._on_save()
    assert LOG_LINE not in ed.log.toPlainText(), "record written: no warning"

    _fail_record(monkeypatch)
    ed.buffer.commit(_op({1: 31}))
    ed._on_save()
    text = ed.log.toPlainText()
    assert LOG_LINE in text and "the overwrite warning will not know about these edits" in text
    assert "(synthetic write failure)" in text
    assert int(syn.read_frame(zpath, 1)[0, 0, 0]) == 31

    viz = VisualizationTab(viewer, loader)
    viz._editor = ed
    monkeypatch.setattr(viz, "_on_load_dataset", lambda *a, **k: None)
    viz_log = []
    monkeypatch.setattr(viz, "_log", viz_log.append)
    ed.buffer.commit(_op({2: 41}))
    ed.log.clear()
    _answer_exit(monkeypatch, "Save and close")
    assert viz._close_editor(prompt=True) is True
    assert LOG_LINE in ed.log.toPlainText(), "Save and close logs the line in the editor"
    assert any(LOG_LINE in m for m in viz_log), "and the Visualization log repeats it"
    assert int(syn.read_frame(zpath, 2)[0, 0, 0]) == 41


def test_discard_and_close_logs_nothing(tmp_path, monkeypatch):
    from napari.components import ViewerModel

    syn.qapp()
    syn.guard_modals(monkeypatch)
    loader, zpath = _tracked(tmp_path)
    ed = _editor(loader, ViewerModel(), zpath)
    _fail_record(monkeypatch)
    ed.buffer.commit(_op({1: 5}))
    _answer_exit(monkeypatch, "Discard and close")
    assert ed.request_exit() is True
    assert LOG_LINE not in ed.log.toPlainText() and ed.exit_record_note is None


# ─────────────────────────────────────────────────────────────────────────────
# VisualizationTab editor API (interface 11)
# ─────────────────────────────────────────────────────────────────────────────
def _viz_with_editor(tmp_path, monkeypatch):
    from napari.components import ViewerModel

    from behav3d.napari._visualization import VisualizationTab

    syn.qapp()
    syn.guard_modals(monkeypatch)
    loader, zpath = _tracked(tmp_path)
    viewer = ViewerModel()
    ed = _editor(loader, viewer, zpath)
    viz = VisualizationTab(viewer, loader)
    viz._editor = ed
    reloads = []
    monkeypatch.setattr(viz, "_on_load_dataset", lambda *a, **k: reloads.append(1))
    return viz, ed, zpath, reloads


def test_no_editor(tmp_path, monkeypatch):
    from napari.components import ViewerModel

    from behav3d.napari._visualization import VisualizationTab

    syn.qapp()
    loader, _ = _tracked(tmp_path)
    viz = VisualizationTab(ViewerModel(), loader)
    assert viz.editor_unsaved_state() == set()
    assert viz.editor_unsaved_unit() is None
    assert viz.save_editor_edits() is True
    assert viz.close_editor_for_run() is True


def test_unsaved_state_and_unit(tmp_path, monkeypatch):
    viz, ed, zpath, _ = _viz_with_editor(tmp_path, monkeypatch)
    assert viz.editor_unsaved_state() == set() and viz.editor_unsaved_unit() is None
    ed.buffer.commit(_op({1: 3}))
    assert viz.editor_unsaved_state() == {"dirty"}
    sample, ct, path = viz.editor_unsaved_unit()
    assert (sample, ct) == ("s1", "tcell") and path.resolve() == zpath.resolve()
    ed._edit_thread = SimpleNamespace(isRunning=lambda: True, wait=lambda *a: True, quit=lambda: None)
    assert viz.editor_unsaved_state() == {"dirty", "in_progress"}
    ed._edit_thread = None


def test_save_editor_edits_waits_for_edit_in_progress(tmp_path, monkeypatch):
    from behav3d.core.manual_edits import read_record

    viz, ed, zpath, _ = _viz_with_editor(tmp_path, monkeypatch)
    running = [True]

    def wait(*a):  # the edit finishes (and commits) once it is waited for
        if running[0]:
            ed.buffer.commit(_op({2: 77}))
        running[0] = False
        return True

    ed._edit_thread = SimpleNamespace(isRunning=lambda: running[0], wait=wait, quit=lambda: None)
    assert viz.save_editor_edits() is True
    assert int(syn.read_frame(zpath, 2)[0, 0, 0]) == 77, "the in-progress edit is saved"
    assert read_record(zpath).frames == [2]
    assert viz._editor is ed, "the editor stays open"
    ed._edit_thread = None


def test_save_editor_edits_reports_failure(tmp_path, monkeypatch):
    viz, ed, _, _ = _viz_with_editor(tmp_path, monkeypatch)
    ed.buffer.commit(_op({1: 3}))

    def broken(*a, **k):
        raise OSError("synthetic disk full")

    monkeypatch.setattr(ed.buffer, "save", broken)
    assert viz.save_editor_edits() is False
    assert ed.buffer.is_dirty()


def test_close_editor_for_run(tmp_path, monkeypatch):
    viz, ed, _, reloads = _viz_with_editor(tmp_path, monkeypatch)
    ed.buffer.commit(_op({1: 3}))
    assert viz.close_editor_for_run() is False, "dirty: refused"
    assert viz._editor is ed and ed.buffer.is_dirty()

    ed.buffer.discard()
    ed._edit_thread = SimpleNamespace(isRunning=lambda: True, wait=lambda *a: True, quit=lambda: None)
    assert viz.close_editor_for_run() is False, "edit in progress: refused"
    ed._edit_thread = None

    viz.edit_toggle_btn.blockSignals(True)
    viz.edit_toggle_btn.setChecked(True)
    viz.edit_toggle_btn.blockSignals(False)
    assert viz.close_editor_for_run() is True
    assert viz._editor is None and not reloads, "closed without reloading the viewer"
    assert not viz.edit_toggle_btn.isChecked()
    syn.pump(50)
    ed.btn_save.click()  # the closed editor's buttons must not raise
