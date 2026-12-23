"""LiveRunSession (behav3d/napari/_seg_live_run.py, build-plan interface 9).

A fake page (a QWidget with a real ``RunControls``), a real ``ProgressBarRow``, a canvas-free
``ViewerModel`` and the stub run from ``test/_live_preview_synth.py``. Synthetic data only.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _live_preview_synth as syn

WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)
CTS = ["tumor", "tcell"]
DOT = " \u00b7 "


# ─────────────────────────────────────────────────────────────────────────────
# Fakes and helpers
# ─────────────────────────────────────────────────────────────────────────────
def _fake_page(loader, page_key="apoc"):
    from qtpy.QtWidgets import QPushButton, QWidget

    from behav3d.napari._run_controls import RunControls

    page = QWidget()
    page.metadata_loader = loader
    page.btn_run = QPushButton("Run", page)
    page.btn_other = QPushButton("Run tcell Segmentation", page)
    page.run_controls = RunControls(page_key, page.btn_run, other_run_buttons=(page.btn_other,), parent=page)
    return page


class FakeViz:
    """Stands in for VisualizationTab's Segment-editor interface (interface 11)."""

    def __init__(self, unit=None, state=(), close_ok=True, save_ok=True):
        self.unit = unit
        self.state = set(state)
        self.close_ok = close_ok
        self.save_ok = save_ok
        self.saves = 0
        self.closed = 0

    def editor_unsaved_state(self):
        return set(self.state)

    def editor_unsaved_unit(self):
        return self.unit if self.state else None

    def save_editor_edits(self):
        self.saves += 1
        if self.save_ok:
            self.state.clear()
        return self.save_ok

    def close_editor_for_run(self):
        if self.state or not self.close_ok:
            return False
        self.closed += 1
        return True


class Probe:
    """Counts the calls of an ``UnsavedProbe``'s callables."""

    def __init__(self, label="Pixel Classifier", unsaved=True, save_ok=True):
        self.label = label
        self.unsaved = unsaved
        self.save_ok = save_ok
        self.saves = 0
        self.ends = 0

    def probe(self):
        from behav3d.napari._seg_live_run import UnsavedProbe

        def save():
            self.saves += 1
            return self.save_ok

        def end():
            self.ends += 1
            self.unsaved = False

        return UnsavedProbe(self.label, lambda: self.unsaved, save, end)


def _env(tmp_path, monkeypatch, samples=("s1", "s2"), T=6, cell_types=syn.CELL_TYPES, page_key="apoc",
         manual="cancel", unsaved="cancel"):
    syn.qapp()
    from napari.components import ViewerModel

    from behav3d.napari._background_runner import ProgressBarRow

    loader = syn.project(tmp_path, samples=samples, T=T, cell_types=cell_types)
    shown = syn.guard_modals(monkeypatch)
    answers = syn.patch_answers(monkeypatch, manual=manual, unsaved=unsaved)
    page = _fake_page(loader, page_key)
    row = ProgressBarRow()
    viewer = ViewerModel()
    logs, msgs, stopped = [], [], []
    return SimpleNamespace(loader=loader, out=Path(loader.output_dir), md=loader.metadata, page=page, row=row,
                           viewer=viewer, logs=logs, msgs=msgs, stopped=stopped, shown=shown, answers=answers,
                           cts=[ct for ct, _p in cell_types])


def _session(env, method="APOC", page_key="apoc", interactive=True, live_preview=True, **kw):
    from behav3d.napari._seg_live_run import LiveRunSession

    cbs = {"on_message": env.msgs.append, "on_stopped": env.stopped.append}
    return LiveRunSession(env.page, method=method, page_key=page_key, viewer=env.viewer,
                          controls=env.page.run_controls, progress_row=env.row, log=env.logs.append,
                          interactive=interactive, live_preview=live_preview, extra_callbacks=cbs, **kw)


def _items(env, cts=None):
    from behav3d.core.run_plan import scan_segmentation_items

    return scan_segmentation_items(env.md, env.out, cts or env.cts)


def _prepare(session, env, plan=None, cts=None, **kw):
    from behav3d.core.run_plan import RunPlan

    if plan is None:
        plan = RunPlan.custom(_items(env, cts), {})
    return session.prepare(plan, metadata=env.md, out_dir=env.out, cell_types=cts or env.cts, **kw)


def _raw(env, s):
    return env.out / "images" / s / f"{s}.zarr"


def _full(row):
    return row.lbl.toolTip() or row.lbl.text()


def _edited(env, s="s2", ct="tcell", prefix="im", segments=True):
    """An edited tracked zarr for (s, ct), plus complete segments for every unit."""
    if segments:
        for smp in env.md["sample_name"]:
            for c, p in syn.CELL_TYPES:
                syn.make_segments(env.out, smp, c, T=6, md=env.md, prefix=p)
    z = syn.make_tracked(env.out, s, ct, T=6, md=env.md, prefix=prefix)
    syn.record_edits(z, [1, 3], WHEN)
    return z


def _record(path):
    from behav3d.core.manual_edits import read_record

    return read_record(path)


@pytest.fixture
def drivers():
    made = []
    yield made
    for d in made:
        d.close()


# ─────────────────────────────────────────────────────────────────────────────
# prepare(): plan, manual-edit warning, unsaved work
# ─────────────────────────────────────────────────────────────────────────────
def test_prepare_without_plan_builds_custom_plan(tmp_path, monkeypatch):
    from behav3d.core.run_plan import Action

    env = _env(tmp_path, monkeypatch)
    s = _session(env)
    plan = s.prepare(None, metadata=env.md, out_dir=env.out, cell_types=env.cts)
    assert plan is not None and {it.key for it in plan.items} >= {("s1", "tumor"), ("s2", "tcell")}
    assert plan.action("s1", "tumor") is Action.RUN
    assert not env.answers.manual and not env.answers.unsaved, "nothing edited or unsaved: no dialog"
    s2 = _session(env)
    plan = s2.prepare(None, metadata=env.md, out_dir=env.out, cell_types=env.cts, run_params={"overwrite": True})
    assert plan.action("s2", "tcell") is Action.OVERWRITE


@pytest.mark.parametrize("answer", ["cancel", "skip", "overwrite"])
def test_manual_edit_warning_answers(tmp_path, monkeypatch, answer):
    from behav3d.core.run_plan import Action, RunPlan

    env = _env(tmp_path, monkeypatch, samples=("s1", "s2", "s3"), manual=answer)
    _edited(env)
    s = _session(env)
    plan = _prepare(s, env, RunPlan.overwrite_all(_items(env)))
    assert len(env.answers.manual) == 1
    call = env.answers.manual[0]
    assert call["kind"] == "segmentation"
    assert call["rows_text"] == ["s2 · tcell tracked segments · 2 frames edited · saved "
                                 + WHEN.astimezone().strftime("%Y-%m-%d %H:%M")]
    if answer == "cancel":
        assert plan is None
        assert not s.overwritten_units
    elif answer == "skip":
        assert plan.action("s2", "tcell") is Action.SKIP and plan.is_excluded(("s2", "tcell"))
        assert plan.action("s1", "tcell") is Action.OVERWRITE
        assert any("s2 · tcell" in m and "Skipping" in m for m in env.logs), env.logs
        assert [u.key for u in s.skipped_units] == [("s2", "tcell")]
    else:
        assert plan.action("s2", "tcell") is Action.OVERWRITE
        assert "Overwriting manual edits: s2 · tcell" in env.logs
        assert [u.key for u in s.overwritten_units] == [("s2", "tcell")]
    assert _record(env.out / "images/s2/s2_tcell_tracked.zarr").segments_replaced_at is None, "never at the click"


def test_skip_everything_leaves_nothing_to_run(tmp_path, monkeypatch):
    from behav3d.core.run_plan import RunPlan

    env = _env(tmp_path, monkeypatch, manual="skip")
    _edited(env, "s1", "tumor", "or")
    for s, ct, p in (("s1", "tcell", "im"), ("s2", "tumor", "or"), ("s2", "tcell", "im")):
        syn.record_edits(syn.make_tracked(env.out, s, ct, T=6, md=env.md, prefix=p), [0], WHEN)
    s = _session(env)
    assert _prepare(s, env, RunPlan.overwrite_all(_items(env))) is None
    assert "Nothing to run: all selected samples have manual edits" in env.logs


def test_manual_warning_comes_before_unsaved_question(tmp_path, monkeypatch):
    from behav3d.core.run_plan import RunPlan

    env = _env(tmp_path, monkeypatch)
    _edited(env)
    order = []
    env.answers.answers.manual = lambda call: order.append("manual") or "overwrite"
    env.answers.answers.unsaved = lambda call: order.append("unsaved") or "cancel"
    probe = Probe()
    s = _session(env, unsaved_probes=[probe.probe()])
    assert _prepare(s, env, RunPlan.overwrite_all(_items(env))) is None, "Cancel in the unsaved question"
    assert order == ["manual", "unsaved"]
    assert probe.saves == 0 and not s.overwritten_units


@pytest.mark.parametrize("live", [True, False])
def test_open_editor_unit_is_a_row_also_without_preview(tmp_path, monkeypatch, live):
    from behav3d.core.run_plan import RunPlan

    env = _env(tmp_path, monkeypatch, manual="overwrite", unsaved="no_preview")
    for smp in ("s1", "s2"):
        for c, p in syn.CELL_TYPES:
            syn.make_segments(env.out, smp, c, T=6, md=env.md, prefix=p)
    z = syn.make_tracked(env.out, "s2", "tcell", T=6, md=env.md, prefix="im")  # no record: unsaved only
    viz = FakeViz(unit=("s2", "tcell", z), state={"dirty"})
    s = _session(env, live_preview=live, viz_tab=viz)
    _prepare(s, env, RunPlan.overwrite_all(_items(env)))
    rows = sum((c["rows_text"] for c in env.answers.manual), [])
    assert "s2 · tcell tracked segments · unsaved edits" in rows, rows
    assert len(env.answers.unsaved) == (1 if live else 0), "the unsaved question only when the preview clears"


@pytest.mark.parametrize("answer", ["save", "no_preview", "cancel", "save_fails"])
def test_unsaved_work_question(tmp_path, monkeypatch, answer):
    env = _env(tmp_path, monkeypatch, unsaved="save" if answer == "save_fails" else answer)
    probe = Probe(save_ok=answer != "save_fails")
    viz = FakeViz(state={"dirty"}, unit=("s9", "tcell", tmp_path / "none.zarr"))
    s = _session(env, unsaved_probes=[probe.probe(), Probe(unsaved=False).probe()], viz_tab=viz)
    plan = _prepare(s, env)
    assert len(env.answers.unsaved) == 1
    call = env.answers.unsaved[0]
    assert call["method"] == "Pixel Classifier" and list(call["parts"]) == ["session", "editor"], call
    if answer == "save":
        assert plan is not None and s.live_preview
        assert (probe.saves, probe.ends, viz.saves) == (1, 1, 1)
    elif answer == "no_preview":
        assert plan is not None and not s.live_preview
        assert (probe.saves, viz.saves) == (0, 0)
    elif answer == "cancel":
        assert plan is None and (probe.saves, viz.saves) == (0, 0)
    else:
        assert plan is None, "a failed save runs nothing"
        assert probe.ends == 0
        assert [k for k, *_ in env.shown] == ["warning"]


def test_unsaved_parts_for_two_sessions(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, unsaved="cancel")
    a, b = Probe("Pixel Classifier"), Probe("APOC")
    s = _session(env, unsaved_probes=[a.probe(), b.probe()])
    _prepare(s, env)
    call = env.answers.unsaved[0]
    assert call["method"] == "APOC"
    assert list(call["parts"]) == ["ends your labeling sessions on the Pixel Classifier and APOC pages"]


def test_unknown_probe_state_counts_as_unsaved(tmp_path, monkeypatch):
    from behav3d.napari._seg_live_run import UnsavedProbe

    def broken():
        raise RuntimeError("synthetic")

    env = _env(tmp_path, monkeypatch, unsaved="cancel")
    s = _session(env, unsaved_probes=[UnsavedProbe("APOC", broken, lambda: True, lambda: None)])
    assert _prepare(s, env) is None and len(env.answers.unsaved) == 1


def test_queue_prepare_asks_nothing(tmp_path, monkeypatch):
    from behav3d.core.run_plan import RunPlan

    env = _env(tmp_path, monkeypatch, manual="cancel", unsaved="cancel")
    _edited(env)
    s = _session(env, interactive=False, unsaved_probes=[Probe().probe()], viz_tab=FakeViz(state={"dirty"}))
    plan = _prepare(s, env, RunPlan.overwrite_all(_items(env)))
    assert plan is not None
    assert not env.answers.manual and not env.answers.unsaved, "the queue decides (D23)"
    assert [u.key for u in s.overwritten_units] == [("s2", "tcell")], "marked when its sample starts"


# ─────────────────────────────────────────────────────────────────────────────
# Mark timing (B9, B27, B38)
# ─────────────────────────────────────────────────────────────────────────────
def test_mark_written_on_gui_thread_at_sample_start(tmp_path, monkeypatch, drivers):
    from behav3d.core.run_plan import RunPlan
    from behav3d.napari import _seg_live_run as mod

    env = _env(tmp_path, monkeypatch, manual="overwrite")
    z = _edited(env)
    threads = []
    orig = mod.mark_segments_replaced

    def spy(path, *a, **k):
        threads.append(threading.current_thread() is threading.main_thread())
        return orig(path, *a, **k)

    monkeypatch.setattr(mod, "mark_segments_replaced", spy)
    s = _session(env, live_preview=False)
    assert _prepare(s, env, RunPlan.overwrite_all(_items(env))) is not None
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=2, create=False))
    drv.done("s1", 0, write=False)
    syn.pump(50)
    assert _record(z).segments_replaced_at is None, "no mark before s2 starts"
    drv.start(drv.prepare_sample(env.out, "s2", _raw(env, "s2"), 6, index=1, n_samples=2, create=False))
    syn.pump(50)
    rec = _record(z)
    assert rec.segments_replaced_at and rec.frames == [1, 3], rec
    assert threads == [True], "written once, on the GUI thread"
    assert max(drv.hook_seconds) <= 0.005, f"hook {max(drv.hook_seconds) * 1000:.1f} ms"
    drv.start(drv.starts[("s2", None)])  # a repeated start marks nothing again
    syn.pump(20)
    assert threads == [True]
    s.finish(None)


def test_no_gui_thread_no_mark(tmp_path, monkeypatch, drivers):
    from qtpy.QtCore import QCoreApplication

    from behav3d.core.run_plan import RunPlan

    env = _env(tmp_path, monkeypatch, manual="overwrite")
    z = _edited(env)
    s = _session(env, live_preview=False)
    _prepare(s, env, RunPlan.overwrite_all(_items(env)))
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    st = drv.prepare_sample(env.out, "s2", _raw(env, "s2"), 6, create=False)
    with pytest.MonkeyPatch.context() as mp:  # no GUI thread from here on
        mp.setattr(QCoreApplication, "instance", staticmethod(lambda: None))
        assert drv.worker.call(s.events.sample_started, st, wait=False).wait(5)
        assert s.finish(None).value == "done"
    syn.pump(50)
    assert _record(z).segments_replaced_at is None, "never written without a GUI thread (B38)"


def test_mark_replaced_for_backends_without_events(tmp_path, monkeypatch):
    from behav3d.core.run_plan import RunPlan

    env = _env(tmp_path, monkeypatch, manual="overwrite")
    z = _edited(env)
    s = _session(env, method="Cellpose", page_key="cellpose", live_preview=True)
    assert not s.live_preview, "Cellpose v3 sends no events: never a preview"
    _prepare(s, env, RunPlan.overwrite_all(_items(env)))
    assert s.mark_replaced("s1") == 0
    assert s.mark_replaced("s2") == 1 and _record(z).segments_replaced_at
    assert s.mark_replaced("s2") == 0, "once"


# ─────────────────────────────────────────────────────────────────────────────
# First sample: clear or not (D6, D7)
# ─────────────────────────────────────────────────────────────────────────────
def _user_layers(viewer, n=3):
    for i in range(n):
        viewer.add_image(np.zeros((2, 4, 4)), name=f"user {i}")
    return [(lyr.name, id(lyr)) for lyr in viewer.layers]


def test_clear_at_first_sample_not_at_start(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch)
    _user_layers(env.viewer)
    viz = FakeViz()
    s = _session(env, viz_tab=viz)
    assert _prepare(s, env) is not None
    s.start()
    rc = env.page.run_controls
    assert rc.is_running() and rc.stop_button is env.page.btn_run
    assert not rc.follow_box.isHidden() and rc.follow_box.isChecked()
    assert len(env.viewer.layers) == 3, "nothing cleared at the click"
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=2))
    syn.pump(50)
    assert viz.closed == 1, "a clean editor is closed before the clear"
    assert len(env.viewer.layers) == 0
    from behav3d.napari._live_preview import cleared_message

    assert env.logs.count(cleared_message(3)) == 1
    assert _full(env.row) == "s1 (1/2) · segmenting first timepoint\u2026"
    assert env.row.bar.maximum() == 0, "busy bar before the first timepoint"
    drv.done("s1", 0)
    syn.wait_until(lambda: syn.preview_name("s1", "Ch0") in syn.layer_names(env.viewer), 5, "preview layers")
    assert s.finish(None).value == "done"
    assert not rc.is_busy() and rc.follow_box.isHidden()


@pytest.mark.parametrize("cause", ["session", "editor", "editor_refuses"])
def test_unsaved_work_after_click_keeps_layers(tmp_path, monkeypatch, drivers, cause):
    env = _env(tmp_path, monkeypatch)
    before = _user_layers(env.viewer)
    probe = Probe(unsaved=False)
    viz = FakeViz(close_ok=cause != "editor_refuses")
    s = _session(env, unsaved_probes=[probe.probe()], viz_tab=viz)
    assert _prepare(s, env) is not None and not env.answers.unsaved
    s.start()
    if cause == "session":
        probe.unsaved = True  # a labeling session started after the click
    elif cause == "editor":
        viz.state = {"in_progress"}
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=1))
    drv.done("s1", 0)
    syn.pump(100)
    assert [(lyr.name, id(lyr)) for lyr in env.viewer.layers] == before, "layers stay"
    text = "\n".join(env.logs)
    if cause == "editor_refuses":
        assert "no live preview: the Segment editor stays open" in text
    else:
        assert text.count("no live preview: unsaved work") == 1, env.logs
    full = _full(env.row)
    assert full.startswith("s1 (1/1) · 1/6 timepoints · no preview (see log) \u2014 "), full
    assert env.page.run_controls.follow_box.isHidden()
    assert not s.live_preview and not env.answers.unsaved, "no question once the run goes"
    drv.done("s1", 1)
    syn.pump(30)
    assert "no preview (see log)" in _full(env.row), "for the rest of the run"
    s.finish(None)


@pytest.mark.parametrize("case", ["unsaved", "in_use", "free"])
def test_queue_first_sample(tmp_path, monkeypatch, drivers, case):
    from behav3d.napari._live_preview import PREVIEW_KEY

    env = _env(tmp_path, monkeypatch)
    if case == "free":
        old = env.viewer.add_image(np.zeros((2, 4, 4)), name="old \u2013 Ch0")
        old.metadata[PREVIEW_KEY] = True
    else:
        env.viewer.add_image(np.zeros((2, 4, 4)), name="tracks")
    before = [(lyr.name, id(lyr)) for lyr in env.viewer.layers]
    probe = Probe(unsaved=case == "unsaved")
    s = _session(env, interactive=False, unsaved_probes=[probe.probe()])
    assert _prepare(s, env) is not None and not env.answers.unsaved
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=1))
    drv.done("s1", 0)
    syn.pump(100)
    text = "\n".join(env.logs)
    hint = "Live preview: Stop and Follow latest are on the APOC page (Segmentation tab)"
    if case == "free":
        syn.wait_until(lambda: syn.preview_name("s1", "Ch0") in syn.layer_names(env.viewer), 5, "preview")
        assert "old \u2013 Ch0" not in syn.layer_names(env.viewer)
        assert text.count(hint) == 1 and env.msgs == [hint]
    else:
        want = "no live preview: unsaved work" if case == "unsaved" else "no live preview: viewer in use"
        assert [(lyr.name, id(lyr)) for lyr in env.viewer.layers] == before
        assert text.count(want) == 1 and env.msgs == [want], (env.logs, env.msgs)
        assert probe.saves == 0
    s.finish(None)


# ─────────────────────────────────────────────────────────────────────────────
# Progress label and bar (D9, R-18)
# ─────────────────────────────────────────────────────────────────────────────
def test_progress_label_and_bar(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch)
    s = _session(env, live_preview=False)
    _prepare(s, env)
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=2))
    for t in range(3):
        drv.done("s1", t, write=False)
    syn.pump(50)
    assert _full(env.row).startswith("s1 (1/2) · 3/6 timepoints \u2014 25%"), _full(env.row)
    assert (env.row.bar.value(), env.row.bar.maximum()) == (3, 12)
    s.finish(None)


def test_progress_resumed_sample(tmp_path, monkeypatch, drivers):
    from behav3d.core.run_plan import RunPlan
    from behav3d.preprocessing.segmentation.segment_journal import journal_path, new_journal, write_journal

    env = _env(tmp_path, monkeypatch, samples=("s1",))
    for ct in env.cts:
        p = syn.segments_path(env.out, "s1", ct)
        syn.write_label_zarr(p, 6)
        write_journal(journal_path(p), new_journal("synthetic", (6, 4, 8, 8), "uint16", done=[0, 1]))
    s = _session(env, live_preview=False)
    _prepare(s, env, RunPlan.skip_existing(_items(env)))
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, done=(0, 1), create=False))
    syn.pump(30)
    assert _full(env.row) == "s1 (1/1) · 2/6 timepoints", "every done timepoint counts in the label"
    drv.done("s1", 2, write=False)
    syn.pump(50)
    assert _full(env.row).startswith("s1 (1/1) · 3/6 timepoints \u2014 25%"), _full(env.row)
    assert (env.row.bar.value(), env.row.bar.maximum()) == (1, 4), "the bar counts this run's work"
    s.finish(None)


def test_progress_cellpose_sam_passes(tmp_path, monkeypatch, drivers):
    from behav3d.core.run_plan import RunPlan

    cts = (("tcell", "im"), ("tumor", "ot"))
    env = _env(tmp_path, monkeypatch, cell_types=cts, page_key="cellpose_sam")
    s = _session(env, method="Cellpose-SAM", page_key="cellpose_sam", live_preview=False)
    _prepare(s, env, RunPlan.overwrite_all(_items(env)))
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=2, cell_type="tcell",
                                 ct_index=0, n_cell_types=2))
    for t in range(3):
        drv.done("s1", t, cell_type="tcell", write=False)
    syn.pump(50)
    assert _full(env.row).startswith("tcell (1/2) · s1 (1/2) · 3/6 timepoints \u2014 12%"), _full(env.row)
    assert (env.row.bar.value(), env.row.bar.maximum()) == (3, 24)
    s.stop.request()
    assert s.finish(None).value == "stopped"
    assert _full(env.row) == "Stopped at tcell · s1 (3 of 6 timepoints) \u2014 see log"
    msg = env.stopped[0]
    assert "tcell: s1 partial, 3 of 6 timepoints done (t 0\u20132); s2 not started." in msg, msg
    assert "tumor: s1, s2 not started." in msg and "Generate Training Data" not in msg


def test_skipped_sample_leaves_total_and_stop_log(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch, samples=("s1", "s2", "s3"))
    s = _session(env, live_preview=False)
    _prepare(s, env)
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=2))
    for t in range(6):
        drv.done("s1", t, write=False)
    drv.finish("s1")
    drv.start(drv.prepare_sample(env.out, "s3", _raw(env, "s3"), 6, index=1, n_samples=2))  # s2 skipped
    drv.done("s3", 0, write=False)
    syn.pump(50)
    assert (env.row.bar.value(), env.row.bar.maximum()) == (7, 12)
    assert _full(env.row).startswith("s3 (2/2) · 1/6 timepoints")
    env.page.run_controls.stop_button.click()  # Stop: the button itself, then the request
    assert s.stop.is_set() and env.page.run_controls.is_stopping()
    assert s.finish(None).value == "stopped"
    msg = env.stopped[0]
    assert msg.startswith("Stopped by user. Finished: s1. s3: 1 of 6 timepoints done (t 0); it is not shown")
    assert "s2" not in msg and "Not started" not in msg, msg
    assert "Skip & Resume" in msg and "Generate Training Data" in msg
    assert msg in env.logs
    assert _full(env.row) == "Stopped at s3 (1 of 6 timepoints) \u2014 see log"
    assert env.row.outcome == "stopped"
    assert s.finished_samples() == ["s1"]


def test_wrap_progress(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch)
    s = _session(env, live_preview=False)
    _prepare(s, env)
    s.start()
    seen = []
    cb = s.wrap_progress(lambda *a: seen.append(a))
    assert s.wrap_progress(None) is None
    cb(1, 10, "Loading model")
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=2))
    cb(5, 10, "backend")
    drv.done("s1", 0, write=False)
    cb(6, 10, "backend")
    assert seen == [(1, 10, "Loading model"), (0, 0, "s1 (1/2) · segmenting first timepoint\u2026"),
                    (1, 12, "s1 (1/2) · 1/6 timepoints")]
    s.finish(None)


# ─────────────────────────────────────────────────────────────────────────────
# Preview chain, outcomes
# ─────────────────────────────────────────────────────────────────────────────
def test_preview_unavailable_suffix_per_sample(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch, T=4)
    s = _session(env)
    _prepare(s, env)
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", env.out / "images/s1/s1_unreadable.zarr", 4, index=0, n_samples=2))
    drv.done("s1", 0)
    drv.done("s1", 1)
    syn.wait_until(lambda: any("Live preview unavailable for s1" in m for m in env.logs), 5, "unavailable")
    syn.pump(50)
    assert " · no preview (see log) \u2014 " in _full(env.row), _full(env.row)
    assert not env.page.run_controls.follow_box.isEnabled()
    drv.finish("s1")
    drv.start(drv.prepare_sample(env.out, "s2", _raw(env, "s2"), 4, index=1, n_samples=2))
    drv.done("s2", 0)
    syn.wait_until(lambda: syn.preview_name("s2", "Ch0") in syn.layer_names(env.viewer), 5, "s2 shown")
    assert "no preview" not in _full(env.row), "the next sample tries again"
    assert env.page.run_controls.follow_box.isEnabled()
    assert s.finish(None).value == "done"


def test_stub_backend_run_with_preview(tmp_path, monkeypatch, drivers):
    """The stub run on a worker thread with the session's events and stop (interface 8)."""
    env = _env(tmp_path, monkeypatch)
    _user_layers(env.viewer, 2)
    s = _session(env)
    plan = _prepare(s, env)
    s.start(env.page.btn_other)
    rc = env.page.run_controls
    assert rc.stop_button is env.page.btn_other and not env.page.btn_run.isEnabled()
    stub = syn.StubBackend("apoc", t_delay=0.0)
    worker = syn.WorkerThread()
    drivers.append(worker)
    worker.call(stub, output_dir=str(env.out), metadata=env.md, plan=plan, events=s.events, stop=s.stop)
    assert not worker.errors, worker.errors
    syn.wait_until(lambda: syn.preview_name("s2", "tcell segments") in syn.layer_names(env.viewer), 5, "s2")
    syn.wait_until(lambda: np.asarray(env.viewer.layers[syn.preview_name("s2", "Ch0")].data).shape[0] == 6, 5,
                   "all of s2")
    assert s.finish(None).value == "done" and s.outcome.value == "done"
    assert s.finished_samples() == ["s1", "s2"] and s.finished_samples(None) == ["s1", "s2"]
    assert env.row.isHidden() and env.row.outcome is None
    assert not rc.is_busy() and env.page.btn_run.isEnabled() and env.page.btn_other.isEnabled()
    assert stub.threads == {"stub-backend"}


def test_failed_outcome(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch)
    s = _session(env)
    plan = _prepare(s, env)
    s.start()
    stub = syn.StubBackend("apoc", t_delay=0.0, fail_at=("s2", 3))
    worker = syn.WorkerThread()
    drivers.append(worker)
    worker.call(stub, output_dir=str(env.out), metadata=env.md, plan=plan, events=s.events, stop=s.stop)
    assert worker.errors and "stub failure" in str(worker.errors[0])
    syn.pump(50)
    assert s.finish(str(worker.errors[0])).value == "failed"
    assert _full(env.row) == "Failed at s2 t 3 \u2014 see log"
    assert "#ff6b6b" in env.row.lbl.styleSheet().lower()
    assert ("Finished timepoints are kept. s2 is not shown in Visualization until it is complete. "
            "Run again and choose 'Skip & Resume' to continue.") in env.logs
    assert s.finish(None).value == "failed", "the first outcome stays"
    assert not env.stopped


def test_stop_before_any_sample(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch)
    s = _session(env)
    _prepare(s, env)
    s.start()
    env.page.btn_run.click()
    assert s.stop.is_set()
    assert s.finish(None).value == "stopped"
    assert _full(env.row) == "Stopped \u2014 see log"
    assert env.stopped and "No timepoint was segmented. Not started: s1, s2." in env.stopped[0]


def test_events_after_finish_are_ignored(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch)
    before = _user_layers(env.viewer)
    s = _session(env)
    _prepare(s, env)
    s.start()
    assert s.finish(None).value == "done"
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6))
    drv.done("s1", 0)
    syn.pump(50)
    assert [(lyr.name, id(lyr)) for lyr in env.viewer.layers] == before
    assert env.row.isHidden()


def test_hooks_stay_fast_with_preview(tmp_path, monkeypatch, drivers):
    env = _env(tmp_path, monkeypatch, T=8)
    s = _session(env)
    _prepare(s, env)
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 8, index=0, n_samples=2))
    for t in range(8):
        drv.done("s1", t)
        syn.pump(5)
    t0 = time.perf_counter()
    syn.wait_until(lambda: np.asarray(env.viewer.layers[syn.preview_name("s1", "Ch0")].data).shape[0] == 8
                   if syn.preview_name("s1", "Ch0") in syn.layer_names(env.viewer) else False, 5, "8 frames")
    assert time.perf_counter() - t0 < 5
    assert max(drv.hook_seconds) <= 0.005, f"hook {max(drv.hook_seconds) * 1000:.1f} ms > 5 ms"
    s.finish(None)


# ─────────────────────────────────────────────────────────────────────────────
# End of run: the last done timepoints reach the viewer (R-6, R-11, viewer.final)
# ─────────────────────────────────────────────────────────────────────────────
class _SlowRead:
    """Blocks the preview reader's raw read of one timepoint until released (a slow disk)."""

    def __init__(self, monkeypatch, t_block):
        from behav3d.napari import _live_preview_reader as rmod

        self.t_block = int(t_block)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.reader_reads = []
        orig = rmod._Source.read_raw

        def read_raw(src, t):
            if threading.current_thread().name == rmod.THREAD_NAME:
                self.reader_reads.append(int(t))
                if int(t) == self.t_block and not self.release.is_set():
                    self.entered.set()
                    self.release.wait(10)
            return orig(src, t)

        monkeypatch.setattr(rmod._Source, "read_raw", read_raw)


@pytest.mark.parametrize("case", ["pending", "reading", "stopped"])
def test_last_done_timepoint_shown_after_finish(tmp_path, monkeypatch, drivers, case):
    """The run ends right after the last ``timepoint_done``, before the reader handed that frame
    on: every done timepoint is still on screen afterwards (labels re-read from disk once, R-11),
    and timepoints that never finished are not.

    * pending: the reader is still busy with t 4 when t 5 is done (t 5 not read yet);
    * reading: the reader is reading t 5 when the run ends;
    * stopped: Stop after t 3 while the reader is still busy with t 3; t 4 and t 5 never finish.
    """
    env = _env(tmp_path, monkeypatch, samples=("s1",))
    s = _session(env)
    _prepare(s, env)
    s.start()
    drv = syn.StubDriver(s.events, env.cts)
    drivers.append(drv)
    drv.start(drv.prepare_sample(env.out, "s1", _raw(env, "s1"), 6, index=0, n_samples=1))
    last = 3 if case == "stopped" else 5
    slow = _SlowRead(monkeypatch, {"pending": 4, "reading": 5, "stopped": 3}[case])
    ch0 = syn.preview_name("s1", "Ch0")
    for t in range(slow.t_block):
        drv.done("s1", t)
    syn.wait_until(lambda: ch0 in syn.layer_names(env.viewer)
                   and np.asarray(env.viewer.layers[ch0].data).shape[0] == slow.t_block, 5, "frames before the slow one")
    for t in range(slow.t_block, last + 1):
        drv.done("s1", t)
    assert slow.entered.wait(5), "the reader reached the slow frame"
    if case == "stopped":
        env.page.run_controls.stop_requested.emit()
        assert s.stop.is_set()
    threading.Timer(0.2, slow.release.set).start()  # the slow read ends while the run is finishing
    try:
        outcome = s.finish(None)
    finally:
        slow.release.set()
    assert outcome.value == ("stopped" if case == "stopped" else "done")
    syn.pump(100)
    n = last + 1
    assert np.asarray(env.viewer.layers[ch0].data).shape[0] == n, "every done timepoint is shown"
    assert int(np.asarray(env.viewer.layers[ch0].data[n - 1]).max()) == syn.stripe_value(0, last)
    for i, ct in enumerate(env.cts):
        layer = env.viewer.layers[syn.preview_name("s1", f"{ct} segments")]
        data = np.asarray(layer.data)
        assert data.shape[0] == n, f"{ct}: labels of every done timepoint"
        assert int(data[n - 1].max()) == syn.cube_value(i, last), f"{ct}: newest labels"
        assert layer.editable, "labels editable again after the run"
    step = tuple(env.viewer.dims.current_step)
    assert step[0] == n - 1, f"Follow latest ends on the newest frame, got step {step}"
    assert s.events.done("s1") == frozenset(range(n))
    assert not set(range(n, 6)) & set(slow.reader_reads), "a timepoint that never finished is never read"
