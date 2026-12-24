"""Acceptance checks for the live preview on the four Segmentation pages (spec R-1 … R-3, R-17,
R-18, R-20, R-22, R-24, R-26).

Each check builds the real ``SegmentationTab`` (temporary UI settings from the conftest, APOC GPU
selection and the Cellpose-SAM environment probe patched) and replaces the page's backend run
function with the stub run from ``_live_preview_synth`` (interface 8). Dialog answers are patched
(``ask_manual_edits`` / ``ask_unsaved_work`` / ``prompt_run_plan`` / QMessageBox).

New modules are imported inside each test.
"""
import re
import time
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn

NAME = syn.preview_name
SAM_CTS = (("tcell", "im"), ("tumor", "ot"))  # tcell is detected first (immune before other)


def _controls_consts():
    from behav3d.napari import _run_controls as rc

    return rc


def _wait_started(env, n=1, timeout=20):
    syn.wait_until(lambda: len(env.stub.processed) >= n, timeout, f"{n} stub timepoints")


def _finish(env, timeout=60):
    syn.wait_idle(timeout)


# ─────────────────────────────────────────────────────────────────────────────
# K-1
# ─────────────────────────────────────────────────────────────────────────────
def _row_of(panel, widget):
    w = widget
    while w is not None and w.parentWidget() is not panel:
        w = w.parentWidget()
    return w


def test_k1_live_preview_checkbox(tmp_path, monkeypatch):
    """K-1 · R-1 (A-1): "Show live preview" on all four Apply panels — ticked by default, below the
    timepoint range, header summary " · preview" (Cellpose-SAM: "live preview"), remembered per
    page, locked during that page's run; Cellpose-SAM's Run sits in a pinned _ActionPanel."""
    import os

    from qtpy.QtCore import QSettings
    from qtpy.QtWidgets import QScrollArea

    from behav3d.napari._run_controls import RunControls
    from behav3d.napari._segmentation import _ActionPanel

    loader = syn.project(tmp_path, samples=("s1", "s2"), T=6, cell_types=SAM_CTS)
    syn.guard_modals(monkeypatch)
    syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
    syn.patch_run_plan(monkeypatch, "overwrite")
    tab = syn.seg_tab(monkeypatch, loader)
    for key in syn.PAGES:
        page = syn.page_of(tab, key)
        rc = page.run_controls
        assert isinstance(rc, RunControls), key
        box = rc.live_preview_box
        assert box.objectName() == "live_preview_checkbox"
        assert box.text() == "Show live preview"
        assert box.isChecked(), f"{key}: ticked by default"
        panel = page.apply_panel
        assert isinstance(panel, _ActionPanel), key
        panel.set_open(True, remember=False)
        summary = panel._summary.text()
        if key == "cellpose_sam":
            assert summary.endswith("live preview"), f"{key}: {summary!r}"
        else:
            assert summary.endswith(" \u00b7 preview"), f"{key}: {summary!r}"
            # the checkbox row sits below the timepoint-range rows
            lay = panel.layout()
            assert lay.indexOf(_row_of(panel, box)) > lay.indexOf(_row_of(panel, page.spin_t_start)), key
        box.setChecked(False)
        syn.pump(10)
        assert not panel._summary.text().endswith("preview"), f"{key}: no suffix when unticked"
        box.setChecked(True)

    # Cellpose-SAM: Run inside a pinned _ActionPanel, outside the page's scroll area
    sam = tab.cellpose_sam_page
    anc, in_panel, in_scroll = sam.btn_run.parentWidget(), False, False
    while anc is not None and anc is not sam:
        in_panel |= isinstance(anc, _ActionPanel)
        in_scroll |= isinstance(anc, QScrollArea)
        anc = anc.parentWidget()
    assert in_panel and not in_scroll, "Cellpose-SAM Run must sit in a pinned Apply panel"

    # remembered per user and page
    tab.apoc_page.run_controls.live_preview_box.setChecked(False)
    syn.pump(10)
    ini = os.environ["BEHAV3D_UI_SETTINGS_FILE"]
    val = QSettings(ini, QSettings.IniFormat).value("segmentation_panels/apoc_live_preview")
    assert str(val).lower() in ("false", "0"), f"setting not stored: {val!r}"
    tab2 = syn.seg_tab(monkeypatch, loader)
    assert not tab2.apoc_page.run_controls.live_preview_box.isChecked(), "APOC unticked after rebuild"
    assert tab2.convpaint_page.run_controls.live_preview_box.isChecked(), "ConvPaint still ticked"

    # locked during that page's run
    tab3 = syn.seg_tab(monkeypatch, loader)
    page = syn.ready_page(tab3, "convpaint")
    gates = syn.Gates(("s1", None, 1))
    stub = syn.StubBackend("convpaint", cell_types=SAM_CTS, per_t_hook=gates).install(monkeypatch)
    box = page.run_controls.live_preview_box
    syn.run_page(page, "convpaint")
    gates.wait_reached("s1", None, 1)
    syn.pump(50)
    assert not box.isEnabled(), "locked while the run goes"
    assert box.toolTip() == "Applies to the next run"
    gates.release()
    syn.wait_idle()
    assert box.isEnabled(), "unlocked after the run"
    assert stub.calls, "the stub run was used"


# ─────────────────────────────────────────────────────────────────────────────
# K-2
# ─────────────────────────────────────────────────────────────────────────────
def test_k2_clear_at_first_sample(tmp_path, monkeypatch):
    """K-2 · R-2 (A-1): the viewer is cleared when the first sample with work starts (not at the
    click), through the safe-clear helpers; log "viewer cleared (3 layers)". A labeling session
    started during the 1 s delay -> layers kept, "no live preview: unsaved work" once, label suffix."""
    from behav3d.napari import _preview_dims as pdims
    from behav3d.napari._seg_live_run import LiveRunSession  # noqa: F401  (must exist)

    env = syn.page_env(tmp_path, monkeypatch, "apoc", first_delay=1.0, t_delay=0.4)
    viewer = env.viewer
    for i in range(3):
        viewer.add_image(np.zeros((2, 4, 4)), name=f"user {i}")
    cb = lambda *_: None  # noqa: E731  (another tab's dims listener)
    viewer.dims.events.current_step.connect(cb)
    pdims.register_preview_dims_listener(viewer, "other_tab_preview", cb)

    syn.run_page(env.page, "apoc")
    syn.pump(150)
    assert len(viewer.layers) == 3, "nothing is cleared at the click"
    syn.wait_until(lambda: env.stub.started, 10, "sample start")
    syn.wait_until(lambda: len(viewer.layers) == 0 or env.stub.processed, 5, "clear")
    if not env.stub.processed:
        assert len(viewer.layers) == 0, "viewer cleared at the first sample start"
    assert "other_tab_preview" not in (pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)) or {}), \
        "disconnect_all_preview_dims_listeners must run before the clear"
    syn.wait_idle()
    assert "viewer cleared (3 layers)" in syn.log_text(env.tab)

    # a labeling session starts during the 1 s delay: run goes on without preview
    env2 = syn.page_env(tmp_path / "b", monkeypatch, "apoc", first_delay=1.0, t_delay=0.2)
    v2 = env2.viewer
    labels = v2.add_labels(np.zeros((2, 4, 4), np.int16), name="User Provided Labels (Tumor)")
    syn.run_page(env2.page, "apoc")
    syn.pump(50)
    env2.tab.pixel_classifier_page.is_session_active = True  # session started after the click
    syn.wait_until(lambda: env2.stub.processed, 10, "first timepoint")
    syn.pump(100)
    assert labels in list(v2.layers), "the session's layers stay"
    full = syn.progress_full_text(env2.tab)
    assert " \u00b7 no preview (see log)" in full, full
    if " \u2014 " in full:
        assert full.index(" \u00b7 no preview (see log)") < full.index(" \u2014 "), "suffix before the %"
    syn.wait_idle()
    assert syn.log_text(env2.tab).count("no live preview: unsaved work") == 1
    env2.tab.pixel_classifier_page.is_session_active = False


def _qt_alive(obj):
    """True while the C++ object behind a Qt wrapper exists (PyQt: sip, PySide: shiboken)."""
    import qtpy

    try:
        if qtpy.API_NAME.lower().startswith("pyside"):
            import shiboken6

            return shiboken6.isValid(obj)
        try:
            from PyQt6 import sip
        except ImportError:  # PyQt5
            from PyQt5 import sip
        return not sip.isdeleted(obj)
    except ImportError:
        try:
            obj.objectName()
            return True
        except RuntimeError:
            return False


def test_k2_clean_editor_closed_before_clear(tmp_path, monkeypatch):
    """K-2 · R-2: an open, clean Segment editor is closed without a prompt before the clear; using
    its buttons afterwards raises nothing. Session-level (the session gets ``viz_tab``)."""
    from napari.components import ViewerModel

    from behav3d.core.run_plan import RunPlan, scan_segmentation_items
    from behav3d.io.formats.zarr import load_zarr
    from behav3d.napari._segment_editor import TrackedSegmentEditor
    from behav3d.napari._visualization import VisualizationTab

    syn.qapp()
    shown = syn.guard_modals(monkeypatch)
    syn.patch_answers(monkeypatch, manual="overwrite", unsaved="cancel")
    loader = syn.project(tmp_path, samples=("s1",), T=4)
    z = syn.make_tracked(tmp_path, "s1", "tcell", T=4, md=loader.metadata)
    viewer = ViewerModel()
    viewer.add_labels(load_zarr(z), name=NAME("s1", "tcell tracked segments"))
    tab = syn.seg_tab(monkeypatch, loader, viewer)
    page = syn.ready_page(tab, "apoc")
    editor = TrackedSegmentEditor(viewer, loader, NAME("s1", "tcell tracked segments"))
    viz = VisualizationTab(viewer, loader)
    viz._editor = editor
    session = syn.make_session(page, tab, viewer, viz_tab=viz)
    items = scan_segmentation_items(loader.metadata, loader.output_dir, ["tumor"])
    plan = session.prepare(RunPlan.custom(items, {}), metadata=loader.metadata, out_dir=loader.output_dir,
                           cell_types=["tumor"])
    assert plan is not None, "a clean editor is not unsaved work"
    session.start()
    drv = syn.StubDriver(session.events, ["tumor"])
    try:
        drv.start(drv.prepare_sample(loader.output_dir, "s1", tmp_path / "images/s1/s1.zarr", 4))
        syn.pump(100)
        assert viz._editor is None, "the clean editor is closed before the clear"
        assert not [s for s in shown if "Unsaved" in s[1]], "closed without a prompt"
        # A closed editor must not crash later. If its button still exists, clicking it must not
        # raise; if the close deleted it (deleteLater), the editor must be out of the tab.
        syn.pump(50)
        if _qt_alive(editor.btn_save):
            editor.btn_save.click()
        else:
            assert not _qt_alive(editor) or editor.parent() is None or not viz.isAncestorOf(editor), \
                "a deleted editor must not stay in the Visualization tab"
        drv.finish("s1")
        session.finish(None)
    finally:
        drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-3
# ─────────────────────────────────────────────────────────────────────────────
def _count_calls(monkeypatch, obj, name, ret=True):
    calls = []

    def f(*a, **k):
        calls.append((a, k))
        return ret

    monkeypatch.setattr(obj, name, f)
    return calls


@pytest.mark.parametrize("case", ["pixel_classifier_session", "apoc_session"])
def test_k3_unsaved_work_dialog(tmp_path, monkeypatch, case):
    """K-3 · R-3 (A-1) cases (a) Pixel Classifier session and (b) APOC session: Save and run saves
    once, ends the session and runs; Run without preview leaves the layers; Cancel (here or in the
    outputs prompt) saves nothing and runs nothing."""
    for answer in ("save", "no_preview", "cancel", "outputs_cancel"):
        sub = tmp_path / answer
        env = syn.page_env(sub, monkeypatch, "apoc", unsaved=answer if answer != "outputs_cancel" else "save",
                           t_delay=0.0)
        tab, viewer = env.tab, env.viewer
        layer = viewer.add_labels(np.zeros((2, 4, 4), np.int16), name="User Provided Labels (Tumor)")
        if case == "pixel_classifier_session":
            owner = tab.pixel_classifier_page
            owner.is_session_active = True
            saves = _count_calls(monkeypatch, owner, "_save_user_labels")
            flag = lambda: owner.is_session_active  # noqa: E731
        else:
            owner = tab.apoc_page
            owner._is_session_active = True
            saves = _count_calls(monkeypatch, owner, "_save_apoc_user_labels")
            flag = lambda: owner._is_session_active  # noqa: E731
        before = [(l.name, id(l)) for l in viewer.layers]
        if answer == "outputs_cancel":
            syn.make_segments(env.out, "s1", "tumor", T=6, md=env.loader.metadata, prefix="or")
            syn.patch_run_plan(monkeypatch, "cancel")
        syn.run_page(env.page, "apoc")
        syn.wait_idle()
        if answer == "save":
            assert len(env.answers.unsaved) == 1, "the unsaved-work dialog is shown once"
            assert len(saves) == 1, f"{case}: the page's own save called once"
            assert not flag(), "the session is ended (cleanup_session)"
            assert env.stub.calls, "the run started"
        elif answer == "no_preview":
            assert env.stub.calls, "the run started"
            assert not saves
            assert [(l.name, id(l)) for l in viewer.layers] == before, "viewer untouched"
        else:
            assert not saves and not env.stub.calls, f"{answer}: no save, no run"
            assert [(l.name, id(l)) for l in viewer.layers] == before, "layers identical"
            if answer == "outputs_cancel":
                assert not env.answers.unsaved, "Cancel in the outputs prompt comes first"
        assert layer is not None
        syn.patch_run_plan(monkeypatch, "overwrite")


@pytest.mark.parametrize("case", ["dirty_editor", "edit_in_progress"])
def test_k3_unsaved_work_dialog_editor(tmp_path, monkeypatch, case):
    """K-3 · R-3 cases (c) dirty Segment editor buffer and (d) an edit in progress, session-level
    (``viz_tab`` passed to the session): Save -> the editor's save once (for (d) after the edit in
    progress has finished), the editor session ended (closed before the clear) and the run started;
    Run without preview -> layers identical; Cancel -> no save, no run."""
    from types import SimpleNamespace

    from napari.components import ViewerModel

    from behav3d.core.run_plan import RunPlan, scan_segmentation_items
    from behav3d.editing.tracked_segments import OpResult
    from behav3d.io.formats.zarr import load_zarr
    from behav3d.napari._segment_editor import TrackedSegmentEditor
    from behav3d.napari._visualization import VisualizationTab

    answers = ("save", "no_preview", "cancel")
    for answer in answers:
        sub = tmp_path / answer
        syn.qapp()
        syn.guard_modals(monkeypatch)
        rec = syn.patch_answers(monkeypatch, manual="overwrite", unsaved=answer)
        loader = syn.project(sub, samples=("s1",), T=4)
        z = syn.make_tracked(sub, "s1", "tcell", T=4, md=loader.metadata)
        viewer = ViewerModel()
        viewer.add_labels(load_zarr(z), name=NAME("s1", "tcell tracked segments"))
        tab = syn.seg_tab(monkeypatch, loader, viewer)
        page = syn.ready_page(tab, "apoc")
        editor = TrackedSegmentEditor(viewer, loader, NAME("s1", "tcell tracked segments"))
        frame = np.zeros((4, 8, 8), np.uint16)
        frame[0, 0, 0] = 9
        editor.buffer.commit(OpResult(name="k3", new_frames={1: frame}, affected_labels=[7]))
        if case == "edit_in_progress":
            running = [True]  # the edit finishes when someone waits for it

            def _wait(*a, _r=running):
                _r[0] = False
                return True

            editor._edit_thread = SimpleNamespace(isRunning=lambda _r=running: _r[0], wait=_wait,
                                                  quit=lambda: None)
        saves = []
        orig_save = editor.buffer.save

        def counting_save(*a, **k):
            saves.append(1)
            return orig_save(*a, **k)

        editor.buffer.save = counting_save
        viz = VisualizationTab(viewer, loader)
        viz._editor = editor
        before = [(l.name, id(l)) for l in viewer.layers]
        session = syn.make_session(page, tab, viewer, viz_tab=viz)
        items = scan_segmentation_items(loader.metadata, loader.output_dir, ["tumor"])
        plan = session.prepare(RunPlan.custom(items, {}), metadata=loader.metadata,
                               out_dir=loader.output_dir, cell_types=["tumor"])
        assert len(rec.unsaved) == 1, f"{case}/{answer}: unsaved-work dialog once"
        if answer == "save":
            assert plan is not None and len(saves) == 1, f"{case}: editor edits saved once, run goes on"
            assert int(np.asarray(syn.read_frame(z, 1))[0, 0, 0]) == 9, f"{case}: the edit is on disk"
            session.start()
            drv = syn.StubDriver(session.events, ["tumor"])
            try:  # the run starts: its first sample clears the viewer after the editor is closed
                st = drv.prepare_sample(loader.output_dir, "s1",
                                        Path(loader.output_dir) / "images" / "s1" / "s1.zarr", 4)
                drv.start(st)
                drv.done("s1", 0)
                syn.pump(200)
                assert viz._editor is None, f"{case}: Save and run ends the editor session"
                drv.finish("s1")
                session.finish(None)
            finally:
                drv.close()
            editor._edit_thread = None
            continue
        elif answer == "no_preview":
            assert plan is not None
            assert [(l.name, id(l)) for l in viewer.layers] == before
        else:
            assert plan is None and not saves, "Cancel: no save, no run"
            assert [(l.name, id(l)) for l in viewer.layers] == before
        if plan is not None:
            session.start()
            session.finish(None)
        editor._edit_thread = None


# ─────────────────────────────────────────────────────────────────────────────
# K-17
# ─────────────────────────────────────────────────────────────────────────────
def test_k17_other_run_buttons(tmp_path, monkeypatch):
    """K-17 · R-17 (A-1): during a run the page's other Run buttons (APOC "Run <CellType>
    Segmentation", SAM "👁 Preview segmentation") are disabled with the queue's disabled style
    (#555) and the BUSY_TIP tooltip; original tooltips come back."""
    rc = _controls_consts()
    for key, other_name in (("apoc", "_global_run_instance_btn"), ("cellpose_sam", "btn_preview")):
        gates = syn.Gates(("s1", "tcell" if key == "cellpose_sam" else None, 1))
        env = syn.page_env(tmp_path / key, monkeypatch, key, per_t_hook=gates,
                           cell_types=SAM_CTS if key == "cellpose_sam" else syn.CELL_TYPES)
        other = getattr(env.page, other_name)
        other.setVisible(True)
        other.setEnabled(True)
        other.setToolTip("original tooltip")
        syn.run_page(env.page, key)
        gates.wait_reached(*list(gates.events)[0])
        syn.pump(50)
        assert not other.isEnabled(), f"{key}: {other_name} disabled during the run"
        assert other.toolTip() == rc.BUSY_TIP == "A run is in progress. Use +\U0001f6d2 to queue another run."
        rgb = syn.rendered_rgb(other)
        assert syn.close_to(rgb, "#555555"), f"{key}: rendered {rgb}, want #555 ± 10"
        gates.release()
        syn.wait_idle()
        assert other.isEnabled(), f"{key}: enabled after the run"
        assert other.toolTip() == "original tooltip", f"{key}: original tooltip restored"


# ─────────────────────────────────────────────────────────────────────────────
# K-18
# ─────────────────────────────────────────────────────────────────────────────
def _pct(text):
    m = re.search(r"\u2014 (\d+)%", text)
    return int(m.group(1)) if m else None


def test_k18_progress_label(tmp_path, monkeypatch):
    """K-18 · R-18 (A-5): one progress text format — "s1 (1/2) · 3/6 timepoints — 25%", bar 3 of 12;
    SAM "tcell (1/2) · s1 (1/2) · 3/6 timepoints", bar 3 of 24; label % = bar %; colour #9aa1aa;
    elided with "…" at 380 px with the full text as tooltip; resumed sample counts every done
    timepoint, bar 1 of 4."""
    from behav3d.napari._background_runner import ProgressBarRow

    gates = syn.Gates(("s1", None, 2))
    env = syn.page_env(tmp_path / "apoc", monkeypatch, "apoc", per_t_hook=gates)
    syn.run_page(env.page, "apoc")
    gates.wait_reached("s1", None, 2)
    syn.wait_until(lambda: syn.progress_full_text(env.tab).startswith("s1 (1/2) \u00b7 3/6 timepoints"), 5,
                   "label after done(s1, 0..2)")
    full = syn.progress_full_text(env.tab)
    assert full.startswith("s1 (1/2) \u00b7 3/6 timepoints \u2014 25%"), full
    bar = env.tab.progress_row.bar
    assert (bar.value(), bar.maximum()) == (3, 12), (bar.value(), bar.maximum())
    assert _pct(full) == int(round(100 * bar.value() / bar.maximum())), "label % = bar %"
    assert "#9aa1aa" in env.tab.progress_row.lbl.styleSheet().lower()
    gates.release()
    syn.wait_idle()

    # Cellpose-SAM: cell type pass in front
    gates = syn.Gates(("s1", "tcell", 2))
    env = syn.page_env(tmp_path / "sam", monkeypatch, "cellpose_sam", cell_types=SAM_CTS, per_t_hook=gates)
    syn.run_page(env.page, "cellpose_sam")
    gates.wait_reached("s1", "tcell", 2)
    syn.wait_until(lambda: syn.progress_full_text(env.tab).startswith(
        "tcell (1/2) \u00b7 s1 (1/2) \u00b7 3/6 timepoints"), 5, "SAM label")
    bar = env.tab.progress_row.bar
    assert (bar.value(), bar.maximum()) == (3, 24), (bar.value(), bar.maximum())
    assert _pct(syn.progress_full_text(env.tab)) == int(round(100 * 3 / 24))
    gates.release()
    syn.wait_idle()

    # resumed sample: 2 done before the run, 1 new
    gates = syn.Gates(("s1", None, 2))
    env = syn.page_env(tmp_path / "resume", monkeypatch, "apoc", samples=("s1",), per_t_hook=gates,
                       plan_choice="skip")
    for ct in ("tumor", "tcell"):
        p = syn.segments_path(env.out, "s1", ct)
        syn.write_label_zarr(p, 6)
        for t in (0, 1):
            syn.write_cube(p, t, syn.cube_value(0 if ct == "tumor" else 1, t))
        env.stub._journal(p).write_text("[0, 1]")
        from behav3d.preprocessing.segmentation.segment_journal import journal_path, new_journal, write_journal

        write_journal(journal_path(p), new_journal("stub", (6, 4, 8, 8), "uint16", done=[0, 1]))
    syn.run_page(env.page, "apoc")
    gates.wait_reached("s1", None, 2)
    syn.wait_until(lambda: syn.progress_full_text(env.tab).startswith("s1 (1/1) \u00b7 3/6 timepoints"), 5,
                   "resumed label")
    bar = env.tab.progress_row.bar
    assert (bar.value(), bar.maximum()) == (1, 4), (bar.value(), bar.maximum())
    gates.release()
    syn.wait_idle()

    # elision at 380 px, full text as tooltip (ProgressBarRow itself)
    row = ProgressBarRow()
    row.setFixedWidth(380)
    row.show()
    long = "2026-12-01_ctrl_highdose_pos1 (1/2) \u00b7 3/6 timepoints \u00b7 no preview (see log)"
    row.update(3, 12, long)
    syn.pump(50)
    assert row.lbl.text().endswith("\u2026"), row.lbl.text()
    assert row.lbl.toolTip().startswith(long + " \u2014 25%"), row.lbl.toolTip()
    row.hide()


# ─────────────────────────────────────────────────────────────────────────────
# K-20
# ─────────────────────────────────────────────────────────────────────────────
def test_k20_preview_off(tmp_path, monkeypatch):
    """K-20 · R-20 (A-1): preview off -> the viewer keeps the same layers and the same data objects;
    outputs equal a run of the backend with events off (stub and the real Pixel Classifier)."""
    import test_accept_backends as tb

    env = syn.page_env(tmp_path / "stub", monkeypatch, "apoc", t_delay=0.0)
    for i in range(3):
        env.viewer.add_image(np.full((2, 4, 4), i, np.float32), name=f"user {i}")
    before = [(l.name, id(l), id(l.data)) for l in env.viewer.layers]
    env.page.run_controls.live_preview_box.setChecked(False)
    syn.run_page(env.page, "apoc")
    syn.wait_idle()
    assert env.stub.calls and env.stub.processed
    assert [(l.name, id(l), id(l.data)) for l in env.viewer.layers] == before, "viewer must be untouched"
    assert not env.answers.unsaved

    # real Pixel Classifier: page run with preview off == backend run with events off
    tb.require_pc()
    ref = tb.pc_project(tmp_path / "pc_ref", samples=("s1",), T=4)
    out_ref = tb.run_pc(ref, events=None, stop=None)
    loader = tb.pc_project(tmp_path / "pc_page", samples=("s1",), T=4)
    syn.guard_modals(monkeypatch)
    syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
    syn.patch_run_plan(monkeypatch, "overwrite")
    from napari.components import ViewerModel

    viewer = ViewerModel()
    viewer.add_image(np.zeros((2, 4, 4)), name="user")
    before = [(l.name, id(l), id(l.data)) for l in viewer.layers]
    tab = syn.seg_tab(monkeypatch, loader, viewer)
    page = syn.ready_page(tab, "pixel_classifier")
    page.spin_workers.setValue(2)
    page.run_controls.live_preview_box.setChecked(False)
    syn.run_page(page, "pixel_classifier")
    syn.wait_idle(120)
    assert [(l.name, id(l), id(l.data)) for l in viewer.layers] == before
    got = tb.read_seg_outputs(loader.output_dir, ("s1",))
    assert set(got) == set(out_ref) and got, (sorted(got), sorted(out_ref))
    for k in out_ref:
        assert np.array_equal(got[k], out_ref[k]), f"{k} differs with preview off"


# ─────────────────────────────────────────────────────────────────────────────
# K-22
# ─────────────────────────────────────────────────────────────────────────────
def _finished_dialogs(shown):
    return [s for s in shown if s[0] == "question" and "Segmentation Finished" in s[1]]


def test_k22_done_failed_stopped(tmp_path, monkeypatch):
    """K-22 · R-22 (A-4, A-5): finished dialog as today (once for PC/APOC/ConvPaint, none for SAM);
    failure -> red "Failed at s2 t 3 — see log", sample 1 in the CSV, labels t 0..2 kept, "Skip &
    Resume" in the log, reset on the next Run; Stop -> grey "Stopped at s2 (4 of 6 timepoints) —
    see log", shown only on the page that ran."""
    for key in syn.PAGES:
        cts = SAM_CTS if key == "cellpose_sam" else syn.CELL_TYPES
        env = syn.page_env(tmp_path / f"done_{key}", monkeypatch, key, cell_types=cts, t_delay=0.0)
        syn.run_page(env.page, key)
        syn.wait_idle()
        n = len(_finished_dialogs(env.shown))
        assert n == (0 if key == "cellpose_sam" else 1), f"{key}: finished dialog shown {n} times"
        assert any(" \u2013 " in nm for nm in syn.layer_names(env.viewer)), f"{key}: preview layers stay"

    # failure in sample 2 at t=3
    env = syn.page_env(tmp_path / "failed", monkeypatch, "apoc", fail_at=("s2", 3), t_delay=0.0)
    syn.run_page(env.page, "apoc")
    syn.wait_idle()
    lbl = env.tab.progress_row.lbl
    assert not env.tab.progress_row.isHidden(), "the row stays visible after a failure"
    assert lbl.text() == "Failed at s2 t 3 \u2014 see log", lbl.text()
    assert "#ff6b6b" in lbl.styleSheet().lower()
    assert syn.csv_paths(env.csv, "s1", "tcell", "im"), "sample 1 path in the CSV on disk"
    assert not syn.csv_paths(env.csv, "s2", "tcell", "im"), "the failed sample has no path"
    for t in range(3):
        assert syn.read_frame(syn.segments_path(env.out, "s2", "tcell"), t).any(), f"s2 t {t} kept"
    assert "Skip & Resume" in syn.log_text(env.tab)
    assert not _finished_dialogs(env.shown), "no finished dialog after a failure"
    env.stub.fail_at = None
    gates = syn.Gates(("s1", None, 0))
    env.stub.per_t_hook = gates
    syn.run_page(env.page, "apoc")
    gates.wait_reached("s1", None, 0)
    syn.pump(50)
    assert not env.tab.progress_row.lbl.text().startswith("Failed"), "label reset on the next Run"
    gates.release()
    syn.wait_idle()

    # Stop after s2 done(3)
    gates = syn.Gates(("s2", None, 3))
    env = syn.page_env(tmp_path / "stopped", monkeypatch, "apoc", per_t_hook=gates, t_delay=0.0)
    syn.run_page(env.page, "apoc")
    gates.wait_reached("s2", None, 3)
    syn.run_button(env.page, "apoc").click()
    gates.release()
    syn.wait_idle()
    lbl = env.tab.progress_row.lbl
    assert lbl.text() == "Stopped at s2 (4 of 6 timepoints) \u2014 see log", lbl.text()
    assert "#9aa1aa" in lbl.styleSheet().lower()
    assert not _finished_dialogs(env.shown), "no finished dialog after Stop"
    env.tab.method_combo.setCurrentIndex(1)  # ConvPaint page
    syn.pump(50)
    assert env.tab.progress_row.isHidden(), "hidden on another page"
    env.tab.method_combo.setCurrentIndex(0)
    syn.pump(50)
    assert not env.tab.progress_row.isHidden(), "back on the run's page"


def test_k22_real_backend_failure_keeps_sample1(tmp_path, monkeypatch):
    """K-22 · R-22: real Pixel Classifier and APOC (CPU) runs with an error forced in sample 2 ->
    sample 1's segment path is in the metadata CSV on disk."""
    import test_accept_backends as tb

    for key in ("pixel_classifier", "apoc"):
        if key == "apoc":
            if not tb.opencl_ok():
                continue
            loader = tb.apoc_project(tmp_path / key, samples=("s1", "s2"), T=3)
        else:
            tb.require_pc()
            loader = tb.pc_project(tmp_path / key, samples=("s1", "s2"), T=3)
        # sample 2's raw image is broken: the backend fails on it
        md = loader.metadata
        bad = Path(loader.output_dir) / "broken_s2.zarr"
        bad.mkdir()
        (bad / "zarr.json").write_text("{not json")
        md.loc[md["sample_name"] == "s2", "raw_image_path"] = str(bad)
        s2_img = Path(loader.output_dir) / "images" / "s2" / "s2.zarr"
        if s2_img.exists():
            import shutil

            shutil.rmtree(s2_img)
        md.to_csv(loader.metadata_csv_path, index=False)
        syn.guard_modals(monkeypatch)
        syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
        syn.patch_run_plan(monkeypatch, "overwrite")
        tab = syn.seg_tab(monkeypatch, loader)
        page = syn.ready_page(tab, key)
        syn.run_page(page, key)
        syn.wait_idle(180)
        assert syn.csv_paths(loader.metadata_csv_path, "s1", "tcell", "im"), f"{key}: s1 path in the CSV"


# ─────────────────────────────────────────────────────────────────────────────
# K-24
# ─────────────────────────────────────────────────────────────────────────────
def test_k24_focus_follow_latest(tmp_path, monkeypatch):
    """K-24 · R-24 (A-5): starting the run with the keyboard (Space on Run) puts focus on Follow
    latest, so one more Space does not stop the run."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    rc = _controls_consts()
    gates = syn.Gates(("s1", None, 1))
    env = syn.page_env(tmp_path, monkeypatch, "apoc", per_t_hook=gates)
    env.tab.resize(600, 900)
    env.tab.show()
    syn.pump(50)
    env.tab.activateWindow()
    run = syn.run_button(env.page, "apoc")
    run.setFocus()
    syn.pump(20)
    QTest.keyClick(run, Qt.Key_Space)
    gates.wait_reached("s1", None, 1)
    syn.pump(100)
    follow = env.page.run_controls.follow_box
    assert QApplication.focusWidget() is follow, f"focus on {QApplication.focusWidget()!r}"
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Space)
    syn.pump(100)
    assert not env.stub.returned.is_set(), "the run is still going"
    assert run.text() == rc.STOP_TEXT
    gates.release()
    syn.wait_idle()
    env.tab.hide()


# ─────────────────────────────────────────────────────────────────────────────
# K-26
# ─────────────────────────────────────────────────────────────────────────────
def test_k26_sam_passes(tmp_path, monkeypatch):
    """K-26 · R-26 (A-4): Cellpose-SAM shows each (cell type, sample) pass as raw + that cell type's
    labels, with the cell type in the label, the overlay and the log."""
    gates = syn.Gates(("s1", "tcell", 2), ("s1", "tumor", 0))
    env = syn.page_env(tmp_path, monkeypatch, "cellpose_sam", cell_types=SAM_CTS, per_t_hook=gates)
    syn.run_page(env.page, "cellpose_sam")
    gates.wait_reached("s1", "tcell", 2)
    syn.wait_until(lambda: NAME("s1", "tcell segments") in syn.layer_names(env.viewer), 5, "tcell layer")
    syn.wait_until(lambda: np.asarray(env.viewer.layers[NAME("s1", "tcell segments")].data).shape[0] == 3, 5,
                   "3 frames")
    names = sorted(syn.layer_names(env.viewer))
    assert names == sorted([NAME("s1", f"Ch{c}") for c in range(3)] + [NAME("s1", "tcell segments")]), names
    assert syn.progress_full_text(env.tab).startswith("tcell (1/2) \u00b7 s1"), syn.progress_full_text(env.tab)
    ov = env.viewer.canvas.overlays.text
    assert ov.visible and ov.text == "s1 \u00b7 tcell \u00b7 t 2", ov.text
    assert "Live preview: s1 (tcell)" in syn.log_text(env.tab)
    gates.release("s1", "tcell", 2)
    gates.wait_reached("s1", "tumor", 0)
    syn.wait_until(lambda: NAME("s1", "tumor segments") in syn.layer_names(env.viewer), 5, "tumor pass")
    segs = [n for n in syn.layer_names(env.viewer) if n.endswith("segments")]
    assert segs == [NAME("s1", "tumor segments")], segs
    assert syn.progress_full_text(env.tab).startswith("tumor (2/2)"), syn.progress_full_text(env.tab)
    gates.release()
    syn.wait_idle()
