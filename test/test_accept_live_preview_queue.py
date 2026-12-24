"""Acceptance checks for queue runs with the live preview (spec R-4, R-21).

The real ``ProcessingQueuePanel`` drives the real Segmentation tab (APOC page with the stub run
patched in for its backend). The tracking tab is a small stand-in object (the queue only needs
``panels``, ``plan_members``, ``scan_plan_items``, ``collect_run_params`` and
``run_batch_tracking``). The existing-outputs prompt of the queue is bypassed as in
``test_queue_panel.py`` (``_build_step_plans`` -> ``(False, {})``).

New modules are imported inside each test (and inside the helpers they call).
"""
from types import SimpleNamespace

import numpy as np

import _live_preview_synth as syn

NAME = syn.preview_name


def queue_env(tmp_path, monkeypatch, *, samples=("s1", "s2"), T=6, cell_types=syn.CELL_TYPES, key="apoc",
              viewer=None, track_fn=None, **stub_kw):
    """A real queue panel over the real Segmentation tab; returns a namespace with helpers."""
    from behav3d.napari._queue import ProcessingQueuePanel

    env = syn.page_env(tmp_path, monkeypatch, key, samples=samples, T=T, cell_types=cell_types,
                       viewer=viewer, **stub_kw)
    tracked = []

    def run_batch_tracking(interactive=True, skip_existing=False, block=True, extra_callbacks=None, plan=None,
                           run_params=None, **kw):
        tracked.append(dict(plan=plan, run_params=run_params, **kw))
        if track_fn is not None:
            track_fn(plan=plan, run_params=run_params, extra_callbacks=extra_callbacks, **kw)
        from behav3d.napari._background_runner import fire_extra_callback

        fire_extra_callback(extra_callbacks, "on_done", None)

    cts = [ct for ct, _p in cell_types]
    tracking = SimpleNamespace(panels={ct: None for ct in cts}, plan_members=lambda: {}, scan_plan_items=lambda: [],
                               collect_run_params=lambda: {}, _multicolor_panels={}, _all_organoids_panel=None,
                               run_batch_tracking=run_batch_tracking, _bg=None)
    panel = ProcessingQueuePanel(env.tab, tracking, env.loader)
    msgs = []
    panel._confirm = lambda *a, **k: True
    panel._inform = lambda title, text: msgs.append(text)
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})
    env.panel, env.tracking, env.tracked, env.messages = panel, tracking, tracked, msgs
    return env


def add_seg_step(env, live_preview=None):
    from behav3d.napari._queue_steps import StepType

    page = env.page
    if live_preview is not None:
        page.run_controls.live_preview_box.setChecked(live_preview)
    params = dict(page.get_queue_params())
    step_type = {"apoc": StepType.APOC_SEGMENT, "convpaint": StepType.CONVPAINT_SEGMENT,
                 "pixel_classifier": StepType.SEGMENT, "cellpose_sam": StepType.CELLPOSE_SAM_SEGMENT}[env.key]
    assert env.panel.add_step(step_type, params) is not False
    return env.panel._steps[-1]


def add_track_step(env):
    from behav3d.napari._queue_steps import StepType

    env.panel.add_step(StepType.TRACK, {"run_params": {}})
    return env.panel._steps[-1]


def run_queue(env, timeout=60):
    env.panel._on_run_queue()
    syn.wait_until(lambda: not env.panel.engine.running, timeout, "the queue to finish")
    syn.wait_idle()


# ─────────────────────────────────────────────────────────────────────────────
# K-4
# ─────────────────────────────────────────────────────────────────────────────
def test_k4_queue_unsaved_work(tmp_path, monkeypatch):
    """K-4 · R-4 (A-1): a queue run with unsaved work runs without preview — no layer removed, one
    log line and the row message "no live preview: unsaved work". Cases (a) Pixel Classifier
    session and (b) APOC session through the real queue; (c) dirty editor and (d) an edit in
    progress through a non-interactive session with ``viz_tab``."""
    from napari.components import ViewerModel

    from behav3d.core.run_plan import RunPlan, scan_segmentation_items
    from behav3d.editing.tracked_segments import OpResult
    from behav3d.io.formats.zarr import load_zarr
    from behav3d.napari._segment_editor import TrackedSegmentEditor
    from behav3d.napari._visualization import VisualizationTab

    for case in ("pixel_classifier_session", "apoc_session"):
        env = queue_env(tmp_path / case, monkeypatch, t_delay=0.0)
        layer = env.viewer.add_labels(np.zeros((2, 4, 4), np.int16), name="User Provided Labels (Tumor)")
        if case == "pixel_classifier_session":
            env.tab.pixel_classifier_page.is_session_active = True
        else:
            env.tab.apoc_page._is_session_active = True
        before = [(l.name, id(l)) for l in env.viewer.layers]
        step = add_seg_step(env, live_preview=True)
        run_queue(env)
        assert env.stub.calls, f"{case}: the step ran"
        assert [(l.name, id(l)) for l in env.viewer.layers] == before, f"{case}: no layer removed"
        assert syn.log_text(env.tab).count("no live preview: unsaved work") == 1, f"{case}: one log line"
        assert "no live preview" in step.message, f"{case}: row message {step.message!r}"
        assert not env.answers.unsaved, f"{case}: no dialog for a queue run"
        assert layer in list(env.viewer.layers)

    for case in ("dirty_editor", "edit_in_progress"):
        sub = tmp_path / case
        syn.qapp()
        syn.guard_modals(monkeypatch)
        rec = syn.patch_answers(monkeypatch, manual="overwrite", unsaved="save")
        loader = syn.project(sub, samples=("s1",), T=4)
        z = syn.make_tracked(sub, "s1", "tcell", T=4, md=loader.metadata)
        viewer = ViewerModel()
        viewer.add_labels(load_zarr(z), name=NAME("s1", "tcell tracked segments"))
        tab = syn.seg_tab(monkeypatch, loader, viewer)
        page = syn.ready_page(tab, "apoc")
        editor = TrackedSegmentEditor(viewer, loader, NAME("s1", "tcell tracked segments"))
        f = np.zeros((4, 8, 8), np.uint16)
        f[0, 0, 0] = 9
        editor.buffer.commit(OpResult(name="k4", new_frames={1: f}, affected_labels=[7]))
        if case == "edit_in_progress":
            editor._edit_thread = SimpleNamespace(isRunning=lambda: True, wait=lambda *a: True, quit=lambda: None)
        viz = VisualizationTab(viewer, loader)
        viz._editor = editor
        before = [(l.name, id(l)) for l in viewer.layers]
        row_msgs, logs = [], []
        session = syn.make_session(page, tab, viewer, interactive=False, viz_tab=viz, logs=logs,
                                   extra_callbacks={"on_message": row_msgs.append})
        items = scan_segmentation_items(loader.metadata, loader.output_dir, ["tumor"])
        plan = session.prepare(RunPlan.custom(items, {}), metadata=loader.metadata, out_dir=loader.output_dir,
                               cell_types=["tumor"])
        assert plan is not None, f"{case}: a queue run is not cancelled by unsaved work"
        session.start()
        drv = syn.StubDriver(session.events, ["tumor"])
        try:
            drv.start(drv.prepare_sample(loader.output_dir, "s1", sub / "images/s1/s1.zarr", 4))
            for t in range(4):
                drv.done("s1", t)
            drv.finish("s1")
            session.finish(None)
        finally:
            drv.close()
        assert [(l.name, id(l)) for l in viewer.layers] == before, f"{case}: layers identical"
        assert sum("no live preview: unsaved work" in m for m in logs) == 1, f"{case}: one log line {logs}"
        assert any("no live preview" in m for m in row_msgs), f"{case}: row message {row_msgs}"
        assert not rec.unsaved, f"{case}: no dialog for a queue run"
        assert editor.buffer.is_dirty(), f"{case}: unsaved edits untouched"
        editor._edit_thread = None


# ─────────────────────────────────────────────────────────────────────────────
# K-21
# ─────────────────────────────────────────────────────────────────────────────
def test_k21_queue_preview(tmp_path, monkeypatch):
    """K-21 · R-21 (A-1): a queued step keeps the preview setting it was added with; it shows the
    preview without switching tabs (log + row "Live preview: Stop and Follow latest are on the APOC
    page (Segmentation tab)"); a method switch mid-run doesn't stop it; a viewer holding a user layer
    -> no preview, "viewer in use"; the runner passes ``live_preview=``."""
    from qtpy.QtWidgets import QTabWidget, QWidget

    hint = "Live preview: Stop and Follow latest are on the APOC page (Segmentation tab)"

    # (1) preview on, empty viewer, current tab Analysis, method switched mid-run
    gates = syn.Gates(("s1", None, 2))
    env = queue_env(tmp_path / "on", monkeypatch, per_t_hook=gates)
    tabs = QTabWidget()
    tabs.addTab(env.tab, "Segmentation")
    tabs.addTab(QWidget(), "Analysis")
    tabs.setCurrentIndex(1)
    seen = []
    orig = env.page._on_run_segmentation

    def spy(*a, **k):
        seen.append(k.get("live_preview", "missing"))
        return orig(*a, **k)

    monkeypatch.setattr(env.page, "_on_run_segmentation", spy)
    step = add_seg_step(env, live_preview=True)
    assert "live preview" in step.display_label, step.display_label
    env.panel._on_run_queue()
    gates.wait_reached("s1", None, 2)
    syn.wait_until(lambda: NAME("s1", "Ch0") in syn.layer_names(env.viewer), 5, "preview layers")
    env.tab.method_combo.setCurrentIndex(1)  # the user switches method
    gates.release()
    syn.wait_until(lambda: not env.panel.engine.running, 60, "queue end")
    syn.wait_idle()
    assert tabs.currentIndex() == 1, "the tab is never switched"
    assert seen == [True], f"the runner must pass live_preview=True, got {seen}"
    assert np.asarray(env.viewer.layers[NAME("s2", "Ch0")].data).shape[0] == 6, "updates continued"
    assert syn.log_text(env.tab).count(hint) == 1
    assert hint in step.message, step.message

    # (2) step added with preview off, box ticked afterwards, empty viewer -> no preview
    #     (empty viewer: a run that read the live checkbox instead of the step's setting would preview)
    env = queue_env(tmp_path / "off", monkeypatch, t_delay=0.0)
    seen = []
    orig = env.page._on_run_segmentation

    def spy_off(*a, **k):
        seen.append(k.get("live_preview", "missing"))
        return orig(*a, **k)

    monkeypatch.setattr(env.page, "_on_run_segmentation", spy_off)
    step = add_seg_step(env, live_preview=False)
    env.page.run_controls.live_preview_box.setChecked(True)
    assert syn.layer_names(env.viewer) == [], "the viewer starts empty"
    run_queue(env)
    assert seen == [False], f"the runner must pass the step's live_preview=False, got {seen}"
    assert syn.layer_names(env.viewer) == [], \
        f"no layers after a step added without preview: {syn.layer_names(env.viewer)}"

    # (3) preview on, viewer holds the user's layer "tracks" -> untouched, "viewer in use"
    env = queue_env(tmp_path / "busy", monkeypatch, t_delay=0.0)
    env.viewer.add_image(np.zeros((2, 4, 4)), name="tracks")
    before = [(l.name, id(l)) for l in env.viewer.layers]
    step = add_seg_step(env, live_preview=True)
    run_queue(env)
    assert [(l.name, id(l)) for l in env.viewer.layers] == before
    assert "viewer in use" in step.message, step.message

    # (4) only earlier preview layers in the viewer -> preview shown
    env = queue_env(tmp_path / "prev", monkeypatch, t_delay=0.0)
    from behav3d.napari._live_preview import PREVIEW_KEY, viewer_is_free

    old = env.viewer.add_image(np.zeros((2, 4, 4)), name=NAME("old", "Ch0"))
    old.metadata[PREVIEW_KEY] = True
    assert viewer_is_free(env.viewer)
    step = add_seg_step(env, live_preview=True)
    run_queue(env)
    assert NAME("s2", "Ch0") in syn.layer_names(env.viewer), "preview shown over earlier preview layers"
    env.viewer.add_image(np.zeros((2, 4, 4)), name="tracks")
    assert not viewer_is_free(env.viewer)
