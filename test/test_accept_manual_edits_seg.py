"""Acceptance check for the manual-edit warning before segmentation runs (spec R-28, D21-D22).

Synthetic project: 3 samples, T=5, the s2 tcell tracked zarr carries an edit record with frames
[1, 3] saved at 2026-12-20T13:32:00+00:00; the test's local zone is Europe/Amsterdam, so the row
reads "saved 2026-12-20 14:32". The pages are real; the backend is the stub run (it honours the
plan, incl. explicit exclusions) except where the backend's own rule is the subject: real APOC for
the main Cancel / Skip / Overwrite case, the real Cellpose-SAM backend with the fake sidecar and
the real Cellpose v3 backend (model inference patched) for the B25 cases. ``ask_manual_edits`` and
``ask_unsaved_work`` are patched where they are bound and record their calls; the existing-outputs
prompt is answered through ``prompt_run_plan``.

Every case runs on its own and failures are collected, so the report names each broken case.
New modules are imported inside the cases.
"""
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn

S3 = ("s1", "s2", "s3")
WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)
ROW = "s2 · tcell tracked segments · 2 frames edited · saved 2026-12-20 14:32"
TITLE = "Edited tracked segments will no longer match"
MC = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))


def _mtime(path):
    p = Path(path)
    if not p.exists():
        return None
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return max((f.stat().st_mtime_ns for f in files), default=None)


def _env(tmp, monkeypatch, key="apoc", samples=S3, cts=syn.CELL_TYPES, segs=True, edited=(("s2", "tcell"),),
         manual="cancel", unsaved="no_preview", plan_choice="overwrite", journal=True, **kw):
    env = syn.page_env(tmp, monkeypatch, key, samples=samples, T=5, cell_types=cts, manual=manual,
                       unsaved=unsaved, plan_choice=plan_choice, **kw)
    md = env.loader.metadata
    env.segs, env.tracked = {}, {}
    for s in samples:
        for ct, p in cts:
            env.segs[(s, ct)] = syn.segments_path(env.out, s, ct)
            if segs:
                syn.make_segments(env.out, s, ct, T=5, md=md, prefix=p, journal=journal)
            env.tracked[(s, ct)] = syn.make_tracked(env.out, s, ct, T=5, md=md, prefix=p)
    for s, ct in edited:
        syn.record_edits(env.tracked[(s, ct)], [1, 3], WHEN)
    md.to_csv(env.csv, index=False)
    env.loader.metadata = md
    syn.pump(20)
    return env


def _run(env, **kw):
    syn.run_page(env.page, env.key, **kw)
    syn.wait_idle(60)
    syn.pump(50)


def _rows(env):
    return [c["rows_text"] for c in env.answers.manual]


def _log(env):
    return syn.log_text(env.tab).replace("\u00a0", " ")


def _custom_plan(actions):
    """prompt_run_plan answer: ``RunPlan.custom`` with ``actions[(s, ct)]`` (default SKIP)."""
    from behav3d.core.run_plan import Action, RunPlan

    def choose(items):
        return "run", RunPlan.custom(items, {it.key: actions.get(it.key, Action.SKIP) for it in items})

    return choose


def _cellpose_stub(calls):
    """Stand-in for ``cellpose_prediction.run_cellpose_segmentation``: writes segments for every
    sample whose plan action is not SKIP; returns ``(metadata, summary)``."""
    def run(output_dir, metadata, pretrained_model_dir, input_channels, label_name="tcell",
            timepoint_range=None, channel_labels_config=None, progress_cb=None, plan=None, **kw):
        from behav3d.core.run_plan import Action

        calls.append(dict(plan=plan, label_name=label_name))
        md = metadata.copy()
        summary = {"processed": [], "skipped": []}
        for idx, row in md.iterrows():
            s = str(row["sample_name"])
            if plan is not None and plan.action(s, label_name) is Action.SKIP:
                summary["skipped"].append(s)
                continue
            p = syn.segments_path(output_dir, s, label_name)
            syn.write_label_zarr(p, 5)
            for t in range(5):
                syn.write_cube(p, t, 50 + t)
            col = f"im_{label_name}_segments_image_path"
            if col not in md.columns:
                md[col] = None
            md[col] = md[col].astype("object")
            md.at[idx, col] = str(p)
            summary["processed"].append(s)
        return md, summary

    return run


def _cellpose_page(env, monkeypatch, calls):
    from behav3d.preprocessing.segmentation import cellpose_prediction as cp

    monkeypatch.setattr(cp, "run_cellpose_segmentation", _cellpose_stub(calls))
    page = env.tab.cellpose_page
    model_dir = env.out / "cellpose_model"
    model_dir.mkdir(exist_ok=True)
    return page, str(model_dir)


def test_k28_segmentation_warning(tmp_path, monkeypatch):
    """K-28 · R-28 (A-6): the manual-edit warning before every segmentation run that rewrites
    segments an edited tracked zarr was made from (all R-28 cases, incl. B1, B3, B4, B8, B9, B10,
    B25, B27, B28); rows, Cancel/Skip/Overwrite effects, no warning for resume or untouched units."""
    from behav3d.core.manual_edits import format_row, read_record  # noqa: F401  (import first)

    monkeypatch.setenv("TZ", "Europe/Amsterdam")
    time.tzset()
    failures, skipped = [], []

    def case(fn):
        name = fn.__name__
        sub = tmp_path / name
        sub.mkdir()
        mp = pytest.MonkeyPatch()
        try:
            fn(sub, mp)
        except pytest.skip.Exception as e:
            skipped.append(f"{name}: {e}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{name}: {type(e).__name__}: {e}")
        finally:
            try:
                syn.wait_idle(30)
            except AssertionError:
                pass
            mp.undo()
        return fn

    # ── main case with real APOC (CPU or any OpenCL device) ──────────────────
    @case
    def apoc_real_cancel_skip_overwrite(sub, mp):
        import test_accept_backends as tb
        from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

        loader = tb.apoc_project(sub, S3, 4, with_dead=False)
        md = run_apoc_segmentation(loader.output_dir, loader.metadata.copy(), "")
        tracked = syn.make_tracked(loader.output_dir, "s2", "tcell", T=4, zyx=(10, 40, 40), md=md)
        syn.record_edits(tracked, [1, 3], WHEN)
        md.to_csv(loader.metadata_csv_path, index=False)
        loader.metadata = md
        syn.guard_modals(mp)
        ans = syn.patch_answers(mp, manual="cancel", unsaved="no_preview")
        syn.patch_run_plan(mp, "overwrite")
        tab = syn.seg_tab(mp, loader)
        page = syn.ready_page(tab, "apoc")
        segs = {s: syn.segments_path(loader.output_dir, s, "tcell") for s in S3}
        all_segs = [p for p in Path(loader.output_dir, "images").rglob("*_segments.zarr")]
        d0 = syn.digests(all_segs)

        syn.run_page(page, "apoc")
        syn.wait_idle(120)
        assert len(ans.manual) == 1, f"one warning, got {len(ans.manual)}"
        assert ans.manual[0]["rows_text"] == [ROW], ans.manual[0]["rows_text"]
        assert ans.manual[0].get("kind") == "segmentation", ans.manual[0].get("kind")
        assert syn.digests(all_segs) == d0, "Cancel: every segments zarr byte-identical"

        ans.manual.clear()
        ans.answers.manual = "skip"
        m0 = {s: _mtime(p) for s, p in segs.items()}
        syn.run_page(page, "apoc")
        syn.wait_idle(180)
        assert syn.tree_digest(segs["s2"]) == d0[str(segs["s2"])], "Skip: s2 tcell byte-identical"
        assert _mtime(segs["s1"]) != m0["s1"] and _mtime(segs["s3"]) != m0["s3"], "Skip: s1 and s3 rewritten"
        log = syn.log_text(tab).replace("\u00a0", " ")
        assert "s2 · tcell" in log, "Skip: the log names s2 · tcell"

        ans.answers.manual = "overwrite"
        m1 = _mtime(segs["s2"])
        syn.run_page(page, "apoc")
        syn.wait_idle(180)
        assert _mtime(segs["s2"]) != m1, "Overwrite anyway: s2 rewritten"
        assert "Overwriting manual edits: s2 · tcell" in syn.log_text(tab).replace("\u00a0", " ")

    @case
    def tumor_only_no_dialog(sub, mp):
        env = _env(sub, mp)
        _run(env, only_cell_types=["tumor"])
        assert env.answers.manual == [], f"tumor only: no warning, got {_rows(env)}"
        assert env.stub.calls, "the tumor run went ahead"

    @case
    def skip_and_resume_no_dialog(sub, mp):
        env = _env(sub, mp, plan_choice="skip")
        _run(env)
        assert env.answers.manual == [], f"Skip & Resume: no warning, got {_rows(env)}"

    @case
    def unreadable_record(sub, mp):
        env = _env(sub, mp)
        syn.corrupt_record(env.tracked[("s2", "tcell")])
        _run(env)
        assert _rows(env) == [["s2 · tcell tracked segments · edit record unreadable"]], _rows(env)

    @case
    def all_edited_nothing_to_run(sub, mp):
        env = _env(sub, mp, manual="skip", edited=[(s, ct) for s in S3 for ct, _ in syn.CELL_TYPES])
        d0 = syn.digests(env.segs.values())
        _run(env)
        assert len(env.answers.manual) == 1
        assert not env.stub.processed, "nothing may run"
        assert "Nothing to run: all selected samples have manual edits" in _log(env)
        assert syn.digests(env.segs.values()) == d0

    @case
    def title_is_segmentation_kind(sub, mp):
        from qtpy.QtWidgets import QWidget

        from behav3d.napari import _run_dialogs as rd

        syn.qapp()
        parent = QWidget()  # kept referenced until the text is read (a temporary parent takes the box with it)
        box = rd.make_manual_edits_box(parent, "segmentation", [ROW])
        assert TITLE in box.text(), f"title {TITLE!r} missing"
        parent.deleteLater()

    @case
    def pixel_classifier_skip_whole_sample(sub, mp):
        env = _env(sub, mp, key="pixel_classifier", manual="skip")
        tumor2 = env.segs[("s2", "tumor")]
        d0 = syn.tree_digest(tumor2)
        m1 = _mtime(env.segs[("s1", "tumor")])
        _run(env)
        assert len(env.answers.manual) == 1, "warning shown"
        assert syn.tree_digest(tumor2) == d0, "Pixel Classifier Skip: s2 tumor segments also unchanged"
        assert _mtime(env.segs[("s1", "tumor")]) != m1, "s1 rewritten"

    @case
    def cellpose_v3_run_action(sub, mp):
        from behav3d.core.run_plan import Action

        env = _env(sub, mp, plan_choice=_custom_plan({("s2", "tcell"): Action.RUN}))
        calls = []
        page, model = _cellpose_page(env, mp, calls)
        page.run_batch_cellpose(interactive=True, block=False, cell_type_override="tcell", model_path_override=model)
        syn.wait_idle()
        assert _rows(env) == [[ROW]], f"Cellpose v3, action RUN on s2 tcell: rows {_rows(env)}"

    @case
    def cellpose_v3_mark_after_run(sub, mp):
        env = _env(sub, mp, manual="overwrite")
        calls = []
        page, model = _cellpose_page(env, mp, calls)
        page.run_batch_cellpose(interactive=True, block=False, cell_type_override="tcell", model_path_override=model)
        syn.wait_idle()
        syn.pump(100)
        rec = read_record(env.tracked[("s2", "tcell")])
        assert syn.rec_field(rec, "segments_replaced_at"), "Cellpose v3: mark written after its run (B28)"
        env.answers.manual.clear()
        page.run_batch_cellpose(interactive=True, block=False, cell_type_override="tcell", model_path_override=model)
        syn.wait_idle()
        assert env.answers.manual == [], "no second warning after the mark"

    @case
    def pc_stale_markers(sub, mp):
        from behav3d.core.run_plan import ALL_CELL_TYPES, Action

        env = _env(sub, mp, key="pixel_classifier", plan_choice=_custom_plan({("s2", ALL_CELL_TYPES): Action.RUN}))
        d = env.out / "images" / "s2"
        for t in range(2):
            (d / f".seg_done_{t:06d}").write_text("")
        assert not (d / ".seg_processing").exists()
        _run(env)
        assert len(env.answers.manual) == 1 and any("s2 · tcell" in r for r in env.answers.manual[0]["rows_text"]), \
            f"stale markers + RUN: warning expected, got {_rows(env)}"

    @case
    def missing_segments_dialog_then_skip(sub, mp):
        env = _env(sub, mp, segs=False, manual="skip")
        t0 = syn.tree_digest(env.tracked[("s2", "tcell")])
        _run(env)
        assert env.prompts == [], "no outputs prompt (nothing exists)"
        assert len(env.answers.manual) == 1, "missing segments: warning shown"
        assert not env.segs[("s2", "tcell")].exists(), "Skip: s2 tcell segments still absent (B3)"
        assert syn.tree_digest(env.tracked[("s2", "tcell")]) == t0

    @case
    def multicolor_family_member(sub, mp):
        env = _env(sub, mp, cts=MC, edited=(("s2", "rg_2_multicolor"),))
        _run(env, only_cell_types=["rg_1_multicolor"])
        rows = sum(_rows(env), [])
        assert any(r.startswith("s2 · rg_2_multicolor") for r in rows), f"family member listed: {rows}"

    @case
    def multicolor_merged(sub, mp):
        env = _env(sub, mp, cts=MC, edited=(), manual="skip")
        merged = syn.make_tracked(env.out, "s2", "rg_merged", T=5)
        syn.record_edits(merged, [1, 3], WHEN)
        red2 = env.segs[("s2", "rg_1_multicolor")]
        d0 = syn.tree_digest(red2)
        _run(env, only_cell_types=["rg_1_multicolor"])
        rows = sum(_rows(env), [])
        assert any(r.startswith("s2 · rg_merged tracked segments") for r in rows), f"merged row: {rows}"
        assert syn.tree_digest(red2) == d0, "Skip: s2 red segments byte-identical"

    @case
    def cell_type_only_run(sub, mp):
        env = _env(sub, mp)
        _run(env, only_cell_types=["tcell"])
        assert _rows(env) == [[ROW]], f"cell-type-only run: rows {_rows(env)}"

    @case
    def overlap_other_sample_untouched(sub, mp):
        from behav3d.core.run_plan import Action

        env = _env(sub, mp, cts=MC, edited=(("s2", "rg_2_multicolor"),),
                   plan_choice=_custom_plan({("s1", "rg_1_multicolor"): Action.OVERWRITE}))
        # Every sample's segments are complete for APOC (its mask too), so the plan's SKIP for s2 and
        # s3 holds and only s1 is segmented in this run (without the mask APOC sees PARTIAL and
        # resumes s2, which is then legitimately cleaned).
        from behav3d.core.run_plan import segmentation_output_path
        from behav3d.preprocessing.segmentation.segment_journal import journal_path, new_journal, write_journal

        for s in S3:
            for ct, _ in MC:
                m = segmentation_output_path(env.out, s, ct, "mask")
                syn.write_label_zarr(m, 5)
                write_journal(journal_path(m), new_journal("synthetic", (5, 4, 8, 8), "uint16", done=list(range(5))))
        s2 = [env.segs[("s2", ct)] for ct, _ in MC]
        d0 = syn.digests(s2)
        _run(env, only_cell_types=["rg_1_multicolor"])
        assert env.answers.manual == [], f"s2 not segmented: no warning, got {_rows(env)}"
        assert syn.digests(s2) == d0, "s2 segments byte-identical (cleanup only on samples run now, B4)"

    @case
    def sam_journal_less_run(sub, mp):
        from behav3d.core.run_plan import Action

        env = _env(sub, mp, key="cellpose_sam", journal=False,
                   plan_choice=_custom_plan({("s2", "tcell"): Action.RUN}))
        _run(env)
        rows = sum(_rows(env), [])
        assert any(r.startswith("s2 · tcell") for r in rows), f"SAM journal-less RUN: warning expected, got {rows}"

    def _editor_session(sub, mp, live_preview, unsaved="no_preview", manual="cancel", record=False):
        from napari.components import ViewerModel

        from behav3d.core.run_plan import RunPlan, scan_segmentation_items
        from behav3d.editing.tracked_segments import OpResult
        from behav3d.io.formats.zarr import load_zarr
        from behav3d.napari._segment_editor import TrackedSegmentEditor
        from behav3d.napari._visualization import VisualizationTab

        viewer = ViewerModel()
        env = _env(sub, mp, viewer=viewer, edited=(("s2", "tcell"),) if record else (), manual=manual,
                   unsaved=unsaved)
        layer = f"s2 {syn.NDASH} tcell tracked segments"
        viewer.add_labels(load_zarr(env.tracked[("s2", "tcell")]), name=layer)
        ed = TrackedSegmentEditor(viewer, env.loader, layer)
        f = np.zeros((4, 8, 8), np.uint16)
        f[0, 0, 0] = 9
        ed.buffer.commit(OpResult(name="synthetic edit", new_frames={2: f}, affected_labels=[7]))
        viz = VisualizationTab(viewer, env.loader)
        viz._editor = ed
        session = syn.make_session(env.page, env.tab, viewer, live_preview=live_preview, viz_tab=viz)
        items = scan_segmentation_items(env.loader.metadata, env.out, ["tumor", "tcell"])
        plan = session.prepare(RunPlan.overwrite_all(items), metadata=env.loader.metadata, out_dir=env.out,
                               cell_types=["tumor", "tcell"])
        return env, session, plan, ed

    @case
    def unsaved_editor_row(sub, mp):
        for live in (True, False):
            env, session, plan, _ed = _editor_session(sub / str(live), mp, live)
            rows = sum(_rows(env), [])
            assert "s2 · tcell tracked segments · unsaved edits" in rows, f"preview {live}: rows {rows}"

    @case
    def overwrite_then_cancel_unsaved(sub, mp):
        env = _env(sub, mp, manual="overwrite", unsaved="cancel")
        env.page._is_session_active = True  # an open labeling session = unsaved work
        _run(env)
        assert len(env.answers.manual) == 1 and len(env.answers.unsaved) == 1
        assert not env.stub.calls, "Cancel in the unsaved-work dialog: nothing runs"
        rec = read_record(env.tracked[("s2", "tcell")])
        assert not syn.rec_field(rec, "segments_replaced_at"), "no mark when nothing ran"
        env.page._is_session_active = False
        env.answers.manual.clear()
        env.answers.answers.manual = "cancel"
        _run(env)
        assert len(env.answers.manual) == 1, "the next run warns again"

    @case
    def mark_timing_and_next_save(sub, mp):
        gates = syn.Gates(("s1", None, 0))
        env = _env(sub, mp, manual="overwrite", per_t_hook=gates)
        syn.run_page(env.page, "apoc")
        gates.wait_reached("s1", None, 0)
        rec = read_record(env.tracked[("s2", "tcell")])
        assert not syn.rec_field(rec, "segments_replaced_at"), "no mark before s2 starts (B9)"
        gates.release()
        syn.wait_idle()
        syn.pump(100)
        rec = read_record(env.tracked[("s2", "tcell")])
        assert syn.rec_field(rec, "segments_replaced_at"), "mark written once s2 started"
        assert syn.rec_field(rec, "frames") == [1, 3], "the mark keeps the frames"
        env.answers.manual.clear()
        env.stub.per_t_hook = None
        _run(env)
        assert env.answers.manual == [], "a second run on s2: no warning"
        syn.record_edits(env.tracked[("s2", "tcell")], [4], datetime.now(timezone.utc))
        _run(env)
        assert len(env.answers.manual) == 1, "a save after the mark: the next run warns again"

    @case
    def europe_amsterdam_time(sub, mp):
        from behav3d.core.manual_edits import EditedUnit

        z = syn.make_tracked(sub, "s2", "tcell", T=5)
        syn.record_edits(z, [1, 3], WHEN)
        unit = EditedUnit("s2", "tcell", z, read_record(z), ())
        row = format_row(unit).replace("\u00a0", " ")
        assert row == ROW, f"{row!r} != {ROW!r} (local zone Europe/Amsterdam)"

    @case
    def b25_sam_real_skip_missing(sub, mp):
        syn.install_fake_sidecar(mp)
        env = _env(sub, mp, key="cellpose_sam", manual="skip", stub=False)
        syn.fake_sidecar_config(env.out, frame_s=0.01)
        import shutil

        shutil.rmtree(env.segs[("s2", "tcell")])
        t0 = syn.tree_digest(env.tracked[("s2", "tcell")])
        _run(env)
        syn.wait_idle(120)
        assert len(env.answers.manual) == 1, "warning shown"
        assert not env.segs[("s2", "tcell")].exists(), "Skip: s2 tcell segments still absent (B25)"
        assert syn.tree_digest(env.tracked[("s2", "tcell")]) == t0

    @case
    def b25_cellpose_v3_backend_skip_missing(sub, mp):
        from behav3d.core.run_plan import RunPlan, scan_segmentation_items
        from behav3d.preprocessing.segmentation import cellpose_prediction as cp

        loader = syn.project(sub, samples=S3, T=5)
        for s in ("s1", "s3"):
            syn.make_segments(sub, s, "tcell", T=5, md=loader.metadata)

        def fake_pred(image=None, masks_outpath=None, **kw):
            syn.write_label_zarr(masks_outpath, image.shape[0], tuple(image.shape[-3:]))
            return None, None

        mp.setattr(cp, "run_cellpose_prediction", fake_pred)
        items = scan_segmentation_items(loader.metadata, sub, ["tcell"])
        plan = RunPlan.overwrite_all(items).excluding({("s2", "tcell")})
        cp.run_cellpose_segmentation(sub, loader.metadata.copy(), str(sub), ["tcell1"], label_name="tcell",
                                     channel_labels_config={"channel_labels": {0: "tcell1"}}, plan=plan)
        assert not syn.segments_path(sub, "s2", "tcell").exists(), \
            "Cellpose v3: an excluded unit with missing masks stays absent (B25)"

    @case
    def b27_editor_save_during_run_keeps_mark(sub, mp):
        env, session, plan, ed = _editor_session(sub, mp, live_preview=False, manual="overwrite",
                                                 unsaved="save", record=True)
        assert plan is not None
        session.start()
        drv = syn.StubDriver(session.events, ["tumor", "tcell"])
        try:
            ed._on_save()  # editor save during the run (frames 2 added)
            st = drv.prepare_sample(env.out, "s2", Path(env.out) / "images" / "s2" / "s2.zarr", 5,
                                    index=0, n_samples=1, create=False)
            drv.start(st)
            drv.done("s2", 0)
            drv.finish("s2")
            syn.pump(200)
            session.finish(None)
        finally:
            drv.close()
        rec = read_record(env.tracked[("s2", "tcell")])
        assert 2 in (syn.rec_field(rec, "frames") or []), f"record keeps the new frames: {rec}"
        assert syn.rec_field(rec, "segments_replaced_at"), f"record keeps the mark: {rec}"

    monkeypatch.undo()  # restores TZ (and the rest) before re-reading the zone
    time.tzset()
    assert not failures, "\n".join(failures + [f"(skipped) {s}" for s in skipped])
