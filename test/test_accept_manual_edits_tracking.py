"""Acceptance check for the manual-edit warning before tracking, import and "Rebuild merged"
(spec R-29, D21-D22).

Real ``TrackingTab`` / panels, real ``_ImportTrackingPage`` and real ``VisualizationTab``. The
tracker itself is a stub at ``CellTypeTrackingPanel._run_tracking_for`` that asks the real
``prepare_tracking_sample`` (so the backends' honouring of an exclusion, B25, is what is tested)
and writes a fresh tracked zarr (value 99) for every sample it must run. The joint All-Organoids
run is stubbed at ``propagation_tracking.run_propagation_tracking`` for the dialog cases and run
for real (``run_propagation_tracking_all_organoids``) for its B25 case. Multicolor merges use the
real ``combine_multicolor_tracked_outputs``.

Synthetic data only. "or" is used literally as an organoid cell-type name for the spec's
"s2 split organoid file 'or'" (see T0.md). New modules are imported inside the cases.
"""
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn

S3 = ("s1", "s2", "s3")
WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)
TRACK_TEXT = "Tracking replaces the tracked segments, including these edits."
LOST = "Manual edits will be lost"
MC = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))
ORG = (("or", "or"), ("tumor", "or"), ("tcell", "im"))


def _mtime(path):
    p = Path(path)
    if not p.exists():
        return None
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return max((f.stat().st_mtime_ns for f in files), default=None)


def _prefix(md, ct):
    for c in md.columns:
        if c.endswith(f"_{ct}_line_condition"):
            return c.split("_", 1)[0]
    return "ot"


def _tracking_stub(calls):
    def _run_tracking_for(self, cell_type, overwrite=False, params=None, progress_cb=None, plan=None):
        import zarr

        from behav3d.core.run_plan import segments_path_for, tracking_paths, zarr_n_timepoints
        from behav3d.preprocessing.tracking import prepare_tracking_sample

        md = self.metadata_loader.metadata.copy()
        out = Path(self.metadata_loader.output_dir)
        prefix = _prefix(md, cell_type)
        for idx, row in md.iterrows():
            s = str(row["sample_name"])
            z, c = tracking_paths(out, s, cell_type)
            seg = segments_path_for(row, cell_type)
            if seg is None:
                continue
            if not prepare_tracking_sample(sample_name=s, cell_type=cell_type, tracked_img_outpath=z,
                                           tracked_csv_outpath=c, segments_path=seg, overwrite=overwrite,
                                           plan=plan, log=lambda *a, **k: None):
                continue
            calls.append((s, cell_type))
            T = zarr_n_timepoints(seg) or 5
            shape = tuple(zarr.open_array(str(seg), mode="r").shape[1:])
            syn.write_label_zarr(z, T, shape)
            for t in range(T):
                syn.write_cube(z, t, 99)
            Path(c).parent.mkdir(parents=True, exist_ok=True)
            Path(c).write_text("TrackID,SegmentID,Time,Position X,Position Y,Position Z\n"
                               + "".join(f"1,99,{t},1.5,1.5,1.5\n" for t in range(T)))
            for col, val in ((f"{prefix}_{cell_type}_tracks_image_path", str(z)),
                             (f"{prefix}_{cell_type}_tracks_csv_path", str(c))):
                if col not in md.columns:
                    md[col] = None
                md[col] = md[col].astype("object")
                md.at[idx, col] = val
        self.metadata_loader.metadata = md
        return md

    return _run_tracking_for


def _shift_cube(path, T, zyx=(4, 8, 8), value=8):
    """Rewrite the tracked frames with the cube at (0:4, 4:8, 4:8) (no overlap with make_tracked's)."""
    import zarr

    arr = zarr.open_array(str(path), mode="r+")
    for t in range(T):
        f = np.zeros(zyx, np.uint16)
        f[0:4, 4:8, 4:8] = value
        arr[t] = f


def _project(sub, mp, cts=syn.CELL_TYPES, samples=S3, edited=(("s2", "tcell"),), manual="skip",
             plan_choice="overwrite", track_T=5):
    loader = syn.project(sub, samples=samples, T=5, cell_types=cts)
    md = loader.metadata
    env = type("Env", (), {})()
    env.loader, env.out, env.csv = loader, Path(loader.output_dir), Path(loader.metadata_csv_path)
    env.segs, env.tracked = {}, {}
    for s in samples:
        for ct, p in cts:
            env.segs[(s, ct)] = syn.make_segments(env.out, s, ct, T=5, md=md, prefix=p)
            env.tracked[(s, ct)] = syn.make_tracked(env.out, s, ct, T=track_T, md=md, prefix=p)
    for s, ct in edited:
        syn.record_edits(env.tracked[(s, ct)], [1, 3], WHEN)
    md.to_csv(env.csv, index=False)
    env.shown = syn.guard_modals(mp)
    env.answers = syn.patch_answers(mp, manual=manual, unsaved="no_preview")
    env.prompts = syn.patch_run_plan(mp, plan_choice)
    env.calls = []
    from behav3d.napari._tracking import CellTypeTrackingPanel

    mp.setattr(CellTypeTrackingPanel, "_run_tracking_for", _tracking_stub(env.calls))
    return env


def _tracking_tab(env, viewer=None):
    from napari.components import ViewerModel

    from behav3d.napari._tracking import TrackingTab

    syn.qapp()
    tab = TrackingTab(viewer or ViewerModel(), env.loader)
    tab._rebuild_tabs()
    syn.pump(20)
    return tab


def _rows(env):
    return [c["rows_text"] for c in env.answers.manual]


_BOX_PARENT = []  # one parent widget, kept alive so Qt never deletes a box before it is read


def _box_text(kind, rows, single_file=False):
    from qtpy.QtWidgets import QWidget

    from behav3d.napari import _run_dialogs as rd

    syn.qapp()  # a QWidget needs the QApplication first
    if not _BOX_PARENT:
        _BOX_PARENT.append(QWidget())
    box = rd.make_manual_edits_box(_BOX_PARENT[0], kind, rows, single_file=single_file)
    return box, (box.text() + "\n" + box.informativeText()).replace("\u00a0", " ")


def test_k29_tracking_import_rebuild(tmp_path, monkeypatch):
    """K-29 · R-29 (A-6): warning before tracking (single cell type, joint All-Organoids,
    multicolor), "Rebuild merged" and tracked-zarr import; Skip keeps edited tracked zarrs and their
    records; Overwrite removes the record; import is one question with two buttons and strips a
    copied-in record (B17, B32); editor prompt first; no warning for resume/CSV-only; B2, B3, B7,
    B25, B30 cases."""
    from behav3d.core.manual_edits import read_record  # noqa: F401  (import first)

    failures, skipped = [], []

    def case(fn):
        sub = tmp_path / fn.__name__
        sub.mkdir()
        mp = pytest.MonkeyPatch()
        try:
            fn(sub, mp)
        except pytest.skip.Exception as e:
            skipped.append(f"{fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{fn.__name__}: {type(e).__name__}: {e}")
        finally:
            try:
                syn.wait_idle(30)
            except AssertionError:
                pass
            mp.undo()
        return fn

    @case
    def texts_and_titles(sub, mp):
        row = "s2 · tcell tracked segments · 2 frames edited · saved 2026-12-20 14:32"
        for kind, want in (("tracking", TRACK_TEXT), ("import", "Importing replaces"),
                           ("rebuild_merged", "Rebuilding replaces")):
            _box, text = _box_text(kind, [row])
            assert LOST in text, f"{kind}: title {LOST!r}"
            assert want in text, f"{kind}: {want!r}"

    @case
    def single_cell_type_skip_then_overwrite(sub, mp):
        env = _project(sub, mp, manual="skip")
        tab = _tracking_tab(env)
        z2, z1 = env.tracked[("s2", "tcell")], env.tracked[("s1", "tcell")]
        d2, m1 = syn.tree_digest(z2), _mtime(z1)
        tab.panels["tcell"]._on_run_clicked()
        syn.wait_idle()
        assert len(env.answers.manual) == 1, f"one warning, got {len(env.answers.manual)}"
        assert env.answers.manual[0].get("kind") == "tracking", env.answers.manual[0].get("kind")
        assert syn.tree_digest(z2) == d2, "Skip: s2 tracked zarr byte-identical"
        assert read_record(z2) is not None, "Skip: record present"
        assert _mtime(z1) != m1, "s1 retracked"
        env.answers.answers.manual = "overwrite"
        env.answers.manual.clear()
        tab.panels["tcell"]._on_run_clicked()
        syn.wait_idle()
        assert ("s2", "tcell") in env.calls, "Overwrite anyway: s2 retracked"
        assert syn.raw_record(z2) is None, "Overwrite anyway: no record left"

    def _import_page(env):
        from behav3d.napari._tracking import _ImportTrackingPage

        page = _ImportTrackingPage("tcell", "immune", env.loader)
        page.show()
        syn.pump(50)
        if not page._rows:
            page._rebuild()
            syn.pump(50)
        return page

    @case
    def import_single_file(sub, mp):
        env = _project(sub, mp, manual="cancel")
        page = _import_page(env)
        src = syn.make_tracked(sub / "elsewhere", "x", "tcell", T=5, value=5)
        syn.record_edits(src, [0], WHEN)  # a copied-in record must not survive
        dest = env.tracked[("s2", "tcell")]
        d0 = syn.tree_digest(dest)
        page._rows["s2"]["path_edit"].setText(str(src))
        page._process_single("s2", 1)
        syn.pump(50)
        assert len(env.answers.manual) == 1, "import onto an edited file: one warning"
        call = env.answers.manual[0]
        assert call.get("kind") == "import" and call.get("single_file"), f"import, single file: {call}"
        assert not [s for s in env.shown if "Overwrite existing tracking" in s[1]], \
            "exactly one question: no 'Overwrite existing tracking?'"
        assert syn.tree_digest(dest) == d0, "Cancel: s2 unchanged"
        env.answers.answers.manual = "overwrite"
        page._process_single("s2", 1)
        syn.pump(50)
        assert int(np.asarray(syn.read_frame(dest, 0)).max()) == 5, "imported"
        assert syn.raw_record(dest) is None, "the imported file has no record (B17)"
        box, _ = _box_text("import", call["rows_text"], single_file=True)
        assert len(box.buttons()) == 2, "single-file import: 2 buttons"

    @case
    def import_onto_itself_keeps_record(sub, mp):
        env = _project(sub, mp, manual="overwrite")
        page = _import_page(env)
        dest = env.tracked[("s2", "tcell")]
        page._rows["s2"]["path_edit"].setText(str(dest))
        page._process_single("s2", 1)
        syn.pump(50)
        assert read_record(dest) is not None, "re-import of an edited zarr onto itself keeps its record (B32)"

    @case
    def all_organoids_joint(sub, mp):
        from behav3d.core.run_plan import ALL_ORGANOIDS, Action, all_organoids_paths
        from behav3d.napari._tracking import AllOrganoidsPropagationPanel
        from behav3d.preprocessing.tracking import propagation_tracking as pt

        env = _project(sub, mp, cts=ORG, edited=(("s2", "or"),), manual="skip")
        orgs = ["or", "tumor"]
        for s in S3:
            p = all_organoids_paths(env.out, s, orgs)
            syn.make_tracked(env.out, s, ALL_ORGANOIDS, T=5)
            assert Path(p["combined_img"]).exists()
        ran = []

        def stub(metadata=None, output_dir=None, cell_type=None, overwrite=False, plan=None, all_organoids=False,
                 progress_cb=None, **kw):
            for _, row in metadata.iterrows():
                s = str(row["sample_name"])
                if plan is not None and plan.action(s, ALL_ORGANOIDS) is Action.SKIP:
                    continue
                ran.append(s)
                p = all_organoids_paths(output_dir, s, orgs)
                for z in [p["combined_img"]] + [v["img"] for v in p["split"].values()]:
                    syn.write_label_zarr(z, 5)
                    syn.write_cube(z, 0, 77)
            return metadata

        mp.setattr(pt, "run_propagation_tracking", stub)
        p2 = all_organoids_paths(env.out, "s2", orgs)
        files = [p2["combined_img"]] + [v["img"] for v in p2["split"].values()]
        d0 = syn.digests(files)
        panel = AllOrganoidsPropagationPanel(orgs, env.loader, lambda *a: None, None, lambda *a: None)
        panel._on_run_clicked()
        syn.wait_idle()
        rows = sum(_rows(env), [])
        assert any(r.startswith("s2 · or") for r in rows), f"rows {rows}"
        assert "s2" not in ran and "s1" in ran, f"Skip: item (s2, all organoids) skipped; ran {ran}"
        assert syn.digests(files) == d0, "combined and split files byte-identical"

    @case
    def all_organoids_backend_b25(sub, mp):
        from behav3d.core.run_plan import ALL_ORGANOIDS, RunPlan, all_organoids_paths, scan_all_organoids_items
        from behav3d.preprocessing.tracking.propagation_tracking_all_organoids import (
            run_propagation_tracking_all_organoids)

        env = _project(sub, mp, cts=ORG, samples=("s2",), edited=(("s2", "or"),), track_T=3)
        orgs = ["or", "tumor"]
        syn.make_tracked(env.out, "s2", ALL_ORGANOIDS, T=3)
        p2 = all_organoids_paths(env.out, "s2", orgs)
        files = [p2["combined_img"]] + [v["img"] for v in p2["split"].values()]
        d0 = syn.digests(files)
        items = scan_all_organoids_items(env.loader.metadata, env.out, orgs)
        plan = RunPlan.skip_existing(items).excluding({("s2", ALL_ORGANOIDS)})
        run_propagation_tracking_all_organoids(env.loader.metadata.copy(), str(env.out), organoid_types=orgs,
                                               plan=plan)
        assert syn.digests(files) == d0, "excluded short item: combined and split files byte-identical (B25)"

    @case
    def single_cell_type_short_zarr_b25(sub, mp):
        env = _project(sub, mp, manual="skip", plan_choice="skip", track_T=3)
        tab = _tracking_tab(env)
        z2 = env.tracked[("s2", "tcell")]
        d0 = syn.tree_digest(z2)
        tab.panels["tcell"]._on_run_clicked()
        syn.wait_idle()
        assert len(env.answers.manual) == 1, "partial edited item that would be replaced: warning"
        assert ("s2", "tcell") not in env.calls, "Skip: no re-track of s2"
        assert syn.tree_digest(z2) == d0, "partial edited item + Skip: byte-identical"

    @case
    def resume_complete_and_csv_only(sub, mp):
        env = _project(sub, mp, manual="cancel", plan_choice="skip")
        tab = _tracking_tab(env)
        z2 = env.tracked[("s2", "tcell")]
        d0 = syn.tree_digest(z2)
        tab.panels["tcell"]._on_run_clicked()
        syn.wait_idle()
        assert env.answers.manual == [], "Skip & Resume on a complete edited item: no warning"
        from behav3d.core.run_plan import tracking_paths

        _z, c = tracking_paths(env.out, "s2", "tcell")
        Path(c).unlink()
        tab.panels["tcell"]._on_run_clicked()
        syn.wait_idle()
        assert env.answers.manual == [], "only the CSV missing: no warning"
        assert syn.tree_digest(z2) == d0, "tracked zarr byte-identical"

    def _viz(env, sample):
        from napari.components import ViewerModel

        from behav3d.napari._visualization import VisualizationTab

        viz = VisualizationTab(ViewerModel(), env.loader)
        md = env.loader.metadata
        viz._current_row = md[md["sample_name"] == sample].iloc[0]
        try:
            viz.data_prep.metadata = md
        except Exception:
            pass
        return viz

    def _mc_project(sub, mp, manual, merged_edited=("s1", "s2")):
        env = _project(sub, mp, cts=MC, edited=(), manual=manual)
        for s in S3:
            _shift_cube(env.tracked[(s, "rg_2_multicolor")], 5)
        env.merged = {s: syn.make_tracked(env.out, s, "rg_merged", T=5, md=env.loader.metadata) for s in S3}
        for s in merged_edited:
            syn.record_edits(env.merged[s], [1, 3], WHEN)
        env.loader.metadata.to_csv(env.csv, index=False)
        return env

    @case
    def rebuild_merged_cancel_and_skip(sub, mp):
        env = _mc_project(sub, mp, manual="cancel", merged_edited=("s1",))
        viz = _viz(env, "s2")
        d0 = syn.digests(env.merged.values())
        viz._on_rebuild_merged()
        syn.pump(50)
        assert len(env.answers.manual) == 1, "Rebuild merged: one warning"
        call = env.answers.manual[0]
        assert call.get("kind") == "rebuild_merged" and not call.get("single_file"), f"three buttons: {call}"
        rows = call["rows_text"]
        assert any(r.startswith("s1 · rg_merged") for r in rows), f"s1 listed from the s2 view (B2): {rows}"
        assert syn.digests(env.merged.values()) == d0, "Cancel: merged files byte-identical"
        env.answers.answers.manual = "skip"
        m2 = _mtime(env.merged["s2"])
        d1 = syn.tree_digest(env.merged["s1"])
        viz._on_rebuild_merged()
        syn.pump(50)
        assert syn.tree_digest(env.merged["s1"]) == d1, "Skip: s1 merged byte-identical"
        assert _mtime(env.merged["s2"]) != m2 or syn.tree_digest(env.merged["s2"]) != d0[str(env.merged["s2"])], \
            "Skip: s2 rebuilt"

    @case
    def rebuild_merged_excluded_overlap_b30(sub, mp):
        env = _mc_project(sub, mp, manual="skip", merged_edited=("s1",))
        z = env.tracked[("s1", "rg_2_multicolor")]
        import zarr

        arr = zarr.open_array(str(z), mode="r+")
        for t in range(5):  # s1 channels overlap: the check would block s1
            f = np.zeros((4, 8, 8), np.uint16)
            f[:4, :4, :4] = 8
            arr[t] = f
        m2 = _mtime(env.merged["s2"])
        viz = _viz(env, "s2")
        viz._on_rebuild_merged()
        syn.pump(50)
        assert _mtime(env.merged["s2"]) != m2, "s1 excluded and overlapping: s2 still rebuilt (B30)"

    @case
    def multicolor_merged_excluded_b25(sub, mp):
        from behav3d.napari._tracking import MulticolorTrackingPanel

        env = _mc_project(sub, mp, manual="skip", merged_edited=("s2",))
        d0 = syn.tree_digest(env.merged["s2"])
        tab = _tracking_tab(env)
        panel = tab._multicolor_panels.get("rg") or next(iter(tab._multicolor_panels.values()))
        assert isinstance(panel, MulticolorTrackingPanel)
        panel._on_run_clicked()
        syn.wait_idle()
        assert len(env.answers.manual) == 1, "multicolor tracking: warning"
        assert syn.tree_digest(env.merged["s2"]) == d0, "s2_rg_merged excluded: byte-identical (B25)"

    @case
    def editor_prompt_first(sub, mp):
        from napari.components import ViewerModel
        from qtpy.QtWidgets import QMessageBox, QWidget

        from behav3d.editing.tracked_segments import OpResult
        from behav3d.io.formats.zarr import load_zarr
        from behav3d.napari._segment_editor import TrackedSegmentEditor
        from behav3d.napari._visualization import VisualizationTab

        env = _project(sub, mp, edited=(), manual="overwrite")
        order = []
        orig_ask = env.answers.answers.manual
        env.answers.answers.manual = lambda call: (order.append("warning"), orig_ask)[1]

        def fake_exec(self, *a, **k):
            order.append(("editor", self.windowTitle()))
            for b in self.buttons():
                if b.text().replace("&", "") == "Cancel":
                    b.click()
            return 0

        mp.setattr(QMessageBox, "exec_", fake_exec, raising=False)
        mp.setattr(QMessageBox, "exec", fake_exec, raising=False)
        viewer = ViewerModel()
        layer = f"s2 {syn.NDASH} tcell tracked segments"
        viewer.add_labels(load_zarr(env.tracked[("s2", "tcell")]), name=layer)
        ed = TrackedSegmentEditor(viewer, env.loader, layer)
        f = np.zeros((4, 8, 8), np.uint16)
        f[0, 0, 0] = 9
        ed.buffer.commit(OpResult(name="synthetic edit", new_frames={2: f}, affected_labels=[7]))
        root = QWidget()
        viz = VisualizationTab(viewer, env.loader)
        viz._editor = ed
        tab = _tracking_tab(env, viewer)
        root.visualization_tab, root.tracking_tab, root.tabs = viz, tab, None
        tab.setParent(root)
        tab.panels["tcell"]._on_run_clicked()
        syn.wait_idle()
        assert order and isinstance(order[0], tuple), f"the editor's save prompt comes first: {order}"
        assert "warning" not in order, "Cancel in the editor prompt: no warning after it"
        assert not env.calls, "Cancel in the editor prompt: nothing runs"

    assert not failures, "\n".join(failures + [f"(skipped) {s}" for s in skipped])
