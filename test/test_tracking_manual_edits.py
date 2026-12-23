"""Manual-edit warning in the Tracking tab (T16; spec R-29, D21-D22, B10, B17, B25, B29, B32).

Synthetic data only (``_live_preview_synth``). The tracker is a stub at
``CellTypeTrackingPanel._run_tracking_for`` that asks the real ``prepare_tracking_sample``
(so the backend's handling of a plan exclusion is what is tested) and writes a fresh tracked
zarr (value 99) for every sample it runs. Dialogs are answered by patched ask functions;
nothing is left modal.
"""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _live_preview_synth as syn

WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)
S3 = ("s1", "s2", "s3")
ORG = (("or", "or"), ("tumor", "or"), ("tcell", "im"))


@pytest.fixture(autouse=True)
def _app():
    syn.qapp()
    yield
    try:
        syn.wait_idle(30)
    except AssertionError:
        pass


def _prefix(md, ct):
    for c in md.columns:
        if c.endswith(f"_{ct}_line_condition"):
            return c.split("_", 1)[0]
    return "ot"


def _tracking_stub(calls):
    def _run_tracking_for(self, cell_type, overwrite=False, params=None, progress_cb=None, plan=None):
        import zarr

        from behav3d.core.run_plan import segments_path_for, tracking_paths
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
            arr = zarr.open_array(str(seg), mode="r")
            syn.write_label_zarr(z, arr.shape[0], tuple(arr.shape[1:]))
            for t in range(arr.shape[0]):
                syn.write_cube(z, t, 99)
            Path(c).parent.mkdir(parents=True, exist_ok=True)
            Path(c).write_text("TrackID,SegmentID,Time,Position X,Position Y,Position Z\n"
                               + "".join(f"1,99,{t},1.5,1.5,1.5\n" for t in range(arr.shape[0])))
            col = f"{prefix}_{cell_type}_tracks_image_path"
            if col not in md.columns:
                md[col] = None
            md[col] = md[col].astype("object")
            md.at[idx, col] = str(z)
        self.metadata_loader.metadata = md
        return md

    return _run_tracking_for


def _env(tmp_path, monkeypatch, cts=syn.CELL_TYPES, samples=S3, edited=(("s2", "tcell"),),
         manual="skip", plan_choice="overwrite", track_T=5, question=None):
    loader = syn.project(tmp_path, samples=samples, T=5, cell_types=cts)
    md = loader.metadata
    env = SimpleNamespace(loader=loader, out=Path(loader.output_dir), csv=Path(loader.metadata_csv_path),
                          segs={}, tracked={}, calls=[], logs=[])
    for s in samples:
        for ct, p in cts:
            env.segs[(s, ct)] = syn.make_segments(env.out, s, ct, T=5, md=md, prefix=p)
            env.tracked[(s, ct)] = syn.make_tracked(env.out, s, ct, T=track_T, md=md, prefix=p)
    for s, ct in edited:
        syn.record_edits(env.tracked[(s, ct)], [1, 3], WHEN)
    md.to_csv(env.csv, index=False)
    env.shown = syn.guard_modals(monkeypatch, question_answer=question)
    env.answers = syn.patch_answers(monkeypatch, manual=manual, unsaved="no_preview")
    env.prompts = syn.patch_run_plan(monkeypatch, plan_choice)
    from behav3d.napari._tracking import CellTypeTrackingPanel

    monkeypatch.setattr(CellTypeTrackingPanel, "_run_tracking_for", _tracking_stub(env.calls))
    return env


def _panel(env, ct="tcell", category="immune"):
    from behav3d.napari._tracking import CellTypeTrackingPanel

    return CellTypeTrackingPanel(ct, category, env.loader, all_cell_types=[ct], category_types=[ct],
                                 log_callback=env.logs.append)


def _mtime(path):
    files = [f for f in Path(path).rglob("*") if f.is_file()]
    return max(f.stat().st_mtime_ns for f in files)


# ─────────────────────────────────────────────────────────────────────────────
# Backends honour the exclusion (B25)
# ─────────────────────────────────────────────────────────────────────────────
def test_prepare_tracking_sample_honours_exclusion(tmp_path):
    from behav3d.core.run_plan import RunPlan, scan_tracking_items, tracking_paths
    from behav3d.preprocessing.tracking import prepare_tracking_sample

    loader = syn.project(tmp_path, samples=("s1",), T=5)
    seg = syn.make_segments(loader.output_dir, "s1", "tcell", T=5)
    z = syn.make_tracked(loader.output_dir, "s1", "tcell", T=3)  # short: would be re-tracked
    syn.record_edits(z, [1], WHEN)
    _z, c = tracking_paths(loader.output_dir, "s1", "tcell")
    items = scan_tracking_items(loader.metadata.assign(im_tcell_segments_image_path=str(seg)),
                                Path(loader.output_dir), ["tcell"])
    d0 = syn.tree_digest(z)
    kw = dict(sample_name="s1", cell_type="tcell", tracked_img_outpath=z, tracked_csv_outpath=c,
              segments_path=seg, log=lambda *a: None)

    assert prepare_tracking_sample(plan=RunPlan.skip_existing(items), **kw) is True, "control: short zarr re-tracks"
    for plan in (RunPlan.skip_existing(items).excluding({("s1", "tcell")}),
                 RunPlan.overwrite_all(items).excluding({("s1", "tcell")})):
        assert prepare_tracking_sample(plan=plan, **kw) is False
        assert syn.tree_digest(z) == d0
    Path(c).unlink()  # csv-only gap: an excluded item is not rebuilt either
    assert prepare_tracking_sample(plan=RunPlan.skip_existing(items).excluding({("s1", "tcell")}), **kw) is False
    assert not Path(c).exists()
    assert syn.raw_record(z) is not None


def test_all_organoids_backend_keeps_excluded_sample(tmp_path):
    from behav3d.core.run_plan import ALL_ORGANOIDS, RunPlan, all_organoids_paths, scan_all_organoids_items
    from behav3d.preprocessing.tracking.propagation_tracking_all_organoids import (
        run_propagation_tracking_all_organoids)

    orgs = ["or", "tumor"]
    loader = syn.project(tmp_path, samples=("s1", "s2"), T=3, cell_types=ORG[:2])
    md = loader.metadata
    for s in ("s1", "s2"):
        for ct in orgs:
            syn.make_segments(loader.output_dir, s, ct, T=3, md=md, prefix="or")
            syn.make_tracked(loader.output_dir, s, ct, T=2, md=md, prefix="or")  # short
        syn.make_tracked(loader.output_dir, s, ALL_ORGANOIDS, T=2)
    syn.record_edits(syn.make_tracked(loader.output_dir, "s2", "or", T=2, md=md, prefix="or"), [0], WHEN)
    files = {s: [all_organoids_paths(loader.output_dir, s, orgs)["combined_img"]]
             + [v["img"] for v in all_organoids_paths(loader.output_dir, s, orgs)["split"].values()]
             for s in ("s1", "s2")}
    d1, d2 = syn.digests(files["s1"]), syn.digests(files["s2"])
    md2_before = md[md["sample_name"] == "s2"].copy()
    plan = RunPlan.skip_existing(scan_all_organoids_items(md, loader.output_dir, orgs)).excluding(
        {("s2", ALL_ORGANOIDS)})
    out = run_propagation_tracking_all_organoids(md.copy(), str(loader.output_dir), organoid_types=orgs, plan=plan)
    assert syn.digests(files["s2"]) == d2, "excluded: combined and split files byte-identical"
    assert syn.raw_record(files["s2"][1]) is not None
    assert syn.digests(files["s1"]) != d1, "control: s1 (short, not excluded) is re-tracked"
    row = out[out["sample_name"] == "s2"].iloc[0]
    for col in md2_before.columns:
        assert str(row[col]) == str(md2_before.iloc[0][col]), f"excluded sample's metadata unchanged: {col}"


# ─────────────────────────────────────────────────────────────────────────────
# Single cell type tracking
# ─────────────────────────────────────────────────────────────────────────────
def test_single_cell_type_skip_overwrite_cancel(tmp_path, monkeypatch):
    from behav3d.core.manual_edits import read_record

    env = _env(tmp_path, monkeypatch, manual="cancel")
    panel = _panel(env)
    z2 = env.tracked[("s2", "tcell")]
    d0 = syn.tree_digest(z2)

    panel._on_run_clicked()
    syn.wait_idle()
    assert len(env.answers.manual) == 1
    call = env.answers.manual[0]
    assert call["kind"] == "tracking" and not call.get("single_file")
    assert call["rows_text"] == ["s2 · tcell tracked segments · 2 frames edited · saved "
                                 + WHEN.astimezone().strftime("%Y-%m-%d %H:%M")]
    assert env.calls == [] and syn.tree_digest(z2) == d0, "Cancel: nothing runs"
    assert env.prompts, "the existing-outputs prompt came first"

    env.answers.answers.manual = "skip"
    panel._on_run_clicked()
    syn.wait_idle()
    assert ("s2", "tcell") not in env.calls and ("s1", "tcell") in env.calls
    assert syn.tree_digest(z2) == d0 and read_record(z2) is not None
    assert any("Skipping edited samples" in m and "s2 · tcell" in m for m in env.logs), env.logs

    env.calls.clear()
    env.answers.answers.manual = "overwrite"
    panel._on_run_clicked()
    syn.wait_idle()
    assert ("s2", "tcell") in env.calls
    assert syn.raw_record(z2) is None, "Overwrite anyway: the rewritten zarr has no record"
    assert any(m.startswith("Overwriting manual edits: s2 · tcell") for m in env.logs), env.logs


def test_single_cell_type_no_dialog_without_edits_and_nothing_left(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, edited=(), manual="cancel")
    panel = _panel(env)
    panel._on_run_clicked()
    syn.wait_idle()
    assert env.answers.manual == [], "nothing edited: no warning"
    assert len(env.calls) == 3

    env2 = _env(tmp_path / "all", monkeypatch, edited=[(s, "tcell") for s in S3], manual="skip")
    panel = _panel(env2)
    panel._on_run_clicked()
    syn.wait_idle()
    assert len(env2.answers.manual) == 1 and env2.calls == []
    assert "Nothing to run: all selected samples have manual edits" in env2.logs


def test_unreadable_record_is_listed(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, edited=(), manual="cancel")
    syn.corrupt_record(env.tracked[("s3", "tcell")])
    _panel(env)._on_run_clicked()
    syn.wait_idle()
    assert env.answers.manual[0]["rows_text"] == ["s3 · tcell tracked segments · edit record unreadable"]


# ─────────────────────────────────────────────────────────────────────────────
# Open Segment editor: its own prompt first; unsaved unit listed (B10)
# ─────────────────────────────────────────────────────────────────────────────
class _FakeEditor:
    def __init__(self, viz, answer, on_save=None):
        self.viz, self.answer, self.on_save = viz, answer, on_save

    def request_exit(self):
        self.viz.order.append("editor")
        if self.answer and self.on_save:
            self.on_save()
        if self.answer:
            self.viz.dirty = False
        return self.answer


class _FakeViz:
    def __init__(self, unit, answer, on_save=None):
        self.order, self.unit, self.dirty, self.closed = [], unit, True, 0
        self._editor = _FakeEditor(self, answer, on_save)

    def editor_unsaved_unit(self):
        return self.unit if self.dirty else None

    def close_editor_for_run(self):
        self.closed += 1
        self._editor = None
        return True


def _host(panel, viz):
    from qtpy.QtWidgets import QWidget

    root = QWidget()
    root.visualization_tab = viz
    panel.setParent(root)
    return root


@pytest.mark.parametrize("answer", [False, True])
def test_editor_prompt_comes_first(tmp_path, monkeypatch, answer):
    env = _env(tmp_path, monkeypatch, edited=(), manual="overwrite")
    z2 = env.tracked[("s2", "tcell")]
    viz = _FakeViz(("s2", "tcell", z2), answer,
                   on_save=lambda: syn.record_edits(z2, [2], WHEN))
    orig = env.answers.answers.manual
    env.answers.answers.manual = lambda call: (viz.order.append(("warning", call["rows_text"])), orig)[1]
    panel = _panel(env)
    root = _host(panel, viz)  # noqa: F841  (keeps the parent alive)
    panel._on_run_clicked()
    syn.wait_idle()
    assert viz.order[0] == "editor"
    if not answer:  # Cancel in the editor's prompt
        assert len(viz.order) == 1 and env.calls == [], "nothing runs, no warning"
        assert viz.closed == 0
    else:  # Save and close: the editor is closed, then the warning lists the saved record
        assert viz.closed == 1
        assert viz.order[1][0] == "warning"
        assert viz.order[1][1][0].startswith("s2 · tcell tracked segments · 1 frame edited")
        assert ("s2", "tcell") in env.calls


def test_unsaved_unit_listed_when_editor_stays_dirty(tmp_path, monkeypatch):
    """B10: an editor whose prompt keeps unsaved work open still counts as edited."""
    env = _env(tmp_path, monkeypatch, edited=(), manual="skip")
    z3 = env.tracked[("s3", "tcell")]
    viz = _FakeViz(("s3", "tcell", z3), True)
    viz._editor.request_exit = lambda: (viz.order.append("editor"), True)[1]  # leaves it dirty
    panel = _panel(env)
    root = _host(panel, viz)  # noqa: F841
    panel._on_run_clicked()
    syn.wait_idle()
    assert env.answers.manual[0]["rows_text"] == ["s3 · tcell tracked segments · unsaved edits"]
    assert ("s3", "tcell") not in env.calls and ("s1", "tcell") in env.calls


def test_editor_on_other_file_is_not_prompted(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, edited=(), manual="overwrite")
    viz = _FakeViz(("s1", "tumor", env.tracked[("s1", "tumor")]), False)
    panel = _panel(env)
    root = _host(panel, viz)  # noqa: F841
    panel._on_run_clicked()
    syn.wait_idle()
    assert viz.order == [] and env.answers.manual == [] and len(env.calls) == 3


# ─────────────────────────────────────────────────────────────────────────────
# Joint All-Organoids, multicolor and batch
# ─────────────────────────────────────────────────────────────────────────────
def test_all_organoids_panel_skip(tmp_path, monkeypatch):
    from behav3d.core.run_plan import ALL_ORGANOIDS, Action
    from behav3d.napari._tracking import AllOrganoidsPropagationPanel
    from behav3d.preprocessing.tracking import propagation_tracking as pt

    env = _env(tmp_path, monkeypatch, cts=ORG, edited=(("s2", "or"),), manual="skip")
    for s in S3:
        syn.make_tracked(env.out, s, ALL_ORGANOIDS, T=5)
    seen = {}

    def stub(metadata=None, plan=None, **kw):
        seen["plan"] = plan
        return metadata

    monkeypatch.setattr(pt, "run_propagation_tracking", stub)
    logs = []
    panel = AllOrganoidsPropagationPanel(["or", "tumor"], env.loader, logs.append, None, lambda *a: None)
    panel._on_run_clicked()
    syn.wait_idle()
    rows = env.answers.manual[0]["rows_text"]
    assert [r.split(" · ")[:2] for r in rows] == [["s2", "or tracked segments"]]
    plan = seen["plan"]
    assert plan.action("s2", ALL_ORGANOIDS) is Action.SKIP and plan.is_excluded("s2", ALL_ORGANOIDS)
    assert plan.action("s1", ALL_ORGANOIDS) is not Action.SKIP


def test_multicolor_channel_edited_skip(tmp_path, monkeypatch):
    from behav3d.napari._tracking import MulticolorTrackingPanel

    mc = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))
    env = _env(tmp_path, monkeypatch, cts=mc, edited=(("s2", "rg_1_multicolor"),), manual="skip")
    merged = []

    def fake_merge(self, overwrite=False, params=None, progress_cb=None, plan=None):
        for ch in self.channel_types:
            self._inner_panel._run_tracking_for(ch, plan=plan, params=params)
        merged.append(plan)
        return self.metadata_loader.metadata

    monkeypatch.setattr(MulticolorTrackingPanel, "run_tracking", fake_merge)
    panel = MulticolorTrackingPanel("rg", [c for c, _p in mc], "immune", env.loader, log_callback=env.logs.append)
    d0 = syn.tree_digest(env.tracked[("s2", "rg_1_multicolor")])
    panel._on_run_clicked()
    syn.wait_idle()
    assert len(env.answers.manual) == 1 and env.answers.manual[0]["kind"] == "tracking"
    assert ("s2", "rg_1_multicolor") not in env.calls and ("s2", "rg_2_multicolor") in env.calls
    assert syn.tree_digest(env.tracked[("s2", "rg_1_multicolor")]) == d0
    assert merged and merged[0].is_excluded("s2", "rg_1_multicolor")


def test_batch_tracking_one_dialog(tmp_path, monkeypatch):
    from napari.components import ViewerModel

    from behav3d.core.run_plan import ALL_ORGANOIDS, Action
    from behav3d.napari._tracking import TrackingTab
    from behav3d.preprocessing.tracking import propagation_tracking as pt

    env = _env(tmp_path, monkeypatch, edited=(("s2", "tcell"), ("s3", "tumor")), manual="skip")
    joint = []  # "tumor" is the only organoid type: tracked by the joint All-Organoids run

    def stub(metadata=None, plan=None, **kw):
        joint.append(plan)
        return metadata

    monkeypatch.setattr(pt, "run_propagation_tracking", stub)
    tab = TrackingTab(ViewerModel(), env.loader)
    tab._rebuild_tabs()
    syn.pump(20)
    tab.run_batch_tracking(interactive=True, block=True)
    assert len(env.answers.manual) == 1, "one warning for the whole batch"
    rows = env.answers.manual[0]["rows_text"]
    assert sorted(r.split(" · ")[0] + "/" + r.split(" · ")[1] for r in rows) == [
        "s2/tcell tracked segments", "s3/tumor tracked segments"]
    assert ("s2", "tcell") not in env.calls and ("s1", "tcell") in env.calls
    plan = joint[0]
    assert plan.action("s3", ALL_ORGANOIDS) is Action.SKIP and plan.is_excluded("s3", ALL_ORGANOIDS)
    assert plan.action("s2", ALL_ORGANOIDS) is not Action.SKIP

    env.answers.manual.clear()
    env.calls.clear()
    tab.run_batch_tracking(interactive=False, block=True)  # the queue decides (D23): no dialog here
    assert env.answers.manual == []


# ─────────────────────────────────────────────────────────────────────────────
# Tracked-zarr import (single file and "Process all")
# ─────────────────────────────────────────────────────────────────────────────
def _import_page(env):
    from behav3d.napari._tracking import _ImportTrackingPage

    page = _ImportTrackingPage("tcell", "immune", env.loader)
    page.show()
    syn.pump(50)
    if not page._rows:
        page._rebuild()
        syn.pump(50)
    return page


def test_import_single_edited_target(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="cancel", question=None)
    page = _import_page(env)
    src = syn.make_tracked(tmp_path / "elsewhere", "x", "tcell", T=5, value=5)
    syn.record_edits(src, [0], WHEN)
    dest = env.tracked[("s2", "tcell")]
    d0 = syn.tree_digest(dest)
    page._rows["s2"]["path_edit"].setText(str(src))
    page._process_single("s2", 1)
    syn.pump(50)
    assert len(env.answers.manual) == 1
    call = env.answers.manual[0]
    assert call["kind"] == "import" and call.get("single_file") is True
    assert not [s for s in env.shown if "Overwrite existing tracking" in s[1]], "one question only"
    assert syn.tree_digest(dest) == d0

    env.answers.answers.manual = "overwrite"
    page._process_single("s2", 1)
    syn.pump(50)
    assert not [s for s in env.shown if "Overwrite existing tracking" in s[1]]
    assert int(np.asarray(syn.read_frame(dest, 0)).max()) == 5, "imported"
    assert syn.raw_record(dest) is None, "copied-in record stripped (B17)"
    assert syn.raw_record(src) is not None, "the source file is not touched"


def test_import_unedited_target_keeps_old_question(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    env = _env(tmp_path, monkeypatch, edited=(), manual="cancel", question=QMessageBox.Yes)
    page = _import_page(env)
    src = syn.make_tracked(tmp_path / "elsewhere", "x", "tcell", T=5, value=5)
    syn.record_edits(src, [0], WHEN)
    page._rows["s1"]["path_edit"].setText(str(src))
    page._process_single("s1", 0)
    syn.pump(50)
    assert env.answers.manual == []
    assert [s for s in env.shown if "Overwrite existing tracking" in s[1]]
    assert syn.raw_record(env.tracked[("s1", "tcell")]) is None, "copied-in record stripped"


def test_import_in_place_keeps_record(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    env = _env(tmp_path, monkeypatch, manual="overwrite", question=QMessageBox.Yes)
    page = _import_page(env)
    dest = env.tracked[("s2", "tcell")]
    page._rows["s2"]["path_edit"].setText(str(dest))
    page._process_single("s2", 1)
    syn.pump(50)
    assert env.answers.manual == [], "re-import onto itself replaces nothing: no manual-edit warning"
    assert syn.raw_record(dest) is not None, "B32: the real record is kept"
    assert Path(dest.parent.parent.parent / "trackdata" / "s2" / "tcell" / "s2_tcell_tracks.csv").exists()


@pytest.mark.parametrize("answer", ["skip", "overwrite", "cancel"])
def test_import_process_all_asks_once(tmp_path, monkeypatch, answer):
    from qtpy.QtWidgets import QMessageBox

    env = _env(tmp_path, monkeypatch, edited=(("s2", "tcell"), ("s3", "tcell")), manual=answer,
               question=QMessageBox.Yes)
    page = _import_page(env)
    srcs = {}
    for s in S3:
        srcs[s] = syn.make_tracked(tmp_path / "elsewhere" / s, s, "tcell", T=5, value=5)
        page._rows[s]["path_edit"].setText(str(srcs[s]))
    d = {s: syn.tree_digest(env.tracked[(s, "tcell")]) for s in S3}
    monkeypatch.setattr(page, "_save_metadata", lambda md: None)
    page._process_all()
    syn.pump(50)
    assert len(env.answers.manual) == 1, "one question for all samples"
    call = env.answers.manual[0]
    assert call["kind"] == "import" and not call.get("single_file"), "three buttons (M19 layout)"
    assert [r.split(" · ")[0] for r in call["rows_text"]] == ["s2", "s3"]
    old_q = [s for s in env.shown if "Overwrite existing tracking" in s[1]]
    imported = {s for s in S3 if syn.tree_digest(env.tracked[(s, "tcell")]) != d[s]}
    if answer == "cancel":
        assert imported == set() and old_q == []
    elif answer == "skip":
        assert imported == {"s1"}
        assert len(old_q) == 1, "s1 (not edited) keeps its own question"
        for s in ("s2", "s3"):
            assert syn.raw_record(env.tracked[(s, "tcell")]) is not None
    else:
        assert imported == set(S3)
        assert len(old_q) == 1, "edited samples: the warning replaced the old question"
        for s in S3:
            assert syn.raw_record(env.tracked[(s, "tcell")]) is None
