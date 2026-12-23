"""Tracking a sample without segmentation gives a clear message, not a bare KeyError.

Synthetic metadata only. Covers the shared lookup helper, the entry of every tracking backend,
the pre-check on the tracking page (single cell type, multicolor, batch) and the queue row text.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import _live_preview_synth as syn


@pytest.fixture(autouse=True)
def _app():
    syn.qapp()
    yield
    try:
        syn.wait_idle(30)
    except AssertionError:
        pass


def _err():
    from behav3d.preprocessing.tracking.segments_lookup import MissingSegmentationError

    return MissingSegmentationError


def _row(**cols):
    base = {"sample_name": "S7", "pixel_distance_xy": 1.0, "pixel_distance_z": 1.0}
    base.update(cols)
    return pd.Series(base)


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cols", [
    {},                                              # no column at all
    {"im_tcell_segments_image_path": ""},            # empty string
    {"im_tcell_segments_image_path": "   "},         # blank
    {"im_tcell_segments_image_path": np.nan},        # NaN
    {"im_tcell_segments_image_path": None},          # None
    {"or_tumor_segments_image_path": "/x/tumor.zarr"},  # another cell type only
])
def test_helper_raises_naming_sample_and_cell_type(cols):
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    with pytest.raises(_err()) as exc:
        resolve_segments(_row(**cols), "tcell")
    msg = str(exc.value)
    assert "'tcell'" in msg and "'S7'" in msg
    assert "Segmentation tab" in msg and "keep existing results" in msg
    assert isinstance(exc.value, ValueError) and not isinstance(exc.value, KeyError)


@pytest.mark.parametrize("prefix", ["or", "im", "ot"])
def test_helper_returns_prefixed_column(prefix):
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    col = f"{prefix}_tcell_segments_image_path"
    assert resolve_segments(_row(**{col: "/x/t.zarr"}), "tcell") == (col, "/x/t.zarr")


def test_helper_prefers_filled_prefixed_over_empty_one_and_keeps_legacy_column():
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    row = _row(or_tcell_segments_image_path=np.nan, im_tcell_segments_image_path="/x/im.zarr")
    assert resolve_segments(row, "tcell") == ("im_tcell_segments_image_path", "/x/im.zarr")
    legacy = _row(tcell_segments_image_path="/x/old.zarr")
    assert resolve_segments(legacy, "tcell") == ("tcell_segments_image_path", "/x/old.zarr")


def test_helper_returns_nothing_for_an_item_the_plan_skips():
    from behav3d.core.run_plan import PlanItem, RunPlan, Status
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    plan = RunPlan.skip_existing([PlanItem("S7", "tcell", Status.COMPLETE)])
    assert resolve_segments(_row(), "tcell", plan=plan) == (None, None)
    plan_run = RunPlan.skip_existing([PlanItem("S7", "tcell", Status.MISSING)])
    with pytest.raises(_err()):
        resolve_segments(_row(), "tcell", plan=plan_run)


# ─────────────────────────────────────────────────────────────────────────────
# Every backend raises the clear error before any heavy work
# ─────────────────────────────────────────────────────────────────────────────
def _backends():
    from behav3d.preprocessing.tracking.btrack_tracking import run_btracking
    from behav3d.preprocessing.tracking.laptracking import run_laptracking
    from behav3d.preprocessing.tracking.trackpy_tracking import (
        run_trackpy_tracking_generic, run_trackpy_tracking_with_method)
    from behav3d.preprocessing.tracking.propagation_tracking import run_propagation_tracking
    from behav3d.preprocessing.tracking.bounded_propagation_tracking import (
        run_bounded_propagation_tracking)
    from behav3d.preprocessing.tracking.reporter_propagation_tracking import (
        run_reporter_propagation_tracking)

    return {
        "btrack": run_btracking, "lap": run_laptracking,
        "trackpy": run_trackpy_tracking_generic, "trackpy_method": run_trackpy_tracking_with_method,
        "propagation": run_propagation_tracking, "bounded": run_bounded_propagation_tracking,
        "reporter": run_reporter_propagation_tracking,
    }


BACKENDS = ["btrack", "lap", "trackpy", "trackpy_method", "propagation", "bounded", "reporter"]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("seg", ["absent", "empty", "nan"])
def test_backend_raises_missing_segmentation(tmp_path, name, seg):
    cols = {} if seg == "absent" else {"im_tcell_segments_image_path": "" if seg == "empty" else np.nan}
    md = pd.DataFrame([_row(**cols)])
    try:
        fn = _backends()[name]
    except ImportError as exc:  # pragma: no cover - optional heavy dependency missing
        pytest.skip(f"{name} backend not importable here: {exc}")
    with pytest.raises(_err()) as exc:
        fn(metadata=md, output_dir=str(tmp_path), cell_type="tcell")
    assert "'tcell'" in str(exc.value) and "'S7'" in str(exc.value)
    assert not (tmp_path / "images").exists(), "failed before creating any output folder"


ORGS = ["or", "tumor"]


def _org_md(**per_sample):
    """Two samples; ``per_sample[name]`` = organoid types that have a segmentation."""
    rows = []
    for name, have in per_sample.items():
        cols = {f"or_{t}_segments_image_path": f"/x/{name}_{t}.zarr" for t in have}
        for t in ORGS:
            cols.setdefault(f"or_{t}_segments_image_path", np.nan)
        rows.append(_row(sample_name=name, **cols))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("have", [[], ["or"]], ids=["no-type", "one-of-two-types"])
def test_all_organoids_backend_raises_for_unsegmented_sample(tmp_path, have):
    from behav3d.preprocessing.tracking.propagation_tracking_all_organoids import (
        run_propagation_tracking_all_organoids)

    md = _org_md(S7=have)
    with pytest.raises(_err()) as exc:
        run_propagation_tracking_all_organoids(md, str(tmp_path), organoid_types=ORGS)
    first_gap = "'or'" if not have else "'tumor'"
    assert "'S7'" in str(exc.value) and first_gap in str(exc.value)
    assert "Segmentation tab" in str(exc.value)
    assert not (tmp_path / "images" / "S7").exists(), "nothing created for the failed sample"


def test_all_organoids_backend_leaves_a_sample_the_plan_skips(tmp_path):
    from behav3d.core.run_plan import ALL_ORGANOIDS, PlanItem, RunPlan, Status
    from behav3d.preprocessing.tracking.propagation_tracking_all_organoids import (
        run_propagation_tracking_all_organoids)

    md = _org_md(S7=[])
    plan = RunPlan.skip_existing([PlanItem("S7", ALL_ORGANOIDS, Status.COMPLETE)])
    out = run_propagation_tracking_all_organoids(md, str(tmp_path), organoid_types=ORGS, plan=plan)
    assert len(out) == 1 and not (tmp_path / "images" / "S7").exists()
    plan = RunPlan.skip_existing([PlanItem("S7", ALL_ORGANOIDS, Status.COMPLETE)]).excluding(
        {("S7", ALL_ORGANOIDS)})
    run_propagation_tracking_all_organoids(md, str(tmp_path), organoid_types=ORGS, plan=plan)


def test_find_missing_for_joint_organoid_group_uses_the_group_plan_key():
    from behav3d.core.run_plan import ALL_ORGANOIDS, PlanItem, RunPlan, Status
    from behav3d.preprocessing.tracking.segments_lookup import find_missing_segmentation

    md = _org_md(A=["or", "tumor"], B=["or"], C=[])
    assert find_missing_segmentation(md, [], joint_types=ORGS) == {"tumor": ["B", "C"], "or": ["C"]}
    plan = RunPlan.skip_existing([PlanItem("C", ALL_ORGANOIDS, Status.COMPLETE),
                                  PlanItem("B", ALL_ORGANOIDS, Status.MISSING)])
    assert find_missing_segmentation(md, [], plan, joint_types=ORGS) == {"tumor": ["B"]}


def test_merged_multicolor_output_needs_no_segmentation_of_its_own():
    """The merge reads the channels' tracked outputs only, so the check covers the channels."""
    import inspect

    from behav3d.preprocessing.tracking import multicolor_tracking_processing as m

    assert "segments_image_path" not in inspect.getsource(m)


# ─────────────────────────────────────────────────────────────────────────────
# Report text
# ─────────────────────────────────────────────────────────────────────────────
def test_report_lists_at_most_eight_samples_and_names_cell_types():
    from behav3d.preprocessing.tracking.segments_lookup import format_missing_report

    many = [f"S{i}" for i in range(1, 13)]
    text = format_missing_report({"tcell": many, "tumor": ["A"]})
    assert "tcell" in text and "tumor" in text
    assert "S8" in text and "S9" not in text and "… and 4 more" in text
    assert "A" in text and "Segmentation tab" in text and "keep existing results" in text
    assert "Nothing was tracked" in text


def test_find_missing_respects_plan_skips():
    from behav3d.core.run_plan import PlanItem, RunPlan, Status
    from behav3d.preprocessing.tracking.segments_lookup import find_missing_segmentation

    md = pd.DataFrame([
        _row(sample_name="A", im_tcell_segments_image_path="/x/a.zarr"),
        _row(sample_name="B"),
        _row(sample_name="C"),
    ])
    assert find_missing_segmentation(md, ["tcell"]) == {"tcell": ["B", "C"]}
    plan = RunPlan.skip_existing([PlanItem("B", "tcell", Status.COMPLETE),
                                  PlanItem("C", "tcell", Status.MISSING)])
    assert find_missing_segmentation(md, ["tcell"], plan=plan) == {"tcell": ["C"]}
    assert find_missing_segmentation(md, ["tumor"]) == {"tumor": ["A", "B", "C"]}


# ─────────────────────────────────────────────────────────────────────────────
# Tracking page: the run is blocked before anything starts
# ─────────────────────────────────────────────────────────────────────────────
S3 = ("s1", "s2", "s3")
CTS = (("tcell", "im"), ("macro", "im"))


@pytest.fixture(autouse=True)
def _show_dialogs(monkeypatch):
    """The suite sets BEHAV3D_NO_BUSY_DIALOG; these tests drive the (guarded) dialog itself."""
    monkeypatch.delenv("BEHAV3D_NO_BUSY_DIALOG", raising=False)


def _env(tmp_path, monkeypatch, drop=(("s2", "tcell"),), samples=S3, cts=CTS):
    loader = syn.project(tmp_path, samples=samples, T=3, cell_types=cts)
    md = loader.metadata
    out = Path(loader.output_dir)
    for s in samples:
        for ct, p in cts:
            if (s, ct) in drop:
                continue
            syn.make_segments(out, s, ct, T=3, md=md, prefix=p)
    md.to_csv(loader.metadata_csv_path, index=False)
    env = SimpleNamespace(loader=loader, out=out, logs=[], runs=[], failed=[])
    env.shown = syn.guard_modals(monkeypatch)
    env.prompts = syn.patch_run_plan(monkeypatch, "overwrite")
    from behav3d.napari._tracking import CellTypeTrackingPanel

    def stub(self, cell_type, overwrite=False, params=None, progress_cb=None, plan=None):
        env.runs.append(cell_type)
        return self.metadata_loader.metadata

    monkeypatch.setattr(CellTypeTrackingPanel, "_run_tracking_for", stub)
    return env


def _warned(env):
    return [t for k, _title, t in env.shown if k in ("warning", "exec", "critical", "information")]


def test_single_cell_type_run_is_blocked_with_listed_message(tmp_path, monkeypatch):
    from behav3d.napari._tracking import CellTypeTrackingPanel

    env = _env(tmp_path, monkeypatch)
    panel = CellTypeTrackingPanel("tcell", "immune", env.loader, all_cell_types=["tcell"],
                                  category_types=["tcell"], log_callback=env.logs.append)
    panel._on_run_clicked()
    syn.wait_idle()
    assert env.runs == [], "nothing tracked"
    assert env.prompts == [], "no existing-outputs prompt: the run never got that far"
    boxes = _warned(env)
    assert len(boxes) == 1
    for text in (boxes[0], "\n".join(env.logs)):
        assert "tcell" in text and "s2" in text and "s1" not in text.replace("Segmentation", "")
        assert "Segmentation tab" in text and "keep existing results" in text
    assert not panel._bg.is_running()


def test_single_cell_type_run_proceeds_when_segmentation_present(tmp_path, monkeypatch):
    from behav3d.napari._tracking import CellTypeTrackingPanel

    env = _env(tmp_path, monkeypatch, drop=())
    panel = CellTypeTrackingPanel("tcell", "immune", env.loader, all_cell_types=["tcell"],
                                  category_types=["tcell"], log_callback=env.logs.append)
    panel._on_run_clicked()
    syn.wait_idle()
    assert env.runs == ["tcell"] and _warned(env) == []


def test_batch_run_is_blocked_and_reports_every_cell_type(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, drop=(("s2", "tcell"), ("s1", "macro"), ("s3", "macro")))
    tab = _tab(env)
    cb = {"on_failed": env.failed.append, "on_done": lambda *_: env.failed.append("DONE")}
    tab.run_batch_tracking(interactive=False, block=True, extra_callbacks=cb)
    syn.wait_idle()
    assert env.runs == []
    assert len(env.failed) == 1 and env.failed[0] != "DONE"
    msg = env.failed[0]
    assert "tcell" in msg and "macro" in msg and "s2" in msg and "s1" in msg and "s3" in msg
    assert "\n" not in msg, "one line, so it reads as the queue row text"
    log = tab.log_box.toPlainText()
    assert "tcell: s2" in log and "macro: s1, s3" in log


def test_no_dialog_when_dialogs_are_suppressed_but_still_blocked_and_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("BEHAV3D_NO_BUSY_DIALOG", "1")
    from behav3d.napari._tracking import CellTypeTrackingPanel

    env = _env(tmp_path, monkeypatch)
    panel = CellTypeTrackingPanel("tcell", "immune", env.loader, all_cell_types=["tcell"],
                                  category_types=["tcell"], log_callback=env.logs.append)
    panel._on_run_clicked()
    syn.wait_idle()
    assert env.runs == [] and _warned(env) == []
    assert any("s2" in m and "Segmentation tab" in m for m in env.logs)


def test_multicolor_run_is_blocked(tmp_path, monkeypatch):
    from behav3d.napari._tracking import MulticolorTrackingPanel

    mc = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))
    env = _env(tmp_path, monkeypatch, cts=mc, drop=(("s3", "rg_2_multicolor"),))
    panel = MulticolorTrackingPanel("rg", [c for c, _p in mc], "immune", env.loader,
                                    log_callback=env.logs.append)
    panel._on_run_clicked()
    syn.wait_idle()
    assert env.runs == [] and env.prompts == []
    assert len(_warned(env)) == 1 and "rg_2_multicolor: s3" in _warned(env)[0]
    assert "rg_1_multicolor" not in _warned(env)[0]


ORGCTS = (("or", "or"), ("tumor", "or"), ("tcell", "im"))


def test_all_organoids_panel_run_is_blocked(tmp_path, monkeypatch):
    from behav3d.napari._tracking import AllOrganoidsPropagationPanel
    from behav3d.preprocessing.tracking import propagation_tracking as pt

    env = _env(tmp_path, monkeypatch, cts=ORGCTS, drop=(("s2", "tumor"), ("s3", "or"), ("s3", "tumor")))
    calls = []
    monkeypatch.setattr(pt, "run_propagation_tracking", lambda **kw: calls.append(kw))
    panel = AllOrganoidsPropagationPanel(["or", "tumor"], env.loader, env.logs.append, None, lambda *a: None)
    panel._on_run_clicked()
    syn.wait_idle()
    assert calls == [] and env.prompts == []
    boxes = _warned(env)
    assert len(boxes) == 1
    for text in (boxes[0], "\n".join(env.logs)):
        assert "tumor: s2, s3" in text and "or: s3" in text and "Segmentation tab" in text
    assert not panel._bg.is_running()


def test_batch_with_joint_organoids_reports_organoids_and_other_cell_types(tmp_path, monkeypatch):
    from behav3d.preprocessing.tracking import propagation_tracking as pt

    env = _env(tmp_path, monkeypatch, cts=ORGCTS, drop=(("s2", "tumor"), ("s1", "tcell")))
    calls = []
    monkeypatch.setattr(pt, "run_propagation_tracking", lambda **kw: calls.append(kw))
    tab = _tab(env)
    cb = {"on_failed": env.failed.append, "on_done": lambda *_: env.failed.append("DONE")}
    tab.run_batch_tracking(interactive=False, block=True, extra_callbacks=cb)
    syn.wait_idle()
    assert calls == [] and env.runs == []
    assert len(env.failed) == 1 and env.failed[0] != "DONE"
    assert "tumor: s2" in env.failed[0] and "tcell: s1" in env.failed[0]
    assert "\n" not in env.failed[0]


def test_batch_with_joint_organoids_proceeds_when_everything_is_segmented(tmp_path, monkeypatch):
    from behav3d.preprocessing.tracking import propagation_tracking as pt

    env = _env(tmp_path, monkeypatch, cts=ORGCTS, drop=())
    calls = []
    monkeypatch.setattr(pt, "run_propagation_tracking", lambda metadata=None, **kw: (calls.append(kw), metadata)[1])
    tab = _tab(env)
    tab.run_batch_tracking(interactive=False, block=True, extra_callbacks={"on_failed": env.failed.append})
    syn.wait_idle()
    assert env.failed == [] and len(calls) == 1 and env.runs == ["tcell"]


def test_interactive_batch_run_shows_one_dialog(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch)
    tab = _tab(env)
    tab.run_batch_tracking(interactive=True, block=False)
    syn.wait_idle()
    assert env.runs == [] and env.prompts == []
    assert len(_warned(env)) == 1 and "s2" in _warned(env)[0]


def _tab(env):
    from napari.components import ViewerModel

    from behav3d.napari._tracking import TrackingTab

    tab = TrackingTab(ViewerModel(), env.loader)
    tab._rebuild_tabs()
    syn.pump(20)
    return tab


def test_queue_row_gets_the_plain_message_from_a_backend_error():
    """A backend error reaches the queue row as plain text (the worker sends ``str(exc)``)."""
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    with pytest.raises(_err()) as exc:
        resolve_segments(_row(), "tcell")
    text = str(exc.value)
    assert text.startswith("No segmentation found for cell type 'tcell' in sample 'S7'.")
    assert "Traceback" not in text and "KeyError" not in text


# ─────────────────────────────────────────────────────────────────────────────
# Notebook (ipywidgets) tracking panel: same message, nothing tracked
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("together", [False, True], ids=["single", "all-organoids"])
def test_notebook_panel_prints_the_message_and_tracks_nothing(tmp_path, monkeypatch, together):
    pytest.importorskip("ipywidgets")
    from behav3d.widgets import tracking as wt

    env = _env(tmp_path, monkeypatch, cts=ORGCTS, drop=(("s2", "tumor"), ("s2", "tcell")))
    env.loader.behav3d_parameters_path = tmp_path / "behav3d_parameters.yml"
    ran = []
    for name in ("run_propagation_tracking", "run_btracking", "run_laptracking",
                 "run_trackpy_tracking_generic", "run_bounded_propagation_tracking"):
        monkeypatch.setattr(wt, name, lambda *a, **k: ran.append(name))
    printed = []  # an Output widget only captures prints inside a notebook kernel
    monkeypatch.setattr(wt, "print", lambda *a, **k: printed.append(" ".join(map(str, a))), raising=False)
    group = {"organoid_types": ["or", "tumor"], "enabled": True} if together else None
    panel = wt.TrackingPanel(env.loader, "or" if together else "tcell", organoid_group_context=group)
    panel._run_tracking_internal(merge_multicolor=False)
    out = "\n".join(printed)
    assert ran == []
    assert ("tumor: s2" if together else "tcell: s2") in out and "Segmentation tab" in out
