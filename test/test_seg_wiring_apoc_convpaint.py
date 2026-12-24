"""APOC, ConvPaint and Cellpose v3 page wiring to ``LiveRunSession`` (T13).

Covers: the multicolor cleanup limited to the samples finished in a run and merged back
(B4, optional ``samples=``), Run -> Stop on the page buttons (connection order), STOPPED /
DONE / FAILED outcomes and the queue callbacks, the late Stop that counts as done, the
finished samples' paths after a failure (R-22), and Cellpose v3: the manual-edit session,
the mark on the GUI thread after the run (B28/B38) and the backend skip of excluded units
with missing masks (B25).

Synthetic data only (``_live_preview_synth``); the backends are stubbed.
"""
import threading
from pathlib import Path

import pandas as pd
import pytest

import _live_preview_synth as syn

FAMILY = ("tcells_1_multicolor", "tcells_2_multicolor")


# ─────────────────────────────────────────────────────────────────────────────
# B4: cleanup only for the samples finished in this run
# ─────────────────────────────────────────────────────────────────────────────
def _family_md():
    rows = []
    for s in ("s1", "s2", "s3"):
        row = {"sample_name": s}
        for ct in FAMILY:
            row[f"im_{ct}_line_condition"] = "a"
            row[f"im_{ct}_segments_image_path"] = f"/seg/{s}_{ct}.zarr"
        rows.append(row)
    md = pd.DataFrame(rows)
    md.loc[1, f"im_{FAMILY[0]}_segments_image_path"] = None  # s2: cleared by a stopped recreate
    return md


@pytest.fixture
def fake_correction(monkeypatch):
    """Stand-in for the per-family correction: records the samples it got, rewrites their paths."""
    from behav3d.preprocessing.segmentation import multicolor_segment_processing as msp

    seen = []

    def fake(metadata, output_dir, base_cell_type, n_channels, overwrite=True, n_workers=1, **kw):
        seen.append(list(metadata["sample_name"]))
        out = metadata.copy()
        for ct in FAMILY:
            col = f"im_{ct}_segments_image_path"
            out[col] = [f"/corrected/{s}_{ct}.zarr" for s in out["sample_name"]]
        return out

    monkeypatch.setattr(msp, "apply_multicolor_segment_correction_for_base", fake)
    return seen


def test_cleanup_only_for_finished_samples_merged_back(tmp_path, fake_correction):
    from behav3d.napari import _segmentation as seg

    md = _family_md()
    logs = []
    out = seg.run_multicolor_cleanup(md, tmp_path, logs.append, samples=["s1", " s3"])
    assert fake_correction == [["s1", "s3"]], "only the finished samples are cleaned"
    assert list(out["sample_name"]) == ["s1", "s2", "s3"], "every row kept, same order"
    col0, col1 = (f"im_{ct}_segments_image_path" for ct in FAMILY)
    assert out.loc[0, col0] == f"/corrected/s1_{FAMILY[0]}.zarr"
    assert out.loc[2, col1] == f"/corrected/s3_{FAMILY[1]}.zarr"
    assert pd.isna(out.loc[1, col0]), "s2 keeps its cleared path"
    assert out.loc[1, col1] == f"/seg/s2_{FAMILY[1]}.zarr", "s2 untouched"
    assert pd.isna(md.loc[1, col0]) and md.loc[0, col0] == f"/seg/s1_{FAMILY[0]}.zarr", \
        "the input table is not changed in place"


def test_cleanup_no_finished_sample_and_old_behaviour(tmp_path, fake_correction):
    from behav3d.napari import _segmentation as seg

    md = _family_md()
    assert seg.run_multicolor_cleanup(md, tmp_path, print, samples=[]) is md
    assert fake_correction == [], "nothing finished: no cleanup"
    out = seg.run_multicolor_cleanup(md, tmp_path, print)  # Pixel Classifier's call (B34)
    assert fake_correction == [["s1", "s2", "s3"]], "samples=None cleans every sample, as before"
    assert len(out) == 3


def test_finalize_writes_whole_table_and_convpaint_has_no_cleanup(tmp_path, fake_correction):
    from behav3d.napari import _segmentation as seg

    md = _family_md()
    csv = tmp_path / "metadata.csv"
    out = seg._finalize_segmentation_metadata(md, tmp_path, str(csv), print, samples=["s2"])
    assert fake_correction == [["s2"]]
    on_disk = pd.read_csv(csv)
    assert list(on_disk["sample_name"]) == ["s1", "s2", "s3"], "the CSV gets the whole table"
    assert on_disk.loc[0, f"im_{FAMILY[0]}_segments_image_path"] == f"/seg/s1_{FAMILY[0]}.zarr"
    assert out.loc[1, f"im_{FAMILY[0]}_segments_image_path"] == f"/corrected/s2_{FAMILY[0]}.zarr"

    fake_correction.clear()
    logs = []
    same = seg._finalize_segmentation_metadata(md, tmp_path, "", logs.append,
                                               skip_unified=True, samples=["s1"])
    assert same is md and fake_correction == [], "ConvPaint: no multicolor cleanup"


def test_merge_with_wrong_row_count_keeps_table():
    from behav3d.napari import _segmentation as seg

    md = _family_md()
    rows = (md["sample_name"] == "s1").to_numpy()
    logs = []
    out = seg._merge_cleaned_rows(md, rows, md[rows], md.iloc[0:0], logs.append)
    assert out is md and any("different number of rows" in m for m in logs)


# ─────────────────────────────────────────────────────────────────────────────
# Page runs (real Segmentation tab, stub backend)
# ─────────────────────────────────────────────────────────────────────────────
def _callbacks():
    calls = []
    cbs = {
        "on_done": lambda r=None: calls.append("on_done"),
        "on_failed": lambda e=None: calls.append(("on_failed", e)),
        "on_stopped": lambda m=None: calls.append("on_stopped"),
    }
    return calls, cbs


def _env(tmp_path, monkeypatch, key, **stub_kw):
    from behav3d.napari import _segmentation as seg

    stub_kw.setdefault("t_delay", 0.0)
    env = syn.page_env(tmp_path, monkeypatch, key, T=4, **stub_kw)
    env.dialogs = []
    monkeypatch.setattr(seg.APOCWidget, "_prompt_visualize_after_apoc_segmentation",
                        lambda self: env.dialogs.append("apoc"), raising=False)
    monkeypatch.setattr(seg.ConvPaintWidget, "_prompt_visualize_after_segmentation",
                        lambda self: env.dialogs.append("convpaint"), raising=False)
    env.page.run_controls.live_preview_box.setChecked(False)
    return env


@pytest.mark.parametrize("key", ["apoc", "convpaint"])
def test_run_click_starts_and_stop_click_stops(tmp_path, monkeypatch, key):
    gates = syn.Gates(("s1", None, 1))
    env = _env(tmp_path, monkeypatch, key, per_t_hook=gates)
    page, btn = env.page, env.page.btn_run_segmentation
    btn.click()
    gates.wait_reached("s1", None, 1)
    session = page.live_session
    assert session is not None, "page.live_session is set while running"
    assert page.run_controls.is_busy(), "Run turned into Stop"
    assert not session.stop.is_set(), "the starting click is not a Stop click"
    assert len(env.stub.calls) == 1

    page._on_run_button_clicked()  # the Run slot does nothing while busy
    btn.click()  # Stop
    assert session.stop.is_set()
    gates.release()
    syn.wait_idle()
    syn.pump(50)
    assert len(env.stub.calls) == 1, "no second run"
    assert env.stub.started == ["s1"], "s2 was not started after Stop"
    assert page.live_session is None and not page.run_controls.is_busy()
    assert env.dialogs == [], "no finished dialog after Stop (R-15)"
    assert "finished!" not in syn.log_text(env.tab)


@pytest.mark.parametrize("key", ["apoc", "convpaint"])
def test_queue_callbacks_stopped_then_done(tmp_path, monkeypatch, key):
    env = _env(tmp_path, monkeypatch, key)
    calls, cbs = _callbacks()
    stop_once = []

    def hook(s, ct, t):
        if t == 0 and not stop_once:
            stop_once.append(s)
            env.page.live_session.stop.request()

    env.stub.per_t_hook = hook
    syn.run_page(env.page, key, interactive=False, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls == ["on_stopped"], f"a stopped run fires on_stopped and no on_done: {calls}"
    assert env.page.live_session is None

    calls.clear()  # the next run resumes s1 and runs s2
    syn.run_page(env.page, key, interactive=False, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls == ["on_done"], calls
    assert env.stub.started[-2:] == ["s1", "s2"]


def test_late_stop_counts_as_done(tmp_path, monkeypatch):
    """Stop requested after the last sample finished: the run completed, so it is DONE."""
    env = _env(tmp_path, monkeypatch, "apoc")
    calls, cbs = _callbacks()
    env.stub.on_done = lambda s: (s == "s2") and env.page.live_session.stop.request()
    syn.run_page(env.page, "apoc", interactive=True, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls == ["on_done"], calls
    assert env.dialogs == ["apoc"], "a completed run shows its finished dialog"


def test_failure_keeps_finished_sample_paths(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "apoc", fail_at=("s2", 2))
    calls, cbs = _callbacks()
    syn.run_page(env.page, "apoc", interactive=True, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls and calls[0][0] == "on_failed", calls
    assert env.dialogs == []
    for ct, prefix in syn.CELL_TYPES:
        assert syn.csv_paths(env.csv, "s1", ct, prefix), f"s1 {ct} path kept in the CSV (R-22)"
        assert not syn.csv_paths(env.csv, "s2", ct, prefix), f"s2 {ct} has no path"
    assert env.page.live_session is None and not env.page.run_controls.is_busy()


def test_block_path_runs_without_session(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "apoc")
    calls, cbs = _callbacks()
    env.page._on_run_segmentation(interactive=False, block=True, extra_callbacks=cbs)
    assert calls == ["on_done"]
    assert env.stub.calls[0].get("stop") is None, "no Stop on the synchronous path"
    assert env.stub.calls[0].get("events") is not None, "events still feed the cleanup filter"
    assert env.page.live_session is None


# ─────────────────────────────────────────────────────────────────────────────
# Cellpose v3
# ─────────────────────────────────────────────────────────────────────────────
class _FakeSession:
    def __init__(self, answer="run"):
        self.answer = answer
        self.marks = []
        self.finished = []
        self.prepared = None

    def prepare(self, plan, **kw):
        self.prepared = dict(kw, plan=plan)
        return None if self.answer == "cancel" else plan

    def mark_replaced(self, sample, cell_type=None):
        self.marks.append((sample, cell_type, threading.current_thread() is threading.main_thread()))
        return 1

    def finish(self, error=None):
        self.finished.append(error)


def _cellpose_env(tmp_path, monkeypatch, *, fail=False, answer="run"):
    from behav3d.napari import _segmentation as seg
    from behav3d.preprocessing.segmentation import cellpose_prediction as cp

    env = syn.page_env(tmp_path, monkeypatch, "apoc", stub=False)
    calls = []

    def stub(output_dir, metadata, pretrained_model_dir, input_channels, label_name="tcell",
             timepoint_range=None, channel_labels_config=None, progress_cb=None, plan=None, **kw):
        calls.append(threading.current_thread() is threading.main_thread())
        if fail:
            raise RuntimeError("stub failure")
        return metadata.copy(), {"processed": ["s1", "s2"], "skipped": []}

    monkeypatch.setattr(cp, "run_cellpose_segmentation", stub)
    session = _FakeSession(answer)
    made = []

    def new_session(page, **kw):
        made.append(kw)
        return session

    monkeypatch.setattr(seg, "_new_live_session", new_session)
    model = tmp_path / "cellpose_model"
    model.mkdir()
    return env, env.tab.cellpose_page, str(model), session, made, calls


def test_cellpose_v3_marks_after_run_on_gui_thread(tmp_path, monkeypatch):
    env, page, model, session, made, calls = _cellpose_env(tmp_path, monkeypatch)
    cb_calls, cbs = _callbacks()
    page.run_batch_cellpose(interactive=True, block=False, cell_type_override="tcell",
                            model_path_override=model, extra_callbacks=cbs)
    syn.wait_idle()
    syn.pump(50)
    assert made and made[0]["page_key"] == "cellpose" and made[0]["live_preview"] is False
    assert made[0]["run_controls"] is False, "warning only: no Run/Stop handling"
    assert session.prepared["cell_types"] == ["tcell"]
    assert calls == [False], "the backend runs on the worker"
    assert session.marks == [("s1", "tcell", True), ("s2", "tcell", True)], \
        "marks for the processed samples, on the GUI thread (B28/B38)"
    assert session.finished == [None]
    assert cb_calls == ["on_done"]


def test_cellpose_v3_failure_writes_no_mark(tmp_path, monkeypatch):
    env, page, model, session, made, calls = _cellpose_env(tmp_path, monkeypatch, fail=True)
    cb_calls, cbs = _callbacks()
    page.run_batch_cellpose(interactive=True, block=False, cell_type_override="tcell",
                            model_path_override=model, extra_callbacks=cbs)
    syn.wait_idle()
    syn.pump(50)
    assert session.marks == [] and cb_calls and cb_calls[0][0] == "on_failed"


def test_cellpose_v3_cancel_in_manual_edit_dialog(tmp_path, monkeypatch):
    env, page, model, session, made, calls = _cellpose_env(tmp_path, monkeypatch, answer="cancel")
    cb_calls, cbs = _callbacks()
    page.run_batch_cellpose(interactive=True, block=False, cell_type_override="tcell",
                            model_path_override=model, extra_callbacks=cbs)
    syn.wait_idle()
    assert calls == [] and cb_calls == [("on_failed", "cancelled")]


def test_cellpose_v3_backend_skips_excluded_missing_unit(tmp_path, monkeypatch):
    """B25: an excluded (sample, cell type) is skipped even when its masks do not exist."""
    from behav3d.core.run_plan import RunPlan, scan_segmentation_items
    from behav3d.preprocessing.segmentation import cellpose_prediction as cp

    loader = syn.project(tmp_path, samples=("s1", "s2", "s3"), T=3)
    syn.make_segments(tmp_path, "s1", "tcell", T=3, md=loader.metadata)

    def fake_pred(image=None, masks_outpath=None, **kw):
        syn.write_label_zarr(masks_outpath, image.shape[0], tuple(image.shape[-3:]))
        return None, None

    monkeypatch.setattr(cp, "run_cellpose_prediction", fake_pred)
    items = scan_segmentation_items(loader.metadata, tmp_path, ["tcell"])
    plan = RunPlan.overwrite_all(items).excluding({("s2", "tcell")})
    _md, summary = cp.run_cellpose_segmentation(
        tmp_path, loader.metadata.copy(), str(tmp_path), ["tcell1"], label_name="tcell",
        channel_labels_config={"channel_labels": {0: "tcell1"}}, plan=plan)
    assert not syn.segments_path(tmp_path, "s2", "tcell").exists(), "excluded + missing: skipped"
    assert "s2" in summary["skipped"]
    assert syn.segments_path(tmp_path, "s3", "tcell").exists(), "not excluded + missing: segmented"
    assert "s3" in summary["processed"]
