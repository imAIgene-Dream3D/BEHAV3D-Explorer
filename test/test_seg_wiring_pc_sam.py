"""Pixel Classifier and Cellpose-SAM page wiring to ``LiveRunSession`` (T17).

Covers: Run -> Stop on the page buttons (connection order), the backend keywords
(``events``/``stop``/``preview_cache_bytes``, no ``buttons=``), STOPPED / DONE / FAILED
outcomes and the queue callbacks, the late Stop that counts as done, the finished
samples' paths after a failure (R-22), the Pixel Classifier multicolor cleanup limited to
the samples segmented in this run (B4), and Cellpose-SAM: one session for all cell types,
the per-cell-type loop ending on Stop, the cell-type numbering over the whole run (D13),
the preview button kept locked while the env status refreshes (D8), no finished dialog.

Synthetic data only (``_live_preview_synth``); the backends are stubbed (no classifier,
no Cellpose-SAM env or sidecar).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import _live_preview_synth as syn

SAM_CTS = (("tcell", "im"), ("tumor", "ot"))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers (Qt-free)
# ─────────────────────────────────────────────────────────────────────────────
def test_samples_with_new_paths():
    from behav3d.napari import _segmentation as seg

    before = pd.DataFrame({
        "sample_name": ["s1", "s2", "s3"],
        "im_tcell_segments_image_path": ["/a/s1.zarr", None, None],
        "dead_mask_path": [None, None, "/a/s3_dead.zarr"],
        "im_tcell_line_condition": ["x", "y", "z"],
    })
    snap = seg._filled_path_columns(before)
    assert snap == {"s1": {"im_tcell_segments_image_path"}, "s2": set(), "s3": {"dead_mask_path"}}
    after = before.copy()
    after.loc[1, "im_tcell_segments_image_path"] = "/a/s2.zarr"  # completed in this run
    after.loc[2, "im_tcell_line_condition"] = "changed"           # not a path column
    assert seg._samples_with_new_paths(snap, after) == ["s2"]
    assert seg._samples_with_new_paths(snap, before) == []


def test_preview_cache_bytes(tmp_path):
    from behav3d.napari import _segmentation as seg

    loader = syn.project(tmp_path, samples=("s1",), T=6, C=3, zyx=(4, 8, 8))
    got = seg._preview_cache_bytes(loader.metadata, loader.output_dir, n_label_arrays=2)
    raw = 3 * 4 * 8 * 8 * 2          # one raw frame, uint16
    labels = 2 * 4 * 8 * 8 * 4       # two label frames, counted at 4 bytes
    assert got == 2 * (raw + labels), "newest + on-screen frame"
    assert seg._preview_cache_bytes(None, tmp_path, 2) == 0
    md = pd.DataFrame({"sample_name": ["nope"], "raw_image_path": [str(tmp_path / "missing.zarr")]})
    assert seg._preview_cache_bytes(md, tmp_path / "x", 2) == 0, "unreadable -> 0"


def test_pass_numbering_rewrites_cell_type_place():
    from behav3d.core.live_run import RunLedger
    from behav3d.napari import _segmentation as seg

    ledger = RunLedger()
    ev = seg._PassNumbering(ledger, ["tcell", "tumor"])
    start = syn.make_start("s1", "/raw.zarr", "TCZYX", (0, 3), {"tumor": "/t.zarr"},
                           cell_type="tumor", ct_index=0, n_cell_types=1)
    ev.sample_started(start)
    ev.timepoint_done("s1", 0, cell_type="tumor")
    ev.sample_finished("s1", cell_type="tumor")
    got = ledger.started()[0]
    assert (got.ct_index, got.n_cell_types) == (1, 2), "tumor (2/2), not (1/1)"
    assert ledger.is_finished("s1", "tumor")
    other = syn.make_start("s1", "/raw.zarr", "TCZYX", (0, 3), {}, cell_type="other",
                           ct_index=0, n_cell_types=1)
    ev.sample_started(other)  # unknown cell type: unchanged
    assert (ledger.started()[-1].ct_index, ledger.started()[-1].n_cell_types) == (0, 1)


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


def _env(tmp_path, monkeypatch, key, preview=False, **stub_kw):
    from behav3d.napari import _segmentation as seg

    stub_kw.setdefault("t_delay", 0.0)
    cts = SAM_CTS if key == "cellpose_sam" else syn.CELL_TYPES
    env = syn.page_env(tmp_path, monkeypatch, key, T=4, cell_types=cts, **stub_kw)
    env.dialogs = []
    monkeypatch.setattr(seg.PixelClassifierWidget, "_prompt_switch_to_viz_after_seg",
                        lambda self: env.dialogs.append("pixel_classifier"), raising=False)
    env.page.run_controls.live_preview_box.setChecked(preview)
    return env


@pytest.mark.parametrize("key", ["pixel_classifier", "cellpose_sam"])
def test_run_click_starts_and_stop_click_stops(tmp_path, monkeypatch, key):
    point = ("s1", "tcell" if key == "cellpose_sam" else None, 1)
    gates = syn.Gates(point)
    env = _env(tmp_path, monkeypatch, key, per_t_hook=gates)
    page, btn = env.page, syn.run_button(env.page, key)
    btn.click()
    gates.wait_reached(*point)
    session = page.live_session
    assert session is not None, "page.live_session is set while running"
    assert page.run_controls.is_busy() and page.run_controls.stop_button is btn, "Run turned into Stop"
    assert btn.isEnabled(), "Stop is clickable (the button is not handed to BackgroundOperation)"
    assert not session.stop.is_set(), "the starting click is not a Stop click"
    assert len(env.stub.calls) == 1
    call = env.stub.calls[0]
    assert call["stop"] is session.stop
    if key == "pixel_classifier":
        assert call["events"] is session.events
        assert call["preview_cache_bytes"] == 0, "preview off: nothing left out of the RAM estimate"
    else:
        assert call["events"] is not None and call["events"] is not session.events  # numbering wrapper

    (page._on_run_segmentation_clicked if key == "pixel_classifier" else page._on_run_clicked)()
    btn.click()  # Stop
    assert session.stop.is_set()
    gates.release()
    syn.wait_idle()
    syn.pump(50)
    assert len(env.stub.calls) == 1, "no second run, and Cellpose-SAM starts no next cell type"
    want = [("tcell", "s1")] if key == "cellpose_sam" else ["s1"]
    assert env.stub.started == want, f"nothing started after Stop: {env.stub.started}"
    assert page.live_session is None and not page.run_controls.is_busy()
    assert env.dialogs == [], "no finished dialog after Stop (R-15)"
    assert "finished successfully" not in syn.log_text(env.tab)
    assert "Cellpose-SAM finished" not in syn.log_text(env.tab)


def test_pc_preview_cache_bytes_with_preview(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "pixel_classifier", preview=True)
    syn.run_page(env.page, "pixel_classifier", live_preview=True)
    syn.wait_idle()
    syn.pump(50)
    assert env.stub.calls[0]["preview_cache_bytes"] > 0
    assert env.dialogs == ["pixel_classifier"], "a completed run shows its finished dialog once"


@pytest.mark.parametrize("key", ["pixel_classifier", "cellpose_sam"])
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

    calls.clear()  # the next run resumes and finishes
    syn.run_page(env.page, key, interactive=False, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls == ["on_done"], calls
    assert env.dialogs == [], "no finished dialog for queue runs"


def test_pc_late_stop_counts_as_done(tmp_path, monkeypatch):
    """Stop requested after the last sample finished: the run completed, so it is DONE."""
    env = _env(tmp_path, monkeypatch, "pixel_classifier")
    calls, cbs = _callbacks()
    env.stub.on_done = lambda s: (s == "s2") and env.page.live_session.stop.request()
    syn.run_page(env.page, "pixel_classifier", interactive=True, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls == ["on_done"], calls
    assert env.dialogs == ["pixel_classifier"], "a completed run shows its finished dialog"


def test_pc_failure_keeps_finished_sample_paths(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "pixel_classifier", fail_at=("s2", 2))
    calls, cbs = _callbacks()
    syn.run_page(env.page, "pixel_classifier", interactive=True, extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls and calls[0][0] == "on_failed", calls
    assert env.dialogs == []
    for ct, prefix in syn.CELL_TYPES:
        assert syn.csv_paths(env.csv, "s1", ct, prefix), f"s1 {ct} path kept in the CSV (R-22)"
        assert not syn.csv_paths(env.csv, "s2", ct, prefix), f"s2 {ct} has no path"
    assert env.page.live_session is None and not env.page.run_controls.is_busy()
    assert env.tab.progress_row.lbl.text().startswith("Failed at s2")


def test_pc_cleanup_only_for_samples_of_this_run(tmp_path, monkeypatch):
    """B4: after Stop in s2, the multicolor cleanup gets s1 only; the CSV gets every row."""
    from behav3d.napari import _segmentation as seg

    seen = []
    real = seg._finalize_segmentation_metadata

    def spy(updated, output_dir, metadata_csv, log_fn, skip_unified=False,
            touched_cell_types=None, samples=None):
        seen.append(None if samples is None else sorted(samples))
        return real(updated, output_dir, metadata_csv, log_fn, skip_unified=skip_unified,
                    touched_cell_types=touched_cell_types, samples=samples)

    monkeypatch.setattr(seg, "_finalize_segmentation_metadata", spy)
    gates = syn.Gates(("s2", None, 1))
    env = _env(tmp_path, monkeypatch, "pixel_classifier", per_t_hook=gates)
    syn.run_page(env.page, "pixel_classifier")
    gates.wait_reached("s2", None, 1)
    syn.run_button(env.page, "pixel_classifier").click()
    gates.release()
    syn.wait_idle()
    syn.pump(50)
    assert seen == [["s1"]], seen
    assert list(pd.read_csv(env.csv)["sample_name"]) == ["s1", "s2"]
    assert syn.csv_paths(env.csv, "s1", "tcell", "im") and not syn.csv_paths(env.csv, "s2", "tcell", "im")
    assert env.tab.progress_row.lbl.text().startswith("Stopped at s2")


def test_pc_block_path_runs_without_session(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "pixel_classifier")
    calls, cbs = _callbacks()
    env.page.run_batch_segmentation(interactive=False, block=True, extra_callbacks=cbs)
    assert calls == ["on_done"]
    call = env.stub.calls[0]
    assert call.get("stop") is None, "no Stop on the synchronous path"
    assert call.get("events") is not None, "events still feed the cleanup filter"
    assert call.get("preview_cache_bytes") == 0
    assert env.page.live_session is None


# ─────────────────────────────────────────────────────────────────────────────
# Cellpose-SAM specifics
# ─────────────────────────────────────────────────────────────────────────────
def test_sam_one_session_numbers_cell_types_over_the_run(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "cellpose_sam")
    calls, cbs = _callbacks()
    sessions = []
    env.stub.before_start = lambda s: sessions.append(env.page.live_session)
    syn.run_page(env.page, "cellpose_sam", extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls == ["on_done"], calls
    assert len(env.stub.calls) == 2, "one backend call per cell type"
    assert [c["label_name"] for c in env.stub.calls] == ["tcell", "tumor"]
    assert len({id(s) for s in sessions}) == 1 and sessions[0] is not None, "one session for every pass"
    starts = sessions[0].events.started()
    assert [(s.cell_type, s.sample, s.ct_index, s.n_cell_types) for s in starts] == [
        ("tcell", "s1", 0, 2), ("tcell", "s2", 0, 2), ("tumor", "s1", 1, 2), ("tumor", "s2", 1, 2)]
    assert env.dialogs == [] and not [s for s in env.shown if s[0] == "question"], "no finished dialog"
    for ct, prefix in SAM_CTS:
        for s in ("s1", "s2"):
            assert syn.csv_paths(env.csv, s, ct, prefix), f"{s} {ct} path in the CSV"


def test_sam_single_cell_type_is_one_of_one(tmp_path, monkeypatch):
    """The stub numbers tumor (2/2) from its own list; the page's run has one cell type."""
    env = _env(tmp_path, monkeypatch, "cellpose_sam")
    env.page.check_all_cell_types.setChecked(False)
    env.page.cell_type_combo.setCurrentText("tumor")
    sessions = []
    env.stub.before_start = lambda s: sessions.append(env.page.live_session)
    syn.run_page(env.page, "cellpose_sam", live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    starts = sessions[0].events.started()
    assert {(s.cell_type, s.ct_index, s.n_cell_types) for s in starts} == {("tumor", 0, 1)}


def test_sam_env_refresh_keeps_buttons_locked(tmp_path, monkeypatch):
    from behav3d.napari import _run_controls as rcm

    gates = syn.Gates(("s1", "tcell", 1))
    env = _env(tmp_path, monkeypatch, "cellpose_sam", per_t_hook=gates)
    page = env.page
    tip = page.btn_preview.toolTip()
    syn.run_page(page, "cellpose_sam", live_preview=False)
    gates.wait_reached("s1", "tcell", 1)
    page._refresh_env_status()
    page._on_metadata_updated()  # also calls _refresh_env_status
    assert not page.btn_preview.isEnabled(), "Preview stays locked during the run (D8)"
    assert page.btn_preview.toolTip() == rcm.BUSY_TIP
    page.btn_run.click()  # Stop
    page._refresh_env_status()
    assert not page.btn_run.isEnabled(), "Stopping: the env refresh does not unlock it"
    gates.release()
    syn.wait_idle()
    syn.pump(50)
    assert page.btn_preview.isEnabled() and page.btn_preview.toolTip() == tip
    assert page.btn_run.isEnabled() and page.btn_run.text() == "▶  Run Cellpose-SAM"


def test_sam_failure_keeps_finished_pass_paths(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "cellpose_sam", fail_at=("s2", 2))
    calls, cbs = _callbacks()
    syn.run_page(env.page, "cellpose_sam", extra_callbacks=cbs, live_preview=False)
    syn.wait_idle()
    syn.pump(50)
    assert calls and calls[0][0] == "on_failed", calls
    assert syn.csv_paths(env.csv, "s1", "tcell", "im"), "s1 tcell path kept in the CSV (R-22)"
    assert not syn.csv_paths(env.csv, "s2", "tcell", "im")
    assert len(env.stub.calls) == 1, "tumor not started after the failure"
    assert env.tab.progress_row.lbl.text().startswith("Failed at tcell")
    assert env.page.live_session is None and not env.page.run_controls.is_busy()


def test_sam_block_path_unchanged(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, "cellpose_sam")
    calls, cbs = _callbacks()
    env.page.run_batch_cellpose_sam(interactive=False, block=True, extra_callbacks=cbs)
    assert calls == ["on_done"]
    assert all("events" not in c and "stop" not in c for c in env.stub.calls), \
        "the synchronous path passes no live-run keywords (as before)"
    assert env.page.live_session is None
