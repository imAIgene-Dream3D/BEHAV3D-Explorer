"""Acceptance checks for "⏹  Stop after this timepoint" (spec R-14, R-15).

Real backends where the requirement is about the backend's stop behaviour (Pixel Classifier with
2 workers, APOC on the available OpenCL device, Cellpose-SAM with the fake sidecar); the stub run
where it is about the page and the queue (button colours, labels, logs, queue status).
Per-timepoint work of the real backends is slowed a little (a sleep around a call) so a Stop
can land mid-sample.

New modules are imported inside each test.
"""
import time
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn
import test_accept_backends as tb

SAM_CTS = (("tcell", "im"), ("tumor", "ot"))


def _rc():
    from behav3d.napari import _run_controls as rc

    return rc


def _markers(out, s):
    d = Path(out) / "images" / s
    return {int(p.name.split("_")[-1]) for p in d.glob(".seg_done_*")}


def _real_page(loader, monkeypatch, key):
    syn.guard_modals(monkeypatch)
    syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
    syn.patch_run_plan(monkeypatch, "overwrite")
    tab = syn.seg_tab(monkeypatch, loader)
    page = syn.ready_page(tab, key)
    return tab, page


def _click_stop_and_time(page, key, timeout=60):
    t0 = time.monotonic()
    syn.run_button(page, key).click()
    syn.wait_idle(timeout)
    return time.monotonic() - t0


def _collect(failures, name, fn, skipped=None):
    """Run one case; collect its failure (any exception) instead of stopping the whole check."""
    try:
        fn()
    except pytest.skip.Exception as e:
        if skipped is not None:
            skipped.append(f"{name}: {e}")
    except Exception as e:  # noqa: BLE001 - missing interfaces fail the case, not the module
        failures.append(f"{name}: {type(e).__name__}: {e}")


def _nonzero_frames(path):
    """Timepoints whose frame holds any label (the done set of a run without a journal)."""
    import zarr

    p = Path(path)
    if not p.exists():
        return set()
    a = zarr.open_array(str(p), mode="r")
    return {t for t in range(a.shape[0]) if np.any(a[t])}


# ─────────────────────────────────────────────────────────────────────────────
# K-14
# ─────────────────────────────────────────────────────────────────────────────
def test_k14_stop(tmp_path, monkeypatch):
    """K-14 · R-14 (A-5): Stop ends the run after the timepoint(s) in progress; finished samples are
    in the CSV on disk, the stopped one is not; done sets as specified; Stop before the first done
    leaves nothing done; the Stop button is red (#dc3545) while running, #555 while stopping and its
    own colour after, on all four pages; Cellpose-SAM stops a silent sidecar within 3 s and a Stop
    before "ready" ends as "stopped"; an Overwrite run clears the stopped sample's path and the
    multicolor cleanup leaves it alone; queue and adopted runs end STOPPED."""
    rc = _rc()
    from behav3d.core.queue_model import ItemStatus

    failures, skipped = [], []

    # ── Pixel Classifier (2 workers) ─────────────────────────────────────────
    def pixel_classifier():
        tb.require_pc()
        from behav3d.preprocessing.segmentation import napari_pixelclassifier as npc

        orig = npc.future.predict_segmenter

        def slow(*a, **k):
            time.sleep(0.05)
            return orig(*a, **k)

        monkeypatch.setattr(npc.future, "predict_segmenter", slow)
        loader = tb.pc_project(tmp_path / "pc", ("s1", "s2"), 20)
        tab, page = _real_page(loader, monkeypatch, "pixel_classifier")
        page.spin_workers.setValue(2)
        t_start = time.monotonic()
        syn.run_page(page, "pixel_classifier")
        syn.wait_until(lambda: 3 in _markers(loader.output_dir, "s2"), 120, "s2 done(3)")
        btn = syn.run_button(page, "pixel_classifier")
        assert btn.isEnabled() and btn.text() == rc.STOP_TEXT, "Stop enabled while running (PC)"
        per_t = (time.monotonic() - t_start) / 24.0
        elapsed = _click_stop_and_time(page, "pixel_classifier")
        assert elapsed <= 2 * per_t + 5, f"returned after {elapsed:.1f} s"
        done2 = _markers(loader.output_dir, "s2")
        assert set(range(4)) <= done2 and len(done2) <= 6, f"s2 done {sorted(done2)}"
        time.sleep(1.0)
        assert _markers(loader.output_dir, "s2") == done2, "pending futures ran after Stop"
        assert syn.csv_paths(loader.metadata_csv_path, "s1", "tcell", "im"), "s1 path in the CSV"
        assert not syn.csv_paths(loader.metadata_csv_path, "s2", "tcell", "im"), "s2 has no path"

    # ── APOC (CPU) ───────────────────────────────────────────────────────────
    def apoc():
        from behav3d.preprocessing.segmentation import apoc_segment

        orig = apoc_segment.mark_done

        def slow(*a, **k):
            time.sleep(0.03)
            return orig(*a, **k)

        monkeypatch.setattr(apoc_segment, "mark_done", slow)
        loader = tb.apoc_project(tmp_path / "apoc", ("s1", "s2"), 20)
        tab, page = _real_page(loader, monkeypatch, "apoc")
        seg2 = syn.segments_path(loader.output_dir, "s2", "tcell")
        syn.run_page(page, "apoc")
        syn.wait_until(lambda: 3 in tb._journal_done(seg2), 180, "s2 done(3)")
        elapsed = _click_stop_and_time(page, "apoc")
        assert elapsed <= 10, f"returned after {elapsed:.1f} s"
        done2 = tb._journal_done(seg2)
        assert done2 in ({0, 1, 2, 3}, {0, 1, 2, 3, 4}), f"s2 done {sorted(done2)}"
        assert syn.csv_paths(loader.metadata_csv_path, "s1", "tcell", "im"), "s1 path in the CSV"
        assert not syn.csv_paths(loader.metadata_csv_path, "s2", "tcell", "im"), "s2 has no path"

    def apoc_stop_before_first_done():
        loader = tb.apoc_project(tmp_path / "apoc0", ("s1",), 4)
        tab, page = _real_page(loader, monkeypatch, "apoc")
        syn.run_page(page, "apoc")
        syn.wait_until(lambda: syn.run_button(page, "apoc").text() == rc.STOP_TEXT, 10, "Stop button")
        _click_stop_and_time(page, "apoc")
        for ct in ("tcell", "organoid"):
            assert not tb._journal_done(syn.segments_path(loader.output_dir, "s1", ct)), "nothing done"

    # ── colours on all four pages (stub run) ─────────────────────────────────
    def colours():
        for key in syn.PAGES:
            cts = SAM_CTS if key == "cellpose_sam" else syn.CELL_TYPES
            point = ("s1", "tcell" if key == "cellpose_sam" else None, 1)
            gates = syn.Gates(point)
            env = syn.page_env(tmp_path / f"col_{key}", monkeypatch, key, cell_types=cts, per_t_hook=gates)
            btn = syn.run_button(env.page, key)
            text0 = btn.text()
            rgb0 = syn.rendered_rgb(btn)
            syn.run_page(env.page, key)
            gates.wait_reached(*point)
            syn.pump(50)
            assert btn.text() == rc.STOP_TEXT == "\u23f9  Stop after this timepoint", f"{key}: {btn.text()!r}"
            assert btn.isEnabled(), f"{key}: Stop enabled while running"
            assert syn.close_to(syn.rendered_rgb(btn), rc.STOP_RED), f"{key}: running {syn.rendered_rgb(btn)}"
            btn.click()
            syn.pump(50)
            assert btn.text() == rc.STOPPING_TEXT == "\u23f9  Stopping after this timepoint\u2026", key
            assert not btn.isEnabled(), f"{key}: disabled while stopping"
            assert syn.close_to(syn.rendered_rgb(btn), "#555555"), f"{key}: stopping {syn.rendered_rgb(btn)}"
            gates.release()
            syn.wait_idle()
            assert btn.text() == text0, f"{key}: text back to {text0!r}"
            assert syn.close_to(syn.rendered_rgb(btn), "#%02x%02x%02x" % rgb0), f"{key}: colour not restored"

    # ── Cellpose-SAM with the fake sidecar ──────────────────────────────────
    def sam_silent():
        syn.install_fake_sidecar(monkeypatch)
        loader = syn.project(tmp_path / "sam_silent", samples=("s1",), T=20, cell_types=SAM_CTS)
        syn.fake_sidecar_config(loader.output_dir, silent_s=10)
        tab, page = _real_page(loader, monkeypatch, "cellpose_sam")
        syn.run_page(page, "cellpose_sam")
        syn.pump(1000)
        btn = syn.run_button(page, "cellpose_sam")
        assert btn.isEnabled() and btn.text() == rc.STOP_TEXT, "Stop enabled while running (SAM)"
        elapsed = _click_stop_and_time(page, "cellpose_sam", timeout=15)
        assert elapsed <= 3.0, f"silent sidecar: returned after {elapsed:.1f} s"

    def sam_before_ready():
        syn.install_fake_sidecar(monkeypatch)
        loader = syn.project(tmp_path / "sam_ready", samples=("s1", "s2"), T=20, cell_types=SAM_CTS)
        syn.fake_sidecar_config(loader.output_dir, ready_delay=3.0)
        shown = syn.guard_modals(monkeypatch)
        syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
        syn.patch_run_plan(monkeypatch, "overwrite")
        tab = syn.seg_tab(monkeypatch, loader)
        page = syn.ready_page(tab, "cellpose_sam")
        syn.run_page(page, "cellpose_sam")
        syn.pump(500)
        _click_stop_and_time(page, "cellpose_sam", timeout=15)
        from behav3d.preprocessing.segmentation.segment_journal import journal_path, read_journal

        j = read_journal(journal_path(syn.segments_path(loader.output_dir, "s1", "tcell")))
        assert not (j or {}).get("done"), f"done set must be empty: {(j or {}).get('done')}"
        lbl = tab.progress_row.lbl.text()
        assert lbl == "Stopped at tcell \u00b7 s1 (0 of 20 timepoints) \u2014 see log", lbl
        assert not [s for s in shown if s[0] in ("critical", "warning")], f"error dialog: {shown}"
        assert "Failed" not in lbl

    def sam_real():
        syn.install_fake_sidecar(monkeypatch)
        cts = (("tcell", "im"),)
        loader = syn.project(tmp_path / "sam_real", samples=("s1", "s2"), T=20, cell_types=cts)
        syn.fake_sidecar_config(loader.output_dir, frame_s=0.15)
        tab, page = _real_page(loader, monkeypatch, "cellpose_sam")
        seg2 = syn.segments_path(loader.output_dir, "s2", "tcell")
        syn.run_page(page, "cellpose_sam")
        syn.wait_until(lambda: 3 in _nonzero_frames(seg2), 120, "SAM s2 done(3)")
        elapsed = _click_stop_and_time(page, "cellpose_sam", timeout=30)
        assert elapsed <= 0.15 + 5, f"returned after {elapsed:.1f} s"
        done2 = _nonzero_frames(seg2)
        assert set(range(4)) <= done2 and len(done2) <= 5, f"s2 done {sorted(done2)}"
        assert syn.csv_paths(loader.metadata_csv_path, "s1", "tcell", "im"), "s1 path in the CSV"
        assert not syn.csv_paths(loader.metadata_csv_path, "s2", "tcell", "im"), "s2 has no path"

    def stop_is_not_cancel():
        from behav3d.napari import _background_runner as br

        cancels = []
        with monkeypatch.context() as mp:  # the no-op cancel and the stub must not outlive this case
            mp.setattr(br.BackgroundOperation, "cancel",
                       lambda self, *a, **k: cancels.append(1), raising=False)
            gates = syn.Gates(("s1", None, 1))
            env = syn.page_env(tmp_path / "nocancel", mp, "apoc", per_t_hook=gates)
            syn.run_page(env.page, "apoc")
            gates.wait_reached("s1", None, 1)
            syn.run_button(env.page, "apoc").click()
            gates.release()
            syn.wait_idle()
        assert not cancels, "Stop must set a stop request, not call BackgroundOperation.cancel"
        assert ("s2", None, 0) not in env.stub.processed, "the run ended after the timepoint in progress"

    # ── Overwrite + Stop: the stopped sample's path is cleared (real APOC) ───
    def overwrite_clears_path():
        from behav3d.preprocessing.segmentation import apoc_segment

        loader = tb.apoc_project(tmp_path / "ovw", ("s1",), 8)
        md = apoc_segment.run_apoc_segmentation(loader.output_dir, loader.metadata.copy(), "")
        md.to_csv(loader.metadata_csv_path, index=False)
        loader.metadata = md
        assert syn.csv_paths(loader.metadata_csv_path, "s1", "tcell", "im"), "precondition: complete + path"
        orig = apoc_segment.mark_done

        def slow(*a, **k):
            time.sleep(0.1)
            return orig(*a, **k)

        monkeypatch.setattr(apoc_segment, "mark_done", slow)
        tab, page = _real_page(loader, monkeypatch, "apoc")
        seg = syn.segments_path(loader.output_dir, "s1", "tcell")
        syn.run_page(page, "apoc")

        def overwrite_reached_t2():
            # The precondition journal already holds t 0..7: wait until the overwrite has reset it
            # (7 gone) and has done t 2 again, so Stop lands mid-sample of the overwrite.
            d = tb._journal_done(seg)
            return 2 in d and 7 not in d

        syn.wait_until(overwrite_reached_t2, 120, "s1 done(2) after the overwrite reset the journal")
        _click_stop_and_time(page, "apoc")
        assert not syn.csv_paths(loader.metadata_csv_path, "s1", "tcell", "im"), \
            "an overwritten, stopped sample must have no path in the CSV"

    def cleanup_skips_stopped_sample():
        from behav3d.preprocessing.segmentation import multicolor_segment_processing as msp

        calls = []

        def fake(metadata, output_dir, base_cell_type, n_channels, **kw):
            calls.append(sorted(str(s) for s in metadata["sample_name"]))
            return metadata

        monkeypatch.setattr(msp, "apply_multicolor_segment_correction_for_base", fake)
        cts = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))
        gates = syn.Gates(("s2", None, 1))
        env = syn.page_env(tmp_path / "mc", monkeypatch, "apoc", cell_types=cts, per_t_hook=gates)
        syn.run_page(env.page, "apoc")
        gates.wait_reached("s2", None, 1)
        syn.run_button(env.page, "apoc").click()
        gates.release()
        syn.wait_idle()
        assert all("s2" not in c for c in calls), f"cleanup touched the stopped sample: {calls}"

    # ── queue-started run and adopted manual run ─────────────────────────────
    def queue_stop():
        import test_accept_live_preview_queue as tq

        gates = syn.Gates(("s1", None, 1))
        env = tq.queue_env(tmp_path / "queue", monkeypatch, per_t_hook=gates)
        seg_step = tq.add_seg_step(env, live_preview=True)
        track_step = tq.add_track_step(env)
        env.panel._on_run_queue()
        gates.wait_reached("s1", None, 1)
        btn = syn.run_button(env.page, "apoc")
        syn.wait_until(lambda: btn.text() == rc.STOP_TEXT, 5, "batch Run reads Stop")
        btn.click()
        gates.release()
        syn.wait_until(lambda: not env.panel.engine.running, 30, "queue stopped")
        syn.wait_idle()
        assert seg_step.status == ItemStatus.STOPPED, seg_step.status
        assert track_step.status == ItemStatus.PENDING, track_step.status
        assert not env.panel.engine.running
        env.stub.per_t_hook = None
        tq.run_queue(env)
        assert seg_step.status == ItemStatus.DONE, f"re-queued on the next Run Queue: {seg_step.status}"
        assert track_step.status == ItemStatus.DONE, track_step.status

    def adopted_stop():
        import test_accept_live_preview_queue as tq

        gates = syn.Gates(("s1", None, 1))
        env = tq.queue_env(tmp_path / "adopt", monkeypatch, per_t_hook=gates)
        syn.run_page(env.page, "apoc")  # a manual run
        gates.wait_reached("s1", None, 1)
        track_step = tq.add_track_step(env)
        external = env.panel._steps[0]
        assert external is not track_step, "the manual run is adopted as the first row"
        syn.run_button(env.page, "apoc").click()
        gates.release()
        syn.wait_until(lambda: not env.panel.engine.running, 20, "queue stopped")
        syn.wait_idle()
        assert external.status == ItemStatus.STOPPED, external.status
        assert track_step.status == ItemStatus.PENDING, track_step.status

    for name, fn in (("pixel_classifier", pixel_classifier), ("apoc", apoc),
                     ("apoc_stop_before_first_done", apoc_stop_before_first_done), ("colours", colours),
                     ("sam_real", sam_real), ("stop_is_not_cancel", stop_is_not_cancel),
                     ("sam_silent", sam_silent), ("sam_before_ready", sam_before_ready),
                     ("overwrite_clears_path", overwrite_clears_path),
                     ("cleanup_skips_stopped_sample", cleanup_skips_stopped_sample),
                     ("queue_stop", queue_stop), ("adopted_stop", adopted_stop)):
        _collect(failures, name, fn, skipped)
        try:
            syn.wait_idle(30)
        except AssertionError:
            pass
        monkeypatch.undo()  # every case starts unpatched (stubs, answers, dialogs of earlier cases)
    assert not failures, "\n".join(failures + [f"(skipped) {x}" for x in skipped])


# ─────────────────────────────────────────────────────────────────────────────
# K-15
# ─────────────────────────────────────────────────────────────────────────────
def test_k15_stop_log(tmp_path, monkeypatch):
    """K-15 · R-15 (A-5): the Stop log names finished, partial and not-started samples from the done
    set, "Skip & Resume" and "Generate Training Data"; no finished dialog or any QMessageBox;
    out-of-order done set {0,1,3} -> "(t 0–1, 3)"; Cellpose-SAM per cell type."""
    from behav3d.core.live_run import format_t_ranges

    assert format_t_ranges({0, 1, 3}) == "t 0\u20131, 3"

    gates = syn.Gates(("sampleB", None, 3))
    env = syn.page_env(tmp_path / "apoc", monkeypatch, "apoc", samples=("sampleA", "sampleB", "sampleC"), T=20,
                       per_t_hook=gates, t_delay=0.0)
    syn.run_page(env.page, "apoc")
    gates.wait_reached("sampleB", None, 3)
    syn.run_button(env.page, "apoc").click()
    gates.release()
    syn.wait_idle()
    log = syn.log_text(env.tab)
    for want in ("sampleB: 4 of 20 timepoints done (t 0\u20133)",
                 "not shown in Visualization until it is complete", "Skip & Resume", "Generate Training Data"):
        assert want in log, f"log lacks {want!r}"
    assert "sampleC" in log.split("sampleB: 4 of 20")[-1], "not-started samples named"
    assert env.shown == [], f"no QMessageBox after Stop: {env.shown}"

    # out of order (Pixel Classifier style): done {0, 1, 3}
    gates = syn.Gates(("sampleB", None, 3))
    env = syn.page_env(tmp_path / "pc", monkeypatch, "pixel_classifier", samples=("sampleA", "sampleB"), T=20,
                       per_t_hook=gates, t_delay=0.0,
                       order_fn=lambda s, todo: ([0, 1, 3, 2] + [t for t in todo if t > 3]) if s == "sampleB" else todo)
    syn.run_page(env.page, "pixel_classifier")
    gates.wait_reached("sampleB", None, 3)
    syn.run_button(env.page, "pixel_classifier").click()
    gates.release()
    syn.wait_idle()
    assert "(t 0\u20131, 3)" in syn.log_text(env.tab), syn.log_text(env.tab)[-400:]

    # Cellpose-SAM, 2 cell types × 2 samples, Stop during (tumor, s1)
    gates = syn.Gates(("s1", "tumor", 1))
    env = syn.page_env(tmp_path / "sam", monkeypatch, "cellpose_sam", cell_types=SAM_CTS, per_t_hook=gates,
                       t_delay=0.0)
    syn.run_page(env.page, "cellpose_sam")
    gates.wait_reached("s1", "tumor", 1)
    syn.run_button(env.page, "cellpose_sam").click()
    gates.release()
    syn.wait_idle()
    log = syn.log_text(env.tab)
    assert "tcell: s1, s2 complete" in log, log[-400:]
    assert "tumor: s1 partial" in log, log[-400:]
    assert env.tab.progress_row.lbl.text().startswith("Stopped at tumor \u00b7 s1"), env.tab.progress_row.lbl.text()
