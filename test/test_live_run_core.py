"""Tests for the Qt-free run contract in ``behav3d.core.live_run`` (T1: R-14, R-15, R-18).

Synthetic sample names and paths only; nothing is written to disk.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from behav3d.core.live_run import (
    NO_PREVIEW_SUFFIX,
    NULL_EVENTS,
    RunEvents,
    RunLedger,
    RunOutcome,
    SampleStart,
    StopRequest,
    failed_label,
    format_t_ranges,
    progress_text,
    stop_log_message,
    stopped_label,
)

EN = "\u2013"
EM = "\u2014"
DOT = "\u00b7"


def _start(sample="s1", t_range=(0, 5), done=(), index=0, n_samples=1, cell_type=None,
           ct_index=0, n_cell_types=1, axis_order="TCZYX"):
    return SampleStart(
        sample=sample, raw_path=Path("raw") / f"{sample}.zarr", axis_order=axis_order,
        t_range=t_range, label_paths={"tcell": Path(f"{sample}_tcell_segments.zarr")},
        done=frozenset(done), index=index, n_samples=n_samples, cell_type=cell_type,
        ct_index=ct_index, n_cell_types=n_cell_types)


class _Recorder:
    def __init__(self):
        self.calls = []

    def sample_started(self, start):
        self.calls.append(("start", start.sample, start.cell_type))

    def timepoint_done(self, sample, t, cell_type=None):
        self.calls.append(("done", sample, t, cell_type))

    def sample_finished(self, sample, cell_type=None):
        self.calls.append(("finished", sample, cell_type))


# ─────────────────────────────────────────────────────────────────────────────
# Qt-free import
# ─────────────────────────────────────────────────────────────────────────────
def test_import_pulls_in_no_qt():
    root = Path(__file__).resolve().parents[1]
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import behav3d.core.live_run; "
            "bad = [m for m in ('qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'napari') if m in sys.modules]; "
            "assert not bad, bad")
    res = subprocess.run([sys.executable, "-I", "-c", code, str(root)], capture_output=True, text=True,
                         timeout=60)
    assert res.returncode == 0, res.stderr


# ─────────────────────────────────────────────────────────────────────────────
# StopRequest, RunOutcome
# ─────────────────────────────────────────────────────────────────────────────
def test_stop_request_basic_and_cross_thread():
    stop = StopRequest()
    assert not stop.is_set()
    assert stop.wait(0.01) is False
    threading.Timer(0.05, stop.request).start()
    t0 = time.monotonic()
    assert stop.wait(2.0) is True
    assert time.monotonic() - t0 < 1.5
    assert stop.is_set()
    stop.request()  # idempotent
    assert stop.is_set()


def test_run_outcome_values():
    assert RunOutcome.DONE == "done" and RunOutcome.STOPPED == "stopped" and RunOutcome.FAILED == "failed"
    assert RunOutcome("stopped") is RunOutcome.STOPPED
    assert isinstance(RunOutcome.DONE, str)


# ─────────────────────────────────────────────────────────────────────────────
# SampleStart, RunEvents, NULL_EVENTS
# ─────────────────────────────────────────────────────────────────────────────
def test_sample_start_normalises_and_is_frozen():
    s = SampleStart(sample="s1", raw_path="raw/s1.zarr", axis_order="TZCYX", t_range=[2, 5],
                    label_paths={"tcell": "a.zarr", "dead mask": "d.zarr"}, done=[2, 3], index=1,
                    n_samples=3)
    assert s.raw_path == Path("raw/s1.zarr") and s.t_range == (2, 5)
    assert s.label_paths == {"tcell": Path("a.zarr"), "dead mask": Path("d.zarr")}
    assert s.done == frozenset({2, 3}) and isinstance(s.done, frozenset)
    assert s.cell_type is None and s.key == (None, "s1")
    assert s.n_timepoints == 4 and s.in_range(5) and not s.in_range(6)
    with pytest.raises(Exception):
        s.sample = "other"  # frozen
    hash(s)  # label_paths is excluded from the hash


def test_null_events_and_protocol():
    assert isinstance(NULL_EVENTS, RunEvents)
    assert isinstance(RunLedger(), RunEvents)
    assert NULL_EVENTS.sample_started(_start()) is None
    assert NULL_EVENTS.timepoint_done("s1", 0) is None
    assert NULL_EVENTS.sample_finished("s1", cell_type="tcell") is None


# ─────────────────────────────────────────────────────────────────────────────
# RunLedger
# ─────────────────────────────────────────────────────────────────────────────
def test_ledger_records_and_forwards_in_order():
    rec = _Recorder()
    ledger = RunLedger([rec])
    assert ledger.current is None and ledger.progress_text() == ""
    ledger.sample_started(_start("s1", (0, 5), done={0, 1}, n_samples=2))
    ledger.timepoint_done("s1", 2)
    ledger.timepoint_done("s1", 2)  # repeated: counted once
    ledger.timepoint_done("s1", 4)
    assert ledger.done("s1") == {0, 1, 2, 4}
    assert ledger.done_this_run("s1") == {2, 4}
    assert ledger.n_done_this_run() == 2
    assert ledger.progress("s1") == (4, 6)
    assert ledger.next_pending("s1") == 3
    assert not ledger.is_complete("s1")
    ledger.sample_finished("s1")
    assert ledger.is_finished("s1") and ledger.is_complete("s1")
    assert ledger.finished_samples() == ["s1"]
    ledger.sample_started(_start("s2", (0, 5), index=1, n_samples=2))
    assert ledger.current.sample == "s2"
    assert [s.sample for s in ledger.started()] == ["s1", "s2"]
    assert ledger.progress("never") == (0, 0) and ledger.next_pending("never") is None
    assert rec.calls == [("start", "s1", None), ("done", "s1", 2, None), ("done", "s1", 2, None),
                         ("done", "s1", 4, None), ("finished", "s1", None), ("start", "s2", None)]


def test_ledger_keys_by_cell_type():
    ledger = RunLedger()
    ledger.sample_started(_start("s1", cell_type="tcell", n_cell_types=2))
    ledger.sample_started(_start("s1", cell_type="tumor", ct_index=1, n_cell_types=2))
    ledger.timepoint_done("s1", 0, cell_type="tumor")
    assert ledger.done("s1", "tumor") == {0}
    assert ledger.done("s1", "tcell") == frozenset()
    assert ledger.done("s1") == frozenset()
    ledger.sample_finished("s1", cell_type="tcell")
    assert ledger.finished_samples("tcell") == ["s1"] and ledger.finished_samples() == []


def test_ledger_listener_errors_are_contained():
    class Broken:
        def sample_started(self, start):
            raise RuntimeError("boom")

        def timepoint_done(self, sample, t, cell_type=None):
            raise RuntimeError("boom")

        def sample_finished(self, sample, cell_type=None):
            raise RuntimeError("boom")

    rec = _Recorder()
    ledger = RunLedger([Broken(), rec])
    ledger.sample_started(_start())
    ledger.timepoint_done("s1", 0)
    ledger.sample_finished("s1")
    assert len(rec.calls) == 3, "later listeners still get every event"
    assert ledger.is_finished("s1")
    ledger.remove_listener(rec)
    ledger.timepoint_done("s1", 1)
    assert len(rec.calls) == 3
    ledger.add_listener(rec)
    ledger.add_listener(rec)  # no duplicates
    ledger.timepoint_done("s1", 2)
    assert len(rec.calls) == 4


def test_ledger_thread_safe_under_contention():
    """Several writers and a busy reader at once: nothing is lost or double counted."""
    ledger = RunLedger()
    n_samples, T = 4, 500
    for i in range(n_samples):
        ledger.sample_started(_start(f"s{i}", (0, T - 1), index=i, n_samples=n_samples))
    stop_reading = threading.Event()

    def worker(i):
        for t in range(T):
            ledger.timepoint_done(f"s{i}", t)

    def reader():
        while not stop_reading.is_set():
            for i in range(n_samples):
                ledger.progress(f"s{i}")
                ledger.done(f"s{i}")
            ledger.n_done_this_run()
            ledger.progress_text()

    r = threading.Thread(target=reader)
    r.start()
    workers = [threading.Thread(target=worker, args=(i,)) for i in range(n_samples)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(10)
    stop_reading.set()
    r.join(10)
    assert ledger.n_done_this_run() == n_samples * T
    assert all(ledger.progress(f"s{i}") == (T, T) for i in range(n_samples))


def test_ledger_hook_is_fast():
    """One worker (as in a run) while the GUI side polls: the hook returns well within 5 ms.

    The 99th percentile is checked rather than the maximum, because a single call can wait
    for Python's GIL switch interval (5 ms) on a loaded machine, whatever the ledger does.
    """
    ledger = RunLedger([_Recorder()])
    T = 2000
    ledger.sample_started(_start("s1", (0, T - 1)))
    stop_reading = threading.Event()

    def reader():
        while not stop_reading.is_set():
            ledger.progress_text()
            ledger.done("s1")
            time.sleep(0.001)

    r = threading.Thread(target=reader)
    r.start()
    times = []
    for t in range(T):
        t0 = time.perf_counter()
        ledger.timepoint_done("s1", t)
        times.append(time.perf_counter() - t0)
    stop_reading.set()
    r.join(10)
    times.sort()
    p99 = times[int(0.99 * len(times))]
    assert p99 < 0.005, f"99th percentile {p99 * 1000:.2f} ms"
    assert ledger.progress("s1") == (T, T)


# ─────────────────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ts, want", [
    ({0, 1, 3}, f"t 0{EN}1, 3"),
    ([3, 1, 0, 1], f"t 0{EN}1, 3"),
    (range(4), f"t 0{EN}3"),
    ({5}, "t 5"),
    ({0, 2, 4}, "t 0, 2, 4"),
    ({0, 1, 2, 7, 8, 10}, f"t 0{EN}2, 7{EN}8, 10"),
    ((), ""),
])
def test_format_t_ranges(ts, want):
    assert format_t_ranges(ts) == want


def test_progress_text_d9():
    # R-18: 2 samples × T=6, after done(s1, 0..2)
    assert progress_text(_start("s1", (0, 5), n_samples=2), 3) == f"s1 (1/2) {DOT} 3/6 timepoints"
    # Cellpose-SAM pass
    sam = _start("s1", (0, 5), n_samples=2, cell_type="tcell", ct_index=0, n_cell_types=2)
    assert progress_text(sam, 3) == f"tcell (1/2) {DOT} s1 (1/2) {DOT} 3/6 timepoints"
    # nothing done yet
    assert progress_text(_start("sampleA", n_samples=3), 0) == f"sampleA (1/3) {DOT} segmenting first timepoint\u2026"
    # suffix, given bare or with its separator
    want = f"s1 (1/1) {DOT} 3/6 timepoints {DOT} no preview (see log)"
    assert progress_text(_start(), 3, suffixes=[NO_PREVIEW_SUFFIX]) == want
    assert progress_text(_start(), 3, suffixes=[f" {DOT} {NO_PREVIEW_SUFFIX}"]) == want


def test_progress_text_resumed_sample_counts_every_done():
    # R-18: T=6, 2 done before the run, 1 new done -> "s1 (1/1) · 3/6 timepoints"
    ledger = RunLedger()
    ledger.sample_started(_start("s1", (0, 5), done={0, 1}))
    ledger.timepoint_done("s1", 2)
    assert ledger.progress_text() == f"s1 (1/1) {DOT} 3/6 timepoints"
    assert ledger.n_done_this_run() == 1


def test_progress_ignores_done_outside_range():
    ledger = RunLedger()
    ledger.sample_started(_start("s1", (2, 5), done={0, 1, 2}))
    assert ledger.progress("s1") == (1, 4)
    assert ledger.next_pending("s1") == 3


def test_stopped_and_failed_labels_d18():
    assert stopped_label("s2", 4, 6) == f"Stopped at s2 (4 of 6 timepoints) {EM} see log"
    assert stopped_label("s1", 0, 20, cell_type="tcell") == f"Stopped at tcell {DOT} s1 (0 of 20 timepoints) {EM} see log"
    assert stopped_label(None) == f"Stopped {EM} see log"
    assert failed_label("s2", 3) == f"Failed at s2 t 3 {EM} see log"
    assert failed_label("s1", 3, cell_type="tumor") == f"Failed at tumor {DOT} s1 t 3 {EM} see log"
    assert failed_label("s1") == f"Failed at s1 {EM} see log"
    assert failed_label(None) == f"Failed {EM} see log"


def _apoc_like_ledger(done_b):
    ledger = RunLedger()
    ledger.sample_started(_start("sampleA", (0, 19), index=0, n_samples=3))
    for t in range(20):
        ledger.timepoint_done("sampleA", t)
    ledger.sample_finished("sampleA")
    ledger.sample_started(_start("sampleB", (0, 19), index=1, n_samples=3))
    for t in done_b:
        ledger.timepoint_done("sampleB", t)
    return ledger


def test_stop_log_message_r15():
    msg = stop_log_message(_apoc_like_ledger(range(4)), ["sampleA", "sampleB", "sampleC"], trained=True)
    assert msg.startswith("Stopped by user.")
    assert "Finished: sampleA." in msg
    assert f"sampleB: 4 of 20 timepoints done (t 0{EN}3)" in msg
    assert "not shown in Visualization until it is complete" in msg
    assert "Not started: sampleC." in msg
    assert "sampleC" in msg.split("sampleB: 4 of 20")[-1]
    assert "Skip & Resume" in msg and "Generate Training Data" in msg
    # out of order (Pixel Classifier)
    msg = stop_log_message(_apoc_like_ledger({0, 1, 3}), ["sampleA", "sampleB"], trained=True)
    assert f"sampleB: 3 of 20 timepoints done (t 0{EN}1, 3)" in msg
    # untrained method: no training hint
    msg = stop_log_message(_apoc_like_ledger(range(4)), ["sampleA", "sampleB"], trained=False)
    assert "Skip & Resume" in msg and "Generate Training Data" not in msg


def test_stop_log_message_spec_example():
    ledger = RunLedger()
    ledger.sample_started(_start("sampleA", (0, 5), n_samples=3))
    for t in range(4):
        ledger.timepoint_done("sampleA", t)
    msg = stop_log_message(ledger, ["sampleA", "sampleB", "sampleC"], trained=True)
    assert msg == (f"Stopped by user. sampleA: 4 of 6 timepoints done (t 0{EN}3); it is not shown in "
                   "Visualization until it is complete. Not started: sampleB, sampleC. Run again and "
                   "choose 'Skip & Resume' to continue, or use 'Generate Training Data' to improve the "
                   "training (saved labels load again).")


def test_stop_log_message_before_any_sample_and_complete_without_finish():
    msg = stop_log_message(RunLedger(), ["s1", "s2"], trained=False)
    assert "No timepoint was segmented." in msg and "Not started: s1, s2." in msg
    assert "not shown in Visualization" not in msg
    # every timepoint done but no sample_finished yet: complete, not partial
    ledger = RunLedger()
    ledger.sample_started(_start("s1", (0, 1)))
    ledger.timepoint_done("s1", 0)
    ledger.timepoint_done("s1", 1)
    msg = stop_log_message(ledger, ["s1"], trained=False)
    assert "Finished: s1." in msg and "not shown" not in msg
    # a started sample with nothing done yet is partial
    ledger = RunLedger()
    ledger.sample_started(_start("s1", (0, 19)))
    msg = stop_log_message(ledger, ["s1"], trained=False)
    assert "s1: 0 of 20 timepoints done;" in msg


def test_stop_log_message_cellpose_sam():
    # 2 cell types × 2 samples, Stop during (tumor, s1)
    ledger = RunLedger()
    for ct_i, ct in enumerate(("tcell", "tumor")):
        for i, s in enumerate(("s1", "s2")):
            if ct == "tumor" and s == "s2":
                break
            ledger.sample_started(_start(s, (0, 5), index=i, n_samples=2, cell_type=ct, ct_index=ct_i,
                                         n_cell_types=2))
            for t in range(6 if ct == "tcell" else 1):
                ledger.timepoint_done(s, t, cell_type=ct)
            if ct == "tcell":
                ledger.sample_finished(s, cell_type=ct)
    msg = stop_log_message(ledger, ["s1", "s2"], trained=False, cell_types=["tcell", "tumor"])
    assert "tcell: s1, s2 complete." in msg
    assert "tumor: s1 partial, 1 of 6 timepoints done (t 0); s2 not started." in msg
    assert "not shown in Visualization until they are complete" in msg
    assert "Generate Training Data" not in msg
    cur = ledger.current
    k, total = ledger.progress(cur.sample, cur.cell_type)
    assert stopped_label(cur.sample, k, total, cur.cell_type).startswith(f"Stopped at tumor {DOT} s1")
