"""
Cellpose-SAM backend: live-run events, Stop, and the user's Skip exclusion (T14, D11).

Every test runs the real ``run_cellpose_sam_segmentation`` / ``_run_worker`` against a
stub sidecar: a small Python script written to ``tmp_path`` and run with this
interpreter. It prints the same JSON Lines events as ``_cpsam_worker.py`` and writes
synthetic frames; it never loads cellpose, a model, or the Cellpose-SAM environment.
The parity test at the end replaces ``_run_worker`` with an in-process fake.

Covered:
* events per (cell type, sample) pass, in order, after each frame is journalled;
  label zarrs, journals and metadata identical with events on and off (R-12);
* Stop: during a frame (the frame in progress is dropped), during a silent sidecar,
  before a pass starts, after a pass's last frame (that pass is kept whole); the run
  returns normally; Skip & Resume continues (R-14, D11);
* the sidecar is always terminated and waited for, and the reader threads end, after
  a stop, a worker crash, a worker error, an exception in the event handler, a legacy
  cancel and a sidecar that ignores SIGTERM;
* the metadata path is cleared when a pass recreates its output, kept otherwise (R-14);
* an excluded unit is skipped even when its segments are missing, also in the
  progress total (B25, B37);
* the backend's rewrite decision agrees with ``manual_edits.sam_unit_rewrites`` (B8).
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

zarr = pytest.importorskip("zarr")
psutil = pytest.importorskip("psutil")

from behav3d.core.live_run import StopRequest  # noqa: E402
from behav3d.core.manual_edits import sam_unit_rewrites  # noqa: E402
from behav3d.core.run_plan import Action, PlanItem, RunPlan, Status  # noqa: E402
from behav3d.preprocessing.segmentation import cellpose_sam_prediction as cps  # noqa: E402
from behav3d.preprocessing.segmentation.segment_journal import (  # noqa: E402
    JOURNAL_VERSION,
    journal_path,
    read_journal,
    write_journal,
)

CTS = (("tcell", "im"), ("tumor", "ot"))
ZYX = (2, 4, 4)
ANISOTROPY = 2.0  # pixel_distance_z / pixel_distance_xy in _project

STUB_SIDECAR = r'''
"""Stub Cellpose-SAM sidecar for test_cpsam_stop.py: no cellpose, no model."""
import json, os, signal, sys, threading, time
from pathlib import Path

cfg_file = Path(__file__).with_name("stub_cfg.json")
cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
# Never outlive a failed test.
watchdog = threading.Timer(float(cfg.get("watchdog_s", 60)), lambda: os._exit(4))
watchdog.daemon = True
watchdog.start()
if cfg.get("pid_dir"):
    Path(cfg["pid_dir"], f"{os.getpid()}.pid").write_text("", encoding="utf-8")
if cfg.get("ignore_term") and hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))


def emit(**event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


time.sleep(float(cfg.get("silent_s", 0)))
emit(event="ready", device="cpu", cellpose_version="stub")
emit(event="log", msg="stub sidecar ready")
time.sleep(float(cfg.get("after_ready_s", 0)))
tps = [int(t) for t in job.get("timepoints") or []]
arr = None
if tps and job.get("out_zarr"):
    import numpy as np
    import zarr

    arr = zarr.open_array(str(job["out_zarr"]), mode="r+")
for n, t in enumerate(tps, start=1):
    time.sleep(float(cfg.get("frame_s", 0)))
    if t == cfg.get("crash_at_t"):
        os._exit(3)
    if t == cfg.get("error_at_t"):
        emit(event="error", message="stub failure", traceback="")
        os._exit(1)
    frame = np.zeros(arr.shape[1:], dtype=arr.dtype)
    if t == cfg.get("hang_at_t"):
        frame[0] = 999
        arr[t] = frame  # half-written frame, as when a run is cut off mid-frame
        emit(event="log", msg=f"inside frame t={t}")
        time.sleep(float(cfg.get("hang_s", 60)))
        frame[:] = 0
    frame[..., :2, :2] = t + 1
    arr[t] = frame
    emit(event="progress", t=t, n_done=n, total=len(tps), n_objects=1, seconds=0.0,
         peak_vram_mb=None)
emit(event="done", n_done=len(tps))
sys.exit(0)
'''


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def stub(tmp_path, monkeypatch):
    """Point the backend at the stub sidecar; ``configure(**cfg)`` sets its behaviour."""
    d = tmp_path / "stub"
    pid_dir = d / "pids"
    pid_dir.mkdir(parents=True)
    script = d / "stub_sidecar.py"
    script.write_text(STUB_SIDECAR, encoding="utf-8")

    def configure(**cfg):
        cfg.setdefault("pid_dir", str(pid_dir))
        (d / "stub_cfg.json").write_text(json.dumps(cfg), encoding="utf-8")

    configure()
    monkeypatch.setattr(cps, "_WORKER", script)
    monkeypatch.setattr(cps, "_ensure_sidecar", lambda *a, **k: Path(sys.executable))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    ns = SimpleNamespace(configure=configure,
                         pids=lambda: sorted(int(p.stem) for p in pid_dir.glob("*.pid")))
    yield ns
    _assert_no_leftovers(ns)


def _assert_no_leftovers(stub_ns):
    """Every sidecar the test started has exited and been waited for; no reader thread runs."""
    for pid in stub_ns.pids():
        assert not psutil.pid_exists(pid), f"sidecar {pid} still exists (orphan or zombie)"
    deadline = time.monotonic() + 2.0
    while True:
        readers = [t.name for t in threading.enumerate() if t.name.startswith("behav3d-cpsam-")]
        if not readers or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert not readers, f"reader threads still running: {readers}"


def _project(root, samples=("s1", "s2"), T=4, cell_types=CTS):
    """Raw zarrs at ``images/<s>/<s>.zarr`` (T, C=1, Z, Y, X), metadata and config."""
    rows = []
    for s in samples:
        raw = Path(root) / "images" / s / f"{s}.zarr"
        raw.parent.mkdir(parents=True, exist_ok=True)
        arr = zarr.open_array(str(raw), mode="w", shape=(T, 1) + ZYX, chunks=(1, 1) + ZYX,
                              dtype="uint16")
        arr[:] = 1
        row = {"sample_name": s, "pixel_distance_xy": 1.0, "pixel_distance_z": ANISOTROPY}
        for ct, prefix in cell_types:
            row[f"{prefix}_{ct}_line_condition"] = "a"
        rows.append(row)
    config = {"cellpose_sam": {"channel_selection": {ct: [0] for ct, _p in cell_types}}}
    return pd.DataFrame(rows), config


def _seg(root, sample, ct):
    return Path(root) / "images" / sample / f"{sample}_{ct}_segments.zarr"


def _path_col(ct):
    return f"{dict(CTS)[ct]}_{ct}_segments_image_path"


def _fingerprint():
    """The fingerprint the backend computes for the default settings and channel 0."""
    sam, size_filter, drop_2d = cps._effective_params(None, None)
    return cps._params_fingerprint("cpsam", [0], ANISOTROPY, sam, size_filter, drop_2d)


def _write_output(root, sample, ct, T, fill=7, done=None, fingerprint=None, frames=None,
                  shape=None, dtype="uint16"):
    """An existing segments zarr (``fill`` in ``frames``, default all) plus an optional journal."""
    out = _seg(root, sample, ct)
    shape = shape or (T,) + ZYX
    arr = zarr.open_array(str(out), mode="w", shape=shape, chunks=(1,) + tuple(shape[1:]),
                          dtype=dtype)
    for t in (range(shape[0]) if frames is None else frames):
        arr[t] = np.full(shape[1:], fill, dtype=dtype)
    if done is not None:
        write_journal(journal_path(out), {
            "version": JOURNAL_VERSION, "fingerprint": fingerprint or _fingerprint(),
            "shape": list(shape), "dtype": "uint16", "channels": [0], "model_name": "cpsam",
            "done": sorted(done), "frames": {},
        })
    return out


def _plan(samples, cts, action, status=Status.COMPLETE):
    items = [PlanItem(s, ct, status) for ct in cts for s in samples]
    return RunPlan.custom(items, {it.key: action for it in items})


def _run(root, md, config, **kw):
    kw.setdefault("log_callback", lambda *_: None)
    return cps.run_cellpose_sam_segmentation(root, md, config=config, device="cpu", **kw)


def _frames_with_data(out):
    arr = np.asarray(zarr.open_array(str(out), mode="r"))
    return {t for t in range(arr.shape[0]) if arr[t].any()}


class Recorder:
    """A ``RunEvents`` that records every call; optional hooks run inside the calls."""

    def __init__(self, on_start=None, on_done=None, raise_in_done=False):
        self.lock = threading.Lock()
        self.starts, self.done, self.finished = [], [], []
        self.on_start, self.on_done, self.raise_in_done = on_start, on_done, raise_in_done

    def sample_started(self, start):
        with self.lock:
            self.starts.append(start)
        if self.on_start:
            self.on_start(start)

    def timepoint_done(self, sample, t, cell_type=None):
        with self.lock:
            self.done.append((cell_type, sample, int(t)))
        if self.on_done:
            self.on_done(sample, int(t), cell_type)
        if self.raise_in_done:
            raise RuntimeError("preview handler failed")

    def sample_finished(self, sample, cell_type=None):
        with self.lock:
            self.finished.append((cell_type, sample))

    def passes(self):
        return [(s.cell_type, s.sample) for s in self.starts]

    def done_of(self, sample, cell_type):
        return [t for c, s, t in self.done if s == sample and c == cell_type]


# ─────────────────────────────────────────────────────────────────────────────
# Events (R-12)
# ─────────────────────────────────────────────────────────────────────────────
def test_events_per_pass_and_outputs_equal_on_and_off(tmp_path, stub):
    T, samples = 4, ("s1", "s2")
    on_dir, off_dir = tmp_path / "on", tmp_path / "off"
    md_on, config = _project(on_dir, samples, T)
    md_off, _ = _project(off_dir, samples, T)
    problems = []

    def check_on_disk(sample, t, ct):
        out = _seg(on_dir, sample, ct)
        if t not in (read_journal(journal_path(out)) or {}).get("done", ()):
            problems.append(f"done({ct}, {sample}, {t}) before its journal entry")
        if not np.asarray(zarr.open_array(str(out), mode="r")[t]).any():
            problems.append(f"done({ct}, {sample}, {t}) before its frame was written")

    rec = Recorder(on_done=check_on_disk)
    stop = StopRequest()
    md_on, sum_on = _run(on_dir, md_on, config, only_cell_types=["tcell", "tumor"],
                         events=rec, stop=stop)
    md_off, sum_off = _run(off_dir, md_off, config, only_cell_types=["tcell", "tumor"])

    assert not problems, problems
    assert not stop.is_set()
    assert rec.passes() == [("tcell", "s1"), ("tcell", "s2"), ("tumor", "s1"), ("tumor", "s2")]
    assert rec.finished == rec.passes()
    for ct in ("tcell", "tumor"):
        for s in samples:
            assert rec.done_of(s, ct) == list(range(T)), (ct, s)
    for i, st in enumerate(rec.starts):
        ct, s = rec.passes()[i]
        assert Path(st.raw_path) == on_dir / "images" / s / f"{s}.zarr"
        assert st.axis_order == "TCZYX" and tuple(st.t_range) == (0, T - 1)
        assert dict(st.label_paths) == {ct: _seg(on_dir, s, ct)}
        assert st.done == frozenset()
        assert (st.index, st.n_samples) == (samples.index(s), 2)
        assert (st.ct_index, st.n_cell_types) == (("tcell", "tumor").index(ct), 2)

    # Outputs are the same with and without events.
    assert sum_on == sum_off
    for ct in ("tcell", "tumor"):
        for s in samples:
            a = np.asarray(zarr.open_array(str(_seg(on_dir, s, ct)), mode="r"))
            b = np.asarray(zarr.open_array(str(_seg(off_dir, s, ct)), mode="r"))
            assert np.array_equal(a, b), (ct, s)
            ja = read_journal(journal_path(_seg(on_dir, s, ct)))
            jb = read_journal(journal_path(_seg(off_dir, s, ct)))
            assert ja["done"] == jb["done"] == list(range(T))
        rel_on = [str(Path(p).relative_to(on_dir)) for p in md_on[_path_col(ct)]]
        rel_off = [str(Path(p).relative_to(off_dir)) for p in md_off[_path_col(ct)]]
        assert rel_on == rel_off


def test_failing_event_handler_does_not_end_the_run(tmp_path, stub):
    md, config = _project(tmp_path, ("s1",), T=3)
    rec = Recorder(raise_in_done=True)
    md, summary = _run(tmp_path, md, config, label_name="tcell", events=rec, stop=StopRequest())
    assert summary["processed"] == ["tcell / s1"]
    assert read_journal(journal_path(_seg(tmp_path, "s1", "tcell")))["done"] == [0, 1, 2]
    assert rec.finished == [("tcell", "s1")]


# ─────────────────────────────────────────────────────────────────────────────
# Stop (R-14, D11)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("via", ["event", "timeout"])
def test_stop_inside_a_frame_drops_it_and_returns_normally(tmp_path, stub, via):
    """Overwrite over a complete s1: Stop while the sidecar is inside frame 2 terminates it.

    ``event``: the Stop comes in the handler of the sidecar's log line, so it is seen
    on that event. ``timeout``: it comes 0.3 s later, while the sidecar sends nothing,
    so it is seen on the loop's 1 s timeout.
    """
    T = 5
    md, config = _project(tmp_path, ("s1", "s2"), T)
    _write_output(tmp_path, "s1", "tcell", T, done=range(T))
    md[_path_col("tcell")] = [str(_seg(tmp_path, "s1", "tcell")), pd.NA]
    stub.configure(hang_at_t=2, hang_s=60)
    stop = StopRequest()
    asked = {}

    def on_log(msg):
        if "inside frame" in msg and not asked:
            asked["at"] = time.monotonic()
            if via == "event":
                stop.request()
            else:
                threading.Timer(0.3, stop.request).start()

    progress = []
    rec = Recorder()
    md, summary = _run(tmp_path, md, config, label_name="tcell",
                       plan=_plan(("s1", "s2"), ["tcell"], Action.OVERWRITE),
                       events=rec, stop=stop, log_callback=on_log,
                       progress_cb=lambda *a: progress.append(a))
    elapsed = time.monotonic() - asked["at"]

    assert stop.is_set()
    assert elapsed < 3.0, f"returned {elapsed:.1f} s after the stop"
    assert rec.passes() == [("tcell", "s1")], "s2 is not started after a stop"
    assert rec.done_of("s1", "tcell") == [0, 1]
    assert rec.finished == []
    out = _seg(tmp_path, "s1", "tcell")
    assert read_journal(journal_path(out))["done"] == [0, 1], "frame 2 was in progress: dropped"
    assert summary["processed"] == []
    # The pass recreated s1's output, so its old path is gone until a run completes it.
    assert pd.isna(md.loc[0, _path_col("tcell")])
    assert not _seg(tmp_path, "s2", "tcell").exists()
    assert not any(label == "Cellpose-SAM done" for *_n, label in progress)


def test_stop_on_a_silent_sidecar(tmp_path, stub):
    md, config = _project(tmp_path, ("s1",), T=20)
    stub.configure(silent_s=30)
    stop = StopRequest()
    asked = {}

    def on_start(_start):
        def request():
            asked["at"] = time.monotonic()
            stop.request()
        threading.Timer(0.5, request).start()

    rec = Recorder(on_start=on_start)
    _run(tmp_path, md, config, label_name="tcell", events=rec, stop=stop)
    elapsed = time.monotonic() - asked["at"]
    assert elapsed < 2.5, f"returned {elapsed:.1f} s after the stop"
    assert rec.passes() == [("tcell", "s1")], "the pass was announced before the sidecar's ready"
    assert rec.done == [] and rec.finished == []
    assert read_journal(journal_path(_seg(tmp_path, "s1", "tcell")))["done"] == []


def test_stop_after_the_last_frame_finishes_that_pass_only(tmp_path, stub):
    """A Stop that lands once every frame of a pass is written keeps that pass whole."""
    T = 2
    md, config = _project(tmp_path, ("s1", "s2"), T)
    stop = StopRequest()
    rec = Recorder(on_done=lambda s, t, ct: stop.request() if (s, t) == ("s1", T - 1) else None)
    md, summary = _run(tmp_path, md, config, label_name="tcell", events=rec, stop=stop)
    assert stop.is_set()
    assert summary["processed"] == ["tcell / s1"]
    assert rec.finished == [("tcell", "s1")]
    assert rec.passes() == [("tcell", "s1")], "s2 is not started"
    assert md.loc[0, _path_col("tcell")] == str(_seg(tmp_path, "s1", "tcell"))
    assert pd.isna(md.loc[1, _path_col("tcell")])


def test_stop_before_a_pass_touches_nothing(tmp_path, stub):
    T = 3
    md, config = _project(tmp_path, ("s1",), T)
    out = _write_output(tmp_path, "s1", "tcell", T, done=range(T))
    md[_path_col("tcell")] = [str(out)]
    before = np.asarray(zarr.open_array(str(out), mode="r")).copy()
    stop = StopRequest()
    stop.request()
    rec = Recorder()
    md, summary = _run(tmp_path, md, config, label_name="tcell",
                       plan=_plan(("s1",), ["tcell"], Action.OVERWRITE), events=rec, stop=stop)
    assert stub.pids() == [], "no sidecar was started"
    assert rec.starts == []
    assert np.array_equal(np.asarray(zarr.open_array(str(out), mode="r")), before)
    assert md.loc[0, _path_col("tcell")] == str(out)
    assert summary == {"processed": [], "skipped": []}


def test_resume_after_stop_continues_and_matches_an_uninterrupted_run(tmp_path, stub):
    T = 4
    run_dir, ref_dir = tmp_path / "run", tmp_path / "ref"
    md, config = _project(run_dir, ("s1",), T)
    md_ref, _ = _project(ref_dir, ("s1",), T)
    stub.configure(frame_s=0.2)
    stop = StopRequest()
    first = Recorder(on_done=lambda s, t, ct: stop.request() if t == 1 else None)
    md, _ = _run(run_dir, md, config, label_name="tcell", events=first, stop=stop)
    out = _seg(run_dir, "s1", "tcell")
    assert first.done_of("s1", "tcell") == [0, 1]
    assert read_journal(journal_path(out))["done"] == [0, 1]
    assert pd.isna(md.loc[0, _path_col("tcell")]), "a stopped pass gets no path"

    stub.configure()
    second = Recorder()
    md, summary = _run(run_dir, md, config, label_name="tcell", events=second, stop=StopRequest(),
                       plan=_plan(("s1",), ["tcell"], Action.RUN, Status.PARTIAL))
    assert second.starts[0].done == frozenset({0, 1}), "the start lists what was done before"
    assert second.done_of("s1", "tcell") == [2, 3]
    assert summary["processed"] == ["tcell / s1"]
    assert md.loc[0, _path_col("tcell")] == str(out)

    _run(ref_dir, md_ref, config, label_name="tcell")
    ref = np.asarray(zarr.open_array(str(_seg(ref_dir, "s1", "tcell")), mode="r"))
    assert np.array_equal(np.asarray(zarr.open_array(str(out), mode="r")), ref)


def test_sub_range_overwrite_keeps_the_path_on_stop(tmp_path, stub):
    """A sub-range Overwrite does not recreate the array, so the path stays (R-14)."""
    T = 5
    md, config = _project(tmp_path, ("s1",), T)
    out = _write_output(tmp_path, "s1", "tcell", T, done=range(T))
    md[_path_col("tcell")] = [str(out)]
    stub.configure(hang_at_t=2, hang_s=60)
    stop = StopRequest()
    md, _ = _run(tmp_path, md, config, label_name="tcell", timepoint_range=(1, 3),
                 plan=_plan(("s1",), ["tcell"], Action.OVERWRITE), stop=stop,
                 log_callback=lambda m: stop.request() if "inside frame" in m else None)
    assert stop.is_set()
    assert md.loc[0, _path_col("tcell")] == str(out)
    assert _frames_with_data(out) >= {0, 4}, "frames outside the range are kept"


# ─────────────────────────────────────────────────────────────────────────────
# The sidecar is always reaped (no orphan), the reader threads always end
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("failure, message", [
    ({"crash_at_t": 1}, "exited with code 3"),
    ({"error_at_t": 1}, "worker failed: stub failure"),
])
def test_worker_failure_raises_and_reaps(tmp_path, stub, failure, message):
    md, config = _project(tmp_path, ("s1",), T=3)
    stub.configure(**failure)
    rec = Recorder()
    with pytest.raises(RuntimeError, match=message):
        _run(tmp_path, md, config, label_name="tcell", events=rec, stop=StopRequest())
    assert rec.done_of("s1", "tcell") == [0]
    assert rec.finished == []


def test_exception_in_the_event_handler_terminates_the_sidecar(tmp_path, stub):
    stub.configure(after_ready_s=30)

    def on_event(event):
        if event.get("event") == "ready":
            raise ValueError("handler bug")

    t0 = time.monotonic()
    with pytest.raises(ValueError, match="handler bug"):
        cps._run_worker({}, Path(sys.executable), "cpu", False, on_event=on_event)
    assert time.monotonic() - t0 < 10
    assert len(stub.pids()) == 1


def test_legacy_cancel_still_raises_and_reaps(tmp_path, stub):
    stub.configure(silent_s=30)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="Cellpose-SAM run cancelled"):
        cps._run_worker({}, Path(sys.executable), "cpu", False, should_cancel=lambda: True)
    assert time.monotonic() - t0 < 5
    assert len(stub.pids()) == 1


@pytest.mark.skipif(sys.platform.startswith("win"), reason="SIGTERM cannot be ignored on Windows")
def test_sidecar_that_ignores_terminate_is_killed(tmp_path, stub, monkeypatch):
    monkeypatch.setattr(cps, "_REAP_S", 0.5)
    stub.configure(ignore_term=True, silent_s=30)
    stop = StopRequest()
    threading.Timer(0.5, stop.request).start()
    t0 = time.monotonic()
    assert cps._run_worker({}, Path(sys.executable), "cpu", False, stop=stop) is True
    assert time.monotonic() - t0 < 5
    assert len(stub.pids()) == 1


def test_normal_end_returns_false(tmp_path, stub):
    events = []
    assert cps._run_worker({}, Path(sys.executable), "cpu", False, on_event=events.append,
                           stop=StopRequest()) is False
    assert [e["event"] for e in events] == ["ready", "log", "done"]


# ─────────────────────────────────────────────────────────────────────────────
# The user's Skip exclusion (B25, B37)
# ─────────────────────────────────────────────────────────────────────────────
def test_excluded_unit_with_missing_segments_is_skipped(tmp_path, stub):
    T = 3
    md, config = _project(tmp_path, ("s1", "s2", "s3"), T)
    _write_output(tmp_path, "s3", "tcell", T, done=range(T))  # excluded and present
    md[_path_col("tcell")] = [pd.NA, "kept-as-is", pd.NA]
    items = [PlanItem("s1", "tcell", Status.MISSING), PlanItem("s2", "tcell", Status.MISSING),
             PlanItem("s3", "tcell", Status.COMPLETE)]
    plan = RunPlan.skip_existing(items).excluding([("s2", "tcell"), ("s3", "tcell")])
    progress = []
    rec = Recorder()
    md, summary = _run(tmp_path, md, config, label_name="tcell", plan=plan, events=rec,
                       stop=StopRequest(), progress_cb=lambda *a: progress.append(a))

    assert not _seg(tmp_path, "s2", "tcell").exists(), "excluded: segments still absent"
    assert not journal_path(_seg(tmp_path, "s2", "tcell")).exists()
    assert rec.passes() == [("tcell", "s1")]
    assert rec.starts[0].n_samples == 1
    assert summary["processed"] == ["tcell / s1"]
    assert "tcell / s2 (excluded)" in summary["skipped"]
    assert "tcell / s3 (exists)" in summary["skipped"]
    assert md.loc[1, _path_col("tcell")] == "kept-as-is"
    assert {total for _c, total, _l in progress} == {T}, "the progress total leaves s2 out"
    assert len(stub.pids()) == 1, "one sidecar, for s1 only"


def test_without_a_plan_skip_existing_still_runs_missing_outputs(tmp_path, stub):
    md, config = _project(tmp_path, ("s1",), T=2)
    md, summary = _run(tmp_path, md, config, label_name="tcell", skip_existing=True)
    assert summary["processed"] == ["tcell / s1"]


# ─────────────────────────────────────────────────────────────────────────────
# B8: the backend's rewrite decision and manual_edits.sam_unit_rewrites agree
# ─────────────────────────────────────────────────────────────────────────────
_STATES = ("absent", "wrong_shape", "wrong_dtype", "unreadable", "no_journal",
           "journal_full", "journal_partial", "journal_other")
_MODES = ("plan_overwrite", "plan_run", "no_resume")


def _make_state(root, state, T):
    """Set up s1/tcell; return the frames that hold "existing segments" (filled with 9)."""
    out = _seg(root, "s1", "tcell")
    if state == "absent":
        return set()
    if state == "unreadable":
        out.mkdir(parents=True)
        (out / "junk.txt").write_text("not a zarr", encoding="utf-8")
        return set()
    if state == "wrong_shape":
        _write_output(root, "s1", "tcell", T, fill=9, shape=(T + 1,) + ZYX)
        return set(range(T + 1))
    if state == "wrong_dtype":
        _write_output(root, "s1", "tcell", T, fill=9, dtype="float32")
        return set(range(T))
    if state == "no_journal":
        _write_output(root, "s1", "tcell", T, fill=9)
        return set(range(T))
    if state == "journal_full":
        _write_output(root, "s1", "tcell", T, fill=9, done=range(T))
        return set(range(T))
    if state == "journal_partial":
        _write_output(root, "s1", "tcell", T, fill=9, done=[0, 1], frames=[0, 1])
        return {0, 1}
    if state == "journal_other":
        _write_output(root, "s1", "tcell", T, fill=9, done=range(T), fingerprint="other")
        return set(range(T))
    raise ValueError(state)


def _read_or_none(out):
    try:
        return np.asarray(zarr.open_array(str(out), mode="r")).copy()
    except Exception:
        return None


def test_backend_rewrites_match_sam_unit_rewrites(tmp_path, monkeypatch):
    """Over every on-disk state x mode x range: does the real backend change existing
    segments (create, recreate, or write a frame that held segments)? That must be what
    ``sam_unit_rewrites`` predicts, with the real fingerprint and with ``None``."""

    def fake_run_worker(job, python, device, force_cpu, on_event=None, should_cancel=None,
                        n_threads=None, stop=None):
        arr = zarr.open_array(job["out_zarr"], mode="r+")
        for n, t in enumerate(job["timepoints"], start=1):
            arr[t] = np.full(arr.shape[1:], 50 + t, dtype=arr.dtype)
            on_event({"event": "progress", "t": t, "n_done": n, "total": len(job["timepoints"]),
                      "n_objects": 1, "seconds": 0.0})
        return False

    monkeypatch.setattr(cps, "_run_worker", fake_run_worker)
    monkeypatch.setattr(cps, "_ensure_sidecar", lambda *a, **k: Path(sys.executable))
    T = 4
    mismatches = []
    for state in _STATES:
        for mode in _MODES:
            for t_range in (None, (1, 2)):
                root = tmp_path / f"{state}-{mode}-{t_range and 'sub'}"
                md, config = _project(root, ("s1",), T)
                existing = _make_state(root, state, T)
                out = _seg(root, "s1", "tcell")
                before = _read_or_none(out)
                kw = {"timepoint_range": t_range}
                if mode == "plan_overwrite":
                    kw["plan"], over, resume = _plan(("s1",), ["tcell"], Action.OVERWRITE), True, False
                elif mode == "plan_run":
                    kw["plan"] = _plan(("s1",), ["tcell"], Action.RUN, Status.PARTIAL)
                    over, resume = False, True
                else:
                    kw.update(overwrite_existing=False, skip_existing=False, resume=False)
                    over, resume = False, False
                predicted = {
                    fp: sam_unit_rewrites(out, (T,) + ZYX, over, t_range, resume, fp)
                    for fp in (_fingerprint(), None)
                }
                try:
                    _run(root, md, config, label_name="tcell", **kw)
                except RuntimeError as exc:
                    assert "Cannot resume" in str(exc), exc
                after = _read_or_none(out)
                rewrote = (
                    before is None
                    or after is None
                    or before.shape != after.shape
                    or before.dtype != after.dtype
                    or any(not np.array_equal(before[t], after[t]) for t in existing)
                )
                for fp, value in predicted.items():
                    if value != rewrote:
                        mismatches.append(f"{state}/{mode}/{t_range}/fp={'real' if fp else None}: "
                                          f"backend {rewrote}, mirror {value}")
                shutil.rmtree(root)
    assert not mismatches, "\n".join(mismatches)
