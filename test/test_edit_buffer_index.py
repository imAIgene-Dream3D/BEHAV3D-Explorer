"""Segment editor lifetime index: the background build and edits racing it.

Synthetic tracked zarrs under ``tmp_path`` only. Label 7 is in every frame,
label 9 in frames 1-2.
"""

import logging
import threading

import numpy as np
import pytest

T, ZYX = 4, (2, 6, 6)


@pytest.fixture
def zpath(tmp_path):
    import zarr

    path = tmp_path / "s1_tcell_tracked.zarr"
    arr = zarr.open_array(str(path), mode="w", shape=(T,) + ZYX, chunks=(1,) + ZYX,
                          dtype="uint16", fill_value=0)
    for t in range(T):
        f = np.zeros(ZYX, np.uint16)
        f[:, 0:2, 0:2] = 7
        if t in (1, 2):
            f[:, 3:5, 3:5] = 9
        arr[t] = f
    return path


@pytest.fixture
def buf(zpath):
    from behav3d.editing.edit_buffer import EditBuffer

    return EditBuffer(zpath)


def _relabel(frame, old, new):
    out = np.array(frame, copy=True)
    out[out == old] = new
    return out


def _op(t, frame, labels):
    from behav3d.editing.tracked_segments import OpResult

    return OpResult(name="synthetic edit", new_frames={t: frame}, affected_labels=set(labels))


class _HookedArray:
    """Stands in for the zarr-backed array; calls ``hook(t, real)`` on the first
    read of frame ``target`` and returns what the hook returns."""

    def __init__(self, real, target, hook):
        self.real, self.target, self.hook, self.fired = real, target, hook, False

    def __getitem__(self, t):
        if t == self.target and not self.fired:
            self.fired = True
            return self.hook(t, self.real)
        return self.real[t]


# ---------------------------------------------------------------------------
# _IndexWorker / build_lifetime_index
# ---------------------------------------------------------------------------

def test_index_worker_builds_the_index(buf):
    """Red on the old code: build_lifetime_index had no is_interrupted
    parameter, the worker swallowed the TypeError and the index stayed empty."""
    from behav3d.napari._segment_editor import _IndexWorker

    seen = []
    worker = _IndexWorker(buf)
    worker.done.connect(seen.append)
    worker.run()
    assert seen == [True] and worker.ok
    assert buf._lifetime_cache == {7: (0, T - 1), 9: (1, 2)}
    assert buf._max_label == 9
    assert buf.get_lifetime(9) == (1, 2)


def test_interrupted_build_returns_early_and_writes_nothing(buf, monkeypatch):
    """Red on the old code (no is_interrupted parameter)."""
    reads = []
    real_peek = buf.peek
    monkeypatch.setattr(buf, "peek", lambda t: reads.append(t) or real_peek(t))
    buf.build_lifetime_index(is_interrupted=lambda: len(reads) >= 2)
    assert reads == [0, 1]
    assert buf._lifetime_cache == {} and buf._max_label is None


def test_index_worker_failure_is_logged_and_flagged(buf, monkeypatch, caplog):
    """Red on the old code: the error was swallowed and done() carried no flag."""
    from behav3d.napari._segment_editor import _IndexWorker

    def boom(**_kw):
        raise RuntimeError("synthetic index failure")

    monkeypatch.setattr(buf, "build_lifetime_index", boom)
    seen = []
    worker = _IndexWorker(buf)
    worker.done.connect(seen.append)
    with caplog.at_level(logging.ERROR, logger="behav3d.napari._segment_editor"):
        worker.run()
    assert seen == [False] and worker.ok is False
    assert any("synthetic index failure" in (r.exc_text or "") or r.exc_info for r in caplog.records)


def test_editor_does_not_report_index_ready_on_failure():
    """Red on the old code: the handler took no flag and always said 'ready'."""
    from types import SimpleNamespace

    from behav3d.napari._segment_editor import TrackedSegmentEditor

    msgs = []
    fake = SimpleNamespace(_log_msg=msgs.append)
    TrackedSegmentEditor._on_index_build_done(fake, False)
    assert msgs and not any("Label index ready" in m for m in msgs)
    msgs.clear()
    TrackedSegmentEditor._on_index_build_done(fake, True)
    assert any("Label index ready" in m for m in msgs)


# ---------------------------------------------------------------------------
# Edits during a scan (same thread, from the progress callback)
# ---------------------------------------------------------------------------

def test_invalidate_during_scan_is_not_overwritten(buf):
    """Red on the old code: the bulk write put label 7 back."""
    def cb(cur, _total):
        if cur == 2:
            buf.invalidate_lifetime(7)

    buf.build_lifetime_index(progress_cb=cb)
    assert 7 not in buf._lifetime_cache
    assert buf._lifetime_cache[9] == (1, 2)


def test_commit_during_scan_keeps_max_label_and_skips_touched_labels(buf):
    """A commit puts a new label 12 into frame 0 after the scan read it.
    Red on the old code: max_label stayed 9 and label 7 was written."""
    def cb(cur, _total):
        if cur == 2:
            buf.commit(_op(0, _relabel(buf.peek(0), 7, 12), (7, 12)))

    buf.build_lifetime_index(progress_cb=cb)
    assert 7 not in buf._lifetime_cache and 12 not in buf._lifetime_cache
    assert buf._max_label == 12 and buf.max_label() == 12
    assert buf.get_lifetime(12) == (0, 0)
    assert buf.get_lifetime(7) == (1, T - 1)


def test_discard_during_scan_writes_nothing(buf):
    """The scan reads a dirty frame (label 20), then discard() runs: neither the
    lifetimes nor max_label may be written. Red on the old code."""
    buf.commit(_op(0, _relabel(buf.peek(0), 7, 20), (7, 20)))

    def cb(cur, _total):
        if cur == 2:
            buf.discard()

    buf.build_lifetime_index(progress_cb=cb)
    assert buf._lifetime_cache == {}
    assert buf._max_label is None
    assert buf.max_label() == 9 and buf.get_lifetime(20) == (None, None)


# ---------------------------------------------------------------------------
# Cache insert race: save() between the disk read and the cache insert
# ---------------------------------------------------------------------------

def test_save_during_frame_read_does_not_cache_the_old_frame(buf):
    """Inside the read of frame 1 (not dirty when peek starts): compute the old
    frame, commit() a change to it, save(), return the old frame. Red on the old
    code, and red when the generation check in peek is removed."""
    t = 1
    saved = {}

    def hook(t_, real):
        old = np.asarray(real[t_])                               # 1. old frame
        saved["frame"] = _relabel(old, 9, 15)
        buf.commit(_op(t_, saved["frame"], (9, 15)))             # 2. commit
        buf.save(regenerate_csv=False)                           # 3. save
        return old                                               # 4. old frame

    old_frame = np.asarray(buf._darr[t])
    buf._darr = _HookedArray(buf._darr, t, hook)
    buf.peek(t)
    np.testing.assert_array_equal(buf.peek(t), saved["frame"])
    assert t not in buf._cache or not np.array_equal(buf._cache[t], old_frame)


def test_save_from_other_thread_during_scan(buf):
    """Two threads: the scan reads frame 1 and waits inside the read; the main
    thread commits a change to frame 1 and saves; then the read returns the
    old frame. Afterwards the saved frame is what peek returns and the scan
    wrote nothing. Red on the old code."""
    t = 1
    reading, saved_evt = threading.Event(), threading.Event()
    errors = []

    def hook(t_, real):
        old = np.asarray(real[t_])
        reading.set()
        if not saved_evt.wait(timeout=20):
            errors.append("main thread never saved")
        return old

    buf._darr = _HookedArray(buf._darr, t, hook)

    def scan():
        try:
            buf.build_lifetime_index()
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(repr(exc))

    th = threading.Thread(target=scan, daemon=True)
    th.start()
    assert reading.wait(timeout=20), "scan never reached frame 1"
    new = _relabel(np.asarray(buf._darr.real[t]), 9, 15)
    buf.commit(_op(t, new, (9, 15)))
    buf.save(regenerate_csv=False)
    saved_evt.set()
    th.join(timeout=20)
    assert not th.is_alive() and not errors, errors
    np.testing.assert_array_equal(buf.peek(t), new)
    assert buf._lifetime_cache == {} and buf._max_label is None
    assert buf.get_lifetime(15) == (1, 1) and buf.get_lifetime(9) == (2, 2)


def test_cancelled_index_worker_reports_nothing(buf):
    """The editor closing cancels the build: no done() (so no 'ready' line),
    only finished() so the thread quits."""
    from behav3d.napari._segment_editor import _IndexWorker

    seen, finished = [], []
    worker = _IndexWorker(buf)
    worker.done.connect(seen.append)
    worker.finished.connect(lambda: finished.append(True))
    worker.cancel()
    worker.run()
    assert seen == [] and finished == [True]
    assert buf._lifetime_cache == {}
