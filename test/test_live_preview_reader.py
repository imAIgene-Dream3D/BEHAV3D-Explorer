"""Tests for the Qt-free live-preview reader (T2; spec D17, R-9, R-10, R-13).

Starts are ``SimpleNamespace`` objects (duck-typed, B5). All data is synthetic (stripe raw
zarrs, label cubes) from ``_live_preview_synth``. Chunk reads are counted on zarr's LocalStore
(``ReadCounter``, the "wrapped store"). A small ``Gui`` stand-in plays napari's part: after
each bundle it slices the frame still on screen (the swap) and, while following, the newest one.
"""
import ast
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _live_preview_synth as syn

ZYX = (2, 4, 4)
READER_FILE = Path(__file__).resolve().parents[1] / "behav3d" / "napari" / "_live_preview_reader.py"


def _reader_mod():
    from behav3d.napari import _live_preview_reader as m

    return m


def _start(sample, raw, label_paths, T, order="TCZYX", t_range=None, done=(), cell_type=None):
    return SimpleNamespace(sample=sample, raw_path=Path(raw), axis_order=order,
                           t_range=tuple(t_range or (0, T - 1)), label_paths=dict(label_paths),
                           done=frozenset(done), cell_type=cell_type)


def _data(tmp, sample="s1", T=8, C=3, cts=("tumor", "tcell"), dead=False, order="TCZYX"):
    tmp = Path(tmp)
    raw = syn.write_stripe(tmp / f"{sample}.zarr", T=T, C=C, zyx=ZYX, order=order)
    labels = {ct: syn.write_label_zarr(tmp / f"{sample}_{ct}_segments.zarr", T, ZYX) for ct in cts}
    if dead:
        labels["dead mask"] = syn.write_label_zarr(tmp / f"{sample}_mask_dead.zarr", T, ZYX)
    return raw, labels


def _write(labels, t):
    """What the backend does before its done(t) event."""
    for i, (name, p) in enumerate(labels.items()):
        syn.write_cube(p, t, 1 if name == "dead mask" else syn.cube_value(i, t))


class Sink:
    """``on_frame``: collects bundles; optionally blocks inside the callback until released."""

    def __init__(self, block=False):
        self.q = queue.Queue()
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()

    def __call__(self, bundle):
        self.entered.set()
        self.release.wait(10)
        self.q.put(bundle)

    def get(self, t=None, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                b = self.q.get(timeout=0.01)
            except queue.Empty:
                continue
            if t is None or int(b.t) == int(t):
                return b
        raise AssertionError(f"no bundle for t={t} within {timeout} s")

    def none_within(self, seconds=0.3):
        try:
            b = self.q.get(timeout=seconds)
        except queue.Empty:
            return True
        raise AssertionError(f"unexpected bundle t={b.t}")


class Gui:
    """Plays the GUI side: a data swap re-slices the current step; following moves to the
    newest frame of the unbroken run."""

    def __init__(self):
        self.step = None
        self.follow = True
        self.bundle = None

    def display(self, k=None):
        b = self.bundle
        k = self.step if k is None else k
        raw = [np.asarray(a[k]) for a in b.raw_layers]
        labels = {n: np.asarray(a[k]) for n, a in b.label_layers.items()}
        return raw, labels

    def on_bundle(self, b):
        if b.t_end is None:
            return
        self.bundle = b
        if self.step is not None:
            self.display()
        if self.follow and not b.on_screen:
            self.step = b.t_end - b.t_first
            self.display()


def _wait(cond, timeout, what):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for: {what}")


def _cached_ts(reader):
    return {s.t for s in (reader._newest, reader._on_screen) if s is not None}


# ─────────────────────────────────────────────────────────────────────────────
# R-9: each done frame read once (wrapped store), values, stable keys
# ─────────────────────────────────────────────────────────────────────────────
def test_each_done_frame_read_exactly_once(tmp_path):
    """R-9: following a run, every done frame's raw chunk and each label frame are read exactly
    once (counted on the store), and the bundles carry the right values."""
    m = _reader_mod()
    T = 12
    raw, labels = _data(tmp_path, T=T, dead=True)
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T))
            for t in range(T):
                _write(labels, t)
                r.post("s1", t)
                b = sink.get(t)
                gui.on_bundle(b)
                assert b.sample == "s1" and b.t_first == 0 and b.t_end == t and not b.on_screen
                assert b.raw.shape == (3,) + ZYX
                for c in range(3):
                    assert np.all(b.raw[c] == syn.stripe_value(c, t))
                assert set(b.labels) == {"tumor", "tcell", "dead mask"}
                for i, ct in enumerate(("tumor", "tcell")):
                    assert np.array_equal(b.labels[ct], syn.expected_label_frame(ZYX, syn.cube_value(i, t)))
                shown_raw, shown_labels = gui.display()
                assert [a.shape for a in shown_raw] == [ZYX] * 3
                assert np.all(shown_raw[2] == syn.stripe_value(2, t))
                assert np.array_equal(shown_labels["tcell"], b.labels["tcell"])
                assert all(a.shape[0] == t + 1 for a in b.raw_layers)
                assert all(a.shape[0] == t + 1 for a in b.label_layers.values())
            assert rc.frames(raw) == {t: 1 for t in range(T)}, dict(rc.frames(raw))
            for name, p in labels.items():
                assert rc.frames(p) == {t: 1 for t in range(T)}, (name, dict(rc.frames(p)))
        assert len(_cached_ts(r)) <= 2
    finally:
        r.close()


def test_tzcyx_axis_order(tmp_path):
    """R-5 data path: raw stored TZCYX is handed on as (C, Z, Y, X) with the right channels."""
    m = _reader_mod()
    T = 4
    raw, labels = _data(tmp_path, T=T, order="TZCYX", cts=("tcell",))
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw, labels, T, order="TZCYX", t_range=(1, 3)))
        _write(labels, 1)
        r.post("s1", 1)
        b = sink.get(1)
        gui.on_bundle(b)
        assert b.raw.shape == (3,) + ZYX
        for c in range(3):
            assert np.all(b.raw[c] == syn.stripe_value(c, 1))
            assert np.all(np.asarray(b.raw_layers[c][0]) == syn.stripe_value(c, 1))
    finally:
        r.close()


def test_channel_layers_share_one_frame_read_labels_never_stale(tmp_path):
    """R-9 (F7): the layer arrays are lazy frame stacks, not dask arrays. The channel layers share
    one frame block per timepoint: one disk read of a frame serves all channel layers, and
    extending the layers (a new bundle) re-reads nothing already read. The arrays keep no frame of
    their own (no stale frame from a per-array cache, as napari's dask cache could serve)."""
    m = _reader_mod()
    T = 8
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    sink = Sink()
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw, labels, T))
        bundles = []
        for t in range(6):
            _write(labels, t)
            r.post("s1", t)
            bundles.append(sink.get(t))
        a, b = bundles[-2], bundles[-1]
        del bundles  # a live bundle keeps its own frames in memory (F1); frames 0-3 are free now

        for x in list(a.raw_layers) + list(b.raw_layers) + list(b.label_layers.values()):
            assert isinstance(x, m._FrameStack) and not hasattr(x, "__dask_graph__"), type(x)
        assert [x.shape for x in b.raw_layers] == [(6,) + ZYX] * 3
        assert a.label_layers["tcell"] is not b.label_layers["tcell"], "each bundle has its own label arrays"

        # frame 1 is in neither slot: one disk read serves all three channel layers
        assert 1 not in _cached_ts(r)
        with syn.ReadCounter() as rc:
            vals = [np.asarray(x[1]) for x in b.raw_layers]
            for x in a.raw_layers:  # the older (shorter) arrays share the same frame blocks
                np.asarray(x[1])
        assert rc.frames(raw) == {1: 1}, dict(rc.frames(raw))
        assert [int(v.flat[0]) for v in vals] == [syn.stripe_value(c, 1) for c in range(3)]
        # the reader keeps the frame the GUI just read
        with syn.ReadCounter() as rc:
            for x in b.raw_layers:
                np.asarray(x[2])
            for x in b.raw_layers:
                np.asarray(x[2, 1])
        assert rc.frames(raw) == {2: 1}, dict(rc.frames(raw))
        # an array keeps no frame of its own: once the reader is closed it shows what is on disk
        r.close()
        syn.write_cube(labels["tcell"], 3, 77)
        assert np.array_equal(np.asarray(a.label_layers["tcell"][3]), syn.expected_label_frame(ZYX, 77))
    finally:
        r.close()


# ─────────────────────────────────────────────────────────────────────────────
# Latest-only hand-off, cheap post (R-13 hook budget)
# ─────────────────────────────────────────────────────────────────────────────
def test_post_is_latest_only_and_cheap(tmp_path):
    """While the reader is busy, posts only record the done timepoint (≤ 5 ms each, even with
    the reader blocked); afterwards only the newest one is read and handed on."""
    m = _reader_mod()
    T = 8
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    sink = Sink(block=True)
    r = m.PreviewReader(sink)
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T))
            _write(labels, 0)
            r.post("s1", 0)
            assert sink.entered.wait(5), "reader never handed on frame 0"
            seconds = []
            for t in range(1, 6):
                _write(labels, t)
                t0 = time.perf_counter()
                r.post("s1", t)
                seconds.append(time.perf_counter() - t0)
            assert max(seconds) <= 0.005, f"post took {max(seconds) * 1000:.1f} ms"
            sink.release.set()
            assert sink.get().t == 0
            b = sink.get()
            assert b.t == 5 and b.t_end == 5 and set(range(6)) <= b.done
            sink.none_within(0.3)
            assert rc.frames(raw) == {0: 1, 5: 1}, f"coalesced frames must not be read: {dict(rc.frames(raw))}"
            assert rc.frames(labels["tcell"]) == {0: 1, 5: 1}
    finally:
        sink.release.set()
        r.close()


# ─────────────────────────────────────────────────────────────────────────────
# R-10: never a label (or raw) frame before its done event
# ─────────────────────────────────────────────────────────────────────────────
def test_no_frame_read_before_done_out_of_order(tmp_path):
    """R-10: out-of-order done events (Pixel Classifier): no label or raw chunk of t is read
    before done(t); the layers cover the unbroken run of done timepoints."""
    m = _reader_mod()
    T = 8
    raw, labels = _data(tmp_path, T=T, dead=True)
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    order = [2, 0, 5, 1, 4, 3, 7, 6]
    expected_end = [None, 0, 0, 2, 2, 5, 5, 7]
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T))
            done = set()
            for t, end in zip(order, expected_end):
                _write(labels, t)
                done.add(t)
                r.post("s1", t)
                b = sink.get(t)
                gui.on_bundle(b)
                assert b.t_end == end, (t, b.t_end)
                if end is not None:
                    assert all(a.shape[0] == end + 1 for a in list(b.raw_layers) + list(b.label_layers.values()))
                for p in [raw] + list(labels.values()):
                    early = sorted(set(rc.frames(p)) - done)
                    assert not early, f"{Path(p).name}: frames {early} read before done (done={sorted(done)})"
            assert any(rc.frames(p) for p in labels.values()), "negative control: label reads are counted"
            # the lazy stack itself returns zeros for a frame that is not done, without a read
            src = r._sources["s1"]
            with r._lock:
                src.done.discard(6)
            rc.reset()
            assert not np.asarray(src.stack[6]).any()
            assert not rc.frames(raw)
    finally:
        r.close()


def test_out_of_order_run_end_is_cached(tmp_path):
    """After a gap closes, the frame Follow latest moves to is already cached: done 2, 4, 3
    (range 2–7) reads each frame once and the GUI's slices read nothing."""
    m = _reader_mod()
    T = 8
    raw, labels = _data(tmp_path, T=T, cts=("tumor", "tcell"))
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T, t_range=(2, 7)))
            for t, n in ((2, 1), (4, 1), (3, 3)):
                _write(labels, t)
                r.post("s1", t)
                b = sink.get(t)
                gui.on_bundle(b)
                assert b.t_first == 2 and len(b.raw_layers) == 3
                assert all(a.shape[0] == n for a in b.raw_layers), (t, [a.shape for a in b.raw_layers])
            assert gui.step == 2
            assert np.all(gui.display()[0][1] == syn.stripe_value(1, 4))
            assert rc.frames(raw) == {2: 1, 3: 1, 4: 1}, dict(rc.frames(raw))
            assert rc.frames(labels["tcell"]) == {2: 1, 3: 1, 4: 1}
    finally:
        r.close()


# ─────────────────────────────────────────────────────────────────────────────
# Newest + on-screen slots (R-9 scrubbing, R-13 browsing case)
# ─────────────────────────────────────────────────────────────────────────────
def test_browsed_frame_stays_cached_while_run_goes_on(tmp_path):
    """R-13 browsing: the step is held at t=2 while 7 more timepoints finish: no raw or label
    chunk of frame 2 is read again, and at most two frames are cached."""
    m = _reader_mod()
    T = 10
    raw, labels = _data(tmp_path, T=T, dead=True)
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw, labels, T))
        for t in range(3):
            _write(labels, t)
            r.post("s1", t)
            gui.on_bundle(sink.get(t))
        gui.follow = False
        assert gui.step == 2
        with syn.ReadCounter() as rc:
            for t in range(3, T):
                _write(labels, t)
                r.post("s1", t)
                gui.on_bundle(sink.get(t))
                assert _cached_ts(r) <= {2, t}, _cached_ts(r)
            shown_raw, shown_labels = gui.display()
        assert gui.step == 2
        assert np.all(shown_raw[0] == syn.stripe_value(0, 2))
        assert rc.frames(raw).get(2, 0) == 0
        assert sum(rc.frames(p).get(2, 0) for p in labels.values()) == 0
        assert rc.frames(raw) == {t: 1 for t in range(3, T)}
    finally:
        r.close()


def test_show_fills_on_screen_slot(tmp_path):
    """R-9 scrubbing: ``show`` loads an older frame (raw + labels) once into the on-screen slot
    and answers with an ``on_screen`` bundle; displaying it then reads nothing. A frame that is
    not done is never read."""
    m = _reader_mod()
    T = 16
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw, labels, T))
        for t in range(10):
            _write(labels, t)
            r.post("s1", t)
            gui.on_bundle(sink.get(t))
        gui.follow = False
        with syn.ReadCounter() as rc:
            r.show("s1", 3)
            b = sink.get(3)
            assert b.on_screen and b.t_end == 9
            assert np.all(b.raw[1] == syn.stripe_value(1, 3))
            gui.on_bundle(b)
            gui.step = 3
            shown_raw, _ = gui.display()
            assert np.all(shown_raw[2] == syn.stripe_value(2, 3))
            assert rc.frames(raw) == {3: 1} and rc.frames(labels["tcell"]) == {3: 1}
            assert 3 in _cached_ts(r)
            r.show("s1", 12)  # not done: ignored
            sink.none_within(0.3)
            assert 12 not in rc.frames(raw) and 12 not in rc.frames(labels["tcell"])
    finally:
        r.close()


def test_resumed_sample_is_handed_on_at_begin(tmp_path):
    """R-16 support: timepoints already done before this run (from the first one on) are handed
    on at ``begin`` without a post; only their newest frame is read."""
    m = _reader_mod()
    T = 6
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    for t in range(3):
        _write(labels, t)
    sink = Sink()
    r = m.PreviewReader(sink)
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T, done={0, 1, 2}))
            b = sink.get(2)
            assert b.t_end == 2 and all(a.shape[0] == 3 for a in b.raw_layers)
            assert rc.frames(raw) == {2: 1}
    finally:
        r.close()


def test_next_sample_and_older_sample_show(tmp_path):
    """A new ``begin`` switches samples; the earlier sample's frame stays cached while the GUI
    still shows it, and ``show`` still serves the earlier sample."""
    m = _reader_mod()
    T = 4
    raw1, lab1 = _data(tmp_path / "a", sample="s1", T=T, cts=("tcell",))
    raw2, lab2 = _data(tmp_path / "b", sample="s2", T=T, cts=("tcell",))
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw1, lab1, T))
        for t in range(T):
            _write(lab1, t)
            r.post("s1", t)
            gui.on_bundle(sink.get(t))
        r.begin(_start("s2", raw2, lab2, T))
        with syn.ReadCounter() as rc:
            gui.display()  # s1 still on screen
            _write(lab2, 0)
            r.post("s2", 0)
            b = sink.get(0)
            assert b.sample == "s2" and np.all(b.raw[0] == syn.stripe_value(0, 0))
            gui.display()  # the swap re-slices s1's frame before s2's layers replace it
            assert rc.frames(raw1) == {} and rc.frames(raw2) == {0: 1}
            r.show("s1", 1)
            b1 = sink.get(1)
            assert b1.sample == "s1" and b1.on_screen and np.all(b1.raw[2] == syn.stripe_value(2, 1))
    finally:
        r.close()


def test_label_stack_from_disk_bypasses_caches(tmp_path):
    """R-11 support: the final re-read shows what is on disk now, even for a cached frame."""
    m = _reader_mod()
    T = 4
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw, labels, T))
        for t in range(T):
            _write(labels, t)
            r.post("s1", t)
            gui.on_bundle(sink.get(t))
        gui.step = 3
        assert gui.display()[1]["tcell"][0, 0, 0] == syn.cube_value(0, 3)
        syn.write_cube(labels["tcell"], 3, 77)
        fresh = m.label_stack_from_disk(labels["tcell"], 0, 3)
        assert fresh.shape == (4,) + ZYX
        assert np.array_equal(np.asarray(fresh[3]), syn.expected_label_frame(ZYX, 77))
        assert m.label_stack_from_disk(labels["tcell"], 0, 3).name != fresh.name
    finally:
        r.close()


# ─────────────────────────────────────────────────────────────────────────────
# Errors, thread and close
# ─────────────────────────────────────────────────────────────────────────────
def test_unreadable_raw_is_reported_once(tmp_path):
    """R-19 support: a raw image the preview cannot open is reported once (sample and file
    name, no folder) and that sample gets no bundles; the next sample is read normally."""
    m = _reader_mod()
    T = 4
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    errors = []
    sink = Sink()
    r = m.PreviewReader(sink, on_error=errors.append)
    try:
        broken = tmp_path / "s0_unreadable.zarr"
        r.begin(_start("s0", broken, labels, T))
        for t in range(2):
            r.post("s0", t)
        sink.none_within(0.3)
        assert len(errors) == 1, errors
        msg = str(errors[0])
        assert msg.startswith("Live preview unavailable for s0") and "s0_unreadable.zarr" in msg
        assert str(tmp_path) not in msg, "the message names the file, not its folder"
        r.begin(_start("s1", raw, labels, T))
        _write(labels, 0)
        r.post("s1", 0)
        assert sink.get(0).sample == "s1"
        assert len(errors) == 1
    finally:
        r.close()


def test_wrong_axis_order_is_reported(tmp_path):
    m = _reader_mod()
    raw, labels = _data(tmp_path, T=3, cts=("tcell",))
    errors = []
    r = m.PreviewReader(Sink(), on_error=errors.append)
    try:
        r.begin(_start("s1", raw, labels, 3, order="TZYX"))
        _wait(lambda: errors, 3, "axis-order error reported")
        assert "axis order" in str(errors[0]) and "s1.zarr" in str(errors[0])
    finally:
        r.close()


def test_callback_error_does_not_stop_the_reader(tmp_path):
    m = _reader_mod()
    T = 3
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    got = []

    def on_frame(b):
        got.append(b.t)
        if len(got) == 1:
            raise RuntimeError("GUI side failed")

    r = m.PreviewReader(on_frame)
    try:
        r.begin(_start("s1", raw, labels, T))
        for t in range(2):
            _write(labels, t)
            r.post("s1", t)
            _wait(lambda: t in got, 3, f"bundle {t}")
        assert got == [0, 1]
    finally:
        r.close()


def test_close_joins_within_one_second(tmp_path):
    """The thread is named ``behav3d-preview-reader``; ``close()`` returns within 1 s, also while
    the callback is blocked; nothing is handed on or read afterwards."""
    m = _reader_mod()
    T = 4
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))

    sink = Sink()
    r = m.PreviewReader(sink)
    r.begin(_start("s1", raw, labels, T))
    threads = [th for th in threading.enumerate() if th.name == "behav3d-preview-reader" and th is r._thread]
    assert threads and threads[0].is_alive() and threads[0].daemon
    t0 = time.monotonic()
    r.close()
    assert time.monotonic() - t0 < 1.0
    assert not threads[0].is_alive()
    with syn.ReadCounter() as rc:
        _write(labels, 0)
        r.post("s1", 0)
        r.show("s1", 0)
        sink.none_within(0.3)
    assert not rc.frames(raw)

    blocked = Sink(block=True)
    r2 = m.PreviewReader(blocked)
    r2.begin(_start("s1", raw, labels, T))
    r2.post("s1", 0)
    assert blocked.entered.wait(5)
    t0 = time.monotonic()
    r2.close()
    assert time.monotonic() - t0 < 1.0 + 0.2, "close() must not wait longer than ~1 s"
    blocked.release.set()  # the bundle being handed on when close() came still arrives
    blocked.get(0)
    r2.post("s1", 1)
    blocked.none_within(0.3)
    r2._thread.join(2)
    assert not r2._thread.is_alive()


def test_final_bundles_cover_every_done_timepoint_without_reading(tmp_path):
    """End of a run (T9-fix): timepoints still waiting in the latest-only hand-off (and a sample
    the thread never opened) come back from ``final_bundles()`` as lazy bundles up to the last
    done timepoint, built without reading a chunk; afterwards nothing is read or handed on, and
    a frame is read once, when displayed."""
    m = _reader_mod()
    T = 6
    raw, labels = _data(tmp_path, T=T)
    raw2, labels2 = _data(tmp_path, sample="s2", T=T, cts=("tcell",))
    sink = Sink(block=True)
    r = m.PreviewReader(sink)
    try:
        r.begin(_start("s1", raw, labels, T))
        _write(labels, 0)
        r.post("s1", 0)
        assert sink.entered.wait(5), "the reader is handing on frame 0"
        for t in range(1, 4):  # done while the reader is busy: only recorded
            _write(labels, t)
            r.post("s1", t)
        r.begin(_start("s2", raw2, labels2, T, done=(0, 1)))  # never opened by the thread
        with syn.ReadCounter() as rc:
            bundles = {b.sample: b for b in r.final_bundles()}
            assert not rc.frames(raw) and not rc.frames(raw2), "no pixel read by final_bundles()"
            for p in list(labels.values()) + list(labels2.values()):
                assert not rc.frames(p)
        b = bundles["s1"]
        assert (b.t_first, b.t_end, b.t) == (0, 3, 3) and set(range(4)) <= b.done
        assert set(b.label_layers) == {"tumor", "tcell"}
        assert all(a.shape[0] == 4 for a in b.raw_layers) and all(a.shape[0] == 4 for a in b.label_layers.values())
        b2 = bundles["s2"]
        assert (b2.t_end, set(b2.label_layers)) == (1, {"tcell"}) and b2.raw is None

        _write(labels, 4)
        r.post("s1", 4)  # after the end: ignored
        sink.release.set()
        assert sink.get().t == 0, "the bundle already being handed on still arrives"
        sink.none_within(0.3)
        with syn.ReadCounter() as rc:
            assert np.all(np.asarray(b.raw_layers[1][3]) == syn.stripe_value(1, 3))
            for i, ct in enumerate(("tumor", "tcell")):
                assert np.array_equal(np.asarray(b.label_layers[ct][3]),
                                      syn.expected_label_frame(ZYX, syn.cube_value(i, 3)))
            assert np.all(np.asarray(b2.raw_layers[0][1]) == syn.stripe_value(0, 1))
            assert rc.frames(raw) == {3: 1}
            assert 4 not in rc.frames(labels["tumor"])
    finally:
        sink.release.set()
        r.close()
    assert r.final_bundles() == [], "nothing after close()"


def test_frame_being_read_is_not_read_again_by_the_gui(tmp_path, monkeypatch):
    """F7 (K-13c, R-9): the run ends while the reader thread is still reading the newest done
    frame. ``final_bundles()`` covers that frame and the GUI moves to it at once (Follow latest).
    The GUI must wait for the reader's read and take its result, not read the raw chunk (or a
    label frame) from disk a second time on the GUI thread."""
    m = _reader_mod()
    T = 4
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    sink = Sink()
    r = m.PreviewReader(sink)
    reading, go_on = threading.Event(), threading.Event()
    orig_raw, orig_label = m._Source.read_raw, m._Source.read_label
    paused = {"raw": 1, "label": 1}

    def paused_raw(self, t):
        if int(t) == paused["raw"] and threading.current_thread().name == m.THREAD_NAME:
            reading.set()
            go_on.wait(5)
        return orig_raw(self, t)

    label_reading, label_go_on = threading.Event(), threading.Event()

    def paused_label(self, name, t):
        if int(t) == paused["label"] and threading.current_thread().name == m.THREAD_NAME:
            label_reading.set()
            label_go_on.wait(5)
        return orig_label(self, name, t)

    monkeypatch.setattr(m._Source, "read_raw", paused_raw)
    monkeypatch.setattr(m._Source, "read_label", paused_label)
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T))
            _write(labels, 0)
            r.post("s1", 0)
            sink.get(0)
            _write(labels, 1)
            r.post("s1", 1)
            assert reading.wait(5), "the reader is reading raw frame 1"
            (b,) = r.final_bundles()  # the run ended during that read
            assert b.t_end == 1
            threading.Timer(0.2, go_on.set).start()  # the reader's read ends while the GUI waits
            shown = [np.asarray(x[1, 0]) for x in b.raw_layers]  # the GUI displays frame 1
            assert label_reading.wait(5)  # raw frame 1 is read; its label frame is being read now
            threading.Timer(0.2, label_go_on.set).start()
            shown_label = np.asarray(b.label_layers["tcell"][1])
        assert [int(v.flat[0]) for v in shown] == [syn.stripe_value(c, 1) for c in range(3)]
        assert np.array_equal(shown_label, syn.expected_label_frame(ZYX, syn.cube_value(0, 1)))
        assert rc.frames(raw) == {0: 1, 1: 1}, f"raw frames read twice: {dict(rc.frames(raw))}"
        assert rc.frames(labels["tcell"]) == {0: 1, 1: 1}, dict(rc.frames(labels["tcell"]))
    finally:
        go_on.set()
        label_go_on.set()
        r.close()


def test_module_is_qt_free_and_start_duck_typed():
    """No ``qtpy``/Qt/napari import in the module; ``SampleStart`` only under TYPE_CHECKING (B5)."""
    tree = ast.parse(READER_FILE.read_text(encoding="utf-8"))
    banned = ("qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6", "napari")
    type_checking_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            type_checking_nodes.update(id(n) for n in ast.walk(node))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            continue
        for mod in mods:
            assert mod.split(".")[0] not in banned, f"Qt/napari import: {mod}"
            if mod == "behav3d.core.live_run":
                assert id(node) in type_checking_nodes, "SampleStart must be imported only for typing"


# ─────────────────────────────────────────────────────────────────────────────
# F1 (K-13b): the GUI thread only swaps arrays; it never reads a frame from disk
# ─────────────────────────────────────────────────────────────────────────────
def test_bundle_never_covers_a_frame_the_reader_has_not_read(tmp_path, monkeypatch):
    """Done events that arrive while the reader is reading must not stretch the bundle it is
    building to a frame nobody read: the GUI moves to the bundle's newest frame (Follow latest),
    and that frame has to come from the reader's memory, not from a disk read on the GUI thread.
    Here done(1) arrives while frame 0 is read and done(2) while frame 1 (the new run end) is."""
    m = _reader_mod()
    T = 6
    raw, labels = _data(tmp_path, T=T, cts=("tcell",))
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    reading = {t: threading.Event() for t in range(T)}
    go_on = {t: threading.Event() for t in range(T)}
    orig = m._Source.read_raw

    def paused_read(self, t):
        reading[int(t)].set()
        go_on[int(t)].wait(5)
        return orig(self, t)

    monkeypatch.setattr(m._Source, "read_raw", paused_read)
    for t in range(2, T):
        go_on[t].set()
    try:
        r.begin(_start("s1", raw, labels, T))
        _write(labels, 0)
        r.post("s1", 0)
        assert reading[0].wait(5)
        _write(labels, 1)
        r.post("s1", 1)  # done while frame 0 is read
        go_on[0].set()
        assert reading[1].wait(5)
        _write(labels, 2)
        r.post("s1", 2)  # done while frame 1 is read
        go_on[1].set()
        b = sink.get(0)
        assert b.t_end in (0, 1), f"bundle of t 0 covers up to t {b.t_end}, frame {b.t_end} was never read"
        b2 = sink.get(2)  # the reader is idle again: every read from here on is the GUI's
        with syn.ReadCounter() as rc:
            gui.on_bundle(b)  # the GUI shows the bundle's newest frame
            assert np.all(gui.display()[0][1] == syn.stripe_value(1, b.t_end))
            assert not rc.frames(raw) and not rc.frames(labels["tcell"]), \
                f"the GUI read frames from disk: raw {dict(rc.frames(raw))}"
            gui.on_bundle(b2)
            assert b2.t_end == 2 and np.all(gui.display()[0][2] == syn.stripe_value(2, 2))
        assert not rc.frames(raw) and not rc.frames(labels["tcell"]), dict(rc.frames(raw))
    finally:
        for e in go_on.values():
            e.set()
        r.close()


def test_late_bundle_shows_its_newest_frame_without_reading(tmp_path):
    """The GUI handles queued bundles in order and can fall behind the reader. A bundle keeps
    its newest frame in memory while it is alive, even after the reader moved on to newer frames,
    so a late bundle (and the swap that follows it) reads nothing; each frame is read once."""
    m = _reader_mod()
    T = 6
    raw, labels = _data(tmp_path, T=T, dead=True)
    sink, gui = Sink(), Gui()
    r = m.PreviewReader(sink)
    try:
        with syn.ReadCounter() as rc:
            r.begin(_start("s1", raw, labels, T))
            bundles = []
            for t in range(4):  # the reader is ahead: nothing displayed yet
                _write(labels, t)
                r.post("s1", t)
                bundles.append(sink.get(t))
            for b in bundles:  # the GUI catches up
                gui.on_bundle(b)
                shown_raw, shown_labels = gui.display()
                assert np.all(shown_raw[0] == syn.stripe_value(0, b.t_end))
                assert np.array_equal(shown_labels["tcell"],
                                      syn.expected_label_frame(ZYX, syn.cube_value(1, b.t_end)))
            assert rc.frames(raw) == {t: 1 for t in range(4)}, dict(rc.frames(raw))
            for name, p in labels.items():
                assert rc.frames(p) == {t: 1 for t in range(4)}, (name, dict(rc.frames(p)))
        assert len(_cached_ts(r)) <= 2
    finally:
        r.close()


def test_channel_slice_copies_one_plane_not_the_channel(tmp_path):
    """A channel layer takes its channel as a view of the (1, C, Z, Y, X) frame block, and a 2-D
    slice of it is a view of that channel: no copy of the whole (Z, Y, X) channel per slice (with
    dask's getitem this cost ~5 ms per layer per update at 60×1024×1024, F1). One slice may
    allocate about a plane, not a channel."""
    import tracemalloc

    m = _reader_mod()
    T, zyx = 2, (48, 192, 192)
    raw = syn.write_stripe(tmp_path / "s1.zarr", T=T, C=3, zyx=zyx)
    labels = {"tcell": syn.write_label_zarr(tmp_path / "s1_tcell_segments.zarr", T, zyx)}
    sink = Sink()
    r = m.PreviewReader(sink)
    plane = zyx[1] * zyx[2] * 2
    channel = zyx[0] * plane
    try:
        r.begin(_start("s1", raw, labels, T))
        _write(labels, 0)
        r.post("s1", 0)
        b = sink.get(0)
        np.asarray(b.raw_layers[1][0, 7])  # warm-up
        tracemalloc.start()
        try:
            value = np.asarray(b.raw_layers[1][0, 7])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert np.all(value == syn.stripe_value(1, 0)) and value.shape == zyx[1:]
        assert peak < channel // 4, f"one slice allocated {peak / 1e6:.1f} MB (a channel is {channel / 1e6:.1f} MB)"
    finally:
        r.close()
