"""Acceptance checks for the live preview in the viewer (spec R-5 … R-11, R-19, R-23).

K-5, K-6, K-9, K-10, K-11 and K-23 use "direct wiring": a real ``PreviewReader`` feeding a real
``LivePreview`` (interfaces 3 and 4) without a session or a page; the test drains the reader and
calls ``lp.frame_ready`` itself on the GUI thread. K-7, K-8 and K-19 build a ``LiveRunSession``
(interface 9) and play the backend's events from a worker thread with ``StubDriver``.

All data is synthetic (stripe raw zarrs, stub label cubes). New modules are imported inside
each test so the unchanged code base gives one failure per check, not a collection error.
"""
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn

NAME = syn.preview_name


# ─────────────────────────────────────────────────────────────────────────────
# direct wiring: PreviewReader -> (test drains) -> LivePreview.frame_ready
# ─────────────────────────────────────────────────────────────────────────────
class Wiring:
    def __init__(self, viewer, follow=None):
        from qtpy.QtWidgets import QCheckBox

        from behav3d.napari._live_preview import LivePreview
        from behav3d.napari._live_preview_reader import PreviewReader

        syn.qapp()
        self.viewer = viewer
        self.logs = []
        self.follow = follow or QCheckBox("Follow latest")
        self.follow.setChecked(True)
        self.lp = LivePreview(viewer, log=self.logs.append, follow=self.follow)
        self.bundles = queue.Queue()
        self.reader = PreviewReader(on_frame=self.bundles.put)

    def begin(self, start, clear=True):
        if clear:
            self.lp.clear_viewer()
        self.reader.begin(start)
        self.lp.begin_sample(start)

    def deliver(self, sample, t, timeout=5.0, show=False):
        """Post (sample, t) (or ask for the on-screen slot) and hand the bundle to the GUI side."""
        (self.reader.show if show else self.reader.post)(sample, t)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            syn.pump()
            try:
                b = self.bundles.get(timeout=0.01)
            except queue.Empty:
                continue
            self.lp.frame_ready(b)
            syn.pump()
            if (b.sample, int(b.t)) == (sample, int(t)):
                return b
        raise AssertionError(f"no FrameBundle for {sample} t {t} within {timeout} s")

    def close(self):
        try:
            self.reader.close()
        finally:
            try:
                self.lp.close()
            except Exception:
                pass


def _viewer():
    syn.qapp()
    from napari.components import ViewerModel

    return ViewerModel()


def _sample(tmp, sample="s1", T=6, C=3, zyx=(4, 8, 8), order="TCZYX", cts=("tumor", "tcell"),
            t_range=None, done=(), dead=False):
    raw = syn.write_stripe(Path(tmp) / "images" / sample / f"{sample}.zarr", T=T, C=C, zyx=zyx, order=order)
    drv = syn.StubDriver(None, cts, zyx=zyx, dead=dead)
    start = drv.prepare_sample(tmp, sample, raw, T, order=order, t_range=t_range, done=done)
    return raw, drv, start


def _write_done(drv, sample, t, cell_type=None):
    start = drv.starts[(sample, cell_type)]
    drv._write_frames(start.label_paths, t)


def _channel_layers(viewer, sample):
    return sorted((l for l in viewer.layers if l.name.startswith(NAME(sample, "Ch"))), key=lambda l: l.name)


# ─────────────────────────────────────────────────────────────────────────────
# K-5
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("order", ["TCZYX", "TZCYX"])
def test_k5_raw_layers(tmp_path, order):
    """K-5 · R-5 (A-2, A-3): raw channel layers appear with the first done timepoint, from the
    same path and axis order the run reads; value 1000·c + t_start exactly."""
    viewer = _viewer()
    viewer.add_image(np.zeros((2, 4, 4)), name="old user layer")
    raw, drv, start = _sample(tmp_path, order=order, t_range=(2, 5))
    w = Wiring(viewer)
    try:
        w.begin(start)
        syn.pump(100)
        assert not [n for n in syn.layer_names(viewer) if n.startswith("s1 " + syn.NDASH + " ")], \
            "no preview layer of s1 may exist before its first timepoint is done"
        _write_done(drv, "s1", 2)
        t0 = time.monotonic()
        w.deliver("s1", 2)
        syn.wait_until(lambda: len(_channel_layers(viewer, "s1")) == 3, 2.0 - (time.monotonic() - t0),
                       "3 channel layers within 2 s")
        chans = _channel_layers(viewer, "s1")
        assert [l.name for l in chans] == [NAME("s1", f"Ch{c}") for c in range(3)]
        for c, layer in enumerate(chans):
            data = np.asarray(layer.data)
            assert data.shape[0] == 1, f"{layer.name}: time length {data.shape[0]} != 1"
            assert data.shape[1:] == (4, 8, 8), f"{layer.name}: shape {data.shape} (axis order?)"
            assert np.all(data == syn.stripe_value(c, 2)), (
                f"{layer.name}: values {np.unique(data)} != {syn.stripe_value(c, 2)} "
                "(swapped channels, wrong timepoint or wrong axis order)")
        # raw never ahead of its labels: every label layer has exactly the same frames
        for ct in ("tumor", "tcell"):
            assert np.asarray(viewer.layers[NAME("s1", f"{ct} segments")].data).shape[0] == 1
    finally:
        w.close()
        drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-6
# ─────────────────────────────────────────────────────────────────────────────
def test_k6_growing_axis_overlay(tmp_path):
    """K-6 · R-6 (A-3, A-4): the axis covers first … end of the unbroken done run; label cubes
    100·i+(2+k)+1; overlay shows the real t; t/z/y/x axis labels; read-only labels during the
    run and editable after; overlay and listener survive/leave as specified."""
    from behav3d.core.live_run import RunOutcome
    from behav3d.napari import _preview_dims as pdims

    viewer = _viewer()
    cts = ("tumor", "tcell")
    raw, drv, start = _sample(tmp_path, cts=cts, t_range=(2, 5))
    w = Wiring(viewer)
    try:
        w.begin(start)
        for t in (2, 3):
            _write_done(drv, "s1", t)
            w.deliver("s1", t)
        syn.wait_until(lambda: all(np.asarray(l.data).shape[0] == 2 for l in viewer.layers
                                   if l.name.startswith("s1 ")), 2, "2 frames")
        names = [n for n in syn.layer_names(viewer) if n.startswith("s1 ")]
        assert NAME("s1", "tumor segments") in names and NAME("s1", "tcell segments") in names
        for i, ct in enumerate(cts):
            data = np.asarray(viewer.layers[NAME("s1", f"{ct} segments")].data)
            assert data.shape[0] == 2
            for k in range(2):
                exp = syn.expected_label_frame((4, 8, 8), syn.cube_value(i, 2 + k))
                assert np.array_equal(data[k], exp), f"{ct} frame {k}: off-by-one or wrong cell type"
        for c, layer in enumerate(_channel_layers(viewer, "s1")):
            assert np.all(np.asarray(layer.data)[1] == syn.stripe_value(c, 3)), "raw frame 1 must be t=3"
        viewer.dims.set_current_step(0, 1)
        syn.pump(50)
        ov = viewer.canvas.overlays.text
        assert ov.visible and ov.text == "s1 \u00b7 t 3", f"overlay {ov.text!r} (0-based or off-by-one?)"
        assert tuple(viewer.dims.axis_labels) == ("t", "z", "y", "x")

        # another tab cuts every preview dims listener mid-run: the overlay still follows
        pdims.disconnect_all_preview_dims_listeners(viewer)
        _write_done(drv, "s1", 4)
        w.deliver("s1", 4)
        syn.pump(50)
        viewer.dims.set_current_step(0, 2)
        syn.pump(50)
        assert viewer.canvas.overlays.text.text == "s1 \u00b7 t 4", viewer.canvas.overlays.text.text

        # read-only during the run, after every data swap
        seg_layers = [viewer.layers[NAME("s1", f"{ct} segments")] for ct in cts]
        assert all(not l.editable for l in seg_layers), "label layers must be read-only while running"
        w.lp.finish(RunOutcome.DONE)
        syn.pump(50)
        assert all(l.editable for l in seg_layers if l in viewer.layers), "editable again after the run"

        # Visualization's Load: stop playback, cut listeners, clear -> overlay hidden, no listener left
        pdims.stop_dim_playback(viewer)
        pdims.disconnect_all_preview_dims_listeners(viewer)
        pdims.clear_viewer_layers(viewer)
        syn.pump(50)
        assert not viewer.canvas.overlays.text.visible, "overlay must hide when the preview layers leave"
        assert not pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)), "no preview dims listener may be left"
    finally:
        w.close()
        drv.close()

    # out-of-order (Pixel Classifier): done 2, 4 -> 1 frame; done 3 -> 3 frames
    viewer = _viewer()
    raw, drv, start = _sample(tmp_path / "ooo", T=8, cts=cts, t_range=(2, 7))
    w = Wiring(viewer)
    try:
        w.begin(start)
        for t in (2, 4):
            _write_done(drv, "s1", t)
            w.deliver("s1", t)
        syn.pump(50)
        assert {np.asarray(l.data).shape[0] for l in viewer.layers if l.name.startswith("s1 ")} == {1}
        _write_done(drv, "s1", 3)
        w.deliver("s1", 3)
        syn.wait_until(lambda: {np.asarray(l.data).shape[0] for l in viewer.layers
                                if l.name.startswith("s1 ")} == {3}, 2, "3 frames after done(3)")
        # 5 consecutive swaps: read-only after each one (napari's data setter turns it back on)
        for t in (5, 6, 7):
            _write_done(drv, "s1", t)
            w.deliver("s1", t)
            assert all(not viewer.layers[NAME("s1", f"{ct} segments")].editable for ct in cts), t
        for _ in range(2):
            w.deliver("s1", 7)
            assert all(not viewer.layers[NAME("s1", f"{ct} segments")].editable for ct in cts)
    finally:
        w.close()
        drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# Session-level helpers (K-7, K-8, K-19)
# ─────────────────────────────────────────────────────────────────────────────
def _session_setup(tmp_path, monkeypatch, samples=("s1", "s2", "s3"), T=8, zyx=(8, 8, 8), napari_viewer=False):
    syn.qapp()
    syn.guard_modals(monkeypatch)
    loader = syn.project(tmp_path, samples=samples, T=T, zyx=zyx)
    viewer = syn.make_viewer(full=napari_viewer)
    tab = syn.seg_tab(monkeypatch, loader, viewer)
    page = syn.ready_page(tab, "apoc")
    return loader, viewer, tab, page


def _session(page, tab, viewer, logs, interactive=True, live_preview=True, **kw):
    from behav3d.napari._seg_live_run import LiveRunSession

    def log(msg):
        logs.append(str(msg))
        try:
            tab._log(msg)
        except Exception:
            pass

    return LiveRunSession(page, method="APOC", page_key="apoc", viewer=viewer, controls=page.run_controls,
                          progress_row=tab.progress_row, log=log, interactive=interactive,
                          live_preview=live_preview, **kw)


def _prepare(session, loader, cts=("tumor", "tcell")):
    from behav3d.core.run_plan import RunPlan, scan_segmentation_items

    items = scan_segmentation_items(loader.metadata, loader.output_dir, cts)
    plan = session.prepare(RunPlan.custom(items, {}), metadata=loader.metadata,
                           out_dir=loader.output_dir, cell_types=list(cts))
    assert plan is not None, "prepare() must return a plan when nothing is edited or unsaved"
    session.start()
    return plan


def _raw(loader, s):
    return Path(loader.output_dir) / "images" / s / f"{s}.zarr"


def _step(viewer):
    return int(viewer.dims.current_step[0])


def _n_frames(viewer, sample):
    ls = [l for l in viewer.layers if l.name.startswith(f"{sample} {syn.NDASH} ")]
    return np.asarray(ls[0].data).shape[0] if ls else 0


# ─────────────────────────────────────────────────────────────────────────────
# K-7
# ─────────────────────────────────────────────────────────────────────────────
def test_k7_follow_latest(tmp_path, monkeypatch):
    """K-7 · R-7 (A-4, A-5): Follow latest — ticked at start, moves to the newest frame, unticked by
    any user change of the time step (slider, play), not by other axes or by the preview itself,
    visible when the panel is folded, hidden after the run. Session built around the APOC page's
    ``page.run_controls`` (Run is not clicked: B33)."""
    from behav3d.napari import _preview_dims as pdims

    loader, viewer, tab, page = _session_setup(tmp_path, monkeypatch, napari_viewer=True)
    logs = []
    drv = None
    try:
        session = _session(page, tab, viewer, logs)
        _prepare(session, loader)
        follow = page.run_controls.follow_box
        assert follow.objectName() == "follow_latest_checkbox"
        drv = syn.StubDriver(session.events, ["tumor", "tcell"], zyx=(8, 8, 8))
        unticks = []
        follow.toggled.connect(lambda v: unticks.append(v) if not v else None)
        st = drv.prepare_sample(loader.output_dir, "s1", _raw(loader, "s1"), 8, index=0, n_samples=3)
        drv.start(st)
        syn.pump(50)
        assert follow.isChecked() and not follow.isHidden(), "Follow latest ticked and shown at run start"
        for t in range(3):
            drv.done("s1", t)
        syn.wait_until(lambda: _step(viewer) == 2 and _n_frames(viewer, "s1") == 3, 3, "step 2 after done(0..2)")
        assert unticks == [], "the preview's own step changes must not untick Follow latest"

        qd = syn.qt_dims(viewer)
        qd.slider_widgets[0].slider.setValue(0)  # the user drags the time slider
        syn.pump(50)
        assert not follow.isChecked(), "a user change of the time step must untick Follow latest"
        drv.done("s1", 3)
        syn.wait_until(lambda: _n_frames(viewer, "s1") == 4, 3, "4 frames")
        assert _step(viewer) == 0, "while unticked the view stays where the user put it"
        qd.slider_widgets[1].slider.setValue(3)  # Z change
        syn.pump(50)
        assert not follow.isChecked()

        follow.setChecked(True)  # tick -> newest
        syn.wait_until(lambda: _step(viewer) == 3, 2, "tick jumps to the newest frame")
        qd.slider_widgets[1].slider.setValue(5)  # other axis while ticked
        syn.pump(50)
        assert follow.isChecked(), "a change of another axis must not untick Follow latest"

        # play button for 0.3 s -> unticked
        unticks.clear()
        qd.play(axis=0, fps=20)
        syn.pump(300)
        try:
            qd.stop()
        except Exception:
            pass
        syn.pump(50)
        assert not follow.isChecked(), "playing the time axis is a user change"
        follow.setChecked(True)
        syn.pump(50)

        # folded Apply panel: Follow latest stays visible
        page.apply_panel.set_open(False)
        syn.pump(20)
        assert syn.visible_in(page.apply_panel, follow), "Follow latest must stay visible when folded"
        page.apply_panel.set_open(True)

        # 20+ preview updates (extend, next sample: clear/add) under follow: never unticked
        unticks.clear()
        for t in range(4, 8):
            drv.done("s1", t)
        drv.finish("s1")
        for s, i in (("s2", 1), ("s3", 2)):
            st = drv.prepare_sample(loader.output_dir, s, _raw(loader, s), 8, index=i, n_samples=3)
            drv.start(st)
            for t in range(8):
                if s == "s3" and t == 4:
                    # another tab cuts every preview dims listener: detection must still work
                    pdims.disconnect_all_preview_dims_listeners(viewer)
                drv.done(s, t)
            if s == "s2":
                drv.finish(s)
        syn.wait_until(lambda: _n_frames(viewer, "s3") == 8, 5, "s3 fully shown")
        assert unticks == [], f"Follow latest unticked by preview updates: {unticks}"
        assert _step(viewer) == 7
        qd.slider_widgets[0].slider.setValue(1)
        syn.pump(50)
        assert not follow.isChecked(), "detection must survive disconnect_all_preview_dims_listeners"
        drv.finish("s3")
        session.finish(None)
        syn.pump(50)
        assert not syn.visible_in(page.apply_panel, follow), "Follow latest hidden when no run goes"
    finally:
        if drv is not None:
            drv.close()
        syn.close_viewer(viewer)


# ─────────────────────────────────────────────────────────────────────────────
# K-8
# ─────────────────────────────────────────────────────────────────────────────
def _ramp_raw(path, T, base):
    """Raw (T, 3, Z, Y, X) where channel c ramps from base+1000c to base+1000c+63 inside a frame."""
    import zarr

    z, y, x = 8, 8, 8
    arr = zarr.open_array(str(path), mode="w", shape=(T, 3, z, y, x), chunks=(1, 3, z, y, x), dtype="uint16")
    ramp = np.arange(z * y * x, dtype=np.uint32).reshape(z, y, x) % 64
    for t in range(T):
        f = np.empty((3, z, y, x), np.uint16)
        for c in range(3):
            f[c] = base + 1000 * c + t + ramp
        arr[t] = f
    return path


def test_k8_next_sample(tmp_path, monkeypatch):
    """K-8 · R-8 (A-1, A-4): next-sample rules — following: the old sample stays until the new one has
    a frame; skipped samples get no layer; user layers stay; not following: stays, checkbox names
    the running sample (shortened in the middle above 24 characters); style carried per role."""
    long_name = "2026-12-01_ctrl_highdose_pos1"
    assert len(long_name) == 29
    loader, viewer, tab, page = _session_setup(tmp_path, monkeypatch, samples=("s1", "s2", "s3", long_name))
    for s, base in (("s1", 100), ("s3", 300), (long_name, 500)):
        _ramp_raw(_raw(loader, s), 8, base)
    inserted = []
    viewer.layers.events.inserted.connect(lambda e: inserted.append(e.value.name))
    logs = []
    drv = None
    try:
        session = _session(page, tab, viewer, logs)
        _prepare(session, loader)
        follow = page.run_controls.follow_box
        drv = syn.StubDriver(session.events, ["tumor", "tcell"], zyx=(8, 8, 8))
        st = drv.prepare_sample(loader.output_dir, "s1", _raw(loader, "s1"), 8, index=0, n_samples=3)
        drv.start(st)
        for t in range(3):
            drv.done("s1", t)
        syn.wait_until(lambda: _n_frames(viewer, "s1") == 3, 3, "s1 shown")
        viewer.add_points(np.zeros((1, 4)), name="note")  # the user's own layer
        # user style on roles during the run
        viewer.layers[NAME("s1", "tcell segments")].visible = False
        viewer.layers[NAME("s1", "Ch1")].opacity = 0.4
        viewer.dims.set_current_step(1, 7)
        syn.pump(30)
        drv.finish("s1")
        # s2 skipped by the plan: the backend sends nothing for it
        st3 = drv.prepare_sample(loader.output_dir, "s3", _raw(loader, "s3"), 8, index=1, n_samples=3)
        drv.start(st3)
        syn.pump(100)
        names = syn.layer_names(viewer)
        assert any(n.startswith("s1 " + syn.NDASH) for n in names), "following: s1 stays until s3 has a frame"
        assert not any(n.startswith("s3 " + syn.NDASH) for n in names)
        drv.done("s3", 0)
        syn.wait_until(lambda: _n_frames(viewer, "s3") == 1, 3, "s3 replaces s1 after its first frame")
        names = syn.layer_names(viewer)
        assert "note" in names, "layers the user added must stay"
        assert not any(n.startswith("s1 " + syn.NDASH) for n in names), "s1 layers replaced"
        assert viewer.layers[NAME("s3", "tcell segments")].visible is False, "visibility carried per role"
        assert abs(viewer.layers[NAME("s3", "Ch1")].opacity - 0.4) < 1e-6, "opacity carried per role"
        assert int(viewer.dims.current_step[1]) == 7, "Z step carried"
        first = np.asarray(syn.read_frame(_raw(loader, "s3"), 0))[2]
        lo, hi = viewer.layers[NAME("s3", "Ch2")].contrast_limits
        assert (lo, hi) == (float(first.min()), float(first.max())), \
            f"Ch2 contrast must be s3's own first-frame min/max, got {(lo, hi)}"

        # not following: stays on s3, checkbox names the running sample (shortened above 24 chars)
        follow.setChecked(False)
        syn.pump(20)
        drv.finish("s3")
        st4 = drv.prepare_sample(loader.output_dir, long_name, _raw(loader, long_name), 8, index=2, n_samples=3)
        drv.start(st4)
        drv.done(long_name, 0)
        syn.pump(150)
        names = syn.layer_names(viewer)
        assert any(n.startswith("s3 " + syn.NDASH) for n in names), "not following: the current sample stays"
        assert not any(n.startswith(long_name) for n in names)
        text = follow.text()
        assert text.startswith("Follow latest (") and text.endswith(" running)"), text
        assert len(text) <= 24 + len("Follow latest ( running)"), f"{text!r} too long"
        assert "\u2026" in text, "a name over 24 characters is shortened with …"
        assert long_name in follow.toolTip(), "the full name is in the tooltip"
        follow.setChecked(True)
        syn.wait_until(lambda: _n_frames(viewer, long_name) == 1, 3, "tick switches to the running sample")
        assert not any(n.startswith("s2 " + syn.NDASH) for n in inserted), "never a layer for the skipped s2"
        drv.finish(long_name)
        session.finish(None)
    finally:
        if drv is not None:
            drv.close()


def test_k8_short_hint_text(tmp_path, monkeypatch):
    """K-8 · R-8 (D19): a short running-sample name is shown in full: "Follow latest (s3 running)"."""
    loader, viewer, tab, page = _session_setup(tmp_path, monkeypatch)
    drv = None
    try:
        session = _session(page, tab, viewer, [])
        _prepare(session, loader)
        follow = page.run_controls.follow_box
        drv = syn.StubDriver(session.events, ["tumor", "tcell"], zyx=(8, 8, 8))
        drv.start(drv.prepare_sample(loader.output_dir, "s1", _raw(loader, "s1"), 8, index=0, n_samples=2))
        drv.done("s1", 0)
        syn.wait_until(lambda: _n_frames(viewer, "s1") == 1, 3, "s1 shown")
        follow.setChecked(False)
        drv.finish("s1")
        drv.start(drv.prepare_sample(loader.output_dir, "s3", _raw(loader, "s3"), 8, index=1, n_samples=2))
        syn.wait_until(lambda: follow.text() == "Follow latest (s3 running)", 3, "hint on the checkbox")
        drv.finish("s3")
        session.finish(None)
    finally:
        if drv is not None:
            drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-9
# ─────────────────────────────────────────────────────────────────────────────
def test_k9_lazy_reads(tmp_path):
    """K-9 · R-9 (A-3): each done raw frame is read once (stable keys shared by the channel layers),
    plus at most 2 creation reads per layer; never a frame that was not done; scrubbing to t=10
    reads frame 10 at most once."""
    viewer = _viewer()
    T, n_done = 50, 30
    raw, drv, start = _sample(tmp_path, T=T, C=3, zyx=(2, 4, 4), cts=("tcell",))
    w = Wiring(viewer)
    try:
        with syn.ReadCounter() as rc:
            w.begin(start)
            for t in range(n_done):
                _write_done(drv, "s1", t)
                w.deliver("s1", t)
            syn.pump(100)
            reads = rc.frames(raw)
            n_layers = len(_channel_layers(viewer, "s1"))
            assert n_layers == 3
            never_done = sorted(t for t in reads if t >= n_done)
            assert not never_done, f"raw frames read that were never done: {never_done}"
            assert sum(reads.values()) <= n_done + 2 * n_layers, f"raw reads {sum(reads.values())}: {dict(reads)}"
            again = {t: n for t, n in reads.items() if t >= 1 and n > 1}
            assert not again, f"raw frames read more than once while following: {again}"
            # scrub to t=10 (unticks Follow latest): frame 10 read at most once more
            rc.reset()
            w.follow.setChecked(False)
            viewer.dims.set_current_step(0, 10)
            try:
                w.deliver("s1", 10, show=True)
            except AssertionError:
                pass  # an implementation may serve the on-screen slot from its cache
            syn.pump(100)
            r10 = rc.frames(raw)
            assert r10.get(10, 0) <= 1, f"frame 10 read {r10.get(10, 0)} times when scrubbing"
            assert set(r10) <= {10}, f"scrubbing read other frames: {dict(r10)}"
            for c, layer in enumerate(_channel_layers(viewer, "s1")):
                assert np.all(np.asarray(layer.data[10]) == syn.stripe_value(c, 10))
    finally:
        w.close()
        drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-10
# ─────────────────────────────────────────────────────────────────────────────
def test_k10_no_label_read_before_done(tmp_path):
    """K-10 · R-10 (A-4): no label chunk of t is read before done(t) (out-of-order events)."""
    viewer = _viewer()
    cts = ("tumor", "tcell")
    raw, drv, start = _sample(tmp_path, T=8, cts=cts, dead=True)
    w = Wiring(viewer)
    order = [2, 0, 5, 1, 4, 3, 7, 6]
    try:
        with syn.ReadCounter() as rc:
            w.begin(start)
            done = set()
            for t in order:
                _write_done(drv, "s1", t)
                done.add(t)
                w.deliver("s1", t)
                syn.pump(20)
                for name, p in start.label_paths.items():
                    early = sorted(set(rc.frames(p)) - done)
                    assert not early, f"{name}: label frames {early} read before their done event (done={sorted(done)})"
            assert any(rc.frames(p) for p in start.label_paths.values()), \
                "negative control: the counter must see the label reads"
    finally:
        w.close()
        drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-11
# ─────────────────────────────────────────────────────────────────────────────
def test_k11_final_reread(tmp_path):
    """K-11 · R-11 (A-4, A-5): at the end of the run the label layers of the sample on screen are
    re-read once from disk. Frame 0 (read lazily) and the newest frame t=3 (the one the reader
    caches and the view is on) of the tcell labels are rewritten to 77 before finish(DONE) -> both
    show the 77 cube. Without the re-read the cached t=3 frame stays stale on screen."""
    from behav3d.core.live_run import RunOutcome

    viewer = _viewer()
    raw, drv, start = _sample(tmp_path, T=4, cts=("tumor", "tcell"))
    w = Wiring(viewer)
    try:
        w.begin(start)
        for t in range(4):
            _write_done(drv, "s1", t)
            w.deliver("s1", t)
        syn.wait_until(lambda: _step(viewer) == 3, 3, "the view on the newest frame t=3")
        layer = viewer.layers[NAME("s1", "tcell segments")]
        assert np.asarray(layer.data[0])[0, 0, 0] == syn.cube_value(1, 0)
        assert np.asarray(layer.data[3])[0, 0, 0] == syn.cube_value(1, 3)
        for t in (0, 3):  # e.g. the multicolor cleanup rewrote them
            syn.write_cube(start.label_paths["tcell"], t, 77)
        w.lp.finish(RunOutcome.DONE)
        syn.pump(100)
        assert _step(viewer) == 3, "the view stays on the newest frame"
        lyr = viewer.layers[NAME("s1", "tcell segments")]
        want = syn.expected_label_frame((4, 8, 8), 77)
        for t in (0, 3):
            got = np.asarray(lyr.data[t])
            assert np.array_equal(got, want), f"final re-read missing: frame {t} shows {np.unique(got)}"
    finally:
        w.close()
        drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-19
# ─────────────────────────────────────────────────────────────────────────────
def test_k19_preview_unavailable(tmp_path, monkeypatch):
    """K-19 · R-19 (A-1): sample 1's raw can't be read by the preview -> the run completes; one log
    line naming the reason and file; label suffix; Follow latest disabled; sample 2 shown again."""
    from behav3d.core.live_run import RunOutcome

    loader, viewer, tab, page = _session_setup(tmp_path, monkeypatch, samples=("s1", "s2"), T=4)
    logs = []
    drv = None
    try:
        session = _session(page, tab, viewer, logs)
        _prepare(session, loader)
        follow = page.run_controls.follow_box
        drv = syn.StubDriver(session.events, ["tumor", "tcell"], zyx=(8, 8, 8))
        broken = Path(loader.output_dir) / "images" / "s1" / "s1_unreadable.zarr"  # what the preview is told
        st = drv.prepare_sample(loader.output_dir, "s1", broken, 4, index=0, n_samples=2)
        drv.start(st)
        for t in range(4):
            drv.done("s1", t)
        syn.pump(200)
        assert not any(n.startswith("s1 " + syn.NDASH) for n in syn.layer_names(viewer))
        lines = [m for m in logs if "Live preview unavailable for s1" in m]
        assert len(lines) == 1, f"one log line expected, got {lines}"
        assert "s1_unreadable.zarr" in lines[0], "the log line names the file"
        full = tab.progress_row.lbl.toolTip() or tab.progress_row.lbl.text()
        assert " \u00b7 no preview (see log)" in full, full
        if " \u2014 " in full:
            assert full.index(" \u00b7 no preview (see log)") < full.index(" \u2014 "), "suffix before the %"
        assert not follow.isEnabled()
        drv.finish("s1")
        st2 = drv.prepare_sample(loader.output_dir, "s2", _raw(loader, "s2"), 4, index=1, n_samples=2)
        drv.start(st2)
        drv.done("s2", 0)
        syn.wait_until(lambda: _n_frames(viewer, "s2") == 1, 3, "sample 2 layers")
        assert follow.isEnabled(), "the next sample tries again"
        drv.done("s2", 1)
        drv.done("s2", 2)
        drv.done("s2", 3)
        drv.finish("s2")
        assert session.finish(None) == RunOutcome.DONE
    finally:
        if drv is not None:
            drv.close()


# ─────────────────────────────────────────────────────────────────────────────
# K-23
# ─────────────────────────────────────────────────────────────────────────────
def test_k23_deleted_layer_and_close(tmp_path):
    """K-23 · R-23 (A-1): a preview layer the user deleted is not re-added for that sample (one log
    line); after the viewer closes, updates raise nothing and log nothing (the close half needs a
    real window: run with QT_QPA_PLATFORM=cocoa, or build/checks/K-23.py)."""
    viewer = syn.make_viewer(full=True)
    raw, drv, start = _sample(tmp_path, T=6, cts=("tumor", "tcell"))
    w = Wiring(viewer)
    errors = []
    old_hook = sys.excepthook
    old_thook = threading.excepthook
    sys.excepthook = lambda *a: errors.append(a)
    threading.excepthook = lambda a: errors.append(a)
    try:
        w.begin(start)
        for t in range(2):
            _write_done(drv, "s1", t)
            w.deliver("s1", t)
        viewer.layers.remove(NAME("s1", "tumor segments"))
        syn.pump(30)
        for t in range(2, 4):
            _write_done(drv, "s1", t)
            w.deliver("s1", t)
        assert NAME("s1", "tumor segments") not in syn.layer_names(viewer), "deleted layer re-added"
        lines = [m for m in w.logs if "removed; it comes back with the next sample" in m]
        assert len(lines) == 1 and NAME("s1", "tumor segments") in lines[0], w.logs
        n_logs = len(w.logs)
        if not hasattr(viewer, "close"):
            # Closing needs a real window (OpenGL); the offscreen test platform has none. The
            # close half runs in <plan>/build/checks/K-23.py, which calls this test with a window.
            return
        viewer.close()
        syn.pump(50)
        for t in range(4, 6):
            _write_done(drv, "s1", t)
            try:
                w.deliver("s1", t, timeout=2)
            except AssertionError:
                pass  # the reader may stop handing frames to a closed viewer
        syn.pump(100)
        assert not errors, f"exceptions after the viewer closed: {errors}"
        assert len(w.logs) == n_logs, f"logged after close: {w.logs[n_logs:]}"
    finally:
        sys.excepthook = old_hook
        threading.excepthook = old_thook
        w.close()
        drv.close()
