"""Tests for the viewer side of the live preview (T5; spec R-5 … R-11, R-13, R-19, R-21, R-23).

A real ``PreviewReader`` feeds a real ``LivePreview`` on a napari ``ViewerModel`` (a full
``napari.Viewer`` needs OpenGL, which the offscreen test platform lacks); "Follow latest" is a
plain ``QCheckBox``. The reader's callbacks only queue; the test hands bundles and errors to the
GUI side itself, as ``redispatch_to_gui_thread`` would. Time and Z sliders come from a ``QtDims``
widget built on the model. All data is synthetic (stripe raw zarrs, label cubes).
"""
import gc
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn

NAME = syn.preview_name
CTS = ("tumor", "tcell")
ZYX = (4, 8, 8)


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def _viewer():
    syn.qapp()
    from napari.components import ViewerModel

    return ViewerModel()


class Rig:
    """PreviewReader -> (queue) -> LivePreview, driven step by step from the GUI thread."""

    def __init__(self, viewer, follow=None, **lp_kw):
        from qtpy.QtWidgets import QCheckBox

        from behav3d.napari._live_preview import LivePreview
        from behav3d.napari._live_preview_reader import PreviewReader

        syn.qapp()
        self.viewer = viewer
        self.logs = []
        self.follow = follow if follow is not None else QCheckBox("Follow latest")
        self.follow.setChecked(True)
        self.lp = LivePreview(viewer, log=self.logs.append, follow=self.follow, **lp_kw)
        self.q = queue.Queue()
        self.reader = PreviewReader(on_frame=lambda b: self.q.put(("frame", b)),
                                    on_error=lambda e: self.q.put(("error", e)))

    def begin(self, start, clear=False):
        if clear:
            self.lp.clear_viewer()
        self.reader.begin(start)
        self.lp.begin_sample(start)

    def drain(self, until, timeout=5.0):
        """Hand queued bundles/errors to LivePreview until ``until(kind, item)`` is true."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            syn.pump()
            try:
                kind, item = self.q.get(timeout=0.01)
            except queue.Empty:
                continue
            if kind == "frame":
                self.lp.frame_ready(item)
            else:
                self.lp.preview_unavailable(item)
            syn.pump()
            if until(kind, item):
                return item
        raise AssertionError("nothing arrived in time")

    def done(self, data, t, cell_type=None):
        """The backend wrote frame t of every label array, then reports it done."""
        data.write(t)
        self.reader.post(data.sample, t)
        return self.drain(lambda k, b: k == "frame" and (b.sample, int(b.t)) == (data.sample, int(t))
                          and getattr(b, "cell_type", None) == cell_type)

    def close(self):
        from behav3d.napari import _preview_dims as pdims

        try:
            self.reader.close()
        finally:
            self.lp.close()
            pdims.disconnect_all_preview_dims_listeners(self.viewer)  # no registry entry outlives the test


class Data:
    """Stripe raw zarr + empty label zarrs of one sample; ``start`` is a real SampleStart."""

    def __init__(self, tmp, sample="s1", T=6, C=3, zyx=ZYX, order="TCZYX", cts=CTS, dead=False,
                 t_range=None, done=(), cell_type=None, ct_index=0, raw=None, label_root=None):
        tmp = Path(tmp)
        self.sample, self.cts = sample, list(cts)
        self.raw = raw if raw is not None else syn.write_stripe(tmp / f"{sample}.zarr", T=T, C=C, zyx=zyx,
                                                               order=order)
        root = Path(label_root or tmp)
        names = [cell_type] if cell_type else list(cts)
        self.labels = {}
        for ct in names:
            p = root / f"{sample}_{ct}_segments.zarr"
            self.labels[ct] = p if p.exists() else syn.write_label_zarr(p, T, zyx)
        if dead:
            self.labels["dead mask"] = syn.write_label_zarr(root / f"{sample}_mask_dead.zarr", T, zyx)
        for t in done:
            self.write(t)
        self.start = syn.make_start(sample, self.raw, order, t_range or (0, T - 1), self.labels, done,
                                    cell_type=cell_type, ct_index=ct_index, n_cell_types=2 if cell_type else 1)

    def write(self, t):
        for name, p in self.labels.items():
            syn.write_cube(p, t, 1 if name == "dead mask" else syn.cube_value(self.cts.index(name), t))


def _ramp_raw(path, T, base, C=3, zyx=(8, 8, 8)):
    """Raw (T, C, Z, Y, X): channel c ramps base + 1000c + t + (0 … 63) inside a frame."""
    import zarr

    arr = zarr.open_array(str(path), mode="w", shape=(T, C) + zyx, chunks=(1, C) + zyx, dtype="uint16")
    ramp = (np.arange(int(np.prod(zyx)), dtype=np.uint32).reshape(zyx) % 64).astype(np.uint16)
    for t in range(T):
        arr[t] = np.stack([base + 1000 * c + t + ramp for c in range(C)]).astype(np.uint16)
    return Path(path)


def _bundle(d, t):
    """A FrameBundle for frame t of ``d`` from a reader of its own (no LivePreview involved)."""
    from behav3d.napari._live_preview_reader import PreviewReader

    q = queue.Queue()
    reader = PreviewReader(on_frame=q.put)
    try:
        reader.begin(d.start)
        d.write(t)
        reader.post(d.sample, t)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            b = q.get(timeout=5)
            if int(b.t) == int(t):
                return b
        raise AssertionError("no bundle")
    finally:
        reader.close()


def _preview_layers(viewer, sample):
    return [l for l in viewer.layers if l.name.startswith(f"{sample} {syn.NDASH} ")]


def _frames(viewer, sample):
    ls = _preview_layers(viewer, sample)
    return {l.data.shape[0] for l in ls}  # shape only: computing the arrays would read frames


def _step(viewer):
    return int(viewer.dims.current_step[0])


def _qt_dims(viewer):
    from napari._qt.widgets.qt_dims import QtDims

    return QtDims(viewer.dims)


# ─────────────────────────────────────────────────────────────────────────────
# viewer_is_free, clear_viewer
# ─────────────────────────────────────────────────────────────────────────────
def test_viewer_is_free_only_preview_layers():
    from behav3d.napari._live_preview import PREVIEW_KEY, viewer_is_free

    viewer = _viewer()
    assert viewer_is_free(viewer)
    old = viewer.add_image(np.zeros((2, 4, 4)), name=NAME("old", "Ch0"))
    old.metadata[PREVIEW_KEY] = True
    assert viewer_is_free(viewer)
    viewer.add_image(np.zeros((2, 4, 4)), name="tracks")
    assert not viewer_is_free(viewer)


def test_clear_viewer_uses_the_safe_helpers(tmp_path, monkeypatch):
    from behav3d.napari import _live_preview as mod
    from behav3d.napari import _preview_dims as pdims

    viewer = _viewer()
    for i in range(3):
        viewer.add_image(np.zeros((2, 4, 4)), name=f"user {i}")
    calls = []
    monkeypatch.setattr(mod, "stop_dim_playback", lambda v: calls.append("stop"))
    other = []
    cb = lambda *_: other.append(1)  # noqa: E731  (another tab's preview listener)
    viewer.dims.events.current_step.connect(cb)
    pdims.register_preview_dims_listener(viewer, "other_tab", cb)
    rig = Rig(viewer)
    try:
        assert rig.lp.clear_viewer() == 3
        assert calls == ["stop"], "playback must be stopped before the clear"
        assert "other_tab" not in (pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)) or {})
        assert len(viewer.layers) == 0
        viewer.add_image(np.zeros((3, 4, 4)), name="x")
        viewer.dims.set_current_step(0, 2)
        assert other == [], "the other tab's listener must be disconnected"
        assert not [m for m in rig.logs if "removed" in m], rig.logs
        assert mod.cleared_message(3) == ("Live preview on: viewer cleared (3 layers). "
                                          "Untick 'Show live preview' to keep your layers.")
    finally:
        rig.close()


# ─────────────────────────────────────────────────────────────────────────────
# layers: names, values, metadata, display (R-5, R-6)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("order", ["TCZYX", "TZCYX"])
def test_first_frame_makes_raw_and_label_layers(tmp_path, order):
    from behav3d.napari._live_preview import PREVIEW_KEY

    viewer = _viewer()
    viewer.add_image(np.zeros((2, 4, 4)), name="old user layer")
    d = Data(tmp_path, order=order, t_range=(2, 5), dead=True)
    rig = Rig(viewer)
    try:
        rig.begin(d.start, clear=True)
        syn.pump(50)
        assert len(viewer.layers) == 0, "nothing before the first timepoint is done"
        t0 = time.monotonic()
        rig.done(d, 2)
        assert time.monotonic() - t0 < 2.0
        names = syn.layer_names(viewer)
        assert names == [NAME("s1", r) for r in ("Ch0", "Ch1", "Ch2", "tumor segments", "tcell segments",
                                                    "dead mask")], names
        for c in range(3):
            layer = viewer.layers[NAME("s1", f"Ch{c}")]
            data = np.asarray(layer.data)
            assert data.shape == (1,) + ZYX
            assert np.all(data == syn.stripe_value(c, 2)), f"channel {c}: {np.unique(data)}"
            assert layer.colormap.name == ("cyan", "yellow", "green")[c], "Visualization's palette"
            assert str(layer.blending) == "additive"
            # napari's own default range for a constant frame: (min(v, 0), max(v, 1))
            assert tuple(layer.contrast_limits) == (0.0, float(syn.stripe_value(c, 2)))
        for i, ct in enumerate(CTS):
            data = np.asarray(viewer.layers[NAME("s1", f"{ct} segments")].data)
            assert np.array_equal(data[0], syn.expected_label_frame(ZYX, syn.cube_value(i, 2)))
        assert viewer.layers[NAME("s1", "dead mask")].visible is False, "dead mask hidden"
        assert all(l.metadata.get(PREVIEW_KEY) for l in viewer.layers)
        assert tuple(viewer.dims.axis_labels) == ("t", "z", "y", "x")
        assert rig.logs == ["Live preview: s1"], rig.logs
    finally:
        rig.close()


def test_contrast_first_frame_min_max_and_saved_display(tmp_path):
    viewer = _viewer()
    raw = _ramp_raw(tmp_path / "s1.zarr", 4, base=100)
    d = Data(tmp_path, T=4, zyx=(8, 8, 8), raw=raw)
    saved = {"1": {"colormap": "red", "contrast_limits": [5, 50]}}
    rig = Rig(viewer, display_settings=lambda: saved)
    try:
        rig.begin(d.start)
        rig.done(d, 0)
        first = syn.read_frame(raw, 0)
        assert tuple(viewer.layers[NAME("s1", "Ch0")].contrast_limits) == (float(first[0].min()), float(first[0].max()))
        ch1 = viewer.layers[NAME("s1", "Ch1")]
        assert ch1.colormap.name == "red" and tuple(ch1.contrast_limits) == (5.0, 50.0), "saved display wins"
        assert viewer.layers[NAME("s1", "Ch2")].colormap.name == "green"
    finally:
        rig.close()


# ─────────────────────────────────────────────────────────────────────────────
# growing axis, overlay, read-only labels, final re-read (R-6, R-11)
# ─────────────────────────────────────────────────────────────────────────────
def test_axis_grows_to_the_unbroken_run_and_overlay_shows_real_t(tmp_path):
    viewer = _viewer()
    d = Data(tmp_path, T=8, t_range=(2, 7))
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        rig.done(d, 2)
        rig.done(d, 3)
        assert _frames(viewer, "s1") == {2}
        assert _step(viewer) == 1, "following: newest frame"
        assert rig.lp.overlay_text == "s1 \u00b7 t 3" == viewer.canvas.overlays.text.text
        assert viewer.canvas.overlays.text.visible
        for i, ct in enumerate(CTS):
            data = np.asarray(viewer.layers[NAME("s1", f"{ct} segments")].data)
            for k in range(2):
                assert np.array_equal(data[k], syn.expected_label_frame(ZYX, syn.cube_value(i, 2 + k)))
        for c in range(3):
            assert np.all(np.asarray(viewer.layers[NAME("s1", f"Ch{c}")].data)[1] == syn.stripe_value(c, 3))
        rig.follow.setChecked(False)
        viewer.dims.set_current_step(0, 0)
        assert viewer.canvas.overlays.text.text == "s1 \u00b7 t 2", "overlay follows the step (real t)"
        # out of order: 5 before 4 -> the axis waits for 4
        rig.done(d, 5)
        assert _frames(viewer, "s1") == {2}
        rig.done(d, 4)
        assert _frames(viewer, "s1") == {4}
        assert _step(viewer) == 0, "not following: the step stays where the user put it"
    finally:
        rig.close()


def test_labels_read_only_after_every_swap_editable_after_finish_and_reread(tmp_path):
    from behav3d.core.live_run import RunOutcome

    viewer = _viewer()
    d = Data(tmp_path, T=6, dead=True)
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        for t in range(6):
            rig.done(d, t)
            labels = [l for l in viewer.layers if not l.name.endswith(("Ch0", "Ch1", "Ch2"))]
            assert len(labels) == 3 and all(not l.editable for l in labels), f"editable after swap {t}"
        # e.g. the multicolor cleanup rewrote frames; frame 5 is the newest one, held in the
        # reader's cache, so only a re-read from disk can show the new values
        syn.write_cube(d.labels["tcell"], 5, 77)
        syn.write_cube(d.labels["tcell"], 0, 78)
        layer = viewer.layers[NAME("s1", "tcell segments")]
        rig.lp.finish(RunOutcome.STOPPED)
        syn.pump(20)
        data = viewer.layers[NAME("s1", "tcell segments")].data
        assert np.array_equal(np.asarray(data[5]), syn.expected_label_frame(ZYX, 77)), "final re-read from disk"
        assert np.array_equal(np.asarray(data[0]), syn.expected_label_frame(ZYX, 78))
        assert layer.editable and all(l.editable for l in viewer.layers if hasattr(l, "selected_label"))
        assert viewer.canvas.overlays.text.visible, "the overlay stays after the run"
        n = len(viewer.layers)
        d.write(5)
        rig.reader.post("s1", 5)
        syn.pump(100)
        while not rig.q.empty():
            rig.lp.frame_ready(rig.q.get()[1])
        assert len(viewer.layers) == n, "no more updates after finish"
    finally:
        rig.close()


@pytest.mark.parametrize("case", ["following", "browsing", "next_sample_following", "next_sample_not_following"])
def test_finish_shows_the_done_frames_the_reader_had_not_handed_on(tmp_path, monkeypatch, case):
    """T9-fix: the run ends before the reader handed on its last done timepoints. With the
    reader's ``final_bundles()`` every done timepoint of the sample on screen is shown, its
    labels are swapped once (the R-11 re-read), and the view follows only when Follow latest is
    on. A next sample is shown only when nothing is on screen or Follow latest is on (D14)."""
    from behav3d.core.live_run import RunOutcome
    from behav3d.napari import _live_preview_reader as rmod

    viewer = _viewer()
    d1 = Data(tmp_path, "s1", T=6)
    d3 = Data(tmp_path, "s3", T=6)
    rig = Rig(viewer)
    try:
        rig.begin(d1.start)
        for t in range(3):
            rig.done(d1, t)
        if case == "browsing":
            rig.follow.setChecked(False)
            viewer.dims.set_current_step(0, 1)
        if case.startswith("next_sample"):
            rig.follow.setChecked(case == "next_sample_following")
            rig.begin(d3.start)
            undrained, n_done = d3, 2
        else:
            undrained, n_done = d1, 6
        for t in range(3 if undrained is d1 else 0, n_done):  # done, never handed to LivePreview
            undrained.write(t)
            rig.reader.post(undrained.sample, t)
        reads = []
        orig = rmod.label_stack_from_disk
        monkeypatch.setattr(rmod, "label_stack_from_disk", lambda *a: reads.append(a) or orig(*a))
        swaps = []
        final = rig.reader.final_bundles()
        before = set(map(id, viewer.layers))
        for layer in viewer.layers:
            layer.events.data.connect(lambda e, n=layer.name: swaps.append(n))
        rig.lp.finish(RunOutcome.DONE, final)
        syn.pump(20)
        if case == "next_sample_not_following":
            assert _frames(viewer, "s1") == {3} and not _preview_layers(viewer, "s3"), "s1 stays on screen"
            return
        shown, n = ("s3", 2) if case == "next_sample_following" else ("s1", 6)
        assert _frames(viewer, shown) == {n}, "every done timepoint is shown"
        assert not [l for l in viewer.layers if not l.name.startswith(shown)], "only the shown sample"
        assert _step(viewer) == (1 if case == "browsing" else n - 1)
        for i, ct in enumerate(CTS):
            layer = viewer.layers[NAME(shown, f"{ct} segments")]
            assert np.array_equal(np.asarray(layer.data[n - 1]), syn.expected_label_frame(ZYX, syn.cube_value(i, n - 1)))
            assert layer.editable
        assert sorted(a[1:] for a in reads) == [(0, n - 1)] * 2, "labels re-read from disk once"
        if case in ("following", "browsing"):
            assert set(map(id, viewer.layers)) == before
            for ct in CTS:
                assert swaps.count(NAME("s1", f"{ct} segments")) == 1, "one label swap per layer"
        assert rig.lp.overlay_text == f"{shown} \u00b7 t {_step(viewer)}"
    finally:
        rig.close()


def test_final_reread_failure_logs_once_and_keeps_layers(tmp_path):
    import shutil

    from behav3d.core.live_run import RunOutcome

    viewer = _viewer()
    d = Data(tmp_path, T=3, cts=("tcell",))
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        rig.done(d, 0)
        layer = viewer.layers[NAME("s1", "tcell segments")]
        before = layer.data
        shutil.rmtree(d.labels["tcell"])
        rig.lp.finish(RunOutcome.FAILED)
        lines = [m for m in rig.logs if "could not be re-read" in m]
        assert len(lines) == 1, rig.logs
        assert layer.data is before and layer.editable
    finally:
        rig.close()


def test_overlay_listener_registered_reregistered_and_gone_with_the_layers(tmp_path):
    from behav3d.core.live_run import RunOutcome
    from behav3d.napari import _preview_dims as pdims

    viewer = _viewer()
    d = Data(tmp_path, T=6)
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        rig.done(d, 0)
        assert pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)), "overlay listener registered with _preview_dims"
        pdims.disconnect_all_preview_dims_listeners(viewer)  # another tab cuts every preview listener
        rig.done(d, 1)
        assert pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)), "re-registered on the next update"
        rig.follow.setChecked(False)
        viewer.dims.set_current_step(0, 0)
        assert viewer.canvas.overlays.text.text == "s1 \u00b7 t 0"
        rig.lp.finish(RunOutcome.DONE)
        rig.lp.close()
        viewer.dims.set_current_step(0, 1)
        assert viewer.canvas.overlays.text.text == "s1 \u00b7 t 1", "viewer.final: the overlay keeps up"
        # Visualization's Load: stop playback, cut listeners, clear -> hidden, no listener left
        pdims.disconnect_all_preview_dims_listeners(viewer)
        pdims.clear_viewer_layers(viewer)
        assert not viewer.canvas.overlays.text.visible
        assert not pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer))
    finally:
        rig.close()


def test_overlay_hidden_when_the_user_removes_every_preview_layer(tmp_path):
    from behav3d.napari import _preview_dims as pdims

    viewer = _viewer()
    d = Data(tmp_path, T=4)
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        rig.done(d, 0)
        viewer.add_image(np.zeros((2, 4, 4)), name="note")
        for layer in _preview_layers(viewer, "s1"):
            viewer.layers.remove(layer)
        syn.pump(20)
        assert not viewer.canvas.overlays.text.visible
        assert not pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)), "the overlay listener leaves with the layers"
        rig.done(d, 1)
        assert _preview_layers(viewer, "s1") == [], "deleted layers are not re-added for this sample"
        assert syn.layer_names(viewer) == ["note"]
    finally:
        rig.close()


def test_selected_layer_is_visible_ch0_and_the_users_pick_stays(tmp_path):
    """X21 (mockups M13–M16): the preview selects the sample's visible Ch0, not the hidden dead
    mask napari selects as the layer added last. A layer the user picks stays selected while the
    same sample is shown, also when a label layer whose zarr appeared later is added; the next
    sample's layers select its Ch0 again."""
    import shutil

    viewer = _viewer()
    d1 = Data(tmp_path, "s1", T=6, dead=True)
    d2 = Data(tmp_path, "s2", T=6, dead=True)
    dead_path = d1.labels.pop("dead mask")
    shutil.rmtree(dead_path)  # s1's dead-mask zarr appears only after the first frame
    rig = Rig(viewer)
    sel = viewer.layers.selection
    try:
        rig.begin(d1.start, clear=True)
        rig.done(d1, 0)
        assert sel.active is viewer.layers[NAME("s1", "Ch0")], [l.name for l in sel]
        assert sel.active.visible
        picked = viewer.layers[NAME("s1", "tcell segments")]
        sel.active = picked  # the user's pick
        rig.done(d1, 1)
        assert sel.active is picked and set(sel) == {picked}, "an ordinary frame keeps the user's pick"
        syn.write_label_zarr(dead_path, 6, ZYX)
        d1.labels["dead mask"] = dead_path
        rig.done(d1, 2)
        assert NAME("s1", "dead mask") in syn.layer_names(viewer), "the late dead mask was added"
        assert sel.active is picked and set(sel) == {picked}, "an added late layer keeps the user's pick"
        rig.begin(d2.start)
        rig.done(d2, 0)
        assert sel.active is viewer.layers[NAME("s2", "Ch0")], [l.name for l in sel]
        assert viewer.layers[NAME("s2", "dead mask")].visible is False
    finally:
        rig.close()


# ─────────────────────────────────────────────────────────────────────────────
# Follow latest (R-7)
# ─────────────────────────────────────────────────────────────────────────────
def test_follow_latest_user_changes_untick_preview_changes_do_not(tmp_path):
    from behav3d.napari import _preview_dims as pdims

    viewer = _viewer()
    qd = _qt_dims(viewer)
    d1 = Data(tmp_path, "s1", T=8)
    d2 = Data(tmp_path, "s2", T=8)
    rig = Rig(viewer)
    unticks = []
    rig.follow.toggled.connect(lambda v: unticks.append(v) if not v else None)
    try:
        rig.begin(d1.start, clear=True)
        for t in range(3):
            rig.done(d1, t)
        assert _step(viewer) == 2 and unticks == [], "preview changes never untick"
        qd.slider_widgets[0].slider.setValue(0)  # the user drags the time slider
        syn.pump(20)
        assert not rig.follow.isChecked()
        rig.done(d1, 3)
        assert _step(viewer) == 0, "not following: the view stays"
        qd.slider_widgets[1].slider.setValue(3)  # Z
        assert not rig.follow.isChecked()
        rig.follow.setChecked(True)
        assert _step(viewer) == 3, "ticking jumps to the newest frame"
        qd.slider_widgets[1].slider.setValue(1)
        assert rig.follow.isChecked(), "another axis never unticks"
        # follow detection is not in the _preview_dims registry: another tab can't cut it
        owners = pdims._ACTIVE_PREVIEW_DIMS.get(id(viewer)) or {}
        assert rig.lp._on_dims_step not in owners.values()
        pdims.disconnect_all_preview_dims_listeners(viewer)
        unticks.clear()
        for t in range(4, 8):
            rig.done(d1, t)
        rig.begin(d2.start)
        for t in range(8):
            rig.done(d2, t)
        assert unticks == [] and _step(viewer) == 7 and _frames(viewer, "s2") == {8}
        qd.slider_widgets[0].slider.setValue(2)
        syn.pump(20)
        assert not rig.follow.isChecked(), "detection survives disconnect_all_preview_dims_listeners"
    finally:
        rig.close()
        qd.deleteLater()


def test_play_button_unticks_follow(tmp_path):
    viewer = _viewer()
    qd = _qt_dims(viewer)
    d = Data(tmp_path, T=6)
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        for t in range(4):
            rig.done(d, t)
        assert rig.follow.isChecked()
        qd.play(axis=0, fps=20)
        syn.pump(300)
        qd.stop()
        syn.pump(50)
        assert not rig.follow.isChecked(), "playing the time axis is a user change"
    finally:
        rig.close()
        qd.deleteLater()


# ─────────────────────────────────────────────────────────────────────────────
# next sample (R-8, D14)
# ─────────────────────────────────────────────────────────────────────────────
def test_next_sample_following_keeps_old_until_first_frame_and_carries_style(tmp_path):
    viewer = _viewer()
    raws = {s: _ramp_raw(tmp_path / f"{s}.zarr", 6, base) for s, base in (("s1", 100), ("s3", 300))}
    d1 = Data(tmp_path, "s1", T=6, zyx=(8, 8, 8), raw=raws["s1"])
    d3 = Data(tmp_path, "s3", T=6, zyx=(8, 8, 8), raw=raws["s3"])
    inserted = []
    viewer.layers.events.inserted.connect(lambda e: inserted.append(e.value.name))
    hints = []
    rig = Rig(viewer, on_follow_hint=hints.append)
    try:
        rig.begin(d1.start, clear=True)
        for t in range(3):
            rig.done(d1, t)
        viewer.add_points(np.zeros((1, 4)), name="note")  # the user's own layer
        viewer.layers[NAME("s1", "tcell segments")].visible = False
        viewer.layers[NAME("s1", "Ch1")].opacity = 0.4
        viewer.layers[NAME("s1", "Ch0")].colormap = "magenta"
        viewer.layers[NAME("s1", "Ch0")].contrast_limits = (120, 150)
        viewer.dims.set_current_step(1, 6)
        rig.begin(d3.start)  # s2 is skipped by the plan: the backend never begins it
        syn.pump(50)
        assert _preview_layers(viewer, "s1") and not _preview_layers(viewer, "s3"), "s1 stays until s3 has a frame"
        assert hints == [], "following: no hint"
        rig.done(d3, 0)
        assert not _preview_layers(viewer, "s1")
        assert "note" in syn.layer_names(viewer)
        assert viewer.layers[NAME("s3", "tcell segments")].visible is False
        assert viewer.layers[NAME("s3", "tumor segments")].visible is True
        assert abs(viewer.layers[NAME("s3", "Ch1")].opacity - 0.4) < 1e-6
        assert viewer.layers[NAME("s3", "Ch0")].colormap.name == "magenta"
        assert tuple(viewer.layers[NAME("s3", "Ch0")].contrast_limits) == (120.0, 150.0)
        first = syn.read_frame(raws["s3"], 0)[2]
        assert tuple(viewer.layers[NAME("s3", "Ch2")].contrast_limits) == (float(first.min()), float(first.max())), \
            "an untouched channel gets its own first-frame range"
        assert int(viewer.dims.current_step[1]) == 6, "Z step carried"
        assert _step(viewer) == 0
        assert rig.logs == ["Live preview: s1", "Live preview: s3"], rig.logs
        assert not any(n.startswith("s2 ") for n in inserted)
    finally:
        rig.close()


def test_next_sample_not_following_stays_hint_and_tick_switches(tmp_path):
    viewer = _viewer()
    d1 = Data(tmp_path, "s1", T=6)
    d3 = Data(tmp_path, "s3", T=6)
    hints = []
    rig = Rig(viewer, on_follow_hint=hints.append)
    try:
        rig.begin(d1.start)
        for t in range(3):
            rig.done(d1, t)
        rig.follow.setChecked(False)
        rig.begin(d3.start)
        assert hints == ["s3"], "the checkbox names the running sample"
        rig.done(d3, 0)
        rig.done(d3, 1)
        assert _preview_layers(viewer, "s1") and not _preview_layers(viewer, "s3"), "not following: s1 stays"
        rig.follow.setChecked(True)
        assert not _preview_layers(viewer, "s1") and _frames(viewer, "s3") == {2}, "tick switches at once"
        assert _step(viewer) == 1
        assert hints == ["s3", None]
    finally:
        rig.close()


def test_cellpose_sam_passes_share_raw_layers(tmp_path):
    viewer = _viewer()
    d_t = Data(tmp_path, "s1", T=6, cell_type="tcell", ct_index=0)
    d_u = Data(tmp_path, "s1", T=6, cell_type="tumor", ct_index=1, raw=d_t.raw)
    rig = Rig(viewer)
    try:
        rig.begin(d_t.start, clear=True)
        for t in range(3):
            rig.done(d_t, t, cell_type="tcell")
        names = sorted(syn.layer_names(viewer))
        assert names == sorted([NAME("s1", f"Ch{c}") for c in range(3)] + [NAME("s1", "tcell segments")]), names
        assert rig.lp.overlay_text == "s1 \u00b7 tcell \u00b7 t 2"
        assert rig.logs == ["Live preview: s1 (tcell)"]
        ch0 = viewer.layers[NAME("s1", "Ch0")]
        rig.begin(d_u.start)
        rig.done(d_u, 0, cell_type="tumor")
        segs = [n for n in syn.layer_names(viewer) if n.endswith("segments")]
        assert segs == [NAME("s1", "tumor segments")], segs
        assert viewer.layers[NAME("s1", "Ch0")] is ch0, "same sample: the raw layers stay"
        assert _frames(viewer, "s1") == {1}
        assert rig.lp.overlay_text == "s1 \u00b7 tumor \u00b7 t 0"
    finally:
        rig.close()


def test_resumed_sample_shows_done_frames_at_start(tmp_path):
    viewer = _viewer()
    d = Data(tmp_path, T=8, done=(0, 1, 2))
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        rig.drain(lambda k, b: k == "frame")
        assert _frames(viewer, "s1") == {3} and _step(viewer) == 2
    finally:
        rig.close()


# ─────────────────────────────────────────────────────────────────────────────
# deleted layers, preview unavailable, viewer closed, threads (R-19, R-23)
# ─────────────────────────────────────────────────────────────────────────────
def test_deleted_layer_not_readded_one_log_line_back_with_next_sample(tmp_path):
    viewer = _viewer()
    d1 = Data(tmp_path, "s1", T=6)
    d2 = Data(tmp_path, "s2", T=6)
    rig = Rig(viewer)
    try:
        rig.begin(d1.start)
        rig.done(d1, 0)
        viewer.layers.remove(NAME("s1", "tumor segments"))
        syn.pump(20)
        for t in (1, 2):
            rig.done(d1, t)
        assert NAME("s1", "tumor segments") not in syn.layer_names(viewer)
        assert _frames(viewer, "s1") == {3}
        lines = [m for m in rig.logs if m.endswith("removed; it comes back with the next sample")]
        assert lines == [f"{NAME('s1', 'tumor segments')} removed; it comes back with the next sample"]
        rig.begin(d2.start)
        rig.done(d2, 0)
        assert NAME("s2", "tumor segments") in syn.layer_names(viewer)
    finally:
        rig.close()


def test_preview_unavailable_from_the_reader_then_next_sample_tries_again(tmp_path):
    viewer = _viewer()
    unavailable = []
    rig = Rig(viewer, on_unavailable=unavailable.append)
    rig.follow.setToolTip("Keep the view on the newest timepoint.")
    d_bad = Data(tmp_path, "s1", T=4, raw=tmp_path / "missing" / "s1_unreadable.zarr")
    d2 = Data(tmp_path, "s2", T=4)
    try:
        rig.begin(d_bad.start, clear=True)
        for t in range(4):
            d_bad.write(t)
            rig.reader.post("s1", t)
        rig.drain(lambda k, e: k == "error")
        syn.pump(100)
        while not rig.q.empty():
            kind, item = rig.q.get()
            (rig.lp.frame_ready if kind == "frame" else rig.lp.preview_unavailable)(item)
        lines = [m for m in rig.logs if m.startswith("Live preview unavailable for s1")]
        assert len(lines) == 1 and "s1_unreadable.zarr" in lines[0] and "missing" not in lines[0], rig.logs
        assert unavailable == ["s1"]
        assert not rig.follow.isEnabled() and rig.follow.toolTip() == "No preview for s1 (see log)"
        assert len(viewer.layers) == 0
        rig.begin(d2.start)
        assert rig.follow.isEnabled() and rig.follow.toolTip() == "Keep the view on the newest timepoint."
        rig.done(d2, 0)
        assert _frames(viewer, "s2") == {1}
    finally:
        rig.close()


def test_update_error_makes_the_sample_unavailable_and_adds_nothing(tmp_path):
    import dask.array as da

    viewer = _viewer()
    d = Data(tmp_path, T=4)
    unavailable = []
    rig = Rig(viewer, on_unavailable=unavailable.append)
    try:
        from dataclasses import replace

        b = _bundle(d, 0)
        bad = replace(b, label_layers={"tcell": da.zeros((1,) + ZYX, dtype=np.float32)})  # Labels refuse floats
        rig.lp.begin_sample(d.start)
        rig.lp.frame_ready(bad)
        assert len(viewer.layers) == 0, "a half-made sample is removed again"
        lines = [m for m in rig.logs if m.startswith("Live preview unavailable for s1")]
        assert len(lines) == 1 and "s1.zarr" in lines[0], rig.logs
        assert unavailable == ["s1"] and not rig.follow.isEnabled()
        rig.lp.frame_ready(b)
        assert len(viewer.layers) == 0, "no preview for this sample any more"
    finally:
        rig.close()


def test_frame_ready_off_the_gui_thread_never_touches_the_viewer(tmp_path):
    viewer = _viewer()
    d = Data(tmp_path, T=4)
    rig = Rig(viewer)
    try:
        b = _bundle(d, 0)
        rig.lp.begin_sample(d.start)
        seen = []

        def worker():
            rig.lp.frame_ready(b)
            seen.append(len(viewer.layers))

        th = threading.Thread(target=worker)
        th.start()
        th.join(5)
        assert seen == [0], "no layer may be added from a worker thread"
    finally:
        rig.close()


class _Window:
    def __init__(self):
        self._qt_window = object()


_WINDOWS = {}


def _closable_viewer():
    """A ViewerModel with napari.Viewer's ``window`` and ``close()`` (layers cleared first, then
    the Qt window deleted), for the "viewer closed" case without OpenGL."""
    from napari.components import ViewerModel

    class ClosableViewer(ViewerModel):
        @property
        def window(self):
            return _WINDOWS[id(self)]

        def close(self):
            self.layers.clear()
            del _WINDOWS[id(self)]._qt_window

    syn.qapp()
    v = ClosableViewer()
    _WINDOWS[id(v)] = _Window()
    return v


def test_safe_after_the_viewer_closed(tmp_path):
    from behav3d.core.live_run import RunOutcome

    viewer = _closable_viewer()
    d = Data(tmp_path, T=6)
    rig = Rig(viewer)
    errors = []
    old = threading.excepthook
    threading.excepthook = lambda a: errors.append(a)
    try:
        rig.begin(d.start)
        for t in range(2):
            rig.done(d, t)
        n_logs = len(rig.logs)
        viewer.close()
        syn.pump(50)
        for t in range(2, 4):
            d.write(t)
            rig.reader.post("s1", t)
        syn.pump(200)
        while not rig.q.empty():
            rig.lp.frame_ready(rig.q.get()[1])
        rig.lp.begin_sample(Data(tmp_path, "s2", T=6).start)
        rig.lp.finish(RunOutcome.DONE)
        syn.pump(50)
        assert len(viewer.layers) == 0
        assert rig.logs[n_logs:] == [], f"logged after close: {rig.logs[n_logs:]}"
        assert errors == []
    finally:
        threading.excepthook = old
        rig.close()
        _WINDOWS.pop(id(viewer), None)


def test_close_without_finish_leaves_labels_editable_and_follow_as_found(tmp_path):
    viewer = _viewer()
    d = Data(tmp_path, T=4, raw=tmp_path / "nope.zarr", cts=("tcell",))
    rig = Rig(viewer)
    rig.follow.setToolTip("tip")
    try:
        rig.begin(d.start)
        rig.drain(lambda k, e: k == "error")
        assert not rig.follow.isEnabled()
    finally:
        rig.close()
    assert rig.follow.isEnabled() and rig.follow.toolTip() == "tip"
    viewer2 = _viewer()
    d2 = Data(tmp_path / "b", T=4, cts=("tcell",))
    rig2 = Rig(viewer2)
    try:
        rig2.begin(d2.start)
        rig2.done(d2, 0)
    finally:
        rig2.close()
    assert viewer2.layers[NAME("s1", "tcell segments")].editable


# ─────────────────────────────────────────────────────────────────────────────
# reads and GUI time per update (R-9, R-13; K-9/K-13a measure them with the full session)
# ─────────────────────────────────────────────────────────────────────────────
def test_browsing_rereads_nothing_of_the_frame_on_screen(tmp_path):
    viewer = _viewer()
    d = Data(tmp_path, T=8)
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        for t in range(3):
            rig.done(d, t)
        rig.follow.setChecked(False)  # the user holds the view at t=2
        syn.pump(50)
        with syn.ReadCounter() as rc:
            for t in range(3, 8):
                rig.done(d, t)
            syn.pump(50)
            raw_reads = rc.frames(d.raw)
            label_reads = sum(rc.frames(p)[2] for p in d.labels.values())
        assert _step(viewer) == 2 and _frames(viewer, "s1") == {8}
        assert raw_reads[2] == 0 and label_reads == 0, "the frame on screen is never read again"
        assert all(n == 1 for n in raw_reads.values()), f"each new frame read once: {dict(raw_reads)}"
    finally:
        rig.close()



def test_gui_time_per_update(tmp_path):
    viewer = _viewer()
    zyx = (20, 256, 256)
    d1 = Data(tmp_path, "s1", T=10, zyx=zyx)
    d2 = Data(tmp_path, "s2", T=10, zyx=zyx)
    rig = Rig(viewer)
    seconds = []
    orig = rig.lp.frame_ready

    def timed(b):
        t0 = time.perf_counter()
        orig(b)
        seconds.append(time.perf_counter() - t0)

    rig.lp.frame_ready = timed
    # Late in the full suite the heap holds ~2 M objects, many of them earlier tests'
    # garbage; an automatic full collection then takes ~350-400 ms and can land inside one
    # timed update. Collect it here so the budget measures the preview update only.
    gc.collect()
    try:
        for d in (d1, d2):
            rig.begin(d.start, clear=d is d1)
            for t in range(10):
                rig.done(d, t)
        assert _frames(viewer, "s2") == {10}
        assert max(seconds) <= 0.100, f"slowest update {max(seconds) * 1000:.0f} ms"
    finally:
        rig.close()


# ─────────────────────────────────────────────────────────────────────────────
# F1: preview slicing and the backend's frame reads (K-14 apoc failure)
# ─────────────────────────────────────────────────────────────────────────────
def test_preview_slicing_does_not_lend_napari_dask_cache_to_a_backend_thread(tmp_path):
    """F1 (K-14): napari slices a dask layer inside ``layer.dask_optimized_slicing()``, and with
    its default ``cache=True`` that puts napari's opportunistic dask ``Cache`` into dask's
    process-wide ``Callback.active``; a backend thread computing a dask array at that moment (APOC
    and ConvPaint read each raw frame with ``np.asarray(dask_img[t])`` on a prefetch thread) took
    the cache's callbacks over and failed with a KeyError. Since F7 the preview layers are not
    dask arrays at all, so slicing them runs no dask callback. The interleaving is forced with
    events: the backend's frame read must succeed and ``Callback.active`` stays unchanged."""
    import dask.array as da
    from dask.callbacks import Callback
    from dask.highlevelgraph import HighLevelGraph

    viewer = _viewer()
    d = Data(tmp_path, T=4)
    rig = Rig(viewer)
    saved_active = set(Callback.active)
    inside, release = threading.Event(), threading.Event()
    result = {}
    active_during = []

    def backend_task():  # the backend's frame read, held inside its dask task
        inside.set()
        release.wait(5)
        return np.ones((1, 4), dtype=np.uint16)

    name = "f1-backend-frame"
    frame = da.Array(HighLevelGraph.from_collections(name, {(name, 0, 0): (backend_task,)}, dependencies=()),
                     name, ((1,), (4,)), dtype=np.uint16)

    def backend():
        try:
            result["value"] = np.asarray(frame)
        except Exception as exc:  # noqa: BLE001 - the failure under test
            result["error"] = exc

    worker = threading.Thread(target=backend, name="f1-backend-prefetch")
    try:
        rig.begin(d.start)
        for t in range(2):
            rig.done(d, t)
        layers = _preview_layers(viewer, "s1")
        assert layers and not any(hasattr(lyr.data, "__dask_graph__") for lyr in layers), \
            [type(lyr.data).__name__ for lyr in layers]
        layer = viewer.layers[NAME("s1", "Ch0")]
        with layer.dask_optimized_slicing():  # napari slicing a preview layer on the GUI thread …
            worker.start()  # … while the backend starts reading its next frame
            assert inside.wait(5), "the backend's frame read did not start"
            active_during.append(set(Callback.active))
        for lyr in layers:
            lyr.refresh()  # the next preview update slices every layer again
            active_during.append(set(Callback.active))
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        assert "error" not in result, f"the backend's frame read failed: {result['error']!r}"
        assert np.array_equal(result["value"], np.ones((1, 4), dtype=np.uint16))
        assert all(a == saved_active for a in active_during), "slicing a preview layer added a dask callback"
    finally:
        release.set()
        Callback.active = saved_active  # a taken-over callback set must not leak into other tests
        rig.close()


# ─────────────────────────────────────────────────────────────────────────────
# F7: one slice per layer per update; never the whole stack
# ─────────────────────────────────────────────────────────────────────────────
def _count_frames(monkeypatch):
    """Records every frame a preview array computes, and every whole-stack ``__array__``."""
    from behav3d.napari import _live_preview_reader as rmod

    seen = {"frames": [], "whole": []}
    orig_frame, orig_array = rmod._FrameStack._frame, rmod._FrameStack.__array__

    def frame(self, i):
        seen["frames"].append((id(self), self.shape, int(i)))
        return orig_frame(self, i)

    def whole(self, *a, **k):
        seen["whole"].append(self.shape)
        return orig_array(self, *a, **k)

    monkeypatch.setattr(rmod._FrameStack, "_frame", frame)
    monkeypatch.setattr(rmod._FrameStack, "__array__", whole)
    return seen


@pytest.mark.parametrize("follow", [True, False])
def test_update_slices_each_layer_once_and_never_the_whole_stack(tmp_path, monkeypatch, follow):
    """F7 (R-13 under a GIL-busy backend, R-9 memory): an ordinary update (the time axis grows by
    one frame) makes napari compute one frame per visible preview layer, the one on screen: the
    array swap does not slice the new array at the old step before the step moves (following),
    and without following the layer is sliced once at the step it stays on. No update computes a
    whole stack (``__array__``), so napari's contrast-range or thumbnail code never loads every
    frame. The time axis still grows and, while following, the step is on the newest frame."""
    viewer = _viewer()
    d = Data(tmp_path, T=6)
    rig = Rig(viewer)
    try:
        rig.begin(d.start)
        rig.done(d, 0)  # creates the layers (exempt)
        rig.done(d, 1)
        rig.follow.setChecked(follow)
        visible = [l for l in _preview_layers(viewer, "s1") if l.visible]
        assert len(visible) == 5, [l.name for l in visible]  # Ch0-2, tumor, tcell
        seen = _count_frames(monkeypatch)
        for t in range(2, 5):
            seen["frames"].clear()
            rig.done(d, t)
            assert _frames(viewer, "s1") == {t + 1}, "the time axis grows"
            want = t if follow else 1
            assert _step(viewer) == want
            per_layer = {}
            for _id, shape, i in seen["frames"]:
                per_layer[_id] = per_layer.get(_id, []) + [i]
            assert len(seen["frames"]) == len(visible), f"update t={t}: frames computed {seen['frames']}"
            assert all(v == [want] for v in per_layer.values()), per_layer
        assert not seen["whole"], f"a whole stack was computed: {seen['whole']}"
        # what napari shows is the frame on screen
        ch1 = viewer.layers[NAME("s1", "Ch1")]
        assert np.all(np.asarray(ch1._slice.image.raw) == syn.stripe_value(1, _step(viewer)))
    finally:
        rig.close()


def test_preview_layers_take_napari_contrast_reset_one_plane_at_a_time(tmp_path, monkeypatch):
    """R-9 memory (F7): napari's own whole-data code paths on a preview layer read frame by frame
    instead of materialising the stack: "reset contrast" on a large layer samples three planes
    (``calc_data_range``), and the full-volume histogram samples chunk by chunk (one frame per
    chunk)."""
    from behav3d.napari import _live_preview_reader as rmod
    from napari.layers.utils.layer_utils import calc_data_range

    calls = []
    blocks = [lambda t=t: (calls.append(t), np.full((1, 4, 2000, 2000), t, dtype=np.uint16))[1] for t in range(3)]
    stack = rmod._FrameStack(blocks, (4, 2000, 2000), np.uint16)  # 48 M elements: napari samples it
    assert stack.size > 1e7
    lo, hi = calc_data_range(stack)
    assert (lo, hi) == (0.0, 2.0) and sorted(set(calls)) == [0, 1, 2]  # one plane of 3 frames (max, min)
    from napari.components.histogram import HistogramModel

    assert HistogramModel._has_chunks(stack)
    sizes = HistogramModel._chunk_sizes(stack)
    assert sizes == [4 * 2000 * 2000] * 3
    calls.clear()
    chunk = HistogramModel._load_chunk(stack, 1)
    assert calls == [1] and chunk.size == 4 * 2000 * 2000 and np.all(chunk == 1)
