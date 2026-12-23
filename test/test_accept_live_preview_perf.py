"""Acceptance checks for the live preview's GUI budget (spec R-13).

K-13a (normal suite): 2 × (T=10, C=3, Z=20, 256×256), limits 50 ms per update / 150 ms event-loop
lateness. K-13b (``@pytest.mark.slow``, run with ``BEHAV3D_RUN_SLOW=1``): 3 × (T=20, C=3, Z=60,
1024×1024), limits 100 ms / 200 ms, plus Pixel Classifier on/off wall time.

Both build a ``LiveRunSession`` (interface 9) around the APOC page's ``run_controls`` and play the backend with ``StubDriver`` on a worker thread. The GUI time of an
update is the time spent in ``LivePreview.frame_ready`` / ``begin_sample`` (wrapped at class level);
the event loop is probed by a 50 ms ``QTimer``. The viewer is a hidden ``napari.Viewer`` when OpenGL
is available (run with ``QT_QPA_PLATFORM=cocoa`` on macOS, as the final checkpoint should for K-13b)
and a ``ViewerModel`` on the offscreen test platform (then vispy's drawing is not in the GUI time).
New modules are imported inside each test.
"""
import time
from pathlib import Path

import pytest

import _live_preview_synth as syn


class _GuiClock:
    """Wraps LivePreview's GUI-thread entry points and measures every call."""

    NAMES = ("frame_ready", "begin_sample")

    def __init__(self, monkeypatch):
        from behav3d.napari._live_preview import LivePreview

        self.seconds = []
        for name in self.NAMES:
            orig = getattr(LivePreview, name)

            def wrapped(self_, *a, _orig=orig, **k):
                t0 = time.perf_counter()
                try:
                    return _orig(self_, *a, **k)
                finally:
                    self.seconds.append(time.perf_counter() - t0)

            monkeypatch.setattr(LivePreview, name, wrapped)


class _LoopProbe:
    """A 50 ms QTimer; records how late each tick came."""

    def __init__(self, interval_ms=50):
        from qtpy.QtCore import QTimer

        self.interval = interval_ms / 1000.0
        self.late = []
        self._last = None
        self.timer = QTimer()
        self.timer.setInterval(interval_ms)
        self.timer.timeout.connect(self._tick)

    def _tick(self):
        now = time.perf_counter()
        if self._last is not None:
            self.late.append(max(0.0, now - self._last - self.interval))
        self._last = now

    def start(self):
        self._last = time.perf_counter()
        self.timer.start()

    def stop(self):
        self.timer.stop()


def _setup(tmp_path, monkeypatch, samples, T, zyx):
    syn.qapp()
    syn.guard_modals(monkeypatch)
    loader = syn.project(tmp_path, samples=samples, T=T, C=3, zyx=zyx)
    viewer = syn.make_viewer(full=True)  # a real window when OpenGL is available (see module doc)
    tab = syn.seg_tab(monkeypatch, loader, viewer)
    page = syn.ready_page(tab, "apoc")
    return loader, viewer, tab, page


def _session_start(page, tab, viewer, loader, logs, cts=("tumor", "tcell")):
    from behav3d.core.run_plan import RunPlan, scan_segmentation_items

    session = syn.make_session(page, tab, viewer, logs=logs)
    items = scan_segmentation_items(loader.metadata, loader.output_dir, cts)
    plan = session.prepare(RunPlan.custom(items, {}), metadata=loader.metadata, out_dir=loader.output_dir,
                           cell_types=list(cts))
    assert plan is not None
    session.start()
    return session


def _raw(loader, s):
    return Path(loader.output_dir) / "images" / s / f"{s}.zarr"


def _step(viewer):
    return int(viewer.dims.current_step[0])


def _shows(viewer, sample, t):
    lname = syn.preview_name(sample, "Ch0")
    return lname in syn.layer_names(viewer) and _step(viewer) == t


def _play(tmp_path, monkeypatch, samples, T, zyx, update_limit, late_limit, browse_extra, gap_ms):
    from behav3d.napari._live_preview import LivePreview  # noqa: F401  (import first: red = one failure)
    from behav3d.napari._seg_live_run import LiveRunSession  # noqa: F401

    loader, viewer, tab, page = _setup(tmp_path, monkeypatch, samples, T, zyx)
    clock = _GuiClock(monkeypatch)
    probe = _LoopProbe(50)
    logs = []
    drv = None
    done_hooks = []
    try:
        session = _session_start(page, tab, viewer, loader, logs)
        drv = syn.StubDriver(session.events, ["tumor", "tcell"], zyx=zyx)
        follow = page.run_controls.follow_box
        probe.start()

        def done(s, t):
            n0 = len(drv.hook_seconds)
            drv.done(s, t)
            done_hooks.extend(drv.hook_seconds[n0:])
            syn.pump(gap_ms)

        browse_sample = samples[1]
        for i, s in enumerate(samples):
            st = drv.prepare_sample(loader.output_dir, s, _raw(loader, s), T, index=i, n_samples=len(samples))
            drv.start(st)
            if s != browse_sample:
                for t in range(T):
                    done(s, t)
            else:
                for t in range(3):
                    done(s, t)
                syn.wait_until(lambda: _shows(viewer, s, 2), 10, f"{s} t 2 on screen")
                # the user browses: holds the step at t=2 while more timepoints finish
                follow.setChecked(False)
                viewer.dims.set_current_step(0, 2)
                syn.pump(300)  # on-screen slot loaded
                with syn.ReadCounter() as rc:
                    clock_n0 = len(clock.seconds)
                    for t in range(3, 3 + browse_extra):
                        done(s, t)
                    syn.pump(300)
                    assert _step(viewer) == 2, "the held step must stay at t=2"
                    reads_raw = rc.frames(_raw(loader, s))[2]
                    reads_lbl = sum(rc.frames(p)[2] for p in st.label_paths.values())
                assert reads_raw == 0, f"raw frame 2 re-read {reads_raw}x while browsing"
                assert reads_lbl == 0, f"label frame 2 re-read {reads_lbl}x while browsing"
                browse = clock.seconds[clock_n0:]
                assert browse and max(browse) <= update_limit, \
                    f"browsing: GUI update {max(browse or [0]) * 1000:.0f} ms > {update_limit * 1000:.0f} ms"
                follow.setChecked(True)
                for t in range(3 + browse_extra, T):
                    done(s, t)
            drv.finish(s)
            syn.pump(gap_ms)
        syn.pump(300)
        probe.stop()
        session.finish(None)
        assert clock.seconds, "no preview updates were measured"
        worst = max(clock.seconds)
        assert worst <= update_limit, f"GUI update {worst * 1000:.0f} ms > {update_limit * 1000:.0f} ms"
        assert probe.late, "the event-loop probe never ran"
        assert max(probe.late) <= late_limit, \
            f"event loop late {max(probe.late) * 1000:.0f} ms > {late_limit * 1000:.0f} ms"
        assert done_hooks and max(done_hooks) <= 0.005, \
            f"timepoint_done hook took {max(done_hooks or [0]) * 1000:.1f} ms > 5 ms (reader blocks the backend)"
    finally:
        probe.stop()
        if drv is not None:
            drv.close()
        syn.close_viewer(viewer)


def test_k13a_fast_budget(tmp_path, monkeypatch):
    """K-13a · R-13 (A-3): 2 × (T=10, C=3, Z=20, 256×256): every preview update ≤ 50 ms on the GUI
    thread; a 50 ms QTimer is never late > 150 ms; browsing at t=2 while the run goes on re-reads
    no raw or label chunk of frame 2 and stays within the limit; the backend's hook returns in ≤ 5 ms.
    (T=10 leaves 7 timepoints after t=2 for the browsing case, not 10.)"""
    _play(tmp_path, monkeypatch, ("s1", "s2"), 10, (20, 256, 256), update_limit=0.050, late_limit=0.150,
          browse_extra=7, gap_ms=40)


@pytest.mark.slow
def test_k13b_full_size_benchmark(tmp_path, monkeypatch):
    """K-13b · R-13 (A-3), slow: 3 × (T=20, C=3, Z=60, 1024×1024) with chunks (1,C,Z,Y,X):
    per-update GUI time ≤ 100 ms, QTimer probe never late > 200 ms, browsing at t=2 while 10 more
    timepoints finish (no re-read of frame 2), hook ≤ 5 ms; then Pixel Classifier synthetic T=20
    with preview on vs off: wall-time ratio ≤ 1.1 or at most 2 s slower."""
    from behav3d.napari._live_preview import LivePreview  # noqa: F401
    from behav3d.napari._seg_live_run import LiveRunSession  # noqa: F401

    _play(tmp_path / "big", monkeypatch, ("s1", "s2", "s3"), 20, (60, 1024, 1024), update_limit=0.100,
          late_limit=0.200, browse_extra=10, gap_ms=60)

    import test_accept_backends as tb

    tb.require_pc()

    def wall(preview, sub):
        loader = tb.pc_project(tmp_path / sub, ("s1",), 20)
        syn.guard_modals(monkeypatch)
        syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
        syn.patch_run_plan(monkeypatch, "overwrite")
        viewer = syn.make_viewer(full=True)
        try:
            tab = syn.seg_tab(monkeypatch, loader, viewer)
            page = syn.ready_page(tab, "pixel_classifier")
            page.run_controls.live_preview_box.setChecked(preview)
            t0 = time.monotonic()
            syn.run_page(page, "pixel_classifier")
            syn.wait_idle(600)
            return time.monotonic() - t0
        finally:
            syn.close_viewer(viewer)

    off = wall(False, "pc_off")
    on = wall(True, "pc_on")
    assert on <= max(1.1 * off, off + 2.0), f"preview on {on:.1f} s vs off {off:.1f} s"
