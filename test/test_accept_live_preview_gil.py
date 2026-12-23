"""Acceptance check K-13c for the live preview's GUI budget under a GIL-busy backend (spec R-13,
amended 2026-12-23; R-9 lazy reads).

``@pytest.mark.slow`` (run with ``BEHAV3D_RUN_SLOW=1``). Synthetic data only, generated in the test:
2 samples × (T=20, C=3, Z=32, 256×256) of spheres in noise (``_apoc_synth.sphere_stack``), raw zarr
chunks (1, C, Z, Y, X), and two tiny APOC classifiers (tcell, organoid) trained in the test on 2
synthetic frames. The run goes through the real APOC page run path (``_on_run_segmentation``, as
the Run button) with real APOC on the default OpenCL GPU device (the CPU OpenCL device when there is
no GPU; recorded in every assertion message), "Show live preview" on and Follow latest on.

Measured (as K-13a/b): the GUI-thread wall time (``time.perf_counter``) of every call of
``LivePreview.frame_ready`` / ``begin_sample`` made on the GUI thread. The one update per sample
that creates the sample's layers (its first frame; the layer names before and after the call are
compared outside the timed window) is exempt (user decision 2026-12-23); every other update must
take ≤ 100 ms.

Reads (R-9): every chunk read through a zarr store that the preview opened (a ``LocalStore`` created
with a ``behav3d/napari/_live_preview*`` module on the stack) is counted per array and timepoint,
with its time; the backend's own reads are not counted. No frame may be read before its
``timepoint_done`` event; per sample, raw reads ≤ done frames + 2 per raw layer, and no raw frame
after the first shown one read twice while following; per label array, reads ≤ done frames + 2
(creation), plus, for the sample on screen at the end, the R-11 final re-read: the frame on screen
when the run ended and the newest frame (the step then moves to it) are each read once more. No
other label frame is read twice except the creation frames.

Every behav3d import is inside the test function.
"""
import statistics
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _live_preview_synth as syn

SAMPLES = ("s1", "s2")
T, C, ZYX = 20, 3, (32, 256, 256)
CELL_TYPES = ("tcell", "organoid")
UPDATE_LIMIT_S = 0.100
_PREVIEW_MODULE_TAG = "_live_preview"  # behav3d/napari/_live_preview.py and _live_preview_reader.py


# ─────────────────────────────────────────────────────────────────────────────
# synthetic project
# ─────────────────────────────────────────────────────────────────────────────
def _make_project(root):
    """Raw zarrs (chunks (1, C, Z, Y, X)), trained APOC classifiers and a minimal loader."""
    import pandas as pd
    import zarr

    import _apoc_synth as aps

    root = Path(root)
    rows = []
    for i, s in enumerate(SAMPLES):
        img, _small, _large = aps.sphere_stack(n_timepoints=T, shape=ZYX, seed=100 + i, n_small=40, n_large=4)
        raw = root / "images" / s / f"{s}.zarr"
        raw.parent.mkdir(parents=True, exist_ok=True)
        arr = zarr.open_array(str(raw), mode="w", shape=img.shape, chunks=(1, C) + ZYX, dtype="uint16")
        arr[:] = img
        del img
        rows.append({"sample_name": s, "raw_image_path": str(raw), "dimension_order": "TCZYX",
                     "or_organoid_line_condition": "a", "im_tcell_line_condition": "b",
                     "dead_channel": None, "pixel_distance_xy": 1.0, "pixel_distance_z": 1.0})
    # tiny classifiers, trained the way the app writes them, on 2 fresh synthetic frames
    img, small, large = aps.sphere_stack(n_timepoints=2, shape=ZYX, seed=7, n_small=40, n_large=4)
    aps.train_synthetic_classifiers(root / "images" / "PixelClassification", img, small, large, painted=(0, 1),
                                    jobs={k: v for k, v in aps.JOBS.items() if k in CELL_TYPES})
    del img, small, large
    md = pd.DataFrame(rows)
    csv = root / "metadata.csv"
    md.to_csv(csv, index=False)
    params = {"paths": {"metadata_csv": str(csv)}, "apoc": {}, "pixel_classifier": {}, "convpaint": {},
              "cellpose_sam": {"channel_selection": {"tcell": [0], "organoid": [2]}}}
    return SimpleNamespace(metadata=md, output_dir=str(root), behav3d_parameters=params,
                           metadata_csv_path=str(csv), _loaded_csv_path=str(csv),
                           metadata_loaded=SimpleNamespace(connect=lambda *a, **k: None))


def _raw_path(root, s):
    return (Path(root) / "images" / s / f"{s}.zarr").resolve()


def _label_path(root, s, ct):
    return (Path(root) / "images" / s / f"{s}_{ct}_segments.zarr").resolve()


# ─────────────────────────────────────────────────────────────────────────────
# instruments
# ─────────────────────────────────────────────────────────────────────────────
class _UpdateClock:
    """Times every GUI-thread call of LivePreview.frame_ready / begin_sample. Outside the timed
    window it notes which sample's preview layers the call created (names before vs after) and
    whether Follow latest was ticked."""

    NAMES = ("frame_ready", "begin_sample")

    def __init__(self, monkeypatch, samples):
        from behav3d.napari._live_preview import LivePreview

        self.calls = []  # dicts: fn, seconds, created (samples), t_first, t_end, follow
        main = threading.main_thread()
        prefixes = {s: syn.preview_name(s, "") for s in samples}

        def names(lp):
            try:
                return {layer.name for layer in lp.viewer.layers}
            except Exception:
                return set()

        for name in self.NAMES:
            orig = getattr(LivePreview, name)

            def wrapped(self_, *a, _orig=orig, _name=name, **k):
                if threading.current_thread() is not main:
                    return _orig(self_, *a, **k)  # re-queued to the GUI thread; measured there
                before = names(self_)
                t0 = time.perf_counter()
                try:
                    return _orig(self_, *a, **k)
                finally:
                    dt = time.perf_counter() - t0
                    new = names(self_) - before
                    bundle = a[0] if a else None
                    follow = getattr(self_, "follow", None)
                    self.calls.append({
                        "fn": _name, "seconds": dt,
                        "created": sorted(s for s, pre in prefixes.items() if any(n.startswith(pre) for n in new)),
                        "sample": str(getattr(bundle, "sample", "")),
                        "t_first": getattr(bundle, "t_first", None), "t_end": getattr(bundle, "t_end", None),
                        "follow": bool(follow.isChecked()) if follow is not None else None,
                    })

            monkeypatch.setattr(LivePreview, name, wrapped)

    def split(self):
        """(first update per sample {sample: call}, all other updates)."""
        first, rest = {}, []
        for c in self.calls:
            s = next((s for s in c["created"] if s not in first), None)
            if s is not None:
                first[s] = c
            else:
                rest.append(c)
        return first, rest


class _DoneTimes:
    """Time of each ``timepoint_done`` event (RunLedger, interface of spec R-12), recorded before
    it is forwarded to the preview."""

    def __init__(self, monkeypatch):
        from behav3d.core.live_run import RunLedger

        self.at = {}  # (sample, cell_type or None, t) -> perf_counter of the first event
        self._lock = threading.Lock()
        orig = RunLedger.timepoint_done

        def timepoint_done(self_, sample, t, cell_type=None, _orig=orig):
            with self._lock:
                self.at.setdefault((str(sample), cell_type, int(t)), time.perf_counter())
            return _orig(self_, sample, t, cell_type=cell_type)

        monkeypatch.setattr(RunLedger, "timepoint_done", timepoint_done)

    def when(self, sample, t, cell_type=None):
        """Earliest done time of (sample, t) that covers ``cell_type`` (None = any)."""
        with self._lock:
            ts = [v for (s, ct, tt), v in self.at.items()
                  if s == sample and tt == t and (cell_type is None or ct is None or ct == cell_type)]
        return min(ts) if ts else None

    def frames(self, sample):
        with self._lock:
            return {tt for (s, _ct, tt) in self.at if s == sample}


class _PreviewReads:
    """Counts chunk reads through zarr ``LocalStore``s the preview opened (store created with a
    ``behav3d/napari/_live_preview*`` frame on the stack). Records (array dir, t, time)."""

    def __init__(self, monkeypatch):
        from zarr.storage import LocalStore

        self.reads = []  # (root Path, t, perf_counter)
        self.n_preview_stores = 0
        self._lock = threading.Lock()
        orig_init, orig_get, orig_partial = LocalStore.__init__, LocalStore.get, LocalStore.get_partial_values
        counter = self

        def from_preview():
            f = sys._getframe(2)
            while f is not None:
                fn = f.f_code.co_filename.replace("\\", "/")
                if "/behav3d/napari/" in fn and Path(fn).name.startswith(_PREVIEW_MODULE_TAG):
                    return True
                f = f.f_back
            return False

        def __init__(self_, *a, **k):
            orig_init(self_, *a, **k)
            tagged = from_preview()
            self_._k13c_preview = tagged
            if tagged:
                with counter._lock:
                    counter.n_preview_stores += 1

        def note(self_, key):
            if not getattr(self_, "_k13c_preview", False):
                return
            t = syn._t_of_chunk(str(key))
            if t is None:
                return
            with counter._lock:
                counter.reads.append((Path(str(self_.root)).resolve(), int(t), time.perf_counter()))

        async def get(self_, key, prototype=None, byte_range=None):
            note(self_, key)
            return await orig_get(self_, key, prototype, byte_range)

        async def get_partial_values(self_, prototype, key_ranges):
            key_ranges = list(key_ranges)
            for key, _rng in key_ranges:
                note(self_, key)
            return await orig_partial(self_, prototype, key_ranges)

        monkeypatch.setattr(LocalStore, "__init__", __init__)
        monkeypatch.setattr(LocalStore, "get", get)
        monkeypatch.setattr(LocalStore, "get_partial_values", get_partial_values)

    def of(self, root):
        root = Path(root).resolve()
        with self._lock:
            return [(t, when) for r, t, when in self.reads if r == root]


def _counts(reads):
    out = {}
    for t, _ in reads:
        out[t] = out.get(t, 0) + 1
    return out


def _displayed(layer):
    """The 2-D slice napari made of ``layer`` for display (raw values, not colours)."""
    return np.asarray(layer._slice.image.raw)


# ─────────────────────────────────────────────────────────────────────────────
# K-13c
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.slow
def test_k13c_gui_budget_under_apoc(tmp_path, monkeypatch):
    """K-13c · R-13 (A-3), slow: real APOC (GPU, CPU OpenCL fallback) on 2 × (T=20, C=3, Z=32,
    256×256), chunks (1, C, Z, Y, X), preview on, following → every GUI-thread preview update
    except each sample's first (layer-creating) one ≤ 100 ms; the displayed slice of the newest
    frame equals the zarr on disk (labels and raw Ch0); R-9 read limits hold during the run."""
    from behav3d.core.live_run import RunLedger  # noqa: F401  (import first: red = one failure)
    from behav3d.napari._live_preview import LivePreview  # noqa: F401

    import _apoc_synth as aps

    if not aps.opencl_available():
        pytest.skip("no OpenCL device: real APOC cannot run")
    import pyclesperanto_prototype as cle

    prev_device = str(getattr(cle.get_device(), "name", ""))
    has_gpu = bool(cle.available_device_names(dev_type="gpu"))

    root = tmp_path / "project"
    loader = _make_project(root)

    syn.qapp()
    syn.guard_modals(monkeypatch)
    syn.patch_answers(monkeypatch, manual="overwrite", unsaved="no_preview")
    syn.patch_run_plan(monkeypatch, "overwrite")
    # the Cellpose-SAM environment probe is not part of this check (no subprocess); APOC's own
    # OpenCL device selection stays real (unlike syn.patch_side_effects)
    import behav3d.preprocessing.segmentation.cpsam_env as cpe
    from behav3d.napari import _segmentation as seg

    monkeypatch.setattr(cpe, "cpsam_env_status", lambda *a, **k: dict(syn.SAM_READY))
    monkeypatch.setattr(cpe, "find_cpsam_python", lambda *a, **k: Path(sys.executable))
    monkeypatch.setattr(seg, "cpsam_env_status_safe", lambda *a, **k: dict(syn.SAM_READY))

    viewer = syn.make_viewer(full=True)
    try:
        tab = seg.SegmentationTab(viewer, loader)
        try:
            tab._on_metadata_updated()
        except Exception:
            pass
        page = syn.ready_page(tab, "apoc")
        if not has_gpu:
            page.btn_force_cpu.setChecked(True)  # no GPU OpenCL device: the CPU OpenCL device
        page.run_controls.live_preview_box.setChecked(True)
        page.run_controls.follow_box.setChecked(True)

        clock = _UpdateClock(monkeypatch, SAMPLES)
        done = _DoneTimes(monkeypatch)
        reads = _PreviewReads(monkeypatch)
        at_finish = []  # time step on screen when LivePreview.finish starts (R-11 re-reads that frame)
        orig_finish = LivePreview.finish

        def finish(self_, *a, **k):
            if threading.current_thread() is threading.main_thread() and not at_finish:
                step = tuple(int(v) for v in self_.viewer.dims.current_step)
                at_finish.append(step[len(step) - 4] if len(step) >= 4 else None)
            return orig_finish(self_, *a, **k)

        monkeypatch.setattr(LivePreview, "finish", finish)

        t_run = time.monotonic()
        syn.run_page(page, "apoc")
        syn.wait_idle(600)
        syn.pump(300)
        wall = time.monotonic() - t_run
        device = str(getattr(cle.get_device(), "name", cle.get_device()))
        dev_txt = f"device {device!r} ({'GPU' if has_gpu else 'CPU OpenCL fallback'}), run {wall:.1f} s"

        # the run itself produced every label frame (else nothing below means anything)
        import zarr

        for s in SAMPLES:
            for ct in CELL_TYPES:
                p = _label_path(root, s, ct)
                assert p.exists(), f"APOC wrote no {p.name}; log tail: {syn.log_text(tab)[-600:]}"
                a = zarr.open_array(str(p), mode="r")
                assert a.shape[0] == T, f"{p.name}: T={a.shape[0]}"
            assert done.frames(s) == set(range(T)), f"{s}: done events for {sorted(done.frames(s))}"

        # ── 1. GUI time per update ──────────────────────────────────────────
        first, rest = clock.split()
        assert set(first) == set(SAMPLES), \
            f"layer-creating update not seen for {sorted(set(SAMPLES) - set(first))} ({dev_txt})"
        not_following = [c for c in clock.calls if c["fn"] == "frame_ready" and c["follow"] is False]
        assert not not_following, f"Follow latest was off during {len(not_following)} updates ({dev_txt})"
        n_frames = sum(1 for c in rest if c["fn"] == "frame_ready")
        assert n_frames >= 10, f"only {n_frames} non-first frame updates measured ({dev_txt})"
        ms = np.array([c["seconds"] for c in rest]) * 1000.0
        first_ms = {s: round(c["seconds"] * 1000.0) for s, c in first.items()}
        worst = sorted(rest, key=lambda c: -c["seconds"])[:5]
        worst_txt = ", ".join(f"{c['fn']} {c['sample']} t_end={c['t_end']}: {c['seconds'] * 1000:.0f} ms"
                              for c in worst)
        summary = (f"{len(ms)} updates (first per sample excluded: {first_ms} ms): median "
                   f"{np.median(ms):.0f} ms, p90 {np.percentile(ms, 90):.0f} ms, max {ms.max():.0f} ms; "
                   f"{dev_txt}; slowest: {worst_txt}")
        print("K-13c:", summary)
        assert ms.max() <= UPDATE_LIMIT_S * 1000.0, \
            f"GUI update {ms.max():.0f} ms > {UPDATE_LIMIT_S * 1000:.0f} ms: {summary}"

        # ── 2. the newest frame on screen equals the zarr on disk ───────────
        last = SAMPLES[-1]
        shown = {layer.name: layer for layer in viewer.layers}
        step = tuple(int(v) for v in viewer.dims.current_step)
        t_axis = len(step) - 4
        t_shown, z = step[t_axis], step[t_axis + 1]
        assert t_shown == T - 1, f"the step is on t={t_shown}, not the newest frame {T - 1} ({dev_txt})"
        ch0 = shown.get(syn.preview_name(last, "Ch0"))
        assert ch0 is not None, f"no {syn.preview_name(last, 'Ch0')} layer: {sorted(shown)}"
        truth = np.asarray(zarr.open_array(str(_raw_path(root, last)), mode="r")[T - 1, 0, z])
        got = _displayed(ch0)
        assert got.shape == truth.shape and np.array_equal(got, truth), \
            f"{ch0.name}: displayed slice t={T - 1} z={z} differs from the raw zarr ({dev_txt})"
        for ct in CELL_TYPES:
            name = syn.preview_name(last, f"{ct} segments")
            layer = shown.get(name)
            assert layer is not None, f"no {name} layer: {sorted(shown)}"
            lab = np.asarray(zarr.open_array(str(_label_path(root, last, ct)), mode="r")[T - 1])
            truth = lab.reshape(lab.shape[-3:])[z]
            got = _displayed(layer)
            assert got.shape == truth.shape and np.array_equal(got, truth), \
                f"{name}: displayed slice t={T - 1} z={z} differs from the label zarr ({dev_txt})"
        assert any(np.any(np.asarray(zarr.open_array(str(_label_path(root, last, ct)), mode="r")[T - 1]))
                   for ct in CELL_TYPES), "negative control: APOC found no object in the newest frame"

        # ── 3. R-9: lazy reads during the run ───────────────────────────────
        assert reads.n_preview_stores > 0 and reads.of(_raw_path(root, SAMPLES[0])), \
            "negative control: the counter must see the preview's raw reads"
        problems = []
        for s in SAMPLES:
            on_screen = s == last
            c_first = first[s]
            creation = set(range(int(c_first["t_first"] or 0), int(c_first["t_end"] or 0) + 1))
            n_raw_layers = C  # one image layer per channel (R-5)
            # raw
            raw = reads.of(_raw_path(root, s))
            early = sorted({t for t, when in raw if done.when(s, t) is None or when < done.when(s, t)})
            if early:
                problems.append(f"{s} raw: frames {early} read before their done event")
            cnt = _counts(raw)
            n_done = len(done.frames(s))
            if sum(cnt.values()) > n_done + 2 * n_raw_layers:
                problems.append(f"{s} raw: {sum(cnt.values())} chunk reads > {n_done} done + 2 × {n_raw_layers} "
                                f"layers: {dict(sorted(cnt.items()))}")
            again = {t: n for t, n in cnt.items() if t not in creation and n > 1}
            if again:
                problems.append(f"{s} raw: frames read more than once while following: {again}")
            # labels
            for ct in CELL_TYPES:
                lab = reads.of(_label_path(root, s, ct))
                early = sorted({t for t, when in lab if done.when(s, t, ct) is None or when < done.when(s, t, ct)})
                if early:
                    problems.append(f"{s} {ct} labels: frames {early} read before their done event")
                cnt = _counts(lab)
                final_frames = ({T - 1} | {t for t in at_finish[:1] if t is not None}) if on_screen else set()
                allowed = n_done + 2 + len(final_frames)
                if sum(cnt.values()) > allowed:
                    problems.append(f"{s} {ct} labels: {sum(cnt.values())} chunk reads > {allowed}: "
                                    f"{dict(sorted(cnt.items()))}")
                again = {t: n for t, n in cnt.items() if t not in creation and
                         n > (2 if t in final_frames else 1)}
                if again:
                    problems.append(f"{s} {ct} labels: frames read more than once: {again}")
        assert not problems, (f"R-9 read limits ({dev_txt}; step on screen at finish: t={at_finish[:1]}): "
                              + "; ".join(problems))
    finally:
        syn.close_viewer(viewer)
        try:
            if prev_device:
                cle.select_device(prev_device)
        except Exception:
            pass
