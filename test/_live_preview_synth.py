"""Known-answer data and drivers for the live-segmentation-preview acceptance checks (K-1 … K-31).

Synthetic data only, generated in code; no real images and no patient data.

* **Stripe** raw zarr: channel ``c`` at timepoint ``t`` holds the constant ``1000·c + t``
  (uint16), chunks ``(1, C, Z, Y, X)`` (``(1, Z, C, Y, X)`` when stored TZCYX).
* **Stub run**: a stand-in for the four segmentation backends. It emits ``RunEvents``
  (``sample_started`` / ``timepoint_done`` / ``sample_finished``) from the worker thread,
  honours ``stop`` after each timepoint, and writes label value ``100·i + t + 1`` into a
  4×4×4 cube at the origin of frame ``t`` of cell type ``i``'s segments zarr.
* **Fake Cellpose-SAM sidecar**: running this file as a script (``python _live_preview_synth.py
  <job.json>``) behaves like ``_cpsam_worker.py``: it prints the JSON-lines events
  ``ready`` / ``progress`` / ``done`` and writes value ``t + 1`` into the cube of each frame.
  Its timing comes from ``<output_dir>/fake_sidecar.json`` (see :func:`fake_sidecar_config`).
* **Edited tracked zarrs**: tracked label zarrs (+ a minimal tracks CSV) to which the
  checks add edit records through ``behav3d.core.manual_edits``.
* **Read counter**: counts every chunk file zarr reads from disk (``zarr.storage._local._get``).

Conventions fixed by the check writer (T0.md, "Assumptions"):
* ``SampleStart.index`` and ``SampleStart.ct_index`` are 0-based (display adds 1).
* ``EditRecord`` fields: ``frames`` (sorted list of int), ``saves`` (int), ``last_saved``
  (ISO 8601 with UTC offset), ``segments_replaced_at`` (ISO 8601 or None); the attribute stored
  under ``RECORD_KEY`` is a JSON object with the same keys.
* ``ask_manual_edits`` / ``ask_unsaved_work`` take the same arguments as ``make_*_box``.

Every behav3d import is done inside a function: the red run (nothing built yet) must give one
failing result per check, never an import error at collection.
"""
from __future__ import annotations

import hashlib
import json
import queue
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NDASH = "\u2013"
CUBE = 4  # edge of the labelled cube in every stub frame


# ─────────────────────────────────────────────────────────────────────────────
# Qt helpers
# ─────────────────────────────────────────────────────────────────────────────
_APP = []  # keeps the QApplication alive: PyQt deletes an unreferenced one at once


def qapp():
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        try:  # napari's own app (OpenGL context sharing set before creation, as napari.Viewer needs)
            from napari.qt import get_qapp

            app = get_qapp()
        except Exception:
            app = QApplication([])
        _APP.append(app)
    return app


_QT_DIMS = {}  # id(viewer model) -> QtDims widget kept alive for the test


def gl_available():
    """A full ``napari.Viewer`` needs OpenGL; the offscreen platform (the test default) has none."""
    import os

    return os.environ.get("QT_QPA_PLATFORM", "") not in ("offscreen", "minimal")


def make_viewer(full=False):
    """``napari.Viewer(show=False)`` when ``full`` and OpenGL is available, else a ``ViewerModel``.

    The live-preview code only talks to the viewer model (layers, dims, text overlay), so checks run
    on a model by default; run them with ``QT_QPA_PLATFORM=cocoa`` (macOS) to use a real window.
    """
    qapp()
    if full and gl_available():
        import napari

        return napari.Viewer(show=False)
    from napari.components import ViewerModel

    return ViewerModel()


def qt_dims(viewer):
    """The Qt dims widget (time/Z sliders, play button) of ``viewer``: the real window's, or a
    ``QtDims`` built on the model (no OpenGL needed)."""
    win = getattr(viewer, "window", None)
    if win is not None:
        return win._qt_viewer.dims
    w = _QT_DIMS.get(id(viewer))
    if w is None:
        from napari._qt.widgets.qt_dims import QtDims

        w = QtDims(viewer.dims)
        _QT_DIMS[id(viewer)] = w
    return w


def close_viewer(viewer):
    try:
        if hasattr(viewer, "close"):
            viewer.close()
    finally:
        w = _QT_DIMS.pop(id(viewer), None)
        if w is not None:
            w.deleteLater()


def pump(ms=0):
    """Process Qt events for ``ms`` milliseconds (at least once)."""
    app = qapp()
    end = time.monotonic() + ms / 1000.0
    app.processEvents()
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def wait_until(cond, timeout=10.0, msg="condition"):
    """Pump Qt events until ``cond()`` is true; raise AssertionError on timeout."""
    app = qapp()
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        try:
            if cond():
                return True
        except Exception:
            pass
        time.sleep(0.005)
    app.processEvents()
    if cond():
        return True
    raise AssertionError(f"timed out after {timeout:.1f} s waiting for {msg}")


def wait_idle(timeout=60.0):
    """Wait until no BackgroundOperation is running (as the conftest does between tests)."""
    from behav3d.napari import _background_runner as br

    wait_until(lambda: not br.any_background_work(include_queue=False), timeout, "background work to end")
    pump(50)


def layer_names(viewer):
    return [layer.name for layer in viewer.layers]


def preview_name(sample, what):
    """``"<sample> – <what>"`` with the en dash used by Visualization and the preview."""
    return f"{sample} {NDASH} {what}"


def rendered_rgb(widget, dx=6):
    """RGB of a pixel inside ``widget`` (left of a centred text) from an offscreen grab."""
    img = widget.grab().toImage()
    c = img.pixelColor(min(dx, max(0, img.width() - 1)), img.height() // 2)
    return (c.red(), c.green(), c.blue())


def close_to(rgb, hex_colour, tol=10):
    h = hex_colour.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    want = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return all(abs(a - b) <= tol for a, b in zip(rgb, want))


def visible_in(container, widget):
    """True when ``widget`` and all its parents up to ``container`` are not hidden."""
    w = widget
    while w is not None and w is not container:
        if w.isHidden():
            return False
        w = w.parentWidget()
    return w is container


# ─────────────────────────────────────────────────────────────────────────────
# Stripe raw data and label zarrs
# ─────────────────────────────────────────────────────────────────────────────
def stripe_value(c, t):
    return 1000 * int(c) + int(t)


def write_stripe(path, T=6, C=3, zyx=(4, 8, 8), order="TCZYX"):
    """Raw zarr where channel c at timepoint t is the constant 1000·c + t (uint16)."""
    import zarr

    z, y, x = zyx
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if order == "TCZYX":
        shape, chunks = (T, C, z, y, x), (1, C, z, y, x)
    elif order == "TZCYX":
        shape, chunks = (T, z, C, y, x), (1, z, C, y, x)
    else:
        raise ValueError(order)
    arr = zarr.open_array(str(path), mode="w", shape=shape, chunks=chunks, dtype="uint16")
    for t in range(T):
        frame = np.empty(shape[1:], dtype=np.uint16)
        for c in range(C):
            if order == "TCZYX":
                frame[c] = stripe_value(c, t)
            else:
                frame[:, c] = stripe_value(c, t)
        arr[t] = frame
    return path


def write_label_zarr(path, T, zyx=(4, 8, 8), dtype="uint16"):
    """Empty (all zero) full-length label zarr, chunks (1, Z, Y, X), as the backends pre-allocate."""
    import shutil

    import zarr

    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    zarr.open_array(str(path), mode="w", shape=(T,) + tuple(zyx), chunks=(1,) + tuple(zyx),
                    dtype=dtype, fill_value=0)
    return path


def cube_value(i, t):
    return 100 * int(i) + int(t) + 1


def write_cube(path, t, value):
    """Write ``value`` into the 4×4×4 cube at the origin of frame ``t`` (rest of the frame 0)."""
    import zarr

    arr = zarr.open_array(str(path), mode="r+")
    frame = np.zeros(arr.shape[1:], dtype=arr.dtype)
    frame[:CUBE, :CUBE, :CUBE] = value
    arr[t] = frame


def expected_label_frame(shape_zyx, value, dtype=np.uint16):
    f = np.zeros(shape_zyx, dtype=dtype)
    f[:CUBE, :CUBE, :CUBE] = value
    return f


def read_frame(path, t):
    import zarr

    return np.asarray(zarr.open_array(str(path), mode="r")[t])


# ─────────────────────────────────────────────────────────────────────────────
# Chunk read counter (the "wrapped store")
# ─────────────────────────────────────────────────────────────────────────────
_CHUNK_SPLIT = re.compile(r"[./]")


def _t_of_chunk(rel):
    parts = rel.replace("\\", "/").split("/")
    name = parts[-1]
    if name == "zarr.json" or name.startswith("."):
        return None
    bits = _CHUNK_SPLIT.split("/".join(parts))
    if bits and bits[0] == "c":
        bits = bits[1:]
    try:
        return int(bits[0])
    except (ValueError, IndexError):
        return None


class ReadCounter:
    """Counts every chunk file zarr's LocalStore reads, per array directory and timepoint.

    Works for any reader that opens zarrs through ``zarr.storage.LocalStore`` (``load_zarr``,
    ``zarr.open``, dask ``from_zarr``): all go through ``zarr.storage._local._get``.
    """

    def __init__(self):
        self.paths = []
        self._lock = threading.Lock()
        self._orig = None

    def __enter__(self):
        import zarr.storage._local as zl

        self._mod = zl
        self._orig = zl._get
        orig = self._orig

        def counting_get(path, *a, **k):
            with self._lock:
                self.paths.append(Path(path))
            return orig(path, *a, **k)

        zl._get = counting_get
        return self

    def __exit__(self, *exc):
        self._mod._get = self._orig
        return False

    def reset(self):
        with self._lock:
            self.paths.clear()

    def frames(self, array_dir):
        """Counter ``{t: number of chunk reads}`` for the zarr array at ``array_dir``."""
        root = Path(array_dir).resolve()
        out = Counter()
        with self._lock:
            paths = list(self.paths)
        for p in paths:
            try:
                rel = p.resolve().relative_to(root)
            except (ValueError, OSError):
                continue
            t = _t_of_chunk(str(rel))
            if t is not None:
                out[t] += 1
        return out


# ─────────────────────────────────────────────────────────────────────────────
# SampleStart and an event thread that plays the backend's worker thread
# ─────────────────────────────────────────────────────────────────────────────
def make_start(sample, raw_path, axis_order, t_range, label_paths, done=(), index=0, n_samples=1,
               cell_type=None, ct_index=0, n_cell_types=1):
    """A ``SampleStart`` (interface 1). ``index`` and ``ct_index`` are 0-based (T0 assumption 1)."""
    fields = dict(sample=sample, raw_path=Path(raw_path), axis_order=axis_order,
                  t_range=(int(t_range[0]), int(t_range[1])),
                  label_paths={k: Path(v) for k, v in label_paths.items()},
                  done=frozenset(int(t) for t in done), index=index, n_samples=n_samples,
                  cell_type=cell_type, ct_index=ct_index, n_cell_types=n_cell_types)
    try:
        from behav3d.core.live_run import SampleStart
    except ImportError:
        return SimpleNamespace(**fields)
    return SampleStart(**fields)


class WorkerThread:
    """One background thread that runs submitted calls in order: the backend's worker thread."""

    def __init__(self, name="stub-backend"):
        self._q = queue.Queue()
        self.errors = []
        self._t = threading.Thread(target=self._loop, name=name, daemon=True)
        self._t.start()

    def _loop(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, args, kwargs, done = item
            try:
                fn(*args, **kwargs)
            except Exception as exc:  # recorded, never raised into Qt
                self.errors.append(exc)
            finally:
                done.set()

    def call(self, fn, *args, wait=True, **kwargs):
        done = threading.Event()
        self._q.put((fn, args, kwargs, done))
        if wait:
            app = qapp()  # keep the GUI thread responsive while the worker runs
            end = time.monotonic() + 20
            while not done.is_set() and time.monotonic() < end:
                app.processEvents()
                done.wait(0.005)
            if not done.is_set():
                raise AssertionError("worker call did not finish within 20 s")
        return done

    def close(self):
        self._q.put(None)
        self._t.join(timeout=5)


class StubDriver:
    """Plays a backend step by step on a worker thread, for session- and preview-level checks.

    ``events`` is a ``RunEvents`` (e.g. ``session.events``) or ``None``. Each call writes the
    label frames first, then emits the event, exactly as the real backends do.
    """

    def __init__(self, events, cell_types, zyx=(4, 8, 8), dead=False):
        self.events = events
        self.cell_types = list(cell_types)
        self.zyx = zyx
        self.dead = dead
        self.starts = {}
        self.worker = WorkerThread()
        self.hook_seconds = []

    def label_paths_for(self, out_dir, sample):
        base = Path(out_dir) / "images" / sample
        paths = {ct: base / f"{sample}_{ct}_segments.zarr" for ct in self.cell_types}
        if self.dead:
            paths["dead mask"] = base / f"{sample}_mask_dead.zarr"
        return paths

    def prepare_sample(self, out_dir, sample, raw_path, T, order="TCZYX", t_range=None, done=(),
                       index=0, n_samples=1, cell_type=None, ct_index=0, n_cell_types=1,
                       create=True):
        paths = self.label_paths_for(out_dir, sample)
        if cell_type is not None:
            paths = {cell_type: paths[cell_type]}
        if create:
            for p in paths.values():
                if not Path(p).exists():
                    write_label_zarr(p, T, self.zyx)
            for t in done:
                self._write_frames(paths, t)
        start = make_start(sample, raw_path, order, t_range or (0, T - 1), paths, done, index,
                           n_samples, cell_type, ct_index, n_cell_types)
        self.starts[(sample, cell_type)] = start
        return start

    def _write_frames(self, paths, t):
        for name, p in paths.items():
            if name == "dead mask":
                write_cube(p, t, 1)
            else:
                write_cube(p, t, cube_value(self.cell_types.index(name), t))

    def _timed(self, fn, *args, **kwargs):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        self.hook_seconds.append(time.perf_counter() - t0)

    def start(self, start):
        if self.events is not None:
            self.worker.call(self._timed, self.events.sample_started, start)

    def done(self, sample, t, cell_type=None, write=True):
        start = self.starts[(sample, cell_type)]

        def _do():
            if write:
                self._write_frames(start.label_paths, t)
            if self.events is not None:
                if cell_type is None:
                    self._timed(self.events.timepoint_done, sample, t)
                else:
                    self._timed(self.events.timepoint_done, sample, t, cell_type=cell_type)

        self.worker.call(_do)

    def finish(self, sample, cell_type=None):
        if self.events is not None:
            if cell_type is None:
                self.worker.call(self.events.sample_finished, sample)
            else:
                self.worker.call(self.events.sample_finished, sample, cell_type=cell_type)

    def close(self):
        self.worker.close()


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic project for page-level checks
# ─────────────────────────────────────────────────────────────────────────────
CELL_TYPES = (("tumor", "or"), ("tcell", "im"))


def project(root, samples=("s1", "s2"), T=6, C=3, zyx=(4, 8, 8), cell_types=CELL_TYPES,
            order="TCZYX", dead=False, extra_columns=None):
    """Output folder + metadata + loader stub: one stripe raw zarr per sample in
    ``images/<s>/<s>.zarr`` (where Pixel Classifier and Cellpose-SAM read it; APOC and
    ConvPaint read ``raw_image_path``, the same file)."""
    import pandas as pd

    root = Path(root)
    rows = []
    for s in samples:
        raw = root / "images" / s / f"{s}.zarr"
        write_stripe(raw, T=T, C=C, zyx=zyx, order=order)
        row = {"sample_name": s, "raw_image_path": str(raw), "dimension_order": order,
               "pixel_distance_xy": 1.0, "pixel_distance_z": 1.0}
        for ct, prefix in cell_types:
            row[f"{prefix}_{ct}_line_condition"] = "a"
        if dead:
            row["dead_channel"] = "Channel 2"
        row.update((extra_columns or {}).get(s, {}))
        rows.append(row)
    md = pd.DataFrame(rows)
    csv = root / "metadata.csv"
    md.to_csv(csv, index=False)
    params = {
        "paths": {"metadata_csv": str(csv)},
        "apoc": {}, "pixel_classifier": {}, "convpaint": {},
        "cellpose_sam": {"channel_selection": {ct: [0] for ct, _p in cell_types}},
    }
    loader = SimpleNamespace(metadata=md, output_dir=str(root), behav3d_parameters=params,
                             metadata_csv_path=str(csv), _loaded_csv_path=str(csv),
                             metadata_loaded=SimpleNamespace(connect=lambda *a, **k: None))
    return loader


def prefix_of(ct, cell_types=CELL_TYPES):
    return dict(cell_types).get(ct, "ot")


def segments_path(out_dir, sample, ct):
    return Path(out_dir) / "images" / sample / f"{sample}_{ct}_segments.zarr"


def csv_paths(csv_path, sample, ct, prefix):
    """The segment path the metadata CSV on disk holds for (sample, ct) ('' when none)."""
    import pandas as pd

    md = pd.read_csv(csv_path)
    col = f"{prefix}_{ct}_segments_image_path"
    if col not in md.columns:
        return ""
    v = md.loc[md["sample_name"] == sample, col]
    if v.empty or pd.isna(v.iloc[0]):
        return ""
    return str(v.iloc[0]).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Stub backend (monkeypatched in for the real backend functions, interface 8)
# ─────────────────────────────────────────────────────────────────────────────
BACKEND_TARGETS = {
    "apoc": [("behav3d.preprocessing.segmentation.apoc_segment", "run_apoc_segmentation")],
    "convpaint": [("behav3d.preprocessing.segmentation.convpaint_segment", "run_convpaint_segmentation")],
    # The page imports this one at module level today: patch the page's name too (assumption 3).
    "pixel_classifier": [
        ("behav3d.preprocessing.segmentation.napari_pixelclassifier", "run_pixel_classifier_segmentation"),
        ("behav3d.napari._segmentation", "run_pixel_classifier_segmentation"),
    ],
    "cellpose_sam": [("behav3d.preprocessing.segmentation.cellpose_sam_prediction",
                      "run_cellpose_sam_segmentation")],
}


class StubBackend:
    """Callable stand-in for a backend run function.

    Writes cube ``100·i + t + 1`` (i = index of the cell type in ``cell_types``) per timepoint,
    emits ``RunEvents`` when given ``events=``, honours ``stop=`` after each timepoint (and
    before the first sample: the "after model load" check), raises at ``fail_at=(sample, t)``,
    and sets the metadata segment-path column of each finished sample. Honours the plan:
    a SKIP item (incl. an explicit exclusion) gets no ``sample_started`` and no writes.
    """

    def __init__(self, kind, cell_types=CELL_TYPES, t_delay=0.03, first_delay=0.0, fail_at=None,
                 order_fn=None, dead=False, zyx=(4, 8, 8), before_start=None, on_done=None,
                 per_t_hook=None):
        self.kind = kind
        self.cell_types = [ct for ct, _p in cell_types]
        self.prefixes = dict(cell_types)
        self.t_delay = t_delay
        self.first_delay = first_delay
        self.fail_at = fail_at
        self.order_fn = order_fn
        self.dead = dead
        self.zyx = zyx
        self.before_start = before_start
        self.on_done = on_done
        self.per_t_hook = per_t_hook
        self.calls = []
        self.processed = []  # (sample, cell_type or None, t) actually segmented
        self.started = []    # samples (or (ct, sample)) that got sample_started
        self.threads = set()
        self.returned = threading.Event()

    def install(self, monkeypatch):
        import importlib

        for mod_name, attr in BACKEND_TARGETS[self.kind]:
            mod = importlib.import_module(mod_name)
            monkeypatch.setattr(mod, attr, self, raising=False)
        return self

    def _journal(self, label_path):
        return Path(str(label_path) + ".stub_done.json")

    def _done_before(self, label_path):
        p = self._journal(label_path)
        if p.exists():
            return set(json.loads(p.read_text()))
        return set()

    def _mark(self, label_path, t):
        p = self._journal(label_path)
        done = self._done_before(label_path)
        done.add(int(t))
        p.write_text(json.dumps(sorted(done)))

    def __call__(self, *args, **kw):
        try:
            return self._run(*args, **kw)
        finally:
            self.returned.set()

    def _run(self, *args, **kw):
        import pandas as pd
        import zarr

        self.calls.append(dict(kw))
        self.threads.add(threading.current_thread().name)
        md = kw.get("metadata")
        if md is None and len(args) > 1:
            md = args[1]
        md = md.copy()
        out = Path(kw.get("output_dir") or args[0])
        events = kw.get("events")
        stop = kw.get("stop")
        plan = kw.get("plan")
        tr = kw.get("timepoint_range")
        summary = {"processed": [], "skipped": []}
        if self.kind == "cellpose_sam":
            cts = list(kw.get("only_cell_types") or [kw.get("label_name")])
        else:
            only = [c for c in (kw.get("only_cell_types") or []) if c in self.cell_types]
            cts = only or list(self.cell_types)

        def result():
            return (md, summary) if self.kind == "cellpose_sam" else md

        if self.first_delay:
            time.sleep(self.first_delay)
        if stop is not None and stop.is_set():
            return result()

        from behav3d.core.run_plan import ALL_CELL_TYPES, Action

        def action(sample, ct):
            if plan is None:
                return Action.OVERWRITE if kw.get("overwrite_existing") else Action.RUN
            if self.kind == "pixel_classifier":
                return plan.action(sample, ALL_CELL_TYPES)
            return plan.action(sample, ct)

        unit_groups = [[ct] for ct in cts] if self.kind == "cellpose_sam" else [cts]
        for group in unit_groups:
            work = []
            for idx, row in md.iterrows():
                s = str(row["sample_name"])
                acts = [action(s, ct) for ct in group]
                if all(a is Action.SKIP for a in acts):
                    summary["skipped"].append(f"{group[0]} / {s} (exists)")
                    continue
                # Pixel Classifier writes all cell types of a sample together; the others per (s, ct)
                active = list(group) if self.kind == "pixel_classifier" else [
                    ct for ct, a in zip(group, acts) if a is not Action.SKIP]
                work.append((idx, row, any(a is Action.OVERWRITE for a in acts), active))
            for i, (idx, row, overwrite, active) in enumerate(work):
                s = str(row["sample_name"])
                raw = Path(str(row["raw_image_path"]))
                T = int(zarr.open_array(str(raw), mode="r").shape[0])
                t0, t1 = (int(tr[0]), int(tr[1])) if tr is not None else (0, T - 1)
                paths = {ct: segments_path(out, s, ct) for ct in active}
                if self.dead and self.kind != "cellpose_sam":
                    paths["dead mask"] = out / "images" / s / f"{s}_mask_dead.zarr"
                for p in paths.values():
                    if overwrite or not Path(p).exists():
                        write_label_zarr(p, T, self.zyx, "uint16")
                        if self._journal(p).exists():
                            self._journal(p).unlink()
                if overwrite:
                    for ct in active:
                        col = f"{self.prefixes.get(ct, 'ot')}_{ct}_segments_image_path"
                        if col in md.columns:
                            md[col] = md[col].astype("object")
                            md.at[idx, col] = None
                first = paths[active[0]]
                done_before = {t for t in self._done_before(first) if t0 <= t <= t1}
                todo = [t for t in range(t0, t1 + 1) if t not in done_before]
                if self.order_fn is not None:
                    todo = list(self.order_fn(s, todo))
                if self.before_start is not None:
                    self.before_start(s)
                sam_ct = group[0] if self.kind == "cellpose_sam" else None
                start = make_start(
                    s, raw, str(row.get("dimension_order", "TCZYX")), (t0, t1), paths, done_before,
                    index=i, n_samples=len(work), cell_type=sam_ct,
                    ct_index=(self.cell_types.index(sam_ct) if sam_ct else 0),
                    n_cell_types=(len(self.cell_types) if sam_ct else 1))
                if events is not None:
                    events.sample_started(start)
                self.started.append((sam_ct, s) if sam_ct else s)
                for t in todo:
                    if self.fail_at == (s, t):
                        raise RuntimeError(f"stub failure at {s} t {t}")
                    if self.t_delay:
                        time.sleep(self.t_delay)
                    for name, p in paths.items():
                        val = 1 if name == "dead mask" else cube_value(self.cell_types.index(name), t)
                        write_cube(p, t, val)
                        self._mark(p, t)
                    self.processed.append((s, sam_ct, t))
                    if events is not None:
                        if sam_ct is None:
                            events.timepoint_done(s, t)
                        else:
                            events.timepoint_done(s, t, cell_type=sam_ct)
                    if self.per_t_hook is not None:
                        self.per_t_hook(s, sam_ct, t)
                    if stop is not None and stop.is_set():
                        return result()
                for ct in active:
                    col = f"{self.prefixes.get(ct, 'ot')}_{ct}_segments_image_path"
                    if col not in md.columns:
                        md[col] = pd.NA
                    md[col] = md[col].astype("object")
                    md.at[idx, col] = str(paths[ct])
                summary["processed"].append(f"{group[0]} / {s}")
                if events is not None:
                    if sam_ct is None:
                        events.sample_finished(s)
                    else:
                        events.sample_finished(s, cell_type=sam_ct)
                if self.on_done is not None:
                    self.on_done(s)
        return result()


# ─────────────────────────────────────────────────────────────────────────────
# Building the real Segmentation tab safely
# ─────────────────────────────────────────────────────────────────────────────
SAM_READY = {"available": True, "python": sys.executable, "cellpose_version": "4.0.6",
             "torch_version": "2.5.1", "gpus": [], "error": None}


def patch_side_effects(monkeypatch):
    """No APOC OpenCL device selection, a 'ready' Cellpose-SAM env, no sidecar probe."""
    import behav3d.preprocessing.segmentation.cpsam_env as cpe
    from behav3d.napari import _segmentation as seg

    monkeypatch.setattr(seg.APOCWidget, "_apply_apoc_gpu_selection",
                        lambda self, log_message=True: False)
    monkeypatch.setattr(cpe, "cpsam_env_status", lambda *a, **k: dict(SAM_READY))
    monkeypatch.setattr(cpe, "find_cpsam_python", lambda *a, **k: Path(sys.executable))
    monkeypatch.setattr(seg, "cpsam_env_status_safe", lambda *a, **k: dict(SAM_READY))


def seg_tab(monkeypatch, loader, viewer=None):
    """The real SegmentationTab on a canvas-free viewer (or the given one)."""
    qapp()
    patch_side_effects(monkeypatch)
    from behav3d.napari._segmentation import SegmentationTab

    if viewer is None:
        from napari.components import ViewerModel

        viewer = ViewerModel()
    tab = SegmentationTab(viewer, loader)
    try:
        tab._on_metadata_updated()
    except Exception:
        pass
    return tab


PAGES = ("apoc", "convpaint", "pixel_classifier", "cellpose_sam")
METHOD_INDEX = {"apoc": 0, "convpaint": 1, "pixel_classifier": 2, "cellpose_sam": 4}


def page_of(tab, key):
    return getattr(tab, f"{key}_page")


def ready_page(tab, key):
    """Select the page in the method combo and satisfy its own run preconditions."""
    tab.method_combo.setCurrentIndex(METHOD_INDEX[key])
    page = page_of(tab, key)
    if key == "convpaint":  # the page refuses to run without a trained unified model file
        from behav3d.preprocessing.segmentation.convpaint_label_map import unified_model_path

        p = unified_model_path(Path(page.metadata_loader.output_dir) / "images" / "PixelClassification")
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_bytes(b"synthetic placeholder: the backend is stubbed")
    if key == "cellpose_sam":
        try:
            page.check_all_cell_types.setChecked(True)
        except Exception:
            pass
        try:
            page._refresh_env_status()
        except Exception:
            pass
    for name in ("check_process_all",):
        w = getattr(page, name, None)
        if w is not None:
            w.setChecked(True)
    pump(20)
    return page


def run_page(page, key, **kw):
    """Start the page's batch run the way its Run button does (interactive, asynchronous)."""
    kw.setdefault("interactive", True)
    kw.setdefault("block", False)
    if key in ("apoc", "convpaint"):
        return page._on_run_segmentation(**kw)
    if key == "pixel_classifier":
        return page.run_batch_segmentation(**kw)
    if key == "cellpose_sam":
        return page.run_batch_cellpose_sam(**kw)
    raise ValueError(key)


def run_button(page, key):
    return page.btn_run if key == "cellpose_sam" else page.btn_run_segmentation


def log_text(tab):
    return tab.log.toPlainText()


class Gates:
    """Pause the stub backend at chosen (sample, cell_type, t) points: ``per_t_hook=gates``."""

    def __init__(self, *points):
        self.events = {tuple(p): threading.Event() for p in points}
        self.reached = {tuple(p): threading.Event() for p in points}

    def __call__(self, sample, cell_type, t):
        key = (sample, cell_type, t)
        if key in self.events:
            self.reached[key].set()
            self.events[key].wait(30)

    def wait_reached(self, *key, timeout=20):
        wait_until(lambda: self.reached[tuple(key)].is_set(), timeout, f"stub to reach {key}")

    def release(self, *key):
        if key:
            self.events[tuple(key)].set()
        else:
            for e in self.events.values():
                e.set()


def page_env(tmp_path, monkeypatch, key, samples=("s1", "s2"), T=6, cell_types=CELL_TYPES,
             viewer=None, manual="overwrite", unsaved="no_preview", plan_choice="overwrite",
             stub=True, **stub_kw):
    """Project + real Segmentation tab + the page ``key`` ready to run + stub backend + answers."""
    qapp()  # before any import that may build a widget
    loader = project(tmp_path, samples=samples, T=T, cell_types=cell_types)
    shown = guard_modals(monkeypatch)
    answers = patch_answers(monkeypatch, manual=manual, unsaved=unsaved)
    prompts = patch_run_plan(monkeypatch, plan_choice)
    if viewer is None:
        qapp()
        from napari.components import ViewerModel

        viewer = ViewerModel()
    tab = seg_tab(monkeypatch, loader, viewer)
    page = ready_page(tab, key)
    backend = StubBackend(key, cell_types=cell_types, **stub_kw).install(monkeypatch) if stub else None
    return SimpleNamespace(loader=loader, tab=tab, page=page, viewer=viewer,
                           stub=backend, shown=shown, answers=answers, prompts=prompts, key=key,
                           out=Path(loader.output_dir), csv=Path(loader.metadata_csv_path))


def make_session(page, tab, viewer, *, method="APOC", page_key="apoc", interactive=True, live_preview=True,
                 logs=None, **kw):
    """A ``LiveRunSession`` (interface 9) around a real page's ``run_controls`` and the tab's row/log."""
    from behav3d.napari._seg_live_run import LiveRunSession

    logs = logs if logs is not None else []

    def log(msg):
        logs.append(str(msg))
        try:
            tab._log(msg)
        except Exception:
            pass

    return LiveRunSession(page, method=method, page_key=page_key, viewer=viewer, controls=page.run_controls,
                          progress_row=tab.progress_row, log=log, interactive=interactive,
                          live_preview=live_preview, **kw)


def progress_full_text(tab):
    """The progress label's full text (its tooltip when elided, else its text)."""
    lbl = tab.progress_row.lbl
    return lbl.toolTip() or lbl.text()


# ─────────────────────────────────────────────────────────────────────────────
# Dialog answers and modal guards
# ─────────────────────────────────────────────────────────────────────────────
DIALOG_MODULES = (
    "behav3d.napari._run_dialogs", "behav3d.napari._seg_live_run", "behav3d.napari._segmentation",
    "behav3d.napari._tracking", "behav3d.napari._visualization", "behav3d.napari._queue",
    "behav3d.napari._queue_runners", "behav3d.napari._queue_steps", "behav3d.napari._queue_live",
    "behav3d.napari._queue_existing", "behav3d.napari._segment_editor",
)


def _norm(s):
    return str(s).replace("\u00a0", " ").replace("\u202f", " ")


def row_texts(rows):
    """Dialog rows as plain strings (EditedUnit rows formatted with ``format_row``)."""
    out = []
    for r in rows or ():
        if isinstance(r, str):
            out.append(_norm(r))
        else:
            from behav3d.core.manual_edits import format_row

            out.append(_norm(format_row(r)))
    return out


def _dialog_call(a, k):
    names = ("parent", "kind", "rows", "details", "single_file")
    d = dict(zip(names, a))
    d.update(k)
    d["rows_text"] = row_texts(d.get("rows"))
    return d


def patch_answers(monkeypatch, manual="cancel", unsaved="cancel"):
    """Patch ``ask_manual_edits`` / ``ask_unsaved_work`` (interface 6) wherever they may be bound.

    ``manual`` / ``unsaved`` are an answer string or a callable(call_dict) -> answer; they can be
    changed later through ``rec.answers``. Returns a namespace with the recorded calls.
    """
    import importlib

    qapp()  # some of the modules below build widgets at import
    rec = SimpleNamespace(manual=[], unsaved=[], answers=SimpleNamespace(manual=manual, unsaved=unsaved))

    def ask_manual(*a, **k):
        call = _dialog_call(a, k)
        rec.manual.append(call)
        ans = rec.answers.manual
        return ans(call) if callable(ans) else ans

    def ask_unsaved(*a, **k):
        call = dict(zip(("parent", "method", "parts"), a))
        call.update(k)
        rec.unsaved.append(call)
        ans = rec.answers.unsaved
        return ans(call) if callable(ans) else ans

    for name in DIALOG_MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        monkeypatch.setattr(mod, "ask_manual_edits", ask_manual, raising=False)
        monkeypatch.setattr(mod, "ask_unsaved_work", ask_unsaved, raising=False)
    return rec


def patch_run_plan(monkeypatch, choice="overwrite", record=None):
    """Answer the existing-outputs prompt (``prompt_run_plan``): overwrite / skip / cancel / callable."""
    from behav3d.core.run_plan import RunPlan
    from behav3d.napari import _overwrite_prompt as op

    calls = record if record is not None else []

    def fake(parent, title, items, **kw):
        calls.append((title, list(items)))
        if callable(choice):
            return choice(items)
        if choice == "cancel":
            return "cancel", None
        if choice == "skip":
            return "run", RunPlan.skip_existing(items)
        return "run", RunPlan.overwrite_all(items)

    monkeypatch.setattr(op, "prompt_run_plan", fake)
    return calls


def guard_modals(monkeypatch, question_answer=None):
    """Make every QMessageBox / QDialog non-blocking and record it.

    ``question_answer`` defaults to No. Returns a list of ``(kind, title, text)``.
    """
    from qtpy.QtWidgets import QDialog, QMessageBox

    qapp()
    shown = []
    ans = QMessageBox.No if question_answer is None else question_answer

    def static(kind, ret):
        def f(*a, **k):
            title = a[1] if len(a) > 1 else k.get("title", "")
            text = a[2] if len(a) > 2 else k.get("text", "")
            shown.append((kind, str(title), str(text)))
            return ret
        return staticmethod(f)

    monkeypatch.setattr(QMessageBox, "question", static("question", ans))
    monkeypatch.setattr(QMessageBox, "information", static("information", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", static("warning", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "critical", static("critical", QMessageBox.Ok))

    def box_exec(self, *a, **k):
        shown.append(("exec", self.windowTitle(), self.text()))
        return 0

    def dlg_exec(self, *a, **k):
        shown.append(("dialog", self.windowTitle(), ""))
        return 0

    for name in ("exec", "exec_"):
        monkeypatch.setattr(QMessageBox, name, box_exec, raising=False)
        monkeypatch.setattr(QDialog, name, dlg_exec, raising=False)
    return shown


# ─────────────────────────────────────────────────────────────────────────────
# Edited tracked zarrs and byte-identity
# ─────────────────────────────────────────────────────────────────────────────
def make_tracked(out_dir, sample, ct, T=5, zyx=(4, 8, 8), md=None, prefix="im", value=7):
    """A tracked label zarr ``images/<s>/<s>_<ct>_tracked.zarr`` + a minimal tracks CSV;
    sets the metadata columns when ``md`` is given. Returns the zarr path."""
    import zarr

    from behav3d.core.run_plan import tracking_paths

    zpath, cpath = tracking_paths(out_dir, sample, ct)
    write_label_zarr(zpath, T, zyx)
    arr = zarr.open_array(str(zpath), mode="r+")
    for t in range(T):
        f = np.zeros(zyx, np.uint16)
        f[:CUBE, :CUBE, :CUBE] = value
        arr[t] = f
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text("TrackID,SegmentID,Time,Position X,Position Y,Position Z\n"
                     + "".join(f"1,{value},{t},1.5,1.5,1.5\n" for t in range(T)))
    if md is not None:
        for col, val in ((f"{prefix}_{ct}_tracks_image_path", str(zpath)),
                         (f"{prefix}_{ct}_tracks_csv_path", str(cpath))):
            if col not in md.columns:
                md[col] = None
            md[col] = md[col].astype("object")
            md.loc[md["sample_name"] == sample, col] = val
    return zpath


def make_segments(out_dir, sample, ct, T=5, zyx=(4, 8, 8), md=None, prefix="im", journal=True,
                  value=3):
    """A complete segments zarr (+ a complete APOC-style journal) and its metadata column."""
    import zarr

    p = segments_path(out_dir, sample, ct)
    write_label_zarr(p, T, zyx)
    arr = zarr.open_array(str(p), mode="r+")
    for t in range(T):
        f = np.zeros(zyx, np.uint16)
        f[:CUBE, :CUBE, :CUBE] = value
        arr[t] = f
    if journal:
        from behav3d.preprocessing.segmentation.segment_journal import (journal_path, new_journal,
                                                                         write_journal)

        write_journal(journal_path(p), new_journal("synthetic", (T,) + tuple(zyx), "uint16",
                                                  done=list(range(T))))
    if md is not None:
        col = f"{prefix}_{ct}_segments_image_path"
        if col not in md.columns:
            md[col] = None
        md[col] = md[col].astype("object")
        md.loc[md["sample_name"] == sample, col] = str(p)
    return p


def record_edits(tracked_path, frames, when):
    """Add an edit record through the real API (``manual_edits.record_save``)."""
    from behav3d.core.manual_edits import record_save

    return record_save(tracked_path, list(frames), now=when)


def corrupt_record(tracked_path):
    """Set the record attribute to invalid JSON text (an unreadable record)."""
    import zarr

    from behav3d.core.manual_edits import RECORD_KEY

    zarr.open(str(tracked_path), mode="r+").attrs[RECORD_KEY] = "{not json"


def raw_record(tracked_path):
    """The record attribute as stored (``None`` when absent)."""
    import zarr

    from behav3d.core.manual_edits import RECORD_KEY

    attrs = dict(zarr.open(str(tracked_path), mode="r").attrs)
    return attrs.get(RECORD_KEY)


def rec_field(record, name):
    """A field of an ``EditRecord`` (attribute) or of the stored JSON object (key) - assumption 2."""
    if record is None:
        return None
    if isinstance(record, dict):
        return record.get(name)
    return getattr(record, name, None)


def tree_digest(path):
    """sha256 over every file below ``path`` (names and bytes); ``None`` when it does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        h.update(str(f.relative_to(path) if path.is_dir() else f.name).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def digests(paths):
    return {str(p): tree_digest(p) for p in paths}


# ─────────────────────────────────────────────────────────────────────────────
# Fake Cellpose-SAM sidecar
# ─────────────────────────────────────────────────────────────────────────────
def fake_sidecar_config(output_dir, frame_s=0.05, silent_s=0.0, ready_delay=0.0):
    """Timing of the fake sidecar: ``silent_s`` seconds of no output before ``ready``."""
    p = Path(output_dir) / "fake_sidecar.json"
    p.write_text(json.dumps({"frame_s": frame_s, "silent_s": silent_s, "ready_delay": ready_delay}))
    return p


def install_fake_sidecar(monkeypatch):
    """Point Cellpose-SAM at this file as its worker script and at this interpreter."""
    from behav3d.preprocessing.segmentation import cellpose_sam_prediction as cps

    monkeypatch.setattr(cps, "_WORKER", Path(__file__).resolve())
    monkeypatch.setattr(cps, "_ensure_sidecar", lambda *a, **k: Path(sys.executable))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")


def _fake_sidecar_main(job_path):
    import zarr

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_zarr = Path(job["out_zarr"])
    cfg_path = out_zarr.parents[2] / "fake_sidecar.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    frame_s = float(cfg.get("frame_s", 0.05))
    if cfg.get("silent_s"):
        time.sleep(float(cfg["silent_s"]))
    if cfg.get("ready_delay"):
        time.sleep(float(cfg["ready_delay"]))

    def emit(**ev):
        sys.stdout.write(json.dumps(ev) + "\n")
        sys.stdout.flush()

    emit(event="ready", device="cpu", gpu=False, model=job.get("model_name", "cpsam"),
         cellpose_version="fake")
    tps = list(job.get("timepoints") or [])
    arr = zarr.open_array(str(out_zarr), mode="r+")
    for n, t in enumerate(tps, start=1):
        time.sleep(frame_s)
        f = np.zeros(arr.shape[1:], dtype=arr.dtype)
        f[:CUBE, :CUBE, :CUBE] = int(t) + 1
        arr[int(t)] = f
        emit(event="progress", t=int(t), n_done=n, total=len(tps), n_objects=1,
             seconds=frame_s, peak_vram_mb=None)
    emit(event="done", n_done=len(tps))


if __name__ == "__main__":  # the fake Cellpose-SAM sidecar
    _fake_sidecar_main(sys.argv[1])
    sys.exit(0)
