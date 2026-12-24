"""Live-run contract of the APOC and ConvPaint backends (T11; spec R-12, R-14, R-16).

``events`` (RunEvents) and ``stop`` (StopRequest) per build-plan interface 2:
* ``sample_started`` only for samples with work, with the raw path and axis order as read, the
  label arrays written and the timepoints done before this run; numbered among those samples;
* ``timepoint_done`` in order, once every array of t (cell types, masks, death) is journalled;
* ``stop`` is checked after model load, before each sample and after each timepoint; finished
  timepoints stay, the partial sample gets no metadata path, Skip & Resume finishes it;
* a recreated output's metadata path is cleared until the sample completes;
* outputs are identical with events on and off; the frame prefetch still reads each frame once.

Synthetic data only. APOC runs on the OpenCL CPU device (skipped without one). ConvPaint uses a
deterministic fake model (``segment_per_z`` replaced), so no model file or GPU is needed.
"""
import shutil
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _apoc_synth import opencl_available, segmentation_project, sphere_stack, train_synthetic_classifiers

T = 4
# 16 z-planes: on the OpenCL CPU device (PoCL) a thinner stack is not reproducible run to run
# (one voxel of the last plane flips with 8 planes, events or not) and 10 planes crashed PoCL
# while computing the training features. 16 planes gave identical outputs in every repeat.
SHAPE = (16, 32, 32)
CELL_TYPES = ["organoid", "tcell"]
PATH_COLS = {"organoid": "or_organoid_segments_image_path", "tcell": "im_tcell_segments_image_path"}


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
class Recorder:
    """RunEvents that keeps one ordered log; ``on_done(sample, t)`` runs inside the hook."""

    def __init__(self, on_done=None):
        self.log = []
        self.lock = threading.Lock()
        self.on_done = on_done

    def sample_started(self, start):
        with self.lock:
            self.log.append(("start", start.sample, start))

    def timepoint_done(self, sample, t, cell_type=None):
        with self.lock:
            self.log.append(("done", sample, int(t), cell_type))
        if self.on_done is not None:
            self.on_done(sample, int(t))

    def sample_finished(self, sample, cell_type=None):
        with self.lock:
            self.log.append(("finished", sample, cell_type))

    def starts(self):
        return [e[2] for e in self.log if e[0] == "start"]

    def done_of(self, sample):
        return [e[2] for e in self.log if e[0] == "done" and e[1] == sample]

    def finished(self):
        return [e[1] for e in self.log if e[0] == "finished"]


def stop_at(stop, sample, t):
    """``on_done`` hook that requests a stop once (sample, t) is done."""
    def hook(s, tt):
        if (s, tt) == (sample, t):
            stop.request()
    return hook


def _journal(path):
    from behav3d.preprocessing.segmentation.segment_journal import journal_path, read_journal

    return read_journal(journal_path(path)) or {}


def _done(path):
    return set(_journal(path).get("done") or ())


def outputs(root, samples):
    """``{file name: array}`` and ``{file name: journal}`` of every output zarr of ``samples``."""
    import zarr

    arrays, journals = {}, {}
    for s in samples:
        for p in sorted((Path(root) / "images" / s).glob("*.zarr")):
            arrays[p.name] = np.asarray(zarr.open(str(p), mode="r"))
            journals[p.name] = _journal(p)
    return arrays, journals


def assert_same_outputs(a, b):
    (arr_a, jr_a), (arr_b, jr_b) = a, b
    assert sorted(arr_a) == sorted(arr_b) and arr_a
    for name in arr_a:
        assert arr_a[name].dtype == arr_b[name].dtype, name
        assert np.array_equal(arr_a[name], arr_b[name]), f"{name} differs"
        assert jr_a[name] == jr_b[name], f"{name} journal differs"


def seg_path(root, sample, ct):
    return Path(root) / "images" / sample / f"{sample}_{ct}_segments.zarr"


def dead_path(root, sample):
    return Path(root) / "images" / sample / f"{sample}_mask_dead.zarr"


def all_arrays(root, sample, dead=True):
    img = Path(root) / "images" / sample
    names = [f"{sample}_{ct}_{kind}.zarr" for ct in CELL_TYPES for kind in ("segments", "mask")]
    if dead:
        names.append(f"{sample}_mask_dead.zarr")
    return [img / n for n in names]


def check_start(st, root, md, sample, index, n, dead=True):
    row = md[md["sample_name"] == sample].iloc[0]
    assert st.sample == sample
    assert Path(st.raw_path) == Path(row["raw_image_path"])
    assert st.axis_order == "TCZYX"
    assert tuple(st.t_range) == (0, T - 1)
    want = {ct: seg_path(root, sample, ct) for ct in CELL_TYPES}
    if dead:
        want["dead mask"] = dead_path(root, sample)
    assert {k: Path(v) for k, v in st.label_paths.items()} == want
    assert (st.index, st.n_samples) == (index, n)
    assert st.cell_type is None


def journalled_at_done(rec, root, dead=True):
    """``on_done`` hook: when done(t) arrives, every array of the sample has t journalled."""
    problems = []

    def hook(sample, t):
        for p in all_arrays(root, sample, dead):
            if t not in _done(p):
                problems.append(f"done({sample}, {t}) before {p.name} had t journalled")
    return hook, problems


def scan(md, root):
    from behav3d.core.run_plan import RunPlan, scan_segmentation_items

    return RunPlan.skip_existing(scan_segmentation_items(md, str(root), CELL_TYPES, include_mask=True,
                                                         include_dead=True))


# ─────────────────────────────────────────────────────────────────────────────
# APOC (OpenCL CPU device)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def apoc_cpu():
    """Run APOC on the OpenCL CPU device for this module; restore the previous device after."""
    if not opencl_available():
        pytest.skip("no OpenCL device: APOC cannot run")
    import pyclesperanto_prototype as cle

    if not cle.available_device_names(dev_type="cpu"):
        pytest.skip("no OpenCL CPU device")
    previous = cle.get_device().name
    cle.select_device(dev_type="cpu")
    yield
    cle.select_device(previous)


@pytest.fixture(scope="module")
def apoc_template(apoc_cpu, tmp_path_factory):
    """Raw spheres for s1, s2 and trained tcell / organoid / dead classifiers (built once)."""
    root = tmp_path_factory.mktemp("apoc_template")
    img, small, large = sphere_stack(n_timepoints=T, shape=SHAPE, seed=11)
    segmentation_project(root, img, sample_names=("s1", "s2"), with_dead=True)
    train_synthetic_classifiers(root / "images" / "PixelClassification", img, small, large)
    return root


def apoc_project(template, dest, samples=("s1", "s2")):
    shutil.copytree(template, dest)
    return segmentation_project(dest, None, sample_names=samples, with_dead=True)


def run_apoc(root, md, **kw):
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    return run_apoc_segmentation(str(root), md, "", **kw)


def test_apoc_events_order_and_outputs_identical_on_off(apoc_template, tmp_path):
    from behav3d.core.live_run import StopRequest

    on, off = tmp_path / "on", tmp_path / "off"
    md_on, md_off = apoc_project(apoc_template, on), apoc_project(apoc_template, off)
    rec = Recorder()
    rec.on_done, problems = journalled_at_done(rec, on)
    out_md_on = run_apoc(on, md_on, events=rec, stop=StopRequest())
    out_md_off = run_apoc(off, md_off)

    assert not problems, problems
    assert [(e[0], e[1]) + ((e[2],) if e[0] == "done" else ()) for e in rec.log] == [
        ("start", "s1"), *[("done", "s1", t) for t in range(T)], ("finished", "s1"),
        ("start", "s2"), *[("done", "s2", t) for t in range(T)], ("finished", "s2"),
    ]
    starts = rec.starts()
    check_start(starts[0], on, md_on, "s1", 0, 2)
    check_start(starts[1], on, md_on, "s2", 1, 2)
    assert all(st.done == frozenset() for st in starts)
    assert_same_outputs(outputs(on, ("s1", "s2")), outputs(off, ("s1", "s2")))
    for s in ("s1", "s2"):
        for ct, col in PATH_COLS.items():
            assert out_md_on.loc[out_md_on["sample_name"] == s, col].iloc[0] == str(seg_path(on, s, ct))
            assert out_md_off.loc[out_md_off["sample_name"] == s, col].iloc[0] == str(seg_path(off, s, ct))


def test_apoc_stop_before_any_sample_touches_nothing(apoc_template, tmp_path):
    from behav3d.core.live_run import StopRequest

    md = apoc_project(apoc_template, tmp_path / "p")
    stop = StopRequest()
    stop.request()  # already set when the classifiers finish loading
    rec = Recorder()
    out = run_apoc(tmp_path / "p", md, events=rec, stop=stop)
    assert rec.log == []
    assert not list((tmp_path / "p" / "images").glob("s*/*.zarr")), "no output may be created"
    assert set(out["sample_name"]) == {"s1", "s2"}  # returns normally


def test_apoc_stop_mid_sample_then_resume_equals_uninterrupted(apoc_template, tmp_path):
    from behav3d.core.live_run import StopRequest

    run_dir, ref_dir = tmp_path / "run", tmp_path / "ref"
    md, md_ref = apoc_project(apoc_template, run_dir), apoc_project(apoc_template, ref_dir)
    stop = StopRequest()
    first = Recorder(on_done=stop_at(stop, "s1", 1))
    out = run_apoc(run_dir, md.copy(), events=first, stop=stop)

    assert first.done_of("s1") == [0, 1], first.log
    assert first.finished() == [] and [st.sample for st in first.starts()] == ["s1"]
    for p in all_arrays(run_dir, "s1"):
        assert _done(p) == {0, 1}, f"{p.name}: {sorted(_done(p))}"
    assert not (run_dir / "images" / "s2").exists(), "s2 must not be started"
    for col in PATH_COLS.values():
        if col in out:
            assert pd.isna(out.loc[out["sample_name"] == "s1", col].iloc[0]), f"partial s1 has no {col}"

    second = Recorder()
    run_apoc(run_dir, md.copy(), events=second, stop=StopRequest(), plan=scan(md, run_dir))
    starts = second.starts()
    assert [st.sample for st in starts] == ["s1", "s2"]
    assert starts[0].done == frozenset({0, 1}) and (starts[0].index, starts[0].n_samples) == (0, 2)
    assert starts[1].done == frozenset() and (starts[1].index, starts[1].n_samples) == (1, 2)
    assert second.done_of("s1") == [2, 3] and second.done_of("s2") == list(range(T))
    assert second.finished() == ["s1", "s2"]
    run_apoc(ref_dir, md_ref)
    assert_same_outputs(outputs(run_dir, ("s1", "s2")), outputs(ref_dir, ("s1", "s2")))


def test_apoc_only_samples_with_work_start_and_are_numbered(apoc_template, tmp_path):
    from behav3d.core.live_run import StopRequest

    root = tmp_path / "p"
    md = apoc_project(apoc_template, root)
    run_apoc(root, md[md["sample_name"] == "s1"].reset_index(drop=True))  # s1 complete
    rec = Recorder()
    run_apoc(root, md.copy(), events=rec, stop=StopRequest(), plan=scan(md, root))
    starts = rec.starts()
    assert [st.sample for st in starts] == ["s2"], "no sample_started for a sample without work"
    check_start(starts[0], root, md, "s2", 0, 1)
    assert rec.done_of("s1") == [] and rec.done_of("s2") == list(range(T))


def test_apoc_recreate_clears_paths_until_complete(apoc_template, tmp_path):
    from behav3d.core.live_run import StopRequest

    root = tmp_path / "p"
    md = run_apoc(root, apoc_project(apoc_template, root))
    for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
        assert md[col].notna().all(), f"precondition: {col} set for both samples"

    # Overwrite (outputs recreated) + stop in s1: s1's paths are cleared in the metadata passed
    # in and in the result; s2 was never started and keeps its paths.
    work = md.copy()
    stop = StopRequest()
    out = run_apoc(root, work, overwrite_existing=True, events=Recorder(on_done=stop_at(stop, "s1", 0)),
                   stop=stop)
    for table in (work, out):
        s1 = table[table["sample_name"] == "s1"].iloc[0]
        s2 = table[table["sample_name"] == "s2"].iloc[0]
        for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
            assert pd.isna(s1[col]), f"s1 {col} must be cleared: {s1[col]!r}"
            assert s2[col] == md[md["sample_name"] == "s2"].iloc[0][col], f"s2 {col} must stay"

    # A completed overwrite sets the paths again, as before.
    done = run_apoc(root, md.copy(), overwrite_existing=True)
    for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
        assert done[col].notna().all()

    # A sub-range overwrite rewrites frames in place (no recreate): the paths stay, also on stop.
    work = md.copy()
    stop = StopRequest()
    run_apoc(root, work, overwrite_existing=True, timepoint_range=(0, 2),
             events=Recorder(on_done=stop_at(stop, "s1", 0)), stop=stop)
    for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
        assert work[col].notna().all(), f"{col}: an array that is not recreated keeps its path"


def test_apoc_prefetch_reads_each_frame_once_on_the_worker(apoc_template, tmp_path, monkeypatch):
    from behav3d.core.live_run import StopRequest
    from behav3d.preprocessing.segmentation import apoc_segment

    reads = []
    real_load = apoc_segment.load_image

    class Recording:
        def __init__(self, arr, name):
            self.arr, self.name, self.shape = arr, name, arr.shape

        def __getitem__(self, t):
            reads.append((self.name, int(t), threading.current_thread() is threading.main_thread()))
            return self.arr[t]

    def load_image(path, *a, **k):
        return Recording(real_load(path, *a, **k), Path(path).stem)

    monkeypatch.setattr(apoc_segment, "load_image", load_image)
    root = tmp_path / "p"
    md = apoc_project(apoc_template, root)
    stop = StopRequest()
    run_apoc(root, md, events=Recorder(on_done=stop_at(stop, "s2", 1)), stop=stop)
    assert [t for s, t, _ in reads if s == "s1"] == list(range(T)), reads
    # t=2 of s2 was already prefetched when the stop came after t=1; nothing after it is read.
    assert [t for s, t, _ in reads if s == "s2"] == [0, 1, 2], reads
    assert not any(on_main for *_, on_main in reads), "frames are read on the prefetch thread"


def test_apoc_frame_reads_take_no_process_wide_dask_callback(apoc_template, tmp_path):
    """F1: napari registers its opportunistic dask cache in dask's process-wide
    ``Callback.active`` while it slices a dask layer (live preview, or any dask layer the user
    has open). The prefetch thread's frame reads must not run those callbacks: napari's cache is
    not thread-safe, and the KeyError it raised in the prefetch failed the run (K-14 apoc)."""
    from dask.callbacks import Callback

    from behav3d.core.live_run import StopRequest

    seen = []
    root = tmp_path / "p"
    md = apoc_project(apoc_template, root)
    with Callback(pretask=lambda key, dsk, state: seen.append(threading.current_thread().name)):
        run_apoc(root, md, events=Recorder(), stop=StopRequest())
    assert not seen, f"frame reads ran a process-wide dask callback on {sorted(set(seen))}"
    assert _done(seg_path(root, "s2", "tcell")) == set(range(T))


# ─────────────────────────────────────────────────────────────────────────────
# ConvPaint (fake model)
# ─────────────────────────────────────────────────────────────────────────────
def convpaint_project(root, monkeypatch, samples=("s1", "s2"), dead=True):
    """Raw spheres + a placeholder unified model (and death model) whose output is a fake."""
    from behav3d.preprocessing.segmentation import convpaint_segment as cps
    from behav3d.preprocessing.segmentation.convpaint_label_map import (build_label_map, save_label_map,
                                                                        unified_label_map_path,
                                                                        unified_model_path)

    root = Path(root)
    img, _small, _large = sphere_stack(n_timepoints=T, shape=SHAPE, seed=7)
    md = segmentation_project(root, img, sample_names=samples, with_dead=dead)
    pdir = root / "images" / "PixelClassification"
    pdir.mkdir(parents=True, exist_ok=True)
    unified_model_path(pdir).write_bytes(b"synthetic placeholder model")
    lm = build_label_map(["organoid", "tcell"])
    save_label_map(unified_label_map_path(pdir), lm)
    c2l = lm["celltype_to_label"]
    if dead:
        (pdir / "ConvPaintModel_Dead.pkl").write_bytes(b"synthetic placeholder death model")

    def fake_segment_per_z(model, frame, *a, **k):
        f = np.asarray(frame)
        if f.ndim == 3:
            f = f[None]
        out = np.ones(f.shape[1:], dtype=np.uint8)  # background = 1
        out[f[min(2, f.shape[0] - 1)] > 500] = int(c2l["organoid"])
        out[f[0] > 500] = int(c2l["tcell"])
        return out

    monkeypatch.setattr(cps, "_load_unified_model", lambda *a, **k: object())
    monkeypatch.setattr(cps, "_load_death_model", lambda *a, **k: object())
    monkeypatch.setattr(cps, "segment_per_z", fake_segment_per_z)
    return md


def run_convpaint(root, md, **kw):
    from behav3d.preprocessing.segmentation.convpaint_segment import run_convpaint_segmentation

    return run_convpaint_segmentation(str(root), md, "", **kw)


def test_convpaint_events_order_and_outputs_identical_on_off(tmp_path, monkeypatch):
    from behav3d.core.live_run import StopRequest

    on, off = tmp_path / "on", tmp_path / "off"
    md_on, md_off = convpaint_project(on, monkeypatch), convpaint_project(off, monkeypatch)
    rec = Recorder()
    rec.on_done, problems = journalled_at_done(rec, on)
    run_convpaint(on, md_on, events=rec, stop=StopRequest())
    run_convpaint(off, md_off)

    assert not problems, problems
    assert [(e[0], e[1]) + ((e[2],) if e[0] == "done" else ()) for e in rec.log] == [
        ("start", "s1"), *[("done", "s1", t) for t in range(T)], ("finished", "s1"),
        ("start", "s2"), *[("done", "s2", t) for t in range(T)], ("finished", "s2"),
    ]
    starts = rec.starts()
    check_start(starts[0], on, md_on, "s1", 0, 2)
    check_start(starts[1], on, md_on, "s2", 1, 2)
    assert_same_outputs(outputs(on, ("s1", "s2")), outputs(off, ("s1", "s2")))
    assert dead_path(on, "s1").exists(), "the death mask is part of the run"


def test_convpaint_stop_then_resume_equals_uninterrupted(tmp_path, monkeypatch):
    from behav3d.core.live_run import StopRequest

    run_dir, ref_dir = tmp_path / "run", tmp_path / "ref"
    md, md_ref = convpaint_project(run_dir, monkeypatch), convpaint_project(ref_dir, monkeypatch)

    # Stop before the first sample: nothing is created, no event.
    early = StopRequest()
    early.request()
    rec0 = Recorder()
    run_convpaint(run_dir, md.copy(), events=rec0, stop=early)
    assert rec0.log == [] and not list((run_dir / "images").glob("s*/*.zarr"))

    stop = StopRequest()
    first = Recorder(on_done=stop_at(stop, "s1", 2))
    out = run_convpaint(run_dir, md.copy(), events=first, stop=stop)
    assert first.done_of("s1") == [0, 1, 2] and first.finished() == []
    for p in all_arrays(run_dir, "s1"):
        assert _done(p) == {0, 1, 2}, f"{p.name}: {sorted(_done(p))}"
    assert not (run_dir / "images" / "s2").exists()
    for col in PATH_COLS.values():
        if col in out:
            assert pd.isna(out.loc[out["sample_name"] == "s1", col].iloc[0])

    second = Recorder()
    run_convpaint(run_dir, md.copy(), events=second, stop=StopRequest(), plan=scan(md, run_dir))
    starts = second.starts()
    assert [(st.sample, st.done, st.index, st.n_samples) for st in starts] == [
        ("s1", frozenset({0, 1, 2}), 0, 2), ("s2", frozenset(), 1, 2)]
    assert second.done_of("s1") == [3] and second.done_of("s2") == list(range(T))
    run_convpaint(ref_dir, md_ref)
    assert_same_outputs(outputs(run_dir, ("s1", "s2")), outputs(ref_dir, ("s1", "s2")))


def test_convpaint_recreate_clears_paths_until_complete(tmp_path, monkeypatch):
    from behav3d.core.live_run import StopRequest

    root = tmp_path / "p"
    md = run_convpaint(root, convpaint_project(root, monkeypatch))
    for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
        assert md[col].notna().all(), f"precondition: {col} set for both samples"
    work = md.copy()
    stop = StopRequest()
    out = run_convpaint(root, work, overwrite_existing=True,
                        events=Recorder(on_done=stop_at(stop, "s1", 0)), stop=stop)
    for table in (work, out):
        s1 = table[table["sample_name"] == "s1"].iloc[0]
        s2 = table[table["sample_name"] == "s2"].iloc[0]
        for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
            assert pd.isna(s1[col]), f"s1 {col} must be cleared: {s1[col]!r}"
            assert s2[col] == md[md["sample_name"] == "s2"].iloc[0][col], f"s2 {col} must stay"
    done = run_convpaint(root, md.copy(), overwrite_existing=True)
    for col in list(PATH_COLS.values()) + ["dead_mask_path"]:
        assert done[col].notna().all()


def test_convpaint_frame_reads_take_no_process_wide_dask_callback(tmp_path, monkeypatch):
    """F1: as for APOC, the prefetch thread's frame reads must not run the process-wide dask
    callbacks napari registers while it slices a dask layer (its cache is not thread-safe)."""
    from dask.callbacks import Callback

    from behav3d.core.live_run import StopRequest

    seen = []
    root = tmp_path / "p"
    md = convpaint_project(root, monkeypatch)
    with Callback(pretask=lambda key, dsk, state: seen.append(threading.current_thread().name)):
        run_convpaint(root, md, events=Recorder(), stop=StopRequest())
    assert not seen, f"frame reads ran a process-wide dask callback on {sorted(set(seen))}"
    assert _done(seg_path(root, "s2", "tcell")) == set(range(T))
