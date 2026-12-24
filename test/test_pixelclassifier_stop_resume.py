"""Pixel Classifier backend: Stop, resume and live-run events (spec R-12, R-13, R-14, R-16, R-25).

``run_pixel_classifier_segmentation`` on synthetic data only. The feature extractor, the
classifier files and ``predict_segmenter`` are replaced by small deterministic fakes, so
the tests exercise the backend's own logic (worker pool, ``.seg_done`` markers, metadata,
events) in a fraction of a second per run. Raw channel 1 holds the timepoint (10 + t),
so a fake classifier knows which timepoint it works on.

The last test checks that ``manual_edits.pc_cell_types_rewritten`` (the mirror the
manual-edit warning uses) agrees with what the backend really rewrites.
"""
import multiprocessing
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ZYX = (4, 16, 16)
CTS = ("organoid", "tcell")
PATH_COL = {"organoid": "or_organoid_segments_image_path", "tcell": "im_tcell_segments_image_path"}
# Small objects: no opening, low EDT threshold and size minimum (defaults are for real data).
PARAMS = dict(
    organoid_edt_thresholds={"organoid": 1.0}, immune_edt_thresholds={"tcell": 1.0},
    organoid_segment_size_mins={"organoid": 5}, immune_segment_size_mins={"tcell": 5},
    organoid_opening_nr_pixels={"organoid": 0}, immune_opening_nr_pixels={"tcell": 0},
)


# ─────────────────────────────────────────────────────────────────────────────
# synthetic project and fakes
# ─────────────────────────────────────────────────────────────────────────────
def _raw(T):
    """(T, 3, Z, Y, X): ch0 a small cube that moves with t (tcell), ch1 = 10 + t, ch2 a large cube."""
    img = np.zeros((T, 3) + ZYX, dtype=np.uint16)
    for t in range(T):
        y0 = 1 + (t % 6)
        img[t, 0, 1:3, y0:y0 + 4, 2:6] = 1000
        img[t, 1] = 10 + t
        img[t, 2, :, 6:14, 6:14] = 1000
    return img


@pytest.fixture
def fakes(monkeypatch):
    """Fake features (the raw channels), classifiers (one raw channel each) and prediction."""
    from behav3d.preprocessing.segmentation import napari_pixelclassifier as npc

    hooks = SimpleNamespace(on_predict=None, delay=0.0)
    channel = {"Organoid": 2, "Tcell": 0, "Death": 0}

    def load(path):
        return SimpleNamespace(n_jobs=-1, channel=channel[Path(path).stem.replace("PixelClassifier_", "")])

    def features(image):
        return np.moveaxis(np.asarray(image, dtype=np.float32), 0, -1)

    def predict(feats, clf):
        if hooks.on_predict is not None:
            hooks.on_predict(int(round(float(feats[0, 0, 0, 1]))) - 10)
        if hooks.delay:
            time.sleep(hooks.delay)
        return np.where(feats[..., clf.channel] > 500, 2, 1).astype(np.uint8)

    monkeypatch.setattr(npc, "joblib", SimpleNamespace(load=load))
    monkeypatch.setattr(npc, "make_features", lambda *a, **k: features)
    monkeypatch.setattr(npc, "future", SimpleNamespace(predict_segmenter=predict))
    return hooks


class Project:
    """An output folder with raw zarrs, empty classifier files and metadata."""

    def __init__(self, root, samples=("s1",), T=6, with_dead=False):
        from _apoc_synth import segmentation_project

        self.root = Path(root)
        self.T = T
        self.md = segmentation_project(self.root, _raw(T), sample_names=samples, with_dead=with_dead)
        if with_dead:
            self.md["dead_mask_path"] = pd.Series([pd.NA] * len(self.md), dtype="object")
        pdir = self.root / "images" / "PixelClassification"
        pdir.mkdir(parents=True, exist_ok=True)
        for name in ("Organoid", "Tcell", "Death"):
            (pdir / f"PixelClassifier_{name}.joblib").write_bytes(b"")
        self.csv = self.root / "metadata.csv"

    def img_dir(self, s):
        return self.root / "images" / s

    def seg(self, s, ct):
        return self.img_dir(s) / f"{s}_{ct}_segments.zarr"

    def markers(self, s):
        return {int(p.name.split("_")[-1]) for p in self.img_dir(s).glob(".seg_done_*")}

    def processing(self, s):
        return (self.img_dir(s) / ".seg_processing").exists()

    def items(self, md=None):
        from behav3d.core.run_plan import scan_pixelclassifier_items

        return scan_pixelclassifier_items(self.md if md is None else md, str(self.root), list(CTS))

    def run(self, md=None, csv=False, **kw):
        from behav3d.preprocessing.segmentation.napari_pixelclassifier import run_pixel_classifier_segmentation

        kw.setdefault("n_workers", 1)
        return run_pixel_classifier_segmentation(
            output_dir=str(self.root), metadata=(self.md if md is None else md).copy(),
            metadata_csv_path=str(self.csv) if csv else None, log_callback=lambda *_: None,
            **{**PARAMS, **kw})

    def outputs(self):
        import zarr

        out = {}
        for s in self.md["sample_name"]:
            for p in sorted(self.img_dir(s).glob("*.zarr")):
                out[p.name] = np.asarray(zarr.open(str(p), mode="r"))
        return out


class Recorder:
    """``RunEvents`` that records every call (in one list, in order) and can react to done."""

    def __init__(self, on_done=None):
        self.log = []
        self.starts = []
        self.on_done = on_done

    def sample_started(self, start):
        self.starts.append(start)
        self.log.append(("start", start.sample, None))

    def timepoint_done(self, sample, t, cell_type=None):
        self.log.append(("done", sample, int(t)))
        if self.on_done is not None:
            self.on_done(sample, int(t))

    def sample_finished(self, sample, cell_type=None):
        self.log.append(("finished", sample, None))

    def done_of(self, sample):
        return [t for kind, s, t in self.log if kind == "done" and s == sample]

    @property
    def finished(self):
        return [s for kind, s, _t in self.log if kind == "finished"]


def _equal(a, b):
    assert set(a) == set(b) and a, (sorted(a), sorted(b))
    for name in a:
        assert np.array_equal(a[name], b[name]), f"{name} differs"


def _frame_any(path, t):
    import zarr

    return bool(np.any(zarr.open(str(path), mode="r")[t]))


# ─────────────────────────────────────────────────────────────────────────────
# events (R-12)
# ─────────────────────────────────────────────────────────────────────────────
def test_events_report_each_timepoint_once_after_all_its_arrays(tmp_path, fakes):
    """R-12: with 2 workers every t is reported once, out of order allowed, only after every
    label array of t (both cell types and the dead mask) and its marker are written; the
    sample start names what the run reads and writes; outputs equal a run without events;
    a run with nothing to do reports nothing."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan

    T, samples = 6, ("s1", "s2")
    on = Project(tmp_path / "on", samples, T, with_dead=True)
    off = Project(tmp_path / "off", samples, T, with_dead=True)
    fakes.delay = 0.01
    problems = []

    def on_done(sample, t):
        if not (on.img_dir(sample) / f".seg_done_{t:06d}").exists():
            problems.append(f"done({sample}, {t}) before its marker")
        start = [s for s in rec.starts if s.sample == sample][-1]
        for name, path in start.label_paths.items():
            if not _frame_any(path, t):
                problems.append(f"done({sample}, {t}) before its {name} frame")

    rec = Recorder(on_done)
    on.run(events=rec, stop=StopRequest(), n_workers=2)
    off.run(n_workers=2)
    assert not problems, problems
    for s in samples:
        assert Counter(rec.done_of(s)) == Counter(range(T)), (s, rec.done_of(s))
    order = [(kind, s) for kind, s, _t in rec.log if kind != "done"]
    assert order == [("start", "s1"), ("finished", "s1"), ("start", "s2"), ("finished", "s2")], order
    for i, (s, start) in enumerate(zip(samples, rec.starts)):
        assert start.raw_path == Path(on.md.loc[i, "raw_image_path"])
        assert start.axis_order == "TCZYX" and start.t_range == (0, T - 1)
        assert start.label_paths == {"organoid": on.seg(s, "organoid"), "tcell": on.seg(s, "tcell"),
                                     "dead mask": on.img_dir(s) / f"{s}_mask_dead.zarr"}
        assert start.done == frozenset() and (start.index, start.n_samples) == (i, 2)
    _equal(on.outputs(), off.outputs())

    rec2 = Recorder()
    on.run(events=rec2, stop=StopRequest(), plan=RunPlan.skip_existing(on.items()))
    assert rec2.log == [], "a sample without work must not be reported"


def test_sample_index_counts_only_samples_with_work(tmp_path, fakes):
    """The sample start places the sample among the samples the plan does not skip."""
    from behav3d.core.run_plan import ALL_CELL_TYPES, RunPlan

    p = Project(tmp_path / "p", ("s1", "s2", "s3"), T=2)
    plan = RunPlan.skip_existing(p.items()).excluding([("s2", ALL_CELL_TYPES)])
    rec = Recorder()
    p.run(events=rec, plan=plan)
    assert [(s.sample, s.index, s.n_samples) for s in rec.starts] == [("s1", 0, 2), ("s3", 1, 2)]
    assert not p.seg("s2", "tcell").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Stop (R-14, R-16)
# ─────────────────────────────────────────────────────────────────────────────
def test_stop_starts_no_new_timepoint_and_lets_those_in_progress_finish(tmp_path, fakes):
    """R-14: with 2 workers, a Stop at the third done timepoint lets at most the one other
    timepoint in progress finish; nothing runs after the return; the markers and the
    processing flag stay; the sample gets no metadata path and no "finished". R-16: Skip &
    Resume then processes only the rest and ends equal to an uninterrupted run."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan

    T = 8
    p = Project(tmp_path / "p", ("s1",), T)
    ref = Project(tmp_path / "ref", ("s1",), T)
    fakes.delay = 0.02
    started, lock = set(), threading.Lock()

    def note(t):
        with lock:
            started.add(t)

    fakes.on_predict = note
    stop = StopRequest()
    rec = Recorder(on_done=lambda s, t: stop.request() if len(rec.done_of(s)) == 3 else None)
    md = p.run(events=rec, stop=stop, n_workers=2)
    done = set(rec.done_of("s1"))
    assert 3 <= len(done) <= 4, f"done {sorted(done)}: more than the timepoints in progress"
    assert p.markers("s1") == done == started, (sorted(p.markers("s1")), sorted(done), sorted(started))
    time.sleep(0.3)
    assert p.markers("s1") == done, "a timepoint ran after the run returned"
    assert p.processing("s1") and rec.finished == []
    assert md[PATH_COL["tcell"]].isna().all() and md[PATH_COL["organoid"]].isna().all()
    for t in range(T):
        assert _frame_any(p.seg("s1", "tcell"), t) == (t in done), t

    fakes.on_predict = None
    rec2 = Recorder()
    p.run(md=md, events=rec2, stop=StopRequest(), plan=RunPlan.skip_existing(p.items(md)), n_workers=2)
    assert rec2.starts[0].done == frozenset(done)
    assert sorted(rec2.done_of("s1")) == sorted(set(range(T)) - done)
    assert not p.markers("s1") and not p.processing("s1") and rec2.finished == ["s1"]
    ref.run(n_workers=2)
    _equal(p.outputs(), ref.outputs())


def test_stop_before_the_first_sample_changes_nothing(tmp_path, fakes):
    """Stop requested before the run: no event, no output, metadata untouched."""
    from behav3d.core.live_run import StopRequest

    p = Project(tmp_path / "p", ("s1",), T=3)
    stop = StopRequest()
    stop.request()
    rec = Recorder()
    md = p.run(events=rec, stop=stop)
    assert rec.log == []
    assert not p.img_dir("s1").exists() or not list(p.img_dir("s1").glob("*.zarr"))
    pd.testing.assert_frame_equal(md, p.md)


def test_stop_after_a_sample_completes_it_and_starts_no_other(tmp_path, fakes):
    """A Stop on the last timepoint of s1: s1 is finished (markers removed, path set,
    "finished" reported); s2 never starts; the progress callback never says done."""
    from behav3d.core.live_run import StopRequest

    p = Project(tmp_path / "p", ("s1", "s2"), T=4)
    stop = StopRequest()
    rec = Recorder(on_done=lambda s, t: stop.request() if (s, t) == ("s1", 3) else None)
    texts = []
    md = p.run(events=rec, stop=stop, progress_cb=lambda i, n, text: texts.append(text))
    assert [s.sample for s in rec.starts] == ["s1"] and rec.finished == ["s1"]
    assert not p.markers("s1") and not p.processing("s1")
    assert md.loc[0, PATH_COL["tcell"]] == str(p.seg("s1", "tcell"))
    assert pd.isna(md.loc[1, PATH_COL["tcell"]])
    assert not p.seg("s2", "tcell").exists()
    assert "segmentation done" not in texts


def test_overwrite_clears_the_paths_until_the_sample_completes(tmp_path, fakes):
    """R-14: an Overwrite run stopped mid-sample leaves no segment or dead-mask path for that
    sample, in the returned metadata and in the CSV; Skip & Resume sets them again."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan

    p = Project(tmp_path / "p", ("s1",), T=4, with_dead=True)
    cols = [PATH_COL["organoid"], PATH_COL["tcell"], "dead_mask_path"]
    md_done = p.run(csv=True)
    assert all(isinstance(md_done.loc[0, c], str) for c in cols), md_done.loc[0, cols].tolist()

    stop = StopRequest()
    rec = Recorder(on_done=lambda s, t: stop.request())
    md_stop = p.run(md=md_done, csv=True, events=rec, stop=stop, plan=RunPlan.overwrite_all(p.items(md_done)))
    assert rec.done_of("s1") == [0]
    on_disk = pd.read_csv(p.csv)
    for c in cols:
        assert pd.isna(md_stop.loc[0, c]), f"{c} still set after the Stop"
        assert pd.isna(on_disk.loc[0, c]), f"{c} still in the CSV after the Stop"

    md_end = p.run(md=md_stop, csv=True, plan=RunPlan.skip_existing(p.items(md_stop)))
    assert md_end.loc[0, cols].tolist() == md_done.loc[0, cols].tolist()


def test_rebuild_clears_only_the_rebuilt_cell_type(tmp_path, fakes):
    """R-14: with a range, organoid segments of the wrong length are rebuilt; only their path
    is cleared, tcell and the dead mask keep theirs."""
    import zarr

    from behav3d.core.live_run import StopRequest

    T = 4
    p = Project(tmp_path / "p", ("s1",), T, with_dead=True)
    md_done = p.run()
    shutil.rmtree(p.seg("s1", "organoid"))
    zarr.open(str(p.seg("s1", "organoid")), mode="w", shape=(T - 1,) + ZYX, dtype="uint16")
    stop = StopRequest()
    rec = Recorder(on_done=lambda s, t: stop.request())
    md = p.run(md=md_done, events=rec, stop=stop, timepoint_range=(0, T - 1))
    assert set(rec.starts[0].label_paths) == {"organoid"}
    assert pd.isna(md.loc[0, PATH_COL["organoid"]])
    assert md.loc[0, PATH_COL["tcell"]] == md_done.loc[0, PATH_COL["tcell"]]
    assert md.loc[0, "dead_mask_path"] == md_done.loc[0, "dead_mask_path"]


def test_a_failing_timepoint_still_lets_the_others_run_then_raises(tmp_path, fakes):
    """As before this change: after an error the other timepoints still run (and are marked),
    then the error is raised; the sample keeps its markers and is not reported finished."""
    p = Project(tmp_path / "p", ("s1",), T=5)

    def fail_at_2(t):
        if t == 2:
            raise RuntimeError("synthetic failure at t 2")

    fakes.on_predict = fail_at_2
    rec = Recorder()
    with pytest.raises(RuntimeError, match="synthetic failure"):
        p.run(events=rec, n_workers=2)
    assert sorted(rec.done_of("s1")) == [0, 1, 3, 4]
    assert p.markers("s1") == {0, 1, 3, 4} and p.processing("s1")
    assert rec.finished == []


# ─────────────────────────────────────────────────────────────────────────────
# dask callbacks (F3)
# ─────────────────────────────────────────────────────────────────────────────
def test_worker_reads_take_no_process_wide_dask_callback(tmp_path, fakes):
    """F3: napari registers its dask cache in dask's process-wide ``Callback.active`` while it
    slices a dask layer on the GUI thread (any dask layer the user has open, preview on or off).
    That cache is not thread-safe; a worker's frame read that runs it can raise KeyError in
    ``Cache._posttask`` and fail the run. Here a process-wide callback raises whenever a thread
    other than the main one runs it, which makes that race deterministic: the raw reads (full
    run) and the mask reads (only_segment) must not run it, and the outputs must equal a run
    without the callback."""
    import dask
    from dask.callbacks import Callback

    T, samples = 4, ("s1",)
    off = Project(tmp_path / "off", samples, T, with_dead=True)
    on = Project(tmp_path / "on", samples, T, with_dead=True)
    from behav3d.io.images import load_image

    assert dask.is_dask_collection(load_image(on.md.loc[0, "raw_image_path"])), \
        "the backend must read a dask raw for this test to mean anything"
    main = threading.main_thread()
    seen = []

    def pretask(key, dsk, state):
        if threading.current_thread() is not main:
            seen.append(threading.current_thread().name)
            raise KeyError(("synthetic napari dask cache", key))

    off.run(n_workers=2)
    with Callback(pretask=pretask):
        on.run(n_workers=2)
    assert not seen, f"raw reads ran a process-wide dask callback on {sorted(set(seen))}"
    _equal(on.outputs(), off.outputs())
    assert not on.processing("s1") and all(_frame_any(on.seg("s1", "tcell"), t) for t in range(T))

    off.run(only_segment=True, n_workers=2)
    with Callback(pretask=pretask):
        on.run(only_segment=True, n_workers=2)
    assert not seen, f"mask reads ran a process-wide dask callback on {sorted(set(seen))}"
    _equal(on.outputs(), off.outputs())


# ─────────────────────────────────────────────────────────────────────────────
# R-25: resume with a timepoint subset
# ─────────────────────────────────────────────────────────────────────────────
def test_r25_subset_range_t2_7_resumes_exactly_the_missing_timepoints(tmp_path, fakes):
    """R-25: T=10, range t 2–7. Stop after t 3, resume and stop after t 5, resume to the end.
    Each resume processes only the missing timepoints (today's relative/absolute mix-up
    processed t 2, 3, 6, 7 and never 4, 5); the markers stay until all of t 2–7 are done;
    the result equals an uninterrupted run, and nothing outside the range is written."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan

    T, tr = 10, (2, 7)
    p = Project(tmp_path / "p", ("s1",), T)
    ref = Project(tmp_path / "ref", ("s1",), T)
    flags = []

    def stopping_at(t_stop):
        stop = StopRequest()

        def on_done(s, t):
            flags.append((t, p.processing(s), t in p.markers(s)))
            if t == t_stop:
                stop.request()

        return stop, Recorder(on_done)

    stop, r1 = stopping_at(3)
    p.run(events=r1, stop=stop, timepoint_range=tr)
    assert r1.done_of("s1") == [2, 3]
    assert p.markers("s1") == {2, 3} and p.processing("s1")

    stop, r2 = stopping_at(5)
    p.run(events=r2, stop=stop, timepoint_range=tr, plan=RunPlan.skip_existing(p.items()))
    assert r2.starts[0].done == frozenset({2, 3}) and r2.starts[0].t_range == tr
    assert r2.done_of("s1") == [4, 5]
    assert p.markers("s1") == {2, 3, 4, 5} and p.processing("s1"), "markers removed before t 2–7 were done"

    stop, r3 = stopping_at(None)
    p.run(events=r3, stop=stop, timepoint_range=tr, plan=RunPlan.skip_existing(p.items()))
    assert r3.starts[0].done == frozenset({2, 3, 4, 5})
    assert r3.done_of("s1") == [6, 7] and r3.finished == ["s1"]
    assert all(processing and marked for _t, processing, marked in flags), flags
    assert not p.markers("s1") and not p.processing("s1")

    ref.run(timepoint_range=tr)
    _equal(p.outputs(), ref.outputs())
    for t in range(T):
        assert _frame_any(p.seg("s1", "tcell"), t) == (2 <= t <= 7), t


def test_r25_markers_outside_the_range_do_not_hide_timepoints(tmp_path, fakes):
    """R-25: a full-range run stopped after t 1 leaves markers 0 and 1; resuming with range
    t 2–7 must process all of t 2–7 (today it skipped t 2 and 3, the positions 0 and 1)."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan

    p = Project(tmp_path / "p", ("s1",), T=10)
    stop = StopRequest()
    p.run(events=Recorder(on_done=lambda s, t: stop.request() if t == 1 else None), stop=stop)
    assert p.markers("s1") == {0, 1}
    rec = Recorder()
    p.run(events=rec, stop=StopRequest(), timepoint_range=(2, 7), plan=RunPlan.skip_existing(p.items()))
    assert rec.starts[0].done == frozenset()
    assert rec.done_of("s1") == [2, 3, 4, 5, 6, 7]
    for t in range(2, 8):
        assert _frame_any(p.seg("s1", "tcell"), t), t


# ─────────────────────────────────────────────────────────────────────────────
# Worker RAM (R-13)
# ─────────────────────────────────────────────────────────────────────────────
def test_preview_cache_is_left_out_of_the_worker_ram(tmp_path, fakes, monkeypatch, capsys):
    """R-13 (Scale): the preview's frame cache is subtracted from the available RAM before the
    number of workers is chosen; 0 keeps today's choice."""
    from behav3d.preprocessing.segmentation import napari_pixelclassifier as npc

    if not npc._HAS_PSUTIL:
        pytest.skip("psutil not installed: no RAM-based worker count")
    if multiprocessing.cpu_count() < 4:
        pytest.skip("needs at least 2 responsive workers (4 CPUs)")
    ram = 8 * 10**9
    monkeypatch.setattr(npc.psutil, "virtual_memory", lambda: SimpleNamespace(available=ram))
    p = Project(tmp_path / "p", ("s1",), T=2)
    capsys.readouterr()
    p.run(n_workers=2, overwrite_existing=True)
    assert "Starting parallel processing with 2 workers" in capsys.readouterr().out
    p.run(n_workers=2, overwrite_existing=True, preview_cache_bytes=ram)
    assert "Starting parallel processing with 1 workers" in capsys.readouterr().out


# ─────────────────────────────────────────────────────────────────────────────
# Parity with the manual-edit warning's mirror (B8)
# ─────────────────────────────────────────────────────────────────────────────
PARITY_CASES = [
    ("fresh", "all"), ("fresh", "range"), ("fresh", "overwrite"),
    ("complete", "all"), ("complete", "range"), ("complete", "overwrite"),
    ("complete", "only_segment"), ("complete", "only_tcell"),
    ("tcell_missing", "all"), ("tcell_missing", "range"), ("tcell_missing", "only_tcell"),
    ("stale_markers", "all"), ("stale_markers", "range"), ("stale_markers", "only_segment"),
    ("interrupted", "all"), ("interrupted", "range"), ("interrupted", "overwrite"),
    ("organoid_wrong_length", "all"), ("organoid_wrong_length", "range"),
    ("organoid_wrong_length", "only_segment"),
    ("organoid_unreadable", "all"), ("organoid_unreadable", "range"),
    ("organoid_elsewhere", "all"), ("organoid_elsewhere", "range"),
]
MODES = {
    "all": {},
    "range": {"timepoint_range": (1, 2)},
    "overwrite": {"overwrite_existing": True},
    "only_segment": {"only_segment": True},
    "only_tcell": {"only_cell_types": ["tcell"]},
}


def _put_state(p, state):
    """Put sample s1 of ``p`` into a named on-disk state; returns its metadata."""
    import zarr

    d = p.img_dir("s1")
    d.mkdir(parents=True, exist_ok=True)
    md = p.md.copy()

    def array(ct, kind="segments", n=p.T):
        a = zarr.open(str(d / f"s1_{ct}_{kind}.zarr"), mode="w", shape=(n,) + ZYX, chunks=(1,) + ZYX,
                      dtype="uint16" if kind == "segments" else "int16")
        if kind == "mask":
            a[:, 1:3, 4:12, 4:12] = 1
        a.attrs["parity_sentinel"] = state

    def complete(skip=()):
        for ct in CTS:
            if ct not in skip:
                array(ct)
                array(ct, "mask")

    if state == "complete":
        complete()
    elif state == "tcell_missing":
        complete(skip=("tcell",))
    elif state == "stale_markers":
        complete()
        (d / ".seg_done_000000").touch()
    elif state == "interrupted":
        complete(skip=("tcell",))
        (d / ".seg_processing").touch()
        (d / ".seg_done_000000").touch()
    elif state == "organoid_wrong_length":
        complete()
        array("organoid", n=p.T - 1)
    elif state == "organoid_unreadable":
        complete()
        shutil.rmtree(p.seg("s1", "organoid"))
        p.seg("s1", "organoid").mkdir()
    elif state == "organoid_elsewhere":
        complete(skip=("organoid",))
        other = p.root / "elsewhere" / "s1_organoid_segments.zarr"
        zarr.open(str(other), mode="w", shape=(p.T,) + ZYX, dtype="uint16")
        md[PATH_COL["organoid"]] = str(other)
    else:
        assert state == "fresh", state
    return md


def _fingerprint(path):
    import zarr

    if not path.exists():
        return None
    try:
        a = zarr.open(str(path), mode="r")
        return ("array", tuple(a.shape), a.attrs.get("parity_sentinel"))
    except Exception:
        return ("unreadable",)


def test_rewrite_decision_matches_the_manual_edit_mirror(tmp_path, fakes):
    """B8 parity: for every state × mode, the cell types whose segments the backend deletes,
    recreates or creates are exactly ``pc_cell_types_rewritten``'s answer (given what the
    warning reads from disk and the metadata). The backend keeps its own decision instead of
    calling the mirror, because calling it would change one case: a zarr group (or a read
    error that is not a ValueError) at a segments path makes the backend raise today, where
    the mirror counts it as rewritten (the warning is then on the safe side)."""
    from behav3d.core.manual_edits import pc_cell_types_rewritten

    mismatches = []
    for i, (state, mode) in enumerate(PARITY_CASES):
        p = Project(tmp_path / f"c{i}_{state}_{mode}", ("s1",), T=3)
        md = _put_state(p, state)
        kw = MODES[mode]
        cts = list(kw.get("only_cell_types") or CTS)
        img_dir = p.img_dir("s1")
        overwrite = bool(kw.get("overwrite_existing"))
        expected = pc_cell_types_rewritten(
            {ct: p.seg("s1", ct) for ct in cts}, (p.T,) + ZYX, overwrite,
            resuming=(not overwrite) and (img_dir / ".seg_processing").exists(),
            markers=any(img_dir.glob(".seg_done_*")),
            timepoint_range=kw.get("timepoint_range"),
            metadata_paths={ct: md[PATH_COL[ct]].iloc[0] for ct in cts if PATH_COL[ct] in md.columns},
            only_segment=bool(kw.get("only_segment")),
        )
        before = {ct: _fingerprint(p.seg("s1", ct)) for ct in cts}
        raised = None
        try:
            p.run(md=md, **kw)
        except Exception as exc:  # the backend refuses some states before touching anything
            raised = type(exc).__name__
        got = {ct for ct in cts if _fingerprint(p.seg("s1", ct)) != before[ct]}
        if got != set(expected):
            mismatches.append(f"{state}/{mode}: backend {sorted(got)} (raised {raised}), "
                              f"mirror {sorted(expected)}")
    assert not mismatches, "\n".join(mismatches)
