"""Acceptance checks on the real segmentation backends (spec R-12, R-16, R-25).

Synthetic sphere data (``test/_apoc_synth.py``) with classifiers trained in code:
* APOC: ``train_synthetic_classifiers`` (needs an OpenCL device; skipped otherwise);
* Pixel Classifier: a small scikit-learn random forest on the plugin's own features;
* ConvPaint: the model loader and ``segment_per_z`` replaced by a deterministic fake;
* Cellpose-SAM: the fake sidecar of ``_live_preview_synth``.

The backends get ``events=`` (a recorder implementing the ``RunEvents`` protocol) and ``stop=``
(``StopRequest``) per interface 2. New modules are imported inside each test.
"""
import shutil
import threading
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

import _live_preview_synth as syn


# ─────────────────────────────────────────────────────────────────────────────
# synthetic projects and runs (also used by other acceptance files)
# ─────────────────────────────────────────────────────────────────────────────
def opencl_ok():
    from _apoc_synth import opencl_available

    return opencl_available()


def require_pc():
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")


def _sphere_md(root, samples, T, shape=(10, 40, 40), seed=11, with_dead=False):
    from _apoc_synth import segmentation_project, sphere_stack

    img, small, large = sphere_stack(n_timepoints=T, shape=shape, seed=seed)
    md = segmentation_project(root, img, sample_names=samples, with_dead=with_dead)
    md["pixel_distance_xy"] = 1.0
    md["pixel_distance_z"] = 1.0
    return img, small, large, md


def _loader(root, md):
    from types import SimpleNamespace

    csv = Path(root) / "metadata.csv"
    md.to_csv(csv, index=False)
    return SimpleNamespace(metadata=md, output_dir=str(root), metadata_csv_path=str(csv),
                           _loaded_csv_path=str(csv),
                           behav3d_parameters={"paths": {"metadata_csv": str(csv)}, "apoc": {},
                                               "pixel_classifier": {}, "convpaint": {},
                                               "cellpose_sam": {"channel_selection": {"tcell": [0],
                                                                                      "organoid": [2]}}},
                           metadata_loaded=SimpleNamespace(connect=lambda *a, **k: None))


def pc_project(root, samples=("s1",), T=4):
    """Raw spheres + Pixel Classifier forests for tcell and organoid in images/PixelClassification."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    from behav3d.preprocessing.segmentation.napari_pixelclassifier import make_features

    root = Path(root)
    img, small, large, md = _sphere_md(root, samples, T, seed=5)
    feats = make_features(1.0, 1.0, verbose=False)(img[0].astype(np.float32))
    feats = feats.reshape(-1, feats.shape[-1])
    rng = np.random.default_rng(0)
    pick = rng.choice(feats.shape[0], size=min(4000, feats.shape[0]), replace=False)
    out = root / "images" / "PixelClassification"
    out.mkdir(parents=True, exist_ok=True)
    for ct, mask in (("tcell", small[0]), ("organoid", large[0])):
        y = np.where(mask.reshape(-1), 2, 1)[pick]
        clf = RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0, n_jobs=1)
        clf.fit(feats[pick], y)
        joblib.dump(clf, out / f"PixelClassifier_{ct.capitalize()}.joblib")
    return _loader(root, md)


def run_pc(loader, events=None, stop=None, plan=None, timepoint_range=None, n_workers=2, **kw):
    from behav3d.preprocessing.segmentation.napari_pixelclassifier import run_pixel_classifier_segmentation

    extra = {}
    if events is not None or stop is not None:
        extra = {"events": events, "stop": stop}
    run_pixel_classifier_segmentation(output_dir=loader.output_dir, metadata=loader.metadata.copy(),
                                      n_workers=n_workers, log_callback=lambda *_: None, plan=plan,
                                      timepoint_range=timepoint_range, **extra, **kw)
    return read_seg_outputs(loader.output_dir, tuple(loader.metadata["sample_name"]))


def apoc_project(root, samples=("s1",), T=4, with_dead=True):
    from _apoc_synth import train_synthetic_classifiers

    if not opencl_ok():
        pytest.skip("no OpenCL device: APOC cannot run")
    root = Path(root)
    img, small, large, md = _sphere_md(root, samples, T, with_dead=with_dead)
    train_synthetic_classifiers(root / "images" / "PixelClassification", img, small, large)
    return _loader(root, md)


def run_apoc(loader, events=None, stop=None, plan=None, **kw):
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    extra = {}
    if events is not None or stop is not None:
        extra = {"events": events, "stop": stop}
    run_apoc_segmentation(loader.output_dir, loader.metadata.copy(), "", plan=plan, **extra, **kw)
    return read_seg_outputs(loader.output_dir, tuple(loader.metadata["sample_name"]))


def convpaint_project(root, monkeypatch, samples=("s1",), T=4):
    """Raw spheres + a placeholder unified model whose ``segment_per_z`` is a deterministic fake."""
    from behav3d.preprocessing.segmentation import convpaint_segment as cps
    from behav3d.preprocessing.segmentation.convpaint_label_map import (build_label_map, save_label_map,
                                                                        unified_label_map_path,
                                                                        unified_model_path)

    root = Path(root)
    img, small, large, md = _sphere_md(root, samples, T, seed=7)
    pdir = root / "images" / "PixelClassification"
    pdir.mkdir(parents=True, exist_ok=True)
    unified_model_path(pdir).write_bytes(b"synthetic placeholder model")
    lm = build_label_map(["organoid", "tcell"])
    save_label_map(unified_label_map_path(pdir), lm)
    c2l = lm["celltype_to_label"]

    def fake_segment_per_z(model, frame, *a, **k):
        f = np.asarray(frame)
        if f.ndim == 3:
            f = f[None]
        out = np.ones(f.shape[1:], dtype=np.uint8)  # background = 1
        out[f[min(2, f.shape[0] - 1)] > 500] = int(c2l["organoid"])
        out[f[0] > 500] = int(c2l["tcell"])
        return out

    monkeypatch.setattr(cps, "_load_unified_model", lambda *a, **k: object())
    monkeypatch.setattr(cps, "segment_per_z", fake_segment_per_z)
    return _loader(root, md)


def run_convpaint(loader, events=None, stop=None, plan=None, **kw):
    from behav3d.preprocessing.segmentation.convpaint_segment import run_convpaint_segmentation

    extra = {}
    if events is not None or stop is not None:
        extra = {"events": events, "stop": stop}
    run_convpaint_segmentation(loader.output_dir, loader.metadata.copy(), "", plan=plan, **extra, **kw)
    return read_seg_outputs(loader.output_dir, tuple(loader.metadata["sample_name"]))


def read_seg_outputs(output_dir, samples):
    import zarr

    out = {}
    for s in samples:
        for p in sorted((Path(output_dir) / "images" / s).glob("*.zarr")):
            if p.name == f"{s}.zarr":
                continue
            out[p.name] = np.asarray(zarr.open(str(p), mode="r"))
    return out


class Recorder:
    """A ``RunEvents`` implementation that records the calls and checks what is on disk."""

    def __init__(self, on_done=None, on_start=None):
        self.lock = threading.Lock()
        self.starts = []
        self.done = []          # (sample, t, cell_type)
        self.finished = []
        self.problems = []
        self.on_done = on_done
        self.on_start = on_start
        self._paths = {}

    def sample_started(self, start):
        with self.lock:
            self.starts.append(start)
            self._paths[(start.sample, getattr(start, "cell_type", None))] = dict(start.label_paths)
        if self.on_start:
            self.on_start(start)

    def timepoint_done(self, sample, t, cell_type=None):
        with self.lock:
            self.done.append((sample, int(t), cell_type))
            paths = self._paths.get((sample, cell_type))
        if paths is None:
            self.problems.append(f"timepoint_done({sample}, {t}) before sample_started")
        if self.on_done:
            self.on_done(sample, int(t), cell_type)

    def sample_finished(self, sample, cell_type=None):
        with self.lock:
            self.finished.append((sample, cell_type))

    def done_of(self, sample, cell_type=None):
        return [t for s, t, c in self.done if s == sample and c == cell_type]


def _journal_done(path):
    from behav3d.preprocessing.segmentation.segment_journal import journal_path, read_journal

    j = read_journal(journal_path(path))
    return set(j.get("done") or ()) if j else set()


def _equal_outputs(a, b):
    assert set(a) == set(b) and a, (sorted(a), sorted(b))
    for k in a:
        assert np.array_equal(a[k], b[k]), f"{k} differs"


# ─────────────────────────────────────────────────────────────────────────────
# K-12
# ─────────────────────────────────────────────────────────────────────────────
def _check_in_order_after_all_arrays(rec, samples, T):
    """done(t) in order per sample; when it arrives every array of the sample has t journalled."""
    for s in samples:
        assert rec.done_of(s) == list(range(T)), f"{s}: done order {rec.done_of(s)}"


def test_k12_backend_events(tmp_path, monkeypatch):
    """K-12 · R-12 (A-4): APOC, ConvPaint (CPU) report sample_started and timepoint_done in order,
    after every array of t incl. the death frame is written; Pixel Classifier (2 workers) each t
    once after all cell types; Cellpose-SAM per (cell type, sample); sample_started only for
    samples with work; outputs identical with events on and off."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan, scan_pixelclassifier_items, scan_segmentation_items

    T, samples = 6, ("s1", "s2")
    failures = []

    def case(fn):
        try:
            fn()
        except pytest.skip.Exception:
            pass
        except AssertionError as e:
            failures.append(f"{fn.__name__}: {e}")

    def apoc():
        def check_on_disk(sample, t, _ct):
            for name, p in rec._paths[(sample, None)].items():
                if t not in _journal_done(p):
                    rec.problems.append(f"APOC done({sample},{t}) before {name} frame was journalled")

        rec = Recorder(on_done=check_on_disk)
        on = apoc_project(tmp_path / "apoc_on", samples, T)
        off_dir = tmp_path / "apoc_off"
        shutil.copytree(on.output_dir, off_dir)
        off = _loader(off_dir, on.metadata.copy())
        out_on = run_apoc(on, events=rec, stop=StopRequest())
        out_off = run_apoc(off)
        assert not rec.problems, rec.problems
        _check_in_order_after_all_arrays(rec, samples, T)
        assert [s.sample for s in rec.starts] == list(samples)
        st = rec.starts[0]
        assert st.axis_order == "TCZYX" and tuple(st.t_range) == (0, T - 1)
        assert Path(st.raw_path) == Path(on.metadata.loc[0, "raw_image_path"])
        assert "dead mask" in st.label_paths and {"tcell", "organoid"} <= set(st.label_paths)
        _equal_outputs(out_on, out_off)
        # second run, everything complete: no sample has work -> no sample_started
        rec2 = Recorder()
        items = scan_segmentation_items(on.metadata, on.output_dir, ["organoid", "tcell"], include_mask=True,
                                        include_dead=True)
        run_apoc(on, events=rec2, stop=StopRequest(), plan=RunPlan.skip_existing(items))
        assert rec2.starts == [], f"sample_started for samples without work: {[s.sample for s in rec2.starts]}"

    def convpaint():
        def check_on_disk(sample, t, _ct):
            for name, p in rec._paths[(sample, None)].items():
                if t not in _journal_done(p):
                    rec.problems.append(f"ConvPaint done({sample},{t}) before {name} was journalled")

        rec = Recorder(on_done=check_on_disk)
        on = convpaint_project(tmp_path / "cp_on", monkeypatch, samples, T)
        off = convpaint_project(tmp_path / "cp_off", monkeypatch, samples, T)
        out_on = run_convpaint(on, events=rec, stop=StopRequest())
        out_off = run_convpaint(off)
        assert not rec.problems, rec.problems
        _check_in_order_after_all_arrays(rec, samples, T)
        _equal_outputs(out_on, out_off)

    def pixel_classifier():
        require_pc()

        def check_marker(sample, t, _ct):
            marker = Path(on.output_dir) / "images" / sample / f".seg_done_{t:06d}"
            if not marker.exists():
                rec.problems.append(f"PC done({sample},{t}) before its .seg_done marker (all cell types)")

        rec = Recorder(on_done=check_marker)
        on = pc_project(tmp_path / "pc_on", samples, T)
        off = pc_project(tmp_path / "pc_off", samples, T)
        out_on = run_pc(on, events=rec, stop=StopRequest(), n_workers=2)
        out_off = run_pc(off, n_workers=2)
        assert not rec.problems, rec.problems
        for s in samples:
            c = Counter(rec.done_of(s))
            assert sorted(c) == list(range(T)) and set(c.values()) == {1}, f"{s}: {dict(c)}"
        _equal_outputs(out_on, out_off)
        rec2 = Recorder()
        items = scan_pixelclassifier_items(on.metadata, on.output_dir, ["organoid", "tcell"])
        run_pc(on, events=rec2, stop=StopRequest(), plan=RunPlan.skip_existing(items))
        assert rec2.starts == [], "no sample_started for samples without work"

    def cellpose_sam():
        from behav3d.preprocessing.segmentation.cellpose_sam_prediction import run_cellpose_sam_segmentation

        syn.install_fake_sidecar(monkeypatch)
        loader = syn.project(tmp_path / "sam", samples=samples, T=T, cell_types=(("tcell", "im"), ("tumor", "ot")))
        syn.fake_sidecar_config(loader.output_dir, frame_s=0.01)
        rec = Recorder()
        run_cellpose_sam_segmentation(loader.output_dir, loader.metadata.copy(), only_cell_types=["tcell", "tumor"],
                                      config=loader.behav3d_parameters, log_callback=lambda *_: None,
                                      events=rec, stop=StopRequest())
        passes = [(s.cell_type, s.sample) for s in rec.starts]
        assert passes == [("tcell", "s1"), ("tcell", "s2"), ("tumor", "s1"), ("tumor", "s2")], passes
        for ct in ("tcell", "tumor"):
            for s in samples:
                assert rec.done_of(s, ct) == list(range(T)), (ct, s, rec.done_of(s, ct))
        assert {tuple(s.label_paths) for s in rec.starts} == {("tcell",), ("tumor",)}

    for fn in (apoc, convpaint, pixel_classifier, cellpose_sam):
        case(fn)
    assert not failures, "\n".join(failures)


# ─────────────────────────────────────────────────────────────────────────────
# K-16
# ─────────────────────────────────────────────────────────────────────────────
def test_k16_resume_after_stop(tmp_path, monkeypatch):
    """K-16 · R-16 (A-5): APOC (CPU) and Pixel Classifier, T=10, stop after t=3, rerun with Skip &
    Resume -> only the remaining timepoints are processed; labels equal an uninterrupted run; the
    rerun's sample start already lists t 0..3 as done (what the preview shows at sample start)."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan, scan_pixelclassifier_items, scan_segmentation_items

    T = 10
    failures = []
    for kind in ("apoc", "pixel_classifier"):
        try:
            if kind == "apoc":
                proj, runner = apoc_project, run_apoc
                mk = lambda d: apoc_project(d, ("s1",), T)  # noqa: E731
                scan = lambda l: scan_segmentation_items(l.metadata, l.output_dir, ["organoid", "tcell"],  # noqa: E731
                                                         include_mask=True, include_dead=True)
            else:
                require_pc()
                runner = run_pc
                mk = lambda d: pc_project(d, ("s1",), T)  # noqa: E731
                scan = lambda l: scan_pixelclassifier_items(l.metadata, l.output_dir, ["organoid", "tcell"])  # noqa: E731
            stopped = mk(tmp_path / f"{kind}_stop")
            ref = mk(tmp_path / f"{kind}_ref")
            stop = StopRequest()

            def on_done(sample, t, _ct, stop=stop):
                if t == 3:
                    stop.request()

            first = Recorder(on_done=on_done)
            runner(stopped, events=first, stop=stop)
            done1 = set(first.done_of("s1"))
            assert {0, 1, 2, 3} <= done1, f"{kind}: first run {sorted(done1)}"
            assert len(done1) < T, f"{kind}: the stop was ignored"
            second = Recorder()
            out = runner(stopped, events=second, stop=StopRequest(), plan=RunPlan.skip_existing(scan(stopped)))
            done2 = set(second.done_of("s1"))
            assert done1.isdisjoint(done2), f"{kind}: re-segmented {sorted(done1 & done2)}"
            assert done1 | done2 == set(range(T)), f"{kind}: {sorted(done1)} + {sorted(done2)}"
            assert second.starts and set(second.starts[0].done) == done1, \
                f"{kind}: sample start done={sorted(second.starts[0].done) if second.starts else None}"
            _equal_outputs(out, runner(ref))
        except pytest.skip.Exception:
            continue
        except AssertionError as e:
            failures.append(str(e))
    assert not failures, "\n".join(failures)


# ─────────────────────────────────────────────────────────────────────────────
# K-25
# ─────────────────────────────────────────────────────────────────────────────
def test_k25_pc_subset_resume(tmp_path):
    """K-25 · R-25 (A-5): Pixel Classifier, T=10, range t 2–7, stop after t=3, rerun Skip & Resume ->
    frames 4–7 non-zero and equal to an uninterrupted run; markers deleted only once 2–7 are all
    done. Fails on today's relative/absolute timepoint mix-up."""
    from behav3d.core.live_run import StopRequest
    from behav3d.core.run_plan import RunPlan, scan_pixelclassifier_items

    require_pc()
    T, tr = 10, (2, 7)
    run = pc_project(tmp_path / "run", ("s1",), T)
    ref = pc_project(tmp_path / "ref", ("s1",), T)
    img_dir = Path(run.output_dir) / "images" / "s1"
    stop = StopRequest()
    first = Recorder(on_done=lambda s, t, c: stop.request() if t == 3 else None)
    run_pc(run, events=first, stop=stop, timepoint_range=tr, n_workers=1)
    assert (img_dir / ".seg_processing").exists(), "an interrupted range keeps its processing marker"
    markers_seen = []

    def on_done(sample, t, _ct):
        markers_seen.append(((img_dir / ".seg_processing").exists(), t))

    second = Recorder(on_done=on_done)
    items = scan_pixelclassifier_items(run.metadata, run.output_dir, ["organoid", "tcell"])
    out = run_pc(run, events=second, stop=StopRequest(), plan=RunPlan.skip_existing(items),
                 timepoint_range=tr, n_workers=1)
    done = set(first.done_of("s1")) | set(second.done_of("s1"))
    assert done == set(range(2, 8)), f"segmented {sorted(done)}, want t 2–7"
    assert all(present for present, _t in markers_seen), "markers deleted before t 2–7 were all done"
    assert not (img_dir / ".seg_processing").exists(), "markers removed after the full range"
    want = run_pc(ref, timepoint_range=tr, n_workers=1)
    for name in want:
        for t in range(4, 8):
            assert np.array_equal(out[name][t], want[name][t]), f"{name} t {t} differs"
    for t in range(4, 8):
        assert out["s1_tcell_segments.zarr"][t].any(), f"tcell segments frame {t} is empty"
    for t in (0, 1, 8, 9):
        assert not out["s1_tcell_segments.zarr"][t].any(), f"frame {t} is outside the range but written"
