"""Speed of APOC with shared feature images vs the previous per-classifier features.

Synthetic spheres only (see ``_apoc_synth``): 3 channels, by default 30
example timepoints (10 samples × 3 examples) of 32 × 192 × 192, labels painted
on 2 of them. Two classifiers with the same 13 features per channel (``original``
plus Gauss, DoG, LoG and SoG at sigma 1, 5 and 15), forests of the widget's
default size (depth 5, 100 trees):

* tcell    — channels 0 + 1
* organoid — channels 1 + 2   (all 13 channel 1 features shared with tcell)

Rows (old vs new, after a warm-up, best of ``APOC_BENCH_REPEATS``):

1. training features — the previous training loop (each classifier computes its
   own features on each labelled timepoint) vs ``training_pixels_multi``;
2. labelled-only — featurising all example timepoints vs only the labelled
   ones (both per classifier, to show that effect alone);
3. preview — the previous preview loop (per classifier, every example
   timepoint) vs ``predict_multi``;
4. batch apply — ``run_apoc_segmentation(share_features=False)`` vs ``True``
   (Direct strategy, so the time is the classification, not post-processing).

Outputs are asserted equal; speeds are only printed, never asserted.

Run:  BEHAV3D_RUN_SLOW=1 python -m pytest test/test_apoc_feature_sharing_benchmark.py -s
Size: APOC_BENCH_T (30), APOC_BENCH_SHAPE ("32,192,192"), APOC_BENCH_SAMPLES (2),
      APOC_BENCH_APPLY_T (10), APOC_BENCH_REPEATS (3), APOC_BENCH_DEPTH (5),
      APOC_BENCH_TREES (100).
"""
import os
import shutil
import time

import numpy as np
import pytest

from _apoc_synth import (
    opencl_available,
    paint_labels,
    read_outputs,
    segmentation_project,
    sphere_stack,
    train_synthetic_classifiers,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not opencl_available(), reason="no OpenCL device for APOC"),
]

T = int(os.environ.get("APOC_BENCH_T", 30))
SHAPE = tuple(int(v) for v in os.environ.get("APOC_BENCH_SHAPE", "32,192,192").split(","))
N_SAMPLES = int(os.environ.get("APOC_BENCH_SAMPLES", 2))
APPLY_T = int(os.environ.get("APOC_BENCH_APPLY_T", 10))
REPEATS = int(os.environ.get("APOC_BENCH_REPEATS", 3))
DEPTH = int(os.environ.get("APOC_BENCH_DEPTH", 5))
TREES = int(os.environ.get("APOC_BENCH_TREES", 100))
PAINTED = [3, 17] if T > 17 else [0, T - 1]

FEATURES = " ".join(
    ["original"]
    + [f"{op}={s}" for op in ("gaussian_blur", "difference_of_gaussian",
                              "laplace_box_of_gaussian_blur", "sobel_of_gaussian_blur")
       for s in (1, 5, 15)]
)
JOBS = {
    "tcell": ([0, 1], FEATURES),
    "organoid": ([1, 2], FEATURES),
}


def _best_of(fn, repeats=REPEATS):
    """Warm up once (OpenCL kernel builds), then the best wall time of ``repeats`` runs."""
    result = fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


# ---------------------------------------------------------------------------
# The previous code paths (verbatim logic of BEHAV3D-Explorer 2250fcb, apoc_train.py)
# ---------------------------------------------------------------------------

def _old_feature_list(images, feature_string, t_idx, push_to_device=False):
    """``APOCTrainingWidget._generate_feature_list_for_timepoint`` before feature sharing."""
    import apoc

    features = []
    for img in images:
        img_t = np.asarray(img[t_idx]) if getattr(img, "ndim", 0) == 4 else np.asarray(img)
        generated = apoc.generate_feature_stack(img_t, feature_string)
        if push_to_device:
            features.extend(generated)
        else:
            features.extend(np.asarray(feat) for feat in generated)
    return features


def _old_training_pixels(channel_images, labels, all_timepoints=False):
    """The per-cell-type loop of ``_do_train`` before feature sharing: ``{ct: (X, y)}``, features computed."""
    from apoc import PixelClassifier

    out, n_computed = {}, 0
    for ct, (chs, spec) in JOBS.items():
        images = [channel_images[c] for c in chs]
        X_parts, y_parts = [], []
        for t in range(labels[ct].shape[0]):
            ann_t = labels[ct][t]
            if not all_timepoints and not np.any(ann_t):
                continue
            feats_t = _old_feature_list(images, spec, t)
            n_computed += len(feats_t)
            X_t, y_t = PixelClassifier._to_np(None, feats_t, ann_t)
            if X_t.size == 0 or y_t.size == 0:
                continue
            X_parts.append(X_t)
            y_parts.append(y_t)
        out[ct] = (np.concatenate(X_parts), np.concatenate(y_parts))
    return out, n_computed


def _old_preview(channel_images, classifiers):
    """``_predict_classifier_outputs`` before feature sharing, once per cell type."""
    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    out, n_computed = {}, 0
    for ct, clf in classifiers.items():
        images = [channel_images[c] for c in JOBS[ct][0]]
        prob_clf = _get_probability_classifier(clf)
        results, prob_results = [], []
        for t in range(images[0].shape[0]):
            feats_t = _old_feature_list(images, JOBS[ct][1], t, push_to_device=True)
            n_computed += len(feats_t)
            results.append(np.asarray(clf.predict(features=feats_t)).astype(np.int16))
            prob_results.append(np.asarray(prob_clf.predict(features=feats_t)).astype(np.float32))
        out[ct] = (np.stack(results), np.stack(prob_results))
    return out, n_computed


# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    import apoc

    root = tmp_path_factory.mktemp("apoc_bench")
    img, small, large = sphere_stack(T, SHAPE, seed=7)
    channel_images = {c: img[:, c] for c in range(img.shape[1])}
    truth = {"tcell": small, "organoid": large}
    labels = {ct: paint_labels(truth[ct], PAINTED, seed=i + 1) for i, ct in enumerate(JOBS)}
    pixelclass = root / "base" / "images" / "PixelClassification"
    paths = train_synthetic_classifiers(pixelclass, img, small, large, painted=PAINTED, jobs=JOBS,
                                        max_depth=DEPTH, num_ensembles=TREES)
    classifiers = {ct: apoc.ObjectSegmenter(opencl_filename=str(p)) for ct, p in paths.items()}
    return root, channel_images, labels, classifiers


def _row(name, old_s, new_s, old_n, new_n):
    return {"name": name, "old_s": old_s, "new_s": new_s, "old_n": old_n, "new_n": new_n}


ROWS = []


def test_training_features(bench):
    from behav3d.preprocessing.segmentation.apoc_features import TrainingJob, training_pixels_multi

    _root, channel_images, labels, _clfs = bench
    jobs = [TrainingJob(labels[ct], *JOBS[ct]) for ct in JOBS]
    stats = {}

    old_s, (old, old_n) = _best_of(lambda: _old_training_pixels(channel_images, labels))
    new_s, new = _best_of(lambda: training_pixels_multi(channel_images, jobs, stats=stats))
    for ct, (X, y, _nd) in zip(JOBS, new):
        assert np.array_equal(X, old[ct][0]) and np.array_equal(y, old[ct][1]), ct
    assert stats["timepoints"] == len(PAINTED)
    assert stats["requested"] == old_n  # same feature images asked for
    ROWS.append(_row(f"Training features ({len(PAINTED)} labelled timepoints)",
                     old_s, new_s, old_n, stats["computed"]))


def test_labelled_timepoints_only(bench):
    """Same per-classifier features, on every example timepoint vs only the labelled ones."""
    _root, channel_images, labels, _clfs = bench
    all_s, (_all, all_n) = _best_of(lambda: _old_training_pixels(channel_images, labels, all_timepoints=True))
    lab_s, (_lab, lab_n) = _best_of(lambda: _old_training_pixels(channel_images, labels))
    ROWS.append(_row(f"Features on all {T} timepoints vs the {len(PAINTED)} labelled",
                     all_s, lab_s, all_n, lab_n))


def test_preview(bench):
    from behav3d.preprocessing.segmentation.apoc_features import PredictionJob, predict_multi
    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    _root, channel_images, _labels, classifiers = bench
    jobs = [PredictionJob(ct, clf, JOBS[ct][0], JOBS[ct][1], prob_clf=_get_probability_classifier(clf))
            for ct, clf in classifiers.items()]
    stats = {}
    old_s, (old, old_n) = _best_of(lambda: _old_preview(channel_images, classifiers))
    new_s, new = _best_of(lambda: predict_multi(channel_images, jobs, stats=stats))
    for ct in classifiers:
        assert np.array_equal(new[ct][0], old[ct][0]), ct
        np.testing.assert_allclose(new[ct][1], old[ct][1], rtol=0, atol=1e-6)
    assert stats["requested"] == old_n
    ROWS.append(_row(f"Preview on {T} example timepoints", old_s, new_s, old_n, stats["computed"]))


def test_batch_apply(bench):
    from behav3d.preprocessing.segmentation import apoc_segment

    root, _channel_images, _labels, _clfs = bench
    img, _s, _l = sphere_stack(APPLY_T, SHAPE, seed=8)
    samples = tuple(f"s{i + 1}" for i in range(N_SAMPLES))
    strategies = {"tcell": "APOC (Direct Instance Segmentation)",
                  "organoid": "APOC (Direct Instance Segmentation)"}
    counts = {}

    def run(share):
        out = root / f"apply_{share}"
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(root / "base", out)
        md = segmentation_project(root / "raw_store", img, sample_names=samples, with_dead=False)
        stats = {"computed": 0, "requested": 0}
        real_clear = apoc_segment.FeatureCache.clear

        def counting_clear(self):
            stats["computed"] += self.computed
            stats["requested"] += self.requested
            return real_clear(self)

        apoc_segment.FeatureCache.clear = counting_clear
        try:
            t0 = time.perf_counter()
            apoc_segment.run_apoc_segmentation(out, md, "", per_ct_strategies=strategies, share_features=share)
            elapsed = time.perf_counter() - t0
        finally:
            apoc_segment.FeatureCache.clear = real_clear
        counts[share] = stats
        return elapsed, out

    run(False)  # warm-up
    old_s = min(run(False)[0] for _ in range(REPEATS))
    old_out = read_outputs(root / "apply_False", samples)
    new_s = min(run(True)[0] for _ in range(REPEATS))
    new_out = read_outputs(root / "apply_True", samples)
    assert set(old_out) == set(new_out)
    for name in old_out:
        assert np.array_equal(old_out[name], new_out[name]), name
    old_n = counts[True]["requested"]  # without sharing every classifier computes its own
    ROWS.append(_row(f"Batch apply ({N_SAMPLES} samples × {APPLY_T} timepoints)",
                     old_s, new_s, old_n, counts[True]["computed"]))
    assert old_n > counts[True]["computed"] > 0


def test_print_table(capsys):
    """Print the speed table (run last)."""
    if not ROWS:
        pytest.skip("no benchmark rows")
    lines = [
        "",
        f"APOC feature sharing — synthetic spheres, 3 channels, {T} example timepoints of {SHAPE}, "
        f"labels on {len(PAINTED)}",
        f"tcell ch0+1, organoid ch1+2, {len(FEATURES.split())} features per channel, "
        f"forests depth {DEPTH} × {TREES} trees",
        f"{'':58s} {'old s':>8s} {'new s':>8s} {'speed-up':>9s} {'feature images old → new':>26s}",
    ]
    for r in ROWS:
        speed = r["old_s"] / r["new_s"] if r["new_s"] > 0 else float("inf")
        lines.append(
            f"{r['name']:58s} {r['old_s']:8.2f} {r['new_s']:8.2f} {speed:8.2f}× "
            f"{r['old_n']:>12d} → {r['new_n']:<11d}"
        )
    with capsys.disabled():
        print("\n".join(lines))
