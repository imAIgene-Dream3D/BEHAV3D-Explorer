"""One forest pass for the class map and class probabilities (``apoc_forest``).

Synthetic spheres only. The program-patching tests run anywhere; the rest
need an OpenCL device and compare one pass against APOC's separate passes.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _apoc_synth import fit_classifier, opencl_available, sphere_stack  # noqa: E402

from behav3d.preprocessing.segmentation import apoc_forest  # noqa: E402
from behav3d.preprocessing.segmentation.apoc_forest import (  # noqa: E402
    _patched_program,
    forest_runner,
    n_classes_of,
    segments_of,
)

needs_gpu = pytest.mark.skipif(not opencl_available(), reason="no OpenCL device for APOC")
SPEC = "original gaussian_blur=1 difference_of_gaussian=5 sobel_of_gaussian_blur=2"


def _program(n_classes):
    """APOC's own generated program for a tiny forest with ``n_classes`` classes (no GPU needed)."""
    from apoc._converter import RFC_to_OCL
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    X = rng.random((200, 3)).astype(np.float32)
    y = 1 + (X[:, 0] * n_classes).astype(int) % n_classes
    rf = RandomForestClassifier(max_depth=3, n_estimators=4, random_state=0).fit(X, y)
    return RFC_to_OCL(rf, 0)


def test_patched_program_adds_probability_outputs():
    src = _program(3)
    out = _patched_program(src, [2, 3])
    assert "IMAGE_out_TYPE out, IMAGE_p2_TYPE p2, IMAGE_p3_TYPE p3)" in out
    assert " WRITE_IMAGE (out, POS_out_INSTANCE(x,y,z,0), cls);" in out  # class map kept
    assert " float sum_s=s0 + s1 + s2;" in out
    assert " WRITE_IMAGE (p2, POS_p2_INSTANCE(x,y,z,0), s1 / sum_s);" in out
    assert " WRITE_IMAGE (p3, POS_p3_INSTANCE(x,y,z,0), s2 / sum_s);" in out
    assert out.rstrip().endswith("}")
    # the trees (vote sums) are untouched
    assert src.split(" float max_s=s0;")[0].replace("IMAGE_out_TYPE out)", "") == \
        out.split(" float max_s=s0;")[0].replace("IMAGE_out_TYPE out, IMAGE_p2_TYPE p2, IMAGE_p3_TYPE p3)", "")


def test_patched_program_rejects_bad_input():
    src = _program(2)
    with pytest.raises(ValueError, match="not in this classifier"):
        _patched_program(src, [3])
    with pytest.raises(ValueError, match="Unexpected"):
        _patched_program(src.replace("cls);", "cls + 0);"), [2])


# ---------------------------------------------------------------------------
# GPU: one pass equals APOC's separate passes
# ---------------------------------------------------------------------------

def _labels(small, large, n_classes, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.random(small.shape)
    lab = np.zeros(small.shape, np.uint8)
    lab[(~small & ~large) & (r < 0.02)] = 1
    lab[small & (r < 0.2)] = 2
    if n_classes == 3:
        lab[large & (r < 0.1)] = 3
    else:
        lab[large & (r < 0.05)] = 1
    return lab


def _features(img_t, channels):
    from behav3d.preprocessing.segmentation.apoc_features import FeatureCache

    return FeatureCache({c: img_t[c] for c in range(img_t.shape[0])}).features_for(channels, SPEC)


def _trained(tmp_path, n_classes, two_d=False):
    from apoc import PixelClassifier

    img, small, large = sphere_stack(2, (16, 64, 64), seed=3)
    if two_d:
        img, small, large = img[:, :, 8], small[:, 8], large[:, 8]
    lab = _labels(small[0], large[0], n_classes)
    feats = [np.asarray(f) for f in _features(img[0], [0, 1])]
    X, y = PixelClassifier._to_np(None, feats, lab)
    clf = fit_classifier(tmp_path / f"PixelClassifier_{n_classes}.cl", X, y, lab.ndim, SPEC,
                         ["Channel 0", "Channel 1"], max_depth=5, num_ensembles=30)
    return clf, _features(img[1], [0, 1])


@needs_gpu
@pytest.mark.parametrize("n_classes,two_d", [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize("with_prob", [True, False])
def test_one_pass_equals_separate_passes(tmp_path, n_classes, two_d, with_prob):
    from apoc import PixelClassifier

    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    clf, feats = _trained(tmp_path, n_classes, two_d)
    assert n_classes_of(clf.opencl_file) == n_classes
    classes = list(range(2, n_classes + 1))
    runner = forest_runner(clf, classes if with_prob else [])
    class_map, probs = runner.run(feats)
    assert runner.passes == 1

    plain = PixelClassifier(opencl_filename=str(clf.opencl_file), overwrite_classname="ObjectSegmenter")
    assert np.array_equal(np.asarray(class_map), np.asarray(plain.predict(features=list(feats))))
    for k in classes:
        clf.positive_class_identifier_from_file = k
        ref = np.asarray(clf.predict(features=list(feats)))
        assert np.array_equal(np.asarray(segments_of(class_map, k)), ref), k
        if with_prob:
            ref_p = np.asarray(_get_probability_classifier(clf, k).predict(features=list(feats)))
            np.testing.assert_allclose(np.asarray(probs[k]), ref_p, rtol=0, atol=1e-6)
        else:
            assert probs == {}
    clf.positive_class_identifier_from_file = 2


@needs_gpu
def test_runner_cache_follows_the_classifier_file(tmp_path):
    clf, feats = _trained(tmp_path, 2)
    first = forest_runner(clf, [2])
    assert forest_runner(clf, [2]) is first
    assert os.path.exists(first.program_path)
    # A newer file version (retrained, or a header edit) gets a new program; the old one is deleted.
    st = os.stat(clf.opencl_file)
    os.utime(clf.opencl_file, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    second = forest_runner(clf, [2])
    assert second is not first
    assert not os.path.exists(first.program_path)
    assert forest_runner(clf, []).program_path == str(clf.opencl_file)  # nothing to patch
    apoc_forest.clear_cache()
    assert not os.path.exists(second.program_path)


@needs_gpu
def test_preview_runs_each_classifier_once_per_timepoint(tmp_path, monkeypatch):
    """predict_multi: one forest pass per classifier per timepoint, same outputs as two passes."""
    from behav3d.preprocessing.segmentation.apoc_features import (
        PredictionJob,
        _predict_per_output,
        predict_multi,
    )
    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    clf, _feats = _trained(tmp_path, 2)
    img, _s, _l = sphere_stack(3, (16, 64, 64), seed=5)
    channel_images = {c: img[:, c] for c in range(3)}
    job = PredictionJob("tcell", clf, [0, 1], SPEC, prob_clf=_get_probability_classifier(clf))

    passes = []
    real_run = apoc_forest.ForestRunner.run
    monkeypatch.setattr(apoc_forest.ForestRunner, "run",
                        lambda self, f: passes.append(1) or real_run(self, f))
    out = predict_multi(channel_images, [job])
    assert len(passes) == 3  # 3 timepoints × 1 pass

    for t in range(3):
        lab, prb = _predict_per_output(job, _features(img[t], [0, 1]))["tcell"]
        assert np.array_equal(out["tcell"][0][t], lab)
        np.testing.assert_allclose(out["tcell"][1][t], prb, rtol=0, atol=1e-6)


@needs_gpu
def test_shared_job_gives_every_class(tmp_path):
    from behav3d.preprocessing.segmentation.apoc_features import PredictionJob, predict_multi

    clf, _feats = _trained(tmp_path, 3)
    img, _s, _l = sphere_stack(2, (16, 64, 64), seed=6)
    channel_images = {c: img[:, c] for c in range(3)}
    job = PredictionJob("shared", clf, [0, 1], SPEC, prob_clf=True, classes={"tcell": 2, "organoid": 3})
    out = predict_multi(channel_images, [job])
    assert list(out) == ["tcell", "organoid"]
    for name, k in (("tcell", 2), ("organoid", 3)):
        assert out[name][0].shape == (2, 16, 64, 64) and out[name][1].dtype == np.float32
        for t in range(2):
            clf.positive_class_identifier_from_file = k
            ref = np.asarray(clf.predict(features=list(_features(img[t], [0, 1])))).astype(np.int16)
            assert np.array_equal(out[name][0][t], ref), (name, t)
    clf.positive_class_identifier_from_file = 2
