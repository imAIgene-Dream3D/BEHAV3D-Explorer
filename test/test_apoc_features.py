"""APOC feature sharing, skip-unchanged retraining and settings stored in the classifier file.

Synthetic data only (spheres, see ``_apoc_synth``). Tests that need a real
OpenCL device are skipped when there is none; the counting tests replace
``apoc.generate_feature_stack`` and run anywhere.

Runs under pytest in the ``behav3d`` conda env.
"""
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

from _apoc_synth import (
    DEAD_FEATURES,
    JOBS,
    ORGANOID_FEATURES,
    TCELL_FEATURES,
    opencl_available,
    paint_labels,
    read_outputs,
    segmentation_project,
    sphere_stack,
    train_synthetic_classifiers,
)

features_mod = pytest.importorskip("behav3d.preprocessing.segmentation.apoc_features")
header_mod = pytest.importorskip("behav3d.preprocessing.segmentation.apoc_header")

from behav3d.preprocessing.segmentation.apoc_features import (  # noqa: E402
    FeatureCache,
    TrainingJob,
    feature_overlap,
    feature_tokens,
    training_pixels_multi,
)

needs_gpu = pytest.mark.skipif(not opencl_available(), reason="no OpenCL device for APOC")


# ---------------------------------------------------------------------------
# Counting tests (fake APOC, no GPU)
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_apoc(monkeypatch):
    """Replace ``apoc.generate_feature_stack`` with a counter.

    Each channel image is constant-valued (its value identifies the channel);
    feature ``k`` of a token is ``image * (k + 1)``, so features are distinct
    and deterministic. ``calls`` records ``(channel value, token)`` per feature computed.
    """
    import apoc

    calls = []

    def fake_generate_feature_stack(image, spec):
        # Like APOC, ``gaussian_blur=1`` and ``gaussian_blur=1.0`` are the same feature.
        image = np.asarray(image, dtype=np.float32)
        out = []
        for token in spec.split(" "):
            token = features_mod._token_key(token)
            calls.append((float(image.flat[0]), token))
            out.append(image * (len(token) + 1))
        return out

    monkeypatch.setattr(apoc, "generate_feature_stack", fake_generate_feature_stack)
    return calls


def test_feature_tokens_are_normalised():
    assert feature_tokens("original, gaussian_blur=2\tdifference_of_gaussian=5.0 junk") == [
        "original", "gaussian_blur=2.0", "difference_of_gaussian=5.0",
    ]
    # duplicates are kept: APOC keeps them and the classifier expects one image per token
    assert feature_tokens("gaussian_blur=1 gaussian_blur=1.0") == ["gaussian_blur=1.0", "gaussian_blur=1.0"]


def test_shared_channel_feature_is_computed_once(fake_apoc):
    """The user's example: T cells on ch1+2, organoids on ch2+3, both use DoG 5 → ch2 DoG 5 once."""
    images = {1: np.full((2, 4, 4), 1.0), 2: np.full((2, 4, 4), 2.0), 3: np.full((2, 4, 4), 3.0)}
    tcell = ([1, 2], "gaussian_blur=1 difference_of_gaussian=5")
    organoid = ([2, 3], "difference_of_gaussian=5 sobel_of_gaussian_blur=2")

    cache = FeatureCache(images)
    cache.register([tcell, organoid])
    feats_t = cache.features_for(*tcell)
    cache.release(*tcell)
    feats_o = cache.features_for(*organoid)
    cache.release(*organoid)

    assert fake_apoc.count((2.0, "difference_of_gaussian=5.0")) == 1
    assert cache.computed == 7   # ch1 {g1, d5}, ch2 {g1, d5, s2}, ch3 {d5, s2}
    assert cache.requested == 8  # 4 + 4 without sharing
    assert feature_overlap([tcell, organoid]) == (7, 8, 1)
    # APOC's channel-major order: A(I), B(I), A(J), B(J)
    assert [float(f.flat[0]) for f in feats_t] == [
        c * (len(tok) + 1) for c in (1, 2) for tok in feature_tokens(tcell[1])
    ]
    assert feats_t[3] is feats_o[0]  # the same ch2 DoG 5 image, not a copy
    assert cache.held == 0


def test_release_keeps_only_what_a_later_classifier_needs(fake_apoc):
    images = {0: np.full((2, 4, 4), 1.0), 1: np.full((2, 4, 4), 2.0)}
    a = ([0, 1], "gaussian_blur=1 difference_of_gaussian=5")
    b = ([1], "difference_of_gaussian=5")
    cache = FeatureCache(images)
    cache.register([a, b])
    cache.features_for(*a)
    cache.release(*a)
    assert cache.held == 1  # only ch1 DoG 5, which b still needs
    cache.features_for(*b)
    cache.release(*b)
    assert cache.held == 0
    assert fake_apoc.count((2.0, "difference_of_gaussian=5.0")) == 1


# A {ch0, ch1}, B {ch2, ch3}, C {ch0, ch2}: in the given order ch0 is held through B
# (3 at once); running C before B never holds more than one classifier's own (2).
_ABC = [([0, 1], "gaussian_blur=1"), ([2, 3], "gaussian_blur=1"), ([0, 2], "gaussian_blur=1")]


def test_classifier_order_holds_fewest_features():
    from behav3d.preprocessing.segmentation.apoc_features import classifier_order, peak_held

    assert peak_held(_ABC) == 3
    order = classifier_order(_ABC)
    assert order == [0, 2, 1]
    assert peak_held(_ABC, order) == 2
    # A cycle (ch0+1, ch1+2, ch2+0) holds 3 in every order: the given order is kept.
    cycle = [([0, 1], "gaussian_blur=1"), ([1, 2], "gaussian_blur=1"), ([2, 0], "gaussian_blur=1")]
    assert classifier_order(cycle) == [0, 1, 2]
    assert classifier_order(_ABC[:2]) == [0, 1]
    assert classifier_order([]) == []


def test_classifier_order_greedy_beyond_seven():
    from behav3d.preprocessing.segmentation.apoc_features import classifier_order, peak_held

    # Eight classifiers, each its own channel plus the shared channel 99, except the
    # first and last, which share channel 50: they should end up next to each other.
    reqs = [([i, 99], "gaussian_blur=1") for i in range(8)]
    reqs[0] = ([0, 50], "gaussian_blur=1")
    reqs[7] = ([7, 50], "gaussian_blur=1")
    order = classifier_order(reqs)
    assert sorted(order) == list(range(8))
    assert peak_held(reqs, order) <= peak_held(reqs)


def _max_held_spy(monkeypatch):
    """Record ``FeatureCache.held`` after every ``features_for`` (the peak during a classifier)."""
    seen = []
    real = FeatureCache.features_for

    def spy(self, keys, spec):
        out = real(self, keys, spec)
        seen.append(self.held)
        return out

    monkeypatch.setattr(FeatureCache, "features_for", spy)
    return seen


def test_predict_multi_runs_in_low_memory_order(fake_apoc, monkeypatch):
    from behav3d.preprocessing.segmentation.apoc_features import PredictionJob, predict_multi

    class _Clf:
        def __init__(self, value):
            self.value = value

        def predict(self, features):
            return np.full(np.asarray(features[0]).shape, self.value)

    images = {c: np.full((1, 2, 4, 4), float(c + 1)) for c in range(4)}
    jobs = [PredictionJob(name, _Clf(k + 1), chs, spec)
            for k, (name, (chs, spec)) in enumerate(zip("ABC", _ABC))]
    seen = _max_held_spy(monkeypatch)
    out = predict_multi(images, jobs)
    assert max(seen) == 2
    assert list(out) == ["A", "B", "C"]  # results keep the jobs' order
    assert [int(out[n][0].flat[0]) for n in "ABC"] == [1, 2, 3]


def test_training_runs_in_low_memory_order(fake_apoc, monkeypatch):
    images = {c: np.full((1, 2, 4, 4), float(c + 1)) for c in range(4)}
    labels = np.zeros((1, 2, 4, 4), np.uint8)
    labels[0, 0, 0, 0] = 1
    labels[0, 1, 2, 2] = 2
    seen = _max_held_spy(monkeypatch)
    data = training_pixels_multi(images, [TrainingJob(labels, chs, spec) for chs, spec in _ABC])
    assert max(seen) == 2
    # each job keeps its own columns: channel values × the token factor
    factor = len(feature_tokens("gaussian_blur=1")[0]) + 1
    for (chs, _spec), (X, y, _nd) in zip(_ABC, data):
        assert X[0].tolist() == [float(c + 1) * factor for c in chs]
        assert y.tolist() == [1, 2]


class _RecordingImage:
    """A (T, Z, Y, X) image that records which timepoints were read."""

    def __init__(self, data):
        self.data = data
        self.ndim = data.ndim
        self.shape = data.shape
        self.dtype = data.dtype
        self.read = []

    def __getitem__(self, t):
        self.read.append(t)
        return self.data[t]


def test_training_reads_only_labelled_timepoints(fake_apoc):
    """30 example timepoints, labels on 2 → only those 2 are read and featurised."""
    T = 30
    data = np.arange(T, dtype=np.float32)[:, None, None, None] * np.ones((T, 2, 4, 4), np.float32) + 1
    images = {"Channel 0": _RecordingImage(data), "Channel 1": _RecordingImage(data * 10)}
    labels = np.zeros((T, 2, 4, 4), np.uint8)
    labels[4, 0, :2, :2] = 2
    labels[17, 1, 2:, 2:] = 1
    stats = {}
    (X, y, nd), = training_pixels_multi(
        images, [TrainingJob(labels, ["Channel 0", "Channel 1"], "gaussian_blur=1")], stats=stats,
    )
    assert sorted(set(images["Channel 0"].read)) == [4, 17]
    assert sorted(set(images["Channel 1"].read)) == [4, 17]
    assert stats["timepoints"] == 2 and stats["timepoints_total"] == T
    assert X.shape == (8, 2) and list(np.unique(y)) == [1, 2] and nd == 3


def test_training_pixels_match_apoc_to_np(fake_apoc):
    """X/y equal ``ObjectSegmenter._to_np`` on each classifier's own features (old path)."""
    import apoc
    from apoc import PixelClassifier

    rng = np.random.default_rng(0)
    imgs = {c: rng.random((5, 3, 6, 6)).astype(np.float32) + c for c in range(3)}
    jobs = {ct: (chs, spec) for ct, (chs, spec) in JOBS.items()}
    labels = {ct: paint_labels(rng.random((5, 3, 6, 6)) > 0.5, [1, 3], seed=i, fg_fraction=0.3, bg_fraction=0.3)
              for i, ct in enumerate(jobs)}
    new = training_pixels_multi(imgs, [TrainingJob(labels[ct], *jobs[ct]) for ct in jobs])
    for (ct, (chs, spec)), (X, y, _nd) in zip(jobs.items(), new):
        X_parts, y_parts = [], []
        for t in range(5):
            if not np.any(labels[ct][t]):
                continue
            feats = []
            for c in chs:
                feats.extend(np.asarray(f) for f in apoc.generate_feature_stack(imgs[c][t], spec))
            X_t, y_t = PixelClassifier._to_np(None, feats, labels[ct][t])
            X_parts.append(X_t)
            y_parts.append(y_t)
        assert np.array_equal(X, np.concatenate(X_parts)) and X.dtype == np.concatenate(X_parts).dtype
        assert np.array_equal(y, np.concatenate(y_parts))


# ---------------------------------------------------------------------------
# Header: settings, fingerprint
# ---------------------------------------------------------------------------

_CL = """/*
OpenCL RandomForestClassifier
classifier_class_name = ObjectSegmenter
feature_specification = gaussian_blur=1
num_classes = 2
*/
__kernel void predict() {}
"""


def test_settings_roundtrip_and_atomic_write(tmp_path):
    from behav3d.preprocessing.segmentation.apoc_header import (
        read_header,
        read_postprocessing,
        write_settings_if_changed,
    )

    p = tmp_path / "PixelClassifier_Tcell.cl"
    p.write_text(_CL)
    cfg = {"prob_mask_threshold": 0.4, "prob_seed_threshold": 0.9, "opening_nr_pixels": 1,
           "segment_size_min": 20, "edt_threshold": 3.0}
    assert write_settings_if_changed(p, "tcell", "APOC Probability Map + Watershed", cfg)
    assert not write_settings_if_changed(p, "tcell", "APOC Probability Map + Watershed", cfg)
    post = read_postprocessing(p, "tcell")
    # only the keys this strategy uses
    assert post == {"strategy": "APOC Probability Map + Watershed", "prob_mask_threshold": 0.4,
                    "prob_seed_threshold": 0.9, "opening_nr_pixels": 1, "segment_size_min": 20}
    header = read_header(p)
    assert header["feature_specification"] == "gaussian_blur=1"  # APOC's keys untouched
    assert header["created_by"] == "BEHAV3D-Explorer" and header["segment_types"] == "tcell"
    assert not list(tmp_path.glob("*.tmp"))
    assert p.read_text().endswith("__kernel void predict() {}\n")


def test_fingerprint_ignores_settings_lines_and_keeps_old_values(tmp_path):
    from behav3d.preprocessing.segmentation.apoc_header import (
        classifier_fingerprint,
        write_header,
        write_settings_if_changed,
    )
    from behav3d.preprocessing.segmentation.segment_journal import file_fingerprint

    p = tmp_path / "PixelClassifier_Tcell.cl"
    p.write_text(_CL)
    old = classifier_fingerprint(p)
    assert old == file_fingerprint(p)  # files without settings keep their old fingerprint

    write_settings_if_changed(p, "tcell", "APOC Mask + EDT/Watershed Resegmentation", {"edt_threshold": 2.0})
    with_settings = classifier_fingerprint(p)
    write_settings_if_changed(p, "tcell", "APOC Mask + EDT/Watershed Resegmentation", {"edt_threshold": 5.0})
    write_header(p, {"training_signature": "abc"})
    assert classifier_fingerprint(p) == with_settings  # settings / signature edits do not count

    p.write_text(p.read_text().replace("predict() {}", "predict() { int x; }"))
    assert classifier_fingerprint(p) != with_settings  # the forest does


def test_effective_config_yaml_wins_and_fills_only_used_keys(tmp_path):
    from behav3d.preprocessing.segmentation.apoc_header import effective_config, write_settings_if_changed

    p = tmp_path / "PixelClassifier_Tcell.cl"
    p.write_text(_CL)
    prob = "APOC Probability Map + Watershed"
    write_settings_if_changed(p, "tcell", prob, {"prob_mask_threshold": 0.3, "prob_seed_threshold": 0.95,
                                                  "segment_size_min": 50, "opening_nr_pixels": 2})
    yaml_cfg = {"apoc_tcell_prob_mask_threshold": 0.6, "apoc_tcell_segment_size_min": None,
                "apoc_tcell_edt_threshold": None}
    eff = effective_config(yaml_cfg, "tcell", p, prob)
    assert eff["apoc_tcell_prob_mask_threshold"] == 0.6   # YAML wins
    assert eff["apoc_tcell_segment_size_min"] == 50       # None in YAML → from the file
    assert eff["apoc_tcell_prob_seed_threshold"] == 0.95  # missing in YAML → from the file
    assert eff["apoc_tcell_edt_threshold"] is None        # not used by this strategy: untouched
    # an old classifier without settings changes nothing
    q = tmp_path / "old.cl"
    q.write_text(_CL)
    assert effective_config(yaml_cfg, "tcell", q, prob) == yaml_cfg


def test_tab_restore_prefers_yaml_post_processing(tmp_path):
    """The classifier file fills post-processing only where the saved (YAML) tab config has none."""
    from behav3d.preprocessing.segmentation.apoc_header import POST_KEYS, fill_missing, write_settings_if_changed
    from behav3d.preprocessing.segmentation.apoc_train import _load_classifier_restore_config

    p = tmp_path / "PixelClassifier_Tcell.cl"
    p.write_text(_CL)
    write_settings_if_changed(p, "tcell", "APOC Mask + EDT/Watershed Resegmentation",
                              {"edt_threshold": 4.0, "segment_size_min": 30})
    trained = _load_classifier_restore_config(tmp_path, "tcell")
    assert trained["edt_threshold"] == 4.0 and trained["segment_size_min"] == 30
    merged = fill_missing({"edt_threshold": 1.5}, {k: trained[k] for k in POST_KEYS if k in trained})
    assert merged == {"edt_threshold": 1.5, "segment_size_min": 30}


# ---------------------------------------------------------------------------
# Real APOC: identical results with shared features
# ---------------------------------------------------------------------------

def _train_tiny(tmp_path, images, labels, spec, gt_ndim):
    """Fit a small classifier on ``images`` (list of channel arrays) via the old per-classifier features."""
    import apoc
    from _apoc_synth import fit_classifier

    feats = []
    for img in images:
        feats.extend(np.asarray(f) for f in apoc.generate_feature_stack(img, spec))
    X, y = apoc.PixelClassifier._to_np(None, feats, labels)
    return fit_classifier(tmp_path / "PixelClassifier_Test.cl", X, y, gt_ndim, spec, ["Channel 0"])


@needs_gpu
@pytest.mark.parametrize("case", ["3d_single", "3d_multichannel", "2d", "z1", "duplicate_tokens", "original"])
def test_predict_with_shared_features_equals_predict_from_image(tmp_path, case):
    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    img, small, _large = sphere_stack(1, (8, 32, 32), seed=3)
    spec = "gaussian_blur=1 difference_of_gaussian=2 sobel_of_gaussian_blur=1"
    if case == "duplicate_tokens":
        spec = "gaussian_blur=1 gaussian_blur=1.0 difference_of_gaussian=2"
    if case == "original":
        spec = "original gaussian_blur=1"
    channels = [0, 1] if case == "3d_multichannel" else [0]
    if case == "2d":
        images = [img[0, c, 4] for c in channels]
        truth = small[0, 4]
    elif case == "z1":
        images = [img[0, c, 4:5] for c in channels]
        truth = small[0, 4:5]
    else:
        images = [img[0, c] for c in channels]
        truth = small[0]
    labels = paint_labels(truth[None], [0], fg_fraction=0.3, bg_fraction=0.05)[0]
    clf = _train_tiny(tmp_path, images, labels, spec, labels.ndim)
    prob_clf = _get_probability_classifier(clf)

    image_arg = images[0] if len(images) == 1 else images
    old_lab = np.asarray(clf.predict(image=image_arg))
    old_prob = np.asarray(prob_clf.predict(image=image_arg))

    cache = FeatureCache(dict(enumerate(images)))
    feats = cache.features_for(list(range(len(images))), clf.feature_specification)
    new_lab = np.asarray(clf.predict(features=feats))
    new_prob = np.asarray(prob_clf.predict(features=feats))
    assert np.array_equal(old_lab, new_lab)
    np.testing.assert_allclose(old_prob, new_prob, rtol=0, atol=1e-6)


@needs_gpu
def test_training_pixels_bitwise_equal_on_gpu():
    """Union-computed features give exactly the old per-classifier X (real APOC)."""
    import apoc

    img, small, large = sphere_stack(4, (8, 32, 32), seed=5)
    chan = {c: img[:, c] for c in range(3)}
    truth = {"tcell": small, "organoid": large, "dead": large}
    labels = {ct: paint_labels(truth[ct], [1, 2], seed=i) for i, ct in enumerate(JOBS)}
    new = training_pixels_multi(chan, [TrainingJob(labels[ct], *JOBS[ct]) for ct in JOBS])
    for (ct, (chs, spec)), (X, y, _nd) in zip(JOBS.items(), new):
        X_old, y_old = [], []
        for t in (1, 2):
            feats = []
            for c in chs:
                feats.extend(np.asarray(f) for f in apoc.generate_feature_stack(chan[c][t], spec))
            X_t, y_t = apoc.PixelClassifier._to_np(None, feats, labels[ct][t])
            X_old.append(X_t)
            y_old.append(y_t)
        assert np.array_equal(X, np.concatenate(X_old)), ct
        assert np.array_equal(y, np.concatenate(y_old)), ct


# ---------------------------------------------------------------------------
# Batch segmentation: shared features give identical outputs
# ---------------------------------------------------------------------------

STRATEGIES = {
    "tcell": "APOC Probability Map + Watershed",
    "organoid": "APOC Mask + EDT/Watershed Resegmentation",
}


@pytest.fixture(scope="module")
def trained_project(tmp_path_factory):
    if not opencl_available():
        pytest.skip("no OpenCL device for APOC")
    root = tmp_path_factory.mktemp("apoc_project")
    img, small, large = sphere_stack(4, (10, 40, 40), seed=11)
    train_synthetic_classifiers(root / "base" / "images" / "PixelClassification", img, small, large)
    return root, img


def _fresh(root, name, img):
    out = root / name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(root / "base", out)
    return out, segmentation_project(out, img)


@needs_gpu
@pytest.mark.parametrize("direct", [False, True])
def test_batch_outputs_identical_with_and_without_sharing(trained_project, direct):
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    root, img = trained_project
    strategies = {ct: "APOC (Direct Instance Segmentation)" for ct in STRATEGIES} if direct else STRATEGIES
    outs = {}
    for share in (False, True):
        out, md = _fresh(root, f"run_{direct}_{share}", img)
        run_apoc_segmentation(out, md, "", per_ct_strategies=strategies, share_features=share)
        outs[share] = read_outputs(out)
    assert set(outs[True]) == set(outs[False]) and len(outs[True]) == 5  # 2 × (mask, segments) + dead
    for name, arr in outs[True].items():
        assert np.array_equal(arr, outs[False][name]), name


@needs_gpu
def test_batch_outputs_identical_in_any_classifier_order(trained_project, monkeypatch):
    """Reversed order (death first, then the cell types backwards) gives the same outputs and
    the same shared-feature counts as the default order."""
    from behav3d.preprocessing.segmentation import apoc_segment

    root, img = trained_project
    seen_orders = []
    real_order = apoc_segment.classifier_order

    def reversed_order(requests):
        requests = list(requests)
        seen_orders.append(len(requests))
        return list(reversed(range(len(requests))))

    outs, counts = {}, {}
    for name in ("default", "reversed"):
        if name == "reversed":
            monkeypatch.setattr(apoc_segment, "classifier_order", reversed_order)
        out, md = _fresh(root, f"order_{name}", img)
        stats = {"computed": 0, "requested": 0}
        real_clear = apoc_segment.FeatureCache.clear

        def counting_clear(self, stats=stats, real_clear=real_clear):
            stats["computed"] += self.computed
            stats["requested"] += self.requested
            return real_clear(self)

        monkeypatch.setattr(apoc_segment.FeatureCache, "clear", counting_clear)
        apoc_segment.run_apoc_segmentation(out, md, "", per_ct_strategies=STRATEGIES)
        monkeypatch.setattr(apoc_segment.FeatureCache, "clear", real_clear)
        outs[name], counts[name] = read_outputs(out), stats
    monkeypatch.setattr(apoc_segment, "classifier_order", real_order)

    assert seen_orders and all(n == 3 for n in seen_orders)  # tcell, organoid and death were reordered
    assert set(outs["default"]) == set(outs["reversed"]) and len(outs["default"]) == 5
    for name, arr in outs["default"].items():
        assert np.array_equal(arr, outs["reversed"][name]), name
    assert counts["default"] == counts["reversed"]


@needs_gpu
def test_batch_only_featurises_what_the_journals_still_need(trained_project, monkeypatch):
    """After a T cell-only run, a full run computes no T cell features (its frames are done)."""
    from behav3d.preprocessing.segmentation import apoc_segment

    root, img = trained_project
    out, md = _fresh(root, "partial", img)
    apoc_segment.run_apoc_segmentation(out, md, "", per_ct_strategies=STRATEGIES, only_cell_types=["tcell"])

    registered = []
    real_register = apoc_segment.FeatureCache.register

    def recording_register(self, requests):
        requests = list(requests)
        registered.extend((tuple(ch), spec) for ch, spec in requests)
        return real_register(self, requests)

    monkeypatch.setattr(apoc_segment.FeatureCache, "register", recording_register)
    apoc_segment.run_apoc_segmentation(out, md, "", per_ct_strategies=STRATEGIES)
    assert registered, "the organoid and dead classifiers still needed features"
    assert all(ch != (0, 1) for ch, _spec in registered), "T cell frames were already done"


@needs_gpu
def test_only_segment_computes_no_features(trained_project, monkeypatch):
    from behav3d.preprocessing.segmentation import apoc_segment

    root, img = trained_project
    out, md = _fresh(root, "only_seg", img)
    apoc_segment.run_apoc_segmentation(out, md, "", per_ct_strategies=STRATEGIES)
    calls = []
    monkeypatch.setattr(apoc_segment.FeatureCache, "register", lambda self, r: calls.append(r))
    apoc_segment.run_apoc_segmentation(out, md, "", per_ct_strategies=STRATEGIES, only_segment=True,
                                       overwrite_existing=True)
    assert calls == []


@needs_gpu
def test_settings_edit_does_not_make_finished_outputs_stale(trained_project):
    """Saving a threshold into the classifier file must not invalidate finished outputs."""
    from behav3d.preprocessing.segmentation import apoc_segment
    from behav3d.preprocessing.segmentation.apoc_header import write_settings_if_changed

    root, img = trained_project
    out, md = _fresh(root, "stale", img)
    cfg = {"apoc_tcell_prob_mask_threshold": 0.5, "apoc_tcell_prob_seed_threshold": 0.8,
           "apoc_tcell_segment_size_min": 10, "apoc_tcell_opening_nr_pixels": 0}
    apoc_segment.run_apoc_segmentation(out, md, "", apoc_config=cfg, per_ct_strategies=STRATEGIES)
    clf = next((out / "images" / "PixelClassification").glob("PixelClassifier_[Tt]cell.cl"))
    write_settings_if_changed(clf, "tcell", STRATEGIES["tcell"],
                              {"prob_mask_threshold": 0.5, "prob_seed_threshold": 0.8,
                               "segment_size_min": 10, "opening_nr_pixels": 0})
    # Same settings: everything is complete → resumes without a conflict and writes nothing.
    before = read_outputs(out)
    apoc_segment.run_apoc_segmentation(out, md, "", apoc_config=cfg, per_ct_strategies=STRATEGIES)
    after = read_outputs(out)
    for name in before:
        assert np.array_equal(before[name], after[name])


# ---------------------------------------------------------------------------
# Training widget: skip-unchanged retrain (headless harness, real APOC)
# ---------------------------------------------------------------------------

_APP = None


class _Signal:
    def __init__(self):
        self.calls = []

    def emit(self, *args):
        self.calls.append(args)


class _Status:
    text = ""

    def setText(self, text):
        self.text = text


class _BG:
    """Runs the worker inline, then on_done (like BackgroundOperation, without a thread)."""

    def is_running(self):
        return False

    def run(self, fn, on_done=None, on_failed=None, **_kw):
        from qtpy.QtWidgets import QApplication

        try:
            result = fn(progress_cb=None)
        except Exception as exc:  # pragma: no cover - surfaced by the test
            if on_failed:
                on_failed(exc)
            raise
        if on_done:
            on_done(result)
        QApplication.processEvents()  # deliver the worker's queued log lines


class _Tab:
    edt_threshold_spin = opening_nr_pixels_spin = segment_size_min_spin = fill_holes_cb = None
    prob_mask_threshold_spin = prob_seed_threshold_spin = None
    peak_min_distance_spin = peak_min_ratio_spin = None

    def __init__(self, channels, feature_string):
        self.cfg = {"feature_string": feature_string, "max_depth": 2, "num_ensembles": 10,
                    "channels": list(channels)}

    def get_config(self):
        return dict(self.cfg)


def _harness(tmp_path, img, small, large, answer="changed"):
    from qtpy.QtWidgets import QApplication

    from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget as W

    global _APP
    _APP = QApplication.instance() or QApplication([])  # ThreadSafeLogger needs a live Qt app

    class Harness:
        _run_training_bg = W._run_training_bg
        _training_signature = W._training_signature
        _confirm_retrain_unchanged = W._confirm_retrain_unchanged
        _settings_strategy = W._settings_strategy
        _save_preview_array = W._save_preview_array

    h = Harness()
    h.pixel_class_outdir = tmp_path / "PixelClassification"
    h.pixel_class_outdir.mkdir(exist_ok=True)
    h.all_cell_types = ["tcell", "organoid"]
    h.has_death = False
    jobs = {ct: JOBS[ct] for ct in h.all_cell_types}
    h.tabs = {ct: _Tab([f"Channel {c}" for c in chs], spec) for ct, (chs, spec) in jobs.items()}
    layers = {f"Channel {c}": types.SimpleNamespace(data=img[:, c].copy()) for c in range(3)}
    truth = {"tcell": small, "organoid": large}
    for i, ct in enumerate(h.all_cell_types):
        layers[f"User Provided Labels ({ct.capitalize()})"] = types.SimpleNamespace(
            data=paint_labels(truth[ct], [0, 2], seed=i + 1))
    h.viewer = types.SimpleNamespace(layers=layers)
    h._bg = _BG()
    h.status_label = _Status()
    h.training_started, h.training_finished = _Signal(), _Signal()
    h.train_current_btn = h.train_all_btn = None
    h._pixel_sizes, h._cell_type_mapping = {}, {}
    h._classifier_mode, h.label_map = "separate", None
    h._imported_training_data, h._imported_hashes, h._imported_metadata_path = {}, {}, ""
    h.logs, h.asked, h.previews, h.stats_shown, h.labels_saved = [], [], [], [], 0

    def on_unchanged(unchanged, single):
        h.asked.append((list(unchanged), single))
        return answer if not callable(answer) else answer(unchanged)

    h.on_unchanged = on_unchanged
    h._log = h.logs.append
    h._resolve_strategy = lambda ct: "APOC (Direct Instance Segmentation)"
    h._get_selected_channel_names = lambda ct: list(h.tabs[ct].cfg["channels"])
    h.snapshot_user_labels = lambda: {}

    def save_labels(log=None):
        h.labels_saved += 1

    h.save_user_labels_async = save_labels
    h._update_prediction_layers = lambda ct, seg, prob: h.previews.append(ct)
    h._schedule_statistics = lambda cts: h.stats_shown.append(list(cts))
    h._persist_params = lambda: None
    return h


@pytest.fixture(scope="module")
def harness_data():
    if not opencl_available():
        pytest.skip("no OpenCL device for APOC")
    return sphere_stack(4, (8, 32, 32), seed=21)


def _assert_no_save_warnings(h):
    """Training must save everything (classifiers, training data, metadata) without a warning."""
    problems = [m for m in h.logs if "Could not save" in str(m)]
    assert not problems, problems


def _load_training_metadata(outdir):
    from behav3d.preprocessing.segmentation.apoc_train import _load_training_metadata as load

    return load(outdir / "PixelClassifier_TrainingData.zip")


def _cl(h, ct):
    from behav3d.preprocessing.segmentation.apoc_train import _classifier_path
    return _classifier_path(h.pixel_class_outdir, ct)


@needs_gpu
def test_first_training_fits_and_stamps_signature(tmp_path, harness_data):
    from behav3d.preprocessing.segmentation.apoc_header import read_header, read_postprocessing

    h = _harness(tmp_path, *harness_data)
    h._run_training_bg(["tcell", "organoid"])
    assert h.asked == []
    assert h.training_finished.calls == [(["tcell", "organoid"], ["tcell", "organoid"])]
    assert sorted(h.previews) == ["organoid", "tcell"] and h.stats_shown == [["tcell", "organoid"]]
    header = read_header(_cl(h, "tcell"))
    assert len(header["training_signature"]) == 32
    assert read_postprocessing(_cl(h, "tcell"), "tcell") == {"strategy": "APOC (Direct Instance Segmentation)"}
    assert header["input_channel_names"] == "Channel 0|Channel 1"
    assert not list(h.pixel_class_outdir.glob("*.tmp"))
    assert any("Features on 2 of 4 example timepoint(s)" in m for m in h.logs)
    assert any("reused between classifiers" in m for m in h.logs)
    _assert_no_save_warnings(h)
    meta = _load_training_metadata(h.pixel_class_outdir)
    assert meta["classifier_mode"] == "separate" and meta["shared_segment_types"] is None


@needs_gpu
def test_unchanged_skip_keeps_classifier_but_refreshes_preview(tmp_path, harness_data):
    h = _harness(tmp_path, *harness_data, answer="changed")
    h._run_training_bg(["tcell", "organoid"])
    before = {ct: _cl(h, ct).read_bytes() for ct in h.all_cell_types}
    mtimes = {ct: _cl(h, ct).stat().st_mtime_ns for ct in h.all_cell_types}
    h.previews.clear()

    h._run_training_bg(["tcell", "organoid"])
    assert h.asked == [(["tcell", "organoid"], False)]
    assert h.training_finished.calls[-1] == (["tcell", "organoid"], [])
    assert {ct: _cl(h, ct).read_bytes() for ct in h.all_cell_types} == before
    assert {ct: _cl(h, ct).stat().st_mtime_ns for ct in h.all_cell_types} == mtimes
    assert sorted(h.previews) == ["organoid", "tcell"]  # previews still refreshed
    assert h.status_label.text.startswith("✅ Up to date: tcell, organoid")


@needs_gpu
def test_retrain_anyway_refits(tmp_path, harness_data):
    h = _harness(tmp_path, *harness_data, answer="all")
    h._run_training_bg(["tcell"])
    h._run_training_bg(["tcell"])
    assert h.asked == [(["tcell"], True)]
    assert h.training_finished.calls[-1] == (["tcell"], ["tcell"])


@needs_gpu
def test_cancel_emits_nothing_and_changes_nothing(tmp_path, harness_data):
    h = _harness(tmp_path, *harness_data, answer=None)
    h._run_training_bg(["tcell", "organoid"])
    n_started = len(h.training_started.calls)
    before = _cl(h, "tcell").read_bytes()
    h._run_training_bg(["tcell", "organoid"])
    assert len(h.training_started.calls) == n_started
    assert len(h.training_finished.calls) == 1
    assert _cl(h, "tcell").read_bytes() == before
    assert h.labels_saved == 1 and "Training cancelled" in h.status_label.text


@needs_gpu
def test_changed_label_or_regenerated_images_are_not_unchanged(tmp_path, harness_data):
    h = _harness(tmp_path, *harness_data)
    h._run_training_bg(["tcell", "organoid"])

    # one more painted voxel in the T cell labels → only organoid is unchanged
    lab = h.viewer.layers["User Provided Labels (Tcell)"].data
    lab[0, 0, 0, 0] = 1 if lab[0, 0, 0, 0] != 1 else 2
    h._run_training_bg(["tcell", "organoid"])
    assert h.asked[-1] == (["organoid"], False)
    assert h.training_finished.calls[-1][1] == ["tcell"]

    # regenerated example images (same labels) → organoid is no longer unchanged
    h.viewer.layers["Channel 2"].data[2] = h.viewer.layers["Channel 2"].data[2][::-1]
    h._run_training_bg(["tcell", "organoid"])
    assert h.asked[-1] == (["tcell"], False)


@needs_gpu
def test_signature_survives_label_dtype_change(tmp_path, harness_data):
    """Labels restored from disk may come back with another dtype: still unchanged."""
    h = _harness(tmp_path, *harness_data)
    h._run_training_bg(["tcell"])
    layer = h.viewer.layers["User Provided Labels (Tcell)"]
    layer.data = layer.data.astype(np.int32)
    h._run_training_bg(["tcell"])
    assert h.asked == [(["tcell"], True)]


def test_host_normalises_headers_only_for_fitted_types():
    """Skipped or cancelled classifiers keep the feature specification they were trained with."""
    from behav3d.napari._segmentation import APOCWidget

    migrated = []
    fake = types.SimpleNamespace(
        _reorder_apoc_training_layers=lambda: None,
        metadata_loader=types.SimpleNamespace(output_dir="/nonexistent"),
        _apoc_try_migrate_from_tab_config=lambda outdir, ct: (migrated.append(ct), (True, "ok"))[1],
        log=lambda *_a: None,
        _apoc_cli_info=lambda *_a: None,
    )
    APOCWidget._on_training_finished(fake, ["tcell", "organoid"], ["organoid"])
    assert migrated == ["organoid"]
    migrated.clear()
    APOCWidget._on_training_finished(fake, ["tcell"], [])
    assert migrated == []
