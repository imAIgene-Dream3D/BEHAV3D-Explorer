"""APOC feature images shared between classifiers.

Every APOC classifier computes its own features from the image it is given
(``apoc.generate_feature_stack``). When several classifiers read the same
channel with the same feature (e.g. a T cell classifier on channels 1+2 and an
organoid classifier on channels 2+3 that both use ``difference_of_gaussian=5``
on channel 2), that work is repeated. :class:`FeatureCache` computes each
(channel, feature) image of one timepoint once and hands every classifier its
own list, in APOC's order, to pass to ``predict(features=…)`` or to train on.

APOC's order for several channels (``_make_features_potentially_multichannel``)
is channel-major: features A and B of channels I and J are A(I), B(I), A(J), B(J).
A feature computed as part of a larger feature string is bitwise identical to
the same feature computed alone (``generate_feature_stack`` computes every
token independently, reusing only identical inner blurs).

Each feature image is freed after its last use. Classifiers run in the order
that holds the fewest shared feature images at once (:func:`classifier_order`),
and a frame falls back to per-classifier features when the GPU still runs out
of memory.
"""
from __future__ import annotations

import gc
from typing import Callable, Dict, Hashable, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Feature strings
# ---------------------------------------------------------------------------

def _token_key(token: str) -> str:
    """APOC's own key of one feature (``generate_feature_stack``): ``original`` or ``op=<float>``."""
    if token.lower() == "original":
        return "original"
    if "=" not in token:
        return token
    op, value = token.split("=", 1)
    try:
        return f"{op}={float(value)}"
    except ValueError:
        return token


def feature_tokens(feature_string) -> List[str]:
    """The features of an APOC feature string, normalised (``gaussian_blur=2`` and ``gaussian_blur=2.0`` match).

    Tokens APOC ignores (neither ``original`` nor ``op=value``) are left out, as
    ``generate_feature_stack`` does. Duplicates are kept: APOC keeps them too,
    and the classifier expects one feature image per token.
    """
    text = str(feature_string or "").replace(",", " ").replace("\t", " ")
    keys = (_token_key(t) for t in text.split(" ") if t)
    return [k for k in keys if k == "original" or "=" in k]


def usable_feature_string(feature_string) -> bool:
    """False for a classifier without a readable feature specification (APOC reads 'Custom/unkown' then)."""
    return bool(feature_string) and bool(feature_tokens(feature_string))


def is_gpu_memory_error(exc: BaseException) -> bool:
    """True for an OpenCL out-of-memory error (pyopencl ``MemoryError`` or an allocation failure)."""
    name = type(exc).__name__
    text = str(exc).upper()
    return (
        name == "MemoryError"
        or "OUT_OF_RESOURCES" in text
        or "MEM_OBJECT_ALLOCATION_FAILURE" in text
        or "OUT_OF_HOST_MEMORY" in text
    )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class FeatureCache:
    """Feature images of one image (one timepoint), each (channel, feature) computed once.

    ``images``: ``{channel key: 2D/3D image, or a zero-argument callable returning it}``;
    the key is the channel index (batch segmentation) or the channel layer name
    (training). An image is only read when one of its features is needed. It is
    passed to APOC unchanged, as ``predict(image=…)`` would.

    Typical use: :meth:`register` every classifier of the frame (counts who
    needs which feature, computes nothing), then per classifier
    :meth:`features_for` (computes only what is not held yet) and
    :meth:`release` (frees a feature image once no later classifier needs it).
    GPU memory then holds the current classifier's features plus the shared
    ones a later classifier still needs, never the whole union at once.
    """

    def __init__(self, images: Dict[Hashable, object]):
        self.images = dict(images)
        self._features: Dict[Tuple[Hashable, str], object] = {}
        self._uses: Dict[Tuple[Hashable, str], int] = {}
        self.requested = 0  # feature images asked for by every classifier together
        self.computed = 0   # feature images computed

    def _image(self, key):
        if key not in self.images:
            raise KeyError(f"No image for channel {key!r}")
        image = self.images[key]
        if callable(image):
            image = self.images[key] = image()
        return image

    def _compute(self, key, tokens: Sequence[str]) -> None:
        import apoc

        todo = list(dict.fromkeys(t for t in tokens if (key, t) not in self._features))
        if not todo:
            return
        # One call per channel: APOC reuses inner filters
        # (e.g. sobel_of_gaussian_blur=2 after gaussian_blur=2).
        generated = apoc.generate_feature_stack(self._image(key), " ".join(todo))
        for token, feat in zip(todo, generated):
            self._features[(key, token)] = feat
        self.computed += len(todo)

    def register(self, requests: Iterable[Tuple[Sequence[Hashable], str]]) -> None:
        """Record which classifiers will ask for which features: ``[(channel keys, feature string), …]``.

        Computes nothing; :meth:`release` uses the counts to free a feature image
        after its last user.
        """
        for keys, feature_string in requests:
            tokens = set(feature_tokens(feature_string))
            for key in keys:
                for token in tokens:
                    self._uses[(key, token)] = self._uses.get((key, token), 0) + 1

    def prepare(self, requests: Iterable[Tuple[Sequence[Hashable], str]]) -> None:
        """:meth:`register` and compute the whole union now (more GPU memory at once than lazy use)."""
        requests = list(requests)
        self.register(requests)
        per_channel: Dict[Hashable, List[str]] = {}
        for keys, feature_string in requests:
            for key in keys:
                per_channel.setdefault(key, []).extend(feature_tokens(feature_string))
        for key, tokens in per_channel.items():
            self._compute(key, tokens)

    def features_for(self, channel_keys: Sequence[Hashable], feature_string: str) -> List[object]:
        """One classifier's feature images, in APOC's channel-major order (computed now if not prepared)."""
        tokens = feature_tokens(feature_string)
        out = []
        for key in channel_keys:
            self._compute(key, tokens)
            out.extend(self._features[(key, t)] for t in tokens)
        self.requested += len(out)
        return out

    def release(self, channel_keys: Sequence[Hashable], feature_string: str) -> None:
        """One classifier is done with its features: free those no other prepared classifier still needs."""
        tokens = set(feature_tokens(feature_string))
        for key in channel_keys:
            for token in tokens:
                pair = (key, token)
                if pair not in self._uses:
                    continue
                self._uses[pair] -= 1
                if self._uses[pair] <= 0:
                    del self._uses[pair]
                    self._features.pop(pair, None)

    def clear(self) -> None:
        """Free every feature image (and the images read from the callables)."""
        self._features.clear()
        self._uses.clear()

    @property
    def held(self) -> int:
        """Feature images currently held."""
        return len(self._features)


def feature_overlap(requests: Iterable[Tuple[Sequence[Hashable], str]]) -> Tuple[int, int, int]:
    """``(computed once, without sharing, shared pairs)`` for these classifiers' (channels, feature string).

    "shared pairs" counts the (channel, feature) images used by more than one classifier.
    """
    uses: Dict[Tuple[Hashable, str], int] = {}
    total = 0
    for keys, feature_string in requests:
        pairs = {(k, t) for k in keys for t in feature_tokens(feature_string)}
        total += len(pairs)
        for p in pairs:
            uses[p] = uses.get(p, 0) + 1
    return len(uses), total, sum(1 for n in uses.values() if n > 1)


def _pair_sets(requests: Sequence[Tuple[Sequence[Hashable], str]]) -> List[frozenset]:
    return [frozenset((k, t) for k in keys for t in feature_tokens(spec)) for keys, spec in requests]


def _held_per_step(sets: Sequence[frozenset], order: Sequence[int]) -> List[int]:
    """Feature images held while each classifier of ``order`` runs: its own, plus the ones an
    earlier classifier computed that a later one still needs (what :meth:`FeatureCache.release` keeps)."""
    held = []
    for pos, i in enumerate(order):
        before = frozenset().union(*(sets[j] for j in order[:pos]))
        after = frozenset().union(*(sets[j] for j in order[pos + 1:]))
        held.append(len(sets[i] | (before & after)))
    return held


def peak_held(requests: Sequence[Tuple[Sequence[Hashable], str]], order: Optional[Sequence[int]] = None) -> int:
    """Most feature images held at once when these classifiers run in ``order`` (default: as given)."""
    sets = _pair_sets(list(requests))
    order = list(range(len(sets))) if order is None else list(order)
    return max(_held_per_step(sets, order), default=0)


def classifier_order(requests: Sequence[Tuple[Sequence[Hashable], str]]) -> List[int]:
    """The order to run these classifiers in so that the fewest feature images are held at once.

    ``requests``: ``[(channel keys, feature string), …]``, one per classifier.
    Features a later classifier shares are kept in memory until it runs, so the
    order decides how many images are held next to the current classifier's
    own. Minimises the peak, then the total held over all steps; ties keep the
    given order. Exhaustive up to 7 classifiers, greedy beyond. Every order
    gives the same results; only memory differs.
    """
    from itertools import permutations

    sets = _pair_sets(list(requests))
    n = len(sets)
    if n <= 2:
        return list(range(n))

    def cost(order):
        held = _held_per_step(sets, order)
        return max(held), sum(held)

    if n <= 7:
        return list(min(permutations(range(n)), key=cost))  # min keeps the first of equal costs

    order: List[int] = []
    left = list(range(n))
    while left:
        best = min(left, key=lambda i: cost(order + [i] + [j for j in left if j != i]))
        order.append(best)
        left.remove(best)
    return order


def classifier_features(cache: FeatureCache, clf, channel_keys: Sequence[Hashable]):
    """A loaded classifier's feature images from ``cache``, or None when its file has no usable
    feature string (the classifier then computes them itself, from the image)."""
    spec = getattr(clf, "feature_specification", None)
    if not usable_feature_string(spec):
        return None
    return cache.features_for(list(channel_keys), spec)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _image_at(image, t: int):
    """Timepoint ``t`` of a ``(T, Z, Y, X)`` image, or the image itself when it has no time axis."""
    return np.asarray(image[t]) if getattr(image, "ndim", 0) == 4 else np.asarray(image)


def _frame_images(channel_images: Dict[Hashable, object], keys: Iterable[Hashable], t: int):
    """Lazy ``{key: callable}`` for one timepoint: a channel is read only if one of its features is needed."""
    return {k: (lambda k=k: _image_at(channel_images[k], t)) for k in keys}


def _labels_at(labels, t: int):
    return np.asarray(labels[t]) if labels.ndim == 4 else np.asarray(labels)


def painted_timepoints(labels) -> List[int]:
    """Timepoints with any painted pixel (``[0]`` for a single painted image)."""
    labels = np.asarray(labels)
    if labels.ndim == 4:
        flat = labels.reshape(labels.shape[0], -1)
        return [int(t) for t in np.flatnonzero(flat.any(axis=1))]
    return [0] if np.any(labels) else []


def _add_stats(total: Dict, cache: FeatureCache) -> None:
    total["computed"] = total.get("computed", 0) + cache.computed
    total["requested"] = total.get("requested", 0) + cache.requested


# ---------------------------------------------------------------------------
# Training: labelled pixels of several classifiers, features computed once
# ---------------------------------------------------------------------------

class TrainingJob(NamedTuple):
    """One classifier to train: its painted labels, input channel keys and feature string.

    ``labels``: ``(T, Z, Y, X)`` (one plane per timepoint) or a single image,
    as in the napari label layer.
    """
    labels: object
    channels: Sequence[Hashable]
    feature_string: str


def training_pixels_multi(
    channel_images: Dict[Hashable, object],
    jobs: Sequence[TrainingJob],
    stats: Optional[Dict] = None,
    progress_cb: Optional[Callable] = None,
    log: Optional[Callable[[str], None]] = None,
) -> List[Optional[Tuple[np.ndarray, np.ndarray, int]]]:
    """Features and labels of the painted pixels of several classifiers, features computed once.

    ``channel_images``: ``{channel key: (T, Z, Y, X) or single image}``.
    Only timepoints painted in at least one job are read and featurised; at
    those, each (channel, feature) image any painted job needs is computed
    once, and every job takes its own features at its own painted pixels.

    Returns one ``(X, y, ground-truth ndim)`` per job, or ``None`` for a job
    with nothing painted. ``X`` equals ``ObjectSegmenter._to_np`` on the
    features ``predict(image=…)`` would compute (same columns, order, dtype).
    ``stats`` receives ``computed``, ``requested`` (what the jobs would have
    computed each on their own), ``timepoints`` (featurised) and
    ``timepoints_total`` (in the labels).
    """
    jobs = [TrainingJob(np.asarray(j.labels), list(j.channels), j.feature_string) for j in jobs]
    for j in jobs:
        missing = [c for c in j.channels if c not in channel_images]
        if missing:
            raise ValueError(f"No image for channel(s) {', '.join(map(str, missing))}")
        if not feature_tokens(j.feature_string):
            raise ValueError("No APOC features selected. Choose at least one feature before training.")

    painted_by_job = [set(painted_timepoints(j.labels)) for j in jobs]
    all_t = sorted(set().union(*painted_by_job)) if painted_by_job else []
    n_total = max((j.labels.shape[0] if j.labels.ndim == 4 else 1 for j in jobs), default=0)
    parts: List[Tuple[list, list]] = [([], []) for _ in jobs]
    gt_ndims: List[Optional[int]] = [None] * len(jobs)
    totals: Dict = {}
    warned = False

    def _take(cache, i, t):
        ann = _labels_at(jobs[i].labels, t)
        keep = ann > 0
        feats = cache.features_for(jobs[i].channels, jobs[i].feature_string)
        X_t = np.stack([np.asarray(f)[keep] for f in feats], axis=1)
        cache.release(jobs[i].channels, jobs[i].feature_string)
        return X_t, ann[keep], ann.ndim

    for n_done, t in enumerate(all_t):
        if progress_cb is not None:
            progress_cb(n_done, len(all_t), f"Features: labelled timepoint {n_done + 1}/{len(all_t)}…")
        painted = [i for i, ts in enumerate(painted_by_job) if t in ts]
        requests = [(jobs[i].channels, jobs[i].feature_string) for i in painted]
        painted = [painted[k] for k in classifier_order(requests)]
        used = {c for i in painted for c in jobs[i].channels}
        cache = FeatureCache(_frame_images(channel_images, used, t))
        try:
            cache.register(requests)
            taken = {i: _take(cache, i, t) for i in painted}
            _add_stats(totals, cache)
        except Exception as exc:
            if not is_gpu_memory_error(exc):
                raise
            cache.clear()
            del cache
            gc.collect()
            if log is not None and not warned:
                log("  ⚠️ GPU memory too small to share features; computing them per classifier.")
                warned = True
            taken = {}
            for i in painted:
                own = FeatureCache(_frame_images(channel_images, jobs[i].channels, t))
                own.register([(jobs[i].channels, jobs[i].feature_string)])
                taken[i] = _take(own, i, t)
                _add_stats(totals, own)
                own.clear()
        else:
            cache.clear()
            del cache
        for i, (X_t, y_t, nd) in taken.items():
            parts[i][0].append(X_t)
            parts[i][1].append(y_t)
            gt_ndims[i] = nd

    if stats is not None:
        stats.update(
            computed=totals.get("computed", 0),
            requested=totals.get("requested", 0),
            timepoints=len(all_t),
            timepoints_total=n_total,
        )

    out: List[Optional[Tuple[np.ndarray, np.ndarray, int]]] = []
    for (X_parts, y_parts), gt_ndim in zip(parts, gt_ndims):
        if not X_parts:
            out.append(None)
            continue
        out.append((np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0), int(gt_ndim)))
    return out


# ---------------------------------------------------------------------------
# Prediction: several classifiers over the same images, features computed once
# ---------------------------------------------------------------------------

class PredictionJob(NamedTuple):
    """One trained classifier to predict with: name, ObjectSegmenter, input channel keys,
    feature string, and its probability classifier (or None for labels only).

    ``classes``: for a shared (multi-class) classifier, ``{output name: APOC class}``;
    one forest pass then gives every class's segments, and their probabilities
    when ``prob_clf`` is not None (``True`` is enough: the probabilities come from
    the same pass). Without ``classes`` the job's output is named ``name`` and
    uses the classifier's positive class.
    """
    name: str
    clf: object
    channels: Sequence[Hashable]
    feature_string: str
    prob_clf: object = None
    classes: Optional[Dict[str, int]] = None


def _job_classes(j: PredictionJob) -> Dict[str, int]:
    if j.classes:
        return dict(j.classes)
    return {j.name: int(getattr(j.clf, "positive_class_identifier_from_file", 2))}


def _predict_one_pass(j: PredictionJob, feats) -> Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Segments (and probabilities) of every class of ``j`` from one forest pass."""
    from behav3d.preprocessing.segmentation.apoc_forest import forest_runner, segments_of

    if not getattr(j.clf, "opencl_file", None):  # not an APOC classifier file: use its own predict
        return _predict_per_output(j, feats)
    classes = _job_classes(j)
    runner = forest_runner(j.clf, list(classes.values()) if j.prob_clf is not None else [])
    class_map, probs = runner.run(feats)
    out = {}
    for name, k in classes.items():
        lab = np.asarray(segments_of(class_map, k)).astype(np.int16)
        prb = np.asarray(probs[k]).astype(np.float32) if j.prob_clf is not None else None
        out[name] = (lab, prb)
    return out


def _predict_per_output(j: PredictionJob, feats) -> Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """The same outputs with one forest pass per image (less GPU memory at once)."""
    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    out = {}
    saved = getattr(j.clf, "positive_class_identifier_from_file", 2)
    try:
        for name, k in _job_classes(j).items():
            j.clf.positive_class_identifier_from_file = k
            lab = np.asarray(j.clf.predict(features=list(feats))).astype(np.int16)
            prb = None
            if j.prob_clf is not None:
                prob_clf = j.prob_clf if not j.classes else _get_probability_classifier(j.clf, k)
                prb = np.asarray(prob_clf.predict(features=list(feats))).astype(np.float32)
            out[name] = (lab, prb)
    finally:
        j.clf.positive_class_identifier_from_file = saved
    return out


def predict_multi(
    channel_images: Dict[Hashable, object],
    jobs: Sequence[PredictionJob],
    timepoints: Optional[Sequence[int]] = None,
    stats: Optional[Dict] = None,
    progress_cb: Optional[Callable] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Labels (and probability maps) of several classifiers, sharing feature images per timepoint.

    ``channel_images``: ``{channel key: (T, Z, Y, X) or single image}``.
    ``timepoints``: which timepoints to predict (default: all). Returns
    ``{name: (labels int16, probability float32 or None)}``, stacked over
    ``timepoints`` when the images have a time axis (a shared classifier's job
    gives one entry per name in its ``classes``).

    Each classifier runs its forest once per timepoint for its segments and
    probabilities together (``apoc_forest``); when the GPU runs out of memory a
    timepoint falls back to features per classifier and one pass per image.
    """
    jobs = list(jobs)
    if not jobs:
        return {}
    first = channel_images[jobs[0].channels[0]]
    has_time = getattr(first, "ndim", 0) == 4
    if timepoints is None:
        timepoints = range(first.shape[0]) if has_time else [0]
    timepoints = list(timepoints)

    names = [name for j in jobs for name in _job_classes(j)]
    labels: Dict[str, list] = {name: [] for name in names}
    probs: Dict[str, list] = {name: [] for name in names}
    totals: Dict = {}
    warned = False
    out_order = list(jobs)
    jobs = [jobs[k] for k in classifier_order([(list(j.channels), j.feature_string) for j in jobs])]

    def _run(cache, j, predict):
        feats = cache.features_for(list(j.channels), j.feature_string)
        result = predict(j, feats)
        feats = None
        cache.release(list(j.channels), j.feature_string)
        return result

    for n_done, t in enumerate(timepoints):
        if progress_cb is not None:
            progress_cb(n_done, len(timepoints), f"Preview {n_done + 1}/{len(timepoints)}…")
        used = {c for j in jobs for c in j.channels}
        cache = FeatureCache(_frame_images(channel_images, used, t))
        try:
            cache.register((list(j.channels), j.feature_string) for j in jobs)
            frame = {}
            for j in jobs:
                frame.update(_run(cache, j, _predict_one_pass))
            _add_stats(totals, cache)
        except Exception as exc:
            if not is_gpu_memory_error(exc):
                raise
            cache.clear()
            del cache
            gc.collect()
            if log is not None and not warned:
                log("  ⚠️ GPU memory too small to share features; predicting per classifier and per image.")
                warned = True
            frame = {}
            for j in jobs:
                own = FeatureCache(_frame_images(channel_images, j.channels, t))
                own.register([(list(j.channels), j.feature_string)])
                frame.update(_run(own, j, _predict_per_output))
                _add_stats(totals, own)
                own.clear()
        else:
            cache.clear()
            del cache
        for name, (lab, prb) in frame.items():
            labels[name].append(lab)
            if prb is not None:
                probs[name].append(prb)

    if stats is not None:
        stats.update(
            computed=totals.get("computed", 0),
            requested=totals.get("requested", 0),
            timepoints=len(timepoints),
            timepoints_total=len(timepoints),
        )

    out = {}
    for name in (n for j in out_order for n in _job_classes(j)):
        lab = labels[name]
        prb = probs[name]
        if has_time:
            out[name] = (np.stack(lab, axis=0), np.stack(prb, axis=0) if prb else None)
        else:
            out[name] = (lab[0], prb[0] if prb else None)
    return out


def sharing_summary(stats: Dict, labelled: bool = False) -> str:
    """One readable line from a ``stats`` dict filled by the functions above."""
    computed = int(stats.get("computed", 0))
    requested = int(stats.get("requested", 0))
    n_t = int(stats.get("timepoints", 0))
    n_total = int(stats.get("timepoints_total", n_t))
    saved = requested - computed
    if labelled:
        where = f"Features on {n_t} of {n_total} example timepoint(s) (those with labels)"
    else:
        where = f"Features on {n_t} timepoint(s)"
    return (
        f"{where}; {computed} feature images computed"
        + (f", {saved} reused between classifiers instead of recomputed" if saved > 0 else "")
    )
