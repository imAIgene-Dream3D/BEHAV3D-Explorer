"""Synthetic sphere data and helpers for the APOC feature-sharing tests and benchmark.

No real data: three channels of spheres in noise.

* channel 0 — small bright spheres ("T cells")
* channel 1 — both kinds, dimmer (the channel both classifiers share)
* channel 2 — large spheres ("organoids")
"""
from pathlib import Path

import numpy as np
import pandas as pd

# The user's example: T cells on channels 0+1, organoids on channels 1+2, both
# with difference_of_gaussian=5, so that feature on channel 1 is shared.
TCELL_FEATURES = "original gaussian_blur=1 difference_of_gaussian=5 laplace_box_of_gaussian_blur=1"
ORGANOID_FEATURES = "gaussian_blur=2 difference_of_gaussian=5 sobel_of_gaussian_blur=2"
DEAD_FEATURES = "gaussian_blur=2 difference_of_gaussian=5"
JOBS = {
    "tcell": ([0, 1], TCELL_FEATURES),
    "organoid": ([1, 2], ORGANOID_FEATURES),
    "dead": ([2], DEAD_FEATURES),
}


def _spheres(shape, n, radius_range, rng):
    """Boolean (Z, Y, X) volume with ``n`` random spheres."""
    vol = np.zeros(shape, dtype=bool)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    for _ in range(n):
        r = rng.uniform(*radius_range)
        c = [rng.uniform(r * 0.5, s - r * 0.5) for s in shape]
        vol |= ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) <= r ** 2
    return vol


def sphere_stack(n_timepoints=6, shape=(16, 64, 64), seed=0, n_small=10, n_large=2):
    """``(image (T, 3, Z, Y, X) uint16, small (T, Z, Y, X) bool, large (T, Z, Y, X) bool)``."""
    rng = np.random.default_rng(seed)
    T = n_timepoints
    img = np.empty((T, 3) + tuple(shape), dtype=np.uint16)
    small = np.empty((T,) + tuple(shape), dtype=bool)
    large = np.empty((T,) + tuple(shape), dtype=bool)
    z = shape[0]
    for t in range(T):
        small[t] = _spheres(shape, n_small, (max(1.5, z / 10), max(2.5, z / 6)), rng)
        large[t] = _spheres(shape, n_large, (max(3.0, z / 4), max(4.0, z / 2.5)), rng) & ~small[t]
        noise = rng.normal(100, 25, size=(3,) + tuple(shape))
        ch0 = noise[0] + 900 * small[t]
        ch1 = noise[1] + 400 * small[t] + 400 * large[t]
        ch2 = noise[2] + 900 * large[t]
        img[t] = np.clip(np.stack([ch0, ch1, ch2]), 0, 65535).astype(np.uint16)
    return img, small, large


def paint_labels(foreground, painted_timepoints, seed=1, fg_fraction=0.08, bg_fraction=0.01):
    """Sparse "strokes": label 2 on some foreground voxels, label 1 on some background voxels,
    only at ``painted_timepoints``. ``foreground``: (T, Z, Y, X) bool."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(foreground.shape, dtype=np.uint8)
    for t in painted_timepoints:
        r = rng.random(foreground.shape[1:])
        labels[t][foreground[t] & (r < fg_fraction)] = 2
        labels[t][~foreground[t] & (r < bg_fraction)] = 1
    return labels


def fit_classifier(path, X, y, gt_ndim, feature_string, channel_names, max_depth=2, num_ensembles=10):
    """Fit and write an APOC classifier file the way the training widget does."""
    import apoc
    from sklearn.ensemble import RandomForestClassifier

    from behav3d.preprocessing.segmentation.apoc_train import _write_classifier_channel_metadata

    path = Path(path)
    if path.exists():
        path.unlink()
    clf = apoc.ObjectSegmenter(opencl_filename=str(path), max_depth=max_depth,
                               num_ensembles=num_ensembles, positive_class_identifier=2)
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=num_ensembles, random_state=0)
    rf.fit(X, y)
    clf.classifier = rf
    clf._feature_importances = rf.feature_importances_
    clf.num_features = X.shape[1]
    clf.num_ground_truth_dimensions = gt_ndim
    clf.feature_specification = feature_string
    clf.to_opencl_file(str(path))
    _write_classifier_channel_metadata(str(path), list(channel_names))
    return apoc.ObjectSegmenter(opencl_filename=str(path))


def train_synthetic_classifiers(pixelclass_dir, img, small, large, painted=(0, 1), jobs=None,
                                max_depth=2, num_ensembles=10):
    """Train the tcell / organoid / dead classifiers on ``img`` (T, C, Z, Y, X); returns ``{ct: path}``."""
    from behav3d.preprocessing.segmentation.apoc_features import TrainingJob, training_pixels_multi
    from behav3d.preprocessing.segmentation.apoc_train import _classifier_path

    jobs = jobs or JOBS
    pixelclass_dir = Path(pixelclass_dir)
    pixelclass_dir.mkdir(parents=True, exist_ok=True)
    channel_images = {c: img[:, c] for c in range(img.shape[1])}
    truth = {"tcell": small, "organoid": large, "dead": large}
    names = list(jobs)
    data = training_pixels_multi(
        channel_images,
        [TrainingJob(paint_labels(truth[ct], painted, seed=i + 1), jobs[ct][0], jobs[ct][1])
         for i, ct in enumerate(names)],
    )
    paths = {}
    for ct, (X, y, nd) in zip(names, data):
        path = _classifier_path(pixelclass_dir, ct)
        fit_classifier(path, X, y, nd, jobs[ct][1], [f"Channel {c}" for c in jobs[ct][0]],
                       max_depth=max_depth, num_ensembles=num_ensembles)
        paths[ct] = path
    return paths


def segmentation_project(root, img, sample_names=("s1",), with_dead=True):
    """An output folder + metadata ``run_apoc_segmentation`` can run on: one raw zarr per sample
    (``img`` (T, C, Z, Y, X) for each), organoid + tcell cell types, optional dead channel."""
    from behav3d.io.images import save_as_zarr

    root = Path(root)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in sample_names:
        raw = raw_dir / f"{name}.zarr"
        if not raw.exists():
            save_as_zarr(img, raw)
        rows.append({
            "sample_name": name,
            "raw_image_path": str(raw),
            "dimension_order": "TCZYX",
            "or_organoid_line_condition": "a",
            "im_tcell_line_condition": "b",
            "dead_channel": "Channel 2" if with_dead else None,
        })
    return pd.DataFrame(rows)


def read_outputs(output_dir, sample_names=("s1",)):
    """``{file name: array}`` of every segmentation output zarr."""
    import zarr

    out = {}
    for name in sample_names:
        for p in sorted((Path(output_dir) / "images" / name).glob("*.zarr")):
            out[p.name] = np.asarray(zarr.open(str(p), mode="r"))
    return out


def opencl_available():
    """True when an OpenCL device can run an APOC feature."""
    try:
        import apoc

        apoc.generate_feature_stack(np.zeros((4, 4, 4), np.float32), "gaussian_blur=1")
        return True
    except Exception:
        return False
