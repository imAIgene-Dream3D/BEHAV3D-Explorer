"""Synthetic projects, trainers and helpers for the end-to-end pipeline tests.

No real data. Every image is generated here from fixed seeds: blurred spheres in Gaussian
noise, with the ground truth (centres, label images, planted intensities) returned next to it.
The trainers are test fixtures that write the same model files the app's own training widgets
write; the analysis itself is always the app's own code.

Main project (T=5, Z=10, 40x40, 1 um/px, 2 min/frame), channels:
* ch0: three T cells (r=3), intensity 1:2:3. Cell 1 circles organoid A, touching it; cell 2
  moves 1.5 px/frame in x; cell 3 is slow (0.4 px/frame).
* ch1: organoid A (r=6, static).  ch2: organoid B (r=6, static).
* ch3: dead dye. Background only, except inside organoid A from t=2 (>=3x background) and a
  small blob on cell 1 from t=1.
Frames are 0-based (``position_t``).
"""
from __future__ import annotations

import math
import os
import copy
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# constants (also the known answers the tests check)
# ─────────────────────────────────────────────────────────────────────────────
T_MAIN = 5
SHAPE_MAIN = (10, 40, 40)            # Z, Y, X
PIXEL_UM = 1.0
TIME_INTERVAL = 2                    # minutes per frame
TIME_UNIT = "m"
CELL_R = 3.0
ORG_R = 6.0
FAST_STEP = 1.5                      # px / frame, cells 1 and 2
SLOW_STEP = 0.4                      # px / frame, cell 3
INTENSITY = {1: 300.0, 2: 600.0, 3: 900.0}   # above background, ratio 1:2:3
BACKGROUND = 100.0
NOISE_SD = 15.0
ORG_INTENSITY = 600.0
DEAD_ORG_START = 2                   # dye rises inside organoid A from this frame
DEAD_BLOB_START = 1                  # dye blob on cell 1 from this frame (never t=0)
DEAD_INTENSITY = 600.0               # >= 3x BACKGROUND above background
ORG_A_CENTER = (4.5, 13.0, 13.0)
ORG_B_CENTER = (4.5, 30.0, 30.0)
CONTACT_THRESHOLD_UM = 0.0           # the UI default
CELL_TYPES_MAIN = ("tcell", "orga", "orgb")
ORGANOID_TYPES = ("orga", "orgb")
DEAD_CHANNEL = 3

# Pixel Classifier settings the tests pass for the tiny organoids (the defaults - EDT 12,
# size 1000, opening 3 - are meant for real organoids and remove these r=6 spheres).
PC_ORGANOID_OVERRIDES = dict(
    organoid_edt_thresholds={ct: 1.0 for ct in ORGANOID_TYPES},
    organoid_segment_size_mins={ct: 100 for ct in ORGANOID_TYPES},
    organoid_opening_nr_pixels={ct: 1 for ct in ORGANOID_TYPES},
)


def speed_um_per_h(step_px):
    """Expected ``speed`` for a cell moving ``step_px`` per frame (features use um/h)."""
    from behav3d.core.utils import convert_time

    return step_px * PIXEL_UM / convert_time(TIME_INTERVAL, TIME_UNIT)


# ─────────────────────────────────────────────────────────────────────────────
# generator
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Synth:
    """A generated image plus its ground truth."""
    img: np.ndarray                         # (T, C, Z, Y, X) uint16
    centres: dict                           # {cell_id: [(z, y, x) per frame]}
    labels: np.ndarray                      # (T, Z, Y, X) uint16 cell labels (cell_id)
    masks: dict = field(default_factory=dict)   # {cell type: (T, Z, Y, X) bool}
    channels: dict = field(default_factory=dict)  # {cell type: [channel]}
    radius: float = CELL_R
    org_centres: dict = field(default_factory=dict)   # {organoid type: (z, y, x)}
    type_centres: dict = field(default_factory=dict)  # {cell type: {cell_id: centres}} if not all cells


def _ball(shape, centre, r):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2) <= r ** 2


def _blur(vol, sigma=0.7):
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(vol.astype(np.float32), sigma)


def _main_tracks(T):
    """Centres per frame for the three T cells (see module docstring)."""
    zc = ORG_A_CENTER[0]
    orbit = ORG_R + CELL_R - 1.0          # cell 1 overlaps organoid A by ~1 px: always in contact
    dtheta = 2 * math.asin(FAST_STEP / (2 * orbit))
    cell1 = [(zc, ORG_A_CENTER[1] + orbit * math.sin(t * dtheta),
              ORG_A_CENTER[2] + orbit * math.cos(t * dtheta)) for t in range(T)]
    cell2 = [(zc, 32.0, 6.0 + FAST_STEP * t) for t in range(T)]
    cell3 = [(zc, 6.0 + SLOW_STEP * t, 32.0) for t in range(T)]
    return {1: cell1, 2: cell2, 3: cell3}


def _check_layout(centres, shape, r, organoids=(), keep_off=()):
    """The generator's own sanity checks: spacing, edges, Z centring, contact layout."""
    ids = sorted(centres)
    T = len(centres[ids[0]])
    for t in range(T):
        for i in ids:
            z, y, x = centres[i][t]
            assert r + 2 <= y <= shape[1] - 1 - (r + 2), f"cell {i} too close to the Y edge at t={t}"
            assert r + 2 <= x <= shape[2] - 1 - (r + 2), f"cell {i} too close to the X edge at t={t}"
            assert abs(z - (shape[0] - 1) / 2) <= 0.5, f"cell {i} not centred in Z"
        for a in ids:
            for b in ids:
                if a < b:
                    d = math.dist(centres[a][t], centres[b][t])
                    assert d >= 2 * r + 3, f"cells {a},{b} only {d:.1f} px apart at t={t}"
        for org_c, org_r in organoids:
            for i in keep_off:
                d = math.dist(centres[i][t], org_c) - org_r - r
                assert d >= CONTACT_THRESHOLD_UM + 3, f"cell {i} within contact range at t={t}"


def main_synth(seed=0, T=T_MAIN, shape=SHAPE_MAIN):
    """The main project's image (T, 4, Z, Y, X) and ground truth."""
    rng = np.random.default_rng(seed)
    centres = _main_tracks(T)
    _check_layout(centres, shape, CELL_R,
                  organoids=[(ORG_A_CENTER, ORG_R), (ORG_B_CENTER, ORG_R)], keep_off=(2, 3))
    for t in range(1, 4):   # cell 1 touches organoid A
        d = math.dist(centres[1][t], ORG_A_CENTER)
        assert d <= ORG_R + CELL_R, f"cell 1 not in contact with organoid A at t={t}"

    org_a = _ball(shape, ORG_A_CENTER, ORG_R)
    org_b = _ball(shape, ORG_B_CENTER, ORG_R)
    img = np.empty((T, 4) + shape, dtype=np.uint16)
    labels = np.zeros((T,) + shape, dtype=np.uint16)
    tmask = np.zeros((T,) + shape, dtype=bool)
    dead = np.zeros((T,) + shape, dtype=bool)
    for t in range(T):
        ch0 = np.zeros(shape, np.float32)
        for cid, cs in centres.items():
            ball = _ball(shape, cs[t], CELL_R)
            labels[t][ball] = cid
            ch0 += INTENSITY[cid] * ball
        tmask[t] = labels[t] > 0
        dye = np.zeros(shape, np.float32)
        if t >= DEAD_ORG_START:
            dye += DEAD_INTENSITY * org_a
            dead[t] |= org_a
        if t >= DEAD_BLOB_START:
            blob = _ball(shape, centres[1][t], CELL_R - 1)
            dye += DEAD_INTENSITY * blob
            dead[t] |= blob
        chans = [ch0, ORG_INTENSITY * org_a, ORG_INTENSITY * org_b, dye]
        for c, ch in enumerate(chans):
            noisy = BACKGROUND + _blur(ch) + rng.normal(0, NOISE_SD, shape)
            img[t, c] = np.clip(noisy, 0, 65535).astype(np.uint16)
    masks = {"tcell": tmask, "orga": np.broadcast_to(org_a, (T,) + shape).copy(),
             "orgb": np.broadcast_to(org_b, (T,) + shape).copy(), "dead": dead}
    return Synth(img=img, centres=centres, labels=labels, masks=masks,
                 channels={"tcell": [0], "orga": [1], "orgb": [2], "dead": [3]},
                 org_centres={"orga": ORG_A_CENTER, "orgb": ORG_B_CENTER})


# Multicolor project: two T-cell colours; colour 2's cell 4 partly overlaps colour 1's cell 2
MC_BASE = "tcells"
MC_TYPES = ("tcells_1_multicolor", "tcells_2_multicolor")
MC_R4 = 2.5            # cell 4 is smaller, so cell 2 wins the overlap in the app's cleanup
MC_OFFSET4 = 4.0       # x offset of cell 4 from cell 2: overlap depth CELL_R + MC_R4 - 4 = 1.5 px


def multicolor_synth(seed=2, T=T_MAIN, shape=SHAPE_MAIN):
    rng = np.random.default_rng(seed)
    zc = (shape[0] - 1) / 2
    c = {1: [(zc, 10.0, 8.0 + FAST_STEP * t) for t in range(T)],
         2: [(zc, 29.0, 8.0 + FAST_STEP * t) for t in range(T)],
         3: [(zc, 10.0, 30.0 + SLOW_STEP * t) for t in range(T)]}
    c[4] = [(z, y, x + MC_OFFSET4) for z, y, x in c[2]]
    _check_layout({k: c[k] for k in (1, 2, 3)}, shape, CELL_R)
    for t in range(T):
        d = math.dist(c[2][t], c[4][t])
        assert d < CELL_R + MC_R4 and d > CELL_R, "cells 2 and 4 must overlap partly"
        for k in (1, 3):
            assert math.dist(c[k][t], c[4][t]) >= CELL_R + MC_R4 + 3
        assert MC_R4 + 2 <= c[4][t][2] <= shape[2] - 1 - (MC_R4 + 2)
    radius = {1: CELL_R, 2: CELL_R, 3: CELL_R, 4: MC_R4}
    colour = {1: 0, 2: 0, 3: 1, 4: 1}
    img = np.empty((T, 4) + shape, dtype=np.uint16)
    labels = np.zeros((T,) + shape, dtype=np.uint16)
    masks = {ct: np.zeros((T,) + shape, dtype=bool) for ct in MC_TYPES}
    for t in range(T):
        chans = [np.zeros(shape, np.float32) for _ in range(4)]
        for cid in (4, 3, 1, 2):           # cell 2 painted last: it owns the overlap in `labels`
            ball = _ball(shape, c[cid][t], radius[cid])
            labels[t][ball] = cid
            chans[colour[cid]] += 600.0 * ball
            masks[MC_TYPES[colour[cid]]][t] |= ball
        for ch_i, ch in enumerate(chans):
            noisy = BACKGROUND + _blur(ch) + rng.normal(0, NOISE_SD, shape)
            img[t, ch_i] = np.clip(noisy, 0, 65535).astype(np.uint16)
    type_centres = {MC_TYPES[0]: {1: c[1], 2: c[2]}, MC_TYPES[1]: {3: c[3], 4: c[4]},
                    f"{MC_BASE}_merged": c}
    return Synth(img=img, centres=c, labels=labels, masks=masks,
                 channels={MC_TYPES[0]: [0], MC_TYPES[1]: [1]}, type_centres=type_centres)


def multicolor_project(root):
    synth = multicolor_synth()
    write_raw(root, "s1", synth.img)
    md = metadata_rows(root, ("s1",), cell_types=MC_TYPES, dead_channel=None)
    return synth, make_loader(root, md)


# Cellpose projects: the pretrained models need cells of a realistic size (diameter ~14 px).
CP_SHAPE = (18, 64, 64)
CP_CELL_R = 7.0
CP_ORG_R = 8.0
CP_ORG_CENTER = (8.5, 46.0, 46.0)
CP_CELL_TYPES = ("tcell", "orga")


def cellpose_synth(T=3, shape=CP_SHAPE, seed=1):
    """Three large T cells (cells 1 and 2 fast, cell 3 slow, as in the main project) and one
    organoid, 4 channels (ch2 empty, ch3 dye-free), no contact."""
    rng = np.random.default_rng(seed)
    zc = (shape[0] - 1) / 2
    centres = {1: [(zc, 14.0, 12.0 + FAST_STEP * t) for t in range(T)],
               2: [(zc, 14.0, 44.0 + FAST_STEP * t) for t in range(T)],
               3: [(zc, 44.0, 14.0 + SLOW_STEP * t) for t in range(T)]}
    _check_layout(centres, shape, CP_CELL_R, organoids=[(CP_ORG_CENTER, CP_ORG_R)], keep_off=(1, 2, 3))
    org = _ball(shape, CP_ORG_CENTER, CP_ORG_R)
    img = np.empty((T, 4) + shape, dtype=np.uint16)
    labels = np.zeros((T,) + shape, dtype=np.uint16)
    for t in range(T):
        ch0 = np.zeros(shape, np.float32)
        for cid, cs in centres.items():
            ball = _ball(shape, cs[t], CP_CELL_R)
            labels[t][ball] = cid
            ch0 += INTENSITY[cid] * ball
        chans = [ch0, ORG_INTENSITY * org, np.zeros(shape, np.float32), np.zeros(shape, np.float32)]
        for c, ch in enumerate(chans):
            noisy = BACKGROUND + _blur(ch) + rng.normal(0, NOISE_SD, shape)
            img[t, c] = np.clip(noisy, 0, 65535).astype(np.uint16)
    masks = {"tcell": labels > 0, "orga": np.broadcast_to(org, (T,) + shape).copy()}
    return Synth(img=img, centres=centres, labels=labels, masks=masks,
                 channels={"tcell": [0], "orga": [1], "dead": [3]}, radius=CP_CELL_R,
                 org_centres={"orga": CP_ORG_CENTER})


def cellpose_project(root, T=3, shape=CP_SHAPE):
    """s1 only. The channel labels go to ``behav3d_parameters.yml`` in the output folder, which
    is where the Cellpose v3 and Otsu backends read them (the UI's _persist_channel_config)."""
    import yaml

    synth = cellpose_synth(T=T, shape=shape)
    write_raw(root, "s1", synth.img)
    md = metadata_rows(root, ("s1",), cell_types=CP_CELL_TYPES)
    loader = make_loader(root, md)
    (Path(root) / "behav3d_parameters.yml").write_text(yaml.safe_dump(
        {"cellpose": {"labels_mode": "same_for_all",
                      "channel_labels": {0: "tcell", 1: "orga", 3: "dead"}}}))
    return synth, loader


# ─────────────────────────────────────────────────────────────────────────────
# projects
# ─────────────────────────────────────────────────────────────────────────────
def write_raw(root, sample, img):
    """Raw zarr at ``images/<s>/<s>.zarr`` (where the Cellpose backends read it)."""
    from behav3d.io.formats.zarr import save_as_zarr

    raw = Path(root) / "images" / sample / f"{sample}.zarr"
    raw.parent.mkdir(parents=True, exist_ok=True)
    save_as_zarr(img, raw)
    return raw


def metadata_rows(root, samples, cell_types=CELL_TYPES_MAIN, dead_channel=DEAD_CHANNEL,
                  with_path_columns=True):
    """One metadata row per sample. ``with_path_columns=False`` leaves out the per-cell-type
    segments/tracks path columns and ``dead_mask_path``, as in a CSV written before any step
    ran: loading it must fill them in (``load_behav3d_metadata``)."""
    rows = []
    for i, s in enumerate(samples):
        row = {
            "sample_name": s,
            "exp_nr": 1,
            "well": f"A{i + 1}",
            "pixel_distance_xy": PIXEL_UM,
            "pixel_distance_z": PIXEL_UM,
            "distance_unit": "um",
            "time_interval": TIME_INTERVAL,
            "time_unit": TIME_UNIT,
            "raw_image_path": str(Path(root) / "images" / s / f"{s}.zarr"),
            "dimension_order": "TCZYX",
            "dead_channel": dead_channel,
        }
        if with_path_columns:
            # what the metadata form writes: the columns exist, empty until a step fills them
            row["dead_mask_path"] = None
        for ct in cell_types:
            prefix = "or" if ct.startswith("org") else "im"
            row[f"{prefix}_{ct}_line_condition"] = "ctrl" if i == 0 else "treated"
            if with_path_columns:
                for col in ("segments_image_path", "tracks_image_path", "tracks_csv_path"):
                    row[f"{prefix}_{ct}_{col}"] = None
        rows.append(row)
    md = pd.DataFrame(rows)
    if dead_channel is None:
        md = md.drop(columns=["dead_channel", "dead_mask_path"], errors="ignore")
    return md


def make_loader(root, md, extra_params=None):
    """The ``metadata_loader`` stand-in the tabs and backends read (same shape as the one in
    ``test_accept_backends``)."""
    from behav3d.core.metadata import load_behav3d_metadata

    root = Path(root)
    csv = root / "metadata.csv"
    md.to_csv(csv, index=False)
    # The app always reads the metadata back through its loader (dtypes, missing path columns
    # filled in), so every case does the same.
    md = load_behav3d_metadata(str(csv))
    params = {
        "paths": {"metadata_csv": str(csv)},
        "apoc": {}, "pixel_classifier": {}, "convpaint": {},
        "cellpose": {"channel_labels": {0: "tcell", 1: "orga", 3: "dead"}},
        "cellpose_sam": {"channel_selection": {"tcell": [0]}},
    }
    if extra_params:
        params.update(extra_params)
    return SimpleNamespace(metadata=md, output_dir=str(root), metadata_csv_path=str(csv),
                           _loaded_csv_path=str(csv), behav3d_parameters=params,
                           metadata_loaded=SimpleNamespace(connect=lambda *a, **k: None))


def main_project(root, samples=("s1", "s2"), seed=0, cell_types=CELL_TYPES_MAIN):
    """Raw zarr per sample (same synthetic image for each), metadata and loader."""
    synth = main_synth(seed=seed)
    for s in samples:
        write_raw(root, s, synth.img)
    # written as before any step ran: no path columns (the loader adds them)
    md = metadata_rows(root, samples, cell_types=cell_types, with_path_columns=False)
    return synth, make_loader(root, md)


# ─────────────────────────────────────────────────────────────────────────────
# trainers (test fixtures that write the app's model files)
# ─────────────────────────────────────────────────────────────────────────────
def train_pixel_classifier(root, synth, cell_types, frames=(0, 3), n_pick=6000, seed=0):
    """One ``PixelClassifier_<Ct>.joblib`` per cell type (plus ``Death`` for "dead"), the
    recipe of ``test_accept_backends.pc_project``: a small random forest on the plugin's own
    ``make_features`` of all channels."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    from behav3d.preprocessing.segmentation.napari_pixelclassifier import make_features

    feat_fn = make_features(PIXEL_UM, PIXEL_UM, verbose=False)
    feats = [feat_fn(synth.img[t].astype(np.float32)) for t in frames]
    feats = np.concatenate([f.reshape(-1, f.shape[-1]) for f in feats])
    rng = np.random.default_rng(seed)
    out = Path(root) / "images" / "PixelClassification"
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ct in cell_types:
        truth = np.concatenate([synth.masks[ct][t].reshape(-1) for t in frames])
        fg = np.flatnonzero(truth)
        bg = np.flatnonzero(~truth)
        pick = np.concatenate([rng.choice(fg, min(n_pick // 2, fg.size), replace=False),
                               rng.choice(bg, min(n_pick // 2, bg.size), replace=False)])
        y = np.where(truth[pick], 2, 1)
        clf = RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0, n_jobs=1)
        clf.fit(feats[pick], y)
        name = "Death" if ct == "dead" else ct.capitalize()
        path = out / f"PixelClassifier_{name}.joblib"
        joblib.dump(clf, path)
        paths[ct] = path
    return paths


def _sparse_labels(truth, frames, seed, fg_fraction=0.25, bg_fraction=0.03):
    """Painted "strokes": 2 on some foreground voxels, 1 on some background voxels, only at
    ``frames`` (the shape of a napari label layer the training widgets read)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros(truth.shape, np.uint8)
    for t in frames:
        r = rng.random(truth.shape[1:])
        lab[t][truth[t] & (r < fg_fraction)] = 2
        lab[t][~truth[t] & (r < bg_fraction)] = 1
    return lab


APOC_FEATURES = "original gaussian_blur=1 difference_of_gaussian=2 laplace_box_of_gaussian_blur=1"


def train_apoc(root, synth, cell_types, frames=(0, 3)):
    """APOC ``.cl`` per cell type (plus ``PixelClassifier_Death.cl`` for "dead"), with the same
    helpers ``test/_apoc_synth.py`` uses (the training widget's own feature code)."""
    from _apoc_synth import fit_classifier

    from behav3d.preprocessing.segmentation.apoc_features import TrainingJob, training_pixels_multi
    from behav3d.preprocessing.segmentation.apoc_train import _classifier_path

    pdir = Path(root) / "images" / "PixelClassification"
    pdir.mkdir(parents=True, exist_ok=True)
    channel_images = {c: synth.img[:, c] for c in range(synth.img.shape[1])}
    jobs = [TrainingJob(_sparse_labels(synth.masks[ct], frames, seed=i + 1), synth.channels[ct],
                        APOC_FEATURES) for i, ct in enumerate(cell_types)]
    data = training_pixels_multi(channel_images, jobs)
    paths = {}
    for ct, job, (X, y, nd) in zip(cell_types, jobs, data):
        path = _classifier_path(pdir, ct)
        fit_classifier(path, X, y, nd, APOC_FEATURES, [f"Channel {c}" for c in job.channels],
                       max_depth=4, num_ensembles=10)
        paths[ct] = path
    return paths


def train_apoc_shared(root, synth, cell_types, strategy, frames=(0, 3), seed=2):
    """One multi-class ``PixelClassifier_Shared.cl`` for ``cell_types`` (label order = metadata
    order), header written as the training widget does (``test/test_apoc_shared.py``)."""
    from _apoc_synth import fit_classifier
    from apoc import PixelClassifier

    from behav3d.preprocessing.segmentation.apoc_features import FeatureCache
    from behav3d.preprocessing.segmentation.apoc_header import shared_settings_values, write_header

    channels = sorted({c for ct in cell_types for c in synth.channels[ct]})
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [], []
    for t in frames:
        r = rng.random(synth.img.shape[2:])
        lab = np.zeros(synth.img.shape[2:], np.uint8)
        anyfg = np.zeros(lab.shape, bool)
        for k, ct in enumerate(cell_types):
            m = synth.masks[ct][t]
            lab[m & (r < 0.3)] = 2 + k
            anyfg |= m
        lab[~anyfg & (r < 0.03)] = 1
        feats = FeatureCache({c: synth.img[t, c] for c in channels}).features_for(channels, APOC_FEATURES)
        X, y = PixelClassifier._to_np(None, [np.asarray(f) for f in feats], lab)
        X_parts.append(X)
        y_parts.append(y)
    pdir = Path(root) / "images" / "PixelClassification"
    pdir.mkdir(parents=True, exist_ok=True)
    path = pdir / "PixelClassifier_Shared.cl"
    fit_classifier(path, np.concatenate(X_parts), np.concatenate(y_parts), 3, APOC_FEATURES,
                   [f"Channel {c}" for c in channels], max_depth=5, num_ensembles=20)
    write_header(path, shared_settings_values([(ct, strategy, {}) for ct in cell_types]))
    return path


# The training widget's defaults (``convpaint_train.py`` ``_build_model``).
CONVPAINT_WIDGET_DEFAULTS = dict(channel_mode="multi", normalize=2, image_downsample=1,
                                 seg_smoothening=1, clf_iterations=100, clf_learning_rate=0.1,
                                 clf_depth=5, tile_annotations=False, tile_image=False,
                                 use_dask=False)


def train_convpaint(root, synth, cell_types, alias="gaussian", frames=(0, 2, 4), device="cpu",
                    with_death=True, fg_fraction=0.6, bg_fraction=0.1, channel_mode="multi"):
    """Unified ConvPaint model + label map + input channels (and the death model), the steps of
    the training widget's ``_do_train`` (``convpaint_train.py``) without its napari Viewer.

    One deviation: the widget trains on whole ``(C, Z, Y, X)`` frames, but segmentation runs per
    Z slice (``segment_per_z``). On this data whole-frame training gave a much weaker model
    (T-cell recall 0.60 vs 0.98 per slice), so the fixture trains on the annotated 2D slices.
    The saved files are the same. The death model is built with the widget's own helper
    (``build_death_model``) and trained per slice too, on ``(C, Y, X)`` slices (a 2D ``(Y, X)``
    slice would make ConvPaint switch the model to "single").

    ``channel_mode`` overrides the widget default ("multi") for the main model, e.g. "single"
    for a one-channel model."""
    from napari_convpaint import ConvpaintModel

    from behav3d.preprocessing.segmentation.convpaint_label_map import (
        BACKGROUND_LABEL, build_label_map, death_input_channels_path, save_input_channels,
        save_label_map, unified_input_channels_path, unified_label_map_path, unified_model_path)
    from behav3d.preprocessing.segmentation.convpaint_train import _death_model_path

    pdir = Path(root) / "images" / "PixelClassification"
    pdir.mkdir(parents=True, exist_ok=True)
    label_map = build_label_map(list(cell_types))
    channels = sorted({c for ct in cell_types for c in synth.channels[ct]})
    rng = np.random.default_rng(3)
    images, annots = [], []
    for t in frames:
        r = rng.random(synth.img.shape[2:])
        lab = np.zeros(synth.img.shape[2:], np.uint8)
        anyfg = np.zeros(lab.shape, bool)
        for ct in cell_types:
            m = synth.masks[ct][t]
            lab[m & (r < fg_fraction)] = int(label_map["celltype_to_label"][ct])
            anyfg |= m
        lab[~anyfg & (r < bg_fraction)] = BACKGROUND_LABEL
        frame = synth.img[t][channels].astype(np.float32)
        for z in range(lab.shape[0]):
            if np.any(lab[z]):
                images.append(frame[:, z])
                annots.append(lab[z])
    model = ConvpaintModel(alias)
    model.set_params(**{**CONVPAINT_WIDGET_DEFAULTS, "channel_mode": channel_mode})
    model.train(images, annots, fe_use_device=device, clf_use_device=device)
    model.save(str(unified_model_path(pdir)))
    save_label_map(unified_label_map_path(pdir), label_map)
    save_input_channels(unified_input_channels_path(pdir), channels, model_name="unified")
    if with_death:
        dch = list(synth.channels["dead"])
        d_images, d_annots = [], []
        for t in frames:
            r = rng.random(synth.img.shape[2:])
            m = synth.masks["dead"][t]
            lab = np.zeros(m.shape, np.uint8)
            lab[m & (r < 0.4)] = 2
            lab[~m & (r < 0.03)] = 1
            frame = synth.img[t][dch].astype(np.float32)
            for z in range(lab.shape[0]):
                if np.any(lab[z] == 2):
                    d_images.append(frame[:, z])
                    d_annots.append(lab[z])
        from behav3d.preprocessing.segmentation.convpaint_train import build_death_model

        d_model = build_death_model(model)
        d_model.train(d_images, d_annots, fe_use_device=device, clf_use_device=device)
        d_model.save(str(_death_model_path(pdir)))
        save_input_channels(death_input_channels_path(pdir), dch, model_name="death")
    return pdir


# ─────────────────────────────────────────────────────────────────────────────
# read-back helpers
# ─────────────────────────────────────────────────────────────────────────────
def objects_per_frame(labels):
    """``[n objects]`` per frame of a (T, Z, Y, X) label array."""
    return [int(np.count_nonzero(np.unique(np.asarray(labels[t])))) for t in range(labels.shape[0])]


def centroids(labels_frame):
    from scipy.ndimage import center_of_mass

    arr = np.asarray(labels_frame)
    ids = [i for i in np.unique(arr) if i != 0]
    return {int(i): tuple(center_of_mass(arr == i)) for i in ids}


def match_to_truth(labels_frame, truth_centres, tol):
    """``{label: cell_id}`` for every object, asserting each centroid lies within ``tol`` of a
    ground-truth centre."""
    out = {}
    for lab, c in centroids(labels_frame).items():
        dists = {cid: math.dist(c, tc) for cid, tc in truth_centres.items()}
        cid = min(dists, key=dists.get)
        assert dists[cid] <= tol, f"object {lab} at {c} is {dists[cid]:.1f} px from any cell"
        out[lab] = cid
    return out


# ─────────────────────────────────────────────────────────────────────────────
# copies and isolation
# ─────────────────────────────────────────────────────────────────────────────
def make_read_only(root):
    for dirpath, dirnames, filenames in os.walk(root):
        for f in filenames:
            p = os.path.join(dirpath, f)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        os.chmod(dirpath, os.stat(dirpath).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def make_writable(root):
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)
        for f in filenames:
            p = os.path.join(dirpath, f)
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


def tree_listing(root):
    """``{relative path: mtime_ns}`` of every file, for the "source untouched" check."""
    root = Path(root)
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def copy_project(src, dst, loader_src):
    """Copy a (read-only) project to ``dst`` and return a loader whose paths all point there."""
    from behav3d.core.metadata import rebase_metadata_paths

    shutil.copytree(src, dst, copy_function=shutil.copyfile)
    make_writable(dst)
    md, report = rebase_metadata_paths(loader_src.metadata.copy(deep=True), str(dst),
                                       old_output_dir=str(src))
    assert report["unresolved"] == [], f"paths that exist nowhere after the copy: {report['unresolved']}"
    src_s = str(Path(src))
    for col in md.columns:
        for v in md[col].dropna():
            assert not (isinstance(v, str) and v.startswith(src_s)), f"{col} still points into the source: {v}"
    params = copy.deepcopy(loader_src.behav3d_parameters)   # forks never share nested dicts
    loader = make_loader(dst, md, extra_params={k: v for k, v in params.items() if k != "paths"})
    return loader
