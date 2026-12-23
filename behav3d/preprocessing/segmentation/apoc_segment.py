"""
Independent APOC GPU-Accelerated inference queue.

This module is completely standalone - it does NOT import anything from
napari_pixelclassifier.py. It loads trained .cl ObjectSegmenter classifiers,
runs them on every sample timepoint, and writes segments / masks to .zarr in
the same directory layout that the rest of the BEHAV3D pipeline (tracking etc.)
expects.
"""

import os
import re
import sys
import time
import shutil
from pathlib import Path
from types import SimpleNamespace
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# Configure PyOpenCL (cache off, build chatter silenced) before
# apoc/pyclesperanto_prototype are imported below.
from behav3d.core.opencl_env import configure_pyopencl
configure_pyopencl()

import dask
import numpy as np
import pandas as pd
import zarr
import apoc
import pyclesperanto_prototype as cle

from behav3d.io.images import _ensure_zarr, load_image, save_as_zarr
from behav3d.core.live_run import NULL_EVENTS, SampleStart
from behav3d.core.metadata import (
    detect_organoid_types_from_metadata,
    detect_immune_cell_types_from_metadata,
    detect_other_cell_types_from_metadata,
    has_dead_channel,
)
from behav3d.core.run_plan import Action, resolve_action
from behav3d.preprocessing.segmentation.segment_journal import (
    fill_complete_output_paths,
    journal_path,
    mark_done,
    new_journal,
    open_output_zarr,
    params_fingerprint,
    plan_output,
    preflight_conflicts,
    raise_for_conflicts,
    write_journal,
)
from behav3d.preprocessing.segmentation.apoc_features import (
    FeatureCache,
    classifier_features,
    classifier_order,
    is_gpu_memory_error,
    sharing_summary,
    usable_feature_string,
)
from behav3d.preprocessing.segmentation.apoc_forest import forest_runner, n_classes_of, segments_of
from behav3d.preprocessing.segmentation.apoc_header import (
    segment_types,
    classifier_fingerprint,
    effective_config,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_classifier_header_value(opencl_path, key, default=None):
    """Read a single APOC metadata value from the header of a trained .cl file."""
    path = Path(opencl_path)
    if not path.exists():
        return default

    prefix = f"{key} = "
    with path.open() as f:
        line = ""
        count = 0
        while line != "*/" and count < 80:
            line = f.readline()
            if not line:
                break
            count += 1
            line = line.strip()
            if line.startswith(prefix):
                return line[len(prefix):].strip()
    return default


def _parse_channel_indices(value):
    """Parse a comma-separated list of channel indices."""
    if value is None:
        return []
    indices = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except (TypeError, ValueError):
            continue
        if idx >= 0 and idx not in indices:
            indices.append(idx)
    return indices


def _parse_channel_names(value):
    """Parse a pipe-separated list of channel names."""
    if value is None:
        return []
    names = []
    for token in str(value).split("|"):
        name = token.strip()
        if name and name not in names:
            names.append(name)
    return names


def _channel_index_from_name(name):
    """Extract the integer index from a canonical `Channel N` layer name."""
    match = re.fullmatch(r"Channel\s+(\d+)", str(name or "").strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _channel_indices_from_names(names):
    """Convert canonical channel layer names to integer indices."""
    indices = []
    for name in names or []:
        idx = _channel_index_from_name(name)
        if idx is not None and idx not in indices:
            indices.append(idx)
    return indices


def _channel_indices_from_config(apoc_config, cell_type):
    """Read legacy channel selections from saved BEHAV3D config."""
    if not apoc_config:
        return []
    chan_names = apoc_config.get(f"apoc_{cell_type}_channels", [])
    if isinstance(chan_names, str):
        chan_names = [chan_names]
    return _channel_indices_from_names(chan_names)


def _resolve_classifier_channel_indices(opencl_path, cell_type, apoc_config=None):
    """Resolve classifier input channels, preferring embedded .cl metadata."""
    indices = _parse_channel_indices(
        _read_classifier_header_value(opencl_path, "input_channel_indices")
    )
    if indices:
        return indices

    channel_names = _parse_channel_names(
        _read_classifier_header_value(opencl_path, "input_channel_names")
    )
    indices = _channel_indices_from_names(channel_names)
    if indices:
        return indices

    indices = _channel_indices_from_config(apoc_config, cell_type)
    if indices:
        return indices

    return [0]


def _get_probability_classifier(clf, positive_class_id=2):
    """Create a probability-output classifier from an existing ObjectSegmenter.

    The ObjectSegmenter .cl file contains OpenCL code that outputs integer class
    labels. This function patches the footer to output the probability of the
    foreground class instead (vote fraction s{class-1} / sum_s).

    The patched file is cached per classifier file identity so it is recreated
    when the source .cl changes after retraining.
    """
    import re, tempfile

    if not hasattr(_get_probability_classifier, '_cache'):
        _get_probability_classifier._cache = {}

    src_path = clf.opencl_file
    src_stat = os.stat(src_path)
    cache_key = (
        src_path,
        int(src_stat.st_mtime_ns),
        int(src_stat.st_size),
        int(positive_class_id),
    )
    if cache_key in _get_probability_classifier._cache:
        return _get_probability_classifier._cache[cache_key]
    # The source changed since an earlier call (retrained or header edited):
    # forget the old patched copy and delete its temp file.
    for old_key in [k for k in _get_probability_classifier._cache
                    if k[0] == src_path and k[3] == int(positive_class_id)]:
        old = _get_probability_classifier._cache.pop(old_key)
        try:
            os.remove(old.opencl_file)
        except OSError:
            pass

    with open(src_path, 'r') as f:
        content = f.read()

    # The label-mode footer looks like:
    #   float max_s=s0;
    #   int cls=1;
    #   if (max_s < s1) { ... cls=2; }
    #   ...
    #   WRITE_IMAGE (out, POS_out_INSTANCE(x,y,z,0), cls);
    # }
    #
    # Replace with probability-mode footer:
    #   float sum_s = s0 + s1 [+ s2 ...];
    #   WRITE_IMAGE (out, POS_out_INSTANCE(x,y,z,0), s{idx} / sum_s);
    # }

    # Determine number of classes from the header (counts "float s0=0", "float s1=0", etc.)
    class_vars = re.findall(r' float (s\d+)=0;', content)
    n_classes = len(class_vars)
    prob_idx = positive_class_id - 1  # APOC classes are 1-indexed, vars are 0-indexed

    # Build the new footer
    sum_expr = ' + '.join(class_vars)
    new_footer = f' float sum_s={sum_expr};\n'
    new_footer += f' WRITE_IMAGE (out, POS_out_INSTANCE(x,y,z,0), s{prob_idx} / sum_s);\n}}\n'

    # Replace: everything from " float max_s=s0;" to the end of the kernel
    patched = re.sub(
        r' float max_s=s0;.*',
        new_footer,
        content,
        flags=re.DOTALL,
    )

    # Write to a temp .cl file
    tmp_fd, tmp_path = tempfile.mkstemp(suffix='.cl', prefix='apoc_prob_')
    with os.fdopen(tmp_fd, 'w') as f:
        f.write(patched)

    # Load as a PixelClassifier with probability output
    prob_clf = apoc.PixelClassifier(
        opencl_filename=tmp_path,
        overwrite_classname='ObjectSegmenter',  # match the class name in the header
    )
    prob_clf.output_probability_of_class = positive_class_id

    _get_probability_classifier._cache[cache_key] = prob_clf
    return prob_clf


# The death classifier's place in a frame's classifier order (next to the cell type names).
_DEATH_UNIT = object()
# The shared classifier's pass in a frame's order (its cell types follow it).
_SHARED_UNIT = object()
SHARED_CLASSIFIER_FILENAME = "PixelClassifier_Shared.cl"


def _predict_class(clf, k, image):
    """Objects of class ``k`` of a (shared) classifier, from the image (one pass)."""
    saved = clf.positive_class_identifier_from_file
    clf.positive_class_identifier_from_file = int(k)
    try:
        return clf.predict(image=image)
    finally:
        clf.positive_class_identifier_from_file = saved


def _predict_with(clf, features, image):
    """``clf.predict`` on precomputed feature images, or on the image when there are none."""
    if features is not None:
        return clf.predict(features=list(features))
    return clf.predict(image=image)


def _check_n_channels(n_clf_ch, n_image_ch, label):
    """Raise when a classifier was trained on an image with a different channel count."""
    if n_clf_ch is not None and n_clf_ch != n_image_ch:
        raise ValueError(
            f"{label} was trained on an image with {n_clf_ch} channel(s), "
            f"but the current image has {n_image_ch} channel(s). "
            f"Retrain the classifier on an image with the same number of channels."
        )


def _header_n_channels(opencl_path):
    """``n_image_channels`` from a classifier header, or None when absent/unreadable."""
    raw = _read_classifier_header_value(opencl_path, "n_image_channels") if opencl_path else None
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _load_classifier(pixelclass_dir, cell_type, provided_path=None):
    """Load an APOC ObjectSegmenter .cl file. Case-insensitive lookup."""
    pixelclass_dir = Path(pixelclass_dir)

    # 1. Use manually-provided path if it exists
    if provided_path:
        provided_path = Path(provided_path)
        if provided_path.exists() and provided_path.suffix.lower() == '.cl':
            print(f"  ✅ {cell_type}: using provided classifier → {provided_path.name}")
            return apoc.ObjectSegmenter(opencl_filename=str(provided_path))

    # 2. Try well-known name patterns
    filenames_to_try = [
        f'PixelClassifier_{cell_type}.cl',
        f'PixelClassifier_{cell_type.capitalize()}.cl',
        f'PixelClassifier_{cell_type.lower()}.cl',
        f'PixelClassifier_{cell_type.upper()}.cl',
    ]
    for fname in filenames_to_try:
        p = pixelclass_dir / fname
        if p.exists():
            print(f"  ✅ {cell_type}: found classifier → {p.name}")
            return apoc.ObjectSegmenter(opencl_filename=str(p))

    # 3. Fallback: scan directory for ANY .cl file whose name contains the cell type
    if pixelclass_dir.is_dir():
        ct_lower = cell_type.lower()
        for cl_file in pixelclass_dir.glob('*.cl'):
            if cl_file.name == SHARED_CLASSIFIER_FILENAME:
                continue  # one classifier for all cell types (classifier_mode="shared")
            if ct_lower in cl_file.stem.lower():
                print(f"  ✅ {cell_type}: found classifier (scan) → {cl_file.name}")
                return apoc.ObjectSegmenter(opencl_filename=str(cl_file))

    # 4. Not found – emit diagnostic warnings
    if pixelclass_dir.is_dir():
        for jf in pixelclass_dir.glob('*.joblib'):
            if cell_type.lower() in jf.stem.lower():
                print(f"  ⚠️ Found {jf.name} but APOC engine needs .cl files. "
                      f"Please (re-)train with APOC.")
                break
    print(f"  ❌ {cell_type}: no .cl classifier found in {pixelclass_dir}")
    return None


def _cfg_val(cfg, ct, key, default):
    """Look up a per-cell-type instance-segmentation postprocessing param.

    Two callers feed ``apoc_config`` here with different key conventions: the
    napari GUI (``behav3d/napari/_segmentation.py``) writes ``apoc_{ct}_{key}``,
    while the notebook widget (``behav3d/widgets/segmentation.py``) writes the
    unprefixed ``{ct}_{key}`` into its own ``pixel_classifier`` config. Prefer
    the prefixed key and fall back to the unprefixed one so both stay correct.

    A key that is *present but* ``None`` counts as missing: the GUI tab's
    ``get_config()`` emits every post-processing key on every tab, filling in
    ``None`` for the widgets its own strategy never created (an EDT/Watershed
    tab still reports ``peak_min_ratio: None``). Those nulls must not shadow
    the default, or the ``float()``/``int()`` casts downstream crash.
    """
    val = cfg.get(f"apoc_{ct}_{key}")
    if val is None:
        val = cfg.get(f"{ct}_{key}")
    return default if val is None else val


_DEATH_KEYS = frozenset({"dead", "death"})


def _death_selected(only_cell_types):
    """Whether a run restricted to ``only_cell_types`` includes the death mask.

    ``None`` (no restriction) includes it; an explicit list includes it only when
    it names ``"dead"`` (``"death"`` is accepted as an alias).
    """
    if only_cell_types is None:
        return True
    return any(str(c).lower() in _DEATH_KEYS for c in only_cell_types)


def _select_cell_types(all_cell_types, only_cell_types):
    """Cell types a run will process, in metadata order. ``None`` = all of them."""
    if only_cell_types is None:
        return list(all_cell_types)
    wanted = {str(c) for c in only_cell_types}
    return [ct for ct in all_cell_types if ct in wanted]


def _requested_timepoints(n_timepoints, timepoint_range):
    """Explicit list of global T indices a run will touch.

    ``None`` means the whole stack; a ``range``/``list`` is taken as-is; an
    ``(start, end)`` tuple is inclusive of *end*.
    """
    if timepoint_range is None:
        return list(range(n_timepoints))
    if isinstance(timepoint_range, (range, list)):
        return list(timepoint_range)
    s, e = timepoint_range
    return list(range(s, e + 1))


# ---------------------------------------------------------------------------
# Live run helpers (events for the live preview, metadata paths after a stop)
# ---------------------------------------------------------------------------

def _quiet(*_args, **_kwargs):
    """``print`` stand-in for the silent pass that counts the samples with work."""
    return None


def _segments_path_column(ct, organoid_types, immune_types, other_types):
    """Metadata column holding the segments path of cell type ``ct`` (None when unknown)."""
    if ct in organoid_types:
        prefix = 'or'
    elif ct in immune_types:
        prefix = 'im'
    elif ct in other_types:
        prefix = 'ot'
    else:
        return None
    return f'{prefix}_{ct}_segments_image_path'


def _clear_metadata_path(metadata, row_idx, column):
    """Empty ``column`` in row ``row_idx``: its output is being recreated (R-14).

    The old path would otherwise point at an array that has lost its frames if the run
    stops or fails before the sample completes. A completed sample gets its path back
    when the sample ends.
    """
    if not column or column not in metadata.columns:
        return
    try:
        has_path = not pd.isna(metadata.at[row_idx, column])
    except (TypeError, ValueError):  # not a single value (duplicate index labels)
        has_path = True
    if has_path:
        metadata.at[row_idx, column] = pd.NA


def _done_in_every(requested, done_lists):
    """Requested timepoints already done in every output array of a sample (its journals)."""
    if not done_lists:
        return frozenset()
    done = set(requested)
    for d in done_lists:
        done.intersection_update(d)
    return frozenset(done)


def _frame_array(img, t):
    """Frame ``t`` of ``img`` as a numpy array (the prefetch thread's read).

    A dask frame is computed without dask's process-wide callbacks (``Callback.active``).
    napari registers its opportunistic dask cache there while it slices a dask layer on the GUI
    thread (any dask layer in the viewer), and that cache is not thread-safe: taken over by
    this thread, it raised KeyError in ``Cache._posttask`` and failed the run (F1).
    """
    frame = img[t]
    if dask.is_dask_collection(frame):
        return np.asarray(frame.compute(callbacks=()))
    return np.asarray(frame)


# ---------------------------------------------------------------------------
# Resume fingerprints
# ---------------------------------------------------------------------------
#
# Two fingerprints per cell type, because "Only Resegment" reuses the cached mask
# and rewrites only the instance labels. Changing a post-processing threshold must
# invalidate the segments without throwing away a mask that is still perfectly good.


def _mask_fingerprint(cfg, ct, clf, channels, shared_class=None):
    """Hash everything that determines the *mask* for one cell type.

    ``shared_class``: the cell type's label in a shared classifier (None for its
    own classifier, whose fingerprints stay as they always were).
    """
    fields = {
        "engine": "apoc",
        "stage": "mask",
        "classifier": classifier_fingerprint(getattr(clf, "opencl_file", None)),
        "channels": list(channels or []),
        "prob_mask_threshold": _cfg_val(cfg, ct, "prob_mask_threshold", 0.5),
        "opening_nr_pixels": _cfg_val(cfg, ct, "opening_nr_pixels", 0),
        "fill_holes": _cfg_val(cfg, ct, "fill_holes", True),
    }
    if shared_class is not None:
        fields.update(classifier_mode="shared", shared_class=int(shared_class))
    return params_fingerprint(fields)


def _segments_fingerprint(cfg, ct, clf, channels, strategy, shared_class=None):
    """Hash the mask inputs *plus* everything that turns a mask into instances."""
    return params_fingerprint({
        "engine": "apoc",
        "stage": "segments",
        "mask": _mask_fingerprint(cfg, ct, clf, channels, shared_class),
        "strategy": str(strategy),
        "prob_seed_threshold": _cfg_val(cfg, ct, "prob_seed_threshold", 0.8),
        "edt_threshold": _cfg_val(cfg, ct, "edt_threshold", 1.0),
        "segment_size_min": _cfg_val(cfg, ct, "segment_size_min", 10),
        "peak_min_distance": _cfg_val(cfg, ct, "peak_min_distance", 0),
        "peak_min_ratio": _cfg_val(cfg, ct, "peak_min_ratio", 0.35),
    })


def _death_fingerprint(clf_death, channels):
    """Hash the death mask inputs. The death mask has no instance stage."""
    return params_fingerprint({
        "engine": "apoc",
        "stage": "death",
        "classifier": classifier_fingerprint(getattr(clf_death, "opencl_file", None)),
        "channels": list(channels or []),
    })


# ---------------------------------------------------------------------------
# Main queue
# ---------------------------------------------------------------------------

def run_apoc_segmentation(
    output_dir,
    metadata,
    metadata_csv_path,
    timepoint_range=None,
    clf_organoid_paths=None,
    clf_immune_paths=None,
    clf_other_paths=None,
    clf_death_path=None,
    apoc_config=None,
    organoid_types=None,
    immune_types=None,
    other_types=None,
    only_segment=False,
    overwrite_existing=False,
    plan=None,
    n_workers=1,
    gpu_device=None,
    apoc_strategy="APOC (Direct Instance Segmentation)",
    per_ct_strategies=None,  # dict {cell_type: strategy_string} for Advanced mode; None = use global apoc_strategy
    only_cell_types=None,    # list of cell-type strings to process; None = process all
    share_features=True,     # compute each (channel, feature) image once per frame for all classifiers
    classifier_mode="separate",  # "shared": one PixelClassifier_Shared.cl for all cell types
    events=None,             # RunEvents for the live preview; None = NULL_EVENTS
    stop=None,               # StopRequest; None = the run never stops early
    **_kwargs,  # absorb unused CPU-specific params (EDT, opening, fill_holes etc.)
):
    """
    Fully independent APOC ObjectSegmenter inference queue.

    ``events`` (a :class:`behav3d.core.live_run.RunEvents`) hears, on this worker
    thread, ``sample_started`` for each sample with work in this run and
    ``timepoint_done`` once every array of a timepoint (all cell types and the
    death mask) is written and journalled, in timepoint order; ``sample_finished``
    after the sample's metadata paths are set. ``stop`` (a
    :class:`behav3d.core.live_run.StopRequest`) is checked after the classifiers
    are loaded, before each sample and after each timepoint: the timepoint in
    progress finishes, finished timepoints stay journalled (Skip & Resume continues
    from them), and the run returns normally; the caller reads ``stop.is_set()``.
    A sample stopped part-way gets no metadata path, and when this run recreates
    an output its path column (or ``dead_mask_path``) in ``metadata`` is cleared
    until the sample completes. With ``events=None`` and ``stop=None`` the outputs
    are the same as without them.

    With ``share_features`` (default) every (channel, feature) image a frame
    needs is computed once and shared by all classifiers (and the death
    classifier) that use it; ``False`` lets each classifier compute its own
    features from the image, as before.

    ``classifier_mode="shared"`` uses one multi-class classifier for all cell
    types (``PixelClassifier_Shared.cl``; its ``segment_types`` header gives each
    cell type's label). It runs once per timepoint for every cell type: the
    class map gives the Direct / EDT objects and the same pass the probabilities
    of the cell types using the probability strategy. Death stays separate.

    Writes output .zarr files to the same directory layout the CPU pipeline
    uses so that the downstream tracking step can seamlessly consume them:
        images/{sample_name}/{sample_name}_{cell_type}_segments.zarr
        images/{sample_name}/{sample_name}_{cell_type}_mask.zarr
        images/{sample_name}/{sample_name}_mask_dead.zarr
    """
    if gpu_device:
        print(f"Selecting GPU device: {gpu_device}")
        cle.select_device(gpu_device)
        
    print("Running fully independent APOC ObjectSegmenter pipeline...")

    output_dir = Path(output_dir)
    pixelclass_dir = output_dir / "images" / "PixelClassification"

    # --- Discover cell types from metadata ---
    organoid_types = detect_organoid_types_from_metadata(metadata)
    immune_types = detect_immune_cell_types_from_metadata(metadata)
    other_types = detect_other_cell_types_from_metadata(metadata)
    all_cell_types = organoid_types + immune_types + other_types

    # Death is part of the selection only when the caller did not restrict the run
    # or explicitly asked for it; a "Run <cell type>" must not drag the death mask along.
    has_death = has_dead_channel(metadata) and _death_selected(only_cell_types)

    # --- Load classifiers (only for the cell types this run will process) ---
    selected_cell_types = _select_cell_types(all_cell_types, only_cell_types)
    classifiers = {}
    shared_label = {}  # cell type -> its label in the shared classifier (shared mode)
    shared_clf = None
    clf_organoid_paths = clf_organoid_paths or {}
    clf_immune_paths = clf_immune_paths or {}
    clf_other_paths = clf_other_paths or {}
    if classifier_mode == "shared":
        shared_path = pixelclass_dir / SHARED_CLASSIFIER_FILENAME
        if shared_path.exists():
            types = segment_types(shared_path)
            n_classes = n_classes_of(shared_path)
            if not types or n_classes != len(types) + 1:
                raise ValueError(
                    f"{shared_path.name} names {len(types)} cell type(s) but classifies "
                    f"{n_classes - 1}: retrain the shared classifier."
                )
            shared_clf = apoc.ObjectSegmenter(opencl_filename=str(shared_path))
            print(f"  ✅ Shared classifier → {shared_path.name} ({', '.join(types)})")
            for ct in selected_cell_types:
                if ct in types:
                    classifiers[ct] = shared_clf
                    shared_label[ct] = types.index(ct) + 2
                else:
                    print(f"  ❌ {ct}: not in the shared classifier (retrain it with {ct} painted)")
        else:
            print(f"  ❌ No shared classifier ({shared_path.name}) in {pixelclass_dir}")
    else:
        for ct in selected_cell_types:
            if ct in organoid_types:
                provided = clf_organoid_paths.get(ct)
            elif ct in immune_types:
                provided = clf_immune_paths.get(ct)
            else:
                provided = clf_other_paths.get(ct)
            clf = _load_classifier(pixelclass_dir, ct, provided)
            if clf: classifiers[ct] = clf

    # An explicit selection must not silently succeed without its classifier;
    # a whole-dataset run keeps skipping types that were never trained.
    if only_cell_types is not None:
        missing = [ct for ct in selected_cell_types if ct not in classifiers]
        if missing:
            if classifier_mode == "shared":
                raise FileNotFoundError(
                    f"{missing} not in the shared APOC classifier "
                    f"({SHARED_CLASSIFIER_FILENAME} in {pixelclass_dir}). Train it first."
                )
            raise FileNotFoundError(
                f"No APOC classifier found for {missing} in {pixelclass_dir}. "
                f"Train the classifier(s) first."
            )

    active_cell_types = [ct for ct in selected_cell_types if ct in classifiers]

    clf_death = None
    if has_death:
        death_default = pixelclass_dir / 'PixelClassifier_Death.cl'
        if clf_death_path:
            p = Path(clf_death_path)
            if p.exists() and p.suffix.lower() == '.cl':
                # Copy to canonical location only if it's a different file
                if not death_default.exists() or not p.samefile(death_default):
                    pixelclass_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy(p, death_default)
        # Also try the directory-scan fallback for Death
        if not death_default.exists() and pixelclass_dir.is_dir():
            for cl_file in pixelclass_dir.glob('*.cl'):
                if 'death' in cl_file.stem.lower() or 'dead' in cl_file.stem.lower():
                    death_default = cl_file
                    break
        if death_default.exists():
            clf_death = apoc.ObjectSegmenter(opencl_filename=str(death_default))
        elif only_cell_types is not None:
            raise FileNotFoundError(
                f"No APOC death classifier found in {pixelclass_dir}. "
                f"Train the death classifier first."
            )

    print(f"  Loaded classifiers for: {list(classifiers.keys())}"
          + (f" + Death" if clf_death else ""))

    # --- Prepare channel indices and post-processing params ---
    def get_indices(ct, clf=None):
        opencl_path = getattr(clf, "opencl_file", None)
        if not opencl_path:
            return _channel_indices_from_config(apoc_config, ct) or [0]
        return _resolve_classifier_channel_indices(opencl_path, ct, apoc_config=apoc_config)

    clf_channels = {ct: get_indices(ct, classifiers.get(ct)) for ct in selected_cell_types}
    death_channels = get_indices("dead", clf_death) if clf_death else []

    # Effective post-processing per cell type: the queue/YAML settings, with the
    # classifier file's saved settings filling only what they leave unset. The
    # same dict feeds the fingerprints and the frame loop, so they always agree.
    def _strategy_of(ct):
        return (per_ct_strategies or {}).get(ct, apoc_strategy)

    cfg_by_ct = {
        ct: effective_config(apoc_config, ct, getattr(classifiers[ct], "opencl_file", None), _strategy_of(ct))
        for ct in active_cell_types
    }
    # Channel counts each classifier was trained on (read once, checked per sample).
    n_clf_channels = {ct: _header_n_channels(getattr(classifiers[ct], "opencl_file", None))
                      for ct in active_cell_types}
    n_death_channels = _header_n_channels(getattr(clf_death, "opencl_file", None)) if clf_death else None

    # --- Live run: events for the preview, and the stop request ---
    events = NULL_EVENTS if events is None else events
    stop_requested = stop.is_set if stop is not None else (lambda: False)
    # First stop check, now that the classifiers are loaded: nothing is touched yet.
    stopped = stop_requested()

    # --- Process each sample ---
    sample_names = metadata['sample_name'].unique()

    # ------------------------------------------------------------------
    # Fingerprint preflight
    # ------------------------------------------------------------------
    # Every mismatch is knowable before any frame is written, so find them all now
    # and fail once rather than aborting the batch half-way through.
    if not stopped and (plan is not None or not overwrite_existing):
        conflicts = []
        for sample_name in sample_names:
            row = metadata[metadata['sample_name'] == sample_name].iloc[0]
            raw_path = row.get('raw_image_path')
            if not raw_path or not Path(raw_path).exists():
                continue
            axis = row.get('dimension_order', "TCZYX")
            if not isinstance(axis, str) or not axis:
                axis = "TCZYX"
            try:
                probe = load_image(Path(raw_path), axis_order=axis)
                shape = (probe.shape[0],) + tuple(probe.shape[2:])
            except Exception:
                continue  # unreadable input is the main loop's problem to report
            requested_tps = _requested_timepoints(shape[0], timepoint_range)
            img_dir = output_dir / "images" / sample_name
            entries = []
            for ct in active_cell_types:
                # Items the plan skips or overwrites are never resumed into, so their
                # journals cannot conflict with the current settings.
                if resolve_action(plan, overwrite_existing, sample_name, ct) is not Action.RUN:
                    continue
                channels = clf_channels[ct] or [0]
                strategy = (per_ct_strategies or {}).get(ct, apoc_strategy)
                entries.append((
                    img_dir / f"{sample_name}_{ct}_segments.zarr", shape, "uint16",
                    _segments_fingerprint(cfg_by_ct[ct], ct, classifiers[ct], channels, strategy,
                                          shared_label.get(ct)),
                    f"{ct} segments for {sample_name}",
                ))
                if not only_segment:
                    entries.append((
                        img_dir / f"{sample_name}_{ct}_mask.zarr", shape, "uint16",
                        _mask_fingerprint(cfg_by_ct[ct], ct, classifiers[ct], channels, shared_label.get(ct)),
                        f"{ct} mask for {sample_name}",
                    ))
            if has_death and clf_death and not only_segment and (
                resolve_action(plan, overwrite_existing, sample_name, "dead") is Action.RUN
            ):
                entries.append((
                    img_dir / f"{sample_name}_mask_dead.zarr", shape, "uint16",
                    _death_fingerprint(clf_death, death_channels),
                    f"dead mask for {sample_name}",
                ))
            conflicts.extend(preflight_conflicts(
                entries,
                overwrite_existing=False if plan is not None else overwrite_existing,
                timepoint_range=timepoint_range,
                requested_timepoints=requested_tps,
            ))
        raise_for_conflicts(conflicts, "APOC")

    def _sample_work(sample_name, verbose=True):
        """This run's resume / skip / overwrite decision for one sample, per output array.

        None when the sample has nothing to do (no raw image, or every selected output is
        skipped by the plan or already complete); else a namespace with the decisions and
        the lazy image. It only reads (the image header, the output arrays' shapes and
        journals), so the live preview can count the samples with work up front
        (``verbose=False`` prints nothing).
        """
        say = print if verbose else _quiet

        # Output directory
        img_outdir = output_dir / "images" / sample_name

        # Use raw_image_path from metadata (source of truth)
        sample_row = metadata[metadata['sample_name'] == sample_name].iloc[0]
        raw_image_path = sample_row.get('raw_image_path')
        if not raw_image_path:
            say(f"  ⚠️ No raw_image_path found in metadata for {sample_name}")
            return None
        raw_image_path = Path(raw_image_path)
        if not raw_image_path.exists():
            say(f"  ⚠️ Raw image not found for {sample_name}: {raw_image_path}")
            return None

        # Get dimension order from metadata for this sample
        axis_order = sample_row.get('dimension_order', "TCZYX")
        if not isinstance(axis_order, str) or not axis_order:
            axis_order = "TCZYX"

        img = load_image(raw_image_path, axis_order=axis_order)             # lazy load via metadata path
        n_timepoints = img.shape[0]

        # Timepoint progress via tqdm (per-sample)
        t_range = _requested_timepoints(n_timepoints, timepoint_range)

        # Spatial shape for output arrays — needed before the skip decisions, which
        # compare the shape on disk against what this run would write.
        spatial_shape = img.shape[2:]           # (Z, Y, X)  — img is (T, C, Z, Y, X)
        out_shape = (n_timepoints,) + spatial_shape

        seg_path_of = lambda ct: img_outdir / f"{sample_name}_{ct}_segments.zarr"
        mask_path_of = lambda ct: img_outdir / f"{sample_name}_{ct}_mask.zarr"
        death_path = img_outdir / f"{sample_name}_mask_dead.zarr"

        # ------------------------------------------------------------------
        # Resume / skip / overwrite decision, per output array
        # ------------------------------------------------------------------
        active_cts_for_sample = list(active_cell_types)
        has_death_for_sample = has_death

        seg_fps, mask_fps = {}, {}
        seg_plans, mask_plans = {}, {}
        remaining_cts = []
        for ct in active_cts_for_sample:
            action = resolve_action(plan, overwrite_existing, sample_name, ct)
            if action is Action.SKIP:
                say(f"  ⏭️ {sample_name}/{ct}: skipped by the run plan")
                continue
            ow = action is Action.OVERWRITE
            channels = clf_channels[ct] or [0]
            strategy = (per_ct_strategies or {}).get(ct, apoc_strategy)
            mask_fps[ct] = _mask_fingerprint(cfg_by_ct[ct], ct, classifiers[ct], channels, shared_label.get(ct))
            seg_fps[ct] = _segments_fingerprint(
                cfg_by_ct[ct], ct, classifiers[ct], channels, strategy, shared_label.get(ct)
            )
            seg_plans[ct] = plan_output(
                seg_path_of(ct), out_shape, "uint16", seg_fps[ct],
                f"{ct} segments for {sample_name}",
                overwrite_existing=ow,
                timepoint_range=timepoint_range,
                requested_timepoints=t_range,
            )
            # Under only_segment the mask is an input, never rewritten, so it gets
            # no plan of its own — it is read as-is and left untouched.
            mask_plans[ct] = None if only_segment else plan_output(
                mask_path_of(ct), out_shape, "uint16", mask_fps[ct],
                f"{ct} mask for {sample_name}",
                overwrite_existing=ow,
                timepoint_range=timepoint_range,
                requested_timepoints=t_range,
            )
            mask_complete = only_segment or mask_plans[ct].complete
            if seg_plans[ct].complete and mask_complete:
                say(f"  ⏭️ {sample_name}/{ct}: already complete — skipping")
                continue  # nothing left to do for this cell type
            remaining_cts.append(ct)
        active_cts_for_sample = remaining_cts

        death_plan = None
        death_fp = None
        death_action = resolve_action(plan, overwrite_existing, sample_name, "dead")
        if has_death_for_sample and clf_death and not only_segment and death_action is not Action.SKIP:
            death_fp = _death_fingerprint(clf_death, death_channels)
            death_plan = plan_output(
                death_path, out_shape, "uint16", death_fp,
                f"dead mask for {sample_name}",
                overwrite_existing=death_action is Action.OVERWRITE,
                timepoint_range=timepoint_range,
                requested_timepoints=t_range,
            )
            if death_plan.complete:
                has_death_for_sample = False
                death_plan = None
        else:
            has_death_for_sample = False

        if not active_cts_for_sample and not has_death_for_sample:
            say(f"  ⏭️ Skipping {sample_name} (all selected outputs already complete)")
            return None
        return SimpleNamespace(
            img_outdir=img_outdir, raw_image_path=raw_image_path, axis_order=axis_order,
            img=img, t_range=t_range, out_shape=out_shape,
            seg_path_of=seg_path_of, mask_path_of=mask_path_of, death_path=death_path,
            active_cts=active_cts_for_sample, has_death=has_death_for_sample,
            seg_fps=seg_fps, mask_fps=mask_fps, seg_plans=seg_plans, mask_plans=mask_plans,
            death_plan=death_plan, death_fp=death_fp,
        )

    def _has_work(sample_name):
        """Whether the sample has work in this run (numbers the samples for the preview)."""
        try:
            return _sample_work(sample_name, verbose=False) is not None
        except Exception:
            return True  # the main loop meets (and reports) the same problem in its turn

    # Samples with work, for the "<sample> (i/n)" progress text. Counted only when
    # someone listens; it reads the same headers and journals as the loop below.
    n_with_work = len(sample_names)
    if events is not NULL_EVENTS and not stopped:
        n_with_work = sum(1 for s in sample_names if _has_work(s))
    n_started = 0

    for sample_name in sample_names:
        # Stop before the next sample: it is not started and nothing of it is touched.
        if stop_requested():
            stopped = True
            break
        t0 = time.time()

        work = _sample_work(sample_name)
        if work is None:
            continue
        img_outdir, raw_image_path, img = work.img_outdir, work.raw_image_path, work.img
        n_image_channels = img.shape[1]
        t_range, out_shape = work.t_range, work.out_shape
        seg_path_of, mask_path_of, death_path = work.seg_path_of, work.mask_path_of, work.death_path
        active_cts_for_sample, has_death_for_sample = work.active_cts, work.has_death
        seg_fps, mask_fps = work.seg_fps, work.mask_fps
        seg_plans, mask_plans = work.seg_plans, work.mask_plans
        death_plan, death_fp = work.death_plan, work.death_fp

        _ensure_zarr(raw_image_path, label=f"Raw image for '{sample_name}'")

        if not only_segment:
            for ct in active_cts_for_sample:
                _check_n_channels(n_clf_channels.get(ct), n_image_channels, f"Classifier for '{ct}'")
        if has_death_for_sample:
            _check_n_channels(n_death_channels, n_image_channels, "Death classifier")

        img_outdir.mkdir(parents=True, exist_ok=True)
        row_idx = metadata.index[metadata['sample_name'] == sample_name].tolist()[0]

        # Create output zarr arrays and their journals. A recreated array loses its
        # frames, so its metadata path is cleared until the sample completes (R-14).
        zarr_segs = {}
        zarr_masks = {}
        seg_journals = {}
        mask_journals = {}
        for ct in active_cts_for_sample:
            if seg_plans[ct].recreate:
                _clear_metadata_path(
                    metadata, row_idx,
                    _segments_path_column(ct, organoid_types, immune_types, other_types),
                )
            zarr_segs[ct] = open_output_zarr(
                seg_path_of(ct), "uint16", out_shape, seg_plans[ct].recreate,
            )
            seg_journals[ct] = new_journal(
                seg_fps[ct], out_shape, "uint16", done=seg_plans[ct].done
            )
            write_journal(journal_path(seg_path_of(ct)), seg_journals[ct])

            if only_segment:
                # Open mask in read-only mode, we need it to do resegmentation
                mask_path = mask_path_of(ct)
                if not mask_path.exists():
                    raise FileNotFoundError(f"Cannot 'Only Resegment' because mask does not exist: {mask_path}")
                zarr_masks[ct] = zarr.open(str(mask_path), mode="r")
            else:
                zarr_masks[ct] = open_output_zarr(
                    mask_path_of(ct), "uint16", out_shape, mask_plans[ct].recreate,
                )
                mask_journals[ct] = new_journal(
                    mask_fps[ct], out_shape, "uint16", done=mask_plans[ct].done
                )
                write_journal(journal_path(mask_path_of(ct)), mask_journals[ct])

        zarr_death = None
        death_journal = None
        if has_death_for_sample:
            if death_plan.recreate:
                _clear_metadata_path(metadata, row_idx, 'dead_mask_path')
            zarr_death = open_output_zarr(
                death_path, "uint16", out_shape, death_plan.recreate,
            )
            death_journal = new_journal(
                death_fp, out_shape, "uint16", done=death_plan.done
            )
            write_journal(journal_path(death_path), death_journal)

        # The sample starts (live preview): its label arrays exist, and a timepoint
        # counts as done before this run only when every array it writes has it.
        label_paths = {ct: seg_path_of(ct) for ct in active_cts_for_sample}
        done_lists = [seg_journals[ct]["done"] for ct in active_cts_for_sample]
        done_lists += [mask_journals[ct]["done"] for ct in mask_journals]
        if zarr_death is not None:
            label_paths["dead mask"] = death_path
            done_lists.append(death_journal["done"])
        start = SampleStart(
            sample=sample_name, raw_path=raw_image_path, axis_order=work.axis_order,
            t_range=(min(t_range), max(t_range)) if t_range else (0, -1),
            label_paths=label_paths, done=_done_in_every(t_range, done_lists),
            index=n_started, n_samples=max(n_with_work, n_started + 1),
        )
        n_started += 1
        events.sample_started(start)

        def _load_tp(img_obj, t_idx):
            return _frame_array(img_obj, t_idx)

        pbar = tqdm(t_range, desc=f"  ⏱️ {sample_name}", leave=True, unit="tp", file=sys.stdout, dynamic_ncols=True)
        
        # Prefetch pipeline via ThreadPoolExecutor
        # Overlaps disk I/O (loading next TP) with GPU work (predicting current TP)
        # Wall-clock per phase, summarised after the sample: tells fixed per-frame
        # cost (reading the frame) apart from per-cell-type cost (predict + post-process).
        phase_s = {"read_wait": 0.0, "death": 0.0}
        ct_s = {ct: 0.0 for ct in active_cts_for_sample}
        feat_stats = {"computed": 0, "requested": 0, "timepoints": 0}
        sharing_warned = False
        stopped_in_sample = False
        with ThreadPoolExecutor(max_workers=1) as executor:
            # Prefetch the first timepoint
            future = executor.submit(_load_tp, img, t_range[0])

            for i, t in enumerate(pbar):
                # 1. Get current timepoint (blocks if disk I/O not finished)
                _t_read = time.time()
                t_img = future.result()
                phase_s["read_wait"] += time.time() - _t_read

                # 2. Prefetch the NEXT timepoint immediately
                if i + 1 < len(t_range):
                    future = executor.submit(_load_tp, img, t_range[i + 1])

                # 3. Feature images every classifier predicting this frame needs,
                #    each (channel, feature) computed once and shared between them.
                #    Only classifiers the journals still need for this frame count.
                cache = None
                shared_frame = None  # this frame's pass of the shared classifier
                shared_cts = [ct for ct in active_cts_for_sample if ct in shared_label]
                frame_order = (
                    ([_SHARED_UNIT] if shared_cts else [])
                    + [ct for ct in active_cts_for_sample if ct not in shared_label]
                    + shared_cts  # after the shared pass they use
                    + ([_DEATH_UNIT] if zarr_death is not None else [])
                )
                if share_features and not only_segment:
                    requests, shared_units = [], []
                    shared_needed = False
                    for ct in active_cts_for_sample:
                        if t in seg_journals[ct]["done"] and t in mask_journals[ct]["done"]:
                            continue
                        if ct in shared_label:
                            shared_needed = True
                            continue
                        spec = getattr(classifiers[ct], "feature_specification", None)
                        if usable_feature_string(spec):
                            requests.append((clf_channels[ct] or [0], spec))
                            shared_units.append(ct)
                    if shared_needed:
                        spec = getattr(shared_clf, "feature_specification", None)
                        if usable_feature_string(spec):
                            requests.append((clf_channels[shared_cts[0]] or [0], spec))
                            shared_units.append(_SHARED_UNIT)
                    if zarr_death is not None and t not in death_journal["done"]:
                        spec = getattr(clf_death, "feature_specification", None)
                        if usable_feature_string(spec):
                            requests.append((death_channels or [0], spec))
                            shared_units.append(_DEATH_UNIT)
                    if requests:
                        # Run the classifiers in the order that holds the fewest shared
                        # feature images at once; the others (nothing to do, or no
                        # readable feature string) after them, with the cache empty.
                        shared_units = [shared_units[k] for k in classifier_order(requests)]
                        frame_order = shared_units + [u for u in frame_order if u not in shared_units]
                        # Features are computed when a classifier first asks for them
                        # and freed after the last classifier that uses them.
                        cache = FeatureCache({ch: t_img[ch] for ch in range(t_img.shape[0])})
                        cache.register(requests)
                        feat_stats["timepoints"] += 1

                def _shared_features(clf, channel_indices):
                    """Features from the frame cache; on a GPU memory error the rest of this
                    frame falls back to each classifier computing its own (the old behaviour)."""
                    nonlocal cache, sharing_warned
                    if cache is None:
                        return None
                    try:
                        return classifier_features(cache, clf, channel_indices)
                    except Exception as exc:
                        if not is_gpu_memory_error(exc):
                            raise
                        feat_stats["computed"] += cache.computed
                        feat_stats["requested"] += cache.requested
                        cache.clear()
                        cache = None
                        if not sharing_warned:
                            tqdm.write("  ⚠️ GPU memory too small to share features; "
                                       "computing them per classifier for such frames.")
                            sharing_warned = True
                        return None

                def _labels_of(ct, feats, image):
                    """Objects of ``ct``: its own classifier, or its class in the shared pass."""
                    k = shared_label.get(ct)
                    if k is None:
                        return _predict_with(classifiers[ct], feats, image)
                    if shared_frame is not None:
                        return segments_of(shared_frame[0], k)
                    return _predict_class(shared_clf, k, image)

                def _probability_of(ct, feats, image):
                    k = shared_label.get(ct)
                    if k is None:
                        return _predict_with(_get_probability_classifier(classifiers[ct]), feats, image)
                    if shared_frame is not None and k in shared_frame[1]:
                        return shared_frame[1][k]
                    return _predict_with(_get_probability_classifier(shared_clf, k), None, image)

                # 4. Process current timepoint (GPU-bound or CPU-bound if only_segment)
                for ct in frame_order:
                    if ct is _SHARED_UNIT:
                        # One pass of the shared classifier for every cell type that still
                        # needs this frame: the class map, plus the probabilities of the
                        # cell types using the probability strategy.
                        need = [c for c in shared_cts
                                if t not in seg_journals[c]["done"] or t not in mask_journals[c]["done"]]
                        if not need or only_segment:
                            continue
                        indices = clf_channels[shared_cts[0]] or [0]
                        prob_classes = [
                            shared_label[c] for c in need
                            if (per_ct_strategies or {}).get(c, apoc_strategy) == "APOC Probability Map + Watershed"
                        ]
                        feats = _shared_features(shared_clf, indices)
                        own = None
                        if feats is None and usable_feature_string(shared_clf.feature_specification):
                            own = FeatureCache({ch: t_img[ch] for ch in range(t_img.shape[0])})
                            feats = classifier_features(own, shared_clf, indices)
                        if feats is not None:
                            try:
                                shared_frame = forest_runner(shared_clf, prob_classes).run(feats)
                            except Exception as exc:
                                if not is_gpu_memory_error(exc):
                                    raise
                                shared_frame = None  # each cell type predicts its own class below
                                if not sharing_warned:
                                    tqdm.write("  ⚠️ GPU memory too small for one pass of the shared "
                                               "classifier; predicting per cell type for such frames.")
                                    sharing_warned = True
                            feats = None
                            if own is not None:
                                own.clear()
                            elif cache is not None:
                                cache.release(indices, shared_clf.feature_specification)
                        continue
                    if ct is _DEATH_UNIT:
                        if t not in death_journal["done"]:  # else already computed
                            _t_death = time.time()
                            indices = death_channels or [0]
                            imgs = [t_img[i_ch] for i_ch in indices]
                            imgs_to_pass = imgs[0] if len(imgs) == 1 else imgs
                            feats = _shared_features(clf_death, indices)
                            death_mask = (np.asarray(_predict_with(clf_death, feats, imgs_to_pass)) > 0).astype(np.uint16)
                            if feats is not None:
                                feats = None
                                if cache is not None:
                                    cache.release(indices, clf_death.feature_specification)
                            zarr_death[t] = death_mask
                            mark_done(death_journal, journal_path(death_path), t)
                            phase_s["death"] += time.time() - _t_death
                        continue

                    # The journals are authoritative: under overwrite they were
                    # started empty, so this gate covers both resume and redo.
                    need_seg = t not in seg_journals[ct]["done"]
                    need_mask = (not only_segment) and t not in mask_journals[ct]["done"]
                    if not need_seg and not need_mask:
                        continue
                    _t_ct = time.time()
                    # Instances are derived from the probability map, which is never
                    # persisted, so segments cannot be produced without re-running the
                    # mask prediction. When either is missing, both get rewritten.

                    cfg = cfg_by_ct[ct]
                    indices = clf_channels[ct] or [0]
                    imgs = [t_img[i_ch] for i_ch in indices]
                    imgs_to_pass = imgs[0] if len(imgs) == 1 else imgs
                    feats = (
                        None if (only_segment or ct in shared_label)
                        else _shared_features(classifiers[ct], indices)
                    )

                    # Resolve effective strategy: per-cell-type override takes precedence when provided
                    effective_strategy = (per_ct_strategies or {}).get(ct, apoc_strategy)

                    if effective_strategy == "APOC Probability Map + Watershed":
                        # ── Probability Map strategy ──────────────────────
                        from skimage.measure import label as sk_label
                        from skimage.segmentation import watershed
                        from behav3d.preprocessing.segmentation import segment_size_filter, segment_2d_filter
                        from behav3d.preprocessing.segmentation.segmentation_utils import postprocess_mask, segment_mask
                        _diag = (i == 0)  # print timings on first timepoint only

                        opening_nr_pixels = int(_cfg_val(cfg, ct, "opening_nr_pixels", 0))
                        if not only_segment:
                            _t0 = time.time()
                            prob_map = np.asarray(
                                _probability_of(ct, feats, imgs_to_pass)
                            ).astype(np.float32)
                            if _diag: tqdm.write(f"    ⏱ {ct} predict (prob): {time.time()-_t0:.2f}s  range=[{prob_map.min():.3f}, {prob_map.max():.3f}]")

                            _t0 = time.time()
                            mask_thr = float(_cfg_val(cfg, ct, "prob_mask_threshold", 0.5))
                            mask_out = postprocess_mask(
                                prob_map > mask_thr,
                                fill_holes=False,
                                opening_nr_pixels=opening_nr_pixels,
                            ).astype(np.uint16)
                            zarr_masks[ct][t] = mask_out
                            if _diag: tqdm.write(f"    ⏱ {ct} mask threshold + opening + write: {time.time()-_t0:.2f}s")
                        else:
                            mask_out = np.asarray(zarr_masks[ct][t])
                            prob_map = None

                        seed_thr = float(_cfg_val(cfg, ct, "prob_seed_threshold", 0.8))
                        segment_size_min = int(_cfg_val(cfg, ct, "segment_size_min", 10))
                        if _diag: tqdm.write(f"    ⚙ {ct} params: mask_thr={mask_thr if not only_segment else 'n/a'}, seed_thr={seed_thr}, min_size={segment_size_min}, opening_px={opening_nr_pixels}")

                        if prob_map is not None:
                            _t0 = time.time()
                            from scipy import ndimage as ndi
                            mask_bool = mask_out.astype(bool)
                            cc_labels = sk_label(mask_bool)
                            seed_mask = (prob_map > seed_thr) & mask_bool
                            segments = np.zeros_like(cc_labels)
                            next_id = 0
                            obj_slices = ndi.find_objects(cc_labels)
                            n_comps = len(obj_slices)
                            n_split = 0

                            for comp_idx, slc in enumerate(obj_slices, start=1):
                                if slc is None:
                                    continue
                                comp_mask = cc_labels[slc] == comp_idx
                                sub_seeds = sk_label(seed_mask[slc] & comp_mask)
                                n_seeds = sub_seeds.max()

                                if n_seeds <= 1:
                                    next_id += 1
                                    segments[slc][comp_mask] = next_id
                                else:
                                    n_split += 1
                                    sub_result = watershed(
                                        -prob_map[slc], markers=sub_seeds, mask=comp_mask
                                    )
                                    for s in range(1, sub_result.max() + 1):
                                        next_id += 1
                                        segments[slc][sub_result == s] = next_id
                            if _diag: tqdm.write(f"    ⏱ {ct} per-component watershed: {time.time()-_t0:.2f}s ({n_comps} components, {n_split} split)")
                        else:
                            segments = segment_mask(mask_out.astype(bool), edt_thr=seed_thr, segment_size_min=segment_size_min, use_dims=3, n_workers=1)

                        _t0 = time.time()
                        segments = segment_size_filter(segments, size_min=segment_size_min)
                        if _diag: tqdm.write(f"    ⏱ {ct} size_filter: {time.time()-_t0:.2f}s")
                        _t0 = time.time()
                        segments = segment_2d_filter(segments)
                        if _diag: tqdm.write(f"    ⏱ {ct} 2d_filter: {time.time()-_t0:.2f}s")
                        zarr_segs[ct][t] = np.asarray(segments).astype(np.uint16)

                    elif effective_strategy in {
                        "APOC Mask + EDT/Watershed Resegmentation",
                        "APOC Mask + Peak EDT/Watershed Resegmentation",
                    }:
                        # ── EDT/Watershed strategy ────────────────────────
                        from behav3d.preprocessing.segmentation.segmentation_utils import (
                            postprocess_mask, segment_mask
                        )
                        _diag = (i == 0)  # print timings/params on first timepoint only
                        if not only_segment:
                            seg_out = np.asarray(_labels_of(ct, feats, imgs_to_pass)).astype(np.uint16)
                            mask_out = (seg_out > 0).astype(np.uint16)
                            zarr_masks[ct][t] = mask_out
                        else:
                            mask_out = np.asarray(zarr_masks[ct][t])

                        fill_holes = _cfg_val(cfg, ct, "fill_holes", True)
                        opening_nr_pixels = _cfg_val(cfg, ct, "opening_nr_pixels", 0)
                        proc_mask = postprocess_mask(mask_out, fill_holes=fill_holes, opening_nr_pixels=opening_nr_pixels)

                        edt_thr = _cfg_val(cfg, ct, "edt_threshold", 1.0)
                        segment_size_min = _cfg_val(cfg, ct, "segment_size_min", 10)
                        _raw_peak_dist = _cfg_val(cfg, ct, "peak_min_distance", 0)
                        peak_min_distance = None if (not _raw_peak_dist or float(_raw_peak_dist) <= 0) else float(_raw_peak_dist)
                        peak_min_ratio = float(_cfg_val(cfg, ct, "peak_min_ratio", 0.35))
                        if _diag: tqdm.write(f"    ⚙ {ct} params: edt_thr={edt_thr}, min_size={segment_size_min}, fill_holes={fill_holes}, opening_px={opening_nr_pixels}, peak_min_distance={peak_min_distance}, peak_min_ratio={peak_min_ratio}")
                        seg_refined = segment_mask(
                            proc_mask,
                            edt_thr=edt_thr,
                            edt_thr_refined=None,
                            segment_size_min=segment_size_min,
                            use_dims=3,
                            n_workers=1,
                            marker_strategy=(
                                "peak"
                                if effective_strategy == "APOC Mask + Peak EDT/Watershed Resegmentation"
                                else "threshold"
                            ),
                            peak_min_distance=peak_min_distance,
                            peak_min_ratio=peak_min_ratio,
                        )
                        zarr_segs[ct][t] = np.asarray(seg_refined).astype(np.uint16)

                    else:
                        # ── Default: Direct APOC (or unknown strategy) ────
                        if i == 0:
                            tqdm.write(f"    ⚙ {ct}: Direct APOC strategy — no postprocessing parameters applied")
                        if not only_segment:
                            seg_out = np.asarray(_labels_of(ct, feats, imgs_to_pass)).astype(np.uint16)
                            mask_out = (seg_out > 0).astype(np.uint16)
                            zarr_masks[ct][t] = mask_out
                        else:
                            mask_out = np.asarray(zarr_masks[ct][t])
                            seg_out = mask_out
                            if t == 0:
                                tqdm.write(f"⚠️ Warning: 'Only resegment' selected but strategy is Direct APOC. Cannot tweak instance rules without EDT method. Resaving {ct} instances.")
                        zarr_segs[ct][t] = seg_out

                    if feats is not None:
                        feats = None
                        if cache is not None:
                            cache.release(indices, classifiers[ct].feature_specification)

                    # Mark this timepoint done, per array, before moving on: the
                    # failure this guards against gives no chance to flush later.
                    if not only_segment:
                        mark_done(mask_journals[ct], journal_path(mask_path_of(ct)), t)
                    mark_done(seg_journals[ct], journal_path(seg_path_of(ct)), t)
                    ct_s[ct] += time.time() - _t_ct

                if cache is not None:
                    feat_stats["computed"] += cache.computed
                    feat_stats["requested"] += cache.requested
                    cache.clear()  # release this frame's feature images (GPU memory)
                    cache = None

                # Every array of t (each cell type and the death mask) is written and
                # journalled. Frames done before this run are not announced again.
                if t not in start.done:
                    events.timepoint_done(sample_name, t)
                # Stop after this timepoint; its frames and the earlier ones stay
                # journalled. After the last one the sample is complete and ends as usual.
                if i + 1 < len(t_range) and stop_requested():
                    stopped_in_sample = True
                    break
        if stopped_in_sample:
            pbar.close()

        per_ct = ", ".join(f"{ct} {s:.1f}s" for ct, s in ct_s.items())
        print(
            f"  ⏱ {sample_name} phases: frame read wait {phase_s['read_wait']:.1f}s"
            + (f", {per_ct}" if per_ct else "")
            + (f", dead {phase_s['death']:.1f}s" if zarr_death is not None else "")
        )
        if feat_stats["requested"]:
            print(f"  🧮 {sample_name}: {sharing_summary(feat_stats)}")

        if stopped_in_sample:
            # A partial sample gets no metadata path; Skip & Resume continues it later.
            stopped = True
            print(f"  ⏹ {sample_name}: stopped after t {t}; its finished timepoints are kept")
            break

        # Update metadata with output paths
        for ct in active_cts_for_sample:
            path_col = _segments_path_column(ct, organoid_types, immune_types, other_types)
            if path_col is None:
                continue
            seg_path = img_outdir / f"{sample_name}_{ct}_segments.zarr"
            if seg_path.exists():
                # Ensure column exists and has object dtype to prevent warnings
                if path_col not in metadata.columns:
                    metadata[path_col] = pd.NA
                if metadata[path_col].dtype != 'object':
                    metadata[path_col] = metadata[path_col].astype('object')
                metadata.at[row_idx, path_col] = str(seg_path)
                
        if zarr_death is not None:
             death_path = img_outdir / f"{sample_name}_mask_dead.zarr"
             if death_path.exists():
                 if 'dead_mask_path' not in metadata.columns:
                     metadata['dead_mask_path'] = pd.NA
                 if metadata['dead_mask_path'].dtype != 'object':
                     metadata['dead_mask_path'] = metadata['dead_mask_path'].astype('object')
                 metadata.at[row_idx, 'dead_mask_path'] = str(death_path)

        events.sample_finished(sample_name)
        elapsed = time.time() - t0
        print(f"  ✅ {sample_name} done in {elapsed:.1f}s")

    if stopped:
        print("\n⏹ APOC run stopped by the user. Finished samples and timepoints are kept.")
    else:
        print("\n✅ APOC queue finished successfully.")

    # Samples this run skipped as complete keep (or get back) their paths: a run whose
    # metadata was never saved (app closed during a Stop) left them without one (F6).
    filled = fill_complete_output_paths(
        metadata, output_dir,
        {ct: _segments_path_column(ct, organoid_types, immune_types, other_types)
         for ct in active_cell_types},
        dead_mask=bool(has_death and clf_death and not only_segment),
    )
    if filled:
        print(f"  Restored {len(filled)} missing metadata path(s) of complete outputs: "
              + ", ".join(sorted({s for s, _c in filled})))

    # Tag metadata
    new_md = metadata.copy()
    new_md['preprocess_pixelclass_done'] = True
    new_md['preprocess_pixelclass_engine'] = "APOC"
    return new_md
