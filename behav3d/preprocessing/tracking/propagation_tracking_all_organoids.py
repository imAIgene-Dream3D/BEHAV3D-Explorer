from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from skimage.segmentation import relabel_sequential, watershed
from tqdm import tqdm

from behav3d.core.metadata import detect_organoid_types_from_metadata
from behav3d.core.run_plan import (
    ALL_ORGANOIDS,
    Action,
    Status,
    all_organoids_status,
    resolve_action,
)
from behav3d.io.images import append_to_zarr, load_image
from behav3d.preprocessing.tracking import convert_tracked_image_to_csv
from behav3d.preprocessing.tracking.segments_lookup import resolve_segments
from behav3d.preprocessing.tracking.propagation_tracking import (
    _ensure_metadata_output_columns,
    _resolve_tracking_output_columns,
    _run_single_timepoint_propagation,
)


def _remove_output(path):
    path = Path(path)
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _resolve_organoid_segments(sample, organoid_types, plan=None):
    """Segmentation path of every organoid type of the joint run for one sample.

    Raises MissingSegmentationError when a type has none (the group is tracked together,
    so every type is needed).  Returns ``{}`` when the plan skips the sample.
    """
    paths = {}
    for organoid_type in organoid_types:
        col, value = resolve_segments(
            sample, organoid_type, plan=plan, plan_cell_type=ALL_ORGANOIDS
        )
        if col is None:  # the plan skips this sample: nothing to track
            return {}

        segments_path = Path(value)
        if not segments_path.exists():
            print(f"Warning: Segmentation file not found: {segments_path}. Skipping {organoid_type}.")
            continue

        paths[organoid_type] = segments_path
    return paths


def _validate_segment_shapes(sample_name, segment_arrays):
    shapes = {organoid_type: tuple(seg.shape) for organoid_type, seg in segment_arrays.items()}
    unique_shapes = set(shapes.values())
    if len(unique_shapes) > 1:
        raise ValueError(
            f"Organoid segmentations for sample {sample_name} do not share the same shape: {shapes}"
        )


def _pick_seed_coordinate(region_coords, markers):
    if len(region_coords) == 0:
        return None

    centroid = region_coords.mean(axis=0)
    distances = np.sum((region_coords - centroid) ** 2, axis=1)
    for idx in np.argsort(distances):
        coord = tuple(region_coords[idx])
        if markers[coord] == 0:
            return coord
    return tuple(region_coords[np.argmin(distances)])


def _initialize_first_timepoint(t0_segments):
    first_seg = next(iter(t0_segments.values()))
    combined_mask = np.zeros(first_seg.shape, dtype=bool)
    overlap_count = np.zeros(first_seg.shape, dtype=np.uint16)
    combined_labels = np.zeros(first_seg.shape, dtype=np.int32)
    label_coords = {}
    track_to_type = {}
    next_label = 1

    for organoid_type, t0_seg in t0_segments.items():
        relabeled, _, _ = relabel_sequential(np.asarray(t0_seg, dtype=np.int32))
        labels = np.unique(relabeled)
        labels = labels[labels > 0]
        if len(labels) == 0:
            print(f"Warning: No {organoid_type} labels found at timepoint 0. Later appearances will not receive new track IDs.")
            continue

        relabeled[relabeled > 0] += next_label - 1
        current_mask = relabeled > 0
        overlap_count[current_mask] += 1
        combined_mask |= current_mask
        combined_labels[current_mask] = relabeled[current_mask]

        labels = np.unique(relabeled)
        labels = labels[labels > 0]
        for label in labels:
            label = int(label)
            track_to_type[label] = organoid_type
            label_coords[label] = np.argwhere(relabeled == label)
        next_label = int(labels.max()) + 1

    if not track_to_type:
        return np.zeros(first_seg.shape, dtype=np.int32), {}

    markers = combined_labels.copy()
    markers[overlap_count > 1] = 0

    for track_id, region_coords in label_coords.items():
        if np.any(markers == track_id):
            continue
        seed_coord = _pick_seed_coordinate(region_coords, markers)
        if seed_coord is not None:
            markers[seed_coord] = track_id

    tracked_t0 = watershed(combined_mask, markers=markers, mask=combined_mask)
    return np.asarray(tracked_t0, dtype=np.int32), track_to_type


def _merge_organoid_masks(segment_arrays, t):
    merged_mask = None
    for seg in segment_arrays.values():
        current_mask = np.asarray(seg[t]) != 0
        if merged_mask is None:
            merged_mask = current_mask
        else:
            merged_mask |= current_mask
    if merged_mask is None:
        raise ValueError("segment_arrays must contain at least one organoid type")
    return merged_mask.astype(np.uint8)


def _build_output_paths(output_dir, sample_name, organoid_types):
    image_dir = Path(output_dir, "images", sample_name)
    combined_csv_dir = Path(output_dir, "trackdata", sample_name, "all_organoids")
    split = {}
    for organoid_type in organoid_types:
        split[organoid_type] = {
            "img": Path(image_dir, f"{sample_name}_{organoid_type}_tracked.zarr"),
            "csv": Path(output_dir, "trackdata", sample_name, organoid_type, f"{sample_name}_{organoid_type}_tracks.csv"),
        }
    return {
        "image_dir": image_dir,
        "combined_img": Path(image_dir, f"{sample_name}_all_organoids_tracked.zarr"),
        "combined_csv_dir": combined_csv_dir,
        "combined_csv": Path(combined_csv_dir, f"{sample_name}_all_organoids_tracks.csv"),
        "split": split,
    }


def _all_outputs_exist(paths):
    required = [paths["combined_img"], paths["combined_csv"]]
    for organoid_paths in paths["split"].values():
        required.extend([organoid_paths["img"], organoid_paths["csv"]])
    return all(path.exists() for path in required)


def _rebuild_split_csvs(paths):
    """Write the missing per-type csvs from the combined csv (no re-tracking)."""
    combined_df = pd.read_csv(paths["combined_csv"])
    for organoid_type, organoid_paths in paths["split"].items():
        if organoid_paths["csv"].exists():
            continue
        split_df = combined_df[combined_df["organoid_type"] == organoid_type].copy()
        organoid_paths["csv"].parent.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(organoid_paths["csv"], index=False)


def run_propagation_tracking_all_organoids(
    metadata,
    output_dir,
    overwrite=False,
    dilation_nr_pixels=2,
    segment_size_min=100,
    organoid_types=None,
    progress_cb=None,
    plan=None,
    **kwargs,
):
    """Track every organoid type of each sample together.

    ``plan`` (a ``RunPlan``) is keyed by ``(sample_name, ALL_ORGANOIDS)``: the
    combined output and every per-type output are one group, because TrackIDs are
    shared across types.  Without a plan, ``overwrite`` applies to every sample.
    A sample whose item the user excluded (``RunPlan.excluding``) is left as it is
    on disk and in the metadata.
    """
    organoid_types = list(organoid_types or detect_organoid_types_from_metadata(metadata))
    if not organoid_types:
        print("Warning: No organoid types detected in metadata. Skipping all-organoids propagation tracking.")
        return metadata

    total_samples = len(metadata)
    for i, (idx, sample) in enumerate(metadata.iterrows()):
        sample_name = sample["sample_name"]
        if progress_cb is not None:
            try:
                progress_cb(i, total_samples, f"all organoids / {sample_name}")
            except Exception:
                pass
        print(f"Tracking sample with all organoids: {sample_name}")

        segments_paths = _resolve_organoid_segments(sample, organoid_types, plan=plan)
        if not segments_paths:
            print(f"Skipping {sample_name}: no organoid segmentation to track (skipped by the plan, or the files are missing).")
            continue

        if plan is not None and plan.is_excluded(sample_name, ALL_ORGANOIDS):
            # "Skip edited samples": keep the combined and split files as they
            # are, even when the group is incomplete (no removal, no re-track,
            # no csv rebuild).
            print(f"Skipping all-organoids tracking for {sample_name}: excluded by the user (manual edits kept).")
            continue

        available_types = list(segments_paths.keys())
        paths = _build_output_paths(output_dir, sample_name, available_types)
        paths["image_dir"].mkdir(parents=True, exist_ok=True)
        paths["combined_csv_dir"].mkdir(parents=True, exist_ok=True)
        for organoid_type in available_types:
            paths["split"][organoid_type]["csv"].parent.mkdir(parents=True, exist_ok=True)

        action = resolve_action(plan, overwrite, sample_name, ALL_ORGANOIDS)
        probe = (
            None if action is Action.OVERWRITE
            else all_organoids_status(output_dir, sample_name, available_types, segments_paths)
        )
        if probe is not None and probe.status is Status.COMPLETE:
            print(f"All-organoids tracking already complete for {sample_name} — keeping existing data.")
        elif probe is not None and probe.csv_only:
            print(f"All-organoids zarrs exist for {sample_name}; rebuilding missing per-type csvs.")
            _rebuild_split_csvs(paths)
        else:
            segment_arrays = {organoid_type: load_image(path) for organoid_type, path in segments_paths.items()}
            _validate_segment_shapes(sample_name, segment_arrays)

            _remove_output(paths["combined_img"])
            for organoid_type in available_types:
                _remove_output(paths["split"][organoid_type]["img"])

            t0_segments = {
                organoid_type: np.asarray(seg[0])
                for organoid_type, seg in segment_arrays.items()
            }
            tracked_t0, track_to_type = _initialize_first_timepoint(t0_segments)
            track_ids_by_type = {
                organoid_type: np.asarray(
                    sorted(track_id for track_id, track_type in track_to_type.items() if track_type == organoid_type),
                    dtype=np.int32,
                )
                for organoid_type in available_types
            }

            seg_prev_tp = tracked_t0.copy()
            n_timepoints = next(iter(segment_arrays.values())).shape[0]
            for t in tqdm(range(n_timepoints), total=n_timepoints):
                if t == 0:
                    tracked_seg = tracked_t0
                else:
                    merged_mask = _merge_organoid_masks(segment_arrays, t)
                    tracked_seg = _run_single_timepoint_propagation(
                        merged_mask,
                        seg_prev_tp.copy(),
                        dilation_nr_pixels=dilation_nr_pixels,
                        segment_size_min=segment_size_min,
                    )

                seg_prev_tp = np.asarray(tracked_seg, dtype=np.int32)
                append_to_zarr(np.expand_dims(seg_prev_tp, axis=0), paths["combined_img"])

                for organoid_type, track_ids in track_ids_by_type.items():
                    split_seg = np.where(np.isin(seg_prev_tp, track_ids), seg_prev_tp, 0)
                    append_to_zarr(
                        np.expand_dims(split_seg.astype(seg_prev_tp.dtype, copy=False), axis=0),
                        paths["split"][organoid_type]["img"],
                    )

            combined_df = convert_tracked_image_to_csv(
                img_path=paths["combined_img"],
                element_size_x=sample["pixel_distance_xy"],
                element_size_y=sample["pixel_distance_xy"],
                element_size_z=sample["pixel_distance_z"],
            )
            if "TrackID" in combined_df.columns:
                combined_df["organoid_type"] = combined_df["TrackID"].map(track_to_type)
            else:
                combined_df["organoid_type"] = pd.Series(dtype=object)
            combined_df.to_csv(paths["combined_csv"], index=False)

            for organoid_type in available_types:
                split_df = combined_df[combined_df["organoid_type"] == organoid_type].copy()
                if "organoid_type" not in split_df.columns:
                    split_df["organoid_type"] = organoid_type
                else:
                    split_df["organoid_type"] = organoid_type
                split_df.to_csv(paths["split"][organoid_type]["csv"], index=False)

        for organoid_type in available_types:
            img_col, csv_col = _resolve_tracking_output_columns(organoid_type, f"or_{organoid_type}_segments_image_path")
            _ensure_metadata_output_columns(metadata, img_col, csv_col)
            metadata.at[idx, img_col] = str(paths["split"][organoid_type]["img"])
            metadata.at[idx, csv_col] = str(paths["split"][organoid_type]["csv"])

    if progress_cb is not None:
        try:
            progress_cb(total_samples, total_samples, "all organoids done")
        except Exception:
            pass
    return metadata
