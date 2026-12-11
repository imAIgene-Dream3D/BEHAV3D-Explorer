"""Is a queued step's input already on disk?  Qt-free."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from behav3d.core.queue_model import Artifact

#: Both spellings of the trajectory folder (older projects use the second).
_TRAJECTORY_DIRS = ("behavioral_trajectories", "behavorial_trajectories")


def _listed(metadata, sample: str, artifact: Artifact) -> bool:
    """True if the metadata points at an existing file for this input.

    Users can supply their own segmentations and track tables this way.
    """
    if metadata is None:
        return False
    suffix = "segments_image_path" if artifact.kind == "segments" else "tracks_csv_path"
    name = f"{artifact.cell_type}_{suffix}"
    columns = [c for c in (f"or_{name}", f"im_{name}", f"ot_{name}", name) if c in metadata]
    for _, row in metadata[metadata["sample_name"].astype(str) == sample].iterrows():
        for column in columns:
            value = str(row[column]).strip()
            if value and value.lower() != "nan" and Path(value).exists():
                return True
    return False


def _trained_on_states(folder: Path, ct: str) -> bool:
    """True if the saved clustering is one a track classifier can learn from."""
    if not folder.is_dir():
        return False
    path = folder / f"BEHAV3D_{ct}_behavioral_trajectories.h5ad"
    if not path.exists():
        path = next(iter(sorted(folder.glob("*.h5ad"))), None)
    if path is None:
        return False
    import h5py
    from behav3d.core.h5_access import H5Busy, h5_read

    try:
        with h5_read(), h5py.File(path, "r") as handle:
            meta = handle.get("uns/dtai_trajectory_clustering")
            if meta is None or "source_adata_full_path" not in meta:
                return False
            flag = meta.get("has_behavioral_states")
            return True if flag is None else bool(flag[()])
    except (OSError, H5Busy):  # unreadable, or being written right now
        return False


def artifact_exists(artifact: Artifact, out_dir, samples: Iterable[str],
                    *, partial: bool = False, metadata=None) -> bool:
    """True if *artifact* is present under *out_dir*.

    Per-sample data counts as present when every sample has it, or, with
    ``partial=True``, when at least one does.
    """
    out = Path(out_dir)
    ct = artifact.cell_type
    names = [str(s) for s in samples]
    combine = any if partial else all

    def per_sample(check) -> bool:
        return bool(names) and combine(check(out / "images" / s, s) for s in names)

    kind = artifact.kind
    if kind == "segments":
        return per_sample(
            lambda d, s: (d / f"{s}_{ct}_segments.zarr").exists()
            or _listed(metadata, s, artifact)
        )
    if kind == "dead_mask":
        return per_sample(lambda d, s: (d / f"{s}_dead_segments.zarr").exists())
    if kind == "tracks":
        return per_sample(
            lambda d, s: (d / f"{s}_{ct}_tracked.zarr").exists()
            or any((out / "trackdata" / s / ct).glob("*.csv"))
            or _listed(metadata, s, artifact)
        )
    if kind == "classifier":
        return any((out / "images" / "PixelClassification").glob("PixelClassifier_*.joblib"))

    analysis = out / "analysis" / ct
    if kind == "features":
        return (analysis / "track_features" / f"BEHAV3D_{ct}_combined_track_features.csv").exists()
    if kind == "filtered":
        from behav3d.analysis.grouping import filtered_track_features_csv

        return filtered_track_features_csv(out, ct).exists()
    if kind == "state_full":
        return (analysis / "behavioral_states" / f"BEHAV3D_{ct}_behavioral_states.h5ad").exists()
    if kind == "track_classifier":
        from behav3d.analysis.behavior.track.utils import get_track_classifier_filename

        name = get_track_classifier_filename(ct)
        return any((analysis / d / "classification" / name).exists() for d in _TRAJECTORY_DIRS)
    if kind == "killing":
        name = f"BEHAV3D_{ct}_advanced_track_features.csv"
        folder = analysis / "active_killing"
        return (folder / name).exists() or any(folder.glob(f"*/{name}"))
    if kind == "state_clustering":
        return any(_trained_on_states(analysis / d, ct) for d in _TRAJECTORY_DIRS)
    if kind == "track_model":
        return any(any((analysis / d).glob("*.h5ad")) for d in _TRAJECTORY_DIRS)
    return False
