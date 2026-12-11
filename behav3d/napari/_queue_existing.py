"""What a queued step would overwrite (used by the Processing Queue panel)."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Dict, List

from behav3d.core.queue_artifacts import artifact_exists
from behav3d.core.queue_model import Artifact
from behav3d.napari._queue_steps import (
    PER_CELL_TYPE_SEGMENT_STEPS,
    QueueStep,
    StepType,
)

#: Steps whose existing outputs are planned per sample x cell type (see
#: ``behav3d.core.run_plan``); every other step keeps the coarse check.
PLANNED_STEP_TYPES = frozenset({
    StepType.SEGMENT,
    StepType.CELLPOSE_SEGMENT,
    StepType.CELLPOSE_SAM_SEGMENT,
    StepType.DEAD_MASK,
    StepType.APOC_SEGMENT,
    StepType.CONVPAINT_SEGMENT,
    StepType.TRACK,
    StepType.FEATURE_EXTRACT,
    StepType.FILTER,
})


_SINGLE_CELL_OUTPUTS = {
    StepType.SC_APPLY_HMM: ("state_full", "Behavioral state results"),
    StepType.SC_TRAIN_TRACK: ("track_classifier", "Trained track classifier"),
    StepType.SC_APPLY_TRACK: ("track_model", "Trajectory results"),
}


class QueueExistingDataMixin:
    def _check_existing_data(self, exclude_types=frozenset(), steps=None) -> List[str]:
        """Return list of descriptions of data that will be overwritten.

        Steps in ``exclude_types`` are skipped (they are planned item by item).
        """
        warnings = []
        md = self.metadata_loader.metadata
        if md is None:
            return warnings
        out_dir = Path(self.metadata_loader.output_dir)
        pc_dir = out_dir / "images" / "PixelClassification"

        for step in (self._steps if steps is None else steps):
            if step.step_type in exclude_types:
                continue
            if step.step_type == StepType.TRAIN:
                if pc_dir.exists():
                    jobllibs = list(pc_dir.glob("PixelClassifier_*.joblib"))
                    if jobllibs:
                        names = ", ".join(j.stem for j in jobllibs)
                        warnings.append(f"Trained classifiers: {names}")

            elif step.step_type == StepType.SEGMENT:
                for _, sample in md.iterrows():
                    sn = sample.get("sample_name", "unknown")
                    sample_img_dir = out_dir / "images" / sn
                    if sample_img_dir.exists():
                        seg_files = list(sample_img_dir.glob("*_segments.zarr"))
                        if seg_files:
                            warnings.append(f"Segmentation data for {sn}")
                            break

            elif step.step_type in PER_CELL_TYPE_SEGMENT_STEPS:
                is_sam = step.step_type == StepType.CELLPOSE_SAM_SEGMENT
                method_label = "Cellpose-SAM" if is_sam else "Cellpose"
                if is_sam and step.params.get("all_cell_types"):
                    cts = [
                        ct for ct in (
                            list(self.tracking_tab.panels.keys()) if self.tracking_tab else []
                        )
                    ]
                else:
                    cts = [step.params.get("cell_type", "")]
                for ct in [c for c in cts if c]:
                    for _, sample in md.iterrows():
                        sn = sample.get("sample_name", "unknown")
                        seg_zarr = out_dir / "images" / sn / f"{sn}_{ct}_segments.zarr"
                        if seg_zarr.exists():
                            warnings.append(f"{method_label} segmentation for {ct} ({sn})")
                            break

            elif step.step_type == StepType.DEAD_MASK:
                for _, sample in md.iterrows():
                    sn = sample.get("sample_name", "unknown")
                    dead_zarr = out_dir / "images" / sn / f"{sn}_dead_segments.zarr"
                    if dead_zarr.exists():
                        warnings.append(f"Dead mask for {sn}")
                        break

            elif step.step_type in (StepType.APOC_SEGMENT, StepType.CONVPAINT_SEGMENT):
                # APOC and ConvPaint produce *_segments.zarr per cell type.
                method_label = (
                    "APOC" if step.step_type == StepType.APOC_SEGMENT else "ConvPaint"
                )
                cell_types = []
                if self.tracking_tab:
                    cell_types = list(self.tracking_tab.panels.keys())
                found = False
                for _, sample in md.iterrows():
                    sn = sample.get("sample_name", "unknown")
                    sample_img_dir = out_dir / "images" / sn
                    if not sample_img_dir.exists():
                        continue
                    if cell_types:
                        for ct in cell_types:
                            seg_zarr = sample_img_dir / f"{sn}_{ct}_segments.zarr"
                            if seg_zarr.exists():
                                warnings.append(f"{method_label} segments for {sn}")
                                found = True
                                break
                    else:
                        seg_files = list(sample_img_dir.glob("*_segments.zarr"))
                        if seg_files:
                            warnings.append(f"{method_label} segments for {sn}")
                            found = True
                    if found:
                        break

            elif step.step_type == StepType.TRACK:
                for _, sample in md.iterrows():
                    sn = sample.get("sample_name", "unknown")
                    sample_img_dir = out_dir / "images" / sn
                    if sample_img_dir.exists():
                        track_files = list(sample_img_dir.glob("*_tracked.zarr"))
                        if track_files:
                            warnings.append(f"Tracking data for {sn}")
                            break

            elif step.step_type == StepType.FEATURE_EXTRACT:
                analysis_dir = out_dir / "analysis"
                if analysis_dir.exists():
                    for ct_dir in analysis_dir.iterdir():
                        feat_csv = ct_dir / "track_features" / f"BEHAV3D_{ct_dir.name}_combined_track_features.csv"
                        if feat_csv.exists():
                            warnings.append(f"Feature data for {ct_dir.name}")
                            break

            elif step.step_type == StepType.ACTIVE_KILLING:
                immune_type = step.params.get("immune_type", "")
                if immune_type:
                    ak_dir = out_dir / "analysis" / immune_type / "active_killing"
                    if ak_dir.exists() and any(ak_dir.rglob("*.csv")):
                        warnings.append(f"Active killing data for {immune_type}")

            elif step.step_type == StepType.DEATH_DYNAMICS:
                cts = step.params.get("cell_types", []) or []
                for ct in cts:
                    res_csv = (
                        out_dir
                        / "analysis"
                        / ct
                        / "results"
                        / f"combined_general_{ct}_dynamics_analysis.csv"
                    )
                    if res_csv.exists():
                        warnings.append(f"Death dynamics results for {ct}")

            elif step.step_type == StepType.MULTI_ORG_DEATH:
                comp_dir = out_dir / "analysis" / "multi_organoid_comparison"
                if comp_dir.exists() and any(comp_dir.iterdir()):
                    warnings.append("Multi-organoid death dynamics outputs")

            elif step.step_type == StepType.INTERACTION:
                cts = step.params.get("cell_types", []) or []
                for ct in cts:
                    ia_dir = out_dir / "analysis" / ct / "interaction_analysis"
                    if ia_dir.exists() and any(ia_dir.iterdir()):
                        warnings.append(f"Interaction analysis for {ct}")

            elif step.step_type == StepType.MULTI_ORG_INTERACTION:
                comp_dir = out_dir / "analysis" / "multi_organoid_comparison"
                if comp_dir.exists() and any(comp_dir.iterdir()):
                    warnings.append("Interaction Overview outputs")

            elif step.step_type == StepType.INVASIVENESS:
                immune_list = step.params.get("immune_cell_types")
                if not immune_list:
                    single = step.params.get("immune_cell_type", "")
                    immune_list = [single] if single else []
                check_dirs = [
                    out_dir / "analysis" / im / "invasiveness_analysis"
                    for im in immune_list
                ]
                if len(immune_list) > 1:
                    check_dirs.append(out_dir / "analysis" / "invasiveness_analysis")
                for inv_dir in check_dirs:
                    if inv_dir.exists() and any(inv_dir.iterdir()):
                        warnings.append(
                            f"Invasiveness analysis for {', '.join(immune_list)}"
                        )
                        break

            elif step.step_type == StepType.FILTER:
                from behav3d.analysis.grouping import filtered_track_features_csv

                analysis_dir = out_dir / "analysis"
                if analysis_dir.exists():
                    for ct_dir in analysis_dir.iterdir():
                        # Canonical name written by filter_tracks; an earlier
                        # spelling here never matched, so this warning never fired.
                        filt_csv = filtered_track_features_csv(out_dir, ct_dir.name)
                        if filt_csv.exists():
                            warnings.append(f"Filtered data for {ct_dir.name}")
                            break

            elif step.step_type in (StepType.SC_STATE_CLUSTER, StepType.SC_TRACK_CLUSTER):
                ct = step.params.get("cell_type", "")
                state = step.step_type == StepType.SC_STATE_CLUSTER
                kind = "state_full" if state else "track_model"
                samples = md["sample_name"].tolist()
                if artifact_exists(Artifact(kind, ct), out_dir, samples):
                    what = "Behavioral state" if state else "Trajectory"
                    warnings.append(f"{what} results for {ct} (the folder is replaced)")

            elif step.step_type in _SINGLE_CELL_OUTPUTS:
                ct = step.params.get("cell_type", "")
                kind, what = _SINGLE_CELL_OUTPUTS[step.step_type]
                if artifact_exists(Artifact(kind, ct), out_dir, md["sample_name"].tolist()):
                    warnings.append(f"{what} for {ct}")

        return warnings

    def _items_for_step(self, step: QueueStep, md, out_dir: Path):
        """Like :meth:`_all_items_for_step`, limited to a one-cell-type step."""
        items = self._all_items_for_step(step, md, out_dir)
        only = (step.params or {}).get("run_params", {}).get("only")
        if items is None or not only:
            return items
        return [it for it in items if it.cell_type == only]

    def _all_items_for_step(self, step: QueueStep, md, out_dir: Path):
        """Per-item status for one planned step, or ``None`` if it cannot be listed."""
        from behav3d.core.metadata import has_dead_channel
        from behav3d.core.run_plan import (
            scan_cell_type_files,
            scan_feature_items,
            scan_pixelclassifier_items,
            scan_segmentation_items,
        )

        st = step.step_type
        seg = self.segmentation_tab
        params = step.params or {}
        has_dead = has_dead_channel(md)
        if st == StepType.SEGMENT:
            return scan_pixelclassifier_items(
                md, out_dir, list(seg.pixel_classifier_page.all_cell_types or [])
            )
        if st == StepType.CELLPOSE_SEGMENT:
            ct = params.get("cell_type")
            return scan_segmentation_items(md, out_dir, [ct]) if ct else None
        if st == StepType.CELLPOSE_SAM_SEGMENT:
            if params.get("all_cell_types"):
                cts = list(seg.cellpose_sam_page.all_cell_types or [])
            else:
                cts = [params.get("cell_type")]
            cts = [c for c in cts if c]
            return scan_segmentation_items(md, out_dir, cts) if cts else None
        if st == StepType.DEAD_MASK:
            return scan_segmentation_items(md, out_dir, [], include_dead=True) if has_dead else None
        if st in (StepType.APOC_SEGMENT, StepType.CONVPAINT_SEGMENT):
            page = seg.apoc_page if st == StepType.APOC_SEGMENT else seg.convpaint_page
            return scan_segmentation_items(
                md, out_dir, list(page.all_cell_types or []),
                include_mask=True, include_dead=has_dead,
            )
        if st == StepType.TRACK:
            return self.tracking_tab.scan_plan_items() if self.tracking_tab is not None else None
        if st == StepType.FEATURE_EXTRACT:
            fe = self.feature_extraction_tab
            return scan_feature_items(md, out_dir, list(fe.panels.keys())) if fe is not None else None
        if st == StepType.FILTER:
            from behav3d.analysis.grouping import filtered_track_features_csv

            ft = self.filtering_tab
            if ft is None:
                return None
            return scan_cell_type_files(
                list(ft.panels.keys()), lambda ct: filtered_track_features_csv(out_dir, ct)
            )
        return None

    def _collect_step_items(self, indices=None) -> Dict[int, list]:
        """``{step_index: [PlanItem, ...]}`` for every step that is planned item by item."""
        result: Dict[int, list] = {}
        for idx, step in enumerate(self._steps):
            if indices is not None and idx not in indices:
                continue
            items = self._plan_items(step)
            if items is not None:
                result[idx] = items
        return result

    def _plan_items(self, step):
        """:class:`PlanItem` list for one step, or ``None`` if it is not planned per item."""
        md = self.metadata_loader.metadata
        out_dir = self.metadata_loader.output_dir
        if md is None or not out_dir or step.step_type not in PLANNED_STEP_TYPES:
            return None
        try:
            return self._items_for_step(step, md, Path(out_dir))
        except Exception:
            traceback.print_exc()  # a listing failure must never block the queue
            return None
