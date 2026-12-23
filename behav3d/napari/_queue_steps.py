"""The step types of the Processing Queue and how each one is set up.

``build`` freezes a step's settings at the moment it is added; ``launch`` hands
a frozen step to its runner (see :mod:`behav3d.napari._queue_runners`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from behav3d.core.queue_model import ItemStatus, QueueItem, step_io
from behav3d.napari._queue_job import REPORTS, report_inputs

StepStatus = ItemStatus


class StepType(Enum):
    TRAIN = "train"
    SEGMENT = "segment"
    CELLPOSE_SEGMENT = "cellpose_segment"
    CELLPOSE_SAM_SEGMENT = "cellpose_sam_segment"
    DEAD_MASK = "dead_mask"
    APOC_SEGMENT = "apoc_segment"
    CONVPAINT_SEGMENT = "convpaint_segment"
    TRACK = "track"
    FEATURE_EXTRACT = "feature_extract"
    ACTIVE_KILLING = "active_killing"
    FILTER = "filter"
    DEATH_DYNAMICS = "death_dynamics"
    MULTI_ORG_DEATH = "multi_org_death"
    INTERACTION = "interaction"
    MULTI_ORG_INTERACTION = "multi_org_interaction"
    INVASIVENESS = "invasiveness"
    SC_STATE_CLUSTER = "sc_state_cluster"
    SC_APPLY_HMM = "sc_apply_hmm"
    SC_TRACK_CLUSTER = "sc_track_cluster"
    SC_TRAIN_TRACK = "sc_train_track"
    SC_APPLY_TRACK = "sc_apply_track"
    SC_REPORT = "report"
    DEATH_RERUN = "death_rerun"
    KILLING_GIFS = "killing_gifs"
    EXTERNAL = "external"

    @property
    def label(self):
        return _LABELS[self]


_LABELS = {
    StepType.TRAIN: "🧠 Train Classifier",
    StepType.SEGMENT: "🦠 Segmentation",
    StepType.CELLPOSE_SEGMENT: "🦠 Segmentation",
    StepType.CELLPOSE_SAM_SEGMENT: "🦠 Segmentation",
    StepType.DEAD_MASK: "☠ Dead Mask (Otsu)",
    StepType.APOC_SEGMENT: "🦠 Segmentation",
    StepType.CONVPAINT_SEGMENT: "🦠 Segmentation",
    StepType.TRACK: "📍 Batch Tracking",
    StepType.FEATURE_EXTRACT: "🧪 Feature Extraction",
    StepType.ACTIVE_KILLING: "🔥 Active Killing",
    StepType.FILTER: "🧹 Filtering",
    StepType.DEATH_DYNAMICS: "💀 Death Dynamics",
    StepType.MULTI_ORG_DEATH: "💀 Combined Death Dynamics",
    StepType.INTERACTION: "🤝 Interaction Analysis",
    StepType.MULTI_ORG_INTERACTION: "🤝 Interaction Overview",
    StepType.INVASIVENESS: "🧗 Invasiveness Analysis",
    StepType.SC_STATE_CLUSTER: "🔬 State Clustering",
    StepType.SC_APPLY_HMM: "🧬 Apply Saved HMM",
    StepType.SC_TRACK_CLUSTER: "🛤️ Track Clustering",
    StepType.SC_TRAIN_TRACK: "🌳 Train Track Classifier",
    StepType.SC_APPLY_TRACK: "🎯 Apply Track Classifier",
    StepType.SC_REPORT: "📄 Report",
    StepType.DEATH_RERUN: "🔄 Re-run Death",
    StepType.KILLING_GIFS: "🎞 Killing GIFs",
    StepType.EXTERNAL: "▶ Started by hand",
}

#: Pipeline steps that can be limited to one cell type, and how they are then named.
_ONE_TYPE_LABELS = {
    StepType.TRACK: "📍 Tracking",
    StepType.FEATURE_EXTRACT: "🧪 Feature Extraction",
    StepType.FILTER: "🧹 Filtering",
}

#: Steps set up in the Single Cell tab for one cell type.
SINGLE_CELL_STEPS = frozenset({
    StepType.SC_STATE_CLUSTER, StepType.SC_APPLY_HMM, StepType.SC_TRACK_CLUSTER,
    StepType.SC_TRAIN_TRACK, StepType.SC_APPLY_TRACK, StepType.SC_REPORT,
})

#: Segmentation methods that run for one cell type per step.
PER_CELL_TYPE_SEGMENT_STEPS = frozenset({
    StepType.CELLPOSE_SEGMENT,
    StepType.CELLPOSE_SAM_SEGMENT,
})

#: Analysis steps whose runner returns ``False`` when it had nothing to analyse.
POPULATION_STEPS = frozenset({
    StepType.DEATH_DYNAMICS, StepType.MULTI_ORG_DEATH, StepType.INTERACTION,
    StepType.MULTI_ORG_INTERACTION, StepType.INVASIVENESS,
})

#: Parameter keys holding frozen widget settings (not useful to show elsewhere).
FROZEN_KEYS = frozenset({
    "run_params", "panel_params", "mc_params", "settings", "job", "needs_states",
    "needs_classifier",
})

#: Segmentation steps with a live preview, and the page whose "Show live preview"
#: box they take their setting from when they are added (spec D7).
PREVIEW_PAGES = {
    StepType.SEGMENT: "pixel_classifier_page",
    StepType.APOC_SEGMENT: "apoc_page",
    StepType.CONVPAINT_SEGMENT: "convpaint_page",
    StepType.CELLPOSE_SAM_SEGMENT: "cellpose_sam_page",
}

#: Segmentation steps and their method name in ``behav3d.core.manual_edits``.
_EDIT_METHODS = {
    StepType.APOC_SEGMENT: "apoc",
    StepType.CONVPAINT_SEGMENT: "convpaint",
    StepType.SEGMENT: "pixel_classifier",
    StepType.CELLPOSE_SEGMENT: "cellpose",
    StepType.CELLPOSE_SAM_SEGMENT: "cellpose_sam",
}

#: How a step is named in the queue's manual-edit warning (spec D23, mockup M20).
_EDIT_STEP_NAMES = {
    StepType.APOC_SEGMENT: "APOC segmentation",
    StepType.CONVPAINT_SEGMENT: "ConvPaint segmentation",
    StepType.SEGMENT: "Pixel Classifier segmentation",
    StepType.CELLPOSE_SEGMENT: "Cellpose segmentation",
    StepType.CELLPOSE_SAM_SEGMENT: "Cellpose-SAM segmentation",
    StepType.TRACK: "Tracking",
}


@dataclass(eq=False)
class QueueStep(QueueItem):
    """A queue row, with the label shown to the user."""

    #: The project the step was added for (see :func:`project_context`).
    context: tuple = ()

    @property
    def step_type(self) -> StepType:
        return StepType(self.step_id)

    @property
    def display_label(self) -> str:
        step_type, params = self.step_type, self.params
        cell_type = params.get("cell_type")
        if step_type == StepType.EXTERNAL:
            return f"{step_type.label}: {params.get('desc', '')}"
        if step_type == StepType.SC_REPORT:
            return f"📄 {REPORTS[params['report']].label}: {cell_type}"
        if step_type in _ONE_TYPE_LABELS and cell_type:
            return f"{_ONE_TYPE_LABELS[step_type]}: {cell_type}"
        if step_type == StepType.DEATH_RERUN:
            return f"{step_type.label}: {', '.join(params.get('cell_types') or [])}"
        if step_type == StepType.KILLING_GIFS:
            return f"{step_type.label}: {params.get('immune_type', '')}"
        detail = ""
        if step_type == StepType.SEGMENT:
            detail = "CPU Pixel Classifier"
        elif step_type in (StepType.APOC_SEGMENT, StepType.CONVPAINT_SEGMENT):
            name = "APOC (GPU)" if step_type == StepType.APOC_SEGMENT else "ConvPaint"
            strategy = params.get("strategy_name", "")
            detail = f"{name}, {strategy}" if strategy else name
        elif step_type in PER_CELL_TYPE_SEGMENT_STEPS:
            name = "Cellpose" if step_type == StepType.CELLPOSE_SEGMENT else "Cellpose-SAM"
            if params.get("all_cell_types"):
                detail = f"{name}, all cell types"
            else:
                detail = f"{name}, {cell_type}" if cell_type else name
        elif step_type == StepType.ACTIVE_KILLING:
            detail = params.get("immune_type", "")
        elif step_type == StepType.INVASIVENESS:
            immune = ", ".join(params.get("immune_cell_types") or [])
            targets = ", ".join(params.get("targets") or [])
            detail = f"{immune} → {targets}" if immune and targets else immune
        elif step_type in POPULATION_STEPS:
            detail = ", ".join(params.get("cell_types") or [])
        elif step_type in SINGLE_CELL_STEPS:
            detail = cell_type or ""
        label = f"{step_type.label}: {detail}" if detail else step_type.label
        if step_type in PREVIEW_PAGES and params.get("live_preview"):
            label += " · live preview"  # the setting the step was added with (D7)
        return label


# ── cell types a step reads and writes ───────────────────────────────────

def _panel_types(tab) -> list:
    return list(getattr(tab, "panels", None) or {}) if tab is not None else []


def _tracking_inputs(tracking_tab) -> list:
    types = _panel_types(tracking_tab)
    if getattr(tracking_tab, "_all_organoids_panel", None) is not None:
        types += list(getattr(tracking_tab, "_organoid_types", []))
    return list(dict.fromkeys(types))


def _tracked_types(tracking_tab) -> list:
    types = _tracking_inputs(tracking_tab)
    for base, mc_panel in (getattr(tracking_tab, "_multicolor_panels", None) or {}).items():
        types += [base, f"{base}_merged", *getattr(mc_panel, "channel_types", [])]
    return list(dict.fromkeys(types))


def _cell_types(owner, step_type: StepType, params: dict):
    """``(cell types read, cell types written)`` for a step."""
    seg = owner.segmentation_tab
    pages = {
        StepType.SEGMENT: "pixel_classifier_page",
        StepType.APOC_SEGMENT: "apoc_page",
        StepType.CONVPAINT_SEGMENT: "convpaint_page",
    }
    if step_type in pages:
        page = getattr(seg, pages[step_type], None)
        types = list(getattr(page, "all_cell_types", None) or [])
    elif step_type in PER_CELL_TYPE_SEGMENT_STEPS:
        if params.get("all_cell_types"):
            page = getattr(seg, "cellpose_sam_page", None)
            types = list(getattr(page, "all_cell_types", None) or [])
        else:
            types = [params.get("cell_type")]
    elif step_type in _ONE_TYPE_LABELS and params.get("cell_type"):
        types = [params["cell_type"]]
    elif step_type == StepType.DEATH_RERUN:
        types = list(params.get("cell_types") or [])
    elif step_type == StepType.KILLING_GIFS:
        types = [params.get("immune_type")]
    elif step_type == StepType.TRACK:
        return _tracking_inputs(owner.tracking_tab), _tracked_types(owner.tracking_tab)
    elif step_type == StepType.FEATURE_EXTRACT:
        types = _panel_types(owner.feature_extraction_tab)
    elif step_type == StepType.FILTER:
        types = _panel_types(owner.filtering_tab)
    elif step_type == StepType.ACTIVE_KILLING:
        types = [params.get("immune_type")]
    elif step_type == StepType.INVASIVENESS:
        types = list(params.get("immune_cell_types") or [])
    elif step_type in POPULATION_STEPS:
        types = list(params.get("cell_types") or [])
    else:
        types = [params.get("cell_type")]
    types = [t for t in types if t]
    return types, types


# ── freezing settings ────────────────────────────────────────────────────

def _snapshot(source, key: str, params: dict):
    """Add ``source.collect_run_params()`` under ``key`` (or merged if ``None``)."""
    collect = getattr(source, "collect_run_params", None)
    if collect is None or (key and key in params):
        return params
    values = collect()
    if values is None:
        return None
    if key and "panel_params" in values and not (values["panel_params"] or values.get("mc_params")):
        return params  # no panels yet: read the settings when the step runs
    return {**params, key: values} if key else {**values, **params}


def _collect_single_cell(owner, step_type: StepType, params: dict):
    sc = owner._require_single_cell_tab()
    ct = params.get("cell_type") or sc.cell_type_combo.currentText()
    if not ct:
        owner._inform("Cannot Add to Queue", "Select a cell type first.")
        return None
    params = {**params, "cell_type": ct}
    if ct != sc.cell_type_combo.currentText():
        owner._inform(
            "Cannot Add to Queue",
            f"Select the cell type {ct} in the Single Cell tab, then add the step there.",
        )
        return None
    if step_type == StepType.SC_STATE_CLUSTER:
        ok, settings = sc.state_tab.collect_queue_settings(ct)
        return {**params, "settings": settings} if ok else None
    if step_type == StepType.SC_REPORT:
        report = params["report"]
        job = params.get("job") or _report_tab(sc, report).collect_report(report)
        if job is None:
            return None
        return {**params, "job": job, **report_inputs(report, job)}
    if step_type == StepType.SC_APPLY_HMM:
        job = sc.state_tab.collect_apply_hmm(ct)
        return None if job is None else {**params, "job": job}
    if step_type == StepType.SC_TRAIN_TRACK:
        return _collect_train_track(owner, sc, ct, params)
    if step_type == StepType.SC_APPLY_TRACK:
        job = sc.track_tab.collect_apply_track(ct, params.get("source", "apply"))
        if job is None:
            return None
        return {**params, "job": job, "needs_classifier": job["needs_classifier"],
                "needs_states": job["needs_states"]}
    states_expected = any(
        s.step_type == StepType.SC_STATE_CLUSTER and s.params.get("cell_type") == ct
        and s.status in (StepStatus.PENDING, StepStatus.RUNNING)
        for s in owner._steps
    )
    job = sc.track_tab.collect_queue_settings(ct, states_expected=states_expected)
    if job is None:
        return None
    if (states_expected and job["method"] != "original" and not job["features_only"]
            and sc.track_tab.combo_clustering_family.currentData() == "feature_based"):
        owner._inform(
            "Track Clustering",
            "This step will use the behavioral states from the queued State Clustering.",
        )
    needs_states = job["method"] != "original" and (
        job["is_bouts"] or not job["features_only"] or job["use_state_preset"]
    )
    return {**params, "job": job, "needs_states": needs_states}


def _only_one_type(owner, params):
    """Cut a batch snapshot down to ``params["cell_type"]``, if it names one."""
    if params is None or not params.get("cell_type"):
        return params
    ct = params["cell_type"]
    panels = (params.get("run_params") or {}).get("panel_params") or {}
    if ct not in panels:
        owner._inform("Cannot Add to Queue", f"There are no settings for {ct}.")
        return None
    run_params = {"panel_params": {ct: panels[ct]}, "mc_params": {}, "only": ct}
    return {**params, "run_params": run_params}


def _report_tab(sc, report: str):
    return sc.state_tab if report.startswith("state_") else sc.track_tab


def _collect_train_track(owner, sc, ct: str, params: dict):
    """The classifier is trained on behavioral states, so check the clustering is."""
    waiting = [
        s for s in owner._steps
        if s.step_type == StepType.SC_TRACK_CLUSTER and s.params.get("cell_type") == ct
        and s.status in (StepStatus.PENDING, StepStatus.RUNNING)
    ]
    if waiting and not waiting[-1].params.get("needs_states", True):
        owner._inform(
            "Cannot Add to Queue",
            "The track classifier needs a clustering based on behavioral states, and "
            "the queued track clustering is feature based.",
        )
        return None
    job = sc.track_tab.collect_train_track(ct)
    sc.track_tab._persist_track_cfg(ct)
    return {**params, "job": job}


def _collect(owner, step_type: StepType, params: dict):
    """The step's complete, frozen parameters, or ``None`` if it cannot be added."""
    seg = owner.segmentation_tab
    pages = {
        StepType.SEGMENT: "pixel_classifier_page",
        StepType.CELLPOSE_SEGMENT: "cellpose_page",
        StepType.DEAD_MASK: "cellpose_page",
    }
    if step_type in pages:
        frozen = _snapshot(getattr(seg, pages[step_type], None), "run_params", params)
        if frozen is None:
            owner._inform("Cannot Add to Queue", "The timepoint range is invalid.")
        return frozen
    if step_type in _ONE_TYPE_LABELS:
        tab = getattr(owner, {
            StepType.TRACK: "tracking_tab",
            StepType.FEATURE_EXTRACT: "feature_extraction_tab",
            StepType.FILTER: "filtering_tab",
        }[step_type])
        frozen = _snapshot(tab, "run_params", params)
        return _only_one_type(owner, frozen)
    if step_type == StepType.DEATH_RERUN:
        panel = owner.feature_extraction_tab.panels.get(params.get("cell_type"))
        job = panel.collect_death_rerun(queued=True) if panel is not None else None
        if job is None:
            return None
        return {**params, "job": job, "cell_types": list(job["targets"])}
    if step_type == StepType.KILLING_GIFS:
        panel = getattr(owner.feature_extraction_tab, "active_killing_panel", None)
        job = panel.collect_gif_export() if panel is not None else None
        if job is None:
            return None
        return {**params, "job": job, "immune_type": job["immune"]}
    if step_type == StepType.ACTIVE_KILLING:
        panel = getattr(owner.feature_extraction_tab, "active_killing_panel", None)
        return {**panel.get_queue_params(), **params} if panel is not None else params
    if step_type == StepType.DEATH_DYNAMICS and owner.analysis_tab is not None:
        dd = owner._require_population_dynamics_tab()
        return {"group_cols": dd._selected_dd_group_cols(), **params}
    if step_type in SINGLE_CELL_STEPS:
        return _collect_single_cell(owner, step_type, params)
    return params


def project_context(loader) -> tuple:
    """What a step's frozen settings belong to: output folder, samples, cell types."""
    metadata = loader.metadata
    if metadata is None:
        return ()
    return (
        str(loader.output_dir),
        tuple(str(s) for s in metadata["sample_name"]),
        tuple(sorted(c for c in metadata.columns if c.endswith("_line_condition"))),
    )


def _with_live_preview(owner, step_type: StepType, params: dict | None):
    """Freeze the page's "Show live preview" setting into a segmentation step (D7).

    Steps added without it (e.g. the Pixel Classifier "+🛒", which passes no
    params) read it from the page's ``get_queue_params()`` now, so a later change
    of the box does not change the queued step.
    """
    if params is None or step_type not in PREVIEW_PAGES or "live_preview" in params:
        return params
    page = getattr(owner.segmentation_tab, PREVIEW_PAGES[step_type], None)
    get = getattr(page, "get_queue_params", None)
    if not callable(get):
        return params
    value = (get() or {}).get("live_preview")
    return params if value is None else {**params, "live_preview": bool(value)}


def build(owner, step_type: StepType, params: dict | None = None):
    """A ready-to-queue :class:`QueueStep`, or ``None`` if it cannot be added."""
    params = _with_live_preview(owner, step_type, _collect(owner, step_type, dict(params or {})))
    if params is None:
        return None
    reads, writes = _cell_types(owner, step_type, params)
    io = step_io(step_type.value, params, reads)
    if writes != reads:
        written = step_io(step_type.value, params, writes)
        io = replace(io, produces=written.produces)
    return QueueStep(id=0, step_id=step_type.value, params=params, io=io,
                     context=project_context(owner.metadata_loader))


# ── manual edits (spec D23) ──────────────────────────────────────────────

def touches_edits(step: QueueStep) -> bool:
    """True for a step that can replace edited tracked segments or make them stale."""
    return step.step_type in _EDIT_STEP_NAMES


def edit_step_name(step: QueueStep) -> str:
    """The step's name in the manual-edit warning rows ("APOC segmentation", "Tracking")."""
    return _EDIT_STEP_NAMES.get(step.step_type, step.display_label)


def edit_method(step: QueueStep) -> str | None:
    """Method name for ``manual_edits.apply_skip`` (decides the default Skip key)."""
    return _EDIT_METHODS.get(step.step_type)


def _timepoint_range(owner, step: QueueStep):
    """The step's timepoint range ``(start, end)`` (inclusive), or ``None`` (all).

    Frozen in the step's params; Cellpose-SAM reads its range from the page when
    it runs, so the page's current range is used for it.
    """
    params = step.params or {}
    if step.step_type == StepType.CELLPOSE_SAM_SEGMENT:
        page = getattr(owner.segmentation_tab, "cellpose_sam_page", None)
        process_all = getattr(page, "check_process_all", None)
        if process_all is None or process_all.isChecked():
            return None
        return int(page.spin_t_start.value()), int(page.spin_t_end.value())
    if step.step_type in (StepType.APOC_SEGMENT, StepType.CONVPAINT_SEGMENT):
        if params.get("process_all", True):
            return None
        return int(params.get("t_start", 0)), int(params.get("t_end", 100))
    value = (params.get("run_params") or {}).get("timepoint_range")
    return tuple(value) if value is not None else None


def _segment_cell_types(owner, step: QueueStep):
    """The cell types the step segments, as its page passes them (``None`` = all)."""
    st, params = step.step_type, step.params or {}
    seg = owner.segmentation_tab
    if st in (StepType.APOC_SEGMENT, StepType.CONVPAINT_SEGMENT):
        return None  # the page segments every cell type of the metadata
    if st == StepType.SEGMENT:
        page = getattr(seg, "pixel_classifier_page", None)
        return list(getattr(page, "all_cell_types", None) or [])
    if st == StepType.CELLPOSE_SAM_SEGMENT and params.get("all_cell_types"):
        page = getattr(seg, "cellpose_sam_page", None)
        return list(getattr(page, "all_cell_types", None) or [])
    return [c for c in [params.get("cell_type")] if c]


def _tracking_edit_units(tracking_tab, step: QueueStep, plan, metadata, out_dir, overwrite,
                         unsaved):
    """Edited tracked files the tracking step replaces, as the Tracking tab decides (D21).

    Uses the tab's own batch rule (``TrackingTab._batch_edited_units``) with the
    scope ``run_batch_tracking`` gives a queued run, so the queue and the tab
    cannot disagree; a tab without it is treated as single-cell-type tracking.
    """
    from behav3d.core.manual_edits import units_for_tracking

    if tracking_tab is None:
        return []
    only = ((step.params or {}).get("run_params") or {}).get("only")
    panels = {ct: p for ct, p in (getattr(tracking_tab, "panels", None) or {}).items()
              if not only or ct == only}
    all_organoids = getattr(tracking_tab, "_all_organoids_panel", None) is not None and not only
    multicolor = {} if only else dict(getattr(tracking_tab, "_multicolor_panels", None) or {})
    batch = getattr(tracking_tab, "_batch_edited_units", None)
    if callable(batch):
        return list(batch(plan, metadata, out_dir, panels, all_organoids, multicolor, unsaved))
    return units_for_tracking("cell_type", plan, metadata, out_dir, list(panels),
                              overwrite=bool(overwrite), unsaved=unsaved)


def edit_units(owner, step: QueueStep, plan, *, overwrite: bool, unsaved=None) -> list:
    """Edited units (``manual_edits.EditedUnit``) that *step* run with *plan* touches.

    Segmentation steps list the tracked files whose segments they rewrite (made
    stale), tracking steps the tracked files they replace. ``overwrite`` stands
    in for the plan when there is none; ``unsaved`` is the open Segment editor's
    ``(sample, cell_type, tracked_path)`` (B10). Other steps touch none.
    """
    from pathlib import Path

    from behav3d.core.manual_edits import units_for_segmentation

    loader = owner.metadata_loader
    metadata, out_dir = loader.metadata, loader.output_dir
    if metadata is None or not out_dir or not touches_edits(step):
        return []
    out_dir = Path(out_dir)
    if step.step_type == StepType.TRACK:
        return _tracking_edit_units(owner.tracking_tab, step, plan, metadata, out_dir,
                                    overwrite, unsaved)
    run_params = {"timepoint_range": _timepoint_range(owner, step), "overwrite": bool(overwrite)}
    return units_for_segmentation(
        _EDIT_METHODS[step.step_type], plan, metadata, out_dir,
        _segment_cell_types(owner, step), run_params=run_params, unsaved=unsaved,
    )


# ── running ──────────────────────────────────────────────────────────────

def launch(owner, step: QueueStep, *, plan, skip_existing: bool, callbacks: dict):
    """Start *step*; return the widget whose ``_bg.progress`` reports on it."""
    step_type = step.step_type
    planned = {
        StepType.SEGMENT: owner._run_segment,
        StepType.CELLPOSE_SEGMENT: owner._run_cellpose_segment,
        StepType.CELLPOSE_SAM_SEGMENT: owner._run_cellpose_sam_segment,
        StepType.DEAD_MASK: owner._run_dead_mask,
        StepType.APOC_SEGMENT: owner._run_apoc_segment,
        StepType.CONVPAINT_SEGMENT: owner._run_convpaint_segment,
        StepType.TRACK: owner._run_track,
        StepType.FEATURE_EXTRACT: owner._run_feature_extract,
        StepType.FILTER: owner._run_filter,
    }
    if step_type in planned:
        return planned[step_type](step, skip_existing, callbacks, plan)
    unplanned = {
        StepType.TRAIN: owner._run_train,
        StepType.ACTIVE_KILLING: owner._run_active_killing,
        StepType.DEATH_DYNAMICS: owner._run_death_dynamics,
        StepType.MULTI_ORG_DEATH: owner._run_multi_org_death,
        StepType.INTERACTION: owner._run_interaction,
        StepType.MULTI_ORG_INTERACTION: owner._run_multi_org_interaction,
        StepType.INVASIVENESS: owner._run_invasiveness,
        StepType.SC_STATE_CLUSTER: owner._run_sc_state_cluster,
        StepType.SC_TRACK_CLUSTER: owner._run_sc_track_cluster,
        StepType.SC_APPLY_HMM: owner._run_sc_apply_hmm,
        StepType.SC_TRAIN_TRACK: owner._run_sc_train_track,
        StepType.SC_APPLY_TRACK: owner._run_sc_apply_track,
        StepType.SC_REPORT: owner._run_sc_report,
        StepType.DEATH_RERUN: owner._run_death_rerun,
        StepType.KILLING_GIFS: owner._run_killing_gifs,
    }
    return unplanned[step_type](step, callbacks)
