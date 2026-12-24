"""End-to-end pipeline tests: every segmentation backend and every tracker, on tiny synthetic
projects, with real computation from segmentation through tracking, features, filtering and
loading the results in the napari viewer.

Each case is a ``Chain`` of stages (``_e2e_infra.Chain``): ``segment -> track -> features ->
filter -> viewer`` (or ``segment`` only). One parametrised test per (case, stage); a stage runs
its upstream stages first when needed, and a failure is reported once, by the first test that
meets it. Every stage checks the hand-off through the next stage's own lookups
(``resolve_segments``, ``scan_*_items``, ``tracked_path_for``) and the known answers of the
synthetic data (``_e2e_synth``).

Run through ``test/run_tests.sh`` (``--smoke`` / ``--quick`` / full). Keep this file in sync with
the code: ``test_e2e_in_sync`` fails when a file the e2e tests execute changes.
"""
from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import _e2e_infra as infra
import _e2e_synth as e

pytestmark = pytest.mark.e2e

APOC_DIRECT = "APOC (Direct Instance Segmentation)"
APOC_EDT = "APOC Mask + EDT/Watershed Resegmentation"
APOC_PEAK = "APOC Mask + Peak EDT/Watershed Resegmentation"
APOC_PROB = "APOC Probability Map + Watershed"
APOC_STRATEGIES = [APOC_DIRECT, APOC_EDT, APOC_PEAK, APOC_PROB]
ADVANCED = "Advanced (per cell type)"
UI_DEFAULT_FEATURES = ["movement", "intensity", "morphology", "contact", "invasiveness", "death"]
BASIC_FEATURES = ["movement", "intensity", "morphology"]
DEATH_THRESHOLD = 0.1          # the UI default dead_mask_percentage_threshold

# ─────────────────────────────────────────────────────────────────────────────
# session folders, sources (built once, read-only), frozen trees
# ─────────────────────────────────────────────────────────────────────────────
BASE = {}
SOURCES = {}
FROZEN = {}                    # path -> listing; checked after every stage


@pytest.fixture(scope="session", autouse=True)
def _e2e_session(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    BASE["dir"] = base
    tmp = base / "tmp"
    tmp.mkdir()
    old_tempdir, old_env = tempfile.tempdir, os.environ.get("TMPDIR")
    tempfile.tempdir = str(tmp)
    os.environ["TMPDIR"] = str(tmp)
    yield base
    tempfile.tempdir = old_tempdir
    if old_env is None:
        os.environ.pop("TMPDIR", None)
    else:
        os.environ["TMPDIR"] = old_env
    e.make_writable(base)


def _build_source(name):
    root = BASE["dir"] / "sources" / name
    builder = SOURCE_BUILDERS[name]
    synth, loader = builder(root)
    e.make_read_only(root)
    FROZEN[str(root)] = e.tree_listing(root)
    return root, loader, synth


def source(name):
    """Build a source once; a failed build is remembered and re-raised for every case using it
    (instead of rebuilding into the half-written folder)."""
    if name not in SOURCES:
        try:
            SOURCES[name] = _build_source(name)
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt):
                raise
            SOURCES[name] = exc
    got = SOURCES[name]
    if isinstance(got, BaseException):
        raise got
    return got


def _src_pc(root):
    synth, loader = e.main_project(root, samples=("s1", "s2"))
    e.train_pixel_classifier(root, synth, ["tcell", "orga", "orgb", "dead"])
    return synth, loader


def _need_opencl():
    if infra.opencl_device_name() is None:
        infra.e2e_unavailable("apoc", "no OpenCL device")


def _src_apoc(root):
    _need_opencl()
    synth, loader = e.main_project(root, samples=("s1",))
    e.train_apoc(root, synth, ["tcell", "orga", "orgb", "dead"])
    return synth, loader


def _src_apoc_shared(root):
    _need_opencl()
    synth, loader = e.main_project(root, samples=("s1",))
    e.train_apoc(root, synth, ["dead"])
    e.train_apoc_shared(root, synth, ["tcell", "orga", "orgb"], APOC_DIRECT)
    return synth, loader


def _convpaint_device():
    return "cpu" if infra.forced_cpu() else "auto"


def _src_convpaint(alias, with_death, cell_types=e.CELL_TYPES_MAIN, channel_mode="multi", **train_kw):
    def build(root):
        if alias == "dino":
            # ConvPaint's "dino" alias loads dinov2_vits14_reg (napari_convpaint.utils
            # guided_model_download, default dir ~/.cache/torch/hub/checkpoints)
            import torch

            hub = Path(torch.hub.get_dir())
            cache = hub / "checkpoints" / "dinov2_vits14_reg4_pretrain.pth"
            if not cache.exists():
                infra.e2e_unavailable("convpaint dino", f"DINOv2 weights not cached ({cache})")
            # torch.hub.load('facebookresearch/dinov2') also needs the cached repo code
            if not (hub / "facebookresearch_dinov2_main").is_dir():
                infra.e2e_unavailable("convpaint dino", f"DINOv2 hub code not cached ({hub})")
        synth, loader = e.main_project(root, samples=("s1",), cell_types=cell_types)
        e.train_convpaint(root, synth, list(cell_types), alias=alias, device=_convpaint_device(),
                          with_death=with_death, channel_mode=channel_mode, **train_kw)
        return synth, loader
    return build


def _src_import(root):
    """Ground-truth labels saved as uint16 TZYX TIFFs (what a user brings from another tool);
    the metadata points each cell type's segments column at its TIFF, as typing the path in
    the import page does."""
    import tifffile

    synth, loader = e.main_project(root, samples=("s1",))
    md = loader.metadata
    imports = Path(root) / "imports"
    imports.mkdir()
    truth = {"tcell": synth.labels,
             "orga": synth.masks["orga"].astype(np.uint16),
             "orgb": synth.masks["orgb"].astype(np.uint16)}
    for ct, lab in truth.items():
        path = imports / f"s1_{ct}.tif"
        tifffile.imwrite(path, lab.astype(np.uint16))
        md[f"{_prefix(ct)}_{ct}_segments_image_path"] = str(path)
    loader.metadata = md
    md.to_csv(loader.metadata_csv_path, index=False)
    return synth, loader


CP_MODELS = Path(__file__).resolve().parents[1] / "behav3d" / "preprocessing" / "segmentation" / "models"
CPSAM_TIMEOUT_S = 900


def _src_cellpose(root):
    for name in ("cellpose_tcells__channel0-tcell", "cellpose_organoids__channel0-organoid"):
        if not (CP_MODELS / name).exists():
            infra.e2e_unavailable("cellpose v3", f"bundled model {name} missing")
    return e.cellpose_project(root, T=3)


def _src_cpsam(T, need_cuda=False):
    def build(root):
        from behav3d.preprocessing.segmentation import cpsam_env

        if need_cuda:
            import torch

            if infra.forced_cpu() or not torch.cuda.is_available():
                infra.e2e_unavailable("cellpose-sam do_3D", "no CUDA GPU (or CPU forced): the sidecar "
                                      "runs on CUDA or CPU only (no MPS), and 3D on CPU takes >15 min "
                                      "per frame")

        for name in ("cpsam", "cpsam_v2"):
            if not (Path.home() / ".cellpose" / "models" / name).exists():
                infra.e2e_unavailable("cellpose-sam", f"weights ~/.cellpose/models/{name} not cached")
        status = cpsam_env.cpsam_env_status()
        if not status.get("available"):
            infra.e2e_unavailable("cellpose-sam", f"sidecar environment not ready: {status}")
        return e.cellpose_project(root, T=T)
    return build


def _src_multicolor(root):
    synth, loader = e.multicolor_project(root)
    e.train_pixel_classifier(root, synth, list(e.MC_TYPES))
    return synth, loader


SOURCE_BUILDERS = {
    "multicolor": _src_multicolor,
    "cellpose": _src_cellpose,
    "cpsam_3d": _src_cpsam(T=2, need_cuda=True),
    "cpsam_2d_t2": _src_cpsam(T=2),
    "cpsam_2d": _src_cpsam(T=1),
    "import": _src_import,
    "pc": _src_pc,
    "apoc": _src_apoc,
    "apoc_shared": _src_apoc_shared,
    "convpaint_gaussian": _src_convpaint("gaussian", with_death=False),
    "convpaint_gaussian_death": _src_convpaint("gaussian", with_death=True),
    "convpaint_dino": _src_convpaint("dino", with_death=False),
    # one input channel in "Single channel" mode (the T-cell channel only)
    "convpaint_gaussian_single": _src_convpaint("gaussian", with_death=False, cell_types=("tcell",),
                                                channel_mode="single"),
}


def check_frozen(where):
    for path, listing in FROZEN.items():
        now = e.tree_listing(path)
        assert now == listing, f"{where} wrote into the read-only tree {path}: " \
            f"{sorted(set(now) ^ set(listing))[:5] or 'mtimes changed'}"


# ─────────────────────────────────────────────────────────────────────────────
# case context
# ─────────────────────────────────────────────────────────────────────────────
class Ctx:
    """The working copy of one case: its folder, loader (metadata + parameters) and data."""

    def __init__(self, case, root, loader, synth, data=None):
        self.case = case
        self.root = Path(root)
        self.loader = loader
        self.synth = synth
        self.data = copy.deepcopy(data or {})
        self.allow = []

    @property
    def md(self):
        return self.loader.metadata

    def set_md(self, md):
        self.loader.metadata = md
        md.to_csv(self.loader.metadata_csv_path, index=False)

    @property
    def samples(self):
        return [str(s) for s in self.md["sample_name"]]

    def freeze(self, stage):
        snap = BASE["dir"] / "snapshots" / f"{self.case}@{stage}"
        loader = e.copy_project(self.root, snap, self.loader)
        e.make_read_only(snap)
        FROZEN[str(snap)] = e.tree_listing(snap)
        return snap, loader, self.synth, copy.deepcopy(self.data)


def new_ctx(case, source_name):
    def make():
        root, loader, synth = source(source_name)
        dst = BASE["dir"] / "cases" / case
        return Ctx(case, dst, e.copy_project(root, dst, loader), synth)
    return make


CURRENT = {"capfd": None}


def fork_ctx(case, parent_case, stage):
    def make():
        parent = CHAINS[parent_case]
        parent.result(stage, capfd=CURRENT["capfd"])
        snap, loader, synth, data = parent.snapshots[stage]
        dst = BASE["dir"] / "cases" / case
        return Ctx(case, dst, e.copy_project(snap, dst, loader), synth, data)
    return make


# ─────────────────────────────────────────────────────────────────────────────
# checks shared by the stages
# ─────────────────────────────────────────────────────────────────────────────
def _row(ctx, sample):
    return ctx.md[ctx.md["sample_name"].astype(str) == sample].iloc[0]


def _prefix(ct):
    return "or" if ct.startswith("org") else "im"


def _truth_frame(ctx, ct, t):
    """``({truth id: centre}, tolerance)`` for cell type ``ct`` at frame ``t``."""
    if ct in ctx.synth.org_centres:
        return {1: ctx.synth.org_centres[ct]}, 2.0
    centres = ctx.synth.type_centres.get(ct, ctx.synth.centres)
    return {cid: cs[t] for cid, cs in centres.items()}, ctx.synth.radius


def check_segments(ctx, cell_types, probe, csv_written=False, dead=False, expect=None):
    """Hand-off + known answers for a segmentation output."""
    from behav3d.core.run_plan import Status, scan_pixelclassifier_items, scan_segmentation_items
    from behav3d.io.images import load_image
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    expect = expect or {}
    ctx.data.setdefault("segmented", set()).update(cell_types)
    if dead:
        ctx.data["dead_mask"] = True
    T = ctx.synth.img.shape[0]
    spatial = ctx.synth.img.shape[2:]
    csv = pd.read_csv(ctx.loader.metadata_csv_path) if csv_written else None
    for s in ctx.samples:
        row = _row(ctx, s)
        for ct in cell_types:
            col, path = resolve_segments(row, ct)
            assert col == f"{_prefix(ct)}_{ct}_segments_image_path", col
            arr = np.asarray(load_image(path))
            assert arr.shape == (T,) + spatial, f"{ct} segments shape {arr.shape}"
            assert arr.dtype == np.uint16, f"{ct} segments dtype {arr.dtype}"
            counts = e.objects_per_frame(arr)
            mode = expect.get(ct, "exact")
            for t in range(T):
                if mode == "handoff":          # output shape/dtype/recording only (see the caller)
                    assert counts[t] >= 1, f"{s} {ct} t={t}: no objects"
                    continue
                truth, tol = _truth_frame(ctx, ct, t)
                matched = e.match_to_truth(arr[t], truth, tol)
                found = set(matched.values())
                if mode == "exact":
                    assert counts[t] == len(truth), f"{s} {ct} t={t}: {counts[t]} objects, expected {len(truth)}"
                    assert found == set(truth), f"{s} {ct} t={t}: cells {found} found"
                elif mode == "all_found":     # every cell found, at most one extra split
                    assert found == set(truth) and counts[t] <= len(truth) + 1, \
                        f"{s} {ct} t={t}: {counts[t]} objects for cells {found}"
                elif mode[0] == "count":       # ("count", n): pretrained model, count pinned
                    assert counts[t] == mode[1] and len(found) == mode[1], \
                        f"{s} {ct} t={t}: {counts[t]} objects for cells {found}, expected {mode[1]}"
                else:                          # ("at_least", n): pretrained models
                    assert len(found) >= mode[1], f"{s} {ct} t={t}: only cells {found} found"
            if csv is not None:
                got = csv.loc[csv["sample_name"].astype(str) == s, col].iloc[0]
                assert Path(str(got)) == Path(str(path)), f"CSV {col} = {got}"
        if dead:
            dpath = row.get("dead_mask_path")
            assert isinstance(dpath, str) and Path(dpath).exists(), f"{s}: no dead mask recorded ({dpath})"
            d = np.asarray(load_image(dpath)) > 0
            org_a = ctx.synth.masks["orga"][0]
            assert d[0][org_a].mean() < 0.1, f"{s}: dead mask inside organoid A before the dye"
            for t in range(e.DEAD_ORG_START, T):
                assert d[t][org_a].mean() > 0.5, f"{s}: dead mask misses organoid A at t={t}"
    if probe == "pc":
        items = scan_pixelclassifier_items(ctx.md, ctx.root, list(cell_types) + (["dead"] if dead else []))
    else:
        items = scan_segmentation_items(ctx.md, ctx.root, cell_types, include_dead=dead)
    bad = [i for i in items if i.status != Status.COMPLETE]
    assert not bad, f"the queue's scan does not see the segmentation as complete: {bad}"


def check_tracks(ctx, ct, expect="exact"):
    """Hand-off + known answers for a tracking output; stores TrackID -> cell per sample.

    ``expect="exact"``: every cell is one full-length track (trained/exact segmentations).
    ``expect="found"`` (pretrained models, which may miss or split a cell): no track jumps
    between cells, and every cell found in every frame is one full-length track; at least
    ``ctx.data["min_cells"]`` cells must be tracked that way."""
    from behav3d.core.manual_edits import tracked_path_for
    from behav3d.core.run_plan import Status, scan_tracking_items, tracking_status_for_paths
    from behav3d.io.images import load_image
    from behav3d.preprocessing.tracking.segments_lookup import resolve_segments

    T = ctx.synth.img.shape[0]
    p = _prefix(ct)
    cols = ["TrackID", "SegmentID", "position_t", "position_x", "position_y", "position_z",
            "pixel_position_x", "pixel_position_y", "pixel_position_z"]
    for s in ctx.samples:
        row = _row(ctx, s)
        zpath = tracked_path_for(row, ct, ctx.root)
        cpath = row.get(f"{p}_{ct}_tracks_csv_path")
        assert isinstance(cpath, str) and Path(cpath).exists(), f"{s} {ct}: no tracks CSV recorded"
        assert Path(str(row.get(f"{p}_{ct}_tracks_image_path"))) == Path(zpath)
        # a multicolor merge has tracks but no segments of its own
        seg_path = None if ct.endswith("_merged") else resolve_segments(row, ct)[1]
        probe = tracking_status_for_paths(zpath, cpath, segments_path=seg_path)
        assert probe.status == Status.COMPLETE, f"{s} {ct}: tracking probe {probe}"
        df = pd.read_csv(cpath)
        missing = [c for c in cols if c not in df.columns]
        assert not missing, f"{s} {ct}: tracks CSV lacks {missing}"
        assert not df.duplicated(["TrackID", "position_t"]).any(), f"{s} {ct}: a track has two detections in one frame"
        lab = np.asarray(load_image(zpath))
        assert lab.shape[0] == T
        track_cell = {}
        for t in range(T):
            truth, tol = _truth_frame(ctx, ct, t)
            matched = e.match_to_truth(lab[t], truth, tol)
            cells = list(matched.values())
            if expect == "exact":
                assert sorted(cells) == sorted(set(cells)) and set(cells) == set(truth), \
                    f"{s} {ct} t={t}: detections {matched} vs cells {sorted(truth)}"
            in_csv = set(df.loc[df["position_t"] == t, "TrackID"].astype(int))
            in_labels = {int(v) for v in np.unique(lab[t]) if v}
            assert in_csv == in_labels, f"{s} {ct} t={t}: CSV IDs {in_csv} vs label IDs {in_labels}"
            for lbl, cid in matched.items():
                track_cell.setdefault(int(lbl), set()).add(cid)
        if expect == "exact":
            per_cell = {}
            for tid, cs in track_cell.items():
                assert len(cs) == 1, f"{s} {ct}: track {tid} jumps between cells {cs}"
                per_cell.setdefault(next(iter(cs)), []).append(tid)
            n_truth = len(_truth_frame(ctx, ct, 0)[0])
            assert all(len(v) == 1 for v in per_cell.values()) and len(per_cell) == n_truth, \
                f"{s} {ct}: tracks per cell {per_cell}"
            assert df.groupby("TrackID").size().eq(T).all(), f"{s} {ct}: track lengths {df.groupby('TrackID').size().to_dict()}"
            kept = {tid: next(iter(c)) for tid, c in track_cell.items()}
        else:
            for tid, cs in track_cell.items():
                assert len(cs) == 1, f"{s} {ct}: track {tid} jumps between cells {cs}"
            lengths = df.groupby("TrackID").size()
            kept = {tid: next(iter(c)) for tid, c in track_cell.items() if lengths.get(tid, 0) == T}
            n_cells = len(set(kept.values()))
            assert len(kept) == n_cells >= ctx.data.get("min_cells", 1), \
                f"{s} {ct}: full-length tracks per cell {kept} (need >= {ctx.data.get('min_cells', 1)} cells)"
            ctx.data["found_mode"] = True
        ctx.data.setdefault("tracked", set()).add(ct)
        ctx.data.setdefault("track_cell", {})[(s, ct)] = kept
    bad = [i for i in scan_tracking_items(ctx.md, ctx.root, [ct]) if i.status != Status.COMPLETE]
    assert not bad, f"the queue's scan does not see {ct} tracking as complete: {bad}"


# ─────────────────────────────────────────────────────────────────────────────
# stages
# ─────────────────────────────────────────────────────────────────────────────
def seg_pc(ctx):
    from behav3d.preprocessing.segmentation.napari_pixelclassifier import run_pixel_classifier_segmentation

    md = run_pixel_classifier_segmentation(
        output_dir=str(ctx.root), metadata=ctx.md.copy(), metadata_csv_path=ctx.loader.metadata_csv_path,
        n_workers=2, log_callback=print, **e.PC_ORGANOID_OVERRIDES)
    ctx.loader.metadata = md
    check_segments(ctx, e.CELL_TYPES_MAIN, probe="pc", csv_written=True, dead=True)
    ctx.set_md(md)
    # every mask matched the truth 1:1 above; forks inherit this, so the intensity known
    # answers (which depend on how far a mask reaches into the blurred rim) apply downstream
    ctx.data["exact_masks"] = True


def seg_apoc(strategy=APOC_DIRECT, mode="separate", per_ct=None, expect=None):
    def stage(ctx):
        import pyclesperanto_prototype as cle

        from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

        dev = infra.opencl_device_name()
        md = run_apoc_segmentation(str(ctx.root), ctx.md.copy(), "", apoc_strategy=strategy,
                                   per_ct_strategies=per_ct, classifier_mode=mode, gpu_device=dev)
        actual = cle.get_device().name
        infra.record_device("apoc", dev, actual)
        assert dev in actual or actual in dev, f"APOC ran on {actual!r}, not the requested {dev!r}"
        ctx.set_md(md)
        check_segments(ctx, e.CELL_TYPES_MAIN, probe="seg", dead=True, expect=expect)
    return stage


def _saved_convpaint_mode(path):
    from napari_convpaint import ConvpaintModel

    return ConvpaintModel(model_path=str(path)).get_params().channel_mode


def seg_convpaint(strategy=None, per_ct=None, expect=None, dead=False, cell_types=e.CELL_TYPES_MAIN,
                  main_mode="multi"):
    """``main_mode`` is the channel mode the saved main model must still have ("single" for the
    one-channel case: ConvPaint silently switches a model trained on >1 channel to "multi", which
    would make that case test nothing)."""
    def stage(ctx):
        from behav3d.preprocessing.segmentation import convpaint_segment as cps
        from behav3d.preprocessing.segmentation.convpaint_label_map import unified_model_path
        from behav3d.preprocessing.segmentation.convpaint_train import _death_model_path

        pdir = ctx.root / "images" / "PixelClassification"
        assert _saved_convpaint_mode(unified_model_path(pdir)) == main_mode
        if dead:
            # the death model gets "multi" from build_death_model, whatever the main model has
            assert _saved_convpaint_mode(_death_model_path(pdir)) == "multi"
        dev = _convpaint_device()
        kw = {"convpaint_strategy": strategy or cps.DEFAULT_STRATEGY}
        if per_ct:
            kw["per_ct_convpaint_strategies"] = per_ct
        md = cps.run_convpaint_segmentation(str(ctx.root), ctx.md.copy(), "",
                                            convpaint_config={"convpaint_device": dev}, **kw)
        infra.record_device("convpaint", dev, "not measured (ConvPaint picks)" if dev == "auto"
                            else f"{dev} (requested; not measured)")
        ctx.set_md(md)
        check_segments(ctx, cell_types, probe="seg", dead=dead, expect=expect)
    return stage


def seg_import(ctx):
    """The segmentation import page converts each TIFF row to the app's zarr layout."""
    from unittest import mock

    import _live_preview_synth as lps
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QMessageBox

    import behav3d.napari._segmentation as segui

    lps.qapp()
    asked = []

    def axis_order(parent, path, *, log=print):     # the user confirms the probed order
        asked.append(Path(path).name)
        return "TZYX"

    w = segui.ImportWidget(ViewerModel(), ctx.loader, log_callback=print)
    try:
        with mock.patch.object(segui, "prompt_axis_order", axis_order), \
                mock.patch.object(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok), \
                mock.patch.object(QMessageBox, "warning", lambda *a, **k: pytest.fail(f"import warned: {a[2:]}")), \
                mock.patch.object(QMessageBox, "question", lambda *a, **k: pytest.fail(f"import asked: {a[2:]}")):
            w._on_metadata_updated()
            w._rebuild_table()
            row_idx = int(ctx.md.index[ctx.md["sample_name"].astype(str) == "s1"][0])
            for ct in e.CELL_TYPES_MAIN:
                assert w._convert_single("s1", ct, row_idx, refresh_ui=False), f"{ct}: import did nothing"
    finally:
        w.close()
        w.deleteLater()
        lps.pump(10)
    assert sorted(asked) == sorted(f"s1_{ct}.tif" for ct in e.CELL_TYPES_MAIN), asked
    md = pd.read_csv(ctx.loader.metadata_csv_path)
    ctx.loader.metadata = md
    for ct in e.CELL_TYPES_MAIN:
        got = Path(str(md[f"{_prefix(ct)}_{ct}_segments_image_path"].iloc[0]))
        assert got == ctx.root / "images" / "s1" / f"s1_{ct}_segments.zarr", got
    check_segments(ctx, e.CELL_TYPES_MAIN, probe="seg", csv_written=True)
    ctx.data["exact_masks"] = True


def seg_cellpose(ct, model, diameter, expect):
    """Cellpose v3 with a bundled model, called as the UI does (model file, channel labels from
    behav3d_parameters.yml); ``diameter`` and ``device`` are the two extra kwargs."""
    def stage(ctx):
        from unittest import mock

        from cellpose import models

        from behav3d.preprocessing.segmentation.cellpose_prediction import run_cellpose_and_sync_metadata

        dev = infra.torch_device()
        seen = []
        orig_init = models.CellposeModel.__init__

        def init(self, *a, **k):
            orig_init(self, *a, **k)
            seen.append(str(getattr(self, "device", "?")))

        with mock.patch.object(models.CellposeModel, "__init__", init):
            md, summary = run_cellpose_and_sync_metadata(
                output_dir=str(ctx.root), metadata_loader=ctx.loader,
                pretrained_model_dir=str(CP_MODELS / model), input_channels=[ct], label_name=ct,
                timepoint_range=None, diameter=diameter, device=dev)
        assert summary["processed"] == ctx.samples, summary
        assert seen, "no CellposeModel was built"
        infra.record_device("cellpose v3", dev, seen[-1])
        assert seen[-1].split(":")[0] == dev, f"Cellpose v3 ran on {seen[-1]}, not the requested {dev}"
        ctx.loader.metadata = md
        if isinstance(expect, tuple):
            ctx.data["min_cells"] = expect[1]
        check_segments(ctx, [ct], probe="seg", csv_written=True, expect={ct: expect})
    return stage


def seg_cpsam(model, sam_params=None, expect=("at_least", 2)):
    """Cellpose-SAM through its sidecar worker, with the UI's defaults (device "auto")."""
    def stage(ctx):
        import time

        from behav3d.preprocessing.segmentation.cellpose_sam_prediction import run_cellpose_sam_and_sync_metadata

        dev = "cpu" if infra.forced_cpu() else "auto"
        logs, deadline = [], time.monotonic() + CPSAM_TIMEOUT_S

        def log(msg):
            logs.append(str(msg))
            print(msg)

        from behav3d.preprocessing.segmentation import cellpose_sam_prediction as csp

        orig_env = csp.build_worker_env

        def worker_env(*a, **k):    # the sidecar loads torch only: threads as in the app
            env = orig_env(*a, **k)
            return env if k.get("n_threads") is not None else infra.env_as_in_app(env)

        csp.build_worker_env = worker_env
        try:
            md, summary = run_cellpose_sam_and_sync_metadata(
                output_dir=str(ctx.root), metadata_loader=ctx.loader, label_name="tcell",
                model_name=model, timepoint_range=None, device=dev, force_cpu=infra.forced_cpu(),
                sam_params=dict(sam_params or {}), resume=True, log_callback=log,
                should_cancel=lambda: time.monotonic() > deadline)
        finally:
            csp.build_worker_env = orig_env
        assert summary["processed"] == [f"tcell / {s}" for s in ctx.samples], summary
        dev_lines = [l.strip() for l in logs if "device=" in l]
        assert dev_lines, "the Cellpose-SAM worker never reported its device"
        infra.record_device(f"cellpose-sam {model}", dev, dev_lines[-1])
        import torch

        want = "cpu" if infra.forced_cpu() or not torch.cuda.is_available() else "cuda"
        assert dev_lines[-1].lower().split("device=", 1)[1].startswith(want), \
            f"Cellpose-SAM ran on {dev_lines[-1]!r}, expected {want}"
        fallback = [l for l in logs if "weights are on" in l]
        assert not fallback, f"Cellpose-SAM weights fell back: {fallback}"
        ctx.loader.metadata = md
        ctx.data["min_cells"] = expect[1]
        check_segments(ctx, ["tcell"], probe="seg", csv_written=True, expect={"tcell": expect})
    return stage


def seg_otsu(ctx):
    """Otsu dead mask from the channel labelled "dead" in behav3d_parameters.yml."""
    import yaml

    from behav3d.io.images import load_image
    from behav3d.preprocessing.segmentation.cellpose_prediction import run_otsu_and_sync_metadata

    (ctx.root / "behav3d_parameters.yml").write_text(yaml.safe_dump(
        {"cellpose": {"labels_mode": "same_for_all", "channel_labels": {0: "tcell", 1: "orga", 3: "dead"}}}))
    md, summary = run_otsu_and_sync_metadata(output_dir=str(ctx.root), metadata_loader=ctx.loader)
    assert summary["processed"] == ctx.samples, summary
    ctx.loader.metadata = md
    T = ctx.synth.img.shape[0]
    for s in ctx.samples:
        path = _row(ctx, s)["dead_mask_path"]
        assert Path(path) == ctx.root / "images" / s / f"{s}_mask_dead.zarr", path
        d = np.asarray(load_image(path))
        assert d.dtype == np.uint8 and d.shape == (T,) + ctx.synth.img.shape[2:], (d.dtype, d.shape)
        truth = ctx.synth.masks["dead"]
        for t in range(T):
            if truth[t].any():
                hit = (d[t] > 0)[truth[t]].mean()
                assert hit > 0.5, f"{s} t={t}: Otsu mask covers {hit:.0%} of the dye"
            outside = (d[t] > 0)[~_dilate(truth[t], 2)].mean()
            assert outside < 0.01, f"{s} t={t}: Otsu mask marks {outside:.1%} of the dye-free volume"
    ctx.data["dead_mask"] = True


def _dilate(mask, n):
    from scipy import ndimage

    return ndimage.binary_dilation(mask, iterations=n)


def _overlap_voxels(ctx, kind):
    """Voxels labelled in both colours (``kind`` = "segments" or "tracks")."""
    from behav3d.io.images import load_image

    row = _row(ctx, "s1")
    a, b = (np.asarray(load_image(row[f"im_{ct}_{kind}_image_path"])) > 0 for ct in e.MC_TYPES)
    return int((a & b).sum())


def seg_multicolor(ctx):
    """Pixel Classifier per colour, then the app's multicolor cleanup (as the PC widget's
    _finalize_segmentation_metadata does, which also saves the CSV)."""
    from behav3d.napari._segmentation import run_multicolor_cleanup
    from behav3d.preprocessing.segmentation.napari_pixelclassifier import run_pixel_classifier_segmentation

    md = run_pixel_classifier_segmentation(
        output_dir=str(ctx.root), metadata=ctx.md.copy(), metadata_csv_path=ctx.loader.metadata_csv_path,
        n_workers=1, log_callback=print)
    ctx.loader.metadata = md
    before = _overlap_voxels(ctx, "segments")
    assert before > 0, "the colours do not overlap before cleanup: the case would test nothing"
    md = run_multicolor_cleanup(md, str(ctx.root), print, skip_unified=False, samples=ctx.samples)
    ctx.set_md(md)
    assert _overlap_voxels(ctx, "segments") == 0, "cleanup left voxels labelled in both colours"
    check_segments(ctx, e.MC_TYPES, probe="pc", csv_written=True)


def track_multicolor(ctx):
    """LapTrack per colour, then the merge into ``tcells_merged`` (the multicolor tracking panel)."""
    from behav3d.preprocessing.tracking import combine_multicolor_tracked_outputs_for_base
    from behav3d.preprocessing.tracking.laptracking import run_laptracking

    md = ctx.md
    for ct in e.MC_TYPES:
        md = run_laptracking(md, str(ctx.root), ct)
    ctx.set_md(md)
    for ct in e.MC_TYPES:
        check_tracks(ctx, ct)
    assert _overlap_voxels(ctx, "tracks") == 0
    md = combine_multicolor_tracked_outputs_for_base(md, str(ctx.root), e.MC_BASE, len(e.MC_TYPES), overwrite=True)
    ctx.set_md(md)
    merged = f"{e.MC_BASE}_merged"
    check_tracks(ctx, merged)
    df = pd.read_csv(_row(ctx, "s1")[f"im_{merged}_tracks_csv_path"])
    assert set(df["source_cell_type"]) == set(e.MC_TYPES), set(df["source_cell_type"])


def track_import(ctx):
    """The tracking import page turns a tracked-label TIFF (label value = track ID) into the
    app's tracked zarr and builds the tracks CSV from it."""
    from unittest import mock

    import tifffile
    import _live_preview_synth as lps
    from qtpy.QtWidgets import QMessageBox

    import behav3d.napari._tracking as trk

    lps.qapp()
    srcs = {}
    for s in ctx.samples:
        srcs[s] = ctx.root / "imports" / f"{s}_tcell_tracked.tif"
        srcs[s].parent.mkdir(exist_ok=True)
        tifffile.imwrite(srcs[s], ctx.synth.labels.astype(np.uint16))
    asked = []

    def axis_order(parent, path, *, log=print):
        asked.append(Path(path).name)
        return "TZYX"

    def no_dialog(*a, **k):
        raise AssertionError(f"unexpected dialog: {a[1:3]}")

    page = trk._ImportTrackingPage("tcell", "immune", ctx.loader)
    try:
        with mock.patch.object(trk, "prompt_axis_order", axis_order), \
                mock.patch.object(QMessageBox, "question", no_dialog), \
                mock.patch.object(QMessageBox, "warning", no_dialog):
            page._rebuild()
            for s, src in srcs.items():
                page._rows[s]["path_edit"].setText(str(src))
                idx = int(ctx.md.index[ctx.md["sample_name"].astype(str) == s][0])
                page._process_single(s, idx, save=False, edits_confirmed=False)
    finally:
        page.close()
        page.deleteLater()
        lps.pump(10)
    assert asked == [p.name for p in srcs.values()], asked
    ctx.set_md(ctx.loader.metadata)      # save=False: the page leaves saving to its caller
    for s in ctx.samples:
        row = _row(ctx, s)
        assert Path(row["im_tcell_tracks_image_path"]) == ctx.root / "images" / s / f"{s}_tcell_tracked.zarr"
        df = pd.read_csv(row["im_tcell_tracks_csv_path"])
        assert set(df["TrackID"]) == {1, 2, 3}, "imported label values must stay the track IDs"
    check_tracks(ctx, "tcell")


def analysis_feature_backprojection(ctx):
    """Every frame of every sample: ``backproject_feature_at_timepoint`` paints each track's
    pixels with that track's own ``speed`` (looked up through ``original_TrackID``)."""
    from behav3d.analysis.backprojection import backproject_feature_at_timepoint
    from behav3d.core.manual_edits import tracked_path_for
    from behav3d.io.images import load_image

    path = ctx.root / "analysis" / "tcell" / "track_features" / "BEHAV3D_tcell_combined_track_features_filtered.csv"
    df = pd.read_csv(path)
    for s in ctx.samples:
        lab = np.asarray(load_image(tracked_path_for(_row(ctx, s), "tcell", ctx.root)))
        sdf = df[df["sample_name"].astype(str) == s]
        for t in range(lab.shape[0]):
            tdf = sdf[sdf["position_t"] == t]
            mapped, ids = backproject_feature_at_timepoint(lab[t], tdf, "speed")
            assert {int(i) for i in ids} == set(tdf["original_TrackID"].astype(int)), (s, t, ids)
            for _, r in tdf.iterrows():
                vals = np.unique(np.asarray(mapped)[lab[t] == int(r["original_TrackID"])])
                assert np.allclose(vals, r["speed"], equal_nan=True), \
                    f"{s} t={t} track {r['original_TrackID']}: painted {vals}, speed {r['speed']}"
            assert np.all(np.isnan(np.asarray(mapped, float)[lab[t] == 0]) | (np.asarray(mapped)[lab[t] == 0] == 0))


def _filtered(ctx, ct):
    path = ctx.root / "analysis" / ct / "track_features" / f"BEHAV3D_{ct}_combined_track_features_filtered.csv"
    return pd.read_csv(path)


def _cell_of_filtered(ctx, ct="tcell"):
    """{(sample, filtered TrackID): truth cell} through original_TrackID."""
    df = _filtered(ctx, ct)
    out = {}
    for (smp, tid, orig), _ in df.groupby(["sample_name", "TrackID", "original_TrackID"]):
        out[(str(smp), int(tid))] = ctx.data["track_cell"][(str(smp), ct)][int(orig)]
    return out


def analysis_hmm(ctx):
    """HMM state clustering on speed with 2 states, called as the state tab does (its
    parameters, then the deployment artifact, then applying it to the full dataset)."""
    from behav3d.analysis.behavior.state.classification import (
        _resolve_hmm_deployment_artifact_path, apply_hmm_deployment_artifact_to_full_dataset,
        run_hmm_state_clustering, save_hmm_deployment_artifact)

    out, ct = str(ctx.root), "tcell"
    res = run_hmm_state_clustering(
        features=["speed"], binary_features_to_group=[], output_dir=out, cell_type=ct,
        n_states=2, additional_window_features=None, log_scale_features=[],
        window_features_window=5, feature_smoothing_window=5,
        lower_quantile_cap=None, upper_quantile_cap=None, k_min=2, k_max=8,
        start_offset=1, start_offset_fill_mode="backfill", covariance_type="full",
        n_iter=200, tol=1e-3, min_covar=1e-3, sticky=False, random_state=123,
        verbose=False, return_details=True)
    art = _resolve_hmm_deployment_artifact_path(output_dir=out, cell_type=ct)
    save_hmm_deployment_artifact(output_path=art, model_adata=res["model_adata"], hmm_model=res["hmm_model"],
                                 cell_type=ct, output_dir=out, verbose=False)
    full = apply_hmm_deployment_artifact_to_full_dataset(
        output_dir=out, cell_type=ct, hmm_deployment_artifact=art, verbose=False)
    T = ctx.synth.img.shape[0]
    assert full.n_obs == len(ctx.samples) * 3 * T, full.n_obs
    obs = full.obs.copy()
    cell = _cell_of_filtered(ctx)
    obs["cell"] = [cell[(str(a), int(b))] for a, b in zip(obs["sample_name"], obs["TrackID"])]
    obs = obs[obs["position_t"].astype(int) >= 1]       # frame 0 has no speed (backfilled)
    for smp, g in obs.groupby("sample_name"):
        mode = {c: gg["full_behavioral_state"].mode().iloc[0] for c, gg in g.groupby("cell")}
        agree = {c: (gg["full_behavioral_state"] == mode[c]).mean() for c, gg in g.groupby("cell")}
        assert mode[1] == mode[2] != mode[3], f"{smp}: states per cell {mode} (fast cells 1, 2; slow cell 3)"
        assert all(v > 0.5 for v in agree.values()), f"{smp}: state agreement per cell {agree}"


def analysis_state_backprojection(ctx):
    """The state tab's export: one label zarr per sample whose pixels carry each track's state code."""
    import anndata

    from behav3d.analysis.behavior.state.visualization.backprojection import export_behavioral_state_backprojection_zarrs
    from behav3d.core.manual_edits import tracked_path_for
    from behav3d.io.images import load_image

    ct = "tcell"
    h5 = ctx.root / "analysis" / ct / "behavioral_states" / f"BEHAV3D_{ct}_behavioral_states.h5ad"
    full = anndata.read_h5ad(h5)
    man = export_behavioral_state_backprojection_zarrs(
        adata=full, output_dir=str(ctx.root), cell_type=ct, state_col="full_behavioral_state",
        enforce_time_coverage=False, n_workers=1, verbose=False)
    assert man["errors"] == [] and man["skipped_samples"] == [], man
    assert set(man["output_paths"]) == set(ctx.samples), man["output_paths"]
    code = man["label_to_code"]
    obs = full.obs
    for smp in ctx.samples:
        bp = np.asarray(load_image(man["output_paths"][smp]))
        lab = np.asarray(load_image(tracked_path_for(_row(ctx, smp), ct, ctx.root)))
        assert bp.shape == lab.shape, (bp.shape, lab.shape)
        assert not bp[lab == 0].any(), f"{smp}: state painted outside the tracked cells"
        for _, r in obs[obs["sample_name"].astype(str) == smp].iterrows():
            t, tid = int(r["position_t"]), int(r["TrackID"])
            vals = np.unique(bp[t][lab[t] == tid])
            assert list(vals) == [code[r["full_behavioral_state"]]], f"{smp} t={t} track {tid}: {vals}"


def analysis_group(ctx):
    """Cell-type group of both organoids, its tracked segments, and the group in the viewer."""
    from behav3d.analysis.grouping import (create_cell_type_group, create_group_tracked_segments,
                                           group_cell_type_id)
    from behav3d.io.images import load_image

    merged_csv = create_cell_type_group(str(ctx.root), "orgs", ["orga", "orgb"])
    gid = group_cell_type_id("orgs")
    assert gid == "orgs_merged"
    df = pd.read_csv(merged_csv)
    for smp, g in df.groupby("sample_name"):
        assert g.groupby("origin_cell_type")["TrackID"].nunique().to_dict() == {"orga": 1, "orgb": 1}, g
        assert g["TrackID"].nunique() == 2, f"{smp}: group TrackIDs {sorted(g['TrackID'].unique())}"
    ctx.loader.behav3d_parameters.setdefault("cell_type_groups", {})[gid] = ["orga", "orgb"]
    written = create_group_tracked_segments(str(ctx.root), gid, ctx.md, n_workers=1)
    assert set(written) == set(ctx.samples), written
    for smp, paths in written.items():
        img = np.asarray(load_image(paths["image"]))
        for org, centre in ctx.synth.org_centres.items():
            z, y, x = (int(round(v)) for v in centre)
            tid = int(df[(df["sample_name"].astype(str) == smp) & (df["origin_cell_type"] == org)]["TrackID"].iloc[0])
            assert (img[:, z, y, x] == tid).all(), f"{smp}: {org} centre is not group track {tid}"
    ctx.data.setdefault("tracked", set()).add(gid)
    ctx.data.setdefault("groups", {})[gid] = written


def analysis_active_killing(ctx):
    """Active killing of orga by tcell with the panel defaults, observation window 2 (T=5)."""
    from behav3d.features.advanced_timepoint_features import run_active_killing_analysis

    df_k, df_sum, stats = run_active_killing_analysis(
        metadata=ctx.md, output_dir=str(ctx.root), immune_cell_type="tcell", target_cell_types=["orga"],
        observation_window=2, death_signal_column="percentage_dead_mask", persistent_death_signal=True,
        killing_threshold_multiplier=1.5, absolute_killing_threshold=None, min_contact_duration=1,
        contact_column="contact", save_results=True, output_subfolder="orga")
    assert len(df_k), f"no contact events found: {stats}"
    assert stats["total_active_killing_timepoints"] >= 1, stats
    cell = {}
    for smp in ctx.samples:
        cell.update({(smp, tid): c for tid, c in ctx.data["track_cell"][(smp, "tcell")].items()})
    contacting = {cell[(str(a), int(b))] for a, b in zip(df_k["sample_name"], df_k["immune_track_id"])}
    killing = {cell[(str(a), int(b))] for a, b, k in
               zip(df_k["sample_name"], df_k["immune_track_id"], df_k["is_active_killing"]) if k}
    assert contacting == {1} and killing == {1}, f"contact by cells {contacting}, killing by {killing}"
    folder = ctx.root / "analysis" / "tcell" / "active_killing" / "orga"
    for name in ("active_killing_per_timepoint_tcell.csv", "active_killing_summary_tcell.csv"):
        assert (folder / name).exists(), f"missing {name}"


def analysis_death_dynamics(ctx):
    """Population death dynamics of orga, through the tab's own run_death_dynamics_for."""
    from types import SimpleNamespace

    from behav3d.napari._analysis import PopulationDynamicsTab

    tab = SimpleNamespace(metadata_loader=ctx.loader, _log=print)
    assert PopulationDynamicsTab.run_death_dynamics_for(tab, ["orga"], interactive=False, group_cols=None) is True
    res = ctx.root / "analysis" / "orga" / "results"
    gen = pd.read_csv(res / "combined_general_orga_dynamics_analysis.csv")
    T = ctx.synth.img.shape[0]
    want = [0.0 if t < e.DEAD_ORG_START else 1.0 for t in range(T)]
    for smp, g in gen.groupby("sample_name"):
        got = g.sort_values("position_t")["percentage_dead"].astype(float).tolist()
        got = [v / 100 if max(got) > 1 else v for v in got]
        assert got == want, f"{smp}: fraction dead per frame {got}, expected {want}"
    assert (res / "combined_general_orga_dynamics_analysis.pdf").exists()
    for smp in ctx.samples:
        assert (res / "per_sample" / smp / "orga" / f"{smp}_orga_analysis.pdf").exists(), f"{smp}: no per-sample PDF"


def analysis_results_catalog(ctx):
    """The Results panel lists exactly the outputs the earlier stages wrote (every file under
    analysis/ of a kind the panel shows, nothing else), with the right kinds."""
    import os

    from behav3d.napari import _results_catalog as rc

    files = {str(f.path.relative_to(ctx.root)): f for f in rc.scan_outputs(ctx.root)}
    on_disk = set()
    for root, dirs, names in os.walk(ctx.root / "analysis"):
        on_disk |= {str(Path(root, d).relative_to(ctx.root)) for d in dirs if d.lower().endswith(".zarr")}
        dirs[:] = [d for d in dirs if d not in rc._SKIP_DIR_NAMES and not d.lower().endswith(".zarr")]
        on_disk |= {str(Path(root, n).relative_to(ctx.root)) for n in names
                    if os.path.splitext(n)[1].lower() in rc._ALLOWED_EXTS}
    assert set(files) == on_disk, (f"Results panel misses {sorted(on_disk - set(files))[:10]}, "
                                   f"lists extra {sorted(set(files) - on_disk)[:10]}")
    want = {
        "analysis/tcell/track_features/BEHAV3D_tcell_combined_track_features_filtered.csv": ("csv", "feature_extraction", "tcell"),
        "analysis/orga/results/combined_general_orga_dynamics_analysis.pdf": ("pdf", None, "orga"),
    }
    for rel, (kind, cat, ct) in want.items():
        assert rel in files, f"Results panel does not list {rel}"
        f = files[rel]
        assert f.kind == kind and f.cell_type == ct and (cat is None or f.category == cat), f


def analysis_edit_roundtrip(ctx):
    """Delete the slow cell's track in the editor buffer and save; feature extraction with
    overwrite then drops it (the viewer stage that follows checks the tracks layer)."""
    from behav3d.core.manual_edits import read_record
    from behav3d.editing.edit_buffer import EditBuffer
    from behav3d.editing.tracked_segments import delete_label
    from behav3d.io.images import load_image
    from behav3d.napari._loaders import tracked_segments_paths_for
    import _live_preview_synth as lps

    from behav3d.napari._segment_editor import _IndexWorker

    deleted = {}
    for smp in ctx.samples:
        row = _row(ctx, smp)
        paths = tracked_segments_paths_for(row, "tcell")
        tid = next(t for t, c in ctx.data["track_cell"][(smp, "tcell")].items() if c == 3)
        buf = EditBuffer(zarr_path=paths["zarr"], csv_path=paths["csv"],
                         pixel_size_xy=float(row["pixel_distance_xy"]), pixel_size_z=float(row["pixel_distance_z"]))
        # the editor builds its label index in the background when it opens (_IndexWorker);
        # run it here (in this thread) and compare with the tracks CSV
        lps.qapp()
        _IndexWorker(buf).run()
        tracks = pd.read_csv(paths["csv"]).groupby("TrackID")["position_t"].agg(["min", "max"])
        for t_id, (first, last) in tracks.iterrows():
            assert buf._lifetime_cache.get(int(t_id)) == (int(first), int(last)), \
                f"{smp}: index lifetime of {t_id} is {buf._lifetime_cache.get(int(t_id))}, CSV says {(first, last)}"
        buf.commit(delete_label(buf, tid))
        n, csv = buf.save()
        T = ctx.synth.img.shape[0]
        assert n == T and csv is not None, (n, csv)
        assert tid not in np.unique(np.asarray(load_image(paths["zarr"]))), f"{smp}: track {tid} still painted"
        assert tid not in set(pd.read_csv(csv)["TrackID"]), f"{smp}: track {tid} still in the CSV"
        rec = read_record(paths["zarr"])
        frames = rec.frames if hasattr(rec, "frames") else rec["frames"]
        assert list(frames) == list(range(T)), rec
        deleted[smp] = tid
        ctx.data["track_cell"][(smp, "tcell")].pop(tid)
    ctx.data["deleted"] = deleted


def features_after_edit(ctx):
    from behav3d.features.timepoint_features import run_feature_extraction

    df = run_feature_extraction(ctx.md, output_dir=str(ctx.root), cell_type="tcell",
                                features_choice=list(BASIC_FEATURES), overwrite=True, n_workers=1)
    for smp, tid in ctx.data["deleted"].items():
        ids = set(df.loc[df["sample_name"].astype(str) == smp, "TrackID"].astype(int))
        assert tid not in ids and len(ids) == 2, f"{smp}: feature TrackIDs after deleting {tid}: {ids}"


def filter_after_edit(ctx):
    """Filtering after the edit: the deleted track is gone from the filtered CSV too."""
    from behav3d.analysis.filtering import filter_tracks

    filter_tracks(ctx.md.copy(), str(ctx.root), cell_type="tcell", plot_results=False)
    df = _filtered(ctx, "tcell")
    for smp, tid in ctx.data["deleted"].items():
        sdf = df[df["sample_name"].astype(str) == smp]
        orig = set(sdf["original_TrackID"].astype(int))
        assert tid not in orig and len(orig) == 2, f"{smp}: filtered tracks {orig} after deleting {tid}"


def filter_split_short(ctx):
    """Filtering with "split long tracks" (the panel default). A long track is cut into pieces
    of the maximum length; the last, shorter piece stays as its own track when it meets the
    minimum length. Tracks shorter than the maximum are kept whole. All lengths are in frames,
    as the user enters them."""
    from behav3d.analysis.filtering import filter_tracks
    from behav3d.core.run_plan import feature_paths

    T = ctx.synth.img.shape[0]
    _, combined = feature_paths(ctx.root, ctx.samples[0], "tcell")
    rows = pd.read_csv(combined).groupby(["sample_name", "TrackID"]).size()
    # the expected counts below assume every track spans all frames
    assert (rows == T).all(), f"tracks do not span all {T} frames: {rows.to_dict()}"

    def run(min_len, max_len, split, t0_dead=False):
        # remove the previous run's output, so a run that writes nothing can't pass on it
        (ctx.root / "analysis" / "tcell" / "track_features"
         / "BEHAV3D_tcell_combined_track_features_filtered.csv").unlink(missing_ok=True)
        filter_tracks(ctx.md.copy(), str(ctx.root), cell_type="tcell", min_track_length=min_len,
                      max_track_length=max_len, split_long_tracks=split, filter_t0_dead=t0_dead,
                      plot_results=False)
        return _filtered(ctx, "tcell")

    def n_tracks(df):
        return {smp: (df.loc[df["sample_name"].astype(str) == smp, "TrackID"].nunique() if len(df) else 0)
                for smp in ctx.samples}

    def expected(min_len, max_len):
        # pieces of max_len frames; the shorter last piece is kept if it has >= min_len frames
        out = {}
        for smp in ctx.samples:
            n = 0
            for L in rows[rows.index.get_level_values(0).astype(str) == smp]:
                full, tail = divmod(int(L), max_len)
                # a track shorter than the max is one piece, kept whatever its length
                n += full + (1 if tail and (full == 0 or tail >= min_len) else 0)
            out[smp] = n
        return out

    # control and panel default: every track is shorter than the max, so all 3 stay whole
    assert n_tracks(run(3, 30, split=False)) == {smp: 3 for smp in ctx.samples}
    assert n_tracks(run(3, 30, split=True)) == {smp: 3 for smp in ctx.samples}
    # max 2, min 1: each 5-frame track becomes 2 + 2 + 1 frames (the 1-frame tail is kept)
    df = run(1, 2, split=True)
    pieces = df.groupby(["sample_name", "original_TrackID", "TrackID"]).agg(
        n=("position_t", "size"), t0=("position_t", "min"), t1=("position_t", "max"))
    assert n_tracks(df) == expected(1, 2) == {smp: 9 for smp in ctx.samples}, \
        f"{n_tracks(df)}; pieces:\n{pieces.to_string()}"
    for smp in ctx.samples:
        sdf = df[df["sample_name"].astype(str) == smp]
        assert sdf["original_TrackID"].nunique() == 3, f"{smp}: pieces map back to {sdf['original_TrackID'].unique()}"
        starts = sdf.groupby("TrackID")["relative_time"].min()
        assert (starts == starts.iloc[0]).all(), f"{smp}: relative_time does not restart per piece: {starts.to_dict()}"
    # max 2, min 2: the 1-frame tails are too short and removed
    assert n_tracks(run(2, 2, split=True)) == expected(2, 2) == {smp: 6 for smp in ctx.samples}
    # with "Filter dead cells at first timepoint" on (off by default in the panel), each piece
    # counts as its own track: exactly the pieces whose first frame is already dead go (the
    # dying cell's later pieces)
    df_dead = run(1, 2, split=True, t0_dead=True)
    first = df.sort_values("position_t").groupby(["sample_name", "TrackID"]).first()
    starts_dead = set(first.index[first["dead"].astype(bool)])
    left = set(df_dead.groupby(["sample_name", "TrackID"]).size().index)
    assert starts_dead, "no piece starts dead: the dying cell's pieces are not exercised"
    assert left == set(first.index) - starts_dead, (sorted(left), sorted(starts_dead))


def track_main(ctx):
    """T cells with LapTrack (default) and both organoids with all-organoids propagation, so
    the contact features have tracked organoids."""
    from behav3d.preprocessing.tracking.laptracking import run_laptracking
    from behav3d.preprocessing.tracking.propagation_tracking import run_propagation_tracking

    md = run_laptracking(ctx.md, str(ctx.root), "tcell")
    md = run_propagation_tracking(md, str(ctx.root), "orga", all_organoids=True)
    ctx.set_md(md)
    check_tracks(ctx, "tcell")
    for ct in e.ORGANOID_TYPES:
        check_tracks(ctx, ct)


class _PoolCount:
    """Counts the spawn pools feature extraction creates, per image-feature call: a patched
    ``calculate_image_based_track_features`` marks which (sample, cell type) call is running and
    the counting ``ProcessPoolExecutor`` records it as the owner of every pool it starts."""

    def __init__(self):
        self.current = None
        self.calls = []      # one owner per image-feature call
        self.pools = []      # owner of each pool (None = started outside a call)

    def patches(self):
        from concurrent.futures import ProcessPoolExecutor
        from unittest import mock

        import behav3d.features.timepoint_features as tf

        count = self
        real_calc = tf.calculate_image_based_track_features

        class Counting(ProcessPoolExecutor):
            def __init__(self, *a, **k):
                count.pools.append(count.current)
                super().__init__(*a, **k)

        def calc(*a, **k):
            owner = object()
            count.calls.append(owner)
            count.current = owner
            try:
                return real_calc(*a, **k)
            finally:
                count.current = None

        return (mock.patch.object(tf, "ProcessPoolExecutor", Counting),
                mock.patch.object(tf, "calculate_image_based_track_features", calc))

    def check(self):
        per_call = [self.pools.count(c) for c in self.calls]
        assert None not in self.pools, "a feature pool was started outside an image-feature call"
        assert all(n <= 1 for n in per_call), f"pools per image-feature call: {per_call}"
        assert 1 in per_call, f"no call used a process pool (calls {len(self.calls)}, pools {len(self.pools)})"


def features_stage(cell_types=e.CELL_TYPES_MAIN, full=True, n_workers=1):
    """``n_workers`` is an int or {cell_type: int}. With >1 worker, each (sample, cell type)
    starts at most one spawn pool, shared by all its feature steps; that is checked here. The
    pool's workers need seconds to start on this tiny data, so most cases use 1 worker."""
    def stage(ctx):
        import contextlib

        from behav3d.core.run_plan import Status, feature_paths, scan_feature_items
        from behav3d.features.timepoint_features import run_feature_extraction

        choice = UI_DEFAULT_FEATURES if full else BASIC_FEATURES
        for ct in cell_types:
            nw = n_workers.get(ct, 1) if isinstance(n_workers, dict) else n_workers
            pools = _PoolCount() if nw > 1 else None
            with contextlib.ExitStack() as stack:
                for patch in (pools.patches() if pools else ()):
                    stack.enter_context(patch)
                df = run_feature_extraction(
                    ctx.md, output_dir=str(ctx.root), cell_type=ct, features_choice=list(choice),
                    contact_threshold=e.CONTACT_THRESHOLD_UM,
                    dead_mask_percentage_threshold=DEATH_THRESHOLD if full else None, n_workers=nw)
            if pools:
                pools.check()
            _, combined = feature_paths(ctx.root, ctx.samples[0], ct)
            assert combined.exists(), f"{ct}: no combined features CSV"
            disk = pd.read_csv(combined)
            assert df is not None and len(df) == len(disk) > 0, f"{ct}: features returned {None if df is None else len(df)} rows"
            check_features(ctx, ct, disk, full)
        bad = [i for i in scan_feature_items(ctx.md, ctx.root, list(cell_types)) if i.status != Status.COMPLETE]
        assert not bad, f"the queue's scan does not see the features as complete: {bad}"
    return stage


def check_features(ctx, ct, df, full):
    T = ctx.synth.img.shape[0]
    assert set(df["sample_name"].astype(str)) == set(ctx.samples), f"{ct}: samples {set(df['sample_name'])}"
    for s in ctx.samples:
        sdf = df[df["sample_name"].astype(str) == s]
        tc = ctx.data["track_cell"][(s, ct)]
        ids = set(sdf["TrackID"].astype(int))
        if ctx.data.get("found_mode"):
            assert set(tc) <= ids, f"{s} {ct}: feature TrackIDs {ids} lack tracked cells {set(tc)}"
            sizes = sdf.groupby("TrackID").size()
            assert all(sizes[tid] == T for tid in tc), f"{s} {ct}: rows per track {sizes.to_dict()}"
        else:
            assert ids == set(tc), f"{s} {ct}: feature TrackIDs {ids} vs {set(tc)}"
            assert len(sdf) == len(tc) * T, f"{s} {ct}: {len(sdf)} feature rows for {len(tc)} tracks x {T} frames"
        if ct == "tcell":
            fast, slow = e.speed_um_per_h(e.FAST_STEP), e.speed_um_per_h(e.SLOW_STEP)
            tol = e.speed_um_per_h(0.3)
            later = sdf[sdf["relative_time"] > 1]
            means = later.groupby("TrackID")["speed"].mean()
            inten = sdf.groupby("TrackID")["mean_intensity_ch0"].mean() - e.BACKGROUND
            for tid, cid in tc.items():
                want = slow if cid == 3 else fast
                assert abs(means[tid] - want) <= tol, f"{s} cell {cid}: speed {means[tid]:.1f} um/h, expected {want:.1f}"
                if cid != 3:
                    disp = later.loc[later["TrackID"] == tid, "displacement"]
                    assert (abs(disp - e.FAST_STEP * e.PIXEL_UM) <= 0.3).all(), f"{s} cell {cid}: displacement {disp.tolist()}"
            by_cell = {cid: inten[tid] for tid, cid in tc.items()}
            assert all(v > 0 for v in by_cell.values()), f"{s}: background-subtracted intensity {by_cell}"
            if not ctx.data.get("exact_masks"):
                print(f"  (intensity ratio known answers skipped for {ctx.case}: masks not exact)")
        if ct == "tcell" and ctx.data.get("exact_masks"):
            # rank order 1 < 2 < 3 is exact; the ratio is looser (±30 %) because blur makes the
            # in-mask mean depend on how far each backend's mask reaches into the rim
            assert by_cell[1] < by_cell[2] < by_cell[3], f"{s}: intensity order {by_cell}"
            for cid in (2, 3):
                ratio = by_cell[cid] / by_cell[1]
                want = e.INTENSITY[cid] / e.INTENSITY[1]
                assert abs(ratio - want) <= 0.3 * want, f"{s}: intensity ratio cell {cid}/1 = {ratio:.2f}, expected {want:.2f}"
        if ct == "tcell" and full:
            for tid, cid in tc.items():
                rows = sdf[sdf["TrackID"] == tid]
                in_contact = rows["orga_contact"].astype(bool)
                assert in_contact.all() == (cid == 1) and in_contact.any() == (cid == 1), \
                    f"{s} cell {cid}: orga_contact {in_contact.tolist()}"
                assert rows["any_organoid_contact"].astype(bool).tolist() == in_contact.tolist()
                dead = rows.set_index("position_t")["percentage_dead_mask"]
                if cid == 1:
                    assert dead.loc[0] == 0 and (dead.loc[e.DEAD_BLOB_START:] > 0).all(), \
                        f"{s} cell 1: percentage_dead_mask {dead.tolist()}"
                else:
                    assert (dead == 0).all(), f"{s} cell {cid}: percentage_dead_mask {dead.tolist()}"
            assert "orga_invasiveness_perc" in sdf.columns
        elif full and ct in e.ORGANOID_TYPES:
            dead = sdf.set_index("position_t")["dead"].astype(bool)
            want = [ct == "orga" and t >= e.DEAD_ORG_START for t in range(T)]
            assert dead.sort_index().tolist() == want, f"{s} {ct}: dead {dead.tolist()}, expected {want}"


def filter_stage(cell_types=("tcell", "orga")):
    def stage(ctx):
        from behav3d.analysis.filtering import filter_tracks
        from behav3d.io.images import load_image
        from behav3d.core.manual_edits import tracked_path_for

        for ct in cell_types:
            filter_tracks(ctx.md.copy(), str(ctx.root), cell_type=ct, plot_results=False)
            path = ctx.root / "analysis" / ct / "track_features" / f"BEHAV3D_{ct}_combined_track_features_filtered.csv"
            assert path.exists(), f"{ct}: no filtered CSV"
            df = pd.read_csv(path)
            for s in ctx.samples:
                sdf = df[df["sample_name"].astype(str) == s]
                labels = set(np.unique(np.asarray(load_image(tracked_path_for(_row(ctx, s), ct, ctx.root))))) - {0}
                orig = set(sdf["original_TrackID"].astype(int))
                if ctx.data.get("found_mode"):
                    tc = ctx.data["track_cell"][(s, ct)]
                    assert set(tc) <= orig, f"{s} {ct}: filtering dropped tracked cells {set(tc) - orig}"
                else:
                    n_truth = len(_truth_frame(ctx, ct, 0)[0])
                    assert sdf["TrackID"].nunique() == n_truth, f"{s} {ct}: {sdf['TrackID'].nunique()} filtered tracks"
                assert orig <= {int(x) for x in labels}, f"{s} {ct}: original_TrackID {orig} not in tracked labels"
    return stage


def viewer_stage(ctx):
    """Load the case in the Visualization tab and check the exact layer set."""
    import _live_preview_synth as lps
    from napari.components import ViewerModel

    from behav3d.io.images import load_image
    from behav3d.napari._visualization import VisualizationTab

    lps.qapp()
    nd = lps.NDASH
    for s in ctx.samples[:1]:
        viewer = ViewerModel()
        viz = VisualizationTab(viewer, ctx.loader)
        try:
            viz._on_metadata_loaded(ctx.md)
            viz.sample_combo.setCurrentText(s)
            viz._on_load_dataset()
            lps.pump(50)
            row = _row(ctx, s)
            got = {l.name: l for l in viewer.layers}
            # expected from what the stages produced and checked, not from the metadata under
            # test: a stage that drops a column must fail here, not shrink the expectation
            segmented = sorted(ctx.data.get("segmented", ()))
            tracked_types = ctx.data.get("tracked", set())
            want = {f"{s} {nd} Ch{c}": "Image" for c in range(ctx.synth.img.shape[1])}
            for ct in sorted(set(segmented) | tracked_types):
                if ct in segmented:
                    want[f"{s} {nd} {ct} segments"] = "Labels"
                if ct in tracked_types:
                    assert _tracked_for(ctx, row, ct), f"{ct}: tracked earlier but the metadata lost its tracks path"
                    want[f"{s} {nd} {ct} tracked segments"] = "Labels"
                    want[f"{s} {nd} {ct} tracks"] = "Tracks"
            if ctx.data.get("dead_mask"):
                assert isinstance(row.get("dead_mask_path"), str), "the metadata lost dead_mask_path"
                want[f"{s} {nd} dead mask"] = "Labels"
            assert {n: type(l).__name__ for n, l in got.items()} == want, \
                f"layers {sorted(got)} != {sorted(want)}\nlog:\n{viz.log.toPlainText()}"
            T = ctx.synth.img.shape[0]
            for ct in sorted(set(segmented) | tracked_types):
                if ct in segmented:
                    seg = got[f"{s} {nd} {ct} segments"]
                    assert seg.data.shape[0] == T
                    if ct in tracked_types:
                        assert seg.visible is False, f"{ct} segments should hide once tracked labels exist"
                if ct in tracked_types:
                    tl = got[f"{s} {nd} {ct} tracked segments"]
                    # per-colour layers hide once their merged layer exists; all others show
                    colour_of_merged = ct.endswith("_multicolor") and any(
                        m.endswith("_merged") and ct.startswith(m[: -len("_merged")] + "_") for m in tracked_types)
                    assert tl.visible is (not colour_of_merged), f"{ct} tracked segments visible={tl.visible}"
                    tracks = got[f"{s} {nd} {ct} tracks"]
                    assert tracks.data.shape[1] == 5
                    lab_ids = set(np.unique(np.asarray(load_image(_tracked_for(ctx, row, ct))))) - {0}
                    assert set(tracks.data[:, 0].astype(int)) == {int(x) for x in lab_ids}, \
                        f"{ct}: tracks-layer IDs differ from the tracked labels"
                    if ct not in ctx.data.get("groups", {}):
                        # the Feature Backprojection tab finds the same tracked zarr
                        from types import SimpleNamespace

                        # imported the way the app does (via _analysis; a direct first import
                        # of _feature_backprojection hits a circular import)
                        from behav3d.napari._analysis import FeatureBackprojectionTab
                        got_path = FeatureBackprojectionTab._resolve_tracked_path(
                            SimpleNamespace(metadata_loader=ctx.loader), row, ctx.root, s, ct)
                        assert got_path is not None and Path(got_path) == Path(_tracked(row, ct)), \
                            f"{ct}: Feature Backprojection resolves {got_path}, viewer {_tracked(row, ct)}"
            if f"{s} {nd} dead mask" in got:
                assert got[f"{s} {nd} dead mask"].visible is False
            bad = infra.bad_lines(viz.log.toPlainText())
            assert not bad, f"viewer log reports problems: {bad}"
        finally:
            timer = getattr(viz, "_display_save_timer", None)
            if timer is not None:
                timer.stop()
            viz.close()
            viz.deleteLater()
            lps.pump(10)


def _tracked_for(ctx, row, ct):
    """Tracked zarr of ``ct`` for this row; cell-type groups live outside the metadata."""
    group = ctx.data.get("groups", {}).get(ct)
    if group is not None:
        path = group.get(str(row["sample_name"]), {}).get("image")
        return str(path) if path is not None and Path(path).exists() else None
    return _tracked(row, ct)


def _tracked(row, ct):
    v = row.get(f"{_prefix(ct)}_{ct}_tracks_image_path")
    return v if isinstance(v, str) and Path(v).exists() else None


_rebind_btrack_log_stream = infra.rebind_btrack_log_stream


# ─────────────────────────────────────────────────────────────────────────────
# trackers (tracking matrix: forks of the Pixel Classifier case after "segment")
# ─────────────────────────────────────────────────────────────────────────────
def tracker(kind, ct="tcell", expect="exact", **kw):
    def stage(ctx):
        from behav3d.preprocessing.tracking import (bounded_propagation_tracking, btrack_tracking,
                                                    laptracking, propagation_tracking,
                                                    reporter_propagation_tracking, trackpy_tracking)

        fns = {
            "btrack": btrack_tracking.run_btracking,
            "lap": laptracking.run_laptracking,
            "trackpy": trackpy_tracking.run_trackpy_tracking_generic,
            "propagation": propagation_tracking.run_propagation_tracking,
            "bounded_propagation": bounded_propagation_tracking.run_bounded_propagation_tracking,
            "reporter_propagation": reporter_propagation_tracking.run_reporter_propagation_tracking,
        }
        if kind == "btrack":
            _rebind_btrack_log_stream()
        md = fns[kind](ctx.md, str(ctx.root), ct, **kw)
        ctx.set_md(md)
        cts = e.ORGANOID_TYPES if kw.get("all_organoids") else (ct,)
        for c in cts:
            check_tracks(ctx, c, expect=expect)
        if kw.get("all_organoids"):
            T = ctx.synth.img.shape[0]
            for s in ctx.samples:
                comb = ctx.root / "trackdata" / s / "all_organoids" / f"{s}_all_organoids_tracks.csv"
                assert comb.exists(), f"{s}: no combined all-organoids tracks CSV"
                df = pd.read_csv(comb)
                per_id = df.groupby("TrackID").size()
                assert len(per_id) == len(e.ORGANOID_TYPES) and (per_id == T).all(), \
                    f"{s}: combined organoid tracks {per_id.to_dict()}, expected one per type x {T} frames"
                assert (ctx.root / "images" / s / f"{s}_all_organoids_tracked.zarr").exists(), \
                    f"{s}: no combined all-organoids tracked zarr"
    return stage


# ─────────────────────────────────────────────────────────────────────────────
# the cases
# ─────────────────────────────────────────────────────────────────────────────
CHAINS = {}
MARKS = {}


SMOKE = {}       # case -> stages in the --smoke tier (all others run in --quick / full)


def add(case, make_ctx, stages, marks=(), snapshots=(), allow=(), smoke=()):
    """``smoke``: the stage names of this case that belong to the --smoke tier, or "all"."""
    CHAINS[case] = infra.Chain(case, make_ctx, stages, snapshots=snapshots, allow=allow)
    MARKS[case] = list(marks)
    SMOKE[case] = {n for n, _ in stages} if smoke == "all" else set(smoke)


heavy = pytest.mark.e2e_heavy
SEG = ("segment",)       # --smoke: the segmentation stage checks only
TRK = ("track",)         # --smoke: the tracker stage checks only

FULL = lambda feats_cts=e.CELL_TYPES_MAIN, full=True, filt=("tcell", "orga"), nw=1: [  # noqa: E731
    ("track", track_main),
    ("features", features_stage(feats_cts, full=full, n_workers=nw)),
    ("filter", filter_stage(filt)),
    ("viewer", viewer_stage),
]

# Segmentation matrix ---------------------------------------------------------
# The PC case runs features with 2 workers (one shared spawn pool per sample and cell type,
# checked by _PoolCount); the other cases use 1 worker, because the pool's workers need
# seconds to start. test_e2e_app_chain.py also covers n_workers=2.
add("pc", new_ctx("pc", "pc"), [("segment", seg_pc)] + FULL(nw=2),
    smoke="all", snapshots=("segment", "filter"))

for strat in APOC_STRATEGIES:
    key = {APOC_DIRECT: "direct", APOC_EDT: "edt", APOC_PEAK: "peak_edt", APOC_PROB: "prob"}[strat]
    stages = [("segment", seg_apoc(strat))]
    if strat == APOC_DIRECT:
        stages += FULL(feats_cts=("tcell",), full=False, filt=("tcell",))
    add(f"apoc-{key}", new_ctx(f"apoc-{key}", "apoc"), stages, smoke=SEG)
add("apoc-advanced", new_ctx("apoc-advanced", "apoc"),
    [("segment", seg_apoc(ADVANCED, per_ct={"tcell": APOC_EDT, "orga": APOC_PROB, "orgb": APOC_DIRECT}))],
    smoke=SEG)
add("apoc-shared", new_ctx("apoc-shared", "apoc_shared"),
    [("segment", seg_apoc(APOC_DIRECT, mode="shared"))] + FULL(feats_cts=("tcell",), filt=("tcell",)),
    smoke=SEG)

add("convpaint-gaussian-edt", new_ctx("convpaint-gaussian-edt", "convpaint_gaussian"),
    [("segment", seg_convpaint())] + FULL(feats_cts=("tcell",), full=False, filt=("tcell",)),
    smoke=SEG)
add("convpaint-gaussian-peak_edt", new_ctx("convpaint-gaussian-peak_edt", "convpaint_gaussian"),
    [("segment", seg_convpaint("ConvPaint Mask + Peak EDT/Watershed", expect={"tcell": "all_found"}))],
    smoke=SEG)
add("convpaint-gaussian-prob", new_ctx("convpaint-gaussian-prob", "convpaint_gaussian"),
    [("segment", seg_convpaint("ConvPaint Probability + Watershed"))], smoke=SEG)
add("convpaint-gaussian-advanced", new_ctx("convpaint-gaussian-advanced", "convpaint_gaussian"),
    [("segment", seg_convpaint(ADVANCED, per_ct={"tcell": "ConvPaint Probability + Watershed",
                                                 "orga": "ConvPaint Mask + EDT/Watershed",
                                                 "orgb": "ConvPaint Probability + Watershed"}))],
    smoke=SEG, allow=[r"Unknown convpaint_strategy 'Advanced \(per cell type\)'"])
add("convpaint-gaussian-death", new_ctx("convpaint-gaussian-death", "convpaint_gaussian_death"),
    [("segment", seg_convpaint(dead=True))] + FULL(feats_cts=("tcell",), filt=("tcell",)),
    smoke=SEG)
for key, strat in (("edt", "ConvPaint Mask + EDT/Watershed"), ("prob", "ConvPaint Probability + Watershed")):
    # A one-channel main model in "Single channel" mode returns (1, Y, X) per slice; these cases
    # cover that output path (they failed with "(Z,1,Y,X) into (Z,Y,X)" before the fix). With
    # only the T-cell channel the classifier is weak on this tiny data (the dim cell is often
    # missed), so they check the hand-off (shape, dtype, recorded path, objects found), not
    # the exact cell count; the multi-channel cases above pin the counts.
    add(f"convpaint-gaussian-single-{key}",
        new_ctx(f"convpaint-gaussian-single-{key}", "convpaint_gaussian_single"),
        [("segment", seg_convpaint(strat, cell_types=("tcell",), main_mode="single",
                                   expect={"tcell": "handoff"}))], smoke=SEG)
add("convpaint-dino", new_ctx("convpaint-dino", "convpaint_dino"),
    [("segment", seg_convpaint())] + FULL(feats_cts=("tcell",), full=False, filt=("tcell",)),
    marks=[heavy])

add("import-segmentation", new_ctx("import-segmentation", "import"),
    [("segment", seg_import)] + FULL(feats_cts=("tcell",), full=False, filt=("tcell",)),
    smoke=SEG)

# Tracking matrix -------------------------------------------------------------
TRACK_FULL = [("features", features_stage(("tcell",), full=False)), ("filter", filter_stage(("tcell",))),
              ("viewer", viewer_stage)]
ORG_FULL = [("features", features_stage(("orga",), full=False)), ("filter", filter_stage(("orga",))),
            ("viewer", viewer_stage)]


def add_tracker(name, stage, rest=(), smoke=TRK, order=None):
    m = [pytest.mark.e2e_order(order)] if order else []
    add(f"track-{name}", fork_ctx(f"track-{name}", "pc", "segment"), [("track", stage)] + list(rest),
        marks=m, smoke=smoke)


add_tracker("lap", tracker("lap"), TRACK_FULL, smoke="all")
add_tracker("lap-merge_split", tracker("lap", merging_cost_cutoff=15 ** 2, splitting_cost_cutoff=15 ** 2),
            TRACK_FULL)
add_tracker("trackpy", tracker("trackpy"), TRACK_FULL)
add_tracker("bounded_propagation", tracker("bounded_propagation"), TRACK_FULL)
add_tracker("propagation-orga", tracker("propagation", ct="orga"), ORG_FULL)
add_tracker("propagation-all_organoids", tracker("propagation", ct="orga", all_organoids=True),
            ORG_FULL)
add_tracker("reporter_propagation-orga", tracker("reporter_propagation", ct="orga", segment_size_min=15),
            ORG_FULL)
add("track-filter-split-short", fork_ctx("track-filter-split-short", "pc", "filter"),
    [("filter", filter_split_short)], smoke=("filter",))
add("track-import", fork_ctx("track-import", "pc", "segment"),
    [("track", track_import)] + TRACK_FULL, smoke=TRK)
add_tracker("btrack-tcell_tuned", tracker("btrack", config_preset="tcell_tuned"), TRACK_FULL, order=3)
for preset in ("tcell_full_optimum", "tcell_dense", "tcell_long_interval",
               "tcell_noisy_segmentation", "cell", "particle"):
    add_tracker(f"btrack-{preset}", tracker("btrack", config_preset=preset), order=3)
add_tracker("btrack-divisions", tracker("btrack", config_preset="tcell_tuned", allow_divisions=True), order=3)


# Cellpose, Cellpose-SAM (pretrained, heavy) and Otsu ----------------------------
add("cellpose-v3-tcell", new_ctx("cellpose-v3-tcell", "cellpose"),
    # diameter 20, not the true 14 px: on textureless blurred spheres the bundled model splits
    # cells at 14 and finds all three, exactly, at 20 (measured with this generator and seed)
    [("segment", seg_cellpose("tcell", "cellpose_tcells__channel0-tcell", 20, "exact")),
     ("track", tracker("lap"))] + TRACK_FULL,
    marks=[heavy])
add("cellpose-v3-organoid", new_ctx("cellpose-v3-organoid", "cellpose"),
    [("segment", seg_cellpose("orga", "cellpose_organoids__channel0-organoid", 16, "exact"))],
    marks=[heavy])
add("cellpose-sam-cpsam-3d", new_ctx("cellpose-sam-cpsam-3d", "cpsam_3d"),
    [("segment", seg_cpsam("cpsam")), ("track", tracker("lap", expect="found"))] + TRACK_FULL,
    marks=[heavy])
add("cellpose-sam-cpsam-2d", new_ctx("cellpose-sam-cpsam-2d", "cpsam_2d_t2"),
    [("segment", seg_cpsam("cpsam", {"do_3D": False, "stitch_threshold": 0.25}, expect=("count", 3))),
     ("track", tracker("lap", expect="found"))] + TRACK_FULL,
    marks=[heavy])
add("cellpose-sam-cpsam_v2-2d", new_ctx("cellpose-sam-cpsam_v2-2d", "cpsam_2d"),
    [("segment", seg_cpsam("cpsam_v2", {"do_3D": False, "stitch_threshold": 0.25}, expect=("count", 3)))],
    marks=[heavy])
add("otsu", fork_ctx("otsu", "pc", "segment"),
    [("segment", seg_otsu), ("track", track_main),
     ("features", features_stage(("tcell",), full=True)), ("viewer", viewer_stage)],
    smoke=SEG)


# Multicolor ---------------------------------------------------------------------
MERGED = f"{e.MC_BASE}_merged"
add("multicolor", new_ctx("multicolor", "multicolor"),
    [("segment", seg_multicolor), ("track", track_multicolor),
     ("features", features_stage((MERGED,), full=False)), ("filter", filter_stage((MERGED,))),
     ("viewer", viewer_stage)],
    smoke=SEG)

# Analyses: each on its own fork of the PC case after filtering --------------------
def add_analysis(name, stage, rest=()):
    add(f"analysis-{name}", fork_ctx(f"analysis-{name}", "pc", "filter"),
        [("analysis", stage)] + list(rest))


add_analysis("feature_backprojection", analysis_feature_backprojection)
add_analysis("hmm", analysis_hmm, [("state_backprojection", analysis_state_backprojection)])
add("analysis-group", fork_ctx("analysis-group", "pc", "filter"),
    [("filter", filter_stage(("orgb",))), ("analysis", analysis_group), ("viewer", viewer_stage)])
add_analysis("active_killing", analysis_active_killing)
add_analysis("death_dynamics", analysis_death_dynamics, [("results_catalog", analysis_results_catalog)])
add_analysis("edit_roundtrip", analysis_edit_roundtrip,
             [("features", features_after_edit), ("filter", filter_after_edit), ("viewer", viewer_stage)])


# ─────────────────────────────────────────────────────────────────────────────
# coverage registry: every method the app offers maps to cases here or a NOT_TESTED reason
# ─────────────────────────────────────────────────────────────────────────────
APOC_CASES = {APOC_DIRECT: ["apoc-direct", "apoc-shared"], APOC_EDT: ["apoc-edt"],
              APOC_PEAK: ["apoc-peak_edt"], APOC_PROB: ["apoc-prob"], ADVANCED: ["apoc-advanced"]}
STEP_NT_TRAJ = "State Trajectory tab (bouts basis, leiden clustering, train/apply track model)"
COVERAGE = {
    "pipeline step": {
        "train": "training through the app widgets",
        "segment": ["pc"],
        "cellpose_segment": ["cellpose-v3-tcell"],
        "cellpose_sam_segment": ["cellpose-sam-cpsam-2d"],
        "dead_mask": ["otsu"],
        "apoc_segment": ["apoc-direct"],
        "convpaint_segment": ["convpaint-gaussian-edt", "convpaint-gaussian-death",
                              "convpaint-gaussian-single-edt"],
        "track": ["track-lap"],
        "feature_extract": ["pc"],
        "active_killing": ["analysis-active_killing"],
        "filter": ["pc"],
        "death_dynamics": ["analysis-death_dynamics"],
        "multi_org_death": "combined (multi-organoid) death and interaction analyses",
        "interaction": "interaction and invasiveness analyses",
        "multi_org_interaction": "combined (multi-organoid) death and interaction analyses",
        "invasiveness": "interaction and invasiveness analyses",
        "sc_state_cluster": ["analysis-hmm"],
        "sc_apply_hmm": ["analysis-hmm"],
        "sc_track_cluster": STEP_NT_TRAJ,
        "sc_train_track": STEP_NT_TRAJ,
        "sc_apply_track": STEP_NT_TRAJ,
        "report": "single-cell reports (composition, transitions, heatmaps, comparisons, contact/killing)",
        "death_rerun": "death rerun (re-threshold the dead mask on existing features)",
        "killing_gifs": "killing GIF export",
        "external": "external-tool steps",
    },
    "segmentation page": {
        "pixel_classifier_page": ["pc"],
        "apoc_page": ["apoc-direct", "apoc-shared"],
        # the default case trains a death model too; -death checks its dead mask; -single is
        # the single-channel training mode
        "convpaint_page": ["convpaint-gaussian-edt", "convpaint-gaussian-death",
                           "convpaint-gaussian-single-edt", "convpaint-gaussian-single-prob"],
        "cellpose_page": ["cellpose-v3-tcell", "cellpose-v3-organoid"],
        "cellpose_sam_page": ["cellpose-sam-cpsam-2d", "cellpose-sam-cpsam-3d", "cellpose-sam-cpsam_v2-2d"],
        None: ["import-segmentation"],
        "otsu dead mask": ["otsu"],
        "multicolor cleanup": ["multicolor"],
    },
    "tracking method": {
        "btrack": ["track-btrack-tcell_tuned"], "propagation": ["track-propagation-orga", "track-propagation-all_organoids"],
        "bounded_propagation": ["track-bounded_propagation"], "reporter_propagation": ["track-reporter_propagation-orga"],
        "trackpy": ["track-trackpy"], "lap": ["track-lap", "track-lap-merge_split"], "import": ["track-import"],
        "multicolor merge": ["multicolor"],
    },
    "convpaint strategy": {
        "ConvPaint Mask + EDT/Watershed": ["convpaint-gaussian-edt"],
        "ConvPaint Mask + Peak EDT/Watershed": ["convpaint-gaussian-peak_edt"],
        "ConvPaint Probability + Watershed": ["convpaint-gaussian-prob"],
        ADVANCED: ["convpaint-gaussian-advanced"],
    },
    "convpaint feature extractor": {
        "gaussian": ["convpaint-gaussian-edt"], "dino": ["convpaint-dino"],
        "vgg": "convpaint fe vgg (UI default)", "vgg-m": "convpaint fe vgg-m", "vgg-l": "convpaint fe vgg-l",
        "dino-jafar": "convpaint fe dino-jafar", "cellpose": "convpaint fe cellpose", "ilastik": "convpaint fe ilastik",
    },
    "apoc strategy": APOC_CASES,
    "cellpose-sam model": {"cpsam": ["cellpose-sam-cpsam-2d", "cellpose-sam-cpsam-3d"],
                           "cpsam_v2": ["cellpose-sam-cpsam_v2-2d"]},
}


def _app_registries():
    """What the app offers, read from the app's own tables."""
    from behav3d.napari._queue import ProcessingQueuePanel
    from behav3d.napari._queue_steps import StepType
    from behav3d.napari._tracking import _METHOD_ORDER
    from behav3d.preprocessing.segmentation import convpaint_segment as cps
    from behav3d.preprocessing.segmentation.apoc_train import APOCTrainingWidget
    from behav3d.preprocessing.segmentation.convpaint_train import ConvPaintTrainingWidget
    from behav3d.preprocessing.segmentation.apoc_header import STRATEGY_POST_KEYS
    from behav3d.preprocessing.segmentation.cellpose_sam_prediction import CPSAM_MODELS
    from behav3d.preprocessing.segmentation.convpaint_train import CONVPAINT_FE_OPTIONS
    from behav3d.preprocessing.tracking.btrack_config import list_presets

    return {
        "segmentation page": [page for _, page in ProcessingQueuePanel._SEG_METHOD_MAP]
                             + ["otsu dead mask", "multicolor cleanup"],
        "tracking method": list(_METHOD_ORDER) + ["multicolor merge"],
        "convpaint strategy": [cps.STRATEGY_EDT, cps.STRATEGY_PEAK_EDT, cps.STRATEGY_PROB,
                               ConvPaintTrainingWidget.ADVANCED_STRATEGY],
        "convpaint feature extractor": [key for _, key in CONVPAINT_FE_OPTIONS],
        "apoc strategy": list(STRATEGY_POST_KEYS) + [APOCTrainingWidget.ADVANCED_STRATEGY],
        # every pipeline step the app can run (queue / Analysis tab), incl. the analyses
        "pipeline step": [st.value for st in StepType],
        "cellpose-sam model": list(CPSAM_MODELS),
        "btrack preset": [key for key, *_ in list_presets()],
    }


@pytest.mark.e2e_smoke
@pytest.mark.e2e_order(1)
def test_every_method_has_a_case():
    """A method added to the app (a tracker, preset, strategy, backend, model) fails here until
    it gets an e2e case or a NOT_TESTED reason."""
    reg = _app_registries()
    coverage = dict(COVERAGE)
    coverage["btrack preset"] = {k: [f"track-btrack-{k}"] for k in reg["btrack preset"]}
    problems = []
    for kind, offered in reg.items():
        table = coverage.get(kind, {})
        for item in offered:
            if item not in table:
                problems.append(f"{kind} {item!r}: no e2e case and no NOT_TESTED reason")
                continue
            target = table[item]
            if isinstance(target, str):
                if target not in infra.NOT_TESTED:
                    problems.append(f"{kind} {item!r}: NOT_TESTED has no entry {target!r}")
            else:
                missing = [c for c in target if c not in CHAINS]
                if missing:
                    problems.append(f"{kind} {item!r}: cases {missing} do not exist")
        for item in set(table) - set(offered):
            problems.append(f"{kind} {item!r}: listed here but the app no longer offers it")
    assert not problems, "\n".join(problems)


_OMP_CLASH = {
    # the PC page module imports scikit-learn; then the app's Cellpose v3 model load
    "sklearn-then-cellpose": """
import sys
import numpy as np
import behav3d.preprocessing.segmentation.napari_pixelclassifier
import torch
from cellpose import models
m = models.CellposeModel(pretrained_model=sys.argv[1], gpu=False, device=torch.device("cpu"))
m.eval(np.random.default_rng(0).random((2, 18, 64, 64), dtype=np.float32),
       channel_axis=0, z_axis=1, do_3D=True, diameter=20)
print("child ok")
""",
    # torch loaded (ConvPaint / Cellpose), then the HMM fit of the State tab (KMeans inside)
    "torch-then-hmm": """
import numpy as np
import torch
from hmmlearn.hmm import GaussianHMM
from behav3d.analysis.behavior.state.hmm import _fit_hmm_model   # the app's fit (KMeans init)
X = np.random.default_rng(0).random((2000, 2))
_fit_hmm_model(GaussianHMM(n_components=2, n_iter=5, random_state=0), X, [500] * 4)
print("child ok")
""",
}


OPENMP_CHECK = Path(__file__).resolve().parents[1] / "installation" / "openmp_check.py"
# the installer's own check (installation/openmp_check.py), run with this Python
_OMP_CHECK_MODES = {"check-clash": "--clash", "check-single-runtime": "--single-runtime"}


def _run_child(tmp_path, name, omp_threads):
    import subprocess
    import sys
    if name in _OMP_CHECK_MODES:
        argv = [sys.executable, str(OPENMP_CHECK), _OMP_CHECK_MODES[name]]
    else:
        script = tmp_path / f"{name}.py"
        script.write_text(_OMP_CLASH[name])
        argv = [sys.executable, str(script), str(CP_MODELS / "cellpose_tcells__channel0-tcell")]
    # conftest sets OMP_NUM_THREADS=1; the runtime overrides must not hide the clash either
    env = {k: v for k, v in os.environ.items()
           if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "KMP_DUPLICATE_LIB_OK")}
    if omp_threads:
        env["OMP_NUM_THREADS"] = str(omp_threads)
    env["QT_QPA_PLATFORM"] = "offscreen"
    # fixed argv, no shell; the offline proxy env set by the e2e fixture is inherited
    try:
        proc = subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True, timeout=240, env=env)
    except subprocess.TimeoutExpired:
        return "hang", ""
    ok = proc.returncode == 0 and (name in _OMP_CHECK_MODES or "child ok" in proc.stdout)
    return ("ok" if ok else proc.returncode), f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"


@heavy
@pytest.mark.e2e_order(2)
@pytest.mark.parametrize("name", sorted(_OMP_CLASH) + sorted(_OMP_CHECK_MODES))
def test_openmp_runtime_clash(tmp_path, name):
    """The app runs scikit-learn (PC, APOC, HMM) and torch (ConvPaint, Cellpose v3) in the napari
    process. With two OpenMP runtimes loaded (pip torch bundles its own), using one after the
    other crashes or hangs; the installer puts torch from conda-forge on macOS/Linux so there is
    one. Child processes, because a crash ends the process. The app-path scripts have a control
    (OMP_NUM_THREADS=1 must work), so a failure points at the runtimes, not at the script. The
    installer's own check (installation/openmp_check.py) runs too: a crash test plus "exactly
    one OpenMP library after importing scikit-learn and torch"."""
    import signal
    import sys
    if name in _OMP_CLASH and not (CP_MODELS / "cellpose_tcells__channel0-tcell").exists():
        infra.e2e_unavailable("cellpose v3", "bundled tcell model missing")
    if name not in _OMP_CHECK_MODES or name == "check-clash":
        control, out = _run_child(tmp_path, name, omp_threads=1)
        assert control == "ok", f"control run (OMP_NUM_THREADS=1) failed: {control}\n{out}"
    result, out = _run_child(tmp_path, name, omp_threads=None)
    if result != "ok" and sys.platform == "win32":
        pytest.xfail("Windows keeps the pip torch wheel (unchanged by the installer); not fixed there")
    what = {"hang": "hangs", -signal.SIGSEGV: "segfaults"}.get(result, f"exits {result}")
    assert result == "ok", (f"{name} {what} with more than one OpenMP thread: this environment loads "
                            f"two OpenMP runtimes. Update it: python installation/install_behav3d.py "
                            f"--update (moves torch to conda-forge).\n{out}")


# ─────────────────────────────────────────────────────────────────────────────
# the tests
# ─────────────────────────────────────────────────────────────────────────────
def _params():
    out = []
    for case, chain in CHAINS.items():
        for stage in chain.names():
            marks = MARKS[case] + ([pytest.mark.e2e_smoke] if stage in SMOKE[case] else [])
            out.append(pytest.param(case, stage, id=f"{case}::{stage}", marks=marks))
    return out


@pytest.mark.e2e_smoke
@pytest.mark.e2e_order(1)
def test_e2e_in_sync(request):
    """Strict code <-> test sync: any edit to a file the e2e tests execute fails here until the
    named test part is reviewed/updated and ``test/run_tests.sh --update-manifest`` is run."""
    if request.config.getoption("--update-manifest"):
        pytest.skip("manifest is rewritten at the end of this run")
    problems = infra.manifest_problems()
    assert not problems, "the e2e tests may be out of date with the code:\n  " + "\n  ".join(problems) + \
        "\nReview/update those test parts, then run: test/run_tests.sh --update-manifest"


@pytest.mark.parametrize("case,stage", _params())
def test_stage(case, stage, capfd):
    CURRENT["capfd"] = capfd
    try:
        CHAINS[case].result(stage, capfd=capfd)
    finally:
        CURRENT["capfd"] = None
        check_frozen(f"{case}::{stage}")
