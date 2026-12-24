"""One shared APOC classifier for all cell types (``classifier_mode="shared"``).

Synthetic spheres only. Label handling, headers and fingerprints run
anywhere; batch segmentation needs an OpenCL device and compares each cell
type's outputs against APOC run for that class alone.
"""
import shutil
import types
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_apoc_features import _assert_no_save_warnings, _load_training_metadata  # noqa: E402
from _apoc_synth import (  # noqa: E402
    fit_classifier,
    opencl_available,
    read_outputs,
    segmentation_project,
    sphere_stack,
)

from behav3d.preprocessing.segmentation.apoc_header import (  # noqa: E402
    read_header,
    read_postprocessing,
    segment_types,
    shared_settings_values,
    write_header,
    write_settings_if_changed,
)
from behav3d.preprocessing.segmentation.apoc_train import (  # noqa: E402
    _shared_label_map,
    _shared_label_problem,
    merge_labels_into_shared,
)

needs_gpu = pytest.mark.skipif(not opencl_available(), reason="no OpenCL device for APOC")
DIRECT = "APOC (Direct Instance Segmentation)"
EDT = "APOC Mask + EDT/Watershed Resegmentation"
PROB = "APOC Probability Map + Watershed"


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_copy_labels_priority_background_and_existing_paint():
    tcell = np.array([[2, 2, 1, 0, 0, 1]])
    organoid = np.array([[2, 1, 2, 2, 0, 0]])
    shared = np.array([[0, 0, 0, 1, 0, 0]])  # one voxel already painted
    label_of = {"organoid": 2, "tcell": 3}

    out, stats = merge_labels_into_shared(shared, {"tcell": tcell, "organoid": organoid},
                                          ["tcell", "organoid"], label_of)
    # voxel 0: both foreground → tcell (higher); 1: tcell fg beats organoid bg;
    # 2: organoid fg beats tcell bg; 3: kept; 4: nothing painted; 5: background
    assert out.tolist() == [[3, 3, 2, 1, 0, 1]]
    assert stats == {"copied": 4, "conflicts": 1, "kept": 1}

    out2, _ = merge_labels_into_shared(shared, {"tcell": tcell, "organoid": organoid},
                                       ["organoid", "tcell"], label_of)
    assert out2.tolist() == [[2, 3, 2, 1, 0, 1]]  # the overlap now goes to organoid
    assert shared.tolist() == [[0, 0, 0, 1, 0, 0]]  # input untouched


def test_shared_labels_must_paint_background_and_every_type():
    label_map = _shared_label_map(["organoid", "tcell"])
    assert label_map["celltype_to_label"] == {"organoid": 2, "tcell": 3}
    assert _shared_label_problem(np.array([1, 2, 3, 0]), label_map) is None
    assert "tcell" in _shared_label_problem(np.array([1, 2, 0]), label_map)
    assert "background" in _shared_label_problem(np.array([2, 3]), label_map)
    assert "4" in _shared_label_problem(np.array([1, 2, 3, 4]), label_map)


def test_labels_sidecar_wins_and_falls_back_to_the_model_map(tmp_path):
    from behav3d.preprocessing.segmentation.convpaint_label_map import (
        build_label_map,
        save_label_map,
        saved_user_labels_map,
        unified_label_map_path,
        unified_user_labels_map_path,
    )

    assert saved_user_labels_map(tmp_path) is None
    save_label_map(unified_label_map_path(tmp_path), build_label_map(["a", "b"]))
    assert saved_user_labels_map(tmp_path)["cell_type_order"] == ["a", "b"]  # old experiments
    save_label_map(unified_user_labels_map_path(tmp_path), build_label_map(["a", "b", "c"]))
    assert saved_user_labels_map(tmp_path)["cell_type_order"] == ["a", "b", "c"]


def test_restore_unified_labels_checks_numbering(tmp_path):
    from behav3d.io.images import save_as_zarr
    from behav3d.napari._training_data import restore_unified_labels
    from behav3d.preprocessing.segmentation.convpaint_label_map import (
        build_label_map,
        save_label_map,
        unified_user_labels_map_path,
        unified_user_labels_path,
    )

    labels = np.zeros((2, 3, 4, 4), np.int16)
    labels[0, 0, 0, 0] = 3
    save_as_zarr(labels, unified_user_labels_path(tmp_path))
    save_label_map(unified_user_labels_map_path(tmp_path), build_label_map(["a", "b"]))
    logs = []
    assert np.array_equal(restore_unified_labels(tmp_path, ["a", "b"], labels.shape, logs.append), labels)
    assert not restore_unified_labels(tmp_path, ["b", "a"], labels.shape, logs.append).any()
    assert not restore_unified_labels(tmp_path, ["a", "b"], (1, 3, 4, 4), logs.append).any()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

def _fake_cl(path):
    path.write_text("/*\nOpenCL RandomForestClassifier\nfeature_specification = original\n*/\n"
                    "__kernel void predict () {}\n")
    return path


def test_shared_header_lists_types_in_label_order_and_merges_settings(tmp_path):
    cl = _fake_cl(tmp_path / "PixelClassifier_Shared.cl")
    write_header(cl, shared_settings_values([
        ("organoid", PROB, {"prob_mask_threshold": 0.5, "prob_seed_threshold": 0.8,
                            "opening_nr_pixels": 0, "segment_size_min": 10}),
        ("tcell", DIRECT, {}),
    ]))
    assert segment_types(cl) == ["organoid", "tcell"]
    assert read_postprocessing(cl, "organoid")["prob_mask_threshold"] == 0.5
    assert read_postprocessing(cl, "tcell") == {"strategy": DIRECT}

    # Saving one cell type's settings keeps the other's and the type list.
    assert write_settings_if_changed(cl, "tcell", EDT, {"edt_threshold": 2.0, "fill_holes": True,
                                                       "opening_nr_pixels": 1, "segment_size_min": 5})
    assert segment_types(cl) == ["organoid", "tcell"]
    assert read_postprocessing(cl, "organoid")["prob_mask_threshold"] == 0.5
    assert read_postprocessing(cl, "tcell")["edt_threshold"] == 2.0
    assert not write_settings_if_changed(cl, "nk", DIRECT, {})  # not in this classifier
    assert read_header(cl)["feature_specification"] == "original"


def test_separate_mode_fingerprints_are_unchanged():
    """Cell types with their own classifier keep exactly the fingerprints they had."""
    from behav3d.preprocessing.segmentation.apoc_segment import _mask_fingerprint
    from behav3d.preprocessing.segmentation.segment_journal import params_fingerprint

    old = params_fingerprint({
        "engine": "apoc", "stage": "mask", "classifier": None, "channels": [0, 1],
        "prob_mask_threshold": 0.5, "opening_nr_pixels": 0, "fill_holes": True,
    })
    assert _mask_fingerprint({}, "tcell", object(), [0, 1]) == old
    assert _mask_fingerprint({}, "tcell", object(), [0, 1], shared_class=3) != old
    assert _mask_fingerprint({}, "tcell", object(), [0, 1], 3) != _mask_fingerprint({}, "tcell", object(), [0, 1], 2)


def test_name_scan_never_picks_the_shared_classifier(tmp_path):
    from behav3d.preprocessing.segmentation.apoc_segment import _load_classifier

    _fake_cl(tmp_path / "PixelClassifier_Shared.cl")
    assert _load_classifier(tmp_path, "share") is None


# ---------------------------------------------------------------------------
# GPU: batch segmentation with a shared classifier
# ---------------------------------------------------------------------------

SPEC = "original gaussian_blur=1 difference_of_gaussian=5 sobel_of_gaussian_blur=2"
CHANNELS = [0, 1, 2]
TYPES = ["organoid", "tcell"]  # metadata order → labels 2, 3


@pytest.fixture(scope="module")
def shared_project(tmp_path_factory):
    if not opencl_available():
        pytest.skip("no OpenCL device for APOC")
    from apoc import PixelClassifier

    from behav3d.preprocessing.segmentation.apoc_features import FeatureCache

    root = tmp_path_factory.mktemp("apoc_shared")
    img, small, large = sphere_stack(3, (12, 48, 48), seed=11)
    rng = np.random.default_rng(2)
    X_parts, y_parts = [], []
    for t in (0, 1):
        r = rng.random(small[t].shape)
        lab = np.zeros(small[t].shape, np.uint8)
        lab[(~small[t] & ~large[t]) & (r < 0.03)] = 1
        lab[large[t] & (r < 0.1)] = 2   # organoid
        lab[small[t] & (r < 0.3)] = 3   # tcell
        feats = FeatureCache({c: img[t, c] for c in CHANNELS}).features_for(CHANNELS, SPEC)
        X, y = PixelClassifier._to_np(None, [np.asarray(f) for f in feats], lab)
        X_parts.append(X)
        y_parts.append(y)
    pc = root / "base" / "images" / "PixelClassification"
    pc.mkdir(parents=True)
    path = pc / "PixelClassifier_Shared.cl"
    fit_classifier(path, np.concatenate(X_parts), np.concatenate(y_parts), 3, SPEC,
                   [f"Channel {c}" for c in CHANNELS], max_depth=5, num_ensembles=30)
    write_header(path, shared_settings_values([(ct, DIRECT, {}) for ct in TYPES]))
    return root, img, path


def _run(root, img, name, **kw):
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    out = root / name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(root / "base", out)
    md = segmentation_project(out, img, with_dead=False)
    run_apoc_segmentation(out, md, "", classifier_mode="shared", **kw)
    return out


def _reference(path, img, t, k, prob=False):
    """APOC for class ``k`` alone, from the image (no sharing, no one-pass program)."""
    import apoc

    from behav3d.preprocessing.segmentation.apoc_segment import _get_probability_classifier

    clf = apoc.ObjectSegmenter(opencl_filename=str(path))
    image = [img[t, c] for c in CHANNELS]
    if prob:
        return np.asarray(_get_probability_classifier(clf, k).predict(image=image))
    clf.positive_class_identifier_from_file = k
    return np.asarray(clf.predict(image=image))


@needs_gpu
def test_shared_direct_equals_each_class_alone(shared_project):
    root, img, path = shared_project
    out = _run(root, img, "direct", per_ct_strategies={ct: DIRECT for ct in TYPES})
    outs = read_outputs(out)
    for k, ct in enumerate(TYPES, start=2):
        segs = outs[f"s1_{ct}_segments.zarr"]
        masks = outs[f"s1_{ct}_mask.zarr"]
        for t in range(img.shape[0]):
            ref = _reference(path, img, t, k).astype(np.uint16)
            assert np.array_equal(segs[t], ref), (ct, t)
            assert np.array_equal(masks[t], (ref > 0).astype(np.uint16)), (ct, t)
        assert segs.max() > 0, ct


@needs_gpu
@pytest.mark.parametrize("strategy", [EDT, PROB])
def test_shared_masks_equal_each_class_alone(shared_project, strategy):
    root, img, path = shared_project
    cfg = {f"apoc_{ct}_{key}": value for ct in TYPES for key, value in {
        "prob_mask_threshold": 0.5, "prob_seed_threshold": 0.8, "opening_nr_pixels": 0,
        "segment_size_min": 1, "edt_threshold": 1.0, "fill_holes": True}.items()}
    out = _run(root, img, f"masks_{strategy[:9]}", apoc_config=cfg,
               per_ct_strategies={"organoid": strategy, "tcell": DIRECT})
    outs = read_outputs(out)
    for t in range(img.shape[0]):
        if strategy == PROB:
            ref_mask = (_reference(path, img, t, 2, prob=True) > 0.5).astype(np.uint16)
        else:
            ref_mask = (_reference(path, img, t, 2) > 0).astype(np.uint16)
        assert np.array_equal(outs["s1_organoid_mask.zarr"][t], ref_mask), t
        ref_t = _reference(path, img, t, 3).astype(np.uint16)
        assert np.array_equal(outs["s1_tcell_segments.zarr"][t], ref_t), t


@needs_gpu
def test_shared_runs_the_forest_once_per_timepoint(shared_project, monkeypatch):
    from behav3d.preprocessing.segmentation import apoc_forest

    root, img, _path = shared_project
    passes = []
    real = apoc_forest.ForestRunner.run
    monkeypatch.setattr(apoc_forest.ForestRunner, "run", lambda self, f: passes.append(
        tuple(self.prob_classes)) or real(self, f))
    _run(root, img, "once", per_ct_strategies={"organoid": PROB, "tcell": DIRECT})
    assert passes == [(2,)] * img.shape[0]  # one pass per timepoint, with organoid's probability


@needs_gpu
def test_shared_errors_name_the_problem(shared_project, tmp_path):
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    root, img, path = shared_project
    out = _run(root, img, "missing", per_ct_strategies={ct: DIRECT for ct in TYPES})
    cl = out / "images" / "PixelClassification" / "PixelClassifier_Shared.cl"
    md = segmentation_project(out, img, with_dead=False)

    write_header(cl, {"segment_types": "organoid|nk"})  # tcell not in it
    with pytest.raises(FileNotFoundError, match="not in the shared"):
        run_apoc_segmentation(out, md, "", classifier_mode="shared", only_cell_types=["tcell"],
                              overwrite_existing=True)
    write_header(cl, {"segment_types": "organoid"})  # 1 type, 2 classes
    with pytest.raises(ValueError, match="retrain the shared classifier"):
        run_apoc_segmentation(out, md, "", classifier_mode="shared", overwrite_existing=True)


@needs_gpu
def test_rerun_with_nothing_changed_runs_no_forest_pass(shared_project, monkeypatch):
    from behav3d.preprocessing.segmentation import apoc_forest
    from behav3d.preprocessing.segmentation.apoc_segment import run_apoc_segmentation

    root, img, _path = shared_project
    strategies = {"organoid": PROB, "tcell": DIRECT}
    out = _run(root, img, "resume", per_ct_strategies=strategies, only_cell_types=["tcell"])
    assert "s1_organoid_segments.zarr" not in read_outputs(out)

    passes = []
    real = apoc_forest.ForestRunner.run
    monkeypatch.setattr(apoc_forest.ForestRunner, "run", lambda self, f: passes.append(
        tuple(self.prob_classes)) or real(self, f))
    md = segmentation_project(out, img, with_dead=False)
    run_apoc_segmentation(out, md, "", classifier_mode="shared", per_ct_strategies=strategies)
    assert passes == [(2,)] * img.shape[0]  # T cells were done: one pass each for the organoids
    outs = read_outputs(out)
    assert outs["s1_organoid_segments.zarr"].max() > 0

    passes.clear()
    run_apoc_segmentation(out, md, "", classifier_mode="shared", per_ct_strategies=strategies)
    assert passes == []
    after = read_outputs(out)
    for name in outs:
        assert np.array_equal(outs[name], after[name]), name


# ---------------------------------------------------------------------------
# GPU: training the shared classifier (headless harness, real APOC)
# ---------------------------------------------------------------------------

def _shared_harness(tmp_path, img, small, large, paint=("tcell", "organoid"), answer="changed"):
    from test_apoc_features import _harness, _Tab

    h = _harness(tmp_path, img, small, large, answer=answer)
    h._classifier_mode = "shared"
    h.label_map = _shared_label_map(h.all_cell_types)  # tcell = 2, organoid = 3
    h.tabs["shared"] = _Tab(["Channel 0", "Channel 1", "Channel 2"], "original gaussian_blur=1 sobel_of_gaussian_blur=2")
    per_type = {ct: h.viewer.layers[f"User Provided Labels ({ct.capitalize()})"].data for ct in paint}
    shared, _ = merge_labels_into_shared(np.zeros(img[:, 0].shape, np.int16), per_type, list(paint),
                                         h.label_map["celltype_to_label"])
    h.viewer.layers["User Provided Labels"] = types.SimpleNamespace(data=shared)
    return h


@pytest.fixture(scope="module")
def harness_data():
    if not opencl_available():
        pytest.skip("no OpenCL device for APOC")
    return sphere_stack(4, (8, 32, 32), seed=21)


@needs_gpu
def test_shared_training_writes_one_classifier_and_previews_every_type(tmp_path, harness_data):
    from behav3d.preprocessing.segmentation.apoc_forest import n_classes_of

    h = _shared_harness(tmp_path, *harness_data)
    h._run_training_bg(["shared"])
    cl = h.pixel_class_outdir / "PixelClassifier_Shared.cl"
    assert h.training_finished.calls == [(["shared"], ["shared"])]
    assert segment_types(cl) == ["tcell", "organoid"] and n_classes_of(cl) == 3
    assert read_postprocessing(cl, "organoid") == {"strategy": DIRECT}
    assert len(read_header(cl)["training_signature"]) == 32
    assert sorted(h.previews) == ["organoid", "tcell"]  # one pass, both cell types
    assert not list(h.pixel_class_outdir.glob("PixelClassifier_[Tt]cell.cl"))
    _assert_no_save_warnings(h)
    meta = _load_training_metadata(h.pixel_class_outdir)
    assert meta["classifier_mode"] == "shared" and meta["shared_segment_types"] == ["tcell", "organoid"]
    assert set(meta["training_data"]["shared"]["per_class"]) == {"tcell", "organoid"}

    before = cl.read_bytes()
    h._run_training_bg(["shared"])
    assert h.asked == [(["shared"], True)] and cl.read_bytes() == before


@needs_gpu
def test_shared_training_refuses_an_unpainted_cell_type(tmp_path, harness_data):
    h = _shared_harness(tmp_path, *harness_data, paint=("tcell",))
    h._run_training_bg(["shared"])
    assert not (h.pixel_class_outdir / "PixelClassifier_Shared.cl").exists()
    assert any("organoid" in m and "not trained" in m for m in h.logs), h.logs


def test_imported_shared_labels_follow_cell_type_names():
    from behav3d.preprocessing.segmentation.apoc_train import remap_shared_labels

    X = np.arange(10).reshape(5, 2)
    y = np.array([1, 2, 3, 4, 2])  # source: 2 = tcell, 3 = organoid, 4 = nk
    X2, y2, dropped = remap_shared_labels(
        X, y, ["tcell", "organoid", "nk"], {"tcell": "tcell", "organoid": "organoid", "nk": None},
        {"organoid": 2, "tcell": 3},
    )
    assert y2.tolist() == [1, 3, 2, 3] and dropped == 1
    assert X2.tolist() == [[0, 1], [2, 3], [4, 5], [8, 9]]


def test_shared_label_layer_is_not_styled_as_a_binary_layer(tmp_path, monkeypatch):
    """The APOC page caps "user_labels" layers at label 2; the shared layer needs 3, 4, …"""
    from behav3d.napari import _training_data
    from behav3d.preprocessing.segmentation import apoc_train

    pc = tmp_path / "images" / "PixelClassification"
    pc.mkdir(parents=True)
    image = np.zeros((2, 4, 16, 16), np.float32)  # (C, Z, Y, X)
    monkeypatch.setattr(apoc_train, "_load_training_images",
                        lambda **_kw: ([image, image], pc, False, ["organoid", "tcell"]))
    payload = _training_data.build_apoc_training_payload(
        {"metadata": None, "output_dir": tmp_path, "examples_per_sample": 1, "organoid_types": [],
         "immune_types": [], "other_types": [], "load_existing": True},
        log=lambda _m: None,
    )
    tags = {spec["name"]: spec["tag"] for spec in payload["layers"]}
    assert tags["User Provided Labels"] != "user_labels"
    assert tags["User Provided Labels (Tcell)"] == "user_labels"  # per-type layers stay binary


# ---------------------------------------------------------------------------
# APOC page layout: classifier choice, legends and tabs per mode
# ---------------------------------------------------------------------------

def _apoc_page(tmp_path, monkeypatch):
    """The real APOC page on a canvas-free viewer, as after "Generate Training Data"."""
    import pandas as pd
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QApplication
    from behav3d.napari._segmentation import APOCWidget, PerClassLegendWidget

    app = QApplication.instance() or QApplication([])
    # Building the page selects its first listed OpenCL device for the whole process
    # (here possibly a CPU runtime), which later GPU tests would then run on.
    monkeypatch.setattr(APOCWidget, "_apply_apoc_gpu_selection", lambda self, log_message=True: False)
    viewer = ViewerModel()
    shape = (2, 4, 16, 16)
    for i in range(2):
        viewer.add_image(np.random.rand(*shape), name=f"Channel {i}")
    for name in ("Tumor", "Tcell", "Dead"):
        viewer.add_labels(np.zeros(shape, np.int16), name=f"User Provided Labels ({name})")
    metadata = pd.DataFrame({"or_tumor_line_condition": ["a"], "im_tcell_line_condition": ["b"],
                             "dead_channel": [2]})
    loader = types.SimpleNamespace(metadata=metadata, output_dir=str(tmp_path),
                                   behav3d_parameters={"apoc": {}, "pixel_classifier": {}})
    page = APOCWidget(viewer, loader, log_callback=lambda *_: None)
    page._on_metadata_updated()
    page._is_session_active = True
    page.legend_container.layout().addWidget(PerClassLegendWidget(viewer, ["tumor", "tcell"], True))
    page._update_training_controls_state()
    page._training_widget.set_classifier_params_visible(True)
    page._update_apoc_legend_visibility()
    return app, page


def _tab_texts(tabs):
    return [tabs.tabText(i) for i in range(tabs.count())]


def test_apoc_page_layout_follows_the_classifier_mode(tmp_path, monkeypatch):
    app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget
    layout = page.training_layout
    # The choice sits right under "Export Training Bundle…", the shared legend under the per-type one.
    assert layout.indexOf(tw.mode_box) == layout.indexOf(page.btn_export_bundle) + 1
    assert layout.indexOf(tw.shared_legend_box) == layout.indexOf(page.legend_container) + 1

    def state():
        app.processEvents()
        return (_tab_texts(tw.tab_widget), _tab_texts(tw.post_tab_widget), not tw.post_box.isHidden(),
                not page.legend_container.isHidden(), not tw.shared_legend_box.isHidden())

    assert state() == (["Tumor", "Tcell", "Dead"], [], False, True, False)
    tw.mode_buttons["shared"].setChecked(True)
    assert state() == (["Shared classifier", "Dead"], ["Tumor", "Tcell"], True, False, True)
    assert tw.train_current_btn.text() == "▶ Train shared classifier"
    assert page._global_run_instance_btn.text() == "▶ Run All Cell Types Segmentation"
    tw.tab_widget.setCurrentIndex(1)
    assert tw.train_current_btn.text() == "▶ Train Dead classifier"
    tw.post_tab_widget.setCurrentIndex(1)  # post-processing tabs leave Train and Run alone
    assert page._global_run_instance_btn.text() == "▶ Run Dead Segmentation"
    tw.mode_buttons["separate"].setChecked(True)
    assert state() == (["Tumor", "Tcell", "Dead"], [], False, True, False)
    tw.set_classifier_mode("shared")  # queue replay takes the same path
    assert state() == (["Shared classifier", "Dead"], ["Tumor", "Tcell"], True, False, True)
    assert tw.mode_buttons["shared"].isChecked()

    page.cleanup_session()
    app.processEvents()
    assert page.legend_container.isHidden() and tw.shared_legend_box.isHidden()


def test_shared_legend_shows_layer_colours_once_the_layer_exists(tmp_path, monkeypatch):
    from behav3d.preprocessing.segmentation.convpaint_train import _napari_label_color

    _app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget
    tw.set_classifier_mode("shared")
    grey = "rgba(160, 160, 160"
    table = tw.legend.table
    assert all(grey in table.cellWidget(r, 1).styleSheet() for r in range(table.rowCount()))
    layer = page.viewer.add_labels(np.zeros((2, 4, 16, 16), np.int16), name="User Provided Labels")
    colour = _napari_label_color(layer, 3)
    assert f"rgba({colour.red()}, {colour.green()}, {colour.blue()}" in table.cellWidget(2, 1).styleSheet()
    assert not any(grey in table.cellWidget(r, 1).styleSheet() for r in range(table.rowCount()))


def test_shared_legend_click_shows_the_layer_it_paints_on(tmp_path, monkeypatch):
    """A legend click shows the layer it draws on and hides the other user label layers."""
    _app, page = _apoc_page(tmp_path, monkeypatch)
    tw = page._training_widget
    tw.set_classifier_mode("shared")
    viewer = page.viewer
    unified = viewer.add_labels(np.zeros((2, 4, 16, 16), np.int16), name="User Provided Labels")
    dead = viewer.layers["User Provided Labels (Dead)"]

    def visible():
        return unified.visible, dead.visible

    tw.legend._select_brush("User Provided Labels (Dead)", 1)  # a Dead brush
    assert visible() == (False, True)
    tw.legend._on_cell_clicked(1, 0)  # a cell-type row paints on the shared layer
    assert visible() == (True, False)
    assert unified.selected_label == int(tw.legend.table.item(1, 0).text())
    tw.legend._select_brush("User Provided Labels (Dead)", 2)
    assert visible() == (False, True)
