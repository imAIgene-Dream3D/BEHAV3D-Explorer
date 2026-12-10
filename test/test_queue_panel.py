"""Processing Queue panel: adding, ordering, presets and running (offscreen Qt)."""

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication, QComboBox

from behav3d.core.queue_artifacts import artifact_exists
from behav3d.core.queue_model import Artifact
from behav3d.napari import _queue_steps
from behav3d.napari._queue import ProcessingQueuePanel, StepStatus, StepType

app = QApplication.instance() or QApplication([])


def _panel(tmp_path, monkeypatch, *, answer=True):
    """A panel over stub tabs, with one sample and one cell type."""
    method_combo = QComboBox()
    method_combo.addItems(["APOC", "ConvPaint", "Pixel", "Cellpose", "SAM", "Import"])
    method_combo.setCurrentIndex(2)
    page = SimpleNamespace(all_cell_types=["tcell"])
    segmentation = SimpleNamespace(
        method_combo=method_combo, pixel_classifier_page=page, apoc_page=page,
        convpaint_page=page, cellpose_page=page, cellpose_sam_page=page,
    )
    tab = SimpleNamespace(panels={"tcell": None}, plan_members=lambda: {},
                          scan_plan_items=lambda: [])
    metadata = SimpleNamespace(
        metadata=pd.DataFrame({"sample_name": ["S1"]}), output_dir=str(tmp_path),
    )
    panel = ProcessingQueuePanel(
        segmentation_tab=segmentation, tracking_tab=tab, metadata_loader=metadata,
        feature_extraction_tab=tab, filtering_tab=tab,
    )
    panel.questions = []
    panel.messages = []

    def confirm(title, text, yes_label):
        panel.questions.append(text)
        return answer

    monkeypatch.setattr(panel, "_confirm", confirm)
    monkeypatch.setattr(panel, "_inform", lambda title, text: panel.messages.append(text))
    return panel


def _types(panel):
    return [s.step_type for s in panel._steps]


def _segments_on_disk(tmp_path):
    (tmp_path / "images" / "S1" / "S1_tcell_segments.zarr").mkdir(parents=True)


@pytest.mark.parametrize("preset, expected", [
    ("Segment + Track", [StepType.SEGMENT, StepType.TRACK]),
    ("Segment → Filter", [StepType.SEGMENT, StepType.TRACK,
                          StepType.FEATURE_EXTRACT, StepType.FILTER]),
])
def test_presets_give_the_same_steps_in_the_same_order(tmp_path, monkeypatch, preset, expected):
    panel = _panel(tmp_path, monkeypatch)
    panel._on_preset_selected(preset)
    assert _types(panel) == expected
    assert panel.questions == []


def test_a_preset_replaces_the_queue(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.DEAD_MASK)
    panel._on_preset_selected("Segment + Track")
    assert _types(panel) == [StepType.SEGMENT, StepType.TRACK]


def test_missing_input_offers_to_add_the_producer_first(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    assert panel.add_step(StepType.TRACK) is True
    assert _types(panel) == [StepType.SEGMENT, StepType.TRACK]


def test_declining_the_producer_adds_nothing(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch, answer=False)
    assert panel.add_step(StepType.TRACK) is False
    assert _types(panel) == []


def test_producer_added_late_is_placed_before_its_consumer(tmp_path, monkeypatch):
    _segments_on_disk(tmp_path)
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.TRACK)
    panel.add_step(StepType.SEGMENT)
    assert _types(panel) == [StepType.SEGMENT, StepType.TRACK]
    assert len(panel.questions) == 1


def test_moving_a_step_above_its_producer_is_refused(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.TRACK)
    panel.move_step(panel._steps[1], -1)
    assert _types(panel) == [StepType.SEGMENT, StepType.TRACK]
    assert len(panel.messages) == 1


def test_independent_steps_keep_the_order_they_were_added_in(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.DEAD_MASK)
    panel.add_step(StepType.SEGMENT)
    assert _types(panel) == [StepType.DEAD_MASK, StepType.SEGMENT]


def test_queue_runs_each_step_and_skips_dependents_of_a_failure(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    launched = []

    def launch(owner, step, *, plan, skip_existing, callbacks):
        launched.append(step.step_type)
        callbacks["on_failed"]("boom")
        return None

    monkeypatch.setattr(_queue_steps, "launch", launch)
    panel._on_preset_selected("Segment + Track")
    panel._on_run_queue()
    for _ in range(20):
        app.processEvents()
    assert launched == [StepType.SEGMENT]
    assert [s.status for s in panel._steps] == [StepStatus.FAILED, StepStatus.SKIPPED]
    assert panel.engine.running is False
    assert len(panel.messages) == 1


def test_partial_data_counts_only_in_partial_mode(tmp_path):
    _segments_on_disk(tmp_path)
    segments = Artifact("segments", "tcell")
    assert artifact_exists(segments, tmp_path, ["S1"])
    assert not artifact_exists(segments, tmp_path, ["S1", "S2"])
    assert artifact_exists(segments, tmp_path, ["S1", "S2"], partial=True)


def test_segmentations_listed_in_the_metadata_count_as_present(tmp_path):
    elsewhere = tmp_path / "mine.zarr"
    elsewhere.mkdir()
    metadata = pd.DataFrame({"sample_name": ["S1"],
                             "im_tcell_segments_image_path": [str(elsewhere)]})
    segments = Artifact("segments", "tcell")
    assert artifact_exists(segments, tmp_path / "out", ["S1"], metadata=metadata)


def test_a_step_added_for_another_project_is_not_run(tmp_path, monkeypatch):
    _segments_on_disk(tmp_path)
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.TRACK)
    panel.metadata_loader.output_dir = str(tmp_path / "other")
    assert "project changed" in panel._precheck(panel._steps[0])


def test_multicolor_tracking_provides_the_merged_cell_type(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel.tracking_tab._multicolor_panels = {"tcell": SimpleNamespace(channel_types=["tcell_a"])}
    step = _queue_steps.build(panel, StepType.TRACK)
    assert Artifact("tracks", "tcell_merged") in step.io.produces


def test_the_panel_says_what_the_queue_will_create(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    changes = []
    panel.queue_changed.connect(lambda: changes.append(True))

    panel.add_step(StepType.SEGMENT)

    assert panel.will_produce(Artifact("segments", "tcell"))
    assert not panel.will_produce(Artifact("tracks", "tcell"))
    assert changes
    panel.clear_queue()
    assert not panel.will_produce(Artifact("segments", "tcell"))


@pytest.mark.parametrize("queued, ticked, stored", [
    (True, {}, []),                                      # no boxes yet: all
    (True, {"organoid": True, "caf": True}, []),         # all ticked: all
    (True, {"organoid": True, "caf": False}, ["organoid"]),
    (False, {"organoid": True, "caf": True}, ["organoid", "caf"]),
    (False, {}, None),                                   # nothing to add
    (True, {"organoid": False}, None),
])
def test_invasiveness_targets_stored_in_the_queue(queued, ticked, stored):
    from types import SimpleNamespace

    from behav3d.napari._analysis import PopulationDynamicsTab

    tab = SimpleNamespace(
        _inv_target_checks=dict(ticked),
        _selected_invasiveness_targets=lambda: [t for t, on in ticked.items() if on],
        invasiveness_waits_for_queue=lambda: queued,
    )

    assert PopulationDynamicsTab.invasiveness_queue_targets(tab) == stored


def test_invasiveness_waits_when_filtering_is_queued_over_an_old_file(tmp_path):
    from types import SimpleNamespace

    from behav3d.napari._analysis import PopulationDynamicsTab

    folder = tmp_path / "analysis" / "tcell" / "track_features"
    folder.mkdir(parents=True)
    (folder / "BEHAV3D_tcell_combined_track_features_filtered.csv").write_text(
        "TrackID,organoid_invasiveness_perc\n1,0.5\n"
    )
    tab = SimpleNamespace(
        _selected_invasiveness_immune=lambda: ["tcell"],
        metadata_loader=SimpleNamespace(output_dir=str(tmp_path)),
        _filtering_queued=lambda ct: True,
    )

    assert PopulationDynamicsTab.invasiveness_waits_for_queue(tab)
