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


# ── the live queue ──────────────────────────────────────────────────────

def _running(panel):
    """Start the queue with steps that only finish when the test says so."""
    launched = []
    panel.engine._launch = launched.append
    panel.engine._defer = lambda fn: fn()
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})
    panel._on_run_queue()
    return launched


def test_a_step_added_while_the_queue_runs_joins_it(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.SEGMENT)
    launched = _running(panel)

    assert panel.add_step(StepType.TRACK) is True
    _segments_on_disk(tmp_path)  # what the first step writes
    panel.engine.complete(launched[0].id)

    assert [s.step_type for s in launched] == [StepType.SEGMENT, StepType.TRACK]
    assert launched[1].id in panel._run_ids
    panel.engine.complete(launched[1].id)


def test_a_step_that_outdates_a_finished_one_is_confirmed_and_marked(tmp_path, monkeypatch):
    _segments_on_disk(tmp_path)
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.TRACK)
    panel.add_step(StepType.DEAD_MASK)
    launched = _running(panel)

    assert panel.add_step(StepType.SEGMENT) is True

    assert "run again" in panel.questions[-1]
    assert "run again" in launched[0].note
    for step in list(panel._steps):
        panel.engine.complete(step.id)


def _manual_run(monkeypatch, descriptions):
    from behav3d.napari import _queue_live

    monkeypatch.setattr(_queue_live, "background_work_descriptions",
                        lambda **kw: list(descriptions))
    return _queue_live


def test_a_manual_run_becomes_the_first_row_and_the_queue_follows(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    jobs = ["Batch segmentation"]
    _manual_run(monkeypatch, jobs)
    launched = []
    panel.engine._launch = launched.append
    panel.engine._defer = lambda fn: fn()
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})

    assert panel.add_step(StepType.TRACK) is True  # its input is still being made
    assert [s.step_type for s in panel._steps] == [StepType.EXTERNAL, StepType.TRACK]
    assert panel.engine.running and not launched

    jobs.clear()
    _segments_on_disk(tmp_path)
    panel._check_external(idle_before=True)

    assert [s.step_type for s in launched] == [StepType.TRACK]
    panel.engine.complete(launched[0].id)


def test_notice_starts_the_step_if_everything_finished_meanwhile(tmp_path, monkeypatch):
    _segments_on_disk(tmp_path)
    panel = _panel(tmp_path, monkeypatch)
    _manual_run(monkeypatch, [])
    launched = []
    panel.engine._launch = launched.append
    panel.engine._defer = lambda fn: fn()
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})

    panel.add_from_notice(lambda: panel.add_step(StepType.TRACK))

    assert [s.step_type for s in launched] == [StepType.TRACK]
    panel.engine.complete(launched[0].id)


@pytest.mark.parametrize("busy, enabled, offered", [
    (True, True, True), (True, False, True), (False, True, False)])
def test_run_button_offers_the_queue_while_something_runs(monkeypatch, busy, enabled, offered):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QPushButton
    from behav3d.napari import _queue_job

    from qtpy.QtWidgets import QWidget

    box = QWidget()
    run, cart = QPushButton("Run", box), QPushButton("+", box)
    box.show()
    ran, queued = [], []
    run.clicked.connect(lambda: ran.append(1))
    cart.clicked.connect(lambda: queued.append(1))
    monkeypatch.setattr(_queue_job, "any_background_work", lambda: busy)
    monkeypatch.setattr(_queue_job, "_ask_add_to_queue", lambda parent: True)
    monkeypatch.setattr(_queue_job, "_queue_offer", lambda add: add())
    _queue_job.offer_queue(run, cart)
    run.setEnabled(enabled)  # a tab disables its own Run button while it works

    QTest.mouseClick(run, Qt.LeftButton)
    app.processEvents()

    assert bool(queued) is offered
    assert bool(ran) is (not busy and enabled)


def _behind_manual(tmp_path, monkeypatch):
    _segments_on_disk(tmp_path)
    panel = _panel(tmp_path, monkeypatch)
    jobs = ["Batch segmentation"]
    live = _manual_run(monkeypatch, jobs)
    failures = [0]
    monkeypatch.setattr(live, "failure_count", lambda: failures[0])
    launched = []
    panel.engine._launch = launched.append
    panel.engine._defer = lambda fn: fn()
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})
    panel.add_step(StepType.TRACK)
    jobs.clear()
    return panel, live, launched, failures


def test_a_failed_manual_run_stops_the_queue(tmp_path, monkeypatch):
    panel, _, launched, failures = _behind_manual(tmp_path, monkeypatch)
    failures[0] = 1

    panel._check_external(idle_before=True)

    assert launched == [] and panel.engine.running is False
    assert [s.status for s in panel._steps] == [StepStatus.FAILED, StepStatus.PENDING]
    assert "failed" in panel.messages[-1]


def test_the_queue_waits_while_the_finished_jobs_dialog_is_open(tmp_path, monkeypatch):
    panel, live, launched, _ = _behind_manual(tmp_path, monkeypatch)
    dialog = [object()]
    monkeypatch.setattr(live, "_open_dialog", lambda: dialog[0])

    panel._check_external(idle_before=True)
    assert launched == []

    dialog[0] = None
    panel._check_external(idle_before=True)
    assert [s.step_type for s in launched] == [StepType.TRACK]
    panel.engine.complete(launched[0].id)


# ── a step stopped on its page (spec D10, R-14, R-4) ────────────────────
#
# The pages send ``on_stopped`` / ``on_message`` from queue runs in a later
# task; here stub launches call the callbacks the panel hands out.

def _stub_launch(monkeypatch, script):
    """Replace step launching; ``script(step, callbacks)`` reports the outcome."""
    launched = []

    def launch(owner, step, *, plan, skip_existing, callbacks):
        launched.append(step)
        script(step, callbacks)
        return None

    monkeypatch.setattr(_queue_steps, "launch", launch)
    return launched


def _settle():
    for _ in range(20):
        app.processEvents()


def _stopping_queue(tmp_path, monkeypatch, *, done_too=False):
    """Segment + Track; the segmentation step sends a row message, then Stop."""
    _segments_on_disk(tmp_path)  # what the stopped step wrote so far
    panel = _panel(tmp_path, monkeypatch)
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})

    def script(step, callbacks):
        if step.step_type == StepType.SEGMENT and len(launched) == 1:
            callbacks["on_message"]("no live preview: unsaved work")
            callbacks["on_message"]("no live preview: unsaved work")  # listed once
            callbacks["on_stopped"]("sampleB: 4 of 20 timepoints done (t 0–3)")
            if done_too:
                callbacks["on_done"](None)  # late: the step stays stopped
        else:
            callbacks["on_done"](None)

    launched = _stub_launch(monkeypatch, script)
    panel._on_preset_selected("Segment + Track")
    panel._on_run_queue()
    _settle()
    return panel, launched


@pytest.mark.parametrize("done_too", [False, True])
def test_a_page_stop_stops_the_queue_and_leaves_the_rest_waiting(tmp_path, monkeypatch, done_too):
    panel, launched = _stopping_queue(tmp_path, monkeypatch, done_too=done_too)

    seg, track = panel._steps
    assert [s.step_type for s in launched] == [StepType.SEGMENT]
    assert (seg.status, track.status) == (StepStatus.STOPPED, StepStatus.PENDING)
    assert panel.engine.running is False
    assert panel.messages == []  # a stopped step is not listed under "did not run"
    assert seg.message.splitlines() == [
        "no live preview: unsaved work", "sampleB: 4 of 20 timepoints done (t 0–3)"]
    assert panel._stopped_by_user  # adding a step does not restart the queue


def test_a_stopped_row_reads_stopped(tmp_path, monkeypatch):
    panel, _ = _stopping_queue(tmp_path, monkeypatch)

    row = panel._step_rows[0]
    assert row.status_label.text() == "⏹"
    assert row.time_label.text() == "stopped"
    assert row.right_stack.currentWidget() is row.time_label
    assert "no live preview: unsaved work" in row.toolTip()
    assert not row.btn_up.isEnabled() and row.btn_remove.isEnabled()


def test_run_queue_runs_a_stopped_step_again(tmp_path, monkeypatch):
    panel, launched = _stopping_queue(tmp_path, monkeypatch)
    assert panel.btn_run.isEnabled() and panel.btn_run.text() == "▶  Run Queue"

    panel._on_run_queue()
    _settle()

    assert [s.step_type for s in launched] == [StepType.SEGMENT, StepType.SEGMENT, StepType.TRACK]
    assert [s.status for s in panel._steps] == [StepStatus.DONE, StepStatus.DONE]
    assert panel._steps[0].message == ""  # messages belong to one queue run


def test_clear_finished_keeps_a_stopped_step(tmp_path, monkeypatch):
    panel, _ = _stopping_queue(tmp_path, monkeypatch)
    assert not panel.btn_clear_finished.isEnabled()  # nothing it would remove

    panel.engine.clear_finished()
    assert [s.status for s in panel._steps] == [StepStatus.STOPPED, StepStatus.PENDING]


def test_a_row_message_stays_after_the_step_is_done(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})
    hint = "Live preview: Stop and Follow latest are on the APOC page (Segmentation tab)"

    def script(step, callbacks):
        callbacks["on_message"](hint)
        callbacks["on_message"]("")  # nothing to show
        callbacks["on_done"](None)

    _stub_launch(monkeypatch, script)
    panel.add_step(StepType.DEAD_MASK)
    panel._on_run_queue()
    _settle()

    step = panel._steps[0]
    assert step.status == StepStatus.DONE
    assert step.message == hint
    assert hint in panel._step_rows[0].toolTip()


def test_a_stop_reported_for_another_step_is_ignored(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    panel.add_step(StepType.SEGMENT)
    launched = _running(panel)

    panel._on_step_stopped(launched[0].id + 99, "late")
    assert panel.engine.running and launched[0].status == StepStatus.RUNNING
    panel.engine.complete(launched[0].id)
    panel._on_step_stopped(launched[0].id, "after it finished")
    assert launched[0].status == StepStatus.DONE


def test_the_queue_tabs_own_stop_keeps_its_look(tmp_path, monkeypatch):
    panel = _panel(tmp_path, monkeypatch)
    style = panel.btn_run.styleSheet()
    panel.add_step(StepType.SEGMENT)
    launched = _running(panel)

    assert panel.btn_run.text() == "⏹  Stop after current step"
    assert panel.btn_run.styleSheet() == style
    panel._on_run_queue()  # the queue tab's own Stop
    assert panel.btn_run.text() == "⏹  Stopping after this step…"
    panel.engine.complete(launched[0].id)
    assert launched[0].status == StepStatus.DONE  # it finishes the step: no STOPPED
    assert panel.btn_run.styleSheet() == style


# ── a page Stop while the queue waits behind a job started by hand ──────

from qtpy.QtCore import QObject, Signal  # noqa: E402


class _Controls(QObject):
    """Stands in for a page's ``RunControls`` (only ``stop_requested`` is used)."""

    stop_requested = Signal()


def _stoppable_manual_run(tmp_path, monkeypatch, *, stopping_before=False):
    """A manual APOC run with a page Stop; a tracking step waits behind it."""
    controls = _Controls()
    stop = SimpleNamespace(is_set=lambda: stopping_before)
    apoc = SimpleNamespace(all_cell_types=["tcell"], run_controls=controls,
                           live_session=SimpleNamespace(stop=stop))
    _segments_on_disk(tmp_path)
    panel = _panel(tmp_path, monkeypatch)
    panel.segmentation_tab.apoc_page = apoc
    jobs = ["APOC segmentation"]
    live = _manual_run(monkeypatch, jobs)
    monkeypatch.setattr(live, "failure_count", lambda: 0)
    launched = []
    panel.engine._launch = launched.append
    panel.engine._defer = lambda fn: fn()
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})
    panel.add_step(StepType.TRACK)
    assert [s.step_type for s in panel._steps] == [StepType.EXTERNAL, StepType.TRACK]
    return panel, controls, jobs, launched


@pytest.mark.parametrize("stopping_before", [False, True])
def test_a_page_stop_of_a_manual_run_stops_the_queue(tmp_path, monkeypatch, stopping_before):
    panel, controls, jobs, launched = _stoppable_manual_run(
        tmp_path, monkeypatch, stopping_before=stopping_before)
    if not stopping_before:
        controls.stop_requested.emit()  # the page's Stop
    jobs.clear()  # the run returned

    panel._check_external(idle_before=True)

    assert launched == [] and panel.engine.running is False
    assert [s.status for s in panel._steps] == [StepStatus.STOPPED, StepStatus.PENDING]
    assert "Stopped" in panel._steps[0].message
    assert panel.messages == []  # no "did not run" or "failed" message for a Stop
    assert panel._stopped_by_user
    assert panel._watched_stops == []  # no longer listening to the page


def test_a_manual_run_that_was_not_stopped_lets_the_queue_go_on(tmp_path, monkeypatch):
    panel, controls, jobs, launched = _stoppable_manual_run(tmp_path, monkeypatch)
    jobs.clear()

    panel._check_external(idle_before=True)
    controls.stop_requested.emit()  # a later Stop on the page is not about this queue

    assert [s.step_type for s in launched] == [StepType.TRACK]
    assert launched[0].status == StepStatus.RUNNING
    panel.engine.complete(launched[0].id)


def test_run_queue_after_a_stopped_manual_run_drops_its_row(tmp_path, monkeypatch):
    panel, controls, jobs, launched = _stoppable_manual_run(tmp_path, monkeypatch)
    controls.stop_requested.emit()
    jobs.clear()
    panel._check_external(idle_before=True)
    monkeypatch.setattr("behav3d.napari._queue.warn_if_busy", lambda *a, **k: False)

    panel._on_run_queue()  # the queue can't start a job started by hand

    assert [s.step_type for s in panel._steps] == [StepType.TRACK]
    assert [s.step_type for s in launched] == [StepType.TRACK]
    panel.engine.complete(launched[0].id)
