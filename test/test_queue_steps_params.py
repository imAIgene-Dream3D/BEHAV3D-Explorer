"""Settings are frozen when a step is added, and every cart button does something."""

import os
import re
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication, QComboBox

import behav3d.napari
from behav3d.napari import _queue_steps
from behav3d.napari._queue import ProcessingQueuePanel, StepStatus, StepType

app = QApplication.instance() or QApplication([])


class _Tab:
    """A batch tab whose setting can change after a step has been queued."""

    def __init__(self):
        self.panels = {"tcell": None}
        self.setting = 1
        self.received = None

    def collect_run_params(self):
        return {"panel_params": {"tcell": self.setting}}

    def plan_members(self):
        return {}

    def _run(self, **kwargs):
        self.received = kwargs["run_params"]

    run_batch_tracking = run_batch_feature_extraction = run_batch_filtering = _run


@pytest.mark.parametrize("step_type", [
    StepType.TRACK, StepType.FEATURE_EXTRACT, StepType.FILTER,
])
def test_batch_steps_run_with_the_settings_they_were_added_with(tmp_path, monkeypatch, step_type):
    tab = _Tab()
    metadata = SimpleNamespace(
        metadata=pd.DataFrame({"sample_name": ["S1"]}), output_dir=str(tmp_path),
    )
    panel = ProcessingQueuePanel(
        segmentation_tab=SimpleNamespace(), tracking_tab=tab, metadata_loader=metadata,
        feature_extraction_tab=tab, filtering_tab=tab,
    )
    step = _queue_steps.build(panel, step_type)

    tab.setting = 2
    _queue_steps.launch(panel, step, plan=None, skip_existing=False, callbacks={})

    assert tab.received == {"panel_params": {"tcell": 1}}


def test_every_visible_cart_button_is_connected():
    folder = Path(behav3d.napari.__file__).parent
    sources = {p.name: p.read_text(encoding="utf-8") for p in folder.glob("_*.py")}
    everything = "\n".join(sources.values())
    created = set()
    for text in sources.values():
        created |= set(re.findall(
            r"self\.(btn_queue\w*)\s*=\s*(?:_make_queue_btn\(|QPushButton\()", text,
        ))
    assert created, "no cart buttons found"

    unconnected = [
        name for name in sorted(created)
        if not re.search(rf"\b{name}\.clicked\.connect", everything)
        and f"{name}.setVisible(False)" not in everything
    ]
    assert unconnected == []


# ── live preview setting (spec D7, R-21) ──────────────────────────────────

class _Page:
    """A segmentation page stand-in: "Show live preview" box and recorded runs."""

    def __init__(self, live_preview=True):
        self.live_preview = live_preview
        self.all_cell_types = ["tcell"]
        self.runs = []

    def get_queue_params(self):
        return {"live_preview": self.live_preview}

    def _record(self, **kwargs):
        self.runs.append(kwargs)

    run_batch_segmentation = run_batch_cellpose_sam = _on_run_segmentation = _record


class _CellposePage(_Page):
    """Cellpose v3 has no live preview, so its run method takes no ``live_preview``."""

    def get_queue_params(self):
        return {}

    def run_batch_cellpose(self, interactive=True, skip_existing=False, block=True,
                           cell_type_override=None, model_path_override=None,
                           extra_callbacks=None, plan=None, run_params=None):
        self.runs.append({"cell_type": cell_type_override})


def _seg_panel(tmp_path, pages=None):
    pages = pages or {}
    method_combo = QComboBox()
    method_combo.addItems(["APOC", "ConvPaint", "Pixel", "Cellpose", "SAM", "Import"])
    segmentation = SimpleNamespace(
        method_combo=method_combo,
        pixel_classifier_page=pages.get("pc", _Page()), apoc_page=pages.get("apoc", _Page()),
        convpaint_page=pages.get("convpaint", _Page()), cellpose_page=_CellposePage(),
        cellpose_sam_page=pages.get("sam", _Page()),
    )
    metadata = SimpleNamespace(
        metadata=pd.DataFrame({"sample_name": ["S1"]}), output_dir=str(tmp_path),
    )
    return ProcessingQueuePanel(
        segmentation_tab=segmentation, tracking_tab=_Tab(), metadata_loader=metadata,
    )


def test_a_segmentation_step_keeps_the_live_preview_setting_it_was_added_with(tmp_path):
    pc = _Page(live_preview=True)
    panel = _seg_panel(tmp_path, {"pc": pc})
    # The Pixel Classifier "+🛒" adds the step without params: the page's setting is read now.
    step = _queue_steps.build(panel, StepType.SEGMENT)
    assert step.params["live_preview"] is True
    assert step.display_label.endswith(" · live preview")

    pc.live_preview = False  # changing the box later does not change the queued step
    _queue_steps.launch(panel, step, plan=None, skip_existing=False, callbacks={})
    assert pc.runs[-1]["live_preview"] is True


@pytest.mark.parametrize("step_type, key", [
    (StepType.APOC_SEGMENT, "apoc"), (StepType.CONVPAINT_SEGMENT, "convpaint"),
    (StepType.SEGMENT, "pc"), (StepType.CELLPOSE_SAM_SEGMENT, "sam"),
])
@pytest.mark.parametrize("added_with", [True, False])
def test_every_preview_runner_passes_the_step_setting(tmp_path, step_type, key, added_with):
    page = _Page(live_preview=added_with)
    panel = _seg_panel(tmp_path, {key: page})
    step = _queue_steps.build(panel, step_type, dict(page.get_queue_params()))
    page.live_preview = not added_with

    _queue_steps.launch(panel, step, plan=None, skip_existing=False, callbacks={})

    assert page.runs[-1]["live_preview"] is added_with
    assert ("live preview" in step.display_label) is added_with


def test_steps_without_a_preview_setting_run_without_preview(tmp_path):
    panel = _seg_panel(tmp_path)
    cellpose = _queue_steps.build(panel, StepType.CELLPOSE_SEGMENT, {"cell_type": "tcell"})
    assert "live_preview" not in cellpose.params and "live preview" not in cellpose.display_label
    _queue_steps.launch(panel, cellpose, plan=None, skip_existing=False, callbacks={})
    assert panel.segmentation_tab.cellpose_page.runs == [{"cell_type": "tcell"}]

    apoc = _queue_steps.build(panel, StepType.APOC_SEGMENT, {"strategy_name": "S"})
    apoc.params.pop("live_preview")  # e.g. a step from a page without the setting
    _queue_steps.launch(panel, apoc, plan=None, skip_existing=False, callbacks={})
    assert panel.segmentation_tab.apoc_page.runs[-1]["live_preview"] is False


# ── manual-edit warning of "Run Queue" (spec D23, R-30; B10, B26) ──────────

def _edited_project(tmp_path, edited=("s2",)):
    """Two samples with a tracked tcell zarr + CSV each; ``edited`` ones carry an edit record."""
    from datetime import datetime, timezone

    import zarr

    from behav3d.core.manual_edits import record_save
    from behav3d.core.run_plan import tracking_paths

    md = pd.DataFrame({"sample_name": ["s1", "s2"]})
    for s in ("s1", "s2"):
        (tmp_path / "images" / s / f"{s}.zarr").mkdir(parents=True)  # raw: Cellpose v3 runs
        (tmp_path / "images" / s / f"{s}_tcell_segments.zarr").mkdir()  # tracking has input
        z, c = tracking_paths(tmp_path, s, "tcell")
        zarr.open_array(str(z), mode="w", shape=(2, 2, 2), dtype="uint16")
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_text("TrackID,SegmentID,Time\n")
        if s in edited:
            record_save(z, [1], now=datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc))
    return md


def _edits_panel(tmp_path, monkeypatch, answer="skip", edited=("s2",)):
    """Queue with a Cellpose v3 step and a tracking step for tcell over ``_edited_project``.

    The existing-outputs prompt is answered with "overwrite everything"; the manual-edit
    warning with ``answer`` (its calls are in ``panel.asked``).
    """
    from behav3d.core.run_plan import RunPlan, scan_tracking_items
    from behav3d.napari import _queue as queue_module

    md = _edited_project(tmp_path, edited)
    tracking = _Tab()
    tracking.scan_plan_items = lambda: scan_tracking_items(md, tmp_path, ["tcell"])
    method_combo = QComboBox()
    method_combo.addItems(["APOC", "ConvPaint", "Pixel", "Cellpose", "SAM", "Import"])
    segmentation = SimpleNamespace(method_combo=method_combo, cellpose_page=_CellposePage())
    loader = SimpleNamespace(metadata=md, output_dir=str(tmp_path))
    panel = ProcessingQueuePanel(segmentation_tab=segmentation, tracking_tab=tracking,
                                 metadata_loader=loader)
    panel._build_step_plans = lambda items, coarse, labels=None: (
        False, {i: RunPlan.overwrite_all(v) for i, v in items.items()})
    panel.asked, panel.messages = [], []
    monkeypatch.setattr(panel, "_confirm", lambda *a, **k: True)
    monkeypatch.setattr(panel, "_inform", lambda title, text: panel.messages.append(text))

    def ask(parent, kind, rows, details=None, single_file=False):
        panel.asked.append((kind, list(rows)))
        return answer

    monkeypatch.setattr(queue_module, "ask_manual_edits", ask)
    seg = _queue_steps.build(panel, StepType.CELLPOSE_SEGMENT, {"cell_type": "tcell"})
    trk = _queue_steps.build(panel, StepType.TRACK, {"cell_type": "tcell"})
    panel.engine.add(seg)
    panel.engine.add(trk)
    return panel, seg, trk


def _rows(panel):
    from behav3d.core.manual_edits import format_row

    return [[format_row(u) for u in rows] for _kind, rows in panel.asked]


def test_run_queue_asks_once_and_names_the_steps(tmp_path, monkeypatch):
    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="overwrite")
    assert panel._prepare_run() is True
    assert [kind for kind, _rows in panel.asked] == ["queue"]
    (rows,) = _rows(panel)
    assert len(rows) == 1
    assert rows[0].startswith("s2 · tcell tracked segments · 1 frame edited · saved ")
    assert rows[0].endswith(" · Cellpose segmentation, Tracking")
    # Overwrite anyway: both steps still process s2, and nothing is marked skipped.
    for step in (seg, trk):
        assert not panel._step_plans[step.id].is_excluded(("s2", "tcell"))
        assert "skipped" not in step.message


def test_skip_edited_samples_skips_them_in_every_step(tmp_path, monkeypatch):
    from behav3d.core.run_plan import Action

    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="skip")
    assert panel._prepare_run() is True
    for step in (seg, trk):
        plan = panel._step_plans[step.id]
        assert plan.action("s2", "tcell") is Action.SKIP and plan.is_excluded(("s2", "tcell"))
        assert plan.action("s1", "tcell") is not Action.SKIP
        assert "skipped: manual edits" in step.message


def test_cancel_at_the_warning_does_not_start_the_queue(tmp_path, monkeypatch):
    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="cancel")
    launched = []
    panel.engine._launch = launched.append
    panel._on_run_queue()
    assert len(panel.asked) == 1
    assert not panel.engine.running and launched == []
    assert all(s.status is StepStatus.PENDING for s in panel._steps)


def test_no_warning_without_edits(tmp_path, monkeypatch):
    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, edited=())
    assert panel._prepare_run() is True
    assert panel.asked == []


def test_every_planned_step_gets_a_plan_when_nothing_existed(tmp_path, monkeypatch):
    """B26: without an existing-outputs plan, exclusions still have somewhere to go."""
    from behav3d.core.run_plan import Action

    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="skip")
    panel._build_step_plans = lambda items, coarse, labels=None: (False, {})
    assert panel._prepare_run() is True
    for step in (seg, trk):
        plan = panel._step_plans[step.id]
        assert {it.key for it in plan.items} == {("s1", "tcell"), ("s2", "tcell")}
        assert plan.is_excluded(("s2", "tcell")) and plan.action("s1", "tcell") is not Action.SKIP


def test_the_open_editors_unsaved_edits_are_listed(tmp_path, monkeypatch):
    """B10: unsaved Segment editor edits count as edited, also at step start."""
    from qtpy.QtWidgets import QWidget

    from behav3d.core.run_plan import tracking_paths

    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="overwrite", edited=())
    host = QWidget()
    unit = [("s1", "tcell", tracking_paths(tmp_path, "s1", "tcell")[0])]
    host.visualization_tab = SimpleNamespace(editor_unsaved_unit=lambda: unit[0])
    panel.setParent(host)

    assert panel._prepare_run() is True
    (rows,) = _rows(panel)
    assert rows == ["s1 · tcell tracked segments · unsaved edits · Cellpose segmentation, Tracking"]
    # Overwrite anyway covered it, so the step keeps it.
    assert not panel._plan_at_start(trk).is_excluded(("s1", "tcell"))

    # Run again; this time the editor is opened only after the warning.
    unit[0] = None
    assert panel._prepare_run() is True and len(panel.asked) == 1  # nothing edited: no dialog
    unit[0] = ("s1", "tcell", tracking_paths(tmp_path, "s1", "tcell")[0])
    assert panel._plan_at_start(trk).is_excluded(("s1", "tcell"))
    assert "skipped: edited after Run Queue" in trk.message
    panel.setParent(None)


def test_edits_saved_after_the_warning_are_skipped_when_the_step_starts(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from behav3d.core.manual_edits import record_save
    from behav3d.core.run_plan import Action, tracking_paths

    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="overwrite")
    assert panel._prepare_run() is True
    record_save(tracking_paths(tmp_path, "s1", "tcell")[0], [0], now=datetime.now(timezone.utc))

    plan = panel._plan_at_start(trk)

    assert plan.is_excluded(("s1", "tcell"))
    assert plan.action("s2", "tcell") is Action.OVERWRITE  # confirmed, not saved again
    assert "skipped: edited after Run Queue" in trk.message
    assert panel._step_plans[trk.id] is plan
    assert len(panel.asked) == 1  # no second dialog


def test_a_step_added_later_skips_edited_samples_without_asking(tmp_path, monkeypatch):
    from behav3d.core.run_plan import RunPlan

    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="overwrite")
    assert panel._prepare_run() is True
    late = _queue_steps.build(panel, StepType.TRACK, {"cell_type": "tcell"})
    panel.engine.add(late)
    panel._step_plans[late.id] = RunPlan.overwrite_all(panel._plan_items(late))

    plan = panel._plan_at_start(late)

    assert plan.is_excluded(("s2", "tcell")) and not plan.is_excluded(("s1", "tcell"))
    assert "skipped: edited after Run Queue" in late.message
    assert len(panel.asked) == 1


def test_a_step_without_a_plan_gets_one_when_it_starts(tmp_path, monkeypatch):
    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, edited=())
    panel._step_plans = {}
    plan = panel._plan_at_start(trk)
    assert plan is not None and {it.key for it in plan.items} == {("s1", "tcell"), ("s2", "tcell")}
    assert panel._step_plans[trk.id] is plan


def test_skip_runs_the_cascade_again_from_the_users_choice(tmp_path, monkeypatch):
    """A later item forced to re-run only because of an excluded unit goes back to Skip."""
    from behav3d.core.run_plan import Action, PlanItem, RunPlan, Status, cascade_plans

    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="skip")
    features = _queue_steps.build(panel, StepType.FEATURE_EXTRACT)
    panel.engine.add(features)

    def items(status):
        return [PlanItem(s, "tcell", status) for s in ("s1", "s2")]

    chosen = {0: RunPlan.overwrite_all(items(Status.COMPLETE)),
              1: RunPlan.overwrite_all(items(Status.COMPLETE)),
              2: RunPlan.skip_existing(items(Status.COMPLETE))}
    cascaded = dict(enumerate(cascade_plans([chosen[i] for i in range(3)], {})[0]))
    assert cascaded[2].action("s2", "tcell") is Action.OVERWRITE  # forced by the tracking step

    plans = panel._confirm_queue_edits([0, 1, 2], cascaded, chosen)

    assert plans[1].is_excluded(("s2", "tcell"))
    assert plans[2].action("s2", "tcell") is Action.SKIP  # its input is no longer re-made
    assert plans[2].action("s1", "tcell") is Action.OVERWRITE
    assert "skipped" not in (features.message or "")


def test_the_launched_step_gets_the_checked_plan(tmp_path, monkeypatch):
    panel, seg, trk = _edits_panel(tmp_path, monkeypatch, answer="skip")
    launched = []

    def launch(owner, step, *, plan, skip_existing, callbacks):
        launched.append((step.step_type, plan))
        callbacks["on_done"]()

    monkeypatch.setattr(_queue_steps, "launch", launch)
    panel.engine._defer = lambda fn: fn()
    panel._on_run_queue()

    assert [t for t, _p in launched] == [StepType.CELLPOSE_SEGMENT, StepType.TRACK]
    assert all(p.is_excluded(("s2", "tcell")) for _t, p in launched)
    assert all("skipped: manual edits" in s.message for s in (seg, trk))
    assert all(s.status is StepStatus.DONE for s in (seg, trk)) and panel.messages == []
