"""Settings are frozen when a step is added, and every cart button does something."""

import os
import re
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication

import behav3d.napari
from behav3d.napari import _queue_steps
from behav3d.napari._queue import ProcessingQueuePanel, StepType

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
