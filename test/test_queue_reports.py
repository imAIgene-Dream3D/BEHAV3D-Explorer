"""Reports and exports in the Processing Queue."""

import ast
import re
from pathlib import Path

import pytest

from behav3d.core.queue_model import Artifact, VerdictKind, assess, step_io, QueueItem
from behav3d.napari._queue_job import (
    CONTACT_REPORTS, REPORTS, ReportJobMixin, settings_of,
)

SOURCE = (Path(__file__).parents[1] / "behav3d" / "napari" / "_single_cell.py").read_text(
    encoding="utf-8")
METHODS = {n.name: n for n in ast.walk(ast.parse(SOURCE)) if isinstance(n, ast.FunctionDef)}


def _report_item(needs, item_id=1):
    params = {"cell_type": "tcell", "needs": list(needs)}
    return QueueItem(item_id, "report", params, step_io("report", params, ["tcell"]))


def test_a_report_needs_its_inputs_and_new_clustering_goes_before_it():
    report = _report_item(["track_model"])
    assert assess([], report, lambda a: False).kind is VerdictKind.MISSING
    assert assess([], report, lambda a: True).kind is VerdictKind.OK

    cluster = QueueItem(2, "sc_track_cluster", {}, step_io("sc_track_cluster", {}, ["tcell"]))
    verdict = assess([report], cluster, lambda a: a == Artifact("state_full", "tcell"))

    assert (verdict.kind, verdict.index) == (VerdictKind.PLACE_BEFORE, 0)


def test_there_are_seven_contact_reports():
    assert len(CONTACT_REPORTS) == 7


@pytest.mark.parametrize("report_id", sorted(REPORTS))
def test_report_has_a_button_and_a_queueable_handler(report_id):
    spec = REPORTS[report_id]
    assert re.search(rf"self\.{spec.button} = ", SOURCE), spec.button
    handler = ast.get_source_segment(SOURCE, METHODS[spec.handler])

    assert "self._bg.run(" not in handler
    assert "self._submit(" in handler


@pytest.mark.parametrize("report_id", sorted(REPORTS))
def test_report_job_does_not_read_widgets_when_it_runs(report_id):
    """Settings are those on screen when the step was added."""
    handler = METHODS[REPORTS[report_id].handler]
    jobs = [n for n in ast.walk(handler)
            if isinstance(n, ast.FunctionDef) and n.name.startswith(("_run", "_export"))]
    used = {
        node.attr
        for job in jobs for node in ast.walk(job)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    }

    assert not {a for a in used if a.startswith(("combo_", "list_", "chk_", "spin_", "le_"))}
    assert not used & {"_track_adata", "_model_adata"}


class _Tab(ReportJobMixin):
    def __init__(self):
        self.started = []
        self._bg = type("Bg", (), {
            "is_running": lambda s: True,
            "run": lambda s, **call: self.started.append(call),
        })()
        self.choice = "a"

    def _on_state_composition(self):
        if self._report_busy() or not self._file_ready(None):
            return
        choice = self.choice

        def _run(**kw):
            return choice

        self._submit(fn=_run, desc="x", on_done=print, on_failed=print)


def test_collecting_prepares_the_job_without_starting_it():
    tab = _Tab()

    first = tab.collect_report("state_composition")
    same = tab.collect_report("state_composition")
    tab.choice = "b"
    other = tab.collect_report("state_composition")

    assert tab.started == []
    assert first == same and first != other
    assert first.call["fn"]() == "a"
    assert tab._collecting is None


def test_settings_ignore_objects_that_are_not_plain():
    thing, names = object(), ["x"]

    def _run():
        return thing, names

    assert settings_of(_run) == (("names", ("x",)),)


def _item(step_id, item_id, params=None, cell_types=("tcell",)):
    params = params or {}
    return QueueItem(item_id, step_id, params, step_io(step_id, params, list(cell_types)))


def test_death_rerun_goes_after_extraction_and_before_filtering():
    extract = _item("feature_extract", 1)
    filtering = _item("filter", 2)
    rerun = _item("death_rerun", 3)

    verdict = assess([extract, filtering], rerun, lambda a: a.kind == "tracks")

    assert (verdict.kind, verdict.index) == (VerdictKind.PLACE_BEFORE, 1)


def test_killing_gifs_need_active_killing_results():
    gifs = _item("killing_gifs", 1)

    assert assess([], gifs, lambda a: False).kind is VerdictKind.MISSING
    killing = _item("active_killing", 2)
    assert assess([killing], gifs, lambda a: a.kind == "features").kind is VerdictKind.OK


def test_saved_active_killing_results_are_found(tmp_path):
    from behav3d.core.queue_artifacts import artifact_exists

    wanted = Artifact("killing", "tcell")
    assert not artifact_exists(wanted, tmp_path, ["s1"])
    folder = tmp_path / "analysis" / "tcell" / "active_killing" / "organoid"
    folder.mkdir(parents=True)
    (folder / "BEHAV3D_tcell_advanced_track_features.csv").write_text("a\n")

    assert artifact_exists(wanted, tmp_path, ["s1"])


def test_one_cell_type_step_keeps_only_that_types_settings():
    from behav3d.napari import _queue_steps

    class Owner:
        def _inform(self, *args):
            raise AssertionError(args)

    params = {"cell_type": "tcell",
              "run_params": {"panel_params": {"tcell": {"a": 1}, "organoid": {"a": 2}},
                             "mc_params": {"x": {}}}}

    frozen = _queue_steps._only_one_type(Owner(), params)

    assert frozen["run_params"] == {
        "panel_params": {"tcell": {"a": 1}}, "mc_params": {}, "only": "tcell"}
    assert params["run_params"]["mc_params"] == {"x": {}}  # the input is untouched


def test_one_cell_type_does_not_replace_the_waiting_all_types_step():
    both = ("tcell", "organoid")
    batch = _item("filter", 1, cell_types=both)
    one = _item("filter", 2, {"cell_type": "tcell"})

    assert assess([batch], one, lambda a: True).kind is VerdictKind.OK
    # The other way round nothing is lost, so replacing is still offered.
    assert assess([one], batch, lambda a: True).kind is VerdictKind.REPLACE


def test_a_second_death_rerun_replaces_the_waiting_one():
    first = _item("death_rerun", 1, {"threshold": 5})
    second = _item("death_rerun", 2, {"threshold": 10})

    assert assess([first], second, lambda a: True).kind is VerdictKind.REPLACE


def test_filtering_added_after_a_report_that_reads_the_table_goes_before_it():
    report = _item("report", 1, {"needs": ["state_full"], "uses": ["filtered", "features"]})
    filtering = _item("filter", 2)

    verdict = assess([report], filtering, lambda a: True)

    assert (verdict.kind, verdict.index) == (VerdictKind.PLACE_BEFORE, 0)


def test_report_using_another_cell_types_classes_needs_them():
    report = _item("report", 1, {"needs": ["track_model"], "target": ["state_full", "organoid"]})

    verdict = assess([], report, lambda a: a.cell_type == "tcell")

    assert verdict.kind is VerdictKind.MISSING
    assert verdict.missing[0] == Artifact("state_full", "organoid")


def test_report_params_name_the_files_and_the_target_it_reads():
    from behav3d.napari._queue_job import ReportJob, report_inputs

    job = ReportJob("d", (("target_ct", "organoid"), ("target_source", "track")), {})

    assert report_inputs("contact_rate", job) == {
        "needs": ["track_model"], "uses": ["filtered", "features"],
        "target": ["track_model", "organoid"]}
    assert "killing" in report_inputs("state_killing", ReportJob("d", (), {}))["uses"]
    assert report_inputs("state_diagnostics", ReportJob("d", (), {})) == {
        "needs": ["state_full"], "uses": []}
