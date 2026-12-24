"""Run state machine of the processing queue (no Qt)."""

from behav3d.core.queue_engine import QueueEngine
from behav3d.core.queue_model import ItemStatus, QueueItem, missing_inputs, step_io


def item(step_id, cts=("tcell",), params=None):
    return QueueItem(
        id=0, step_id=step_id, params=dict(params or {}),
        io=step_io(step_id, params or {}, list(cts)),
    )


class Harness:
    def __init__(self, precheck=None):
        self.launched = []
        self.finished = 0
        self.engine = QueueEngine(
            launch=self.launched.append,
            precheck=precheck,
            on_finished=self._on_finished,
        )

    def _on_finished(self):
        self.finished += 1

    def statuses(self):
        return [i.status for i in self.engine.items]


def test_steps_run_one_after_the_other_in_list_order():
    h = Harness()
    first = h.engine.add(item("track"))
    second = h.engine.add(item("cellpose_segment", cts=("bcell",)))
    h.engine.start()
    assert [i.id for i in h.launched] == [first.id]
    h.engine.complete(first.id)
    assert [i.id for i in h.launched] == [first.id, second.id]
    h.engine.complete(second.id)
    assert h.statuses() == [ItemStatus.DONE, ItemStatus.DONE]
    assert h.engine.running is False
    assert h.finished == 1


def test_step_added_while_running_is_run_without_pressing_start_again():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    h.engine.start()
    second = h.engine.add(item("track"))
    h.engine.complete(first.id)
    assert h.launched[-1].id == second.id


def test_insertion_before_a_waiting_step_keeps_the_running_step_straight():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    last = h.engine.add(item("track"))
    h.engine.start()
    middle = h.engine.add(item("cellpose_segment", cts=("bcell",)), index=1)
    h.engine.complete(first.id)
    assert h.engine.items[0].status is ItemStatus.DONE
    assert h.launched[-1].id == middle.id
    assert last.status is ItemStatus.PENDING


def test_failure_skips_only_the_steps_that_depend_on_it():
    h = Harness()
    seg = h.engine.add(item("cellpose_segment"))
    h.engine.add(item("track"))
    other = h.engine.add(item("cellpose_segment", cts=("bcell",)))
    h.engine.start()
    h.engine.fail(seg.id, "boom")
    assert h.statuses()[:2] == [ItemStatus.FAILED, ItemStatus.SKIPPED]
    assert h.launched[-1].id == other.id


def test_a_step_reporting_it_was_skipped_is_not_shown_as_done():
    h = Harness()
    first = h.engine.add(item("death_dynamics"))
    h.engine.start()
    h.engine.complete(first.id, skipped_reason="no dead column")
    assert first.status is ItemStatus.SKIPPED
    assert first.message == "no dead column"


def test_stop_after_current_step_leaves_the_rest_waiting():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    second = h.engine.add(item("track"))
    h.engine.start()
    h.engine.request_stop()
    h.engine.complete(first.id)
    assert second.status is ItemStatus.PENDING
    assert h.engine.running is False
    assert len(h.launched) == 1


def test_late_or_repeated_callbacks_are_ignored():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    second = h.engine.add(item("track"))
    h.engine.start()
    h.engine.complete(first.id)
    h.engine.complete(first.id)
    h.engine.fail(first.id, "late")
    assert first.status is ItemStatus.DONE
    assert second.status is ItemStatus.RUNNING


def test_precheck_skips_a_step_whose_input_vanished():
    h = Harness(precheck=lambda i: "no segments" if i.step_id == "track" else None)
    h.engine.add(item("track"))
    h.engine.start()
    assert h.statuses() == [ItemStatus.SKIPPED]
    assert h.launched == []
    assert h.finished == 1


def test_a_launch_that_raises_counts_as_failure():
    def boom(_item):
        raise RuntimeError("nope")

    engine = QueueEngine(launch=boom)
    first = engine.add(item("track"))
    engine.start()
    assert first.status is ItemStatus.FAILED
    assert first.message == "nope"
    assert engine.running is False


def test_start_retries_failed_and_skipped_steps_but_not_finished_ones():
    h = Harness()
    seg = h.engine.add(item("cellpose_segment", cts=("bcell",)))
    bad = h.engine.add(item("cellpose_segment"))
    h.engine.start()
    h.engine.complete(seg.id)
    h.engine.fail(bad.id, "boom")
    h.engine.start()
    assert h.launched[-1].id == bad.id
    assert seg.status is ItemStatus.DONE


def test_running_step_cannot_be_removed_and_finished_rows_can_be_cleared():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    second = h.engine.add(item("track"))
    h.engine.start()
    h.engine.remove([first.id])
    assert first in h.engine.items
    h.engine.complete(first.id)
    h.engine.clear_finished()
    assert h.engine.items == [second]


def test_nothing_new_starts_while_the_engine_is_held():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    h.engine.start()
    second = h.engine.add(item("track"))
    with h.engine.hold():  # the user is answering a question about the queue
        h.engine.complete(first.id)
        assert [i.id for i in h.launched] == [first.id]
    assert [i.id for i in h.launched] == [first.id, second.id]


def test_a_job_started_outside_the_queue_runs_first():
    h = Harness()
    manual = h.engine.adopt(item("cellpose_segment"))
    waiting = h.engine.add(item("track"))
    assert (h.engine.running, h.engine.current) == (True, manual)
    assert h.launched == []  # it is already running
    h.engine.complete(manual.id)
    assert [i.id for i in h.launched] == [waiting.id]


def test_an_adopted_job_goes_before_the_waiting_steps():
    h = Harness()
    waiting = h.engine.add(item("track"))
    manual = h.engine.adopt(item("cellpose_segment"))
    assert [i.id for i in h.engine.items] == [manual.id, waiting.id]


def test_additions_after_stop_wait_for_run_to_be_pressed():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    h.engine.start()
    h.engine.request_stop()
    added = h.engine.add(item("track"))
    h.engine.complete(first.id)
    assert h.engine.running is False
    assert h.engine.get(added.id).status is ItemStatus.PENDING


# ── STOPPED: the user stopped a step part-way (R-14, D10) ──────────────────────


def test_stopping_a_step_stops_the_whole_queue_and_leaves_its_dependents_waiting():
    h = Harness()
    seg = h.engine.add(item("cellpose_segment"))
    track = h.engine.add(item("track"))
    other = h.engine.add(item("cellpose_segment", cts=("bcell",)))
    h.engine.start()
    h.engine.stop_item(seg.id, "Stopped at s1 (3 of 20 timepoints)")
    assert seg.status is ItemStatus.STOPPED
    assert seg.message == "Stopped at s1 (3 of 20 timepoints)"
    assert track.status is ItemStatus.PENDING  # not SKIPPED as after a failure
    assert other.status is ItemStatus.PENDING  # the queue stops, it does not move on
    assert [i.id for i in h.launched] == [seg.id]
    assert (h.engine.running, h.engine.stop_requested, h.engine.current) == (False, False, None)
    assert h.finished == 1


def test_next_start_requeues_the_stopped_step_before_its_dependents():
    h = Harness()
    seg = h.engine.add(item("cellpose_segment"))
    track = h.engine.add(item("track"))
    h.engine.start()
    h.engine.stop_item(seg.id, "stopped")
    h.engine.start()
    assert [i.id for i in h.launched] == [seg.id, seg.id]
    assert (seg.status, seg.message) == (ItemStatus.RUNNING, "")
    h.engine.complete(seg.id)
    assert h.launched[-1].id == track.id
    h.engine.complete(track.id)
    assert h.statuses() == [ItemStatus.DONE, ItemStatus.DONE]


def test_reset_failed_requeues_stopped_steps_only_while_idle():
    h = Harness()
    seg = h.engine.add(item("cellpose_segment"))
    h.engine.start()
    h.engine.stop_item(seg.id, "stopped")
    h.engine.reset_failed()
    assert (seg.status, seg.message) == (ItemStatus.PENDING, "")

    h2 = Harness()
    a = h2.engine.add(item("cellpose_segment"))
    b = h2.engine.add(item("cellpose_segment", cts=("bcell",)))
    h2.engine.start()
    b.status = ItemStatus.STOPPED  # left over from an earlier run
    h2.engine.reset_failed()  # running: nothing changes
    assert (a.status, b.status) == (ItemStatus.RUNNING, ItemStatus.STOPPED)


def test_clear_finished_keeps_stopped_steps():
    h = Harness()
    done = h.engine.add(item("cellpose_segment", cts=("bcell",)))
    seg = h.engine.add(item("cellpose_segment"))
    track = h.engine.add(item("track"))
    h.engine.start()
    h.engine.complete(done.id)
    h.engine.stop_item(seg.id, "stopped")
    h.engine.clear_finished()
    assert h.engine.items == [seg, track]


def test_late_stop_report_is_ignored():
    h = Harness()
    first = h.engine.add(item("cellpose_segment"))
    second = h.engine.add(item("track"))
    h.engine.start()
    h.engine.complete(first.id)
    h.engine.stop_item(first.id, "late")
    assert first.status is ItemStatus.DONE
    assert second.status is ItemStatus.RUNNING
    assert h.engine.running is True


def test_stopping_an_adopted_job_stops_the_queue_and_leaves_waiting_steps():
    h = Harness()
    manual = h.engine.adopt(item("cellpose_segment"))
    waiting = h.engine.add(item("track"))
    h.engine.stop_item(manual.id, "stopped")
    assert manual.status is ItemStatus.STOPPED
    assert waiting.status is ItemStatus.PENDING
    assert h.engine.running is False
    assert h.launched == []
    assert h.finished == 1


def test_stop_reported_while_held_finishes_when_the_hold_ends():
    h = Harness()
    seg = h.engine.add(item("cellpose_segment"))
    h.engine.add(item("cellpose_segment", cts=("bcell",)))
    h.engine.start()
    with h.engine.hold():
        h.engine.stop_item(seg.id, "stopped")
        assert h.finished == 0
    assert h.engine.running is False
    assert h.finished == 1
    assert len(h.launched) == 1


def test_a_stopped_step_does_not_count_as_providing_its_outputs():
    seg = item("cellpose_segment")
    seg.status = ItemStatus.STOPPED
    track = item("track")
    assert missing_inputs([seg], track, exists=lambda a: False) == (track.io.requires[0][0],)
    seg.status = ItemStatus.PENDING
    assert missing_inputs([seg], track, exists=lambda a: False) == ()
