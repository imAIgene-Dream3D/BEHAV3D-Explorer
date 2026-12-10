"""Order and prerequisite rules of the processing queue (no Qt, no disk)."""

from behav3d.core.queue_model import (
    Artifact,
    ItemStatus,
    QueueItem,
    VerdictKind,
    assess,
    can_move,
    consumers_of,
    dependents_of,
    step_io,
)

T, B = "tcell", "bcell"


def make(step_id, cts=(T,), params=None, item_id=0, status=ItemStatus.PENDING):
    return QueueItem(
        id=item_id,
        step_id=step_id,
        params=dict(params or {}),
        io=step_io(step_id, params or {}, list(cts)),
        status=status,
    )


def disk(*artifacts):
    present = set(artifacts)
    return lambda artifact: artifact in present


def segments(ct=T):
    return Artifact("segments", ct)


def test_step_with_its_input_on_disk_is_appended():
    verdict = assess([], make("track"), disk(segments()))
    assert verdict.kind is VerdictKind.OK
    assert verdict.index == 0


def test_step_whose_input_is_neither_on_disk_nor_queued_is_missing():
    verdict = assess([], make("track"), disk())
    assert verdict.kind is VerdictKind.MISSING
    assert verdict.missing == (segments(),)


def test_input_produced_earlier_in_the_queue_counts():
    queued = [make("cellpose_segment", item_id=1)]
    verdict = assess(queued, make("track"), disk())
    assert verdict.kind is VerdictKind.OK
    assert verdict.index == 1


def test_any_of_inputs_is_enough():
    verdict = assess([], make("sc_state_cluster"), disk(Artifact("features", T)))
    assert verdict.kind is VerdictKind.OK


def test_segmentation_after_waiting_tracking_is_offered_before_it():
    queued = [make("track", item_id=1)]
    verdict = assess(queued, make("cellpose_segment"), disk(segments()))
    assert verdict.kind is VerdictKind.PLACE_BEFORE
    assert verdict.index == 0
    assert verdict.item.id == 1


def test_feature_extraction_after_waiting_filtering_is_offered_before_it():
    queued = [make("filter", item_id=1)]
    on_disk = disk(Artifact("tracks", T), Artifact("features", T))
    verdict = assess(queued, make("feature_extract"), on_disk)
    assert verdict.kind is VerdictKind.PLACE_BEFORE
    assert verdict.item.id == 1


def test_active_killing_after_waiting_filtering_is_offered_before_it():
    queued = [make("filter", item_id=1)]
    new = make("active_killing", params={"immune_type": T})
    verdict = assess(queued, new, disk(Artifact("features", T)))
    assert verdict.kind is VerdictKind.PLACE_BEFORE


def test_same_pair_on_two_cell_types_has_no_order_constraint():
    queued = [make("track", cts=(T,), item_id=1)]
    verdict = assess(queued, make("cellpose_segment", cts=(B,)), disk(segments(T)))
    assert verdict.kind is VerdictKind.OK
    assert verdict.index == 1


def test_affected_step_already_running_needs_confirmation_and_is_flagged():
    queued = [make("track", item_id=1, status=ItemStatus.RUNNING)]
    verdict = assess(queued, make("cellpose_segment"), disk(segments()), running=True)
    assert verdict.kind is VerdictKind.OK
    assert verdict.index == 1
    assert verdict.outdated == (1,)


def test_finished_rows_do_not_matter_when_the_queue_is_idle():
    queued = [make("track", item_id=1, status=ItemStatus.DONE)]
    verdict = assess(queued, make("cellpose_segment"), disk(segments()), running=False)
    assert verdict.kind is VerdictKind.OK
    assert verdict.outdated == ()


def test_second_clustering_of_a_cell_type_offers_to_replace_the_waiting_one():
    queued = [make("sc_state_cluster", params={"n": 3}, item_id=1)]
    new = make("sc_state_cluster", params={"n": 5})
    verdict = assess(queued, new, disk(Artifact("features", T)))
    assert verdict.kind is VerdictKind.REPLACE
    assert verdict.item.id == 1


def test_identical_waiting_step_is_a_duplicate():
    queued = [make("track", item_id=1)]
    assert assess(queued, make("track"), disk(segments())).kind is VerdictKind.DUPLICATE


def test_same_report_with_other_settings_can_be_queued_twice():
    first = make("death_dynamics", params={"group_cols": ["a"]}, item_id=1)
    second = make("death_dynamics", params={"group_cols": ["b"]})
    verdict = assess([first], second, disk(Artifact("filtered", T)))
    assert verdict.kind is VerdictKind.OK


def test_a_finished_step_can_be_queued_again():
    queued = [make("track", item_id=1, status=ItemStatus.DONE)]
    assert assess(queued, make("track"), disk(segments())).kind is VerdictKind.OK


def test_failed_producer_does_not_satisfy_a_requirement():
    queued = [make("cellpose_segment", item_id=1, status=ItemStatus.FAILED)]
    assert assess(queued, make("track"), disk()).kind is VerdictKind.MISSING


def test_moving_a_consumer_above_its_producer_is_refused():
    items = [make("cellpose_segment", item_id=1), make("track", item_id=2)]
    assert can_move(items, 2, -1, disk()) is not None
    assert can_move(items, 1, +1, disk()) is not None


def test_moving_independent_steps_is_allowed():
    items = [
        make("cellpose_segment", cts=(T,), item_id=1),
        make("cellpose_segment", cts=(B,), item_id=2),
    ]
    assert can_move(items, 2, -1, disk()) is None


def test_running_or_finished_rows_cannot_be_moved_past():
    items = [
        make("cellpose_segment", cts=(T,), item_id=1, status=ItemStatus.RUNNING),
        make("cellpose_segment", cts=(B,), item_id=2),
    ]
    assert can_move(items, 2, -1, disk()) is not None


def test_dependents_of_a_removed_producer_are_listed_transitively():
    items = [
        make("cellpose_segment", item_id=1),
        make("track", item_id=2),
        make("feature_extract", item_id=3),
    ]
    assert [i.id for i in dependents_of(items, 1, disk())] == [2, 3]


def test_removing_a_producer_whose_output_is_on_disk_leaves_dependents_alone():
    items = [make("cellpose_segment", item_id=1), make("track", item_id=2)]
    assert dependents_of(items, 1, disk(segments())) == []


def test_consumers_of_a_failed_step_include_those_with_old_output_on_disk():
    items = [
        make("cellpose_segment", item_id=1),
        make("track", item_id=2),
        make("feature_extract", item_id=3),
        make("cellpose_segment", cts=(B,), item_id=4),
    ]
    assert [i.id for i in consumers_of(items, items[0])] == [2, 3]


def test_all_cell_types_segmentation_covers_each_cell_type():
    queued = [make("apoc_segment", cts=(T, B), item_id=1)]
    verdict = assess(queued, make("track", cts=(T, B)), disk())
    assert verdict.kind is VerdictKind.OK


def test_track_clustering_inputs_depend_on_the_method():
    on_disk = disk(Artifact("features", T))
    states = make("sc_track_cluster", params={"needs_states": True})
    plain = make("sc_track_cluster", params={"needs_states": False})
    assert assess([], states, on_disk).kind is VerdictKind.MISSING
    assert assess([], plain, on_disk).kind is VerdictKind.OK


def test_active_killing_goes_before_filtering():
    on_disk = disk(Artifact("features", "tcell"))
    killing = make("active_killing", ["tcell"])
    filtering = make("filter", ["tcell"], item_id=2)

    assert assess([killing], filtering, on_disk).kind is VerdictKind.OK
    assert assess([filtering], killing, on_disk).kind is VerdictKind.PLACE_BEFORE


def test_a_failed_optional_input_does_not_skip_a_step():
    dead = make("dead_mask", [], item_id=1)
    features = make("feature_extract", ["tcell"], item_id=2)

    assert consumers_of([dead, features], dead) == []


def test_failed_filtering_leaves_steps_that_can_use_raw_features():
    filtering = make("filter", ["tcell"], item_id=1)
    states = make("sc_state_cluster", ["tcell"], item_id=2)
    report = make("death_dynamics", ["tcell"], item_id=3)

    assert consumers_of([filtering, states, report], filtering) == [report]
