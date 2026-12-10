"""Order and prerequisite rules of the processing queue.

Qt-free.  Every queued step declares what it needs and what it (re)writes as
:class:`Artifact` values; the functions here decide where a new step may go,
which moves are allowed and which steps depend on which.

``exists`` is a callable ``Artifact -> bool`` answering "is this already on
disk?" (see :mod:`behav3d.core.queue_artifacts`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Artifact:
    """A piece of data a step reads or writes, e.g. the tracks of one cell type."""

    kind: str
    cell_type: str = ""


@dataclass(frozen=True)
class StepIO:
    """Inputs and outputs of one queued step.

    ``requires`` is a list of groups: every group is needed, any member of a
    group is enough.  ``uses`` are optional inputs, relevant for ordering only.
    ``modifies`` are artifacts rewritten (or left outdated) without being
    created.  An ``exclusive`` step cannot usefully be queued twice for the
    same output.
    """

    requires: Tuple[Tuple[Artifact, ...], ...] = ()
    uses: FrozenSet[Artifact] = frozenset()
    produces: FrozenSet[Artifact] = frozenset()
    modifies: FrozenSet[Artifact] = frozenset()
    exclusive: bool = False

    @property
    def consumes(self) -> FrozenSet[Artifact]:
        return self.uses | frozenset(a for group in self.requires for a in group)

    @property
    def rewrites(self) -> FrozenSet[Artifact]:
        return self.produces | self.modifies


class ItemStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "error"
    SKIPPED = "skipped"


@dataclass(eq=False)
class QueueItem:
    """One row of the queue, with the settings frozen when it was added."""

    id: int
    step_id: str
    params: dict
    io: StepIO
    status: ItemStatus = ItemStatus.PENDING
    message: str = ""
    note: str = ""
    elapsed: float = 0.0


class VerdictKind(Enum):
    OK = "ok"
    DUPLICATE = "duplicate"
    REPLACE = "replace"
    PLACE_BEFORE = "place_before"
    MISSING = "missing"


@dataclass(frozen=True)
class Verdict:
    """What to do with a step the user wants to add.

    ``index`` is where it goes; ``item`` the row it replaces or must precede;
    ``missing`` the inputs nobody provides; ``outdated`` the ids of running or
    finished rows that will need to be run again.
    """

    kind: VerdictKind
    index: int = 0
    item: Optional[QueueItem] = None
    missing: Tuple[Artifact, ...] = ()
    outdated: Tuple[int, ...] = ()


_PIXEL_CLASSIFIER = Artifact("classifier")
_DEAD_MASK = Artifact("dead_mask")

_FILTERED_CSV_REPORTS = (
    "death_dynamics", "multi_org_death", "interaction",
    "multi_org_interaction", "invasiveness",
)


def step_io(step_id: str, params: Mapping, cell_types: Sequence[str]) -> StepIO:
    """Inputs and outputs of *step_id* for the cell types it will process."""
    cts = [c for c in cell_types if c]

    def each(kind: str) -> FrozenSet[Artifact]:
        return frozenset(Artifact(kind, c) for c in cts)

    def need(*kinds: str) -> Tuple[Tuple[Artifact, ...], ...]:
        return tuple(tuple(Artifact(k, c) for k in kinds) for c in cts)

    if step_id == "train":
        return StepIO(produces=frozenset({_PIXEL_CLASSIFIER}), exclusive=True)
    if step_id == "segment":
        return StepIO(uses=frozenset({_PIXEL_CLASSIFIER}), produces=each("segments"),
                      exclusive=True)
    if step_id in ("cellpose_segment", "cellpose_sam_segment"):
        return StepIO(produces=each("segments"), exclusive=True)
    if step_id in ("apoc_segment", "convpaint_segment"):
        return StepIO(produces=each("segments") | {_DEAD_MASK}, exclusive=True)
    if step_id == "dead_mask":
        return StepIO(produces=frozenset({_DEAD_MASK}), exclusive=True)
    if step_id == "track":
        return StepIO(requires=need("segments"), produces=each("tracks"), exclusive=True)
    if step_id == "feature_extract":
        return StepIO(
            requires=need("tracks"),
            uses=each("segments") | {_DEAD_MASK},
            produces=each("features"),
            modifies=each("filtered"),
            exclusive=True,
        )
    if step_id == "active_killing":
        # Its columns are picked up by filtering, so it has to run before it.
        return StepIO(requires=need("features"), produces=each("killing"))
    if step_id == "filter":
        return StepIO(requires=need("features"), uses=each("killing"),
                      produces=each("filtered"), exclusive=True)
    if step_id in _FILTERED_CSV_REPORTS:
        return StepIO(requires=need("filtered"))
    if step_id == "sc_state_cluster":
        return StepIO(requires=need("filtered", "features"), produces=each("state_full"),
                      exclusive=True)
    if step_id == "sc_track_cluster":
        requires = (need("state_full") if params.get("needs_states", True)
                    else need("filtered", "features"))
        return StepIO(requires=requires, produces=each("track_model"), exclusive=True)
    raise ValueError(f"Unknown queue step: {step_id}")


_USABLE = (ItemStatus.PENDING, ItemStatus.RUNNING, ItemStatus.DONE)


def missing_inputs(before: Iterable[QueueItem], new: QueueItem,
                   exists: Callable[[Artifact], bool]) -> Tuple[Artifact, ...]:
    """First alternative of every input group of *new* that nothing provides."""
    provided = {a for item in before if item.status in _USABLE for a in item.io.produces}
    return tuple(
        group[0] for group in new.io.requires
        if not any(a in provided or exists(a) for a in group)
    )


def _outdates(later: QueueItem, earlier: QueueItem) -> bool:
    """True if running *later* after *earlier* leaves *earlier*'s result outdated."""
    return bool(later.io.rewrites & earlier.io.consumes)


def assess(items: Sequence[QueueItem], new: QueueItem,
           exists: Callable[[Artifact], bool], *, running: bool = False) -> Verdict:
    """Decide whether and where *new* can be added to *items*."""
    for item in items:
        if (item.status in (ItemStatus.PENDING, ItemStatus.RUNNING)
                and item.step_id == new.step_id
                and item.params == new.params and item.io == new.io):
            return Verdict(VerdictKind.DUPLICATE, item=item)

    if new.io.exclusive:
        for index, item in enumerate(items):
            if (item.status is ItemStatus.PENDING and item.step_id == new.step_id
                    and item.io.produces & new.io.produces):
                return Verdict(VerdictKind.REPLACE, index=index, item=item)

    index, blocker = len(items), None
    for position, item in enumerate(items):
        if item.status is ItemStatus.PENDING and _outdates(new, item):
            index, blocker = position, item
            break

    missing = missing_inputs(items[:index], new, exists)
    if missing:
        return Verdict(VerdictKind.MISSING, index=index, missing=missing)
    if blocker is not None:
        return Verdict(VerdictKind.PLACE_BEFORE, index=index, item=blocker)

    outdated: Tuple[int, ...] = ()
    if running:
        outdated = tuple(
            i.id for i in items
            if i.status in (ItemStatus.RUNNING, ItemStatus.DONE) and _outdates(new, i)
        )
    return Verdict(VerdictKind.OK, index=index, outdated=outdated)


def _order_problems(items: Sequence[QueueItem],
                    exists: Callable[[Artifact], bool]) -> set:
    problems = set()
    for index, item in enumerate(items):
        if item.status is not ItemStatus.PENDING:
            continue
        if missing_inputs(items[:index], item, exists):
            problems.add(("missing", item.id))
        for earlier in items[:index]:
            if earlier.status is ItemStatus.PENDING and _outdates(item, earlier):
                problems.add(("outdates", item.id, earlier.id))
    return problems


def can_move(items: Sequence[QueueItem], item_id: int, delta: int,
             exists: Callable[[Artifact], bool]) -> Optional[str]:
    """``None`` if the row may move by *delta* places, otherwise why not."""
    index = next((i for i, item in enumerate(items) if item.id == item_id), None)
    if index is None:
        return "That step is no longer in the queue."
    target = index + delta
    if not 0 <= target < len(items):
        return "The step is already at the end of the list."
    if (items[index].status is not ItemStatus.PENDING
            or items[target].status is not ItemStatus.PENDING):
        return "Only steps that are still waiting can be moved."
    reordered = list(items)
    reordered[index], reordered[target] = reordered[target], reordered[index]
    if _order_problems(reordered, exists) - _order_problems(items, exists):
        return "One of these steps needs the result of the other, so their order is fixed."
    return None


def dependents_of(items: Sequence[QueueItem], item_id: int,
                  exists: Callable[[Artifact], bool]) -> List[QueueItem]:
    """Waiting steps that could no longer run if the given row were removed."""
    items = list(items)
    remaining = [i for i in items if i.id != item_id]
    found: List[QueueItem] = []
    while True:
        broken = [
            item for index, item in enumerate(remaining)
            if item.status is ItemStatus.PENDING
            and missing_inputs(remaining[:index], item, exists)
            and not missing_inputs(items[:items.index(item)], item, exists)
        ]
        if not broken:
            return sorted(found, key=items.index)
        found.extend(broken)
        remaining = [i for i in remaining if i not in broken]


def consumers_of(items: Sequence[QueueItem], failed: QueueItem) -> List[QueueItem]:
    """Waiting steps that cannot run because *failed* did not finish.

    Optional inputs and inputs with an untouched alternative do not count. The
    pixel classifier does: segmenting with the previous one would mislead.
    """
    broken = set(failed.io.rewrites)
    found: List[QueueItem] = []
    for item in items:
        if item is failed or item.status is not ItemStatus.PENDING:
            continue
        lost = any(all(a in broken for a in group) for group in item.io.requires)
        if lost or _PIXEL_CLASSIFIER in (item.io.uses & broken):
            found.append(item)
            broken |= item.io.rewrites
    return found
