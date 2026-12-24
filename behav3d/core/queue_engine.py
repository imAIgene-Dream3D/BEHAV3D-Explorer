"""Run state machine of the processing queue.  Qt-free.

Rows are identified by a stable id, so steps can be added, inserted or removed
while one is running.  ``launch(item)`` starts a step and returns at once; the
owner reports the outcome with :meth:`QueueEngine.complete`,
:meth:`QueueEngine.fail` or :meth:`QueueEngine.stop_item`.
"""

from __future__ import annotations

import itertools
import time
from contextlib import contextmanager
from typing import Callable, Iterable, List, Optional

from behav3d.core.queue_model import ItemStatus, QueueItem, consumers_of


class QueueEngine:
    def __init__(
        self,
        launch: Callable[[QueueItem], None],
        *,
        precheck: Optional[Callable[[QueueItem], Optional[str]]] = None,
        on_change: Optional[Callable[[], None]] = None,
        on_finished: Optional[Callable[[], None]] = None,
        defer: Callable[[Callable[[], None]], None] = lambda fn: fn(),
    ) -> None:
        self._launch = launch
        self._precheck = precheck
        self._on_change = on_change
        self._on_finished = on_finished
        self._defer = defer
        self._ids = itertools.count(1)
        self.items: List[QueueItem] = []
        self.running = False
        self.stop_requested = False
        self._current: Optional[int] = None
        self._started_at = 0.0
        self._held = 0

    # ── editing ───────────────────────────────────────────────────────────

    def _changed(self) -> None:
        if self._on_change:
            self._on_change()

    def get(self, item_id: int) -> Optional[QueueItem]:
        return next((i for i in self.items if i.id == item_id), None)

    @property
    def current(self) -> Optional[QueueItem]:
        return None if self._current is None else self.get(self._current)

    def add(self, item: QueueItem, index: Optional[int] = None) -> QueueItem:
        item.id = next(self._ids)
        self.items.insert(len(self.items) if index is None else index, item)
        self._changed()
        return item

    def remove(self, item_ids: Iterable[int]) -> None:
        drop = set(item_ids) - {self._current}
        self.items = [i for i in self.items if i.id not in drop]
        self._changed()

    def move(self, item_id: int, delta: int) -> None:
        item = self.get(item_id)
        if item is None:
            return
        index = self.items.index(item)
        target = index + delta
        if 0 <= target < len(self.items):
            self.items[index], self.items[target] = self.items[target], self.items[index]
            self._changed()

    def clear(self) -> None:
        if not self.running:
            self.items = []
            self._changed()

    def clear_finished(self) -> None:
        # A stopped step is not finished: it runs again on the next start.
        keep = (ItemStatus.PENDING, ItemStatus.RUNNING, ItemStatus.STOPPED)
        self.items = [i for i in self.items if i.status in keep]
        self._changed()

    # ── running ───────────────────────────────────────────────────────────

    def reset_failed(self) -> None:
        """Put failed, skipped and stopped steps back in line (only while idle)."""
        if self.running:
            return
        again = (ItemStatus.FAILED, ItemStatus.SKIPPED, ItemStatus.STOPPED)
        retry = [i for i in self.items if i.status in again]
        for item in retry:
            item.status, item.message = ItemStatus.PENDING, ""
        if retry:
            self._changed()

    def start(self) -> None:
        """Run every waiting step; failed, skipped and stopped ones are tried again."""
        if self.running:
            return
        self.reset_failed()
        if not any(i.status is ItemStatus.PENDING for i in self.items):
            return
        self.running = True
        self.stop_requested = False
        self._changed()
        self._defer(self._advance)

    @contextmanager
    def hold(self):
        """Start nothing new while the caller is deciding about the queue."""
        self._held += 1
        try:
            yield
        finally:
            self._held -= 1
            if not self._held:
                self._defer(self._advance)

    def adopt(self, item: QueueItem) -> QueueItem:
        """Take a job that is already running as the current step."""
        index = next((i for i, other in enumerate(self.items)
                      if other.status is ItemStatus.PENDING), len(self.items))
        item.status = ItemStatus.RUNNING
        self.running, self.stop_requested = True, False
        item.id = next(self._ids)
        self.items.insert(index, item)
        self._current, self._started_at = item.id, time.time()
        self._changed()
        return item

    def request_stop(self) -> None:
        """Finish the current step, then leave the rest waiting."""
        if self.running:
            self.stop_requested = True
            self._changed()

    def _advance(self) -> None:
        if not self.running or self._current is not None or self._held:
            return
        item = next((i for i in self.items if i.status is ItemStatus.PENDING), None)
        if item is None or self.stop_requested:
            self._finish()
            return
        reason = self._precheck(item) if self._precheck else None
        self._current = item.id
        self._started_at = time.time()
        if reason:
            self._settle(item.id, ItemStatus.SKIPPED, reason)
            return
        item.status, item.message, item.note = ItemStatus.RUNNING, "", ""
        self._changed()
        try:
            self._launch(item)
        except Exception as exc:
            self._settle(item.id, ItemStatus.FAILED, str(exc))

    def complete(self, item_id: int, skipped_reason: Optional[str] = None) -> None:
        if skipped_reason:
            self._settle(item_id, ItemStatus.SKIPPED, skipped_reason)
        else:
            self._settle(item_id, ItemStatus.DONE, "")

    def fail(self, item_id: int, error: str) -> None:
        self._settle(item_id, ItemStatus.FAILED, str(error))

    def stop_item(self, item_id: int, message: str) -> None:
        """The user stopped the current step part-way: stop the whole queue.

        The step becomes STOPPED and the steps that depend on it stay waiting,
        so the next start re-queues it and carries on from there.
        """
        self._settle(item_id, ItemStatus.STOPPED, str(message))

    def _settle(self, item_id: int, status: ItemStatus, message: str) -> None:
        if item_id != self._current:
            return  # late or repeated callback
        self._current = None
        item = self.get(item_id)
        item.status, item.message = status, message
        item.elapsed = time.time() - self._started_at
        if status is ItemStatus.STOPPED:
            self.stop_requested = True  # _advance then finishes the run
        elif status is not ItemStatus.DONE:
            for dependent in consumers_of(self.items, item):
                dependent.status = ItemStatus.SKIPPED
                dependent.message = "A step it depends on did not finish."
        self._changed()
        self._defer(self._advance)

    def _finish(self) -> None:
        self.running = False
        self.stop_requested = False
        self._changed()
        if self._on_finished:
            self._on_finished()
