"""Shared background-execution helpers for the BEHAV3D napari plugin.

Mirrors the pattern established by
:mod:`behav3d.napari._segment_editor` (see ``_EditWorker`` /
``_run_operation_async``) and makes it reusable from the Segmentation,
Tracking, Feature Extraction, and Filtering tabs.

Three concerns are packaged here:

1. :class:`_AsyncWorker` – a generic ``QObject`` that executes an arbitrary
   callable in a ``QThread`` and exposes ``done`` / ``failed`` / ``finished``
   / ``progress`` Qt signals.  The callable is invoked with an optional
   ``progress_cb`` keyword which, when called by the backend, drives both
   the in-tab progress widget and the napari activity-dock entry.

2. :class:`BackgroundOperation` – per-owner-widget orchestrator.  Wires
   the worker up to a :class:`ProgressBarRow`, manages the napari
   activity-dock entry, disables/restores a set of buttons while running,
   and routes ``done`` / ``failed`` back to the Qt thread.

3. :class:`ProgressBarRow` – the tiny ``QProgressBar`` + status ``QLabel``
   row each tab embeds once and reuses across operations.  Has explicit
   ``start`` / ``set_busy`` / ``update`` / ``finish`` helpers so calling
   code stays terse.

A :class:`ThreadSafeLogger` helper is included so backend functions that
accept a ``log_callback=`` can keep writing to the GUI ``QTextEdit`` from
the worker thread without touching Qt widgets directly.

This module is imported only by the Qt-based napari plugin tabs.  It is
intentionally **not** referenced by ``behav3d/widgets/*`` (the notebook
ipywidgets layer) so notebook behaviour is unaffected.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import traceback
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from behav3d.core.qt_events import pump_events
from qtpy.QtCore import QEvent, QObject, QThread, QTimer, Qt, Signal
from qtpy.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QWidget,
)

try:
    from napari.utils import progress as _NapariProgress
except Exception:  # pragma: no cover - napari < 0.5 or import error fallback
    _NapariProgress = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


__all__ = [
    "ProgressBarRow",
    "BackgroundOperation",
    "ThreadSafeLogger",
    "make_activity_progress",
    "detach_from_tqdm_terminal",
    "update_activity_progress",
    "close_activity_progress",
    "show_napari_activity_panel",
    "hide_napari_activity_panel",
    "fire_extra_callback",
    "any_background_work",
    "background_work_descriptions",
    "busy_notifier",
    "begin_busy",
    "busy_scope",
    "end_busy",
    "install_busy_guard",
    "queue_dispatch",
    "redispatch_to_gui_thread",
    "set_queue_active",
    "refuse_if_busy",
    "warn_if_busy",
]


def guarded(on_done, on_failed):
    """Report an exception in a completion handler instead of losing it.

    A queued step waits for a callback, so a handler that raises would leave the
    queue running for ever.
    """
    def _run(result):
        try:
            on_done(result)
        except Exception as exc:
            traceback.print_exc()
            on_failed(str(exc))
    return _run


def fire_extra_callback(extra_callbacks, key: str, *args) -> None:
    """Best-effort fire of ``extra_callbacks[key](*args)``.

    The processing queue plumbs ``extra_callbacks={"on_done": cb,
    "on_failed": cb, "progress": cb}`` through every Run-batch method.
    Each method invokes this helper at the same point as its existing
    on_done / on_failed wrappers.  Default ``None`` keeps GUI / notebook
    behaviour untouched; bad callbacks never propagate.
    """
    if not extra_callbacks:
        return
    cb = extra_callbacks.get(key)
    if cb is None:
        return
    try:
        cb(*args)
    except Exception:
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Global "is something running?" state
# ---------------------------------------------------------------------------
# The helpers below combine the busy state of all live BackgroundOperations
# (on any tab), so the UI can warn before a second heavy job starts. They are
# computed on demand (no separate registry), with two opt-outs:
#
# * ``silent=True`` instances (automatic background scans/preloads) are never
#   counted as "work the user must wait for" and are never blocked themselves.
#   ``notify=True`` on top of that makes such a scan *visible*: it is listed in
#   the main widget's banner (see :func:`informational_work_descriptions`) as
#   "loading in the background, you can keep working", but still never blocks
#   anything -- read-only loads whose results arrive via GUI-thread callbacks.
# * the Processing Queue marks itself active (so tab switches / selectors / run
#   buttons that call :func:`warn_if_busy` are refused while it runs) and wraps
#   each step dispatch in :func:`queue_dispatch`, so a queue step can start
#   while the previous step's chained follow-up is still finishing.
#   ``BackgroundOperation.run`` itself deliberately does NOT treat the queue's
#   mere "active" flag as busy: queue steps may legitimately start work after
#   an event-loop hop, outside :func:`queue_dispatch`, and refusing those would
#   hang the queue. Only genuinely *running* operations block a run.

_INSTANCES: "weakref.WeakSet[BackgroundOperation]" = weakref.WeakSet()
_queue_active_count = 0
_queue_dispatch_depth = 0
_warning_open = False


class _BusyNotifier(QObject):
    """Emits ``changed()`` whenever any operation starts or stops."""

    changed = Signal()


_notifier: Optional[_BusyNotifier] = None


def _alive(obj) -> bool:
    """False if ``obj``'s underlying C++ QObject has been deleted.

    Process-wide helper QObjects live in module globals, but Qt can still
    destroy them underneath us (observed after a QApplication is torn down and
    re-created, e.g. across test modules), after which any use raises
    ``RuntimeError: wrapped C/C++ object ... has been deleted``.
    """
    if obj is None:
        return False
    try:
        obj.objectName()
        return True
    except RuntimeError:
        return False


def busy_notifier() -> _BusyNotifier:
    """Return the process-wide :class:`_BusyNotifier` (created lazily, and
    re-created if Qt deleted the previous one). GUI thread only."""
    global _notifier
    if not _alive(_notifier):
        _notifier = _BusyNotifier()
    return _notifier


def _emit_busy_changed() -> None:
    try:
        busy_notifier().changed.emit()
    except Exception:
        pass


_failure_count = 0


def failure_count() -> int:
    """How many operations have failed so far (silent ones not counted)."""
    return _failure_count


def set_queue_active(active: bool) -> None:
    """Called by the Processing Queue when a queue run starts / ends."""
    global _queue_active_count
    _queue_active_count = max(0, _queue_active_count + (1 if active else -1))
    _emit_busy_changed()


@contextmanager
def queue_dispatch():
    """Mark runs started inside this block as queue-driven (never blocked)."""
    global _queue_dispatch_depth
    _queue_dispatch_depth += 1
    try:
        yield
    finally:
        _queue_dispatch_depth -= 1


def background_work_descriptions(exclude: Optional["BackgroundOperation"] = None,
                                 *, include_queue: bool = True) -> List[str]:
    """Human-readable descriptions of everything the user would have to wait for.

    Silent (automatic) operations are not listed. A cancelled run whose thread
    hasn't stopped yet (a "zombie") still counts: it's still executing backend
    code.
    """
    out: List[str] = []
    for op in list(_INSTANCES):
        if exclude is not None and op is exclude:
            # An instance may restart itself right after cancel() even if its
            # old thread is still winding down (documented contract, see
            # cancel()); only *other* instances' lingering work blocks it.
            continue
        try:
            if op.silent:
                continue
            out.extend(op._busy_descriptions())
        except RuntimeError:
            # Underlying C++ QObject already deleted.
            continue
    out.extend(_live_scope_descriptions())
    if include_queue and _queue_active_count > 0:
        out.append("Processing queue")
    return out


def informational_work_descriptions() -> List[str]:
    """Descriptions of running ``silent`` operations that asked to be shown
    (``notify=True``): automatic loads the user may like to know about but never
    has to wait for. Not counted by :func:`any_background_work`."""
    out: List[str] = []
    for op in list(_INSTANCES):
        try:
            if op.silent and op.notify:
                out.extend(op._busy_descriptions())
        except RuntimeError:
            continue
    return out


def any_background_work(exclude: Optional["BackgroundOperation"] = None,
                        *, include_queue: bool = True) -> bool:
    return bool(background_work_descriptions(exclude, include_queue=include_queue))


def _dialogs_suppressed() -> bool:
    return os.environ.get("BEHAV3D_NO_BUSY_DIALOG", "") not in ("", "0", "false", "False")


def _show_busy_warning(parent, descriptions: Sequence[str], what: str) -> None:
    """Pop a single non-stacking 'please wait' dialog."""
    global _warning_open
    if _warning_open:
        return
    _warning_open = True
    try:
        from qtpy.QtWidgets import QMessageBox

        shown = list(dict.fromkeys(str(d) for d in descriptions))[:6]
        bullets = "\n".join(f"  • {d}" for d in shown)
        text = (
            f"Something is still running in the background:\n\n{bullets}\n\n"
            f"Please wait for it to finish before {what}. "
            "Starting another job or switching tabs while it runs can crash the app."
        )
        logger.info("Busy guard blocked an action (%s): %s", what, shown)
        box_parent = parent if isinstance(parent, QWidget) else None
        QMessageBox.warning(box_parent, "Please wait — something is running", text)
    finally:
        _warning_open = False


def warn_if_busy(parent=None, what: str = "starting something else",
                 *, exclude: Optional["BackgroundOperation"] = None,
                 include_queue: bool = True) -> bool:
    """Warn the user and return ``True`` when background work is in progress.

    Call at the top of any click handler that starts work or triggers a load::

        if warn_if_busy(self, "loading metadata"):
            return

    Returns ``False`` (and shows nothing) when idle. Never raises.
    """
    try:
        descriptions = background_work_descriptions(exclude, include_queue=include_queue)
    except Exception:
        return False
    if not descriptions:
        return False
    if _dialogs_suppressed():
        logger.info("Busy guard blocked an action (%s): %s", what, descriptions)
    else:
        _show_busy_warning(parent, descriptions, what)
    return True


def refuse_if_busy(parent=None, what: str = "starting something else",
                   *, bg: Optional["BackgroundOperation"] = None,
                   extra_callbacks=None) -> bool:
    """Call first in a Run handler, before any dialog or state change.

    Same check as :func:`warn_if_busy` (queue included, ``bg`` excluded so a
    panel can restart right after cancelling its own job), but also reports
    ``on_failed("busy")`` to ``extra_callbacks`` so a queued caller is never
    left waiting.  Returns ``True`` when the caller must stop::

        if refuse_if_busy(self, "starting segmentation", bg=self._bg):
            return

    ``BackgroundOperation.run`` keeps its own guard as a backstop, but that
    only fires after any skip/overwrite prompt has been answered.
    """
    if warn_if_busy(parent, what, exclude=bg):
        fire_extra_callback(extra_callbacks, "on_failed", "busy")
        return True
    return False


class _ScopeToken:
    __slots__ = ("desc", "alive")

    def __init__(self, desc: str, alive: Optional[Callable[[], bool]] = None) -> None:
        self.desc = desc
        self.alive = alive


_SCOPES: List[_ScopeToken] = []


def begin_busy(desc: str, alive: Optional[Callable[[], bool]] = None) -> _ScopeToken:
    """Mark non-BackgroundOperation work (e.g. a plain ``QThread``) as busy.

    ``alive`` is an optional zero-arg callable (typically ``thread.isRunning``).
    When given, the token stops counting as soon as it returns ``False``, so a
    missed :func:`end_busy` (a worker that never emitted its finished signal)
    can never leave the app permanently "busy". Pair with :func:`end_busy`.
    """
    token = _ScopeToken(desc, alive)
    _SCOPES.append(token)
    _emit_busy_changed()
    return token


def end_busy(token: Optional[_ScopeToken]) -> None:
    """Release a token from :func:`begin_busy`. Idempotent; ``None`` is ignored."""
    if token is None:
        return
    try:
        _SCOPES.remove(token)
    except ValueError:
        return
    _emit_busy_changed()


@contextmanager
def busy_scope(desc: str):
    """Context-manager form of :func:`begin_busy` / :func:`end_busy`."""
    token = begin_busy(desc)
    try:
        yield token
    finally:
        end_busy(token)


def _live_scope_descriptions() -> List[str]:
    out: List[str] = []
    for token in list(_SCOPES):
        if token.alive is not None:
            try:
                alive = bool(token.alive())
            except Exception:  # e.g. C++ object already deleted
                alive = False
            if not alive:
                try:
                    _SCOPES.remove(token)
                except ValueError:
                    pass
                continue
        out.append(token.desc)
    return out


# ---------------------------------------------------------------------------
# Interaction guard for tab bars / combo boxes
# ---------------------------------------------------------------------------
class _BusyGuardFilter(QObject):
    """Swallow user interaction with a tab bar or combo box while work runs.

    Used for controls whose *change* triggers a load or a ``showEvent`` import
    (main tabs, the Single Cell cell-type selector, ...). Only real user input is
    intercepted (mouse press / wheel / navigation keys); programmatic changes
    (``setCurrentIndex`` from the queue, assistant, "go to tab" links) are not
    events and pass through untouched.

    Swallow-only on purpose: never re-sends events (a previous app-wide filter
    that re-sent wheel events caused a native stack-overflow crash -- see
    ``core/qt_help.py``).
    """

    _NAV_KEYS = None

    def __init__(self, target: QWidget, owner: QWidget, what: str, tab_widget=None) -> None:
        super().__init__(target)
        self._target = target
        self._owner = owner
        self._what = what
        self._tab_widget = tab_widget  # QTabWidget when guarding its tab bar
        if _BusyGuardFilter._NAV_KEYS is None:
            _BusyGuardFilter._NAV_KEYS = {
                Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down,
                Qt.Key_Home, Qt.Key_End, Qt.Key_PageUp, Qt.Key_PageDown,
                Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter,
            }
        target.installEventFilter(self)

    def _busy(self) -> bool:
        try:
            return any_background_work()
        except Exception:
            return False

    def _warn_later(self) -> None:
        owner, what = self._owner, self._what
        QTimer.singleShot(0, lambda: warn_if_busy(owner, what))

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        try:
            et = event.type()
            if et in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
                if event.button() != Qt.LeftButton or not self._busy():
                    return False
                if self._tab_widget is not None:
                    pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
                    idx = self._tab_widget.tabBar().tabAt(pos)
                    if idx < 0 or idx == self._tab_widget.currentIndex():
                        return False  # clicking the current tab / empty space: harmless
                self._warn_later()
                return True
            if et == QEvent.Wheel:
                # Silent: the wheel would change the selection, the status
                # indicator already says why it is held.
                return self._busy()
            if et == QEvent.KeyPress and event.key() in self._NAV_KEYS:
                return self._busy()
        except Exception:
            return False
        return False


def install_busy_guard(target: QWidget, owner: Optional[QWidget] = None,
                       what: str = "changing this") -> Optional[QObject]:
    """Block user interaction with ``target`` while background work runs.

    ``target`` may be a ``QTabWidget`` (its tab bar is guarded; clicking the
    already-current tab is allowed), a ``QComboBox`` or a button. Returns the filter
    object (parented to the target) or ``None`` if the target type is
    unsupported. Never raises.
    """
    try:
        from qtpy.QtWidgets import QAbstractButton, QComboBox, QTabWidget

        owner = owner if owner is not None else target
        if isinstance(target, QTabWidget):
            return _BusyGuardFilter(target.tabBar(), owner, what, tab_widget=target)
        if isinstance(target, (QComboBox, QAbstractButton)):
            return _BusyGuardFilter(target, owner, what)
    except Exception:
        logger.debug("install_busy_guard failed", exc_info=True)
    return None


# ---------------------------------------------------------------------------
# GUI-thread marshalling
# ---------------------------------------------------------------------------
class _GuiInvoker(QObject):
    """Runs ``fn(*args)`` payloads on the thread this object lives in (the GUI
    thread), however they were emitted. Must be created on the GUI thread."""

    invoke = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.invoke.connect(self._run, Qt.QueuedConnection)

    def _run(self, payload) -> None:
        fn, args = payload
        try:
            fn(*args)
        except Exception:
            traceback.print_exc()


_gui_invoker: Optional[_GuiInvoker] = None


def _ensure_gui_invoker() -> Optional[_GuiInvoker]:
    """(Re)create the invoker if missing or deleted. GUI thread only -- the
    object's thread affinity is the thread that creates it."""
    global _gui_invoker
    if not _alive(_gui_invoker) and _on_gui_thread():
        _gui_invoker = _GuiInvoker()
    return _gui_invoker


def _on_gui_thread() -> bool:
    app = QApplication.instance()
    return app is None or QThread.currentThread() is app.thread()


def redispatch_to_gui_thread(fn: Callable[..., Any], *args: Any) -> bool:
    """Guard for GUI-only methods that background workers also call.

    Put at the top of a method that touches widgets (e.g. a ``_log`` that does
    ``QTextEdit.append``)::

        def _log(self, msg):
            if redispatch_to_gui_thread(self._log, msg):
                return
            ...  # now guaranteed to be on the GUI thread

    On a worker thread it queues ``fn(*args)`` onto the GUI thread and returns
    ``True`` (the caller must return); on the GUI thread it returns ``False``.
    Mutating a ``QTextEdit`` from a worker raises Qt's "Cannot queue arguments of
    type 'QTextCursor'" and can corrupt the widget.
    """
    if _on_gui_thread():
        return False
    invoker = _gui_invoker
    if invoker is None:
        # Never created on the GUI thread (no BackgroundOperation yet), so there
        # is nowhere safe to deliver to; drop rather than touch a widget.
        return True
    try:
        invoker.invoke.emit((fn, args))
    except RuntimeError:
        # Invoker deleted underneath us. A worker can't safely create a
        # replacement (wrong thread affinity); the next run() on the GUI
        # thread re-creates it. Dropping a log line beats touching a widget
        # from the wrong thread.
        logger.debug("GUI invoker deleted; dropped a cross-thread call", exc_info=True)
    return True


# ---------------------------------------------------------------------------
# Tab-side progress widget
# ---------------------------------------------------------------------------
_PROGRESS_LABEL_QSS = "color:#9aa1aa; font-size:11px; min-width:140px;"
_FAILED_LABEL_QSS = "color:#ff6b6b; font-size:11px; min-width:140px;"
_PROGRESS_BAR_WIDTH = 120


class ProgressBarRow(QWidget):
    """Tiny progress bar + status label embedded in a tab.

    The widget is hidden by default; call :meth:`start` to make it visible
    in busy/indeterminate mode, :meth:`update` to switch to determinate
    mode, and :meth:`finish` to hide it again.

    The label takes the free width; text that does not fit is elided at the
    end ("…") and the full text becomes its tooltip. The bar shows the same
    rounded percentage as the label.

    After a run, :meth:`set_outcome` keeps the row up with a grey "Stopped at
    …" or red "Failed at …" label until the next run. A row shared by several
    pages shows that label only while the page that ran is selected
    (:meth:`set_owner`, :meth:`show_for`).
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        from qtpy.QtWidgets import QSizePolicy

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.lbl = QLabel("")
        self.lbl.setStyleSheet(_PROGRESS_LABEL_QSS)
        # The label never asks for more width than it gets: long text is elided.
        self.lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)  # indeterminate by default
        self.bar.setMaximumHeight(14)
        self.bar.setTextVisible(True)
        self.bar.setFixedWidth(_PROGRESS_BAR_WIDTH)
        lay.addWidget(self.lbl, stretch=1)
        lay.addWidget(self.bar, stretch=0)
        self.setVisible(False)
        # Wall-clock when the current run started (set in start/set_busy).
        # Used to derive an ETA shown on the label during update().
        self._start_time: Optional[float] = None
        self._full_text = ""
        self._active = False  # between start/set_busy/update and finish
        self._outcome: Optional[str] = None  # "stopped" | "failed" | None
        self._last_progress: Optional[Tuple[int, int]] = None
        self._owner: Any = None
        self._shown_page: Any = None
        self.lbl.installEventFilter(self)

    # -- public API ----------------------------------------------------
    def start(self, desc: str = "Running…") -> None:
        """Show in busy/indeterminate mode."""
        self._begin()
        self._last_progress = None
        self._start_time = time.time()
        self._set_label(desc)
        self._set_indeterminate()
        self.setVisible(True)

    def set_busy(self, desc: Optional[str] = None) -> None:
        """Switch back to indeterminate (busy) mode."""
        if not self._active:  # a new run, not a switch back during one
            self._last_progress = None
        self._begin()
        if self._start_time is None:
            self._start_time = time.time()
        if desc is not None:
            self._set_label(desc)
        self._set_indeterminate()
        self.setVisible(True)

    def update(self, current: int, total: int, label: str = "") -> None:
        """Switch to determinate mode and update the bar.

        If ``total <= 0`` the bar stays indeterminate (only the label is
        updated).  The label always gets a ``" — NN% — ETA H:MM:SS"`` suffix
        when both ``current > 0`` and ``total > 0`` so the user sees live
        percentage and estimated time even when the backend only emits a
        bare description.
        """
        self._begin()
        if total > 0:
            if self.bar.maximum() != total or self.bar.minimum() != 0:
                self.bar.setRange(0, total)
            value = max(0, min(current, total))
            self.bar.setValue(value)
            # Qt truncates its own "%p%"; show the label's rounded percentage.
            self.bar.setFormat(f"{self._percent(value, total)}%")
            self._last_progress = (value, total)
        else:
            self._set_indeterminate()

        base_label = label if label else self._full_text.split(" — ")[0]
        suffix = self._format_progress_suffix(current, total)
        full_label = f"{base_label}{suffix}" if suffix else base_label
        if full_label:
            self._set_label(full_label)
        self.setVisible(True)

    def finish(self) -> None:
        """Hide the row."""
        self._active = False
        self._clear_outcome()
        self.setVisible(False)
        self._set_label("")
        self._set_indeterminate()
        self._start_time = None

    def set_outcome(self, kind: Optional[str], text: str = "") -> None:
        """Show how a run ended until the next run (D18).

        ``kind`` ``"stopped"`` shows ``text`` in the normal grey, ``"failed"``
        in red (#ff6b6b); the bar keeps the last progress it showed. ``None``
        removes the outcome (the row hides unless a run is going). The label
        is shown only while the owning page is selected (:meth:`show_for`).
        """
        if kind is None:
            if self._outcome is None:
                return
            self._clear_outcome()
            if not self._active:
                self.setVisible(False)
                self._set_label("")
            return
        if kind not in ("stopped", "failed"):
            raise ValueError(f"unknown outcome {kind!r}; expected 'stopped', 'failed' or None")
        self._active = False
        self._start_time = None
        self._outcome = kind
        self.lbl.setStyleSheet(_FAILED_LABEL_QSS if kind == "failed" else _PROGRESS_LABEL_QSS)
        if self._last_progress is not None:
            value, total = self._last_progress
            self.bar.setRange(0, total)
            self.bar.setValue(value)
            self.bar.setFormat(f"{self._percent(value, total)}%")
            self.bar.setVisible(True)
        else:  # nothing was measured: no busy animation after the run
            self.bar.setVisible(False)
        self._set_label(text)
        self.setVisible(self._outcome_visible())

    @property
    def outcome(self) -> Optional[str]:
        """``"stopped"``, ``"failed"`` or ``None``."""
        return self._outcome

    def set_owner(self, page: Any) -> None:
        """The page whose run (and outcome label) this row shows."""
        self._owner = page
        if self._outcome is not None:
            self.setVisible(self._outcome_visible())

    def show_for(self, page: Any) -> None:
        """``page`` is now selected: an outcome label shows only on its owner's page.

        While a run goes, or when there is no outcome, visibility is unchanged.
        """
        self._shown_page = page
        if self._outcome is not None:
            self.setVisible(self._outcome_visible())

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _percent(current: int, total: int) -> int:
        """The percentage shown on both the label and the bar."""
        if total <= 0:
            return 0
        return max(0, min(int(round(100.0 * current / total)), 100))

    def _begin(self) -> None:
        """A run is (still) going: drop the last run's outcome."""
        self._active = True
        if self._outcome is not None:
            self._clear_outcome()

    def _clear_outcome(self) -> None:
        self._outcome = None
        self.lbl.setStyleSheet(_PROGRESS_LABEL_QSS)
        self.bar.setVisible(True)

    def _outcome_visible(self) -> bool:
        return self._shown_page is None or self._owner is None or self._shown_page is self._owner

    def _set_indeterminate(self) -> None:
        self.bar.setRange(0, 0)
        self.bar.setValue(0)
        self.bar.setFormat("%p%")

    def _set_label(self, text: str) -> None:
        self._full_text = str(text)
        self._render_label()

    def _render_label(self) -> None:
        """Elide the label at the end when it does not fit; the full text goes to the tooltip."""
        full = self._full_text
        lbl = self.lbl
        shown = full
        if full and lbl.isVisible() and lbl.width() > 0:
            lbl.ensurePolished()
            width = max(0, lbl.contentsRect().width())
            shown = lbl.fontMetrics().elidedText(full, Qt.ElideRight, width) or "\u2026"
        lbl.setText(shown)
        lbl.setToolTip(full if shown != full else "")

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        if obj is self.lbl and event.type() in (QEvent.Resize, QEvent.Show):
            self._render_label()
        return False

    def _format_progress_suffix(self, current: int, total: int) -> str:
        """Return ``" — NN% — ETA H:MM:SS"`` (or just ``" — NN%"``)."""
        if total <= 0 or current < 0:
            return ""
        pct = self._percent(current, total)
        if self._start_time is None or current <= 0:
            return f" — {pct}%"
        elapsed = max(0.0, time.time() - self._start_time)
        if elapsed <= 0:
            return f" — {pct}%"
        rate = current / elapsed
        if rate <= 0:
            return f" — {pct}%"
        remaining_s = max(0.0, (total - current) / rate)
        return f" — {pct}% — ETA {self._format_eta(remaining_s)}"

    @staticmethod
    def _format_eta(seconds: float) -> str:
        """Format seconds as ``H:MM:SS`` (or ``M:SS`` when under one hour)."""
        s = int(round(seconds))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h > 0:
            return f"{h}:{m:02d}:{sec:02d}"
        return f"{m}:{sec:02d}"


# ---------------------------------------------------------------------------
# Thread-safe log adapter
# ---------------------------------------------------------------------------
class ThreadSafeLogger(QObject):
    """Bridge a worker-thread ``log_callback`` to a Qt-thread sink.

    Backend functions that accept ``log_callback=`` may emit log lines from
    the worker thread; :class:`~qtpy.QtWidgets.QTextEdit` is not
    thread-safe so we must marshal those calls back to the Qt thread via a
    signal/slot.

    The instance itself is callable, mirroring the original
    ``log_callback(msg)`` interface so it is a drop-in replacement:

    .. code-block:: python

        logger = ThreadSafeLogger(self.log)
        run_pixel_classifier_segmentation(..., log_callback=logger)
    """

    log = Signal(str)

    def __init__(self, sink: Callable[[str], None]) -> None:
        super().__init__()
        self._sink = sink
        # Queue-connect so calls cross-thread; if the sink is on the Qt
        # thread the slot fires there.
        self.log.connect(self._dispatch, Qt.QueuedConnection)

    def _dispatch(self, msg: str) -> None:
        try:
            self._sink(msg)
        except Exception:
            # Never let a broken log handler take down a worker thread.
            traceback.print_exc()

    def __call__(self, msg: str) -> None:
        try:
            self.log.emit(str(msg))
        except Exception:
            # Fallback: write directly if the signal failed for some reason.
            try:
                self._sink(str(msg))
            except Exception:
                traceback.print_exc()


# ---------------------------------------------------------------------------
# napari activity-dock helpers (lifted from _segment_editor.py)
# ---------------------------------------------------------------------------
def make_activity_progress(viewer, desc: str = "Running…"):
    """Create an indeterminate napari activity-dock progress bar.

    ``total=0`` initially renders as a spinning busy indicator until the
    real total is set on the first progress tick via
    :func:`update_activity_progress`.

    Returns ``None`` when napari's ``progress`` helper is unavailable, so
    callers can no-op gracefully.
    """
    if _NapariProgress is None:
        return None
    try:
        pbr = _NapariProgress(total=0, desc=desc)
        detach_from_tqdm_terminal(pbr)
        if viewer is not None:
            show_napari_activity_panel(viewer)
        return pbr
    except Exception:
        return None


def detach_from_tqdm_terminal(pbr) -> None:
    """Stop a napari activity-dock bar from claiming a tqdm terminal row.

    ``napari.utils.progress`` subclasses tqdm, so it registers in
    ``tqdm._instances`` and holds terminal position 0 for the whole run even
    though it only draws in the GUI. Every real tqdm bar the pipeline then
    opens is pushed to position 1, which makes tqdm redraw it with a
    cursor-up escape (``ESC[A``) -- shown literally, one new line per update,
    on consoles that don't interpret ANSI. The GUI is driven by napari's own
    ``progress._all_instances``, and ``tqdm.close()`` tolerates an instance
    that is no longer registered, so dropping it here is safe.
    """
    if pbr is None:
        return
    try:
        type(pbr)._instances.discard(pbr)
    except Exception:
        pass


def show_napari_activity_panel(viewer) -> None:
    """Best-effort attempt to make the napari activity panel visible.

    The internal attribute name for the activity dock varies across napari
    versions; we try each in turn and fall back to a generic dock-search.
    """
    try:
        win = viewer.window._qt_window
    except Exception:
        return
    for attr in (
        "_activity_dialog",
        "_qt_activity",
        "_activity_dock",
    ):
        obj = getattr(win, attr, None)
        if obj is not None and hasattr(obj, "show"):
            try:
                obj.show()
                obj.raise_()
            except Exception:
                pass
            return
    try:
        from qtpy.QtWidgets import QDialog, QDockWidget
        for child in win.findChildren((QDockWidget, QDialog)):
            if "activity" in (child.objectName() or "").lower():
                child.show()
                child.raise_()
                return
    except Exception:
        pass


def hide_napari_activity_panel(viewer) -> None:
    """Best-effort attempt to hide/collapse the napari activity panel."""
    try:
        win = viewer.window._qt_window
    except Exception:
        return
    for attr in (
        "_activity_dialog",
        "_qt_activity",
        "_activity_dock",
    ):
        obj = getattr(win, attr, None)
        if obj is not None and hasattr(obj, "hide"):
            try:
                obj.hide()
            except Exception:
                pass
            return
    try:
        from qtpy.QtWidgets import QDialog, QDockWidget
        for child in win.findChildren((QDockWidget, QDialog)):
            if "activity" in (child.objectName() or "").lower():
                child.hide()
                return
    except Exception:
        pass


def update_activity_progress(pbr, current: int, total: int) -> None:
    """Update an existing activity-dock progress entry.

    First call re-initialises the bar with the correct ``total`` via
    ``reset()`` so the Qt widget's maximum is set properly and the
    percentage / ETA is meaningful.  Subsequent calls use ``update(delta)``
    (the canonical tqdm API) which internally refreshes the Qt widget.
    """
    if pbr is None:
        return
    try:
        if total > 0 and pbr.total != total:
            try:
                pbr.reset(total=total)
            except Exception:
                pbr.total = total
                pbr.n = 0
        delta = current - pbr.n
        if delta > 0:
            pbr.update(delta)
        elif delta < 0:
            pbr.n = current
            pbr.refresh()
    except Exception:
        pass


def close_activity_progress(pbr, viewer=None, *, delay_ms: int = 1000) -> None:
    """Fill the bar to 100 %, wait ``delay_ms`` ms, then close the entry."""
    if pbr is None:
        return
    try:
        if pbr.total and pbr.total > 0 and pbr.n < pbr.total:
            pbr.update(pbr.total - pbr.n)
    except Exception:
        pass

    def _do_close():
        try:
            pbr.close()
        except Exception:
            pass
        if viewer is not None:
            hide_napari_activity_panel(viewer)

    QTimer.singleShot(max(0, int(delay_ms)), _do_close)


# ---------------------------------------------------------------------------
# Thread-wait helper
# ---------------------------------------------------------------------------
def _wait_pumping(thread: QThread, timeout_ms: int) -> bool:
    """Like ``QThread.wait()``, but also pumps the calling thread's Qt event
    loop while waiting.

    ``BackgroundOperation.run()`` connects ``worker.finished`` (emitted on
    the *worker* thread) to ``thread.quit`` (a slot on the ``QThread``
    object, which lives on whichever thread created it). Qt resolves that
    as a queued, cross-thread connection, so ``thread.quit()`` is only
    actually invoked once the *creating* thread's event loop processes that
    queued call -- which is also what lets the worker thread's default
    ``run()`` (``exec_()``) return. A plain, non-pumping ``QThread.wait()``
    called from the creating thread (e.g. from an ``aboutToQuit`` handler,
    which does not itself pump) would therefore block for the full timeout
    even after the worker has already finished its work — see the
    docstring of :meth:`BackgroundOperation.wait` for where this is used.
    """
    app = QApplication.instance()
    if app is None:
        # No event loop to pump (e.g. a non-GUI context) -- best effort,
        # a plain wait is at least correct when nothing needs dispatching.
        try:
            return bool(thread.wait(timeout_ms if timeout_ms >= 0 else 0x7FFFFFFF))
        except Exception:
            return False
    unlimited = timeout_ms < 0
    deadline = None if unlimited else (time.monotonic() + timeout_ms / 1000.0)
    try:
        while True:
            if unlimited:
                slice_ms = 20
            else:
                remaining_ms = int((deadline - time.monotonic()) * 1000)
                if remaining_ms <= 0:
                    return bool(thread.wait(0))
                slice_ms = max(0, min(20, remaining_ms))
            if thread.wait(slice_ms):
                return True
            # Queued signals / paints only: a click delivered from inside this wait
            # (cancel() / shutdown) would re-enter whatever handler is mid-teardown.
            pump_events()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Generic worker
# ---------------------------------------------------------------------------
class _AsyncWorker(QObject):
    """Run ``fn(*args, **kwargs)`` in a background ``QThread``.

    Emits, in order:
        - ``progress(current, total, label)`` zero or more times,
        - either ``done(result)`` or ``failed(error_msg)`` exactly once,
        - ``finished()`` exactly once (no arguments) so the owning
          ``QThread`` can be told to quit via a clean signal connection.

    ``progress_cb`` is injected into ``kwargs`` so callers can either:
        - accept it and emit it themselves, or
        - have the backend ignore it (it defaults to ``None`` everywhere
          else, so the call is safe even if the backend doesn't know
          about it — see :class:`BackgroundOperation` for the inject-only
          path that omits the kwarg).
    """

    done = Signal(object)
    failed = Signal(str)
    finished = Signal()
    progress = Signal(int, int, str)

    def __init__(self, fn: Callable[..., Any], args: tuple, kwargs: dict,
                 inject_progress: bool = True,
                 cancel_event: Optional[threading.Event] = None) -> None:
        super().__init__()
        self._fn = fn
        self._args = tuple(args or ())
        self._kwargs = dict(kwargs or {})
        if inject_progress:
            # Bind ``progress_cb`` to the signal's emit method so the
            # backend can call it freely from the worker thread.  Qt's
            # auto-connection to the Qt thread is handled at the
            # ``progress.connect(...)`` site in :class:`BackgroundOperation`.
            self._kwargs.setdefault("progress_cb", self._emit_progress)
        if cancel_event is not None:
            # Same injection pattern as progress_cb: the backend opts in by
            # accepting a ``cancel_check`` kwarg and polling it periodically.
            self._kwargs.setdefault("cancel_check", cancel_event.is_set)

    def _emit_progress(self, current: int, total: int, label: str = "") -> None:
        try:
            self.progress.emit(int(current), int(total), str(label))
        except Exception:
            # Never let a progress emit kill the worker.
            pass

    def run(self) -> None:
        try:
            result = self._fn(*self._args, **self._kwargs)
            self.done.emit(result)
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


# ---------------------------------------------------------------------------
# Background-operation orchestrator
# ---------------------------------------------------------------------------
@dataclass
class _RunState:
    thread: QThread
    worker: _AsyncWorker
    on_done: Optional[Callable[[Any], None]]
    on_failed: Optional[Callable[[str], None]]
    activity_progress: Any
    buttons: List[QWidget]
    progress_row: Optional[ProgressBarRow]
    finish_delay_ms: int
    viewer: Any = None
    pending_result: Optional[Tuple[bool, Any]] = None
    cancel_event: Optional[threading.Event] = None
    desc: str = ""
    fn_name: str = ""


class BackgroundOperation(QObject):
    """Run a backend callable in the background with progress feedback.

    One instance is intended to be owned by a single widget (tab or sub-
    panel) and re-used across runs.  Only one operation may be active at a
    time on a given instance; calling :meth:`run` again while a previous
    operation is in flight prints a message and returns without starting
    the new run, so callers get a clear signal rather than silently
    dropping the request.

    Typical usage from a Qt button slot::

        self._bg.run(
            fn=self._run_tracking_for,
            args=(self.cell_type,),
            kwargs={"overwrite": True},
            desc=f"Tracking {self.cell_type}…",
            progress_row=self.tab.progress_row,
            buttons=[self.btn_run],
            viewer=self.viewer,
            on_done=self._on_tracking_done,
            on_failed=self._on_tracking_failed,
        )

    ``fn`` is invoked with ``progress_cb`` automatically injected (unless
    ``inject_progress=False``).  ``progress_cb(current, total, label)``
    drives both the in-tab progress row and the napari activity-dock
    entry.

    External observers (e.g. the processing queue) can subscribe to the
    public :attr:`progress` Qt signal to receive the same
    ``(current, total, label)`` tuples without owning the underlying
    worker.
    """

    progress = Signal(int, int, str)

    def __init__(self, parent: Optional[QObject] = None, *, silent: bool = False,
                 notify: bool = False) -> None:
        """``silent=True`` marks an automatic background task (results scan,
        column scan, data preload) that the user never asked for: it is never
        counted as work to wait for, and is never blocked by the busy guard.

        ``notify=True`` (only meaningful with ``silent``) lists the running task
        in the main widget's banner as an informational "loading in the
        background" entry, without ever blocking tab switches or other actions.
        """
        super().__init__(parent)
        self._state: Optional[_RunState] = None
        # True while run() is between its guards and ``self._state`` being set.
        # That window contains napari calls that pump the event loop, so a second
        # click / showEvent can re-enter run() before ``_state`` exists.
        self._starting = False
        self.silent = bool(silent)
        self.notify = bool(notify)
        # Threads that didn't stop within a cancel() timeout. Kept
        # referenced (never dereferenced) so Qt can't destroy a QThread
        # while its OS thread is still alive -- see cancel()'s docstring.
        self._zombie_threads: List[Tuple[QThread, _AsyncWorker]] = []
        _INSTANCES.add(self)
        _ensure_gui_invoker()  # GUI thread: instances are created by widgets

    # ------------------------------------------------------------------
    def _zombie_descriptions(self) -> List[str]:
        out = []
        for thread, _worker in self._zombie_threads:
            try:
                if thread.isRunning():
                    out.append("A cancelled job that is still finishing")
            except RuntimeError:
                pass
        return out

    def _busy_descriptions(self) -> List[str]:
        out = []
        if self.is_running():
            desc = (self._state.desc if self._state is not None else "") or "A background job"
            out.append(desc)
        out.extend(self._zombie_descriptions())
        return out

    # ------------------------------------------------------------------
    def is_running(self) -> bool:
        if self._starting:
            return True
        st = self._state
        # ``st.thread.isRunning()`` reflects Qt's own view of whether the OS
        # thread is still alive, not just whether we haven't cleared
        # ``self._state`` yet. ``QThread.start()`` flips Qt's internal
        # "running" flag synchronously, before the OS thread body begins
        # executing, so there is no false-negative window immediately after
        # ``run()`` below calls ``thread.start()``.
        return st is not None and st.thread is not None and st.thread.isRunning()

    # ------------------------------------------------------------------
    def run(
        self,
        fn: Callable[..., Any],
        args: Sequence[Any] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        *,
        desc: str = "Running…",
        progress_row: Optional[ProgressBarRow] = None,
        buttons: Optional[Iterable[QWidget]] = None,
        viewer=None,
        on_done: Optional[Callable[[Any], None]] = None,
        on_failed: Optional[Callable[[str], None]] = None,
        inject_progress: bool = True,
        inject_cancel_check: bool = False,
        indeterminate: bool = False,
        finish_delay_ms: int = 600,
        chained: bool = False,
    ) -> None:
        """Kick off a background run.

        Parameters
        ----------
        fn:
            Callable executed on the worker thread.  It receives
            ``*args, **kwargs``; when ``inject_progress=True`` (default) a
            ``progress_cb`` kwarg is added so the backend can report
            progress.
        desc:
            Short label shown in the in-tab progress row and the napari
            activity-dock entry.
        progress_row:
            Optional :class:`ProgressBarRow` to drive.  Tabs typically
            instantiate one of these once and pass it here.
        buttons:
            Iterable of ``QWidget`` to disable while the operation runs.
            They are re-enabled on completion / failure (including via
            crash).
        viewer:
            ``napari.Viewer`` used to surface / hide the activity dock.
        on_done / on_failed:
            Callbacks invoked on the Qt thread when the operation
            finishes.  ``on_done`` receives the value returned by ``fn``.
        inject_progress:
            When ``False``, ``progress_cb`` is not added to ``kwargs``
            (use this for backends that take other progress keywords or
            none at all).
        inject_cancel_check:
            When ``True``, a ``cancel_check`` kwarg (a zero-arg callable
            returning ``bool``) is added to ``kwargs`` so ``fn`` can poll it
            and return early when :meth:`cancel` is called. Opt-in and
            ``False`` by default: most existing backends don't accept this
            kwarg, so defaulting to inject would break them.
        indeterminate:
            When ``True``, force the in-tab progress row into busy mode
            even when the worker emits progress (useful for backends that
            don't expose a per-sample loop).
        finish_delay_ms:
            How long the activity-dock bar lingers at 100 % before
            disappearing.
        chained:
            ``True`` for a run that is the deliberate continuation of the
            previous one (e.g. started from its ``on_done``). Exempts it from
            the busy guard below.

        The busy guard: unless this instance is ``silent``, ``chained`` or being
        driven by the Processing Queue, the run is refused (with a "please wait"
        dialog) while *any other* background work is in progress. Concurrent
        heavy jobs share the metadata DataFrame, HDF5 files, the OpenCL/torch
        device and the import lock, and were a main source of crashes.
        """
        _ensure_gui_invoker()  # heal if Qt deleted it; we are on the GUI thread
        if self.is_running():
            print("BackgroundOperation already running, ignoring request.", flush=True)
            if not self.silent:
                warn_if_busy(self.parent(), "starting this again", exclude=None)
            return

        if not (self.silent or chained or _queue_dispatch_depth > 0):
            if warn_if_busy(self.parent(), "starting something else",
                            exclude=self, include_queue=False):
                return

        # Claim the instance *before* anything that can pump the event loop
        # (make_activity_progress -> napari's QApplication.processEvents(),
        # button/progress-row repaints). A second click or showEvent delivered
        # there would otherwise re-enter run(), see no state, start its own
        # thread, and then this call would overwrite ``self._state`` and drop the
        # last reference to that running QThread ("Destroyed while thread is
        # still running" -> process abort).
        self._starting = True
        try:
            self._launch(
                fn, args, kwargs, desc=desc, progress_row=progress_row,
                buttons=buttons, viewer=viewer, on_done=on_done,
                on_failed=on_failed, inject_progress=inject_progress,
                inject_cancel_check=inject_cancel_check,
                indeterminate=indeterminate, finish_delay_ms=finish_delay_ms,
            )
        finally:
            self._starting = False

    # ------------------------------------------------------------------
    def _park(self, old_state: _RunState, *, cleanup_ui: bool = True) -> None:
        """Detach ``old_state`` from this instance and keep its thread alive.

        Never lets the last Python reference to a possibly-still-running
        ``QThread`` go; parks it in ``_zombie_threads`` instead.
        """
        if old_state.cancel_event is not None:
            old_state.cancel_event.set()
        if old_state.thread is not None:
            for signal, slot in (
                (old_state.thread.finished, self._on_thread_finished),
                (old_state.worker.done, self._on_done),
                (old_state.worker.failed, self._on_failed),
                (old_state.worker.progress, self._on_progress),
            ):
                try:
                    signal.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
        if cleanup_ui:
            self._cleanup_ui()
        if old_state.thread is not None:
            self._zombie_threads.append((old_state.thread, old_state.worker))
        self._state = None

    # ------------------------------------------------------------------
    def _launch(self, fn, args, kwargs, *, desc, progress_row, buttons, viewer,
                on_done, on_failed, inject_progress, inject_cancel_check,
                indeterminate, finish_delay_ms) -> None:
        # self._state may still reference a previous run. Note that
        # is_running() above reads the same live QThread.isRunning() flag
        # we'd have to re-read here to decide whether it's still alive --
        # a second read can't tell us anything the first one didn't, so
        # gating this park step on "isRunning() is True" makes it
        # unreachable whenever is_running() has already told us False.
        # Instead, always disconnect and park whatever old_state exists:
        # parking an already-finished thread is a harmless no-op, but
        # letting the plain ``self._state = state`` reassignment below drop
        # the last Python reference to a thread that's still genuinely
        # alive is exactly what produces the fatal "QThread: Destroyed
        # while thread is still running" crash (see cancel()'s docstring).
        # Do this before touching any of *this* run's buttons/progress
        # row/activity dock so cleaning up the orphaned run can't stomp UI
        # objects the caller is reusing for the new run.
        old_state = self._state
        if old_state is not None:
            still_alive = old_state.thread is not None and old_state.thread.isRunning()
            if still_alive:
                logger.warning(
                    "BackgroundOperation.run: previous run (fn=%s) still "
                    "alive when starting new run (fn=%s) -- parking old "
                    "thread as zombie instead of dropping the last "
                    "reference to it.",
                    old_state.fn_name, getattr(fn, "__name__", repr(fn)),
                )
            else:
                logger.info(
                    "BackgroundOperation.run: previous run (fn=%s) state "
                    "was not cleared before starting new run (fn=%s) -- "
                    "parking its thread defensively in case isRunning() "
                    "misreported it as finished.",
                    old_state.fn_name, getattr(fn, "__name__", repr(fn)),
                )
            self._park(old_state)

        kwargs = dict(kwargs or {})
        btn_list = [b for b in (buttons or []) if b is not None]

        # Disable buttons up-front on the Qt thread.
        for b in btn_list:
            try:
                b.setEnabled(False)
            except Exception:
                pass

        # Tab-side progress row.
        if progress_row is not None:
            if indeterminate:
                progress_row.set_busy(desc)
            else:
                progress_row.start(desc)

        # napari activity-dock entry.
        activity_progress = make_activity_progress(viewer, desc=desc)

        # Worker + thread.
        cancel_event = threading.Event() if inject_cancel_check else None
        worker = _AsyncWorker(fn, tuple(args), kwargs,
                              inject_progress=inject_progress,
                              cancel_event=cancel_event)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)

        fn_name = getattr(fn, "__name__", repr(fn))
        logger.info(
            "BackgroundOperation run start: owner=%r fn=%s desc=%r",
            self.parent(), fn_name, desc,
        )

        # Safety net: the calls above can pump events. If anything still managed to
        # install a state meanwhile, park it rather than drop a live QThread.
        # (Its buttons/progress row are shared with this run, so don't clean them.)
        stray = self._state
        if stray is not None:
            logger.warning(
                "BackgroundOperation.run: state for fn=%s appeared while "
                "starting fn=%s -- parking it as zombie.",
                stray.fn_name, getattr(fn, "__name__", repr(fn)),
            )
            self._park(stray, cleanup_ui=False)

        state = _RunState(
            thread=thread,
            worker=worker,
            on_done=on_done,
            on_failed=on_failed,
            activity_progress=activity_progress,
            buttons=btn_list,
            progress_row=progress_row,
            finish_delay_ms=finish_delay_ms,
            cancel_event=cancel_event,
            desc=desc,
            fn_name=fn_name,
            viewer=viewer,
        )
        self._state = state

        # Progress routing — both the tab row and the activity dock.
        if not indeterminate:
            worker.progress.connect(self._on_progress, Qt.QueuedConnection)
        worker.done.connect(self._on_done, Qt.QueuedConnection)
        worker.failed.connect(self._on_failed, Qt.QueuedConnection)
        thread.finished.connect(self._on_thread_finished, Qt.QueuedConnection)

        thread.start()
        _emit_busy_changed()

    # ------------------------------------------------------------------
    def _on_progress(self, current: int, total: int, label: str) -> None:
        st = self._state
        if st is None:
            return
        # Tab row
        if st.progress_row is not None:
            try:
                st.progress_row.update(int(current), int(total), str(label))
            except Exception:
                pass
        # Activity dock
        try:
            update_activity_progress(st.activity_progress, int(current), int(total))
        except Exception:
            pass
        # Re-emit on the public signal so external observers (e.g. the
        # processing queue) receive the same tuple.
        try:
            self.progress.emit(int(current), int(total), str(label))
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _on_done(self, result: Any) -> None:
        st = self._state
        if st is None:
            return
        # Close UI feedback now so the callback's own dialogs / view updates
        # don't overlap with the activity bar being torn down. The user
        # callback itself is deferred to ``_on_thread_finished`` so that
        # ``is_running()`` has already flipped False by the time it runs —
        # see that method's docstring for why.
        self._cleanup_ui()
        st.pending_result = (True, result)

    # ------------------------------------------------------------------
    def _on_failed(self, error: str) -> None:
        global _failure_count
        st = self._state
        if st is None:
            return
        if not self.silent:
            _failure_count += 1
        self._cleanup_ui()
        st.pending_result = (False, error)

    # ------------------------------------------------------------------
    def _cleanup_ui(self) -> None:
        st = self._state
        if st is None:
            return
        # Re-enable buttons.
        for b in st.buttons:
            try:
                b.setEnabled(True)
            except Exception:
                pass
        # Finish the in-tab progress row.
        if st.progress_row is not None:
            try:
                st.progress_row.finish()
            except Exception:
                pass
        # Close the activity-dock entry AND hide the dock itself so the
        # panel collapses after the run finishes.
        try:
            close_activity_progress(
                st.activity_progress,
                viewer=st.viewer,
                delay_ms=st.finish_delay_ms,
            )
        except Exception:
            pass
        st.activity_progress = None

    # ------------------------------------------------------------------
    def _on_thread_finished(self) -> None:
        """Called once the worker's QThread has fully stopped.

        Safe place to drop the Python references; clearing earlier (inside
        ``_on_done``/``_on_failed``) would release the last reference to
        ``QThread`` while the OS thread is still alive — a recipe for
        ``QThread: Destroyed while thread is still running`` and the
        resulting hard crash.

        The user's ``on_done``/``on_failed`` callback is also dispatched
        from here (after ``self._state`` is cleared) rather than from
        ``_on_done``/``_on_failed`` directly. Those fire as soon as the
        worker emits its result, which is *before* this method runs, so
        calling the user callback there would let a callback that starts
        another run via ``self._bg.run(...)`` (e.g. a "Run All" chain)
        observe ``is_running()`` as still ``True`` and self-skip.
        """
        st = self._state
        self._state = None
        _emit_busy_changed()
        if st is not None:
            logger.info(
                "BackgroundOperation run finished: owner=%r fn=%s",
                self.parent(), st.fn_name,
            )
        # Also a safe point to reclaim any pyplot figure the backend opened and
        # never closed -- but only when *no other* operation is running.
        # ``pyplot.close("all")`` is process-wide, so closing here while a
        # sibling worker (another tab's report) is mid-draw would pull its
        # figure out from under it. Silent scans never draw figures, so they
        # don't count; if something else is running, its own completion
        # will do the sweep.
        try:
            if not any_background_work(include_queue=False):
                from behav3d.napari._matplotlib_guard import (
                    close_leftover_pyplot_figures,
                )

                close_leftover_pyplot_figures()
        except Exception:
            pass
        if st is not None and st.pending_result is not None:
            ok, payload = st.pending_result
            cb = st.on_done if ok else st.on_failed
            if cb is not None:
                try:
                    cb(payload)
                except Exception:
                    traceback.print_exc()

    # ------------------------------------------------------------------
    def wait(self, timeout_ms: int = -1) -> bool:
        """Block the current thread until the operation completes.

        Returns ``True`` if the worker thread terminated within the
        timeout, ``False`` otherwise.  Useful only in tests / shutdown
        paths — interactive code should rely on the ``on_done`` callback.
        Pumps the calling thread's Qt event loop while waiting -- see
        :func:`_wait_pumping` for why that's required.
        """
        st = self._state
        if st is None or st.thread is None:
            return True
        return _wait_pumping(st.thread, timeout_ms)

    # ------------------------------------------------------------------
    def cancel(self, timeout_ms: int = 500) -> bool:
        """Best-effort stop of the in-flight run, safe to call at teardown.

        Requests cooperative cancellation (if the run opted in via
        ``inject_cancel_check``), disconnects this instance's Qt signal
        handlers so a straggling worker's eventual completion can't corrupt
        a later, unrelated run, then waits up to ``timeout_ms`` for the
        thread to actually stop.

        If it doesn't stop in time, the ``(thread, worker)`` pair is parked
        in ``self._zombie_threads`` instead of being dropped — mirroring
        ``_segment_editor.py``'s ``_cleanup()`` — because dropping the last
        Python reference to a still-running ``QThread`` is exactly what
        produces ``QThread: Destroyed while thread is still running``.
        Either way, ``self._state`` is cleared so this instance is free to
        start new work immediately; the scan-style backends this is
        designed for are pure/read-only, so an abandoned zombie run has no
        shared mutable state to corrupt.

        Returns ``True`` if the thread stopped cleanly within the timeout.
        """
        st = self._state
        if st is None:
            return True

        logger.info(
            "BackgroundOperation cancel requested: owner=%r fn=%s",
            self.parent(), st.fn_name,
        )

        if st.cancel_event is not None:
            st.cancel_event.set()

        for signal, slot in (
            (st.thread.finished, self._on_thread_finished),
            (st.worker.done, self._on_done),
            (st.worker.failed, self._on_failed),
            (st.worker.progress, self._on_progress),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass

        finished_cleanly = _wait_pumping(st.thread, timeout_ms)

        self._cleanup_ui()

        if finished_cleanly:
            logger.info(
                "BackgroundOperation cancel: fn=%s stopped cleanly within %dms",
                st.fn_name, timeout_ms,
            )
        else:
            logger.warning(
                "BackgroundOperation cancel: fn=%s did not stop within %dms, "
                "parking as zombie thread",
                st.fn_name, timeout_ms,
            )
            self._zombie_threads.append((st.thread, st.worker))

        self._state = None
        _emit_busy_changed()
        return finished_cleanly

    # ------------------------------------------------------------------
    def drain_zombies(self, timeout_ms: int = 0) -> int:
        """Give parked zombie threads a further bounded wait.

        Removes any that have since finished. Returns the number still
        alive. Intended for a second, longer-timeout pass at app-quit time
        (see ``BEHAV3DWidget._shutdown_background_operations``), after the
        initial ``cancel()`` sweep.
        """
        still_alive: List[Tuple[QThread, _AsyncWorker]] = []
        for thread, worker in self._zombie_threads:
            finished = _wait_pumping(thread, timeout_ms)
            if finished:
                logger.info("BackgroundOperation zombie thread finished: %r", worker)
            else:
                still_alive.append((thread, worker))
        changed = len(still_alive) != len(self._zombie_threads)
        self._zombie_threads = still_alive
        if changed:
            _emit_busy_changed()
        if still_alive:
            logger.warning(
                "BackgroundOperation: %d zombie thread(s) still running after drain",
                len(still_alive),
            )
        return len(still_alive)


# Plugin load imports this module on the GUI thread, so create the invoker now.
_ensure_gui_invoker()
