"""Live segmentation preview: the viewer side (spec D2, D3, D7, D14, D15, D17; R-5 … R-11, R-13,
R-19, R-21, R-23; build-plan interface 4).

:class:`LivePreview` shows the sample a segmentation run is working on. It never reads files
itself: a :class:`~behav3d.napari._live_preview_reader.PreviewReader` reads each finished frame
on its own thread and hands a ``FrameBundle`` over, and the caller passes that bundle to
:meth:`LivePreview.frame_ready` **on the GUI thread**. LivePreview only adds layers, swaps their
arrays, moves the time step and sets the canvas text overlay.

How a run session drives it::

    lp = LivePreview(viewer, log=log, follow=controls.follow_box)
    reader = PreviewReader(on_frame=lambda b: redispatch_to_gui_thread(lp.frame_ready, b),
                           on_error=lambda e: redispatch_to_gui_thread(lp.preview_unavailable, e))
    n = lp.clear_viewer()          # first sample with work: safe clear; log cleared_message(n)
    lp.begin_sample(start)         # every SampleStart (GUI thread), next to reader.begin(start)
    ...                            # frames arrive through frame_ready
    lp.finish(outcome, reader.final_bundles())  # run ended: every done frame shown, labels
                                   # re-read from disk once, editable again; then reader.close()
    lp.close()                     # session over (also safe after the viewer closed)

What it guarantees:

* **Layers** "<sample> – Ch<c>" (one per channel), "<sample> – <ct> segments" (one per cell type
  the run writes) and "<sample> – dead mask" (hidden), all marked ``metadata[PREVIEW_KEY]``.
  Raw colormaps and contrast come from Visualization's saved display (``display_settings``), else
  Visualization's default palette and the min/max of the first done frame, computed with napari's
  own ``calc_data_range`` (``napari.layers.utils.layer_utils``, used unchanged). No layer exists
  before the sample's first timepoint is done.
* **Time axis** = first timepoint … end of the unbroken run of done timepoints (the bundle's
  ``t_end``); raw and labels always cover the same frames. Arrays are swapped only on the GUI
  thread; preview label layers are read-only during the run, set again after every swap because
  napari 0.9.2's Labels data setter calls ``_reset_editable()``, which turns editing back on.
* **Overlay** "<sample> · t <real t>" (Cellpose-SAM: "<sample> · <ct> · t <real t>") on
  ``viewer.canvas.overlays.text``. Its dims listener is registered with ``_preview_dims`` and is
  connected and registered again on every update, so another tab that cut it does not stop it
  (B24). It hides itself through ``viewer.layers.events.removed`` when the last preview layer
  leaves the viewer, and then leaves no listener behind.
* **Follow latest** is detected on LivePreview's own ``dims.events.current_step`` connection,
  kept out of the ``_preview_dims`` registry (B24): a change of the time step that LivePreview
  did not make (slider, arrows, keys, play button, another tab) unticks ``follow``; LivePreview's
  own changes and the ones napari makes while it adds, removes or extends layers do not, and
  neither do changes of other axes.
* **Next sample (D14).** While following, the previous sample stays until the new one has a done
  frame, then its preview layers are replaced; while not following, the shown sample stays and
  ticking ``follow`` switches. The Z step, and the visibility, opacity, colormap and contrast the
  user changed on a layer role ("Ch1", "tcell segments") during the run, carry over. Layers the
  user added stay. A preview layer the user deleted is not re-added for that sample (one log
  line). Cellpose-SAM passes of the same sample keep the raw layers and replace the labels.
* **Preview unavailable (R-19).** A reader error (:meth:`preview_unavailable`) or an update that
  raises stops the preview for that sample: one log line, ``follow`` disabled with the tooltip
  "No preview for <sample> (see log)"; the next sample tries again.
* **Safe after the viewer closed**: nothing is changed and nothing is logged afterwards.

Additions to interface 4 (keyword-only, optional; nothing renamed): ``display_settings``,
``on_unavailable`` and ``on_follow_hint`` (see :class:`LivePreview`), :meth:`preview_unavailable`,
:func:`cleared_message`, :func:`layer_name`. ``follow`` is only used through ``isChecked``,
``setChecked``, ``setEnabled``, ``setToolTip``, ``toolTip`` and ``toggled``.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

from behav3d.napari._preview_dims import (
    clear_viewer_layers,
    disconnect_all_preview_dims_listeners,
    register_preview_dims_listener,
    stop_dim_playback,
    unregister_preview_dims_listener,
)

__all__ = [
    "PREVIEW_KEY",
    "LivePreview",
    "cleared_message",
    "layer_name",
    "viewer_is_free",
]

_log = logging.getLogger(__name__)

#: ``layer.metadata`` key that marks a live-preview layer (D7).
PREVIEW_KEY = "behav3d_live_preview"

#: Axis labels of every preview layer (R-6): (t, z, y, x).
AXIS_LABELS = ("t", "z", "y", "x")

DEAD_MASK = "dead mask"
_NDASH = "\u2013"
_DOT = "\u00b7"
_OVERLAY_POSITION = "top_left"
_OVERLAY_FONT_SIZE = 12

# napari's ``cache`` argument for preview layers: off. With napari's default (on), every slice of a
# dask layer registers napari's opportunistic dask cache (``dask.cache.Cache``) in dask's
# process-wide ``Callback.active`` for its duration. A dask computation that a segmentation
# backend starts on its own thread at that moment (APOC and ConvPaint read each raw frame with
# ``np.asarray(dask_img[t])`` on a prefetch thread) takes those callbacks over, and the cache is
# not thread-safe: the GUI's next slice clears the start times the backend's ``_posttask`` still
# needs, the backend raises KeyError and the run fails (F1, K-14). The reader's own frame cache
# (newest, on-screen and bundle-held frames) already serves every frame the preview shows. Since
# F7 the arrays of a running preview are not dask arrays at all (``_FrameStack``); only the label
# arrays of the final re-read (R-11, after the run) are, and they keep this setting too.
_NAPARI_DASK_CACHE = False

# Visualization's raw-channel palette (behav3d.napari._loaders._CHANNEL_COLORS); used when the
# loader module cannot be imported.
_FALLBACK_COLORS = ("cyan", "yellow", "green", "red", "blue", "magenta")


# ─────────────────────────────────────────────────────────────────────────────
# Small public helpers
# ─────────────────────────────────────────────────────────────────────────────
def layer_name(sample: str, role: str) -> str:
    """"<sample> – <role>" with the en dash Visualization uses (role "Ch0", "tcell segments", …)."""
    return f"{sample} {_NDASH} {role}"


def _label_role(name: str) -> str:
    """Role of a label array: "dead mask", or "<cell type> segments"."""
    return DEAD_MASK if name == DEAD_MASK else f"{name} segments"


def viewer_is_free(viewer) -> bool:
    """True when the viewer is empty or holds nothing but earlier preview layers (D7, R-21)."""
    try:
        layers = list(viewer.layers)
    except Exception:
        return False
    for layer in layers:
        metadata = getattr(layer, "metadata", None) or {}
        if not metadata.get(PREVIEW_KEY):
            return False
    return True


def cleared_message(n_layers: int) -> str:
    """The log line after :meth:`LivePreview.clear_viewer` (spec "First sample starts")."""
    n = int(n_layers)
    return (f"Live preview on: viewer cleared ({n} layer{'' if n == 1 else 's'}). "
            "Untick 'Show live preview' to keep your layers.")


def _has_preview_layer(viewer) -> bool:
    try:
        return any((getattr(layer, "metadata", None) or {}).get(PREVIEW_KEY) for layer in viewer.layers)
    except Exception:
        return False


def _viewer_closed(viewer) -> bool:
    """True once a ``napari.Viewer`` window was closed. A ``ViewerModel`` has no window and is
    never closed. ``napari.Viewer.close()`` clears the layers first and then deletes
    ``window._qt_window``."""
    try:
        window = viewer.window
    except AttributeError:
        return False
    except Exception:
        return True
    if window is None:
        return False
    return getattr(window, "_qt_window", None) is None


def _time_axis(step) -> int:
    """Index of the preview's time axis in ``viewer.dims``: preview layers are 4-D and napari
    aligns layer axes to the right."""
    return max(0, len(step) - len(AXIS_LABELS))


def _off_gui_thread(fn, *args) -> bool:
    """False on the GUI thread. Elsewhere the call is queued to the GUI thread (or dropped when
    there is none) and True is returned: the caller must return."""
    try:
        from qtpy.QtCore import QCoreApplication, QThread

        app = QCoreApplication.instance()
        if app is None or QThread.currentThread() == app.thread():
            return False
    except Exception:
        return False
    try:
        from behav3d.napari._background_runner import redispatch_to_gui_thread

        redispatch_to_gui_thread(fn, *args)
    except Exception:
        _log.debug("live preview: could not hand a call to the GUI thread", exc_info=True)
    return True


def _is_labels(layer) -> bool:
    from napari.layers import Labels

    return isinstance(layer, Labels)


_WARMED_UP = False


def _warm_up_napari() -> None:
    """Pay napari's one-time costs in this process when a LivePreview is made, not in the first
    preview update (R-13): its unit registry and lazy scipy imports for a first layer (~0.25 s),
    each palette colormap, and one full garbage collection, so the first collection over
    everything napari created at import does not land inside an update (~35 ms measured). Builds
    one 1-voxel Image and Labels layer that are never added to a viewer."""
    global _WARMED_UP
    if _WARMED_UP:
        return
    _WARMED_UP = True
    try:
        import gc

        import numpy as np
        from napari.layers import Image, Labels
        from napari.utils.colormaps import ensure_colormap

        Image(np.zeros((1, 1, 1, 1), dtype=np.uint16), rgb=False, multiscale=False)
        Labels(np.zeros((1, 1, 1, 1), dtype=np.uint16), multiscale=False)
        for name in _palette():
            ensure_colormap(name)
        gc.collect()
    except Exception:
        _log.debug("live preview: napari warm-up skipped", exc_info=True)


def _palette() -> Tuple[str, ...]:
    """Visualization's raw-channel palette (``behav3d.napari._loaders._CHANNEL_COLORS``)."""
    try:
        from behav3d.napari._loaders import _CHANNEL_COLORS

        return tuple(_CHANNEL_COLORS)
    except Exception:
        return _FALLBACK_COLORS


def _swap_data(layer, data) -> bool:
    """Set ``layer.data`` without napari slicing the new array at the current step. Returns True
    when the slice was left out: the caller then slices the layer once, by moving the step or with
    ``layer.refresh()``.

    napari's data setter slices the layer at the step on screen (``_update_dims`` -> ``refresh``),
    and following then moves the step and slices every layer again: two slices per layer per
    update, each re-taking the GIL many times while a backend such as APOC holds it (F7). Here the
    setter's refresh is blocked and only the layer's extent is updated, so the time axis grows
    before the step moves. Uses napari's private ``Layer._block_refresh`` and ``_refresh_sync``
    (napari 0.9.2); without them (or if they fail) the data is set the plain way and False is
    returned.
    """
    block = getattr(layer, "_block_refresh", None)
    sync = getattr(layer, "_refresh_sync", None)
    if block is None or sync is None:
        layer.data = data
        return False
    try:
        with block():
            layer.data = data
        sync(extent=True, force=True)  # extent only: the viewer's time axis grows now
    except TypeError:  # a napari whose private API differs: slice the plain way
        layer.data = data
        return False
    return True


def _defer(fn) -> None:
    """Run ``fn`` on the next turn of the Qt event loop."""
    try:
        from qtpy.QtCore import QTimer

        QTimer.singleShot(0, fn)
    except Exception:
        fn()


# ─────────────────────────────────────────────────────────────────────────────
# Canvas text overlay (D15)
# ─────────────────────────────────────────────────────────────────────────────
class _Overlay:
    """"<sample> · t <real t>" on ``viewer.canvas.overlays.text``.

    Its callbacks are closures: napari and the ``_preview_dims`` registry hold them strongly, so
    the overlay keeps following the time step after the run (viewer.final) even when the
    :class:`LivePreview` is gone. It detaches itself (overlay hidden, dims listener disconnected
    and unregistered, ``removed`` listener disconnected) when the last preview layer leaves.
    """

    def __init__(self, viewer):
        self._viewer = viewer
        self.sample: Optional[str] = None
        self.cell_type: Optional[str] = None
        self.t_first = 0
        self.active = False
        self.text = ""
        self._removed_connected = False
        self._on_step = lambda event=None: self.refresh()
        self._on_removed = lambda event=None: self._layer_removed()

    def show(self, sample: str, cell_type: Optional[str], t_first: int) -> None:
        """Show the overlay for this sample and (re)connect + (re)register its dims listener."""
        self.sample, self.cell_type, self.t_first = str(sample), cell_type, int(t_first)
        viewer = self._viewer
        try:
            viewer.dims.events.current_step.connect(self._on_step)  # no-op when still connected
            register_preview_dims_listener(viewer, self, self._on_step)
            if not self._removed_connected:
                viewer.layers.events.removed.connect(self._on_removed)
                self._removed_connected = True
        except Exception:
            _log.debug("live preview: overlay listener not connected", exc_info=True)
        if not self.active:
            self.active = True
            try:
                ov = viewer.canvas.overlays.text
                ov.position = _OVERLAY_POSITION
                ov.font_size = _OVERLAY_FONT_SIZE
            except Exception:
                _log.debug("live preview: overlay style not set", exc_info=True)
        self.refresh()

    def refresh(self) -> None:
        if not self.active or self.sample is None:
            return
        try:
            step = tuple(self._viewer.dims.current_step)
            k = int(step[_time_axis(step)]) if step else 0
            parts = [self.sample] + ([str(self.cell_type)] if self.cell_type else []) + [f"t {self.t_first + k}"]
            text = f" {_DOT} ".join(parts)
            ov = self._viewer.canvas.overlays.text
            if ov.text != text:
                ov.text = text
            if not ov.visible:
                ov.visible = True
            self.text = text
        except Exception:
            _log.debug("live preview: overlay not updated", exc_info=True)

    def _layer_removed(self) -> None:
        if not _has_preview_layer(self._viewer):
            self.detach(hide=True)

    def detach(self, hide: bool = True) -> None:
        viewer = self._viewer
        was_active, self.active = self.active, False
        try:
            viewer.dims.events.current_step.disconnect(self._on_step)
        except Exception:
            pass
        unregister_preview_dims_listener(viewer, self)
        if self._removed_connected:
            try:
                viewer.layers.events.removed.disconnect(self._on_removed)
            except Exception:
                pass
            self._removed_connected = False
        if hide and was_active:
            try:
                viewer.canvas.overlays.text.visible = False
            except Exception:
                pass
        self.text = ""


# ─────────────────────────────────────────────────────────────────────────────
# One sample (or Cellpose-SAM pass)
# ─────────────────────────────────────────────────────────────────────────────
class _Pass:
    """A sample begun by the run (a Cellpose-SAM pass is one (cell type, sample))."""

    def __init__(self, start):
        self.sample = str(start.sample)
        self.cell_type = getattr(start, "cell_type", None)
        self.key = (self.cell_type, self.sample)
        self.raw_path = Path(start.raw_path)
        t_range = getattr(start, "t_range", None) or (0, 0)
        self.t_first = int(t_range[0])
        self.t_end: Optional[int] = None
        self.label_paths: Dict[str, Path] = {str(k): Path(v) for k, v in dict(start.label_paths).items()}
        self.layers: Dict[str, Any] = {}  # role -> napari layer
        self.applied: Dict[str, Dict[str, Any]] = {}  # role -> style LivePreview set on that layer
        self.deleted: set = set()  # roles the user deleted (not re-added for this pass)
        self.shown_once = False

    @property
    def display(self) -> str:
        """"s1", or "s1 (tcell)" for a Cellpose-SAM pass."""
        return self.sample if self.cell_type is None else f"{self.sample} ({self.cell_type})"


# ─────────────────────────────────────────────────────────────────────────────
# LivePreview
# ─────────────────────────────────────────────────────────────────────────────
DisplaySettings = Union[Mapping, Callable[[], Optional[Mapping]], None]


class LivePreview:
    """The viewer side of the live preview (build-plan interface 4).

    Parameters
    ----------
    viewer
        The napari viewer (``napari.Viewer`` or a ``ViewerModel``).
    log
        Callable taking one message; called on the GUI thread.
    follow
        The "Follow latest" ``QCheckBox``.
    display_settings
        Optional. Visualization's saved raw display, ``behav3d_parameters["viewer_display"]
        ["channels"]`` (``{channel: {"colormap", "contrast_limits"}}``, int or str keys), or a
        callable returning it, read when a sample's layers are made.
    on_unavailable
        Optional ``callable(sample)`` (GUI thread) when the preview stops for a sample (R-19), so
        the session can add " · no preview (see log)" to its progress label. LivePreview has
        already logged the reason and disabled ``follow``.
    on_follow_hint
        Optional ``callable(sample_or_None)`` (GUI thread): the running sample to name on the
        checkbox ("Follow latest (<sample> running)", e.g. ``RunControls.set_follow_hint``) while
        not following and another sample is shown, else None.
    """

    def __init__(self, viewer, *, log: Callable[[str], Any], follow, display_settings: DisplaySettings = None,
                 on_unavailable: Optional[Callable[[str], Any]] = None,
                 on_follow_hint: Optional[Callable[[Optional[str]], Any]] = None):
        self.viewer = viewer
        self.follow = follow
        self._log_fn = log
        self._display_settings = display_settings
        self._on_unavailable = on_unavailable
        self._on_follow_hint = on_follow_hint
        self._overlay = _Overlay(viewer)
        self._running: Optional[_Pass] = None
        self._shown: Optional[_Pass] = None
        self._pending = None  # newest bundle of the running pass while another pass is shown
        self._unavailable: set = set()  # keys of passes without preview
        self._user_style: Dict[str, Dict[str, Any]] = {}  # role -> style the user changed this run
        self._busy = 0  # > 0 while LivePreview itself changes the viewer
        self._last_step: Optional[Tuple[int, ...]] = None
        self._hint: Optional[str] = None
        self._follow_saved_tip: Optional[str] = None
        self._follow_disabled_tip: Optional[str] = None
        self._finished = False
        self._closed = False
        self._dead = False  # the viewer was closed
        self._dims_connected = False
        self._removed_connected = False
        self._toggled_connected = False
        try:
            self._last_step = tuple(viewer.dims.current_step)
            viewer.dims.events.current_step.connect(self._on_dims_step)  # NOT in _preview_dims (B24)
            self._dims_connected = True
            viewer.layers.events.removed.connect(self._on_layer_removed)
            self._removed_connected = True
        except Exception:
            _log.debug("live preview: viewer listeners not connected", exc_info=True)
        try:
            follow.toggled.connect(self._on_follow_toggled)
            self._toggled_connected = True
        except Exception:
            _log.debug("live preview: follow box not connected", exc_info=True)
        _warm_up_napari()

    # ── interface ───────────────────────────────────────────────────────────
    @property
    def overlay_text(self) -> str:
        """The overlay text shown now ("s1 · t 3"), or "" when the overlay is off."""
        return self._overlay.text if self._overlay.active else ""

    def clear_viewer(self) -> int:
        """Safe clear (D3): stop playback, cut every ``_preview_dims`` listener, then remove every
        layer one by one. Returns the number of layers removed; the caller logs
        :func:`cleared_message`."""
        if self._dead or _viewer_closed(self.viewer):
            self._dead = True
            return 0
        try:
            before = len(self.viewer.layers)
        except Exception:
            before = 0
        with self._driving():
            stop_dim_playback(self.viewer)
            disconnect_all_preview_dims_listeners(self.viewer)
            remaining = clear_viewer_layers(self.viewer, log=self._log)
            self._overlay.detach(hide=True)
            if self._shown is not None:
                self._shown.layers.clear()
            self._shown = None
            self._pending = None
            self._update_hint()
        return max(0, before - remaining)

    def begin_sample(self, start) -> None:
        """A sample (or Cellpose-SAM pass) with work starts (GUI thread). Nothing is shown until
        its first frame arrives; a shown earlier sample stays until then (D14)."""
        if _off_gui_thread(self.begin_sample, start):
            return
        if self._finished or self._closed or self._check_dead():
            return
        try:
            p = _Pass(start)
        except Exception:
            _log.debug("live preview: unusable sample start", exc_info=True)
            return
        self._running = p
        self._pending = None
        self._unavailable.discard(p.key)
        self._set_follow_available(True)  # the next sample tries again (R-19)
        self._update_hint()

    def frame_ready(self, bundle) -> None:
        """A ``FrameBundle`` from the reader (GUI thread): add or extend the sample's layers."""
        if _off_gui_thread(self.frame_ready, bundle):
            return
        if self._finished or self._closed or self._check_dead():
            return
        key = (getattr(bundle, "cell_type", None), str(bundle.sample))
        shown, running = self._shown, self._running
        if shown is not None and shown.key == key:
            target = shown
        elif running is not None and running.key == key:
            target = running
        else:
            return  # a late bundle of a sample no longer on screen
        if key in self._unavailable:
            return
        if getattr(bundle, "t_end", None) is None or not getattr(bundle, "raw_layers", ()):
            return  # the first timepoint of the range is not done yet: nothing to show
        try:
            if target is shown:
                self._extend(target, bundle)
            elif shown is None or self.follow.isChecked():
                self._switch(target, bundle)
            else:
                self._pending = bundle  # not following: the shown sample stays (D14)
        except Exception as exc:
            self._display_failed(target, exc)

    def preview_unavailable(self, error) -> bool:
        """The reader cannot read a sample (``PreviewUnavailable`` from ``on_error``; GUI thread).
        Logs ``str(error)`` once, disables ``follow`` and stops that sample's preview. Returns
        True when this was the first report for that sample."""
        if _off_gui_thread(self.preview_unavailable, error):
            return False
        if self._finished or self._closed or self._check_dead():
            return False
        sample = getattr(error, "sample", None)
        target = None
        for p in (self._running, self._shown):
            if p is not None and (sample is None or p.sample == str(sample)):
                target = p
                break
        if target is None:
            return False
        return self._mark_unavailable(target, str(error))

    def finish(self, outcome=None, final=()) -> None:
        """The run ended (done, stopped or failed): re-read the label layers of the sample on
        screen once from disk (R-11) and make them editable again. The overlay stays.

        ``final``: the reader's ``final_bundles()`` (optional). Bundles the reader had not handed
        on yet when the run returned are applied first, so every done timepoint is on screen:
        the shown sample's raw layers grow to its last done timepoint, or (nothing shown yet, or
        Follow latest on and another sample shown) the running sample is shown. Its labels are
        then read once, by the re-read; while following, the view moves to the newest frame.
        """
        if _off_gui_thread(self.finish, outcome, final):
            return
        if self._finished or self._closed:
            return
        follow_to = None
        if final and not self._check_dead():
            follow_to = self._apply_final(final)
        self._finished = True
        self._pending = None
        self._running = None
        self._disconnect_follow_detection()
        self._set_follow_available(True)
        self._update_hint()
        if self._check_dead():
            return
        p = self._shown
        if p is None:
            return
        failed = []
        with self._driving():
            if p.t_end is not None:
                try:
                    from behav3d.napari._live_preview_reader import label_stack_from_disk
                except Exception as exc:  # pragma: no cover - the reader ships with this module
                    label_stack_from_disk = None
                    failed.append(type(exc).__name__)
                for name, path in p.label_paths.items():
                    layer = p.layers.get(_label_role(name))
                    if layer is None or not self._in_viewer(layer) or label_stack_from_disk is None:
                        continue
                    try:
                        layer.data = label_stack_from_disk(path, p.t_first, p.t_end)
                    except Exception as exc:
                        failed.append(f"{layer.name}: {type(exc).__name__}")
            self._make_labels_editable(p)
            if follow_to is p:
                try:
                    self._go_to_newest(p)
                except Exception:
                    _log.debug("live preview: newest frame not shown", exc_info=True)
        if failed:
            self._log(f"Live preview: the final labels could not be re-read from disk ({'; '.join(failed)}); "
                      "the layers are left as they were.")
        if any(self._in_viewer(layer) for layer in p.layers.values()):
            self._overlay.show(p.sample, p.cell_type, p.t_first)

    def _apply_final(self, final) -> Optional[_Pass]:
        """Apply the reader's final bundles (see :meth:`finish`). Returns the pass to move to its
        newest frame after the re-read (Follow latest on), else None."""
        bundles = {}
        for bundle in final:
            if getattr(bundle, "t_end", None) is None or not getattr(bundle, "raw_layers", ()):
                continue
            bundles[(getattr(bundle, "cell_type", None), str(bundle.sample))] = bundle
        shown, running = self._shown, self._running
        following = self.follow.isChecked()
        if running is not None and running.key in bundles and running.key not in self._unavailable \
                and (shown is None or (shown.key != running.key and following)):
            target, bundle, switch = running, bundles[running.key], True
        elif shown is not None and shown.key in bundles and shown.key not in self._unavailable:
            target, bundle, switch = shown, bundles[shown.key], False
        else:
            return None
        try:
            if switch:
                self._switch(target, bundle)
            else:
                self._extend(target, bundle, final=True)
        except Exception as exc:
            self._display_failed(target, exc)
            return None
        return target if following and self._shown is target else None

    def close(self) -> None:
        """Stop for good (session over, or the viewer closed). Safe to call more than once. Layers
        stay in the viewer; the overlay stays while they do."""
        if self._closed:
            return
        self._closed = True
        self._pending = None
        self._running = None
        self._disconnect_follow_detection()
        if self._removed_connected:
            try:
                self.viewer.layers.events.removed.disconnect(self._on_layer_removed)
            except Exception:
                pass
            self._removed_connected = False
        if self._toggled_connected:
            try:
                self.follow.toggled.disconnect(self._on_follow_toggled)
            except Exception:
                pass
            self._toggled_connected = False
        self._set_follow_available(True)
        p, self._shown = self._shown, None
        if self._dead or _viewer_closed(self.viewer):
            self._dead = True
            return
        if p is not None and not self._finished:
            self._make_labels_editable(p)  # never leave preview labels read-only
        if not _has_preview_layer(self.viewer):
            self._overlay.detach(hide=True)

    # ── layers ──────────────────────────────────────────────────────────────
    def _switch(self, p: _Pass, bundle) -> None:
        """Show pass ``p`` instead of the shown one. New layers are added before the old ones are
        removed, so the viewer never empties: the camera and the Z step stay."""
        viewer = self.viewer
        old = self._shown
        with self._driving():
            saved_step = tuple(viewer.dims.current_step) if old is not None else None
            picked = self._selected()  # before napari selects each added layer
            if old is not None:
                self._remember_user_style(old)
            # Cellpose-SAM: the next pass of the same sample keeps its raw (and same-named) layers
            reuse = {}
            if old is not None and old.sample == p.sample:
                reuse = {role: layer for role, layer in old.layers.items() if self._in_viewer(layer)}
            p.layers, p.deleted = {}, set()
            added = []
            try:
                for c, data in enumerate(bundle.raw_layers):
                    role = f"Ch{c}"
                    layer = reuse.pop(role, None)
                    if layer is not None:
                        layer.data = data
                        p.applied[role] = old.applied.get(role, {})
                    else:
                        layer = self._add_image(p, c, data, bundle)
                        added.append(layer)
                    p.layers[role] = layer
                for name, data in bundle.label_layers.items():
                    role = _label_role(name)
                    layer = reuse.pop(role, None)
                    if layer is not None:
                        layer.data = data
                        layer.editable = False
                        p.applied[role] = old.applied.get(role, {})
                    else:
                        layer = self._add_labels(p, name, data)
                        added.append(layer)
                    p.layers[role] = layer
            except Exception:
                for layer in added:  # nothing new stays when the sample cannot be shown
                    self._remove_layer(layer)
                raise
            if old is not None:
                kept = set(map(id, p.layers.values()))
                for layer in list(old.layers.values()):
                    if id(layer) not in kept:
                        self._remove_layer(layer)
                old.layers.clear()
            # a Cellpose-SAM pass of the same sample keeps a pick of a layer it kept (X21)
            kept_pick = [layer for layer in picked[0] if any(layer is k for k in p.layers.values())]
            self._select(p, (kept_pick, picked[1]) if kept_pick else None)
            self._shown = p
            self._pending = None
            p.t_first, p.t_end = int(bundle.t_first), int(bundle.t_end)
            if saved_step is not None:
                self._restore_other_axes(saved_step)
            if old is None or self.follow.isChecked():
                self._go_to_newest(p)  # the first sample shown opens on its newest frame
        if not p.shown_once:
            p.shown_once = True
            self._log(f"Live preview: {p.display}")
        self._overlay.show(p.sample, p.cell_type, p.t_first)
        self._update_hint()

    def _extend(self, p: _Pass, bundle, final: bool = False) -> None:
        """New frames of the shown pass: swap in the longer arrays (only when the unbroken run of
        done timepoints grew) and, while following, move to the newest frame.

        ``final`` (end of the run): only the raw layers are swapped and the step is not moved;
        :meth:`finish` re-reads the labels from disk and then moves the step, so the visible
        label frame is read once."""
        t_end = int(bundle.t_end)
        if p.t_end is not None and t_end < p.t_end:
            return  # an older bundle that arrived late
        grew = p.t_end is None or t_end > p.t_end
        new_labels = [name for name in bundle.label_layers
                      if _label_role(name) not in p.layers and _label_role(name) not in p.deleted]
        if grew or new_labels:
            with self._driving():
                picked = self._selected() if new_labels else None  # napari selects an added layer
                unsliced = []  # layers whose new array napari has not sliced yet
                if grew:
                    for c, data in enumerate(bundle.raw_layers):
                        layer = p.layers.get(f"Ch{c}")
                        if layer is not None and self._in_viewer(layer):
                            if _swap_data(layer, data):
                                unsliced.append(layer)
                for name, data in bundle.label_layers.items():
                    role = _label_role(name)
                    layer = p.layers.get(role)
                    if layer is None:
                        if role in p.deleted:
                            continue
                        p.layers[role] = self._add_labels(p, name, data)  # its zarr appeared later
                    elif grew and not final and self._in_viewer(layer):
                        if _swap_data(layer, data):
                            unsliced.append(layer)
                        layer.editable = False  # napari's data setter turned editing back on
                if picked is not None:
                    self._select(p, picked)
                if grew:
                    p.t_end = t_end
                step = tuple(self.viewer.dims.current_step)
                if not final and self.follow.isChecked():
                    self._go_to_newest(p)  # napari slices every layer at the new step
                if unsliced and tuple(self.viewer.dims.current_step) == step:
                    for layer in unsliced:  # the step did not move: slice each new array once
                        layer.refresh()
        if any(self._in_viewer(layer) for layer in p.layers.values()):
            self._overlay.show(p.sample, p.cell_type, p.t_first)  # re-registers a cut listener (B24)

    def _add_image(self, p: _Pass, c: int, data, bundle):
        role = f"Ch{c}"
        style = self._user_style.get(role, {})
        saved = self._saved_display(c) or {}
        colormap = style.get("colormap") or saved.get("colormap") or self._default_colormap(c)
        if "contrast_limits" in style:
            clim = tuple(style["contrast_limits"])
        elif saved.get("contrast_limits") is not None:
            clim = tuple(float(v) for v in saved["contrast_limits"])
        else:
            clim = self._first_frame_range(bundle, c)
        kwargs = dict(name=layer_name(p.sample, role), colormap=colormap, blending="additive",
                      contrast_limits=clim, rgb=False, multiscale=False, axis_labels=AXIS_LABELS,
                      metadata={PREVIEW_KEY: True}, visible=bool(style.get("visible", True)),
                      cache=_NAPARI_DASK_CACHE)
        if "opacity" in style:
            kwargs["opacity"] = float(style["opacity"])
        try:
            layer = self.viewer.add_image(data, **kwargs)
        except (KeyError, ValueError, TypeError):
            # a saved or carried colormap/contrast napari does not accept: use the defaults
            kwargs.update(colormap=self._default_colormap(c), contrast_limits=self._first_frame_range(bundle, c))
            layer = self.viewer.add_image(data, **kwargs)
        p.applied[role] = self._style_of(layer)
        return layer

    def _add_labels(self, p: _Pass, name: str, data):
        role = _label_role(name)
        style = self._user_style.get(role, {})
        kwargs = dict(name=layer_name(p.sample, role), multiscale=False, axis_labels=AXIS_LABELS,
                      metadata={PREVIEW_KEY: True}, visible=bool(style.get("visible", name != DEAD_MASK)),
                      cache=_NAPARI_DASK_CACHE)
        if "opacity" in style:
            kwargs["opacity"] = float(style["opacity"])
        layer = self.viewer.add_labels(data, **kwargs)
        layer.editable = False  # read-only while the run goes (R-6)
        p.applied[role] = self._style_of(layer)
        return layer

    def _selected(self) -> Tuple[list, Any]:
        """The viewer's layer selection now: (selected layers, active layer or None)."""
        try:
            sel = self.viewer.layers.selection
            return list(sel), sel.active
        except Exception:
            return [], None

    def _select(self, p: _Pass, picked=None) -> None:
        """Select the layers of ``picked`` (from :meth:`_selected`) that are still in the viewer;
        when none are, select the first visible layer of ``p`` (Ch0 unless the user hid it).

        napari selects every layer it adds, so without this the hidden "<sample> – dead mask"
        (added last) is selected and the layer controls show the dimmed tools of a hidden layer
        (X21; mockups M13–M16 show Ch0 selected). Called only when the preview adds layers (a
        sample's first frame or the next sample, and a label layer whose zarr appeared later),
        never on an ordinary frame update."""
        try:
            sel = self.viewer.layers.selection
            layers = picked[0] if picked is not None else []
            keep = [layer for layer in layers if self._in_viewer(layer)]
            if keep:
                sel.clear()
                sel.update(keep)  # one layer: napari makes it the active one again
                return
            for layer in p.layers.values():
                if self._in_viewer(layer) and layer.visible:
                    sel.active = layer
                    return
        except Exception:
            _log.debug("live preview: layer selection not set", exc_info=True)

    def _remove_layer(self, layer) -> None:
        try:
            if self._in_viewer(layer):
                self.viewer.layers.remove(layer)
        except Exception:
            _log.debug("live preview: layer not removed", exc_info=True)

    def _make_labels_editable(self, p: _Pass) -> None:
        for layer in p.layers.values():
            try:
                if _is_labels(layer):
                    layer.editable = True
            except Exception:
                pass

    def _in_viewer(self, layer) -> bool:
        try:
            return any(existing is layer for existing in self.viewer.layers)
        except Exception:
            return False

    @staticmethod
    def _first_frame_range(bundle, c: int) -> Tuple[float, float]:
        """Contrast limits of channel ``c``: napari's own default for the first done frame."""
        import numpy as np
        from napari.layers.utils.layer_utils import calc_data_range

        raw = getattr(bundle, "raw", None)
        # a final bundle without a cached frame: the newest frame of the lazy layer array
        frame = raw[c] if raw is not None else np.asarray(bundle.raw_layers[c][-1])
        lo, hi = calc_data_range(frame)
        return float(lo), float(hi)

    def _saved_display(self, c: int) -> Optional[Mapping]:
        settings = self._display_settings
        try:
            if callable(settings):
                settings = settings()
            if not settings:
                return None
            saved = settings.get(c) or settings.get(str(c))
            return saved if isinstance(saved, Mapping) else None
        except Exception:
            return None

    @staticmethod
    def _default_colormap(c: int) -> str:
        colors = _palette()
        return colors[c % len(colors)]

    # ── style carried per role (R-8) ────────────────────────────────────────
    @staticmethod
    def _style_of(layer) -> Dict[str, Any]:
        from napari.layers import Image

        style: Dict[str, Any] = {"visible": bool(layer.visible), "opacity": float(layer.opacity)}
        if isinstance(layer, Image):
            try:
                style["colormap"] = str(layer.colormap.name)
                style["contrast_limits"] = tuple(float(v) for v in layer.contrast_limits)
            except Exception:
                pass
        return style

    def _remember_user_style(self, p: _Pass) -> None:
        """Keep every property the user changed on ``p``'s layers (vs. what LivePreview set)."""
        for role, layer in p.layers.items():
            if not self._in_viewer(layer):
                continue
            try:
                now = self._style_of(layer)
            except Exception:
                continue
            applied = p.applied.get(role, {})
            for prop, value in now.items():
                if applied.get(prop) != value:
                    self._user_style.setdefault(role, {})[prop] = value

    # ── dims ────────────────────────────────────────────────────────────────
    @contextmanager
    def _driving(self):
        """LivePreview (or napari, because of LivePreview) changes the viewer: step changes made
        inside do not count as the user's."""
        self._busy += 1
        try:
            yield
        finally:
            self._busy -= 1
            if self._busy == 0:
                try:
                    self._last_step = tuple(self.viewer.dims.current_step)
                except Exception:
                    pass

    def _go_to_newest(self, p: _Pass) -> None:
        if p.t_end is None:
            return
        step = tuple(self.viewer.dims.current_step)
        axis = _time_axis(step)
        k = p.t_end - p.t_first
        if step and int(step[axis]) != k:
            self.viewer.dims.set_current_step(axis, k)

    def _restore_other_axes(self, saved: Tuple[int, ...]) -> None:
        """Keep the Z step (and any other non-time step) across a sample switch."""
        dims = self.viewer.dims
        now = tuple(dims.current_step)
        if len(now) != len(saved):
            return
        t_axis = _time_axis(now)
        for axis, value in enumerate(saved):
            if axis == t_axis or int(now[axis]) == int(value):
                continue
            try:
                if int(value) < int(dims.nsteps[axis]):
                    dims.set_current_step(axis, int(value))
            except Exception:
                pass

    def _on_dims_step(self, event=None) -> None:
        """Follow-latest detection (B24): a time-step change LivePreview did not make unticks it."""
        try:
            step = tuple(self.viewer.dims.current_step)
        except Exception:
            return
        previous, self._last_step = self._last_step, step
        if self._busy or self._finished or self._closed or self._dead:
            return
        if previous is None or len(previous) != len(step) or self._shown is None:
            return
        axis = _time_axis(step)
        if step[axis] == previous[axis]:
            return
        self._overlay.refresh()
        try:
            if self.follow.isChecked():
                self.follow.setChecked(False)  # a user change of the time step (R-7)
        except Exception:
            pass

    def _disconnect_follow_detection(self) -> None:
        if self._dims_connected:
            try:
                self.viewer.dims.events.current_step.disconnect(self._on_dims_step)
            except Exception:
                pass
            self._dims_connected = False

    # ── follow latest ───────────────────────────────────────────────────────
    def _on_follow_toggled(self, checked: bool) -> None:
        if self._finished or self._closed or self._check_dead():
            return
        if checked:
            running, shown, pending = self._running, self._shown, self._pending
            try:
                if (running is not None and running is not shown and pending is not None
                        and running.key not in self._unavailable):
                    self._switch(running, pending)  # ticking switches to the running sample
                elif shown is not None:
                    with self._driving():
                        self._go_to_newest(shown)
                    self._overlay.refresh()
            except Exception as exc:
                self._display_failed(running if running is not None else shown, exc)
        self._update_hint()

    def _update_hint(self) -> None:
        running, shown = self._running, self._shown
        hint = None
        if (not self._finished and running is not None and shown is not None and running.key != shown.key):
            try:
                if not self.follow.isChecked():
                    hint = running.display
            except Exception:
                hint = None
        if hint == self._hint:
            return
        self._hint = hint
        if self._on_follow_hint is not None:
            try:
                self._on_follow_hint(hint)
            except Exception:
                _log.debug("live preview: follow hint callback failed", exc_info=True)

    def _set_follow_available(self, available: bool, tooltip: Optional[str] = None) -> None:
        """Disable "Follow latest" (with a tooltip) while the running sample has no preview, and
        put it back as it was afterwards."""
        follow = self.follow
        try:
            if not available:
                if self._follow_disabled_tip is None:
                    self._follow_saved_tip = follow.toolTip()
                self._follow_disabled_tip = tooltip or ""
                follow.setEnabled(False)
                follow.setToolTip(self._follow_disabled_tip)
            elif self._follow_disabled_tip is not None:
                follow.setEnabled(True)
                if follow.toolTip() == self._follow_disabled_tip:
                    follow.setToolTip(self._follow_saved_tip or "")
                self._follow_disabled_tip = None
                self._follow_saved_tip = None
        except Exception:
            _log.debug("live preview: follow box not updated", exc_info=True)

    # ── preview unavailable (R-19) ──────────────────────────────────────────
    def _display_failed(self, p: Optional[_Pass], exc: BaseException) -> None:
        """An update raised: no preview for this sample from now on (one log line)."""
        _log.debug("live preview: update failed", exc_info=(type(exc), exc, exc.__traceback__))
        if p is None or self._dead or self._check_dead():
            return
        from behav3d.napari._live_preview_reader import PreviewUnavailable

        message = str(PreviewUnavailable(p.sample, p.raw_path,
                                         f"the viewer could not show it ({type(exc).__name__})"))
        self._mark_unavailable(p, message)

    def _mark_unavailable(self, p: _Pass, message: str) -> bool:
        if p.key in self._unavailable:
            return False
        self._unavailable.add(p.key)
        if p is self._running and p is not self._shown:
            self._pending = None
        self._log(message)
        if p is self._running:
            self._set_follow_available(False, f"No preview for {p.sample} (see log)")
        if self._on_unavailable is not None:
            try:
                self._on_unavailable(p.sample)
            except Exception:
                _log.debug("live preview: on_unavailable callback failed", exc_info=True)
        return True

    # ── deleted layers (R-23) ───────────────────────────────────────────────
    def _on_layer_removed(self, event=None) -> None:
        layer = getattr(event, "value", None)
        p = self._shown
        if layer is None or p is None:
            return
        role = next((r for r, lyr in p.layers.items() if lyr is layer), None)
        if role is None:
            return
        del p.layers[role]
        if self._busy or self._finished or self._closed or self._dead:
            return
        p.deleted.add(role)
        name = str(getattr(layer, "name", role))
        # logged on the next event-loop turn: napari.Viewer.close() also removes every layer, and
        # nothing may be logged after the viewer closed (R-23)
        _defer(lambda: self._log_deleted(name))

    def _log_deleted(self, name: str) -> None:
        if self._closed or self._finished or self._check_dead():
            return
        self._log(f"{name} removed; it comes back with the next sample")

    # ── misc ────────────────────────────────────────────────────────────────
    def _check_dead(self) -> bool:
        if not self._dead and _viewer_closed(self.viewer):
            self._dead = True
            self._pending = None
        return self._dead

    def _log(self, message: str) -> None:
        if self._dead:
            return
        try:
            self._log_fn(message)
        except Exception:
            _log.debug("live preview: log callback failed", exc_info=True)
