"""Cellpose-SAM (Cellpose v4) segmentation.

Zero-shot instance segmentation: unlike the Cellpose v3 path in
:mod:`behav3d.preprocessing.segmentation.cellpose_prediction`, no model file,
annotations or fine-tuning are required.

Cellpose v4 cannot share an interpreter with the ``cellpose==3.1.1.2`` that the
v3 path pins, so inference happens in a sidecar environment (see
:mod:`behav3d.preprocessing.segmentation.cpsam_env`) via
:mod:`behav3d.preprocessing.segmentation._cpsam_worker`. This module is the
parent half: it resolves channels/anisotropy from metadata, pre-allocates the
output zarr, drives the worker, and syncs the metadata CSV.

Output matches the pipeline contract exactly - a ``(T, Z, Y, X)`` ``uint16``
label zarr at ``{output_dir}/images/{sample}/{sample}_{cell_type}_segments.zarr``
plus the ``{prefix}_{cell_type}_segments_image_path`` metadata column - so every
tracker consumes it with no changes.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from behav3d.io.images import load_image
from behav3d.io.formats.zarr import write_zarr_parallel
from behav3d.core.metadata import (
    detect_organoid_types_from_metadata,
    detect_immune_cell_types_from_metadata,
    detect_other_cell_types_from_metadata,
    resolve_metadata_csv_path,
)
from behav3d.preprocessing.segmentation.cpsam_env import (
    build_worker_env,
    cpsam_env_status,
    find_cpsam_python,
)
from behav3d.core.live_run import NULL_EVENTS, SampleStart
from behav3d.core.run_plan import Action
from behav3d.preprocessing.segmentation.segment_journal import (
    JOURNAL_VERSION,
    journal_path,
    params_fingerprint,
    read_journal,
    write_journal,
)

_WORKER = Path(__file__).with_name("_cpsam_worker.py")

_log = logging.getLogger(__name__)

#: How long the run loop waits for the worker's next stdout line before it checks
#: the stop request again (D11). One Cellpose-SAM frame can take minutes, so the
#: stop request cannot wait for the next event.
_POLL_S = 1.0

#: Grace period for a terminated worker to exit before it is killed, and for the
#: reader threads to see the end of its pipes.
_REAP_S = 5.0

#: Put on the stdout queue when the worker's stdout has closed.
_EOF = object()

#: Available zero-shot backbones. ``cpsam`` is the original Cellpose-SAM
#: (April 2025); ``cpsam_v2`` (June 2026) is cellpose's current default;
#: ``cpdino`` uses a DINOv3 backbone and needs an extra install, so it is not
#: offered by default.
CPSAM_MODELS = ("cpsam", "cpsam_v2")

#: BEHAV3D defaults for Cellpose-SAM. These intentionally differ from cellpose's
#: own defaults in two places, both of which would otherwise destroy data:
#:
#: * ``min_size``: cellpose defaults to 15 and filters *inside* eval, which is
#:   irreversible and cannot be previewed. We keep everything and apply
#:   BEHAV3D's own previewable size filter afterwards.
#: * ``max_size_fraction``: cellpose defaults to 0.4, silently deleting any
#:   object covering >40% of the frame. That routinely eats large organoids.
DEFAULT_SAM_PARAMS = {
    "diameter": None,            # blank => auto; Cellpose-SAM is size-robust
    "flow_threshold": 0.4,       # ignored by cellpose when do_3D=True
    "cellprob_threshold": 0.0,
    "niter": 0,                  # 0 => proportional to diameter
    "do_3D": True,
    "stitch_threshold": 0.0,     # only used when do_3D=False
    "flow3D_smooth": 0.0,
    "batch_size": 8,             # lower this first if the GPU runs out of memory
    "min_size": 1,
    "max_size_fraction": 1.0,
    "norm_percentile_low": 1.0,
    "norm_percentile_high": 99.0,
    "norm3D": True,
    "sharpen_radius": 0.0,
    "smooth_radius": 0.0,
    "tile_norm_blocksize": 0.0,
    "tile_norm_smooth3D": 0.0,
    "invert": False,
    # BEHAV3D post-process, not a cellpose setting: drop labels that occupy a
    # single slice along Z, Y or X. Cellpose leaves flat fragments on the first
    # and last Z slice (especially in 2D+stitch mode), and they are otherwise
    # indistinguishable from real objects to the trackers.
    "drop_2d_segments": True,
}

#: Interactive size filter, in native voxels. ``None``/0 disables a bound.
DEFAULT_SIZE_FILTER = {"size_min": 0, "size_max": 0}

#: Version tag for the on-disk progress journal. Re-exported from
#: :mod:`behav3d.preprocessing.segmentation.segment_journal`, which owns the schema.
_JOURNAL_VERSION = JOURNAL_VERSION


def power_safe_settings(n_cpus: Optional[int] = None) -> dict:
    """Return the conservative overrides for power-constrained machines.

    A full Cellpose-SAM run is one of the rare workloads that pins the GPU *and*
    every CPU core for minutes at a time. Laptops in particular size their power
    delivery for one rail at a time, and the shortfall on the other is covered by
    the battery; once that battery ages, the transient sag can trip the machine's
    over-current protection and cut power outright - no traceback, no dump, just
    off. These settings trade throughput for a much flatter power profile.
    """
    if n_cpus is None:
        n_cpus = os.cpu_count() or 4
    return {
        "batch_size": 2,                     # smaller GPU bursts
        "n_threads": max(1, int(n_cpus) // 4),  # leave most cores idle
        "cooldown_s": 5.0,                   # recovery window between frames
    }


class CellposeSAMEnvironmentError(RuntimeError):
    """Raised when the Cellpose-SAM sidecar environment is missing or broken."""


def _resolve_category(cell_type, organoid_types, immune_types, other_types):
    """Return ``(prefix, category_name)`` for *cell_type*, mirroring the v3 path."""
    if cell_type in organoid_types:
        return "or", "organoid"
    if cell_type in immune_types:
        return "im", "immune"
    if cell_type in other_types:
        return "ot", "other"
    raise ValueError(
        f"Cell type '{cell_type}' not found in metadata. Available types - "
        f"Organoids: {organoid_types}, Immune: {immune_types}, Other: {other_types}"
    )


def _channels_for_cell_type(config: Optional[dict], cell_type: str) -> list:
    """Return the raw channel indices selected for *cell_type*.

    Reads ``cellpose_sam.channel_selection`` (set on the Cellpose-SAM page's
    channel selection panel) - a plain ``{cell_type: [channel_idx, ...]}``
    map, uniform across samples (like ``cellpose_sam.size_filter``). This is
    intentionally separate from classic Cellpose v3's ``cellpose.channel_labels``
    block; the two backends no longer share channel configuration.
    """
    channel_selection = ((config or {}).get("cellpose_sam") or {}).get("channel_selection") or {}
    channels = channel_selection.get(cell_type) or []
    if not channels:
        raise ValueError(
            f"No channels selected for '{cell_type}'. Configure it on the "
            "Cellpose-SAM page's channel selection panel."
        )
    return sorted(int(c) for c in channels)


def _ensure_sidecar(config: dict | None = None) -> Path:
    """Return the sidecar interpreter, or raise with actionable guidance."""
    status = cpsam_env_status(config)
    if not status["available"]:
        raise CellposeSAMEnvironmentError(
            f"Cellpose-SAM environment is not ready: {status['error']}\n"
            "Use 'Set up Cellpose-SAM environment' in the segmentation panel, or run "
            "behav3d.preprocessing.segmentation.cpsam_env.create_cpsam_env()."
        )
    python = find_cpsam_python(config)
    if python is None:  # pragma: no cover - guarded by status above
        raise CellposeSAMEnvironmentError("Cellpose-SAM interpreter disappeared.")
    return python


def _describe_device(ready_event: dict) -> str:
    """Render a worker ``ready`` event as a human-checkable device line.

    ``cuda:0`` alone is not verifiable by the user: it is an index into whatever
    ``CUDA_VISIBLE_DEVICES`` exposed, not a physical slot. Naming the card, its
    VRAM and where the weights actually landed makes a silent CPU fallback or a
    wrong-GPU selection visible in the log instead of only as a slow run.
    """
    name = ready_event.get("gpu_name")
    if not name:
        return "device=CPU"
    parts = [f"device={ready_event.get('device')} ({name}"]
    if ready_event.get("gpu_total_mb"):
        parts.append(f", {ready_event['gpu_total_mb']} MB")
    parts.append(f", CUDA_VISIBLE_DEVICES={ready_event.get('cuda_visible_devices')})")
    line = "".join(parts)
    weights = ready_event.get("weights_device")
    if weights and not str(weights).startswith("cuda"):
        line += f"  [WARNING] weights are on {weights} - running on CPU!"
    return line


def _stream_stderr(proc: subprocess.Popen, tail: deque, lock: threading.Lock) -> None:
    """Echo the worker's stderr to the real stderr live, in a background thread.

    The worker redirects cellpose's own logger/tqdm chatter to stderr. Reading
    it only after ``proc.wait()`` (the previous approach) means a single long
    ``model.eval()`` call gives zero terminal feedback until it's already
    finished. Streaming it concurrently surfaces that chatter - including
    cellpose's own progress bars - live while the call is still running.

    This loop must keep draining for as long as the worker lives: once the pipe
    fills, the worker blocks on its next stderr write (a tqdm refresh is enough),
    which hangs whatever it was doing with no error. So a failed echo is ignored
    rather than allowed to end the loop.
    """
    if proc.stderr is None:
        return
    try:
        for line in proc.stderr:
            with lock:
                tail.append(line.rstrip("\n"))
            try:
                sys.stderr.write(line)
                sys.stderr.flush()
            except Exception:
                pass
    except Exception as exc:
        with lock:
            tail.append(f"[stderr reader stopped: {exc!r}]")


def _stream_stdout(proc: subprocess.Popen, lines: queue.Queue, failure: list) -> None:
    """Put each line of the worker's stdout on *lines*, then :data:`_EOF`.

    Runs in a background thread, like :func:`_stream_stderr`, so that the run loop
    can wait for the next event with a timeout and still see a stop request while
    the worker is busy with one long frame (D11). It ends when the pipe closes:
    when the worker exits or is terminated. A read error is put in *failure*.
    """
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                lines.put(line)
    except Exception as exc:
        failure.append(exc)
    finally:
        lines.put(_EOF)


def _reap(proc: subprocess.Popen) -> None:
    """Make sure the worker has exited and has been waited for.

    A worker that still runs is terminated; one that ignores that for
    :data:`_REAP_S` seconds is killed. Waiting for it leaves no orphan or zombie
    process behind, whichever way the run ended.
    """
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=_REAP_S)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=_REAP_S)
    except subprocess.TimeoutExpired:  # pragma: no cover - a killed process exits
        _log.warning("Cellpose-SAM worker (pid %s) did not exit after kill.", proc.pid)


def _run_worker(
    job: dict,
    python: Path,
    device: str,
    force_cpu: bool,
    on_event: Optional[Callable[[dict], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    n_threads: Optional[int] = None,
    stop=None,
) -> bool:
    """Spawn the sidecar worker for one job and stream its JSON Lines events.

    The worker's stdout and stderr are read on two background threads. This loop
    takes the stdout lines from a queue and waits at most :data:`_POLL_S` seconds
    for the next one, so *stop* (a :class:`behav3d.core.live_run.StopRequest`) is
    checked after every event and at least once a second, even while the worker
    is inside one long frame (D11). On a stop the worker is terminated, so the
    frame it had started is dropped: it never sent its ``progress`` event, so the
    caller's journal does not list it. *should_cancel* is checked at the same
    points and still raises ``RuntimeError("Cellpose-SAM run cancelled.")``.

    Returns True when *stop* ended the job early, False when the worker finished.
    However this ends (finished, stopped, cancelled, a worker error, or an
    exception raised by *on_event*), the worker has exited and been waited for,
    and the reader threads have ended, before this returns or raises.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(job, fh)
        job_path = Path(fh.name)

    stderr_tail: deque = deque(maxlen=20)
    stderr_lock = threading.Lock()
    proc: Optional[subprocess.Popen] = None
    readers: list = []

    def _stop_requested() -> bool:
        return stop is not None and stop.is_set()

    def _check_cancel() -> None:
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Cellpose-SAM run cancelled.")

    try:
        proc = subprocess.Popen(
            [str(python), str(_WORKER), str(job_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # build_worker_env makes the worker write UTF-8. Left to the default, this
            # end decodes with the locale's encoding (cp1252 on Windows), which raises
            # on tqdm's block characters and kills the stderr reader.
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=build_worker_env(device=device, force_cpu=force_cpu, n_threads=n_threads),
        )

        lines: queue.Queue = queue.Queue()
        stdout_failure: list = []
        stderr_thread = threading.Thread(
            target=_stream_stderr, args=(proc, stderr_tail, stderr_lock),
            name="behav3d-cpsam-stderr", daemon=True,
        )
        stdout_thread = threading.Thread(
            target=_stream_stdout, args=(proc, lines, stdout_failure),
            name="behav3d-cpsam-stdout", daemon=True,
        )
        readers = [stderr_thread, stdout_thread]
        for reader in readers:
            reader.start()

        error: Optional[dict] = None
        while True:
            try:
                line = lines.get(timeout=_POLL_S)
            except queue.Empty:
                line = None  # no event within _POLL_S: only check stop/cancel
            if line is _EOF:
                break
            line = (line or "").strip()
            if line:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    event = None
                if not isinstance(event, dict):
                    # Anything non-JSON on stdout is a bug in the worker's stream
                    # hygiene; surface it rather than silently dropping it.
                    with stderr_lock:
                        stderr_tail.append(line)
                elif event.get("event") == "error":
                    error = event
                elif on_event is not None:
                    on_event(event)

            if _stop_requested():
                return True  # the finally block terminates and reaps the worker
            _check_cancel()

        if stdout_failure:
            raise RuntimeError(
                f"Cellpose-SAM: reading the worker's output failed: {stdout_failure[0]!r}"
            )
        # stdout is closed; wait for the exit, still answering a stop or cancel.
        while True:
            try:
                proc.wait(timeout=_POLL_S)
                break
            except subprocess.TimeoutExpired:
                if _stop_requested():
                    return True
                _check_cancel()
        stderr_thread.join(timeout=5)

        if error is not None:
            raise RuntimeError(
                f"Cellpose-SAM worker failed: {error.get('message')}\n{error.get('traceback', '')}"
            )
        if proc.returncode != 0:
            with stderr_lock:
                tail_msg = "\n".join(stderr_tail)
            raise RuntimeError(
                f"Cellpose-SAM worker exited with code {proc.returncode}:\n{tail_msg}"
            )
        return False
    finally:
        if proc is not None:
            _reap(proc)
            for reader in readers:
                reader.join(timeout=_REAP_S)
            # Close the pipes once nothing reads them any more. A reader that is
            # still blocked (a grandchild process holding the pipe open) is a
            # daemon thread and is left alone: closing under it could block here.
            if not any(reader.is_alive() for reader in readers):
                for pipe in (proc.stdout, proc.stderr):
                    try:
                        if pipe is not None:
                            pipe.close()
                    except Exception:
                        pass
        job_path.unlink(missing_ok=True)


def _timepoints_for(t_total: int, timepoint_range: Optional[Tuple[int, int]]) -> list:
    """Clamp *timepoint_range* to the data and return explicit global T indices."""
    if timepoint_range is None:
        return list(range(t_total))
    start, end = timepoint_range
    start = max(0, min(int(start), t_total - 1))
    end = max(start, min(int(end), t_total - 1))
    return list(range(start, end + 1))


def _effective_params(sam_params=None, size_filter=None) -> Tuple[dict, dict, bool]:
    """Merge caller overrides onto the BEHAV3D defaults.

    Split out of :func:`_build_job` so the resume fingerprint is computed from the
    same fully-resolved values the worker actually runs with - comparing the raw
    overrides would call two runs identical whenever one of them relied on a
    default that later changed.
    """
    sam = dict(DEFAULT_SAM_PARAMS)
    sam.update(sam_params or {})
    resolved_filter = dict(DEFAULT_SIZE_FILTER)
    resolved_filter.update(size_filter or {})
    # drop_2d_segments is a BEHAV3D post-process rather than a cellpose eval
    # kwarg, so it is lifted out of the sam block for the worker.
    drop_2d = bool(sam.pop("drop_2d_segments", True))
    return sam, resolved_filter, drop_2d


def _build_job(**kwargs) -> dict:
    """Assemble a worker job spec, filling in BEHAV3D defaults."""
    sam, size_filter, drop_2d = _effective_params(
        kwargs.pop("sam_params", None), kwargs.pop("size_filter", None)
    )
    return {
        "sam": sam,
        "size_filter": size_filter,
        "drop_2d_segments": drop_2d,
        **kwargs,
    }


# ── resume journal ──────────────────────────────────────────────────────────
#
# The journal mechanism is shared with APOC and ConvPaint in
# :mod:`behav3d.preprocessing.segmentation.segment_journal`. Only the payload
# assembled for the fingerprint is specific to this
# backend; the schema, the atomic write and the staleness rules are common.


def _params_fingerprint(model_name, channels, anisotropy, sam, size_filter, drop_2d) -> str:
    """Hash everything that changes what a segmented frame looks like.

    Resuming is only sound when the frames already on disk would have come out the
    same way today. Anything that feeds the worker's ``eval`` call or its
    post-processing therefore belongs in here; run bookkeeping (timepoint range,
    device, thread count, cooldown) deliberately does not, because none of it
    changes the resulting labels.

    The payload keys are load-bearing: changing one invalidates every journal
    written by an earlier version, forcing a full recompute for anyone mid-run.
    """
    return params_fingerprint(
        {
            "model_name": str(model_name),
            "channels": list(channels),
            "anisotropy": round(float(anisotropy), 6),
            "sam": sam,
            "size_filter": size_filter,
            "drop_2d_segments": bool(drop_2d),
        }
    )


# ── live run: events for the live preview, metadata paths after a stop ──────


def _send_event(events, name: str, *args, **kwargs) -> None:
    """Call one :class:`behav3d.core.live_run.RunEvents` hook on this worker thread.

    The hooks promise not to raise; if one does anyway, the run goes on and the
    failure is logged, because losing a long Cellpose-SAM run over a preview
    detail would be far worse than a preview that stops updating.
    """
    try:
        getattr(events, name)(*args, **kwargs)
    except Exception as exc:
        _log.warning("Cellpose-SAM: the live-run event %s failed: %r", name, exc)


def _clear_metadata_path(metadata, row_idx, column) -> None:
    """Empty ``column`` in row ``row_idx`` because its output is being recreated (R-14).

    Otherwise the old path would point at an array that has lost its frames if the
    run stops or fails before the unit completes. A completed unit gets its path
    back when it ends. Same rule as the APOC and ConvPaint backends.
    """
    if not column or column not in metadata.columns:
        return
    try:
        has_path = not pd.isna(metadata.at[row_idx, column])
    except (TypeError, ValueError):  # not a single value (duplicate index labels)
        has_path = True
    if has_path:
        metadata.at[row_idx, column] = pd.NA


def run_cellpose_sam_segmentation(
    output_dir: str | Path,
    metadata,
    label_name: Optional[str] = None,
    only_cell_types: Optional[Sequence[str]] = None,
    model_name: str = "cpsam",
    timepoint_range: Optional[Tuple[int, int]] = None,
    device: str = "auto",
    force_cpu: bool = False,
    sam_params: Optional[dict] = None,
    size_filter: Optional[dict] = None,
    overwrite_existing: bool = True,
    skip_existing: bool = False,
    resume: bool = True,
    n_threads: Optional[int] = None,
    cooldown_s: float = 0.0,
    progress_cb: Optional[Callable] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    config: Optional[dict] = None,
    plan=None,
    events=None,
    stop=None,
    **_kwargs,
):
    """Run Cellpose-SAM for one or many cell types across every sample.

    Work is done in passes of one ``(cell type, sample)`` unit each, cell type by
    cell type, with one sidecar process per pass.

    Parameters
    ----------
    label_name:
        Single cell type to segment. Ignored when *only_cell_types* is given.
    only_cell_types:
        Run these cell types in one batch. Each one uses the channels selected
        for it on the Cellpose-SAM channel selection panel.
    timepoint_range:
        ``(start_t, end_t)`` inclusive, in global indices. Frames outside the
        range keep whatever they already contained.
    device:
        ``"auto"``, ``"cpu"``, or ``"cuda:<n>"``. *force_cpu* overrides it.
    sam_params / size_filter:
        Overrides for :data:`DEFAULT_SAM_PARAMS` / :data:`DEFAULT_SIZE_FILTER`.
    plan:
        Optional ``RunPlan`` keyed by ``(sample_name, cell_type)``. When given it
        replaces ``overwrite_existing`` / ``skip_existing`` / ``resume`` per unit:
        ``SKIP`` leaves an existing array alone, ``RUN`` resumes it from the
        journal, ``OVERWRITE`` re-segments it from scratch. A unit the user
        excluded (``plan.excluding``, "Skip edited samples") is skipped even when
        its segments are missing or incomplete: nothing of it is created or written.
    events:
        A :class:`behav3d.core.live_run.RunEvents` (None = ``NULL_EVENTS``). It hears,
        on this worker thread and per ``(cell type, sample)`` pass with work in this
        run: ``sample_started`` once the pass's output zarr and journal exist and
        before the sidecar starts; ``timepoint_done(sample, t, cell_type=...)`` once
        frame ``t`` is written and journalled; ``sample_finished(sample,
        cell_type=...)`` after the metadata path is set. With or without events the
        outputs are the same.
    stop:
        A :class:`behav3d.core.live_run.StopRequest`. It is checked before each pass
        and, while the sidecar runs, after every event and at least once a second.
        On a stop the sidecar is terminated, the frame it had started is dropped
        (finished frames stay journalled, so Skip & Resume continues from them),
        and the run returns normally; the caller reads ``stop.is_set()``. A pass
        stopped part-way gets no metadata path. Whenever a pass recreates its
        output array, its path column is cleared until the pass completes (R-14).
    resume:
        Continue an interrupted run instead of starting over: keep the timepoints
        already recorded in the sidecar journal and segment only the rest. Raises
        if the settings no longer match the ones those frames were produced with.
    n_threads / cooldown_s:
        CPU thread cap and per-frame idle time. See :func:`power_safe_settings` -
        both exist to keep a machine with marginal power delivery alive through a
        long run, at the cost of wall-clock time.

    Returns
    -------
    (metadata, summary) where summary is ``{"processed": [...], "skipped": [...]}``.
    """
    assert isinstance(metadata, pd.DataFrame), "metadata must be a pandas DataFrame"
    log = log_callback or print
    output_dir = Path(output_dir)

    python = _ensure_sidecar(config)

    cell_types = list(only_cell_types) if only_cell_types else ([label_name] if label_name else [])
    if not cell_types:
        raise ValueError("Provide either label_name or only_cell_types.")

    organoid_types = detect_organoid_types_from_metadata(metadata)
    immune_types = detect_immune_cell_types_from_metadata(metadata)
    other_types = detect_other_cell_types_from_metadata(metadata)

    summary = {"processed": [], "skipped": []}

    def _unit_flags(sample_name, cell_type):
        """``(skip, overwrite, resume)`` for one (sample, cell type) unit."""
        if plan is None:
            return skip_existing, overwrite_existing, resume
        action = plan.action(sample_name, cell_type)
        if action is Action.SKIP:
            return True, False, True
        if action is Action.OVERWRITE:
            return False, True, False
        return False, False, True

    def _unit_excluded(sample_name, cell_type) -> bool:
        """An explicit user exclusion: skipped even when its output is missing (B25)."""
        is_excluded = getattr(plan, "is_excluded", None)
        return bool(is_excluded(sample_name, cell_type)) if is_excluded is not None else False

    events = NULL_EVENTS if events is None else events

    def _stop_requested() -> bool:
        return stop is not None and stop.is_set()

    units = [(ct, idx, sample) for ct in cell_types for idx, sample in metadata.iterrows()]

    # Precompute how many timepoints will actually run, across every unit, so
    # progress can be reported per-timepoint (smoothly, within a single long
    # sample) rather than only once per cell_type x sample unit.
    total_ticks = 0
    unit_ticks = [0] * len(units)
    for unit_i, (cell_type, _idx, sample) in enumerate(units):
        sample_name = sample["sample_name"]
        sample_dir = output_dir / "images" / str(sample_name)
        raw_zarr = sample_dir / f"{sample_name}.zarr"
        out_zarr = sample_dir / f"{sample_name}_{cell_type}_segments.zarr"
        u_skip, _u_over, u_resume = _unit_flags(sample_name, cell_type)
        if not raw_zarr.exists() or (
            u_skip and (out_zarr.exists() or _unit_excluded(sample_name, cell_type))
        ):
            continue
        try:
            t_total = load_image(raw_zarr).shape[0]
        except Exception:
            continue
        wanted = _timepoints_for(t_total, timepoint_range)
        if u_resume:
            # Best-effort only: this drives the progress bar's denominator. The
            # authoritative (fingerprint-checked) filtering happens per unit below,
            # so a journal that turns out to be unusable just makes the bar jump.
            journal = read_journal(journal_path(out_zarr))
            if journal:
                done = set(journal.get("done") or ())
                wanted = [t for t in wanted if t not in done]
        unit_ticks[unit_i] = len(wanted)
        total_ticks += len(wanted)

    # Where each pass sits among the passes with work, for the live preview's
    # "tcell (1/2) · s1 (1/2)" label. The totals are the same best-effort count as
    # total_ticks above; the positions count the passes actually started.
    n_work_samples = {
        ct: sum(1 for i, (c, _x, _s) in enumerate(units) if c == ct and unit_ticks[i] > 0)
        for ct in cell_types
    }
    n_work_cell_types = sum(1 for ct in cell_types if n_work_samples[ct])
    passes_started: dict = {}  # cell type -> passes started so far, in start order

    def _pass_position(cell_type):
        """``(index, n_samples, ct_index, n_cell_types)`` of the pass starting now, 0-based."""
        if cell_type not in passes_started:
            passes_started[cell_type] = 0
        index = passes_started[cell_type]
        passes_started[cell_type] += 1
        ct_index = list(passes_started).index(cell_type)
        return (index, max(n_work_samples[cell_type], index + 1),
                ct_index, max(n_work_cell_types, ct_index + 1))

    completed_ticks = 0
    stopped = False
    pbar = tqdm(total=total_ticks, desc="Cellpose-SAM", unit="frame",
                file=sys.stdout, dynamic_ncols=True)
    try:
        for unit_i, (cell_type, idx, sample) in enumerate(units):
            # Stop before the next pass: it is not started and nothing of it is touched.
            if _stop_requested():
                stopped = True
                break
            prefix, category = _resolve_category(cell_type, organoid_types, immune_types, other_types)
            path_col = f"{prefix}_{cell_type}_segments_image_path"
            if path_col not in metadata.columns:
                metadata[path_col] = pd.NA
            metadata[path_col] = metadata[path_col].astype("object")

            sample_name = sample["sample_name"]
            tag = f"{cell_type} / {sample_name}"
            pbar.set_description(f"Cellpose-SAM {tag}")
            if progress_cb is not None:
                try:
                    progress_cb(completed_ticks, total_ticks, f"Cellpose-SAM {tag}")
                except Exception:
                    pass

            sample_dir = output_dir / "images" / str(sample_name)
            sample_dir.mkdir(parents=True, exist_ok=True)
            raw_zarr = sample_dir / f"{sample_name}.zarr"
            if not raw_zarr.exists():
                log(f"  [SKIP] Zarr file missing for {sample_name}, run image preprocessing first.")
                summary["skipped"].append(f"{tag} (no zarr)")
                continue

            out_zarr = sample_dir / f"{sample_name}_{cell_type}_segments.zarr"
            u_skip, u_over, u_resume = _unit_flags(sample_name, cell_type)
            if u_skip and out_zarr.exists():
                log(f"  [SKIP] {tag}: segments already exist.")
                summary["skipped"].append(f"{tag} (exists)")
                metadata.at[idx, path_col] = str(out_zarr)
                continue
            if u_skip and _unit_excluded(sample_name, cell_type):
                # Excluded by the user while its segments are missing: create nothing.
                log(f"  [SKIP] {tag}: excluded from this run; its segments are not created.")
                summary["skipped"].append(f"{tag} (excluded)")
                continue

            images = load_image(raw_zarr)
            t_total, _c, z, y, x = images.shape
            timepoints = _timepoints_for(t_total, timepoint_range)
            requested = list(timepoints)

            channels = _channels_for_cell_type(config, cell_type)

            anisotropy = float(sample["pixel_distance_z"]) / float(sample["pixel_distance_xy"])

            eff_sam, eff_size_filter, eff_drop_2d = _effective_params(sam_params, size_filter)
            fingerprint = _params_fingerprint(
                model_name, channels, anisotropy, eff_sam, eff_size_filter, eff_drop_2d
            )

            # Recreate the array only when it is absent, mis-shaped, or a full-range
            # overwrite was requested. Never recreate for a sub-range run: doing so
            # would zero every timepoint outside the range. Never recreate when
            # resuming either - that is the whole point.
            #
            # The manual-edit warning predicts this decision and the journal check
            # below with behav3d.core.manual_edits.sam_unit_rewrites (B8); change
            # both together. test/test_cpsam_stop.py checks that they agree.
            recreate = u_over and timepoint_range is None and not u_resume
            if not out_zarr.exists():
                recreate = True
            else:
                try:
                    import zarr

                    existing = zarr.open(str(out_zarr), mode="r")
                    if tuple(existing.shape) != (t_total, z, y, x) or np.dtype(existing.dtype) != np.uint16:
                        recreate = True
                except Exception:
                    recreate = True

            journal_file = journal_path(out_zarr)
            journal = None if recreate else read_journal(journal_file)
            # A journal only vouches for frames produced under the settings it
            # records; once those differ it says nothing about what is on disk.
            if journal is not None and journal.get("fingerprint") != fingerprint:
                if u_resume:
                    raise RuntimeError(
                        f"Cannot resume {tag}: the segmentation settings have changed since "
                        f"the interrupted run (channels, model, anisotropy, cellpose params "
                        f"or size filter).\nResuming would mix frames segmented under two "
                        f"different settings in one array.\nEither restore the previous "
                        f"settings, or untick 'Resume interrupted run' to re-segment from "
                        f"scratch."
                    )
                journal = None

            already_done = set(journal.get("done") or ()) if journal else set()
            if u_resume and already_done:
                remaining = [t for t in timepoints if t not in already_done]
                n_skip = len(timepoints) - len(remaining)
                if not remaining:
                    log(f"  [SKIP] {tag}: all {len(timepoints)} timepoints already segmented.")
                    summary["skipped"].append(f"{tag} (complete)")
                    metadata.at[idx, path_col] = str(out_zarr)
                    continue
                log(f"  [RESUME] {tag}: {n_skip} timepoints already done, {len(remaining)} to go.")
                timepoints = remaining

            if recreate:
                _clear_metadata_path(metadata, idx, path_col)
            write_zarr_parallel(
                out_zarr,
                shape=(t_total, z, y, x),
                dtype=np.uint16,
                chunks=(1, z, y, x),
                overwrite=recreate,
            )

            journal = {
                "version": _JOURNAL_VERSION,
                "fingerprint": fingerprint,
                "shape": [t_total, z, y, x],
                "dtype": "uint16",
                "channels": list(channels),
                "model_name": str(model_name),
                "done": sorted(already_done),
                "frames": (journal.get("frames") if journal else None) or {},
            }
            write_journal(journal_file, journal)

            log(
                f"Cellpose-SAM ({model_name}) '{cell_type}' [{category}] on {sample_name}: "
                f"channel{'s' if len(channels) > 1 else ''} {channels}, "
                f"{len(timepoints)}/{t_total} timepoints, anisotropy {anisotropy:.2f}"
            )

            job = _build_job(
                mode="run",
                raw_zarr=str(raw_zarr),
                out_zarr=str(out_zarr),
                channels=channels,
                timepoints=timepoints,
                model_name=model_name,
                force_cpu=force_cpu,
                anisotropy=anisotropy,
                sam_params=sam_params,
                size_filter=size_filter,
                n_threads=n_threads,
                cooldown_s=cooldown_s,
            )

            # Live preview: this pass has work. Sent once the output zarr and its
            # journal exist and before the sidecar starts, so a Stop before the
            # sidecar's first frame still names this pass.
            pass_sample = str(sample_name)
            index, n_samples, ct_index, n_cell_types = _pass_position(cell_type)
            _send_event(events, "sample_started", SampleStart(
                sample=pass_sample,
                raw_path=raw_zarr,
                axis_order="TCZYX",  # images/<s>/<s>.zarr, as load_image reads it above
                t_range=(requested[0], requested[-1]) if requested else (0, -1),
                label_paths={cell_type: out_zarr},
                done=frozenset(requested) - frozenset(timepoints),
                index=index,
                n_samples=n_samples,
                cell_type=cell_type,
                ct_index=ct_index,
                n_cell_types=n_cell_types,
            ))
            done_now: set = set()  # frames this pass finished in this run

            def _on_event(event, _tag=tag, _journal=journal, _journal_file=journal_file,
                          _sample=pass_sample, _cell_type=cell_type, _done_now=done_now):
                nonlocal completed_ticks
                if event.get("event") == "progress":
                    completed_ticks += 1
                    pbar.update(1)
                    # Persisted per frame, before anything else: the failure this
                    # guards against gives no warning and no chance to flush later.
                    t_done = int(event["t"])
                    if t_done not in _journal["done"]:
                        _journal["done"].append(t_done)
                        _journal["done"].sort()
                    _journal["frames"][str(t_done)] = {
                        "n_objects": event.get("n_objects"),
                        "seconds": event.get("seconds"),
                        "peak_vram_mb": event.get("peak_vram_mb"),
                    }
                    write_journal(_journal_file, _journal)
                    _done_now.add(t_done)
                    # The worker sends "progress" only after the frame is written.
                    _send_event(events, "timepoint_done", _sample, t_done, cell_type=_cell_type)
                    if progress_cb is not None:
                        try:
                            progress_cb(
                                completed_ticks, total_ticks,
                                f"Cellpose-SAM {_tag}: t={event['t']} "
                                f"({event['n_done']}/{event['total']}, {event['n_objects']} objects)",
                            )
                        except Exception:
                            pass
                elif event.get("event") == "log":
                    log(f"  {event.get('msg')}")
                elif event.get("event") == "ready":
                    log(f"  {_describe_device(event)} cellpose={event.get('cellpose_version')}")

            stopped = _run_worker(
                job, python, device, force_cpu,
                on_event=_on_event, should_cancel=should_cancel, n_threads=n_threads,
                stop=stop,
            )
            if stopped and not set(timepoints) <= done_now:
                # The sidecar was terminated; frames it finished stay journalled,
                # and this pass gets no metadata path until a later run completes it.
                pbar.write(f"  [STOPPED] {tag}: stopped after {len(done_now)} of "
                           f"{len(timepoints)} timepoints of this run; the frame in "
                           f"progress was dropped.")
                break

            # Finished, also when the stop came after its last frame was written;
            # with a stop requested, the next pass is not started.
            log(f"  [SAVED] {out_zarr}")
            metadata.at[idx, path_col] = str(out_zarr)
            summary["processed"].append(tag)
            _send_event(events, "sample_finished", pass_sample, cell_type=cell_type)

        if stopped:
            pbar.write("[STOPPED] Cellpose-SAM run stopped by the user. Finished passes and timepoints are kept.")
        elif progress_cb is not None:
            try:
                progress_cb(total_ticks, total_ticks, "Cellpose-SAM done")
            except Exception:
                pass
    finally:
        pbar.close()
    return metadata, summary


def run_cellpose_sam_and_sync_metadata(
    output_dir,
    metadata_loader,
    label_name=None,
    only_cell_types=None,
    **kwargs,
):
    """Run Cellpose-SAM and persist the updated metadata CSV.

    Mirrors :func:`behav3d.preprocessing.segmentation.cellpose_prediction.run_cellpose_and_sync_metadata`
    so both GUI surfaces and the queue can call it the same way.
    """
    updated_metadata, summary = run_cellpose_sam_segmentation(
        output_dir=output_dir,
        metadata=metadata_loader.metadata,
        label_name=label_name,
        only_cell_types=only_cell_types,
        config=getattr(metadata_loader, "behav3d_parameters", None),
        **kwargs,
    )
    metadata_loader.metadata = updated_metadata
    csv_path = resolve_metadata_csv_path(metadata_loader)
    if not csv_path:
        raise RuntimeError(
            "Cellpose-SAM finished but could not find a metadata CSV path to save to "
            "(no metadata_csv_path/_loaded_csv_path, and no paths.metadata_csv in "
            "behav3d_parameters). The updated metadata is still in memory - save it "
            "manually to avoid losing this run's results."
        )
    updated_metadata.to_csv(csv_path, index=False)
    return updated_metadata, summary


def preview_cellpose_sam(
    output_dir: str | Path,
    metadata,
    sample_name: str,
    cell_type: str,
    timepoint: int = 0,
    model_name: str = "cpsam",
    device: str = "auto",
    force_cpu: bool = False,
    sam_params: Optional[dict] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    config: Optional[dict] = None,
) -> np.ndarray:
    """Segment a single ``(Z, Y, X)`` volume and return the **unfiltered** labels.

    Size filtering is deliberately not applied: the caller filters the returned
    array in-memory so the interactive preview can explore thresholds without
    re-running inference.
    """
    log = log_callback or print
    output_dir = Path(output_dir)
    python = _ensure_sidecar(config)

    row = metadata.loc[metadata["sample_name"] == sample_name]
    if row.empty:
        raise ValueError(f"Sample '{sample_name}' not found in metadata.")
    sample = row.iloc[0]

    raw_zarr = output_dir / "images" / str(sample_name) / f"{sample_name}.zarr"
    if not raw_zarr.exists():
        raise FileNotFoundError(f"Converted zarr missing for {sample_name}: {raw_zarr}")

    channels = _channels_for_cell_type(config, cell_type)

    t_total = load_image(raw_zarr).shape[0]
    timepoint = max(0, min(int(timepoint), t_total - 1))
    anisotropy = float(sample["pixel_distance_z"]) / float(sample["pixel_distance_xy"])

    with tempfile.TemporaryDirectory() as tmp:
        preview_out = Path(tmp) / "preview.npy"
        job = _build_job(
            mode="preview",
            raw_zarr=str(raw_zarr),
            out_zarr=None,
            preview_out=str(preview_out),
            channels=channels,
            timepoints=[timepoint],
            model_name=model_name,
            force_cpu=force_cpu,
            anisotropy=anisotropy,
            sam_params=sam_params,
            size_filter={},
        )
        log(f"Cellpose-SAM preview: {sample_name} / {cell_type} / t={timepoint}, channels {channels}")

        def _on_event(e):
            if e.get("event") == "ready":
                log(f"  {_describe_device(e)} cellpose={e.get('cellpose_version')}")
            elif e.get("event") == "log":
                log(f"  {e.get('msg')}")
            elif e.get("event") == "progress":
                vram = f", peak VRAM {e['peak_vram_mb']} MB" if e.get("peak_vram_mb") else ""
                log(f"  t={e['t']}: {e['n_objects']} objects in {e['seconds']}s{vram}")

        _run_worker(job, python, device, force_cpu, on_event=_on_event)
        return np.load(preview_out)
