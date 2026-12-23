"""Acceptance check for the manual-edit warning of "Run Queue" (spec R-30, D23).

Real ``ProcessingQueuePanel`` over the real Segmentation tab (APOC or Pixel Classifier page with
the stub run) and the real ``TrackingTab`` (tracker stubbed at
``CellTypeTrackingPanel._run_tracking_for`` as in the K-29 check, so the real
``prepare_tracking_sample`` decides). The queue's existing-outputs prompt is answered by patching
``prompt_queue_plans`` / ``prompt_overwrite_batch``; ``ask_manual_edits`` is patched and records
its calls. New modules are imported inside the cases.
"""
from datetime import datetime, timezone
from pathlib import Path

import pytest

import _live_preview_synth as syn
import test_accept_manual_edits_tracking as tt

S3 = ("s1", "s2", "s3")
WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)


def _queue(sub, mp, key="apoc", manual="skip", edited=(("s2", "tcell"),), segs=True, tracked=True,
           queue_choice="overwrite", **stub_kw):
    from behav3d.core.run_plan import RunPlan
    from behav3d.napari import _overwrite_prompt as op
    from behav3d.napari._queue import ProcessingQueuePanel
    from behav3d.napari._tracking import CellTypeTrackingPanel, TrackingTab

    env = syn.page_env(sub, mp, key, samples=S3, T=5, manual=manual, **stub_kw)
    env.loader.behav3d_parameters["tracking"] = {"track_organoids_together": False}
    md = env.loader.metadata
    env.segs, env.tracked = {}, {}
    for s in S3:
        for ct, p in syn.CELL_TYPES:
            env.segs[(s, ct)] = syn.segments_path(env.out, s, ct)
            if segs:
                syn.make_segments(env.out, s, ct, T=5, md=md, prefix=p)
            if tracked or (s, ct) in edited:
                env.tracked[(s, ct)] = syn.make_tracked(env.out, s, ct, T=5, md=md, prefix=p)
    for s, ct in edited:
        syn.record_edits(env.tracked[(s, ct)], [1, 3], WHEN)
    md.to_csv(env.csv, index=False)
    env.track_calls = []
    mp.setattr(CellTypeTrackingPanel, "_run_tracking_for", tt._tracking_stub(env.track_calls))

    def plans(parent, title, steps, **kw):
        if queue_choice == "cancel":
            return "cancel", {}
        make = RunPlan.overwrite_all if queue_choice == "overwrite" else RunPlan.skip_existing
        return queue_choice, {key_: make(items) for key_, _label, items in steps}

    mp.setattr(op, "prompt_queue_plans", plans)
    mp.setattr(op, "prompt_overwrite_batch", lambda *a, **k: queue_choice if queue_choice != "overwrite" else "overwrite")
    env.tracking = TrackingTab(env.viewer, env.loader)
    env.tracking._rebuild_tabs()
    panel = ProcessingQueuePanel(env.tab, env.tracking, env.loader)
    panel._confirm = lambda *a, **k: True
    env.messages = []
    panel._inform = lambda title, text: env.messages.append(text)
    env.panel = panel
    return env


def _seg_step(env):
    from behav3d.napari._queue_steps import StepType

    st = {"apoc": StepType.APOC_SEGMENT, "pixel_classifier": StepType.SEGMENT}[env.key]
    if hasattr(env.page, "run_controls"):
        env.page.run_controls.live_preview_box.setChecked(False)
    assert env.panel.add_step(st, dict(env.page.get_queue_params())) is not False
    return env.panel._steps[-1]


def _track_step(env, ct="tcell"):
    from behav3d.napari._queue_steps import StepType

    env.panel.add_step(StepType.TRACK, {"cell_type": ct})
    return env.panel._steps[-1]


def _run(env, timeout=60):
    env.panel._on_run_queue()
    syn.wait_until(lambda: not env.panel.engine.running, timeout, "queue to finish")
    syn.wait_idle()


def _processed_samples(env, ct=None):
    return {s for s, _c, _t in env.stub.processed}


def _tree_except_replaced_mark(path):
    """Snapshot of a tracked zarr that ignores only the record's ``segments_replaced_at``.

    Every file is kept as raw bytes, except a JSON metadata file that holds the edit record:
    that one is parsed and only the record's ``segments_replaced_at`` key is dropped, so the
    arrays, the other attributes and the record's frames / saves / last_saved must still match.
    Returns ``(snapshot, marks)``; ``marks`` lists the ``segments_replaced_at`` values found.
    """
    import json

    from behav3d.core.manual_edits import RECORD_KEY

    path = Path(path)
    snap, marks = {}, []
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        raw = f.read_bytes()
        key = str(f.relative_to(path))
        if f.name in ("zarr.json", ".zattrs") and RECORD_KEY.encode() in raw:
            meta = json.loads(raw)
            attrs = meta.get("attributes", {}) if f.name == "zarr.json" else meta
            rec = attrs.get(RECORD_KEY)
            if isinstance(rec, str):
                rec = json.loads(rec)
            rec = dict(rec)
            marks.append(rec.pop("segments_replaced_at", None))
            attrs[RECORD_KEY] = rec
            snap[key] = ("json", meta)
        else:
            snap[key] = ("bytes", raw)
    return snap, marks


def test_k30_queue_warning(tmp_path, monkeypatch):
    """K-30 · R-30 (A-6): one warning at "Run Queue" listing each edited (sample, cell type) once with
    its steps; Skip → skipped in every step ("skipped: manual edits"); Cancel → queue not started;
    Overwrite → processed; steps added later and units saved after the dialog are skipped
    ("skipped: edited after Run Queue"); the cascade never forces an Overwrite of a skipped unit;
    B26: no existing-outputs plan, segments missing → Skip keeps them absent."""
    from behav3d.core.manual_edits import queue_units  # noqa: F401  (import first)
    from behav3d.core.queue_model import ItemStatus

    failures, skipped = [], []

    def case(fn):
        sub = tmp_path / fn.__name__
        sub.mkdir()
        mp = pytest.MonkeyPatch()
        try:
            fn(sub, mp)
        except pytest.skip.Exception as e:
            skipped.append(f"{fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{fn.__name__}: {type(e).__name__}: {e}")
        finally:
            try:
                syn.wait_idle(30)
            except AssertionError:
                pass
            mp.undo()
        return fn

    @case
    def skip_one_dialog(sub, mp):
        env = _queue(sub, mp, manual="skip")
        seg, trk = _seg_step(env), _track_step(env)
        s2 = [env.segs[("s2", "tcell")], env.tracked[("s2", "tcell")]]
        d0 = syn.digests(s2)
        _run(env)
        calls = env.answers.manual
        assert len(calls) == 1, f"exactly one dialog, got {len(calls)}"
        rows = calls[0]["rows_text"]
        assert len(rows) == 1 and rows[0].startswith("s2 · tcell") and \
            rows[0].endswith(" · APOC segmentation, Tracking"), f"rows {rows}"
        assert calls[0].get("kind") == "queue", calls[0].get("kind")
        assert syn.digests(s2) == d0, "Skip: s2 segments and tracked zarr byte-identical"
        assert "skipped: manual edits" in (seg.message or ""), f"APOC row {seg.message!r}"
        assert "skipped: manual edits" in (trk.message or ""), f"tracking row {trk.message!r}"
        assert "s1" in _processed_samples(env) and ("s1", "tcell") in env.track_calls, "s1 processed"

    @case
    def cancel_no_start(sub, mp):
        env = _queue(sub, mp, manual="cancel")
        seg, trk = _seg_step(env), _track_step(env)
        env.panel._on_run_queue()
        syn.pump(300)
        assert not env.panel.engine.running, "Cancel: engine idle"
        assert all(s.status != ItemStatus.RUNNING for s in env.panel._steps), "no step RUNNING"
        assert not env.stub.calls and not env.track_calls, "nothing ran"

    @case
    def overwrite_processes(sub, mp):
        env = _queue(sub, mp, manual="overwrite")
        _seg_step(env), _track_step(env)
        _run(env)
        assert "s2" in _processed_samples(env), "APOC processed s2"
        assert ("s2", "tcell") in env.track_calls, "tracking processed s2"

    @case
    def added_while_running(sub, mp):
        gates = syn.Gates(("s1", None, 0))
        env = _queue(sub, mp, manual="overwrite", edited=(("s3", "tcell"),), per_t_hook=gates)
        _seg_step(env)
        z3 = env.tracked[("s3", "tcell")]
        d0, marks0 = _tree_except_replaced_mark(z3)
        assert marks0 == [None], f"precondition: one record, not yet marked: {marks0}"
        env.panel._on_run_queue()
        gates.wait_reached("s1", None, 0)
        trk = _track_step(env)
        gates.release()
        syn.wait_until(lambda: not env.panel.engine.running, 60, "queue to finish")
        syn.wait_idle()
        assert len(env.answers.manual) == 1, "no dialog for the added step"
        # R-30: the added tracking step leaves s3 alone. D20: the APOC step ran under
        # "Overwrite anyway" and rewrote s3's segments, so only segments_replaced_at may differ.
        d1, marks1 = _tree_except_replaced_mark(z3)
        assert d1 == d0, "s3 tracked zarr unchanged (apart from segments_replaced_at)"
        assert len(marks1) == 1 and isinstance(marks1[0], str) and marks1[0], \
            f"D20: s3 record gets segments_replaced_at: {marks1}"
        assert "skipped: edited after Run Queue" in (trk.message or ""), f"row {trk.message!r}"

    @case
    def saved_after_dialog(sub, mp):
        gates = syn.Gates(("s1", None, 0))
        env = _queue(sub, mp, manual="overwrite", per_t_hook=gates)
        _seg_step(env)
        trk = _track_step(env)
        env.panel._on_run_queue()
        gates.wait_reached("s1", None, 0)
        z1 = env.tracked[("s1", "tcell")]
        syn.record_edits(z1, [2], datetime.now(timezone.utc))  # saved in the editor after the dialog
        d1 = syn.tree_digest(z1)
        gates.release()
        syn.wait_until(lambda: not env.panel.engine.running, 60, "queue to finish")
        syn.wait_idle()
        assert ("s1", "tcell") not in env.track_calls, "tracking skips s1 tcell"
        assert syn.tree_digest(z1) == d1
        assert "skipped: edited after Run Queue" in (trk.message or ""), f"row {trk.message!r}"

    @case
    def cascade_pixel_classifier(sub, mp):
        env = _queue(sub, mp, key="pixel_classifier", manual="skip")
        _seg_step(env)
        _track_step(env, "tcell")
        _track_step(env, "tumor")
        t_tumor = env.tracked[("s2", "tumor")]
        d0 = syn.digests([t_tumor, env.segs[("s2", "tumor")], env.segs[("s2", "tcell")]])
        _run(env)
        assert "s2" not in _processed_samples(env), "Pixel Classifier step skips s2"
        assert not [c for c in env.track_calls if c[0] == "s2"], f"tracking steps skip s2: {env.track_calls}"
        assert syn.digests([t_tumor, env.segs[("s2", "tumor")], env.segs[("s2", "tcell")]]) == d0, \
            "no forced Overwrite of s2 by the cascade"

    @case
    def b26_no_plan_missing_segments(sub, mp):
        env = _queue(sub, mp, manual="skip", segs=False, tracked=False)
        _seg_step(env), _track_step(env)
        z2 = env.tracked[("s2", "tcell")]
        d0 = syn.tree_digest(z2)
        _run(env)
        assert len(env.answers.manual) == 1, "warning shown"
        assert not env.segs[("s2", "tcell")].exists(), "Skip: s2 segments still absent"
        assert syn.tree_digest(z2) == d0, "tracked zarr byte-identical in both steps"

    assert not failures, "\n".join(failures + [f"(skipped) {s}" for s in skipped])
