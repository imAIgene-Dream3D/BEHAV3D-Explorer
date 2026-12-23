"""Manual-edit warning before Visualization's "Rebuild merged" (T19; spec R-29, D21-D22, B2, B30, B31).

Real ``VisualizationTab`` and real ``combine_multicolor_tracked_outputs`` /
``check_multicolor_tracked_overlap``. The dialog is answered through the patched
``ask_manual_edits``; every other message box is recorded and never left modal.
Synthetic data only (three samples, two multicolor channels "rg").
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _live_preview_synth as syn

S3 = ("s1", "s2", "s3")
WHEN = datetime(2026, 12, 20, 13, 32, tzinfo=timezone.utc)
MC = (("rg_1_multicolor", "im"), ("rg_2_multicolor", "im"))


def _write_frames(path, T, box, value):
    import zarr

    arr = zarr.open_array(str(path), mode="r+")
    for t in range(T):
        f = np.zeros((4, 8, 8), np.uint16)
        f[box] = value
        arr[t] = f


def _env(tmp_path, monkeypatch, manual="cancel", edited=("s1",)):
    loader = syn.project(tmp_path, samples=S3, T=5, cell_types=MC)
    md = loader.metadata
    out = Path(loader.output_dir)
    env = type("Env", (), {})()
    env.loader, env.out = loader, out
    env.tracked = {}
    for s in S3:
        for ct, p in MC:
            syn.make_segments(out, s, ct, T=5, md=md, prefix=p)
            env.tracked[(s, ct)] = syn.make_tracked(out, s, ct, T=5, md=md, prefix=p)
        # channel 2 elsewhere in the frame, so the channels do not overlap
        _write_frames(env.tracked[(s, "rg_2_multicolor")], 5, np.s_[0:4, 4:8, 4:8], 8)
    env.merged = {s: syn.make_tracked(out, s, "rg_merged", T=5, md=md) for s in S3}
    for s in edited:
        syn.record_edits(env.merged[s], [1, 3], WHEN)
    md.to_csv(loader.metadata_csv_path, index=False)
    env.shown = syn.guard_modals(monkeypatch)
    env.answers = syn.patch_answers(monkeypatch, manual=manual)
    return env


def _viz(env, sample="s2"):
    from napari.components import ViewerModel

    from behav3d.napari._visualization import VisualizationTab

    viz = VisualizationTab(ViewerModel(), env.loader)
    md = env.loader.metadata
    viz._current_row = md[md["sample_name"] == sample].iloc[0]
    viz.data_prep.metadata = md
    return viz


def _log(viz):
    return viz.log.toPlainText()


def _spy_combine(monkeypatch):
    from behav3d.preprocessing.tracking import multicolor_tracking_processing as mtp

    calls = []
    real = mtp.combine_multicolor_tracked_outputs

    def spy(*a, **k):
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(mtp, "combine_multicolor_tracked_outputs", spy)
    return calls


def _rebuild(viz):
    viz._on_rebuild_merged()
    syn.pump(50)


def test_cancel_lists_every_sample_and_changes_nothing(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="cancel", edited=("s1", "s2"))
    calls = _spy_combine(monkeypatch)
    viz = _viz(env, "s2")
    d0 = syn.digests(env.merged.values())
    _rebuild(viz)
    assert len(env.answers.manual) == 1
    call = env.answers.manual[0]
    assert call["kind"] == "rebuild_merged" and not call.get("single_file")
    rows = call["rows_text"]
    assert [r.split(" · ")[0] for r in rows] == ["s1", "s2"], rows
    assert rows[0] == "s1 · rg_merged tracked segments · 2 frames edited · saved " + \
        WHEN.astimezone().strftime("%Y-%m-%d %H:%M")
    assert syn.digests(env.merged.values()) == d0
    assert calls == [], "Cancel: no rebuild"
    assert "cancelled" in _log(viz)


def test_skip_keeps_edited_merge_and_rebuilds_the_rest(tmp_path, monkeypatch):
    from behav3d.core.manual_edits import read_record

    env = _env(tmp_path, monkeypatch, manual="skip", edited=("s1",))
    calls = _spy_combine(monkeypatch)
    viz = _viz(env, "s2")
    d1 = syn.tree_digest(env.merged["s1"])
    d23 = syn.digests([env.merged["s2"], env.merged["s3"]])
    _rebuild(viz)
    assert len(env.answers.manual) == 1
    assert syn.tree_digest(env.merged["s1"]) == d1, "s1 merged byte-identical"
    assert read_record(env.merged["s1"]) is not None, "s1 record kept"
    assert syn.digests([env.merged["s2"], env.merged["s3"]]) != d23, "s2 and s3 rebuilt"
    assert len(calls) == 1
    plan = calls[0]["plan"]
    assert plan.is_excluded("s1", "rg_merged")
    assert not plan.is_excluded("s2", "rg_merged") and not plan.is_excluded("s3", "rg_merged")
    assert "Skipping edited samples (manual edits): s1 · rg_merged" in _log(viz)


def test_skip_with_the_shown_sample_edited_keeps_it_too(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="skip", edited=("s1", "s2"))
    viz = _viz(env, "s2")
    d12 = syn.digests([env.merged["s1"], env.merged["s2"]])
    d3 = syn.tree_digest(env.merged["s3"])
    _rebuild(viz)
    assert syn.digests([env.merged["s1"], env.merged["s2"]]) == d12
    assert syn.tree_digest(env.merged["s3"]) != d3, "s3 rebuilt"


def test_overwrite_rebuilds_everything_and_drops_the_record(tmp_path, monkeypatch):
    from behav3d.core.manual_edits import read_record

    env = _env(tmp_path, monkeypatch, manual="overwrite", edited=("s1",))
    calls = _spy_combine(monkeypatch)
    viz = _viz(env, "s2")
    d0 = syn.digests(env.merged.values())
    _rebuild(viz)
    new = syn.digests(env.merged.values())
    assert all(new[k] != d0[k] for k in d0), "every merged file rebuilt"
    assert read_record(env.merged["s1"]) is None, "the record goes with the rewritten file"
    assert len(calls) == 1 and calls[0].get("plan") is None and calls[0]["overwrite"] is True
    assert "Overwriting manual edits: s1 · rg_merged" in _log(viz)


def test_no_edits_no_dialog(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, edited=())
    viz = _viz(env, "s2")
    d0 = syn.digests(env.merged.values())
    _rebuild(viz)
    assert env.answers.manual == []
    new = syn.digests(env.merged.values())
    assert all(new[k] != d0[k] for k in d0)


def test_unreadable_record_counts_as_edited(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="skip", edited=())
    syn.corrupt_record(env.merged["s3"])
    viz = _viz(env, "s2")
    d3 = syn.tree_digest(env.merged["s3"])
    _rebuild(viz)
    assert env.answers.manual[0]["rows_text"] == ["s3 · rg_merged tracked segments · edit record unreadable"]
    assert syn.tree_digest(env.merged["s3"]) == d3


def test_skip_excluded_overlap_no_longer_blocks_b30(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="skip", edited=("s1",))
    _write_frames(env.tracked[("s1", "rg_2_multicolor")], 5, np.s_[0:4, 0:4, 0:4], 8)  # s1 overlaps
    viz = _viz(env, "s2")
    d0 = syn.digests(env.merged.values())
    _rebuild(viz)
    new = syn.digests(env.merged.values())
    assert new[str(env.merged["s1"])] == d0[str(env.merged["s1"])]
    assert new[str(env.merged["s2"])] != d0[str(env.merged["s2"])], "s2 rebuilt (B30)"
    assert new[str(env.merged["s3"])] != d0[str(env.merged["s3"])], "s3 rebuilt (B30)"
    assert not [s for s in env.shown if "Overlap" in s[1]], env.shown


def test_overwrite_with_overlap_still_blocks(tmp_path, monkeypatch):
    """Control for B30: without the exclusion the overlap check blocks the base as before."""
    env = _env(tmp_path, monkeypatch, manual="overwrite", edited=("s1",))
    _write_frames(env.tracked[("s1", "rg_2_multicolor")], 5, np.s_[0:4, 0:4, 0:4], 8)
    viz = _viz(env, "s2")
    d0 = syn.digests(env.merged.values())
    _rebuild(viz)
    assert syn.digests(env.merged.values()) == d0
    assert [s for s in env.shown if "Overlap" in s[1]], env.shown


def test_all_edited_skip_runs_nothing(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="skip", edited=S3)
    calls = _spy_combine(monkeypatch)
    viz = _viz(env, "s2")
    d0 = syn.digests(env.merged.values())
    _rebuild(viz)
    assert calls == []
    assert syn.digests(env.merged.values()) == d0
    assert "Nothing to run: all selected samples have manual edits" in _log(viz)


def test_refused_while_editor_open_b31(tmp_path, monkeypatch):
    env = _env(tmp_path, monkeypatch, manual="overwrite", edited=("s1",))
    viz = _viz(env, "s2")
    viz._editor = object()  # stand-in: only "is an editor open" is read
    d0 = syn.digests(env.merged.values())
    try:
        _rebuild(viz)
    finally:
        viz._editor = None
    assert env.answers.manual == []
    assert syn.digests(env.merged.values()) == d0
    assert any(s[1] == "Stop editing first" for s in env.shown), env.shown
