"""Unit tests for "Split long tracks into chunks" in ``filter_tracks``.

Everything goes through ``filter_tracks`` with the lengths a user types in the
panel (frames or hours). Rule under test: a long track is cut into pieces of
the maximum length; the last, shorter piece is kept as its own track when it
meets the minimum length; the first piece keeps the TrackID and tracks that are
not split come back unchanged. Synthetic tracks only.
"""

import numpy as np
import pandas as pd
import pytest

from behav3d.analysis.filtering import filter_tracks


def _track(sample, tid, n_rows, interval=1.0, start_frame=0):
    t = np.arange(start_frame, start_frame + n_rows)
    return pd.DataFrame({
        "sample_name": sample,
        "TrackID": tid,
        "position_t": t,
        "time": t * interval,
        "relative_time": np.arange(1, n_rows + 1),
        "speed": np.linspace(0.0, 1.0, n_rows),
    })


def _run(tmp_path, tracks, **kwargs):
    df = pd.concat(tracks, ignore_index=True)
    feat = tmp_path / "analysis" / "tcell" / "track_features"
    feat.mkdir(parents=True)
    df.to_csv(feat / "BEHAV3D_tcell_combined_track_features.csv", index=False)
    samples = sorted(df["sample_name"].astype(str).unique())
    metadata = pd.DataFrame({"sample_name": samples,
                             "tcell_line_condition": ["ctrl"] * len(samples)})
    kwargs.setdefault("split_long_tracks", True)
    out = filter_tracks(metadata, str(tmp_path), cell_type="tcell",
                        filter_t0_dead=False, plot_results=False, **kwargs)
    written = pd.read_csv(feat / "BEHAV3D_tcell_combined_track_features_filtered.csv")
    assert len(written) == len(out)
    return out


def _lengths(out, sample="s1"):
    """Rows per piece of one sample, grouped by the original track."""
    sdf = out[out["sample_name"].astype(str) == sample]
    res = {}
    for orig, odf in sdf.groupby("original_TrackID"):
        pieces = odf.groupby("TrackID")["position_t"].agg(["min", "size"]).sort_values("min")
        res[int(orig)] = list(pieces["size"])
    return res


# -- frames -----------------------------------------------------------------

def test_frames_tail_kept_when_long_enough(tmp_path):
    """12 frames at max 5 / min 2 -> 5+5+2; a 3-frame track stays whole.
    Red on the old code: it dropped the 2-frame tail and the 3-frame track."""
    out = _run(tmp_path, [_track("s1", 1, 12), _track("s1", 2, 3)],
               min_track_length=2, max_track_length=5)
    assert _lengths(out) == {1: [5, 5, 2], 2: [3]}
    assert "__tail" not in out.columns


def test_frames_tail_removed_when_too_short(tmp_path):
    """Same tracks with min 3: the 2-frame tail goes, the 3-frame track stays.
    Red on the old code (it dropped the 3-frame track)."""
    out = _run(tmp_path, [_track("s1", 1, 12), _track("s1", 2, 3)],
               min_track_length=3, max_track_length=5)
    assert _lengths(out) == {1: [5, 5], 2: [3]}


def test_frames_min_equals_max_loses_only_the_tail(tmp_path):
    """min == max == 5: full pieces are never removed, only the shorter tail.
    Same result as the old code (regression guard)."""
    out = _run(tmp_path, [_track("s1", 1, 12), _track("s1", 2, 5), _track("s1", 3, 7)],
               min_track_length=5, max_track_length=5)
    assert _lengths(out) == {1: [5, 5], 2: [5], 3: [5]}


def test_frames_no_minimum_keeps_one_frame_tail(tmp_path):
    """No minimum: 11 frames at max 5 -> 5+5+1. Red on the old code."""
    out = _run(tmp_path, [_track("s1", 1, 11)], max_track_length=5)
    assert _lengths(out) == {1: [5, 5, 1]}


# -- hours ------------------------------------------------------------------

def test_hours_window_per_sample(tmp_path):
    """Two samples, 0.5 h and 1 h between frames, max 3 h, min 1 h.
    s1 (0-7 h): 6+6+3 rows; s2 (0-7 h): 3+3+2 rows. Red on the old code, which
    used one frame interval for all samples and dropped the tails."""
    out = _run(tmp_path, [_track("s1", 1, 15, interval=0.5), _track("s2", 1, 8, interval=1.0)],
               min_track_length=1, max_track_length=3, time_type="hours")
    assert _lengths(out, "s1") == {1: [6, 6, 3]}
    assert _lengths(out, "s2") == {1: [3, 3, 2]}
    for smp in ("s1", "s2"):
        spans = out[out["sample_name"] == smp].groupby("TrackID")["time"].agg(lambda t: t.max() - t.min())
        assert (spans < 3).all()


def test_hours_min_equals_max_keeps_full_pieces(tmp_path):
    """min == max == 3 h: a full piece spans less than 3 h between its first and
    last frame but is still kept; only the tails go. Red on the old code
    (s2 got a 6-row window from s1's interval)."""
    out = _run(tmp_path, [_track("s1", 1, 15, interval=0.5), _track("s2", 1, 8, interval=1.0)],
               min_track_length=3, max_track_length=3, time_type="hours")
    assert _lengths(out, "s1") == {1: [6, 6]}
    assert _lengths(out, "s2") == {1: [3, 3]}


# -- ids, relative_time, original_TrackID -----------------------------------

def test_new_ids_unique_per_sample_and_original_ids_map_back(tmp_path):
    tracks = [_track(s, tid, n) for s in ("s1", "s2") for tid, n in ((1, 12), (2, 11), (3, 4))]
    out = _run(tmp_path, tracks, min_track_length=1, max_track_length=5)
    src = pd.concat(tracks, ignore_index=True)
    for smp in ("s1", "s2"):
        sdf = out[out["sample_name"] == smp]
        # every piece is one contiguous run of frames, at most 5 long
        for _tid, piece in sdf.groupby("TrackID"):
            assert piece["original_TrackID"].nunique() == 1
            t = np.sort(piece["position_t"].to_numpy())
            assert len(t) <= 5 and (np.diff(t) == 1).all()
        # first pieces keep their id; new ids do not collide with existing ones
        first = sdf.loc[sdf.groupby("original_TrackID")["position_t"].idxmin()]
        assert (first["TrackID"] == first["original_TrackID"]).all()
        assert sdf["TrackID"].nunique() == 3 + 3 + 1
        assert set(sdf["TrackID"]) - {1, 2, 3} == set(range(4, 4 + 4))
        # all rows map back to their source track
        got = sdf[["original_TrackID", "position_t"]].sort_values(["original_TrackID", "position_t"])
        want = src[src["sample_name"] == smp][["TrackID", "position_t"]].sort_values(["TrackID", "position_t"])
        np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())
    # rows come back sorted by track and time
    assert out.equals(out.sort_values(["sample_name", "TrackID", "position_t"]))


def test_relative_time_restarts_per_piece_and_unsplit_tracks_unchanged(tmp_path):
    """Frames 5-9 of a track that began at frame 0 keep relative_time 6-10 when
    the track is not split (timepoint range from frame 5, max 8). The split
    track restarts at 1 in every piece. Red on the old code (it renumbered all
    tracks, and dropped the 5-frame track)."""
    out = _run(tmp_path, [_track("s1", 1, 20), _track("s1", 2, 10)],
               t_range_start=5, max_track_length=8)
    assert _lengths(out) == {1: [8, 7], 2: [5]}
    unsplit = out[out["original_TrackID"] == 2].sort_values("position_t")
    assert unsplit["relative_time"].tolist() == [6, 7, 8, 9, 10]
    for _tid, piece in out[out["original_TrackID"] == 1].groupby("TrackID"):
        piece = piece.sort_values("position_t")
        assert piece["relative_time"].tolist() == list(range(1, len(piece) + 1))


def test_crop_mode_unchanged(tmp_path):
    """Split off: only the first window is kept, as before."""
    out = _run(tmp_path, [_track("s1", 1, 12), _track("s1", 2, 3)],
               min_track_length=2, max_track_length=5, split_long_tracks=False)
    assert _lengths(out) == {1: [5], 2: [3]}
