"""
Contact definition (CONTACT_VERSION 2).

A segment's contact zone is the segment grown by one voxel along every axis
(26-neighbours) plus the Contact Threshold as extra um. Before, the threshold was
measured from the mask itself, so 0 um only detected overlapping masks.
"""
import json

import numpy as np
import pytest

from behav3d.features import timepoint_features as tf

# z, y, x in um: anisotropic on purpose (1 Z voxel = 8 XY voxels).
SAMPLING = (4.0, 0.5, 0.5)
SHAPE = (9, 30, 30)


def _run(monkeypatch, cells, threshold, orgs=None, immune_type="im_t"):
    """Run the real per-timepoint contact code on in-memory volumes."""
    orgs = np.zeros_like(cells) if orgs is None else orgs
    volumes = {"cells": cells, "orgs": orgs}
    monkeypatch.setattr(tf, "load_image_timepoint", lambda path, t: volumes[path])
    args = (0, "cells", {"org": "orgs"}, {immune_type: "cells"}, {},
            SAMPLING[2], SAMPLING[1], SAMPLING[0], threshold, immune_type, True)
    return tf._calculate_contact_single_timepoint(args).set_index("TrackID")


def _cell_and_org(org_slicer):
    cells = np.zeros(SHAPE, np.uint16)
    cells[3:6, 10:15, 10:15] = 1
    orgs = np.zeros(SHAPE, np.uint16)
    orgs[org_slicer] = 7
    return cells, orgs


@pytest.mark.parametrize("org_slicer, label", [
    ((slice(3, 6), slice(10, 15), slice(15, 20)), "face-adjacent in X"),
    ((slice(6, 8), slice(10, 15), slice(10, 15)), "face-adjacent in Z (4 um away)"),
    ((slice(6, 7), slice(15, 16), slice(15, 16)), "corner-only"),
])
def test_touching_without_overlap_is_contact_at_zero(monkeypatch, org_slicer, label):
    cells, orgs = _cell_and_org(org_slicer)
    df = _run(monkeypatch, cells, 0.0, orgs)
    assert df.loc[1, "org_contact_on_distance"], label
    assert df.loc[1, "org_contact"], label
    assert df.loc[1, "touching_orgs"] == "7", label
    assert df.loc[1, "any_organoid_contact_on_distance"], label


def test_overlap_is_contact(monkeypatch):
    cells, orgs = _cell_and_org((slice(4, 7), slice(12, 20), slice(12, 20)))
    df = _run(monkeypatch, cells, 0.0, orgs)
    assert df.loc[1, "org_contact_on_distance"]
    assert df.loc[1, "touching_orgs"] == "7"


def test_one_voxel_gap_needs_extra_threshold(monkeypatch):
    # One empty XY voxel (0.5 um) between the cell (x <= 14) and the organoid (x >= 16).
    cells, orgs = _cell_and_org((slice(3, 6), slice(10, 15), slice(16, 20)))
    assert not _run(monkeypatch, cells, 0.0, orgs).loc[1, "org_contact_on_distance"]
    # Ring reaches x == 15; the organoid at x == 16 is 0.5 um beyond it.
    assert not _run(monkeypatch, cells, 0.4, orgs).loc[1, "org_contact_on_distance"]
    assert _run(monkeypatch, cells, 0.5, orgs).loc[1, "org_contact_on_distance"]


def test_xy_reach_is_not_inflated_by_z_voxel_size(monkeypatch):
    """With 0.5 um XY and 4 um Z voxels, cells 2 XY voxels apart are not touching."""
    cells, orgs = _cell_and_org((slice(3, 6), slice(10, 15), slice(17, 20)))
    assert not _run(monkeypatch, cells, 0.0, orgs).loc[1, "org_contact_on_distance"]


def test_same_type_neighbours_are_detected(monkeypatch):
    cells = np.zeros(SHAPE, np.uint16)
    cells[3:6, 10:15, 10:15] = 1
    cells[3:6, 10:15, 15:20] = 2      # face-adjacent, same label image
    cells[3:6, 25:28, 25:28] = 3      # far away
    df = _run(monkeypatch, cells, 0.0)
    assert df.loc[1, "im_t_contact_on_distance"] and df.loc[1, "touching_im_ts"] == "2"
    assert df.loc[2, "touching_im_ts"] == "1"
    assert not df.loc[3, "im_t_contact_on_distance"] and df.loc[3, "touching_im_ts"] == ""
    assert df.loc[1, "any_immune_cell_contact_on_distance"]


def test_contact_is_alias_of_contact_on_distance(monkeypatch):
    rng = np.random.default_rng(1)
    cells = np.zeros(SHAPE, np.uint16)
    for lab in range(1, 10):
        z, y, x = rng.integers([0, 0, 0], [7, 26, 26])
        cells[z:z + 2, y:y + 4, x:x + 4][cells[z:z + 2, y:y + 4, x:x + 4] == 0] = lab
    orgs = np.zeros(SHAPE, np.uint16)
    orgs[:, 12:18, 12:18] = 5
    for thr in (0.0, 1.0):
        df = _run(monkeypatch, cells, thr, orgs)
        for col in ("org", "im_t"):
            assert (df[f"{col}_contact"] == df[f"{col}_contact_on_distance"]).all()
        assert (df["any_organoid_contact"] == df["any_organoid_contact_on_distance"]).all()
        assert (df["any_immune_cell_contact"] == df["any_immune_cell_contact_on_distance"]).all()


def test_invasiveness_keeps_overlap_and_adds_touching(monkeypatch):
    # Cell x 10..14, organoid x >= 13: overlapping at x 13-14, touching at x 12.
    cells, orgs = _cell_and_org((slice(None), slice(None), slice(13, 30)))
    df = _run(monkeypatch, cells, 0.0, orgs)
    cell = cells == 1
    surface = cell & ~tf.binary_erosion(cell, border_value=1)
    overlap_only = 100.0 * np.count_nonzero(surface & (orgs > 0)) / np.count_nonzero(surface)
    perc = df.loc[1, "org_invasiveness_perc"]
    assert perc > overlap_only
    touching = surface & (np.arange(SHAPE[2]) >= 12)[None, None, :]
    assert perc == pytest.approx(100.0 * np.count_nonzero(touching) / np.count_nonzero(surface))


def test_contact_zone_is_one_voxel_per_axis():
    mask = np.zeros((5, 5, 5), bool)
    mask[2, 2, 2] = True
    zone = tf._contact_zone(mask, [4.0, 0.5, 0.5], 0.0)
    assert np.count_nonzero(zone) == 27
    assert zone[1:4, 1:4, 1:4].all()


@pytest.mark.parametrize("meta, reason", [
    (None, "no metadata sidecar"),
    ({"contact_threshold": 0.0, "invasiveness_version": tf.INVASIVENESS_VERSION,
      "has_invasiveness": False}, "contact definition changed"),
])
def test_old_contact_cache_is_recomputed(tmp_path, meta, reason):
    csv = tmp_path / "contacts.csv"
    csv.write_text("TrackID,position_t\n")
    if meta is not None:
        tf._contact_cache_meta_path(csv).write_text(json.dumps(meta))
    usable, why = tf._contact_cache_status(csv, 0.0, want_invasiveness=False)
    assert not usable and reason in why
    tf._write_contact_cache_meta(csv, 0.0, False)
    assert tf._contact_cache_status(csv, 0.0, want_invasiveness=False) == (True, None)
