"""A metadata CSV made before segmentation has no path columns.

Loading it, checking it and running segmentation on it must work: the path
columns are filled in by the app. Synthetic CSVs under ``tmp_path`` only.
"""

import numpy as np
import pandas as pd
import pytest

from behav3d.core.metadata import (
    check_behav3d_metadata,
    has_dead_mask,
    load_behav3d_metadata,
)

PATH_COLS = [f"{p}_{ct}_{s}" for p, ct in (("im", "tcell"), ("or", "organoid"))
             for s in ("segments_image_path", "tracks_image_path", "tracks_csv_path")]


def _rows(tmp_path, dead_channel=True, extra=None):
    raw = tmp_path / "raw_s1.tif"
    raw.write_bytes(b"")
    row = {
        "sample_name": "s1", "exp_nr": 1, "well": "A1",
        "pixel_distance_xy": 0.5, "pixel_distance_z": 2.0, "distance_unit": "um",
        "time_interval": 2.0, "time_unit": "min", "raw_image_path": str(raw),
        "im_tcell_line_condition": "lineA_ctrl", "or_organoid_line_condition": "org1",
        # derived multicolor output: never gets path columns from the loader
        "im_tcell_merged_line_condition": "lineA_ctrl",
    }
    if dead_channel:
        row["dead_channel"] = 2
    row.update(extra or {})
    return pd.DataFrame([row])


def _csv(tmp_path, **kw):
    path = tmp_path / "metadata.csv"
    _rows(tmp_path, **kw).to_csv(path, index=False)
    return path


def test_load_adds_missing_path_columns_empty(tmp_path):
    """Red on the old code: the columns were not added."""
    md = load_behav3d_metadata(_csv(tmp_path))
    for col in PATH_COLS + ["dead_mask_path"]:
        assert col in md.columns, col
        assert md[col].dtype == object and md[col].isna().all(), col
    assert not any(c.startswith("im_tcell_merged_") and c.endswith("_path") for c in md.columns)
    assert has_dead_mask(md) is False


def test_load_keeps_existing_path_values_and_adds_no_dead_mask_without_dead_channel(tmp_path):
    seg = str(tmp_path / "s1_tcell_segments.zarr")
    md = load_behav3d_metadata(_csv(tmp_path, dead_channel=False,
                                    extra={"im_tcell_segments_image_path": seg}))
    assert md.loc[0, "im_tcell_segments_image_path"] == seg
    assert "dead_mask_path" not in md.columns
    assert md["or_organoid_tracks_csv_path"].isna().all()


def test_load_keeps_empty_dead_mask_path_empty(tmp_path):
    """A dead_mask_path column that exists but has an empty cell loads as NaN,
    not as the text "nan" (which the viewer took for a missing file).
    Red on the old code."""
    mask = str(tmp_path / "s1_mask_dead.zarr")
    path = tmp_path / "metadata.csv"
    df = pd.concat([_rows(tmp_path, extra={"dead_mask_path": mask}),
                    _rows(tmp_path, extra={"sample_name": "s2"})], ignore_index=True)
    df.loc[1, "dead_mask_path"] = np.nan
    df.to_csv(path, index=False)
    md = load_behav3d_metadata(path)
    assert md.loc[0, "dead_mask_path"] == mask
    assert pd.isna(md.loc[1, "dead_mask_path"])
    assert md["dead_mask_path"].dtype == object

    df["dead_mask_path"] = np.nan  # column present, every cell empty
    df.to_csv(path, index=False)
    md = load_behav3d_metadata(path)
    assert md["dead_mask_path"].isna().all()
    assert has_dead_mask(md) is False


def test_check_on_loaded_csv_reports_run_segmentation(tmp_path, capsys):
    """Red on the old code: KeyError on the first missing path column."""
    md = load_behav3d_metadata(_csv(tmp_path))
    check_behav3d_metadata(md)
    out = capsys.readouterr().out
    assert "No segmented tcell image. Please run segmentation below." in out
    assert "No segmented organoid image. Please run segmentation below." in out
    assert "No dead mask image. Please run segmentation below." in out
    assert "Some processing steps need to be run" in out


def test_check_on_raw_dataframe_without_path_columns(tmp_path, capsys):
    """The metadata form checks its DataFrame before saving, without loading it.
    Red on the old code (KeyError)."""
    check_behav3d_metadata(_rows(tmp_path))
    out = capsys.readouterr().out
    assert "No segmented tcell image. Please run segmentation below." in out
    assert "No tracked organoid CSV. Please run tracking below." in out


def test_check_reports_dead_channel_without_dead_mask_column(tmp_path, capsys):
    """dead_channel set, no dead_mask_path column at all: the check says so.
    Red on the old code (it said nothing about the dead mask)."""
    extra = {c: str(tmp_path / f"{c}.zarr") for c in PATH_COLS}
    for path in extra.values():
        (tmp_path / path).mkdir()
    df = _rows(tmp_path, extra=extra)
    assert "dead_mask_path" not in df.columns
    check_behav3d_metadata(df)
    out = capsys.readouterr().out
    assert "No dead mask image. Please run segmentation below." in out
    assert "No segmented" not in out


def test_pixel_classifier_creates_dead_mask_column_when_needed():
    """Red on the old code: the helper did not exist and the Pixel Classifier
    run could not record the dead mask when the column was missing."""
    pytest.importorskip("napari")
    from behav3d.preprocessing.segmentation.napari_pixelclassifier import (
        _ensure_dead_mask_column,
    )

    md = pd.DataFrame({"sample_name": ["s1", "s2"], "dead_channel": [2, 2]})
    _ensure_dead_mask_column(md, has_death=False)
    assert "dead_mask_path" not in md.columns
    _ensure_dead_mask_column(md, has_death=True)
    assert md["dead_mask_path"].dtype == object and md["dead_mask_path"].isna().all()
    md.at[0, "dead_mask_path"] = "/x/s1_mask_dead.zarr"
    _ensure_dead_mask_column(md, has_death=True)
    assert md.loc[0, "dead_mask_path"] == "/x/s1_mask_dead.zarr"
    assert has_dead_mask(md) is True
    assert np.isnan(md.loc[1, "dead_mask_path"])
