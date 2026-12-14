"""Tests for reading image names from a .lif and deleting shared originals.

Run with:  python -m unittest discover -s test -p "test_series_selector.py"
"""
import unittest
from pathlib import Path
from unittest import mock

from behav3d.napari import _series_selector as selector

SERIES = [
    {"name": "icr_xak...59/Series017", "elsize_x": 0.505, "elsize_z": 2.014},
    {"name": "relapse/Series004", "elsize_x": 0.25, "elsize_z": 1.0},
]


class SeriesSelectorTest(unittest.TestCase):
    def test_name_is_safe_for_files_and_folders(self):
        self.assertEqual(selector.sample_name_from_series("relapse/Series004"), "relapse_Series004")
        self.assertEqual(
            selector.sample_name_from_series("icr_xak...59/Series017"), "icr_xak_59_Series017"
        )

    def test_repeated_image_names_are_stored_by_index(self):
        out = selector.with_series_values(
            [{"name": "a", "index": 0}, {"name": "a", "index": 1}, {"name": "b", "index": 2}]
        )

        self.assertEqual([s["value"] for s in out], ["0", "1", "b"])


class SharedOriginalTest(unittest.TestCase):
    """A .lif shared by several samples must not be deleted too early."""

    def _map(self, *series):
        return [
            {"sample": f"s{i}", "original": "d/file.lif", "series": name}
            for i, name in enumerate(series)
        ]

    def _merge(self, originals_map, converted):
        candidates = [
            {"sample": s, "path": Path("d/file.lif"), "size_bytes": 10} for s in converted
        ]
        with mock.patch.object(selector, "list_liff_series", return_value=SERIES):
            return selector.merge_shared_originals(originals_map, candidates, log=lambda m: None)

    def test_shared_file_is_offered_once(self):
        out = self._merge(self._map(SERIES[0]["name"], SERIES[1]["name"]), ["s0", "s1"])

        self.assertEqual([(c["sample"], c["size_bytes"]) for c in out], [("s0, s1", 10)])

    def test_kept_when_one_sample_did_not_convert(self):
        out = self._merge(self._map(SERIES[0]["name"], SERIES[1]["name"]), ["s0"])

        self.assertEqual(out, [])

    def test_kept_when_the_file_has_images_no_sample_uses(self):
        out = self._merge(self._map(SERIES[0]["name"]), ["s0"])

        self.assertEqual(out, [])

    def test_empty_and_index_series_count_as_used(self):
        out = self._merge(self._map(None, "1"), ["s0", "s1"])

        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
