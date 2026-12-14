"""Tests for reading several images (series) from one .lif file.

Run with:  python -m unittest discover -s test -p "test_liff_series.py"
"""
import unittest
from collections import namedtuple
from unittest import mock

import numpy as np

from behav3d.io.formats import liff

Dims = namedtuple("Dims", "x y z t m")


class _FakeImage:
    def __init__(self, nz, value):
        self.dims = Dims(6, 4, nz, 1, 1)
        self.channels = 2
        self.nz = nz
        self.nt = 1
        self.scale = (2.0, 2.0, 0.5, None)
        self._value = value

    def get_frame(self, z=0, t=0, c=0):
        return np.full((4, 6), self._value + c, dtype=np.uint8)


class _FakeLif:
    def __init__(self, path):
        self.image_list = [{"name": "exp/Series017"}, {"name": "relapse/Series004"}]
        self._images = [_FakeImage(3, 10), _FakeImage(5, 20)]

    def get_image(self, index):
        return self._images[index]


@mock.patch.object(liff, "LifFile", _FakeLif)
class LiffSeriesTest(unittest.TestCase):
    def test_lists_every_series_with_sizes(self):
        series = liff.list_liff_series("file.lif")

        self.assertEqual([s["name"] for s in series], ["exp/Series017", "relapse/Series004"])
        self.assertEqual(series[1]["size_z"], 5)
        self.assertEqual(series[1]["channels"], 2)

    def test_pixel_size_is_the_inverse_of_pixels_per_micrometre(self):
        meta = liff.load_liff_metadata("file.lif")

        self.assertAlmostEqual(meta["elsize_x"], 0.5)
        self.assertAlmostEqual(meta["elsize_z"], 2.0)
        self.assertIsNone(meta["time_interval"])

    def test_series_selected_by_name(self):
        arr = liff.load_liff("file.lif", series="relapse/Series004")

        self.assertEqual(arr.shape, (1, 2, 5, 4, 6))
        self.assertEqual(int(arr[0, 1, 0, 0, 0]), 21)

    def test_series_selected_by_index_text(self):
        self.assertEqual(liff.get_liff_shape("file.lif", series="1"), [1, 2, 5, 4, 6])

    def test_empty_series_means_the_first_one(self):
        for series in (None, "", "nan", float("nan")):
            self.assertEqual(liff.get_liff_shape("file.lif", series=series)[2], 3)

    def test_timepoint_reads_the_requested_series(self):
        arr = liff.load_liff_timepoint_czyx("file.lif", 0, series=1)

        self.assertEqual(arr.shape, (2, 5, 4, 6))

    def test_unknown_series_lists_what_exists(self):
        with self.assertRaisesRegex(ValueError, "exp/Series017"):
            liff.load_liff("file.lif", series="Series999")


if __name__ == "__main__":
    unittest.main()
