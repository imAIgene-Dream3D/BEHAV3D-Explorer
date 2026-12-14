"""Channel colors and contrast carried into pixel-classifier training."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml
import zarr

from behav3d.io.channel_display import (
    parse_lif_channels, read_channel_display, shared_channel_display,
    store_channel_display,
)
from behav3d.napari._training_data import training_channel_styles

STANDARD = ["cyan", "yellow", "red"]

LIF_IMAGE = """
<Element Name="s"><Data><Image>
  <ImageDescription><Channels>
    <ChannelDescription LUTName="Green" Resolution="8"/>
    <ChannelDescription LUTName="Blue" Resolution="8"/>
  </Channels></ImageDescription>
  <Attachment Name="ViewerScaling">
    <ChannelScalingInfo BlackValue="0" WhiteValue="1"/>
    <ChannelScalingInfo BlackValue="0.2" WhiteValue="0.6"/>
  </Attachment>
</Image></Data></Element>
"""


def _channel(color, limits=None):
    return {"colormap": color, "contrast_limits": limits}


class LifChannelsTest(unittest.TestCase):
    def test_reads_color_and_display_range(self):
        from xml.etree import ElementTree

        channels = parse_lif_channels(ElementTree.fromstring(LIF_IMAGE))

        self.assertEqual(channels, [
            _channel("green", [0.0, 255.0]), _channel("blue", [51.0, 153.0]),
        ])


class SharedDisplayTest(unittest.TestCase):
    def test_keeps_what_all_samples_agree_on(self):
        one = [_channel("green", [0, 100]), _channel("red", [0, 90])]
        two = [_channel("green", [0, 100]), _channel("red", [0, 50])]

        shared = shared_channel_display([one, two])

        self.assertEqual(shared, [_channel("green", [0, 100]), _channel("red")])

    def test_drops_all_colors_when_one_channel_differs(self):
        one = [_channel("green"), _channel("red")]
        two = [_channel("green"), _channel("blue")]

        shared = shared_channel_display([one, two])

        self.assertEqual([c["colormap"] for c in shared], [None, None])

    def test_nothing_is_shared_when_a_sample_has_no_colors(self):
        self.assertEqual(shared_channel_display([[_channel("green")], []]), [])


class StoredDisplayTest(unittest.TestCase):
    def test_round_trips_through_zarr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.zarr"
            zarr.open(str(path), mode="w", shape=(1, 1, 1, 2, 2), dtype="uint8")

            store_channel_display(path, [_channel("green", [0.0, 255.0])])

            self.assertEqual(
                read_channel_display(path), [_channel("green", [0.0, 255.0])]
            )


class TrainingStylesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)
        rows = []
        for name in ("a", "b"):
            path = self.out / "images" / name / f"{name}.zarr"
            path.parent.mkdir(parents=True)
            zarr.open(str(path), mode="w", shape=(1, 2, 1, 2, 2), dtype="uint8")
            store_channel_display(path, [
                _channel("green", [0.0, 255.0]), _channel("blue", [0.0, 80.0]),
            ])
            rows.append({"sample_name": name, "raw_image_path": str(path)})
        self.metadata = pd.DataFrame(rows)

    def tearDown(self):
        self._tmp.cleanup()

    def test_uses_file_colors_when_nothing_was_saved(self):
        styles = training_channel_styles(self.metadata, self.out, 2, STANDARD)

        self.assertEqual(styles, [
            _channel("green", [0.0, 255.0]), _channel("blue", [0.0, 80.0]),
        ])

    def test_visualizer_settings_win(self):
        saved = {"viewer_display": {"channels": {
            1: {"colormap": "magenta", "contrast_limits": [5.0, 60.0]}}}}
        with open(self.out / "behav3d_parameters.yml", "w") as handle:
            yaml.safe_dump(saved, handle)

        styles = training_channel_styles(self.metadata, self.out, 2, STANDARD)

        self.assertEqual(styles[0]["colormap"], "green")
        self.assertEqual(styles[1], _channel("magenta", [5.0, 60.0]))

    def test_standard_colors_without_any_information(self):
        metadata = pd.DataFrame([{"sample_name": "x", "raw_image_path": "nope.tif"}])

        styles = training_channel_styles(metadata, self.out, 2, STANDARD)

        self.assertEqual(styles, [_channel("cyan"), _channel("yellow")])


if __name__ == "__main__":
    unittest.main()
